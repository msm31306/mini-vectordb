"""Tests for concurrency, input validation, group commit, auto-compaction and
snapshot integrity."""
import os
import threading
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from minivectordb import HNSWIndex
from minivectordb import collection as collmod
from minivectordb import wal as walmod
from minivectordb.collection import Collection, FilterError

D = 8
rng = np.random.default_rng(7)


def vecs(n):
    return rng.standard_normal((n, D)).astype(np.float32)


def slow_sync(seconds, real=walmod.durable_sync):
    def f(fd):
        time.sleep(seconds)
        real(fd)
    return f


# ---------------------------------------------------------------- locking
def test_filtered_search_does_not_wait_for_fsync(tmp_path, monkeypatch):
    c = Collection(str(tmp_path / "c"), D)
    c.upsert(list(range(50)), vecs(50), [{"g": i % 2} for i in range(50)])
    monkeypatch.setattr(walmod, "durable_sync", slow_sync(1.0))
    w = threading.Thread(target=c.upsert, args=([1000], vecs(1)))
    w.start()
    time.sleep(0.1)  # writer is now inside its 1 s fsync
    t = time.perf_counter()
    hits = c.search(vecs(1)[0], k=5, flt={"g": 0})
    assert time.perf_counter() - t < 0.3
    assert len(hits) == 5 and all(h["metadata"]["g"] == 0 for h in hits)
    w.join()


def test_filtered_search_does_not_wait_for_snapshot(tmp_path, monkeypatch):
    c = Collection(str(tmp_path / "c"), D)
    c.upsert(list(range(50)), vecs(50), [{"g": i % 2} for i in range(50)])
    real = collmod._fsync_file
    monkeypatch.setattr(collmod, "_fsync_file", lambda p: (time.sleep(0.5), real(p)))
    s = threading.Thread(target=c.snapshot)
    s.start()
    time.sleep(0.1)
    t = time.perf_counter()
    assert len(c.search(vecs(1)[0], k=5, flt={"g": 1})) == 5
    assert time.perf_counter() - t < 0.3
    s.join()


# ---------------------------------------------------------------- filters
def test_bool_and_int_filter_values_do_not_collide(tmp_path):
    c = Collection(str(tmp_path / "c"), D)
    c.upsert([1, 2, 3, 4], vecs(4),
             [{"f": True}, {"f": 1}, {"f": 1.0}, {"f": False}])
    q = vecs(1)[0]
    assert {h["id"] for h in c.search(q, k=10, flt={"f": True})} == {1}
    assert {h["id"] for h in c.search(q, k=10, flt={"f": 1})} == {2, 3}  # numbers match by value
    assert {h["id"] for h in c.search(q, k=10, flt={"f": 0})} == set()
    assert {h["id"] for h in c.search(q, k=10, flt={"f": {"$in": [False, 1]}})} == {2, 3, 4}
    c.close()
    # and the same after recovery rebuilds the inverted index
    c2 = Collection(str(tmp_path / "c"))
    assert {h["id"] for h in c2.search(q, k=10, flt={"f": True})} == {1}


def test_unhashable_filter_values_are_rejected(tmp_path):
    c = Collection(str(tmp_path / "c"), D)
    c.upsert([1], vecs(1), [{"f": 1}])
    with pytest.raises(FilterError):
        c.search(vecs(1)[0], flt={"f": {"$in": [[1]]}})
    with pytest.raises(FilterError):
        c.search(vecs(1)[0], flt={"f": {"$in": [{"a": 1}]}})


# ---------------------------------------------------------------- API validation
@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("MVDB_DATA", str(tmp_path / "data"))
    from minivectordb.server import app

    with TestClient(app, raise_server_exceptions=False) as c:
        c.post("/collections", json={"name": "t", "dim": 3})
        c.post("/collections/t/upsert", json={"items": [{"id": 1, "vector": [1, 0, 0]}]})
        yield c


def test_api_rejects_ids_outside_int64(client):
    big = 2**70
    assert client.post("/collections/t/upsert",
                       json={"items": [{"id": big, "vector": [1, 0, 0]}]}).status_code == 422
    assert client.post("/collections/t/delete", json={"ids": [big]}).status_code == 422
    assert client.get(f"/collections/t/items/{big}").status_code == 422
    assert client.post("/collections/t/upsert",
                       json={"items": [{"id": 2**63 - 1, "vector": [1, 0, 0]}]}).status_code == 200


def test_api_rejects_nan(client):
    r = client.post("/collections/t/search", content='{"vector": [NaN, 0, 0], "k": 1}',
                    headers={"content-type": "application/json"})
    assert r.status_code == 422
    r = client.post("/collections/t/upsert",
                    content='{"items": [{"id": 5, "vector": [1, 0, 0], "metadata": {"x": NaN}}]}',
                    headers={"content-type": "application/json"})
    assert r.status_code == 422
    assert client.get("/collections/t/items/5").status_code == 404  # nothing was written


def test_api_rejects_bad_filter_values(client):
    r = client.post("/collections/t/search",
                    json={"vector": [1, 0, 0], "filter": {"f": {"$in": [[1]]}}})
    assert r.status_code == 422


# ---------------------------------------------------------------- group commit
def test_group_commit_shares_fsyncs_and_keeps_order(tmp_path, monkeypatch):
    monkeypatch.setattr(walmod, "durable_sync", slow_sync(0.02))
    p = str(tmp_path / "c")
    c = Collection(p, D)
    X = vecs(64)
    n_threads, per_thread = 8, 20

    def writer(t):
        for i in range(per_thread):
            # every thread also overwrites id 0, so order matters for the final state
            c.upsert([t * 1000 + i + 1, 0], X[[i, (t + i) % 64]], [{"t": t}, {"last": t * 1000 + i}])

    ts = [threading.Thread(target=writer, args=(t,)) for t in range(n_threads)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    writes = n_threads * per_thread
    assert c.wal.syncs < writes / 2  # many writes per fsync, not one each
    live = {i: (c.get(i)["vector"], c.get(i)["metadata"]) for i in c.index.ids().tolist()}
    c.close()

    # Replaying the WAL must give exactly the state readers saw (same order).
    c2 = Collection(p)
    assert len(c2) == len(live) == writes + 1
    for i, (v, m) in live.items():
        np.testing.assert_allclose(c2.get(i)["vector"], v)
        assert c2.get(i)["metadata"] == m


def test_write_is_not_visible_before_it_is_durable(tmp_path, monkeypatch):
    c = Collection(str(tmp_path / "c"), D)
    monkeypatch.setattr(walmod, "durable_sync", slow_sync(0.5))
    w = threading.Thread(target=c.upsert, args=([42], vecs(1)))
    w.start()
    time.sleep(0.1)
    assert c.get(42) is None  # logged, but fsync still running
    w.join()
    assert c.get(42) is not None


def test_failed_fsync_does_not_apply_the_write(tmp_path, monkeypatch):
    c = Collection(str(tmp_path / "c"), D)
    c.upsert([1], vecs(1))

    def boom(fd):
        raise OSError("disk on fire")

    monkeypatch.setattr(walmod, "durable_sync", boom)
    with pytest.raises(OSError):
        c.upsert([2], vecs(1))
    assert c.get(2) is None
    with pytest.raises(OSError):  # a failed fsync is never retried
        c.upsert([3], vecs(1))


# ---------------------------------------------------------------- compaction
def test_auto_compaction_reclaims_tombstones(tmp_path):
    p = str(tmp_path / "c")
    c = Collection(p, D, compact_ratio=0.2, compact_min_dead=50)
    X = vecs(100)
    c.upsert(list(range(100)), X)
    for _ in range(3):  # re-upserting the same ids leaves a tombstone each time
        c.upsert(list(range(100)), X)
        if c._compact_thread:
            c._compact_thread.join()
    assert c.index.slots_used() < 200  # would be 400 without compaction
    assert len(c) == 100
    np.testing.assert_allclose(c.get(7)["vector"], X[7], rtol=1e-6)
    c.close()
    assert len(Collection(p)) == 100


def test_writes_during_background_compaction_are_kept(tmp_path, monkeypatch):
    p = str(tmp_path / "c")
    c = Collection(p, D, compact_ratio=0)  # manual only
    c.upsert(list(range(300)), vecs(300))
    c.delete(list(range(150)))
    # Slow down the rebuild so the writes below land while it runs.
    real_new = c._new_index
    started = threading.Event()

    class Slow:
        def __init__(self, idx):
            self._idx = idx

        def add_batch(self, X, ids):
            started.set()
            time.sleep(0.5)
            self._idx.add_batch(X, ids)

        def __getattr__(self, name):
            return getattr(self._idx, name)

        def __len__(self):
            return len(self._idx)

        def __contains__(self, i):
            return i in self._idx

    monkeypatch.setattr(c, "_new_index", lambda: Slow(real_new()))
    assert c.compact(background=True)["status"] == "started"
    started.wait()
    new = vecs(1)
    c.upsert([5000], new)   # during the rebuild
    c.delete([200])         # during the rebuild
    t = time.perf_counter()
    assert len(c.search(new[0], k=1)) == 1  # searches keep working too
    assert time.perf_counter() - t < 0.2
    c._compact_thread.join()
    assert isinstance(c.index, Slow) and c.index.slots_used() == 151  # 150 rebuilt + 5000; 200 is a fresh tombstone
    assert c.get(5000) is not None and c.get(200) is None and len(c) == 150
    c.close()
    c2 = Collection(p)
    assert c2.get(5000) is not None and c2.get(200) is None and len(c2) == 150


# ---------------------------------------------------------------- snapshot integrity
def test_index_file_checksum_detects_bit_flip(tmp_path):
    idx = HNSWIndex(D)
    idx.add_batch(vecs(500), np.arange(500))
    p = str(tmp_path / "i.bin")
    idx.save(p)
    data = bytearray(open(p, "rb").read())
    data[len(data) // 2] ^= 0x01  # one flipped bit somewhere in the vectors/graph
    open(p, "wb").write(bytes(data))
    with pytest.raises(RuntimeError, match="corrupted"):
        HNSWIndex.load(p)


def test_index_file_with_bad_length_is_rejected_without_huge_alloc(tmp_path):
    idx = HNSWIndex(D)
    idx.add_batch(vecs(10), np.arange(10))
    p = str(tmp_path / "i.bin")
    idx.save(p)
    data = bytearray(open(p, "rb").read())
    header = 8 + 4 + 6 * 4  # magic, version, dim, metric, M, efc, max_level, entry
    data[header:header + 8] = (2**60).to_bytes(8, "little")  # absurd length of data_
    open(p, "wb").write(bytes(data))
    with pytest.raises(RuntimeError, match="corrupted|truncated"):
        HNSWIndex.load(p)


def test_corrupted_snapshot_fails_loudly(tmp_path):
    p = str(tmp_path / "c")
    c = Collection(p, D)
    c.upsert(list(range(100)), vecs(100))
    seq = c.snapshot()
    c.close()
    f = os.path.join(p, f"snap-{seq:06d}", "index.bin")
    data = bytearray(open(f, "rb").read())
    data[100] ^= 0xFF
    open(f, "wb").write(bytes(data))
    with pytest.raises(RuntimeError, match="corrupted"):
        Collection(p)
