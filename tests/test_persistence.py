import os

import numpy as np
import pytest

from minivectordb.collection import Collection, FilterError
from minivectordb import wal as walmod

D = 8
rng = np.random.default_rng(0)


def vecs(n):
    return rng.standard_normal((n, D)).astype(np.float32)


def test_wal_replay_restores_state(tmp_path):
    p = str(tmp_path / "c")
    c = Collection(p, D)
    X = vecs(100)
    c.upsert(list(range(100)), X, [{"even": i % 2 == 0} for i in range(100)])
    c.delete([3, 4, 5])
    c.close()  # no snapshot: everything must come back from the WAL

    c2 = Collection(p)
    assert len(c2) == 97 and c2.recovery == {"snapshot": 0, "wal_records": 103, "wal_torn_bytes": 0}
    np.testing.assert_allclose(c2.get(10)["vector"], X[10])
    assert c2.get(4) is None
    assert c2.get(10)["metadata"] == {"even": True}


def test_torn_wal_tail_is_dropped(tmp_path):
    p = str(tmp_path / "c")
    c = Collection(p, D)
    c.upsert([1, 2], vecs(2))
    c.close()
    wal_file = os.path.join(p, "wal-000000.log")
    good = os.path.getsize(wal_file)
    torn = walmod.HEADER.pack(100, 0) + b"x" * 30  # crash in the middle of a record
    with open(wal_file, "ab") as f:
        f.write(torn)
    c2 = Collection(p)
    assert len(c2) == 2 and c2.recovery["wal_torn_bytes"] == len(torn)
    assert os.path.getsize(wal_file) == good  # tail cut off
    c2.upsert([3], vecs(1))  # and the log is still appendable
    c2.close()
    assert len(Collection(p)) == 3


def test_corrupted_record_stops_replay(tmp_path):
    p = str(tmp_path / "c")
    c = Collection(p, D)
    c.upsert([1], vecs(1))
    c.upsert([2], vecs(1))
    c.close()
    wal_file = os.path.join(p, "wal-000000.log")
    data = bytearray(open(wal_file, "rb").read())
    data[-3] ^= 0xFF  # flip bits inside the second record
    open(wal_file, "wb").write(bytes(data))
    c2 = Collection(p)
    assert 1 in c2.index and 2 not in c2.index


def test_snapshot_then_wal(tmp_path):
    p = str(tmp_path / "c")
    c = Collection(p, D, metric="cosine")
    X = vecs(300)
    c.upsert(list(range(200)), X[:200])
    assert c.snapshot() == 1
    c.upsert(list(range(200, 300)), X[200:])
    c.delete([0])
    c.close()
    assert sorted(os.listdir(p)) == ["CURRENT", "config.json", "snap-000001", "wal-000001.log"]

    c2 = Collection(p)
    assert len(c2) == 299
    assert c2.recovery == {"snapshot": 1, "wal_records": 101, "wal_torn_bytes": 0}
    assert c2.search(X[250], k=1)[0]["id"] == 250


def test_crash_mid_snapshot_uses_old_state(tmp_path):
    p = str(tmp_path / "c")
    c = Collection(p, D)
    c.upsert(list(range(50)), vecs(50))
    c.close()
    # Simulate a crash after snap-000001 was written but before CURRENT moved.
    os.makedirs(os.path.join(p, "snap-000001"))
    open(os.path.join(p, "snap-000001", "index.bin"), "wb").write(b"garbage")
    open(os.path.join(p, "wal-000001.log"), "wb").close()
    c2 = Collection(p)
    assert len(c2) == 50
    assert sorted(os.listdir(p)) == ["config.json", "wal-000000.log"]


def test_auto_snapshot_by_wal_size(tmp_path):
    c = Collection(str(tmp_path / "c"), D, snapshot_wal_bytes=2000)
    for i in range(40):
        c.upsert([i], vecs(1))
    assert c.snap_seq >= 1 and c.wal.size < 2000
    c.close()
    assert len(Collection(str(tmp_path / "c"))) == 40


def test_compact_drops_tombstones(tmp_path):
    c = Collection(str(tmp_path / "c"), D)
    X = vecs(200)
    c.upsert(list(range(200)), X)
    c.delete(list(range(100)))
    assert c.compact() == {"status": "done", "slots_before": 200, "slots_after": 100}
    assert c.search(X[150], k=1)[0]["id"] == 150


def test_metadata_filters(tmp_path):
    c = Collection(str(tmp_path / "c"), D)
    X = vecs(1000)
    meta = [{"lang": ["en", "de", "fr"][i % 3], "year": 2020 + i % 5} for i in range(1000)]
    c.upsert(list(range(1000)), X, meta)
    hits = c.search(X[0], k=20, flt={"lang": "de"})
    assert hits and all(h["metadata"]["lang"] == "de" for h in hits)
    hits = c.search(X[0], k=50, flt={"lang": {"$in": ["en", "fr"]}, "year": 2021})
    assert hits and all(h["metadata"]["lang"] in ("en", "fr") and h["metadata"]["year"] == 2021 for h in hits)
    assert c.search(X[0], k=5, flt={"lang": "jp"}) == []
    c.upsert([1], X[1:2], [{"lang": "jp"}])  # metadata changes reach the filter index
    assert [h["id"] for h in c.search(X[0], k=5, flt={"lang": "jp"})] == [1]
    c.delete([1])
    assert c.search(X[0], k=5, flt={"lang": "jp"}) == []
    with pytest.raises(FilterError):
        c.search(X[0], flt={"year": {"$gt": 2020}})


def test_rejects_bad_vectors(tmp_path):
    c = Collection(str(tmp_path / "c"), D)
    with pytest.raises(ValueError):
        c.upsert([1], np.zeros((1, D + 1)))
    with pytest.raises(ValueError):
        c.upsert([1], np.full((1, D), np.nan))
    assert c.wal.records == 0  # nothing invalid reaches the log
