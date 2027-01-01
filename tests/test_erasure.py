"""Delete means delete: attack copies of the data folder with the current keys."""
import os
import shutil
import signal
import threading

import numpy as np
import pytest
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from minivectordb import _core, keytree, sealed
from minivectordb.collection import Database, KeysMissing
from minivectordb.keytree import FANOUT, KeyStoreError, KeyTree
from minivectordb.sealed import SealedCollection

D = 16
NAME = "Zyxwena Quillfeather"


def vecs(n, seed=0):
    return np.random.default_rng(seed).standard_normal((n, D)).astype(np.float32)


def make(tmp_path, n=300, **kw):
    c = SealedCollection(str(tmp_path / "data"), str(tmp_path / "keys"), D, **kw)
    if n:
        c.upsert(list(range(n)), vecs(n), [{"name": f"p{i}"} for i in range(n)],
                 [f"note about person {i}" for i in range(n)])
    return c


def reopen(tmp_path, **kw):
    return SealedCollection(str(tmp_path / "data"), str(tmp_path / "keys"), **kw)


def crash(c):
    """Drop the process state without a clean close. The OS would release the lock."""
    c._closed = True
    c.wal._closed = True
    c.keys.close()


def blobs(path):
    out = b""
    for d, _, fs in os.walk(path):
        for f in fs:
            out += open(os.path.join(d, f), "rb").read()
    return out


def openable(data_copy, keys: KeyTree, dim=D):
    """Every record in a copy of the data folder that the current keys can open."""
    from minivectordb import wal
    found = []
    for d, _, fs in os.walk(data_copy):
        for f in fs:
            p = os.path.join(d, f)
            if f == "records.bin":
                payloads = SealedCollection._read_records(p)
            elif f.startswith("wal-"):
                payloads = wal.scan(p)[0]
            else:
                continue
            for pl in payloads:
                key = keys.key(sealed.HEAD.unpack_from(pl)[1]) if pl[:1] == b"E" else None
                if key:
                    found.append(sealed.unseal(key, pl, dim))
    return found


# ------------------------------------------------------------------ files
def test_no_plaintext_on_disk_even_before_delete(tmp_path):
    c = make(tmp_path, 0)
    v = vecs(1)
    c.upsert([7], v, [{"name": NAME}], ["her secret diagnosis"])
    c.snapshot()
    c.upsert([8], v, [{"name": NAME}])
    raw = blobs(tmp_path)
    assert NAME.encode() not in raw and b"diagnosis" not in raw
    assert not any(v[0, i : i + 2].tobytes() in raw for i in range(D - 1))
    c.close()


@pytest.mark.parametrize("snapshot_first", [False, True])
def test_old_copy_of_data_cannot_revive_a_delete(tmp_path, snapshot_first):
    c = make(tmp_path)
    if snapshot_first:
        c.snapshot()
    shutil.copytree(tmp_path / "data", tmp_path / "backup")
    assert len({r[0] for r in openable(tmp_path / "backup", c.keys)}) == 300  # the attack works on live data
    assert c.delete([42, 42, 9999]) == 1
    ids = {r[0] for r in openable(tmp_path / "backup", c.keys)}
    assert ids == set(range(300)) - {42}
    assert 42 not in {r[0] for r in openable(tmp_path / "data", c.keys)}
    c.close()

    # Restoring the backup brings back everyone else.
    shutil.rmtree(tmp_path / "data")
    shutil.copytree(tmp_path / "backup", tmp_path / "data")
    c = reopen(tmp_path)
    assert len(c) == 299 and c.get(42) is None and c.recovery["unreadable_records"] == 1
    assert c.get(41)["document"] == "note about person 41"
    np.testing.assert_allclose(c.get(41)["vector"], vecs(300)[41])
    c.upsert([42], vecs(1, 5))  # and the id can be used again
    assert c.get(42)["metadata"] == {}
    c.close()


def test_update_destroys_old_version(tmp_path):
    c = make(tmp_path, 10)
    shutil.copytree(tmp_path / "data", tmp_path / "backup")
    c.upsert([3, 3], vecs(2, 1), [{"v": 1}, {"v": 2}])  # twice in one batch
    assert c.get(3)["metadata"] == {"v": 2} and c.get(3)["document"] is None
    assert 3 not in {r[0] for r in openable(tmp_path / "backup", c.keys)}
    assert [r[2] for r in openable(tmp_path / "data", c.keys) if r[0] == 3] == [{"v": 2}]
    crash(c)
    c = reopen(tmp_path)
    assert len(c) == 10 and c.get(3)["metadata"] == {"v": 2}
    c.close()


def test_old_graph_unreadable_after_delete(tmp_path):
    c = make(tmp_path)
    c.snapshot()
    g = str(tmp_path / "data" / "snap-000001" / "graph.bin")
    assert c._read_graph(g) is not None
    c.delete([1])
    assert c._read_graph(g) is None
    crash(c)
    c = reopen(tmp_path)
    assert c.recovery["graph"] == "rebuilt" and len(c) == 299
    c.close()  # a clean close saves a fresh graph
    c = reopen(tmp_path)
    assert c.recovery["graph"] == "loaded" and len(c) == 299
    X = vecs(300)
    assert all(c.search(X[i], k=1)[0]["id"] == i for i in range(2, 300, 7))
    c.close()


def test_inserts_keep_the_saved_graph(tmp_path):
    c = make(tmp_path)
    c.snapshot()
    c.upsert(list(range(300, 3000)), vecs(2700, 2))  # reserves more keys, deletes nothing
    crash(c)
    c = reopen(tmp_path)
    assert c.recovery["graph"] == "loaded" and len(c) == 3000
    c.close()


def test_damaged_record_is_an_error_not_a_delete(tmp_path):
    c = make(tmp_path, 5)
    slot = c._slots[2]
    p = sealed.payload(sealed.seal(os.urandom(32), slot, 2, vecs(1)[0], {}, None))
    with pytest.raises(RuntimeError, match="damaged"):
        c._open_record(p)
    c.close()


def test_compaction_and_concurrent_deletes(tmp_path):
    c = make(tmp_path, 2000, compact_min_dead=100)
    X = vecs(2000)
    c.snapshot()
    shutil.copytree(tmp_path / "data", tmp_path / "backup")
    errors = []

    def work(t):
        try:
            for i in range(t, 1000, 8):
                assert c.delete([i]) == 1
                assert c.keys.key(slots[i]) is None  # gone before the acknowledgement
                if i % 5 == 0:
                    c.upsert([i], X[i : i + 1], [{"again": True}])
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    slots = dict(c._slots)
    ts = [threading.Thread(target=work, args=(t,)) for t in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errors
    expect = {i for i in range(1000) if i % 5 == 0} | set(range(1000, 2000))
    c.close()
    c = reopen(tmp_path)
    assert set(c.index.ids().tolist()) == expect
    assert {r[0] for r in openable(tmp_path / "backup", c.keys)} == set(range(1000, 2000))
    assert c.get(5)["metadata"] == {"again": True}
    c.close()


# ------------------------------------------------------------------ crashes
class Crash(BaseException):
    pass


def test_crash_at_every_step_of_a_delete_and_an_update(tmp_path, monkeypatch):
    """Stop at the n-th disk operation, for every n. The record is then either
    fully there or gone for good, others are untouched, and once a delete was
    acknowledged no copy opens."""
    real_write, real_sync = keytree._pwrite, keytree.durable_sync
    counter = {"n": 0, "stop": None}

    def step():
        counter["n"] += 1
        if counter["n"] == counter["stop"]:
            raise Crash

    def pwrite(fd, data, off):
        step()
        real_write(fd, data, off)

    def sync(fd):
        step()
        real_sync(fd)

    from minivectordb import wal
    base = make(tmp_path, 250)
    base.snapshot()
    base.close()
    X = vecs(250)
    n_acked = 0
    for op in ("delete", "update"):
        stop = 1
        while True:
            root = tmp_path / f"{op}{stop}"
            shutil.copytree(tmp_path / "data", root / "data")
            shutil.copytree(tmp_path / "keys", root / "keys")
            c = reopen(root)
            old_slot = c._slots[9]
            shutil.copytree(root / "data", root / "backup")
            monkeypatch.setattr(keytree, "_pwrite", pwrite)
            monkeypatch.setattr(keytree, "durable_sync", sync)
            monkeypatch.setattr(wal, "durable_sync", sync)
            counter.update(n=0, stop=stop)
            acked = False
            try:
                if op == "delete":
                    c.delete([9])
                else:
                    c.upsert([9], X[9:10] + 1, [{"new": True}])
                acked = True
            except Crash:
                pass
            monkeypatch.undo()
            crash(c)
            c = reopen(root)
            assert len(c) in ((249, 250) if op == "delete" else (250,)), (op, stop)
            assert all(c.get(i) is not None for i in range(250) if i != 9)
            item = c.get(9)
            if op == "update":  # old or new version, never neither
                assert item["metadata"] in ({"name": "p9"}, {"new": True})
            revived = 9 in {r[0] for r in openable(root / "backup", c.keys)}
            assert revived == (item is not None and item["metadata"] == {"name": "p9"}), (op, stop)
            if acked:
                assert c.keys.key(old_slot) is None and not revived
            c.close()
            shutil.rmtree(root)
            if acked:
                n_acked += 1
                break
            stop += 1
        assert stop > 8  # it really did stop at many different points
    assert n_acked == 2


# ------------------------------------------------------------------ key tree
def test_key_tree_erases_through_the_root(tmp_path):
    p = str(tmp_path / "k")
    t = KeyTree(p, create=True)
    slots = t.allocate(2500)
    keys = [t.key(s) for s in slots]
    assert len(set(keys)) == 2500
    before = open(p + "/pages.db", "rb").read()
    old_root = t._root
    t.destroy([slots[7]])
    assert t.key(slots[7]) is None and t.key(slots[8]) == keys[8]
    assert old_root.key not in open(p + "/root.bin", "rb").read()
    # The old root page is still openable with the old root key: proof that the
    # overwrite above is what protects us, and that nothing else does.
    raw = before[old_root.page * 4096 :][: keytree.NODE + 16]
    AESGCM(old_root.key).decrypt(keytree.NONCE, raw, keytree._aad(0, 0))
    with pytest.raises(InvalidTag):
        AESGCM(t._root.key).decrypt(keytree.NONCE, raw, keytree._aad(0, 0))
    t.close()
    t = KeyTree(p)
    assert t.key(slots[7]) is None and [t.key(s) for s in slots[8:]] == keys[8:]
    assert t.allocate(1)[0] >= 2500  # slots are never reused
    t.close()


def test_pages_are_reused_and_empty_leaves_dropped(tmp_path):
    t = KeyTree(str(tmp_path / "k"), create=True)
    slots = t.allocate(1000)
    size = os.path.getsize(tmp_path / "k" / "pages.db")
    for s in slots[: 3 * FANOUT]:
        t.destroy([s])
    assert os.path.getsize(tmp_path / "k" / "pages.db") <= size + 5 * keytree.PAGE
    assert (keytree.DEPTH - 1, 0) not in t._nodes
    t.close()


def test_key_folder_is_locked_and_required(tmp_path):
    c = make(tmp_path, 3)
    with pytest.raises(KeyStoreError):
        reopen(tmp_path)
    c.close()
    shutil.rmtree(tmp_path / "keys")
    with pytest.raises(KeysMissing):
        reopen(tmp_path)


# ------------------------------------------------------------------ database
def test_drop_then_restore_does_not_block_others(tmp_path):
    db = Database(str(tmp_path / "db"))
    for n in ("a", "b"):
        db.create(n, D).upsert([1], vecs(1), [{"name": NAME}])
    shutil.copytree(tmp_path / "db" / "a", tmp_path / "a-backup")
    db.drop("a")
    assert not (tmp_path / "db-keys" / "a").exists()
    db.close()
    shutil.copytree(tmp_path / "a-backup", tmp_path / "db" / "a")
    db = Database(str(tmp_path / "db"))
    assert list(db.collections) == ["b"] and list(db.unreadable) == ["a"]
    with pytest.raises(KeyError):
        db.create("a", D)
    db.drop("a")
    db.create("a", D)
    db.close()


def test_crash_during_drop_is_finished_on_start(tmp_path):
    db = Database(str(tmp_path / "db"))
    db.create("a", D).upsert([1], vecs(1))
    db.close()
    (tmp_path / "db" / "a" / "DROPPING").touch()
    db = Database(str(tmp_path / "db"))
    assert not db.collections and not (tmp_path / "db" / "a").exists()


# ------------------------------------------------------------------ index
def test_erase_wipes_vector_and_keeps_recall(tmp_path):
    rng = np.random.default_rng(0)
    n = 5000
    X = rng.standard_normal((n, D)).astype(np.float32)
    idx = _core.HNSWIndex(D, "l2")
    idx.add_batch(X, np.arange(n))
    gone = rng.permutation(n)[: int(n * 0.3)]
    for part in np.array_split(gone, 20):
        assert idx.erase(part) == len(part)
    assert idx.erase(gone) == 0
    live = np.setdiff1d(np.arange(n), gone)
    fresh = _core.HNSWIndex(D, "l2")
    fresh.add_batch(X[live], live)
    Q = rng.standard_normal((300, D)).astype(np.float32)
    truth, _ = fresh.search_exact_batch(Q, 10)

    def recall(i):
        got, _ = i.search_batch(Q, 10, 64)
        return np.mean([len(set(a) & set(b)) / 10 for a, b in zip(got, truth)])

    assert recall(idx) > recall(fresh) - 0.02
    idx.save(str(tmp_path / "i.bin"))  # the raw in-memory arrays
    raw = open(tmp_path / "i.bin", "rb").read()
    assert X[live[0]].tobytes() in raw
    assert not any(X[g].tobytes() in raw for g in gone[:200])
    back = _core.HNSWIndex.load(str(tmp_path / "i.bin"))
    assert len(back) == len(live)


def test_replaced_vector_is_purged_and_graph_round_trips():
    X = vecs(400)
    idx = _core.HNSWIndex(D, "cosine")
    idx.add_batch(X, np.arange(400))
    idx.add(X[5] * -1, 5)
    with pytest.raises(RuntimeError):
        idx.graph_bytes()
    idx.erase([])
    ids, V = idx.export_live()
    back = _core.HNSWIndex.from_graph(idx.graph_bytes(), V, ids, "cosine", 16, 200)
    for q in X[:50]:
        np.testing.assert_array_equal(back.search(q, 5)[0], idx.search(q, 5)[0])
    idx.erase(np.arange(400))
    assert len(idx) == 0 and idx.slots_used() == 0
    idx.add(X[0], 1)
    assert idx.search(X[0], 1)[0][0] == 1


# ------------------------------------------------------------------ migration and API
def test_migrate_plain_collection(tmp_path):
    from minivectordb.migrate import migrate

    root = str(tmp_path / "db")
    db = Database(root)
    X = vecs(50)
    c = db.create("old", D, "cosine", erasable=False)
    c.upsert(list(range(50)), X, [{"name": NAME}] * 50)
    c.delete([3])
    want = [h["id"] for h in c.search(X[0], k=5)]
    db.close()
    assert NAME.encode() in blobs(root)
    assert migrate(root, "old") == 49
    assert NAME.encode() not in blobs(tmp_path)
    db = Database(root)
    c = db.collections["old"]
    assert isinstance(c, SealedCollection) and len(c) == 49 and c.get(7)["metadata"] == {"name": NAME}
    assert [h["id"] for h in c.search(X[0], k=5)] == want
    db.close()
    with pytest.raises(SystemExit):
        migrate(root, "old")


def test_api(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setenv("MVDB_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("MVDB_KEYS", str(tmp_path / "k"))
    from minivectordb.server import app

    with TestClient(app) as h:
        assert h.post("/collections", json={"name": "a", "dim": 2}).json()["format"] == "sealed"
        h.post("/collections", json={"name": "p", "dim": 2, "erasable": False})
        item = {"id": 1, "vector": [1, 0], "document": "hello"}
        assert h.post("/collections/p/upsert", json={"items": [item]}).status_code == 422
        items = [{**item, "id": i} for i in (-5, 1, 9)]
        assert h.post("/collections/a/upsert", json={"items": items}).status_code == 200
        assert h.get("/collections/a/items/1").json()["document"] == "hello"
        page = h.get("/collections/a/items", params={"limit": 2}).json()["items"]
        assert [i["id"] for i in page] == [-5, 1]
        assert [i["id"] for i in h.get("/collections/a/items", params={"after": 1}).json()["items"]] == [9]
        assert h.post("/collections/a/delete", json={"ids": [1, 2]}).json() == {"deleted": 1}
        assert h.delete("/collections/a").status_code == 200
    assert not (tmp_path / "k" / "a").exists()
