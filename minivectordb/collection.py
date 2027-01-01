"""A collection = one HNSW index + metadata + its own WAL and snapshots.

On-disk layout of a collection directory:
    config.json          dim, metric, M, ef_construction (written once)
    CURRENT              name of the live snapshot, e.g. "snap-000003" (or absent)
    snap-000003/         index.bin + metadata.json
    wal-000003.log       every write made after snap-000003 was taken

Write path (group commit):
    1. under the write lock: take a ticket and append the records to the WAL
       (no fsync yet), so WAL order = ticket order
    2. without any lock: wait until the WAL is fsynced up to our records. One
       fsync covers every writer that is waiting at that moment.
    3. apply to index + metadata strictly in ticket order, then acknowledge
    A write is never visible before it is durable, and replay after a crash
    applies records in the same order they were applied live.
Recovery:     load the snapshot CURRENT points to, replay its WAL on top
Snapshot:     wait until every ticketed write is applied, save to snap-N.tmp,
              rename to snap-N, open wal-N, then atomically switch CURRENT to
              snap-N, then delete the old snapshot and WAL. A crash at any step
              leaves CURRENT pointing at a complete snapshot plus a WAL that
              holds everything after it.
Compaction:   rebuild the graph from live vectors in the background while
              writes continue, replay the writes that happened meanwhile, swap,
              snapshot. Starts automatically once tombstones pass a threshold.
"""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import threading
from collections import defaultdict

import numpy as np

from . import wal as walmod
from .wal import durable_sync
from ._core import HNSWIndex

log = logging.getLogger("minivectordb")

Scalar = (str, int, float, bool)
INT64_MIN, INT64_MAX = -(2**63), 2**63 - 1


def _fsync_dir(path: str) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_atomic(path: str, data: bytes) -> None:
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        durable_sync(f.fileno())
    os.replace(tmp, path)
    _fsync_dir(os.path.dirname(path))


def _fsync_file(path: str) -> None:
    with open(path, "rb") as f:
        durable_sync(f.fileno())


def _check_id(i) -> int:
    if isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer)):
        raise ValueError(f"id must be an integer, got {i!r}")
    i = int(i)
    if not INT64_MIN <= i <= INT64_MAX:
        raise ValueError(f"id {i} does not fit in a signed 64-bit integer")
    return i


def _key(v):
    """Inverted-index key. In Python True == 1 == 1.0 and they hash the same,
    so without this {"flag": true} would also match flag=1. Numbers still
    compare by value (1 matches 1.0), like JSON."""
    return ("bool", v) if isinstance(v, bool) else v


class FilterError(ValueError):
    pass


class KeysMissing(RuntimeError):
    """The keys of a collection are missing, were destroyed, or belong to another one."""


class Collection:
    FORMAT = "plain"

    def __init__(self, path: str, dim: int | None = None, metric: str = "l2", M: int = 16,
                 ef_construction: int = 200, fsync: str = "always",
                 snapshot_wal_bytes: int = 256 << 20,
                 compact_ratio: float = 0.2, compact_min_dead: int = 1000):
        self.path = path
        self.fsync = fsync
        self.snapshot_wal_bytes = snapshot_wal_bytes
        # Auto-compact once dead slots are >= compact_min_dead AND more than
        # compact_ratio of all slots. compact_ratio=0 disables it.
        self.compact_ratio = compact_ratio
        self.compact_min_dead = compact_min_dead
        os.makedirs(path, exist_ok=True)
        cfg_path = os.path.join(path, "config.json")
        if os.path.exists(cfg_path):
            with open(cfg_path) as f:
                self.config = json.load(f)
            if self.config.get("format", "plain") != self.FORMAT:
                raise ValueError(f"{path} is not a {self.FORMAT} collection")
        else:
            if dim is None:
                raise ValueError("dim is required for a new collection")
            self.config = {"dim": dim, "metric": metric, "M": M, "ef_construction": ef_construction,
                           **self._new_config()}
            _write_atomic(cfg_path, json.dumps(self.config).encode())
        self.dim = self.config["dim"]
        # Lock order: _wlock, then _turn, then _mlock.
        self._wlock = threading.Lock()        # ticket + WAL order; snapshots and compaction swaps
        self._turn = threading.Condition()    # whose turn it is to apply (guards the 3 fields below)
        self._next_ticket = 0                 # next ticket to hand out (written under _wlock + _turn)
        self._applied = 0                     # tickets applied so far
        self._waiting: dict[int, threading.Event] = {}  # ticket -> event set when it is its turn
        self._mlock = threading.Lock()        # metadata + inverted index (filtered searches read it)
        self._compact_log: list | None = None  # writes made while a compaction builds
        self._compact_thread: threading.Thread | None = None
        self._closed = False
        self._recover()

    def _new_config(self) -> dict:
        """Extra fields for config.json of a new collection."""
        return {}

    # ------------------------------------------------------------ recovery
    def _new_index(self) -> HNSWIndex:
        c = self.config
        return HNSWIndex(c["dim"], c["metric"], M=c["M"], ef_construction=c["ef_construction"])

    def _recover(self) -> None:
        cur = os.path.join(self.path, "CURRENT")
        self.snap_seq = 0
        if os.path.exists(cur):
            name = open(cur).read().strip()
            self.snap_seq = int(name.split("-")[1])
            snap = os.path.join(self.path, name)
            self._load_snapshot(snap)
        else:
            self.index = self._new_index()
            self.metadata = {}
        self._rebuild_inverted()

        self.wal = walmod.WAL(self._wal_path(self.snap_seq), self.dim, self.fsync)
        self.recovery = {"snapshot": self.snap_seq, "wal_records": len(self.wal.recovered),
                         "wal_torn_bytes": self.wal.truncated_bytes}
        self._replay(self.wal)
        self.wal.recovered = []
        self._cleanup_stale()

    def _load_snapshot(self, snap: str) -> None:
        self.index = HNSWIndex.load(os.path.join(snap, "index.bin"))
        with open(os.path.join(snap, "metadata.json")) as f:
            self.metadata = {int(k): v for k, v in json.load(f).items()}

    def _replay(self, records) -> None:
        for rec in records:
            if isinstance(rec, walmod.Upsert):
                self._apply_upsert(rec.id, rec.vector, rec.metadata)
            else:
                self._apply_delete(rec.id)

    def _wal_path(self, seq: int) -> str:
        return os.path.join(self.path, f"wal-{seq:06d}.log")

    def _cleanup_stale(self) -> None:
        """Remove snapshots/WALs left behind by a crash mid-snapshot."""
        keep = {f"snap-{self.snap_seq:06d}", f"wal-{self.snap_seq:06d}.log", "config.json", "CURRENT"}
        for name in os.listdir(self.path):
            if (name.startswith("snap-") or name.startswith("wal-")) and name not in keep:
                p = os.path.join(self.path, name)
                shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)

    # ------------------------------------------------------------ metadata
    def _rebuild_inverted(self) -> None:
        # field -> value -> set of ids. Makes equality filters O(matches).
        self.inverted: dict[str, dict] = defaultdict(lambda: defaultdict(set))
        for id_, meta in self.metadata.items():
            self._index_meta(id_, meta)

    def _index_meta(self, id_: int, meta: dict) -> None:
        for k, v in meta.items():
            if isinstance(v, Scalar):
                self.inverted[k][_key(v)].add(id_)

    def _unindex_meta(self, id_: int) -> None:
        for k, v in self.metadata.get(id_, {}).items():
            if isinstance(v, Scalar):
                s = self.inverted[k][_key(v)]
                s.discard(id_)
                if not s:
                    del self.inverted[k][_key(v)]

    def _apply_upsert(self, id_: int, vec: np.ndarray, meta: dict) -> None:
        self.index.add(vec, id_)
        if self._compact_log is not None:
            self._compact_log.append((id_, vec))
        self._unindex_meta(id_)
        if meta:
            self.metadata[id_] = meta
            self._index_meta(id_, meta)
        else:
            self.metadata.pop(id_, None)

    def _apply_delete(self, id_: int) -> bool:
        self._unindex_meta(id_)
        self.metadata.pop(id_, None)
        if self._compact_log is not None:
            self._compact_log.append((id_, None))
        return self.index.remove(id_)

    def _allowed(self, flt: dict) -> np.ndarray:
        """Filter syntax: {"field": value} or {"field": {"$in": [v1, v2]}}.
        Several fields are ANDed. Caller holds self._mlock."""
        result: set | None = None
        for field, cond in flt.items():
            if isinstance(cond, dict):
                if set(cond) != {"$in"} or not isinstance(cond["$in"], list):
                    raise FilterError(f"unsupported condition for {field!r}; use a value or {{'$in': [...]}}")
                values = cond["$in"]
            else:
                values = [cond]
            for v in values:
                if not isinstance(v, Scalar):
                    raise FilterError(f"filter values for {field!r} must be strings, numbers or booleans")
            by_val = self.inverted.get(field, {})
            ids = set().union(*(by_val.get(_key(v), set()) for v in values)) if values else set()
            result = ids if result is None else result & ids
            if not result:
                break
        return np.sort(np.fromiter(result or (), dtype=np.int64))  # index wants sorted ids

    # ------------------------------------------------------------ write path
    def _commit(self, records, apply, logged=None, finish=None):
        """Group commit: order + log under the write lock, fsync with no lock
        held (shared with other waiting writers), then apply in ticket order.

        `records` may be a function; it is then called under the write lock, so
        it sees every earlier write in log order. `logged()` runs under the same
        lock once the append worked. `finish()` runs after the write is
        applied and before it is acknowledged."""
        with self._wlock:
            if self._closed:
                raise RuntimeError("collection is closed")
            wal = self.wal
            end = wal.write(records() if callable(records) else records)  # raises before a ticket exists if it fails
            if logged is not None:
                logged()
            with self._turn:
                ticket = self._next_ticket
                self._next_ticket += 1
        synced = False
        try:
            wal.sync_to(end)
            synced = True
        finally:
            self._wait_turn(ticket)
            try:
                # If the fsync failed we must not make the write visible.
                if synced:
                    with self._mlock:
                        result = apply()
            finally:
                self._pass_turn()
        if finish is not None:
            finish()
        self._maintain()
        return result

    def _wait_turn(self, ticket: int) -> None:
        # One Event per waiting ticket, so finishing a write wakes exactly the
        # next writer instead of every waiting thread.
        with self._turn:
            if self._applied == ticket:
                return
            ev = self._waiting[ticket] = threading.Event()
        ev.wait()

    def _pass_turn(self) -> None:
        with self._turn:
            self._applied += 1
            ev = self._waiting.pop(self._applied, None)
            if self._applied == self._next_ticket:
                self._turn.notify_all()  # someone may be draining
        if ev is not None:
            ev.set()

    def _drain(self) -> None:
        """Wait until every ticketed write is applied. Caller holds _wlock, so
        no new tickets can be handed out meanwhile."""
        with self._turn:
            while self._applied != self._next_ticket:
                self._turn.wait()

    def _maintain(self) -> None:
        if self.wal.size >= self.snapshot_wal_bytes:
            with self._wlock:
                if self.wal.size >= self.snapshot_wal_bytes and not self._closed:
                    self._drain()
                    self._snapshot_locked()
        if self._compact_due():
            self.compact(background=True)

    def _compact_due(self) -> bool:
        if self.compact_ratio <= 0 or self._compact_log is not None:
            return False
        slots = self.index.slots_used()
        dead = slots - len(self.index)
        return dead >= self.compact_min_dead and dead > self.compact_ratio * slots

    # ------------------------------------------------------------ public API
    def _check_batch(self, ids, vectors, metadatas):
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != self.dim:
            raise ValueError(f"vectors must have shape (n, {self.dim})")
        if len(ids) != len(vectors):
            raise ValueError("ids and vectors differ in length")
        if not np.isfinite(vectors).all():
            raise ValueError("vectors contain NaN or inf")
        ids = [_check_id(i) for i in ids]
        metadatas = list(metadatas) if metadatas is not None else [None] * len(ids)
        if len(metadatas) != len(ids):
            raise ValueError("ids and metadatas differ in length")
        metadatas = [m or {} for m in metadatas]
        for m in metadatas:
            if not isinstance(m, dict):
                raise ValueError("metadata must be an object")
        return ids, vectors, metadatas

    def upsert(self, ids, vectors, metadatas=None) -> int:
        ids, vectors, metadatas = self._check_batch(ids, vectors, metadatas)
        # encode_upsert rejects NaN/inf in metadata (ValueError) before anything is logged
        records = [walmod.encode_upsert(i, v, m) for i, v, m in zip(ids, vectors, metadatas)]

        def apply():
            for i, v, m in zip(ids, vectors, metadatas):
                self._apply_upsert(i, v, m)
            return len(ids)

        return self._commit(records, apply)

    def delete(self, ids) -> int:
        """Returns how many of `ids` existed (and are now deleted)."""
        ids = [_check_id(i) for i in ids]
        if not ids:
            return 0
        # Log every requested id: whether it exists is decided at apply time,
        # in order with concurrent upserts. Deleting a missing id is a no-op.
        return self._commit([walmod.encode_delete(i) for i in ids],
                            lambda: sum(self._apply_delete(i) for i in ids))

    def search(self, vector, k: int = 10, ef: int = 64, flt: dict | None = None,
               exact: bool = False):
        q = np.ascontiguousarray(vector, dtype=np.float32)
        if q.shape != (self.dim,):
            raise ValueError(f"query must have {self.dim} dimensions")
        if not np.isfinite(q).all():
            raise ValueError("query contains NaN or inf")
        allowed = None
        if flt:
            # Only the short in-memory apply step holds this lock: never an
            # fsync, a snapshot or a compaction.
            with self._mlock:
                allowed = self._allowed(flt)
            if len(allowed) == 0:
                return []
        index = self.index  # compaction may swap it; keep a stable reference
        if exact:
            ids, dist = index.search_exact(q, k, allowed)
        else:
            ids, dist = index.search(q, k, ef, allowed)
        md = self.metadata
        return [{"id": int(i), "distance": float(d), "metadata": md.get(int(i), {})}
                for i, d in zip(ids, dist)]

    def get(self, id_: int):
        id_ = _check_id(id_)
        if id_ not in self.index:
            return None
        return {"id": id_, "vector": self.index.get(id_).tolist(), "metadata": self.metadata.get(id_, {})}

    def page(self, after: int | None, limit: int) -> list[dict]:
        ids = self.index.ids()
        if after is not None:
            ids = ids[ids > after]
        docs = getattr(self, "documents", {})
        out = []
        for i in np.sort(ids)[:limit].tolist():
            out.append({"id": i, "metadata": self.metadata.get(i, {}), "document": docs.get(i)})
        return out

    def __len__(self) -> int:
        return len(self.index)

    def stats(self) -> dict:
        slots = self.index.slots_used()
        return {**self.config, "count": len(self.index), "slots_used": slots,
                "tombstones": slots - len(self.index), "compacting": self._compact_log is not None,
                "index_bytes": self.index.memory_bytes(), "snapshot": self.snap_seq,
                "wal_bytes": self.wal.size, "wal_records": self.wal.records,
                "fsync": self.fsync, "recovery": self.recovery}

    # ------------------------------------------------------------ snapshots
    def snapshot(self) -> int:
        with self._wlock:
            self._drain()
            return self._snapshot_locked()

    def _snapshot_locked(self) -> int:
        """Caller holds _wlock and has drained pending writes."""
        seq = self.snap_seq + 1
        name = f"snap-{seq:06d}"
        tmp = os.path.join(self.path, name + ".tmp")
        final = os.path.join(self.path, name)
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        self._write_snapshot(tmp)
        for fn in os.listdir(tmp):
            _fsync_file(os.path.join(tmp, fn))
        _fsync_dir(tmp)
        os.rename(tmp, final)
        new_wal = walmod.WAL(self._wal_path(seq), self.dim, self.fsync)  # empty
        _fsync_dir(self.path)
        _write_atomic(os.path.join(self.path, "CURRENT"), name.encode())  # the commit point
        old_wal = self.wal
        self.wal, self.snap_seq = new_wal, seq
        old_wal.close()
        self._cleanup_stale()
        return seq

    def _write_snapshot(self, tmp: str) -> None:
        self.index.save(os.path.join(tmp, "index.bin"))
        with open(os.path.join(tmp, "metadata.json"), "w") as f:
            json.dump({str(k): v for k, v in self.metadata.items()}, f)

    # ------------------------------------------------------------ compaction
    @staticmethod
    def _settle(index: HNSWIndex) -> None:
        """Called after a run of changes. The sealed format purges tombstones here."""

    def compact(self, background: bool = False) -> dict:
        """Rebuild the graph from live vectors only (drops tombstones), then snapshot.

        The slow part (building the new graph) runs without the write lock, so
        writes and searches continue against the old index. Writes made during
        the build are recorded and replayed onto the new index before the swap.
        With background=True this returns at once and the work runs in a thread."""
        with self._wlock:
            if self._compact_log is not None or self._closed:
                return {"status": "already running" if self._compact_log is not None else "closed"}
            self._drain()
            before = self.index.slots_used()
            ids, X = self.index.export_live()
            self._compact_log = []

        def build() -> dict:
            try:
                fresh = self._new_index()
                if len(ids):
                    fresh.add_batch(X, ids)
                X.fill(0)  # a record deleted from now on must not survive in this copy
                with self._wlock:
                    self._drain()
                    for id_, vec in self._compact_log:
                        if vec is None:
                            fresh.remove(id_)
                        else:
                            fresh.add(vec, id_)
                    self._settle(fresh)
                    self.index = fresh
                    self._compact_log = None
                    if not self._closed:
                        self._snapshot_locked()
                return {"status": "done", "slots_before": before, "slots_after": fresh.slots_used()}
            finally:
                self._compact_log = None

        if background:
            self._compact_thread = threading.Thread(target=build, daemon=True, name="mvdb-compact")
            self._compact_thread.start()
            return {"status": "started", "slots_before": before}
        return build()

    def _before_close(self, save: bool) -> None:
        pass

    def close(self, save: bool = True) -> None:
        t = self._compact_thread
        if t is not None and t is not threading.current_thread():
            t.join()
        with self._wlock:
            if self._closed:
                return
            self._closed = True
            self._drain()
            self._before_close(save)
            self.wal.close()


DROPPING = "DROPPING"  # marker file: this collection is being dropped
KEYS_GONE = b"keys destroyed\n"  # its content once the keys are destroyed
NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class Database:
    """A directory of collections.

    New collections are erasable: every record is encrypted under its own key and
    a delete destroys that key (see sealed.py). `erasable=False` gives the plain
    format. Keys live in `keys_root`, by default "<root>-keys" next to the data.
    Back up `root`. Never back up `keys_root`.
    """

    def __init__(self, root: str, fsync: str = "always", keys_root: str | None = None):
        self.root, self.fsync = root, fsync
        self.keys_root = keys_root or os.path.abspath(root) + "-keys"
        os.makedirs(root, exist_ok=True)
        self._lock = threading.Lock()
        self.collections: dict[str, Collection] = {}
        self.unreadable: dict[str, str] = {}  # collections whose keys are gone
        for name in sorted(os.listdir(root)):
            path = os.path.join(root, name)
            if os.path.exists(os.path.join(path, DROPPING)):
                try:
                    self._finish_drop(name)  # crashed in the middle of a drop
                except KeysMissing as e:
                    log.warning("drop of collection %s is not finished: %s", name, e)
                    self.unreadable[name] = str(e)
            elif os.path.exists(os.path.join(path, "config.json")):
                try:
                    self.collections[name] = self._open(name)
                except KeysMissing as e:
                    # Happens when a backup brings back a dropped collection. The
                    # others must still start.
                    log.warning("collection %s cannot be read: %s", name, e)
                    self.unreadable[name] = str(e)

    def _open(self, name: str, erasable: bool | None = None, **kw) -> Collection:
        path = os.path.join(self.root, name)
        cfg = os.path.join(path, "config.json")
        if os.path.exists(cfg):
            with open(cfg) as f:
                erasable = json.load(f).get("format") == "sealed"
        if erasable:
            if os.environ.get("MVDB_KEYS_MOUNT_REQUIRED") == "1" and not os.path.ismount(self.keys_root):
                raise ValueError(f"mount a volume at {self.keys_root} first: without its keys an "
                                 "erasable collection cannot be read again")
            from .sealed import SealedCollection

            return SealedCollection(path, os.path.join(self.keys_root, name), fsync=self.fsync, **kw)
        return Collection(path, fsync=self.fsync, **kw)

    def create(self, name: str, dim: int, metric: str = "l2", M: int = 16,
               ef_construction: int = 200, erasable: bool = True) -> Collection:
        if not NAME_RE.match(name):
            raise ValueError("collection name must match [A-Za-z0-9_-]{1,64}")
        if metric not in ("l2", "cosine"):
            raise ValueError("metric must be 'l2' or 'cosine'")
        if not (1 <= dim <= 4096):
            raise ValueError("dim must be between 1 and 4096")
        with self._lock:
            if name in self.collections or name in self.unreadable:
                raise KeyError(name)
            c = self._open(name, erasable, dim=dim, metric=metric, M=M, ef_construction=ef_construction)
            self.collections[name] = c
            return c

    def drop(self, name: str, force: bool = False) -> None:
        """Raises KeysMissing if the keys are not in `keys_root`, because then they
        cannot be destroyed. `force` removes the data anyway."""
        with self._lock:
            c = self.collections.get(name)
            if c is None and name not in self.unreadable:
                raise KeyError(name)
            if c is not None:
                c.close(save=False)  # no snapshot: the disk may be full
            marker = os.path.join(self.root, name, DROPPING)
            if not os.path.exists(marker):
                if c is None and not force:
                    self._own_keys(name)  # before the marker: the data may be all that is left
                _write_atomic(marker, b"")
            if c is not None:
                del self.collections[name]
                self.unreadable[name] = "it is being dropped"
            self._finish_drop(name, force)
            del self.unreadable[name]

    def _own_keys(self, name: str) -> str | None:
        """The key folder of this collection, or None if it never had one. Never the
        keys of another collection: a restored copy may sit next to newer ones."""
        from .keytree import KeyTree

        cfg, keys = os.path.join(self.root, name, "config.json"), os.path.join(self.keys_root, name)
        keys_id = None
        if os.path.exists(cfg):
            with open(cfg) as f:
                keys_id = json.load(f).get("keys_id")
        if keys_id is None:
            return None
        if KeyTree.read_id(keys) == keys_id or KeyTree.is_wiped(keys):
            return keys
        raise KeysMissing(f"the keys of {name} are not at {keys}, so they cannot be destroyed. If they are "
                          "stored somewhere else, put them back. If they are already gone, force the drop.")

    def _finish_drop(self, name: str, force: bool = False) -> None:
        """Keys first: once they are gone the data files are unreadable leftovers."""
        from .keytree import KeyTree

        path = os.path.join(self.root, name)
        marker = os.path.join(path, DROPPING)
        with open(marker, "rb") as f:
            keys_gone = f.read() == KEYS_GONE
        if not keys_gone:
            try:
                keys = self._own_keys(name)
            except KeysMissing:
                if not force:
                    raise
                keys = None
            if keys:
                KeyTree.wipe(keys)
            _write_atomic(marker, KEYS_GONE)
            if keys:
                shutil.rmtree(keys)
        for entry in os.listdir(path):  # the marker goes last, or a crash leaves half a collection
            if entry != DROPPING:
                p = os.path.join(path, entry)
                shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
        _fsync_dir(path)
        shutil.rmtree(path)

    def close(self) -> None:
        for c in self.collections.values():
            c.close()
