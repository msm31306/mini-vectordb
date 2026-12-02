"""A collection = one HNSW index + metadata + its own WAL and snapshots.

On-disk layout of a collection directory:
    config.json          dim, metric, M, ef_construction (written once)
    CURRENT              name of the live snapshot, e.g. "snap-000003" (or absent)
    snap-000003/         index.bin + metadata.json
    wal-000003.log       every write made after snap-000003 was taken

Write path:   append to WAL (fsync) -> apply to index + metadata -> acknowledge
Recovery:     load the snapshot CURRENT points to, replay its WAL on top
Snapshot:     save to snap-N.tmp, rename to snap-N, open wal-N, then atomically
              switch CURRENT to snap-N, then delete the old snapshot and WAL.
              A crash at any step leaves CURRENT pointing at a complete
              snapshot plus a WAL that holds everything after it.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import threading
from collections import defaultdict

import numpy as np

from . import wal as walmod
from .wal import durable_sync
from ._core import HNSWIndex

Scalar = (str, int, float, bool)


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


class FilterError(ValueError):
    pass


class Collection:
    def __init__(self, path: str, dim: int | None = None, metric: str = "l2", M: int = 16,
                 ef_construction: int = 200, fsync: str = "always",
                 snapshot_wal_bytes: int = 256 << 20):
        self.path = path
        self.fsync = fsync
        self.snapshot_wal_bytes = snapshot_wal_bytes
        os.makedirs(path, exist_ok=True)
        cfg_path = os.path.join(path, "config.json")
        if os.path.exists(cfg_path):
            with open(cfg_path) as f:
                self.config = json.load(f)
        else:
            if dim is None:
                raise ValueError("dim is required for a new collection")
            self.config = {"dim": dim, "metric": metric, "M": M, "ef_construction": ef_construction}
            _write_atomic(cfg_path, json.dumps(self.config).encode())
        self.dim = self.config["dim"]
        self._wlock = threading.Lock()  # serializes writes and snapshots
        self._recover()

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
            self.index = HNSWIndex.load(os.path.join(snap, "index.bin"))
            with open(os.path.join(snap, "metadata.json")) as f:
                self.metadata = {int(k): v for k, v in json.load(f).items()}
        else:
            self.index = self._new_index()
            self.metadata = {}
        self._rebuild_inverted()

        self.wal = walmod.WAL(self._wal_path(self.snap_seq), self.dim, self.fsync)
        self.recovery = {"snapshot": self.snap_seq, "wal_records": len(self.wal.recovered),
                         "wal_torn_bytes": self.wal.truncated_bytes}
        for rec in self.wal:
            if isinstance(rec, walmod.Upsert):
                self._apply_upsert(rec.id, rec.vector, rec.metadata)
            else:
                self._apply_delete(rec.id)
        self.wal.recovered = []
        self._cleanup_stale()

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
                self.inverted[k][v].add(id_)

    def _unindex_meta(self, id_: int) -> None:
        for k, v in self.metadata.get(id_, {}).items():
            if isinstance(v, Scalar):
                s = self.inverted[k][v]
                s.discard(id_)
                if not s:
                    del self.inverted[k][v]

    def _apply_upsert(self, id_: int, vec: np.ndarray, meta: dict) -> None:
        self.index.add(vec, id_)
        self._unindex_meta(id_)
        if meta:
            self.metadata[id_] = meta
            self._index_meta(id_, meta)
        else:
            self.metadata.pop(id_, None)

    def _apply_delete(self, id_: int) -> bool:
        self._unindex_meta(id_)
        self.metadata.pop(id_, None)
        return self.index.remove(id_)

    def _allowed(self, flt: dict) -> np.ndarray:
        """Filter syntax: {"field": value} or {"field": {"$in": [v1, v2]}}.
        Several fields are ANDed."""
        result: set | None = None
        for field, cond in flt.items():
            if isinstance(cond, dict):
                if set(cond) != {"$in"} or not isinstance(cond["$in"], list):
                    raise FilterError(f"unsupported condition for {field!r}; use a value or {{'$in': [...]}}")
                values = cond["$in"]
            elif isinstance(cond, Scalar):
                values = [cond]
            else:
                raise FilterError(f"unsupported condition for {field!r}")
            by_val = self.inverted.get(field, {})
            ids = set().union(*(by_val.get(v, set()) for v in values)) if values else set()
            result = ids if result is None else result & ids
            if not result:
                break
        return np.sort(np.fromiter(result or (), dtype=np.int64))  # index wants sorted ids

    # ------------------------------------------------------------ public API
    def upsert(self, ids, vectors, metadatas=None) -> int:
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != self.dim:
            raise ValueError(f"vectors must have shape (n, {self.dim})")
        if len(ids) != len(vectors):
            raise ValueError("ids and vectors differ in length")
        if not np.isfinite(vectors).all():
            raise ValueError("vectors contain NaN or inf")
        metadatas = metadatas or [None] * len(ids)
        records = [walmod.encode_upsert(int(i), v, m or {}) for i, v, m in zip(ids, vectors, metadatas)]
        with self._wlock:
            self.wal.append(records)  # durable first ...
            for i, v, m in zip(ids, vectors, metadatas):
                self._apply_upsert(int(i), v, m or {})  # ... then visible
            self._maybe_snapshot()
        return len(ids)

    def delete(self, ids) -> int:
        with self._wlock:
            present = [int(i) for i in ids if int(i) in self.index]
            if present:
                self.wal.append([walmod.encode_delete(i) for i in present])
                for i in present:
                    self._apply_delete(i)
                self._maybe_snapshot()
        return len(present)

    def search(self, vector, k: int = 10, ef: int = 64, flt: dict | None = None,
               exact: bool = False):
        q = np.ascontiguousarray(vector, dtype=np.float32)
        if q.shape != (self.dim,):
            raise ValueError(f"query must have {self.dim} dimensions")
        allowed = None
        if flt:
            with self._wlock:  # inverted index is mutated by writers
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
        if id_ not in self.index:
            return None
        return {"id": id_, "vector": self.index.get(id_).tolist(), "metadata": self.metadata.get(id_, {})}

    def __len__(self) -> int:
        return len(self.index)

    def stats(self) -> dict:
        return {**self.config, "count": len(self.index), "slots_used": self.index.slots_used(),
                "index_bytes": self.index.memory_bytes(), "snapshot": self.snap_seq,
                "wal_bytes": self.wal.size, "wal_records": self.wal.records,
                "fsync": self.fsync, "recovery": self.recovery}

    # ------------------------------------------------------------ snapshots
    def _maybe_snapshot(self) -> None:
        if self.wal.size >= self.snapshot_wal_bytes:
            self._snapshot_locked()

    def snapshot(self) -> int:
        with self._wlock:
            return self._snapshot_locked()

    def _snapshot_locked(self) -> int:
        seq = self.snap_seq + 1
        name = f"snap-{seq:06d}"
        tmp = os.path.join(self.path, name + ".tmp")
        final = os.path.join(self.path, name)
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        self.index.save(os.path.join(tmp, "index.bin"))
        with open(os.path.join(tmp, "metadata.json"), "w") as f:
            json.dump({str(k): v for k, v in self.metadata.items()}, f)
        for fn in ("index.bin", "metadata.json"):
            _fsync_file(os.path.join(tmp, fn))
        _fsync_dir(tmp)
        os.rename(tmp, final)
        new_wal = walmod.WAL(self._wal_path(seq), self.dim, self.fsync)  # empty
        _fsync_dir(self.path)
        _write_atomic(os.path.join(self.path, "CURRENT"), name.encode())  # the commit point
        old_wal, old_seq = self.wal, self.snap_seq
        self.wal, self.snap_seq = new_wal, seq
        old_wal.close()
        self._cleanup_stale()
        return seq

    def compact(self) -> dict:
        """Rebuild the graph from live vectors only (drops tombstones), then snapshot."""
        with self._wlock:
            before = self.index.slots_used()
            ids = self.index.ids()
            fresh = self._new_index()
            if len(ids):
                vecs = np.stack([self.index.get(int(i)) for i in ids])
                fresh.add_batch(vecs, ids)
            self.index = fresh
            self._snapshot_locked()
            return {"slots_before": before, "slots_after": fresh.slots_used()}

    def close(self) -> None:
        with self._wlock:
            self.wal.close()


NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class Database:
    """A directory of collections."""

    def __init__(self, root: str, fsync: str = "always"):
        self.root, self.fsync = root, fsync
        os.makedirs(root, exist_ok=True)
        self._lock = threading.Lock()
        self.collections: dict[str, Collection] = {}
        for name in sorted(os.listdir(root)):
            if os.path.exists(os.path.join(root, name, "config.json")):
                self.collections[name] = Collection(os.path.join(root, name), fsync=fsync)

    def create(self, name: str, dim: int, metric: str = "l2", M: int = 16,
               ef_construction: int = 200) -> Collection:
        if not NAME_RE.match(name):
            raise ValueError("collection name must match [A-Za-z0-9_-]{1,64}")
        if metric not in ("l2", "cosine"):
            raise ValueError("metric must be 'l2' or 'cosine'")
        if not (1 <= dim <= 4096):
            raise ValueError("dim must be between 1 and 4096")
        with self._lock:
            if name in self.collections:
                raise KeyError(name)
            c = Collection(os.path.join(self.root, name), dim, metric, M, ef_construction, self.fsync)
            self.collections[name] = c
            return c

    def drop(self, name: str) -> None:
        with self._lock:
            c = self.collections.pop(name)
            c.close()
            shutil.rmtree(c.path)

    def close(self) -> None:
        for c in self.collections.values():
            c.close()
