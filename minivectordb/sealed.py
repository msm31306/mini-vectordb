"""An erasable collection: delete destroys the record everywhere, including copies.

Same write path, snapshots and compaction as Collection, with three differences:

1. Everything written to the data folder is encrypted. Each record version has
   its own key in the key tree (keytree.py), which lives in a separate folder:

    data/  config.json, CURRENT          no user data
           wal-N.log                     one sealed payload per record
           snap-N/records.bin            the same payloads, live records only
           snap-N/graph.bin              HNSW links, sealed under the graph key
    keys/  root.bin, pages.db            never back this folder up

2. A delete is acknowledged only after the record's key is destroyed. Copies of
   the data folder (backups, freed disk blocks, old snapshots) then hold
   ciphertext nobody can open. Replacing a record destroys the old version's key.

3. Graph links reveal what a deleted vector was similar to, so every delete also
   replaces the graph key. An old graph.bin becomes unreadable, and if the server
   crashes before the next snapshot the graph is rebuilt from the vectors. A
   clean shutdown writes a fresh one.

Restoring an old copy of the data folder therefore brings back every record that
has not been deleted or replaced since, and nothing else.

Order of a delete (each step durable before the next):
    log it -> remove and wipe it in memory -> destroy the key -> acknowledge
A crash before the key is destroyed is repaired on restart: the log says which
keys must go. The log is always synced before a key is destroyed, whatever the
fsync policy, or a crash could lose both the old and the new version of a record.

Payloads (framed by wal.py with a length and CRC32):
    b"E" | u64 slot | u64 replaced slot or NONE | nonce[12] | AES-256-GCM(body)
         body = i64 id | u32 meta_len | u32 doc_len | meta_json | document | float32[dim]
    b"X" | u64 slot, repeated                                          (delete)
Visible without a key: slot numbers, record sizes, and that a delete happened.
"""
from __future__ import annotations

import json
import os
import struct
import threading
import zlib

import numpy as np
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from . import wal as walmod
from ._core import HNSWIndex
from .collection import Collection, KeysMissing, _check_id, log
from .keytree import KeyTree

HEAD = struct.Struct("<cQQ12s")
BODY = struct.Struct("<qII")
NONE = 2**64 - 1
RECORDS_MAGIC = b"MVDBREC1"
GRAPH_CHUNK = 64 << 20
DELETE_MAX = 1 << 20  # slots per log record


def seal(key: bytes, slot: int, id_: int, vec: np.ndarray, meta: dict, doc: str | None) -> tuple:
    m = json.dumps(meta, separators=(",", ":"), allow_nan=False).encode() if meta else b""
    d = doc.encode() if doc else b""
    nonce = os.urandom(12)
    body = BODY.pack(id_, len(m), len(d)) + m + d + vec.astype("<f4").tobytes()
    return slot, nonce, AESGCM(key).encrypt(nonce, body, struct.pack("<Q", slot))


def payload(sealed: tuple, replaced: int = NONE) -> bytes:
    slot, nonce, ct = sealed
    return HEAD.pack(b"E", slot, replaced, nonce) + ct


def unseal(key: bytes, p: bytes, dim: int):
    """-> (id, vector, metadata, document). Raises InvalidTag with the wrong key."""
    _, slot, _, nonce = HEAD.unpack_from(p)
    body = AESGCM(key).decrypt(nonce, p[HEAD.size :], struct.pack("<Q", slot))
    id_, ml, dl = BODY.unpack_from(body)
    o = BODY.size
    meta = json.loads(body[o : o + ml]) if ml else {}
    doc = body[o + ml : o + ml + dl].decode() if dl else None
    return id_, np.frombuffer(body, "<f4", dim, o + ml + dl).copy(), meta, doc


class SealedCollection(Collection):
    FORMAT = "sealed"

    def __init__(self, path: str, keys_path: str, dim: int | None = None, **kw):
        cfg_path = os.path.join(path, "config.json")
        new = not os.path.exists(cfg_path)
        if new and dim is None:
            raise ValueError("dim is required for a new collection")
        self.keys = KeyTree(keys_path, create=new)
        try:
            if not new:
                with open(cfg_path) as f:
                    if json.load(f).get("keys_id") != self.keys.store_id:
                        raise KeysMissing(f"the keys at {keys_path} belong to another collection")
            self.documents: dict[int, str] = {}
            self._slots: dict[int, int] = {}  # id -> slot of its newest logged version
            self._doomed: set[int] = set()    # delete or replacement logged, key not destroyed yet
            self._shred = threading.Condition(threading.Lock())
            self._shredding = False
            self._saved_graph_key = b""       # key the graph.bin on disk was sealed with
            super().__init__(path, dim, **kw)
        except BaseException:
            self.keys.close()
            raise

    def _new_config(self) -> dict:
        return {"format": self.FORMAT, "keys_id": self.keys.store_id}

    # ------------------------------------------------------------ recovery
    def _recover(self) -> None:
        self._stats = {"unreadable_records": 0, "graph": "none"}
        super()._recover()
        self.recovery.update(self._stats)
        self._destroy()  # deletes that were logged but not finished before a crash

    def _open_record(self, p: bytes):
        """None if the record was deleted. A wrong result with a live key is corruption."""
        slot = HEAD.unpack_from(p)[1]
        key = self.keys.key(slot)
        if key is None:
            self._stats["unreadable_records"] += 1
            return None
        try:
            return unseal(key, p, self.dim)
        except InvalidTag:
            raise RuntimeError(f"record in slot {slot} is damaged") from None

    def _load_snapshot(self, snap: str) -> None:
        self.metadata = {}
        payloads, ids, vecs = self._read_records(os.path.join(snap, "records.bin")), [], []
        slots = []
        for p in payloads:
            rec = self._open_record(p)
            if rec is None:
                continue
            id_, vec, meta, doc = rec
            ids.append(id_)
            vecs.append(vec)
            slots.append(HEAD.unpack_from(p)[1])
            if meta:
                self.metadata[id_] = meta
            if doc:
                self.documents[id_] = doc
        self._slots = dict(zip(ids, slots))
        X = np.array(vecs, dtype=np.float32).reshape(-1, self.dim)
        I = np.array(ids, dtype=np.int64)
        graph = self._read_graph(os.path.join(snap, "graph.bin")) if len(ids) == len(payloads) else None
        c = self.config
        if graph is not None:
            self.index = HNSWIndex.from_graph(graph, X, I, c["metric"], c["M"], c["ef_construction"])
            self._stats["graph"] = "loaded"
            self._saved_graph_key = self.keys.graph_key
        else:
            self.index = self._new_index()
            if len(ids):
                self.index.add_batch(X, I)
            self._stats["graph"] = "rebuilt"

    @staticmethod
    def _read_records(path: str) -> list[bytes]:
        with open(path, "rb") as f:
            head = f.read(16)
            if head[:8] != RECORDS_MAGIC:
                raise RuntimeError(f"{path} is not a records file")
            count, out = struct.unpack("<Q", head[8:])[0], []
            for _ in range(count):
                h = f.read(walmod.HEADER.size)
                if len(h) < walmod.HEADER.size:
                    raise RuntimeError(f"{path} is truncated")
                length, crc = walmod.HEADER.unpack(h)
                p = f.read(length)
                if len(p) != length or zlib.crc32(p) != crc:
                    raise RuntimeError(f"{path} is corrupted")
                out.append(p)
        return out

    def _read_graph(self, path: str) -> bytes | None:
        """None if it was sealed before the latest delete. That is normal: rebuild."""
        aes, parts = AESGCM(self.keys.graph_key), []
        try:
            with open(path, "rb") as f:
                total = struct.unpack("<I", f.read(4))[0]
                for i in range(total):
                    nonce, n = struct.unpack("<12sI", f.read(16))
                    parts.append(aes.decrypt(nonce, f.read(n), struct.pack("<II", i, total)))
        except (OSError, InvalidTag, struct.error, ValueError):
            return None
        return b"".join(parts)

    def _replay(self, records) -> None:
        ids = {slot: id_ for id_, slot in self._slots.items()}
        for p in records:
            if p[:1] == b"X":
                gone = [s for (s,) in struct.iter_unpack("<Q", p[1:])]
                self._doomed.update(gone)
                dead = [ids.pop(s) for s in gone if s in ids]
                for id_ in dead:
                    del self._slots[id_]
                self._apply_deletes(dead)
                continue
            slot, replaced = HEAD.unpack_from(p)[1:3]
            if replaced != NONE:
                self._doomed.add(replaced)
            rec = self._open_record(p)
            if rec is None:
                # This version is deleted, so the one it replaced must go as well,
                # even if the crash came before that older key was destroyed.
                old = ids.pop(replaced, None)
                if old is not None:
                    del self._slots[old]
                    self._apply_deletes([old])
                continue
            id_ = rec[0]
            ids.pop(self._slots.get(id_), None)
            self._slots[id_] = slot
            ids[slot] = id_
            self._apply_upsert(*rec)
        self._settle(self.index)

    # ------------------------------------------------------------ apply
    @staticmethod
    def _settle(index: HNSWIndex) -> None:
        """Take out the old versions that add() left behind as tombstones. Until
        then a search still finds the record: it never disappears during an update."""
        index.erase([])

    def _apply_upsert(self, id_: int, vec: np.ndarray, meta: dict, doc: str | None = None) -> None:
        super()._apply_upsert(id_, vec, meta)
        if doc:
            self.documents[id_] = doc
        else:
            self.documents.pop(id_, None)

    def _apply_deletes(self, ids: list[int]) -> int:
        for id_ in ids:
            self._unindex_meta(id_)
            self.metadata.pop(id_, None)
            self.documents.pop(id_, None)
            if self._compact_log is not None:
                self._compact_log.append((id_, None))
        return self.index.erase(ids) if ids else 0

    # ------------------------------------------------------------ destroying keys
    def _doom(self, slots: list[int]) -> None:
        """Called under the write lock, together with the log append. A snapshot
        drops the log, so it has to see every logged delete here."""
        with self._shred:
            self._doomed.update(slots)

    def _destroy(self) -> None:
        """Return once every key that was waiting to be destroyed is gone.
        Like group commit: one thread does it for all, the others wait."""
        with self._shred:
            mine = set(self._doomed)
            while mine & self._doomed:
                if self._shredding:
                    self._shred.wait()
                    continue
                batch = set(self._doomed)
                wal = self.wal  # holds the log records of the batch: snapshots wait for us
                self._shredding = True
                self._shred.release()
                done = False
                try:
                    wal.sync_to(wal.size, force=True)
                    if not self.keys.destroyed(batch):
                        self.keys.destroy(batch)
                    done = True
                finally:
                    self._shred.acquire()
                    self._shredding = False
                    if done:  # on failure they stay doomed, and a restart finishes the job
                        self._doomed -= batch
                    self._shred.notify_all()

    # ------------------------------------------------------------ public API
    def upsert(self, ids, vectors, metadatas=None, documents=None) -> int:
        ids, vectors, metadatas = self._check_batch(ids, vectors, metadatas)
        documents = list(documents) if documents is not None else [None] * len(ids)
        if len(documents) != len(ids):
            raise ValueError("ids and documents differ in length")
        if not all(d is None or isinstance(d, str) for d in documents):
            raise ValueError("a document must be a string")
        for m in metadatas:
            json.dumps(m, allow_nan=False)  # reject before any key is used
        slots = self.keys.allocate(len(ids))
        sealed = [seal(self.keys.key(s), s, i, v, m, d)
                  for s, i, v, m, d in zip(slots, ids, vectors, metadatas, documents)]
        doomed: list[int] = []

        newest: dict[int, int] = {}  # the same id may appear twice in one batch

        def records():
            out = []
            for i, s in zip(ids, sealed):
                old = newest.get(i, self._slots.get(i, NONE))
                if old != NONE:
                    doomed.append(old)
                out.append(payload(s, old))
                newest[i] = s[0]
            return out

        def apply():
            for i, v, m, d in zip(ids, vectors, metadatas, documents):
                self._apply_upsert(i, v, m, d)
            if doomed:
                self._settle(self.index)
            return len(ids)

        def logged():
            self._slots.update(newest)
            self._doom(doomed)

        return self._commit(records, apply, logged, lambda: self._destroy() if doomed else None)

    def delete(self, ids) -> int:
        """Returns how many of `ids` existed. When this returns they are unrecoverable,
        also if an earlier delete of the same ids failed halfway or is still running."""
        ids = list(dict.fromkeys(_check_id(i) for i in ids))
        doomed: list[int] = []
        present: list[int] = []

        def records():
            for i in ids:
                slot = self._slots.get(i)
                if slot is not None:
                    present.append(i)
                    doomed.append(slot)
            parts = [doomed[i : i + DELETE_MAX] for i in range(0, len(doomed), DELETE_MAX)]
            return [b"X" + struct.pack(f"<{len(p)}Q", *p) for p in parts]

        def logged():
            for i in present:
                del self._slots[i]
            self._doom(doomed)

        return self._commit(records, lambda: self._apply_deletes(present), logged, self._destroy)

    def get(self, id_: int):
        item = super().get(id_)
        if item is not None:
            item["document"] = self.documents.get(item["id"])
        return item

    def stats(self) -> dict:
        return {**super().stats(), "key_epoch": self.keys.epoch,
                "graph_saved": self._saved_graph_key == self.keys.graph_key}

    # ------------------------------------------------------------ snapshots
    def _write_snapshot(self, tmp: str) -> None:
        self._destroy()  # or its key change would make the new graph unreadable
        ids, X = self.index.export_live()
        with open(os.path.join(tmp, "records.bin"), "wb") as f:
            f.write(RECORDS_MAGIC + struct.pack("<Q", len(ids)))
            for id_, vec in zip(ids.tolist(), X):
                slot = self._slots[id_]
                p = payload(seal(self.keys.key(slot), slot, id_, vec,
                                 self.metadata.get(id_, {}), self.documents.get(id_)))
                f.write(walmod.HEADER.pack(len(p), zlib.crc32(p)) + p)
        X.fill(0)
        key = self.keys.graph_key
        aes = AESGCM(key)
        g = self.index.graph_bytes()
        chunks = [g[i : i + GRAPH_CHUNK] for i in range(0, len(g), GRAPH_CHUNK)]
        with open(os.path.join(tmp, "graph.bin"), "wb") as f:
            f.write(struct.pack("<I", len(chunks)))
            for i, c in enumerate(chunks):
                nonce = os.urandom(12)
                ct = aes.encrypt(nonce, c, struct.pack("<II", i, len(chunks)))
                f.write(struct.pack("<12sI", nonce, len(ct)) + ct)
        self._saved_graph_key = key

    def _before_close(self, save: bool) -> None:
        if not save:
            return
        try:
            self._destroy()
            # A delete made the saved graph unreadable. Save a new one, so the
            # next start does not have to rebuild it.
            if self.snap_seq and self._saved_graph_key != self.keys.graph_key:
                self._snapshot_locked()
        except (OSError, RuntimeError):
            # Nothing is lost: the log still says which keys must go.
            log.exception("%s: closing without a fresh snapshot, the next start finishes the work", self.path)

    def close(self, save: bool = True) -> None:
        super().close(save)
        self.keys.close()
