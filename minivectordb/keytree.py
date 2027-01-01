"""Key store whose keys can really be destroyed.

Every record is encrypted with its own 32-byte key. Deleting a key from an
ordinary file does not work: the old bytes stay in free disk blocks and in every
copy of the file. So the keys form a tree, and each page of the tree is encrypted
with a key kept in its parent:

    root.bin   root key  ->  root page  ->  ...  ->  leaf page  ->  record keys
    (tiny,                   (pages.db: encrypted, append/reuse,
     overwritten in place)    old versions may survive anywhere)

To destroy a record key we rewrite the pages from its leaf up to the root, each
under a brand new key, then overwrite the old root key. Old versions of those
pages may survive on disk or in a copy, but the only key that opens them is gone.
So physical erasure is needed for one 512-byte slot, not for the whole store.
A delete rewrites DEPTH pages, whatever the number of records.
(Known idea: Reardon et al., "Secure Data Deletion from Persistent Media", 2013.)

Crash safety: new pages never overwrite live ones. root.bin has two slots; a
commit writes the new root into the free slot, syncs, then wipes the old slot.
On open the valid slot with the highest epoch wins and the other is wiped.

What this cannot do: take back a copy of root.bin made before the delete, or
force an SSD to erase a remapped block. Never back up the key folder.
"""
from __future__ import annotations

import fcntl
import os
import struct
import threading
import zlib
from dataclasses import dataclass

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from .collection import KeysMissing
from .wal import durable_sync

KEY = 32
ENTRY = struct.Struct("<32sQ")  # child key, child page number (unused in leaves)
FANOUT = 100
DEPTH = 4                       # 100**4 = 100 million records per collection
PAGE = 4096
NODE = ENTRY.size * FANOUT      # 4000 bytes + 16-byte tag fits in one page
EMPTY = bytes(KEY)
MAX_SLOTS = FANOUT**DEPTH
RESERVE = 1000                  # keys made (and synced) at a time, so most inserts cost no key I/O

ROOT = struct.Struct("<8s16sQ32sQ32sQ")  # magic, store id, epoch, root key, root page, graph key, next slot
ROOT_MAGIC = b"MVDBROOT"
ROOT_SLOT = 512                 # one disk sector, the unit drives write atomically
NONCE = bytes(12)               # safe because every page key encrypts exactly one page version


class KeyStoreError(RuntimeError):
    pass


@dataclass
class _Root:
    store_id: bytes
    epoch: int
    key: bytes
    page: int
    graph_key: bytes
    next_slot: int

    def pack(self) -> bytes:
        body = ROOT.pack(ROOT_MAGIC, self.store_id, self.epoch, self.key, self.page,
                         self.graph_key, self.next_slot)
        return (body + struct.pack("<I", zlib.crc32(body))).ljust(ROOT_SLOT, b"\0")

    @classmethod
    def unpack(cls, raw: bytes) -> _Root | None:
        if len(raw) < ROOT.size + 4:
            return None
        body = raw[: ROOT.size]
        if struct.unpack_from("<I", raw, ROOT.size)[0] != zlib.crc32(body) or body[:8] != ROOT_MAGIC:
            return None
        return cls(*ROOT.unpack(body)[1:])


def _pwrite(fd: int, data: bytes, off: int) -> None:
    view = memoryview(data)
    while view:
        n = os.pwrite(fd, view, off)
        view, off = view[n:], off + n


def _aad(level: int, idx: int) -> bytes:
    return struct.pack("<BQ", level, idx)


class KeyTree:
    """Slots are numbered 0, 1, 2, ... and never reused. `key(slot)` is None once destroyed."""

    def __init__(self, path: str, create: bool = False):
        self.path = path
        root_path = os.path.join(path, "root.bin")
        if not os.path.exists(root_path) and not create:
            raise KeysMissing(f"no keys at {path}")
        os.makedirs(path, mode=0o700, exist_ok=True)
        self._lock = threading.RLock()
        self._failed = False
        self._rfd = os.open(root_path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            # Two processes rotating the same root would destroy live keys.
            fcntl.flock(self._rfd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(self._rfd)
            raise KeyStoreError(f"key folder {path} is in use by another process") from None
        self._pfd = os.open(os.path.join(path, "pages.db"), os.O_RDWR | os.O_CREAT, 0o600)
        try:
            self._open(create)
        except BaseException:
            self.close()
            raise

    # ------------------------------------------------------------ open
    def _open(self, create: bool) -> None:
        # (level, index) -> decrypted page. Level 0 is the root page, DEPTH-1 the leaves.
        self._nodes: dict[tuple[int, int], bytearray] = {}
        self._used: set[int] = set()
        self._free: list[int] = []
        slots = [_Root.unpack(os.pread(self._rfd, ROOT_SLOT, i * ROOT_SLOT)) for i in (0, 1)]
        live = [i for i in (0, 1) if slots[i]]
        if not live:
            if not create:
                raise KeysMissing(f"the keys at {self.path} were destroyed")
            # Leftovers of a crash during creation or during a drop: nothing can open them.
            os.ftruncate(self._pfd, 0)
            _pwrite(self._rfd, bytes(2 * ROOT_SLOT), 0)
            self._slot = 1
            self._npages = 0
            self._root = _Root(os.urandom(16), 0, EMPTY, 0, os.urandom(KEY), 0)
            self._nodes[0, 0] = bytearray(NODE)
            self._commit({(0, 0)}, sync_dir=True)
        else:
            self._slot = max(live, key=lambda i: slots[i].epoch)
            self._root = slots[self._slot]
            if len(live) == 2:  # crashed before the old root was wiped: finish the job
                self._wipe_root_slot(1 - self._slot)
            self._npages = (os.fstat(self._pfd).st_size + PAGE - 1) // PAGE
            self._load(0, 0, self._root.key, self._root.page)
            self._free = [p for p in range(self._npages) if p not in self._used]
        # Keys reserved by the last run but not handed out are skipped, never reused.
        self._next = self._root.next_slot

    def _load(self, level: int, idx: int, key: bytes, page: int) -> None:
        raw = os.pread(self._pfd, NODE + 16, page * PAGE)
        try:
            node = bytearray(AESGCM(key).decrypt(NONCE, raw, _aad(level, idx)))
        except (InvalidTag, ValueError):
            raise KeyStoreError(f"key page {page} is damaged") from None
        self._nodes[level, idx] = node
        self._used.add(page)
        if level < DEPTH - 1:
            for i in range(FANOUT):
                k, p = ENTRY.unpack_from(node, i * ENTRY.size)
                if k != EMPTY:
                    self._load(level + 1, idx * FANOUT + i, k, p)

    # ------------------------------------------------------------ commit
    def _wipe_root_slot(self, i: int) -> None:
        for fill in (os.urandom(ROOT_SLOT), bytes(ROOT_SLOT)):
            _pwrite(self._rfd, fill, i * ROOT_SLOT)
            durable_sync(self._rfd)

    def _commit(self, dirty: set[tuple[int, int]], sync_dir: bool = False,
                graph_key: bytes | None = None, next_slot: int | None = None) -> None:
        """Write new versions of `dirty` pages and all their ancestors, then swap the root."""
        if self._failed:
            raise KeyStoreError("an earlier key write failed; restart to recover")
        self._failed = True  # cleared at the end: a half-done commit leaves memory ahead of disk
        released: list[int] = []
        root = _Root(self._root.store_id, self._root.epoch + 1, EMPTY, 0,
                     graph_key or self._root.graph_key,
                     self._root.next_slot if next_slot is None else next_slot)
        for level in range(DEPTH - 1, -1, -1):
            for lv, idx in sorted(n for n in dirty if n[0] == level):
                node = self._nodes[lv, idx]
                parent = (level - 1, idx // FANOUT)
                off = (idx % FANOUT) * ENTRY.size
                if level:
                    dirty.add(parent)
                    pnode = self._nodes.setdefault(parent, bytearray(NODE))
                    old_key, old_page = ENTRY.unpack_from(pnode, off)
                    if old_key != EMPTY:
                        released.append(old_page)
                    if not any(node):  # every key below is gone: drop the page
                        pnode[off : off + ENTRY.size] = bytes(ENTRY.size)
                        del self._nodes[lv, idx]
                        continue
                elif self._root.epoch:
                    released.append(self._root.page)
                key = os.urandom(KEY)
                page = self._free.pop() if self._free else self._npages
                self._npages = max(self._npages, page + 1)
                sealed = AESGCM(key).encrypt(NONCE, bytes(node), _aad(level, idx))
                _pwrite(self._pfd, sealed.ljust(PAGE, b"\0"), page * PAGE)
                self._used.add(page)
                if level:
                    ENTRY.pack_into(pnode, off, key, page)
                else:
                    root.key, root.page = key, page
        durable_sync(self._pfd)
        if sync_dir:
            for d in (self.path, os.path.dirname(os.path.abspath(self.path))):
                fd = os.open(d, os.O_RDONLY)
                os.fsync(fd)
                os.close(fd)
        old = self._slot
        _pwrite(self._rfd, root.pack(), (1 - old) * ROOT_SLOT)
        durable_sync(self._rfd)    # commit point: the new tree is now the live one
        self._wipe_root_slot(old)  # erasure point: the old tree can no longer be opened
        self._slot, self._root = 1 - old, root
        self._used.difference_update(released)
        self._free.extend(released)
        self._failed = False

    # ------------------------------------------------------------ public API
    @property
    def store_id(self) -> str:
        return self._root.store_id.hex()

    @property
    def epoch(self) -> int:
        return self._root.epoch

    @property
    def graph_key(self) -> bytes:
        return self._root.graph_key

    def key(self, slot: int) -> bytes | None:
        with self._lock:
            leaf = self._nodes.get((DEPTH - 1, slot // FANOUT))
            if leaf is None:
                return None
            off = (slot % FANOUT) * ENTRY.size
            k = bytes(leaf[off : off + KEY])
            return None if k == EMPTY else k

    def destroyed(self, slots) -> bool:
        """True if the keys of all `slots` are gone from the disk, not only from memory."""
        with self._lock:
            if self._failed:
                raise KeyStoreError("an earlier key write failed; restart to recover")
            return all(self.key(s) is None for s in slots)

    def allocate(self, n: int) -> list[int]:
        """Hand out `n` new slots. Their keys are already on disk when this returns."""
        with self._lock:
            if self._next + n > self._root.next_slot:
                start = self._root.next_slot
                need = max(self._next + n - start, RESERVE)
                stop = min(start + -(-need // FANOUT) * FANOUT, MAX_SLOTS)
                if self._next + n > stop:
                    raise KeyStoreError(f"a collection holds at most {MAX_SLOTS} record versions")
                dirty = set()
                for leaf in range(start // FANOUT, stop // FANOUT):
                    node = bytearray(NODE)
                    for i in range(FANOUT):
                        node[i * ENTRY.size : i * ENTRY.size + KEY] = os.urandom(KEY)
                    self._nodes[DEPTH - 1, leaf] = node
                    dirty.add((DEPTH - 1, leaf))
                self._commit(dirty, next_slot=stop)
            out = list(range(self._next, self._next + n))
            self._next += n
            return out

    def destroy(self, slots) -> int:
        """Destroy the keys of `slots` and replace the graph key. When this returns,
        nothing sealed under them can be opened. Returns the new epoch."""
        with self._lock:
            dirty = set()
            for s in slots:
                node = self._nodes.get((DEPTH - 1, s // FANOUT))
                if node is not None:
                    off = (s % FANOUT) * ENTRY.size
                    node[off : off + ENTRY.size] = bytes(ENTRY.size)
                    dirty.add((DEPTH - 1, s // FANOUT))
            self._commit(dirty or {(0, 0)}, graph_key=os.urandom(KEY))
            return self._root.epoch

    @staticmethod
    def read_id(path: str) -> str | None:
        try:
            with open(os.path.join(path, "root.bin"), "rb") as f:
                roots = [_Root.unpack(f.read(ROOT_SLOT)) for _ in (0, 1)]
        except FileNotFoundError:
            return None
        return next((r.store_id.hex() for r in roots if r), None)

    @staticmethod
    def is_wiped(path: str) -> bool:
        try:
            with open(os.path.join(path, "root.bin"), "rb") as f:
                return not any(f.read())
        except FileNotFoundError:
            return False

    @staticmethod
    def wipe(path: str) -> None:
        """Destroy a whole closed store: every record of the collection becomes unreadable."""
        fd = os.open(os.path.join(path, "root.bin"), os.O_RDWR)
        try:
            for fill in (os.urandom(2 * ROOT_SLOT), bytes(2 * ROOT_SLOT)):
                _pwrite(fd, fill, 0)
                durable_sync(fd)
        finally:
            os.close(fd)

    def close(self) -> None:
        with self._lock:
            for name in ("_rfd", "_pfd"):
                fd = getattr(self, name, -1)
                if fd >= 0:
                    os.close(fd)
                    setattr(self, name, -1)
            self._failed = True
