"""Write-ahead log.

Every write is appended here (and fsynced, depending on policy) BEFORE it is
applied to the in-memory index and acknowledged. After a crash, replaying the
log on top of the last snapshot rebuilds exactly the acknowledged state.

Record layout (little-endian):
    u32 payload_length | u32 crc32(payload) | payload
Payload:
    b"U" | i64 id | u32 meta_len | meta_json | float32[dim]   (upsert)
    b"D" | i64 id                                             (delete)
    b"E" and b"X" are the encrypted versions, see sealed.py. This module only
    frames them; opening them needs a key.

A crash can leave a half-written last record. On open we scan the file, stop at
the first record whose length or checksum is wrong, and cut the file there.

Group commit: `write()` appends records and returns the byte offset where they
end; `sync_to(offset)` returns once that offset is on disk. When several
threads are waiting, the first one becomes the leader and runs one fsync that
covers everything written so far; the others just wait for it. So N concurrent
writers pay for about one fsync, not N.
"""
from __future__ import annotations

import json
import os
import sys
import struct
import threading
import time
import zlib
from dataclasses import dataclass
from typing import Iterator

import numpy as np

HEADER = struct.Struct("<II")
UPSERT_HEAD = struct.Struct("<qI")
DELETE_BODY = struct.Struct("<q")
MAX_RECORD = 64 << 20  # anything larger is treated as corruption

FSYNC_POLICIES = ("always", "interval", "never")


def durable_sync(fd: int) -> None:
    """Force data to stable storage. On macOS plain fsync() only hands data to
    the drive, which may keep it in its volatile cache; F_FULLFSYNC flushes that
    cache too (this is what SQLite and Postgres use on macOS)."""
    if sys.platform == "darwin":
        import fcntl

        fcntl.fcntl(fd, fcntl.F_FULLFSYNC)
    else:
        os.fsync(fd)


@dataclass
class Upsert:
    id: int
    vector: np.ndarray
    metadata: dict


@dataclass
class Delete:
    id: int


def encode_upsert(id_: int, vector: np.ndarray, metadata: dict) -> bytes:
    # allow_nan=False: NaN/Infinity are not valid JSON and would break responses later.
    meta = json.dumps(metadata, separators=(",", ":"), allow_nan=False).encode() if metadata else b""
    return b"U" + UPSERT_HEAD.pack(id_, len(meta)) + meta + vector.astype("<f4").tobytes()


def encode_delete(id_: int) -> bytes:
    return b"D" + DELETE_BODY.pack(id_)


def decode(payload: bytes, dim: int):
    op = payload[:1]
    if op == b"U":
        id_, mlen = UPSERT_HEAD.unpack_from(payload, 1)
        off = 1 + UPSERT_HEAD.size
        meta = json.loads(payload[off : off + mlen]) if mlen else {}
        vec = np.frombuffer(payload, dtype="<f4", count=dim, offset=off + mlen).copy()
        return Upsert(id_, vec, meta)
    if op == b"D":
        return Delete(DELETE_BODY.unpack_from(payload, 1)[0])
    if op in (b"E", b"X"):
        return payload  # sealed: the collection opens it
    raise ValueError(f"unknown WAL op {op!r}")


def scan(path: str) -> tuple[list[bytes], int]:
    """Return (valid payloads, byte offset where valid data ends)."""
    payloads: list[bytes] = []
    good = 0
    if not os.path.exists(path):
        return payloads, 0
    with open(path, "rb") as f:
        data = f.read()
    while good + HEADER.size <= len(data):
        length, crc = HEADER.unpack_from(data, good)
        start = good + HEADER.size
        end = start + length
        if length == 0 or length > MAX_RECORD or end > len(data):
            break
        payload = data[start:end]
        if zlib.crc32(payload) != crc:
            break
        payloads.append(payload)
        good = end
    return payloads, good


class WAL:
    """Append-only log file with a configurable fsync policy.

    always:   fsync before every acknowledgement (safest); concurrent writers
              share fsyncs through group commit
    interval: a background thread fsyncs every `interval_ms`; a crash can lose
              the last interval of acknowledged writes (like Redis appendfsync everysec)
    never:    leave it to the OS; a power loss can lose recent writes
    """

    def __init__(self, path: str, dim: int, fsync: str = "always", interval_ms: int = 100):
        if fsync not in FSYNC_POLICIES:
            raise ValueError(f"fsync must be one of {FSYNC_POLICIES}")
        self.path, self.dim, self.policy = path, dim, fsync
        payloads, good = scan(path)
        self.recovered = [decode(p, dim) for p in payloads]
        self.truncated_bytes = (os.path.getsize(path) - good) if os.path.exists(path) else 0
        self._f = open(path, "ab")
        if self.truncated_bytes:
            self._f.truncate(good)  # drop the torn tail
        if good or self.truncated_bytes:
            # What we are about to replay may only be in the OS cache (the last
            # run was killed, not the machine). Make it durable before new writes.
            durable_sync(self._f.fileno())
        self.size = good
        self.records = len(payloads)
        self._cond = threading.Condition()  # guards the fields below
        self._synced = good       # bytes known to be on disk
        self._syncing = False     # a leader is running fsync right now
        self._error: BaseException | None = None
        self.syncs = 0            # fsyncs done for acknowledgements (group commit metric)
        self._closed = False
        self._interval = interval_ms / 1000
        self._flusher = None
        if fsync == "interval":
            self._flusher = threading.Thread(target=self._flush_loop, daemon=True)
            self._flusher.start()

    def write(self, payloads: list[bytes]) -> int:
        """Append records (one write() call) without waiting for the disk.
        Returns the file offset where these records end."""
        for p in payloads:
            if len(p) > MAX_RECORD:  # scan() would cut the log here after a crash
                raise ValueError(f"a record of {len(p)} bytes is over the limit of {MAX_RECORD}")
        buf = b"".join(HEADER.pack(len(p), zlib.crc32(p)) + p for p in payloads)
        with self._cond:
            if self._closed:
                raise RuntimeError("WAL is closed")
            self._f.write(buf)
            self._f.flush()  # into the OS page cache: survives a process crash
            self.size += len(buf)
            self.records += len(payloads)
            return self.size

    def sync_to(self, offset: int, force: bool = False) -> None:
        """Block until everything up to `offset` is durable (policy "always").
        For "interval" and "never" this returns immediately, unless `force`."""
        if self.policy != "always" and not force:
            return
        with self._cond:
            while self._synced < offset:
                if self._error is not None:
                    raise OSError("an earlier fsync failed; the WAL is unusable") from self._error
                if self._syncing:  # someone else's fsync is in flight: wait for it
                    self._cond.wait()
                    continue
                # Become the leader: one fsync for everything written so far.
                self._syncing = True
                upto = self.size
                fd = self._f.fileno()
                self._cond.release()
                try:
                    durable_sync(fd)
                except BaseException as e:
                    self._cond.acquire()
                    self._error = e  # like Postgres: never retry a failed fsync
                    self._syncing = False
                    self._cond.notify_all()
                    raise
                self._cond.acquire()
                self.syncs += 1
                self._syncing = False
                self._synced = max(self._synced, upto)
                self._cond.notify_all()

    def append(self, payloads: list[bytes]) -> None:
        """write() + sync_to(): durable when this returns (policy "always")."""
        self.sync_to(self.write(payloads))

    def _flush_loop(self) -> None:
        while True:
            time.sleep(self._interval)
            with self._cond:
                if self._closed:
                    return
                if self._synced < self.size and not self._syncing:
                    durable_sync(self._f.fileno())
                    self._synced = self.size

    def close(self) -> None:
        with self._cond:
            while self._syncing:
                self._cond.wait()
            if self._closed:
                return
            self._closed = True
            self._f.flush()
            durable_sync(self._f.fileno())
            self._synced = self.size
            self._f.close()
            self._cond.notify_all()

    def __iter__(self) -> Iterator:
        return iter(self.recovered)
