"""Write-ahead log.

Every write is appended here (and fsynced, depending on policy) BEFORE it is
applied to the in-memory index and acknowledged. After a crash, replaying the
log on top of the last snapshot rebuilds exactly the acknowledged state.

Record layout (little-endian):
    u32 payload_length | u32 crc32(payload) | payload
Payload:
    b"U" | i64 id | u32 meta_len | meta_json | float32[dim]   (upsert)
    b"D" | i64 id                                             (delete)

A crash can leave a half-written last record. On open we scan the file, stop at
the first record whose length or checksum is wrong, and cut the file there.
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
    meta = json.dumps(metadata, separators=(",", ":")).encode() if metadata else b""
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

    always:   fsync before every acknowledgement (safest, slowest)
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
            durable_sync(self._f.fileno())
        self.size = good
        self.records = len(payloads)
        self._lock = threading.Lock()
        self._dirty = False
        self._closed = False
        self._interval = interval_ms / 1000
        self._flusher = None
        if fsync == "interval":
            self._flusher = threading.Thread(target=self._flush_loop, daemon=True)
            self._flusher.start()

    def append(self, payloads: list[bytes]) -> None:
        """Write a group of records with one write() and at most one fsync."""
        buf = b"".join(HEADER.pack(len(p), zlib.crc32(p)) + p for p in payloads)
        with self._lock:
            self._f.write(buf)
            self._f.flush()
            if self.policy == "always":
                durable_sync(self._f.fileno())
            else:
                self._dirty = True
            self.size += len(buf)
            self.records += len(payloads)

    def _flush_loop(self) -> None:
        while not self._closed:
            time.sleep(self._interval)
            with self._lock:
                if self._dirty and not self._closed:
                    durable_sync(self._f.fileno())
                    self._dirty = False

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._f.flush()
            durable_sync(self._f.fileno())
            self._f.close()

    def __iter__(self) -> Iterator:
        return iter(self.recovered)
