"""Recover records from mini-vectordb files, without going through the API.

The attacker has: a copy of the data folder (today's, or an old backup), the
CURRENT key folder, the source code, and knows how the text was phrased and
which embedding model was used. They do not have the key folder as it was
before the delete: nobody can take back a copy of both the data and its keys.
"""
from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass, field

import numpy as np

from minivectordb import wal
from minivectordb.keytree import KeyTree
from minivectordb.sealed import HEAD, SealedCollection, unseal

from .people import FIELDS, sentence


@dataclass
class Found:
    """What one folder gives away."""
    vectors: dict[int, np.ndarray] = field(default_factory=dict)
    metadata: dict[int, dict] = field(default_factory=dict)
    documents: dict[int, str] = field(default_factory=dict)
    linked_from: dict[int, list[int]] = field(default_factory=dict)  # id -> ids whose links point at it
    sealed_records: int = 0   # encrypted records seen
    no_key: int = 0           # of those, how many have no key any more


def _plain_index(path: str, out: Found) -> None:
    """Parse index.bin directly. load() would hide the deleted rows; the bytes do not."""
    raw = open(path, "rb").read()
    dim, _, m, _, _, _ = struct.unpack_from("<iiiiiI", raw, 12)
    off = 36

    def arr(dtype):
        nonlocal off
        n = struct.unpack_from("<Q", raw, off)[0]
        a = np.frombuffer(raw, dtype, n, off + 8)
        off += 8 + a.nbytes
        return a

    data, ids, _, _, l0 = arr("<f4"), arr("<i8"), arr("<i4"), arr("u1"), arr("<u4")
    X, L = data.reshape(-1, dim), l0.reshape(-1, 2 * m + 1)
    for i, id_ in enumerate(ids.tolist()):
        out.vectors.setdefault(id_, X[i])
        for j in L[i, 1 : 1 + L[i, 0]]:
            out.linked_from.setdefault(int(ids[j]), []).append(id_)


def recover(data: str, keys: KeyTree | None = None) -> Found:
    out = Found()
    with open(os.path.join(data, "config.json")) as f:
        dim = json.load(f)["dim"]

    def sealed(p: bytes) -> None:
        if p[:1] != b"E":
            return
        out.sealed_records += 1
        key = keys.key(HEAD.unpack_from(p)[1]) if keys else None
        if key is None:
            out.no_key += 1
            return
        id_, vec, meta, doc = unseal(key, p, dim)
        out.vectors[id_], out.metadata[id_] = vec, meta
        if doc:
            out.documents[id_] = doc

    for d, _, files in os.walk(data):
        for name in files:
            p = os.path.join(d, name)
            if name == "index.bin":
                _plain_index(p, out)
            elif name == "metadata.json":
                with open(p) as f:
                    out.metadata.update({int(k): v for k, v in json.load(f).items()})
            elif name == "records.bin":
                for rec in SealedCollection._read_records(p):
                    sealed(rec)
            elif name.startswith("wal-"):
                for rec in wal.scan(p)[0]:
                    if rec[:1] == b"U":
                        u = wal.decode(rec, dim)
                        out.vectors[u.id], out.metadata[u.id] = u.vector, u.metadata
                    else:
                        sealed(rec)
            elif name == "graph.bin" and keys is not None:
                _sealed_graph(d, keys, out, dim)
    return out


def _sealed_graph(snap: str, keys: KeyTree, out: Found, dim: int) -> None:
    """Needs the graph key from when it was written. Any later delete replaced it."""
    holder = SealedCollection.__new__(SealedCollection)
    holder.keys = keys
    g = holder._read_graph(os.path.join(snap, "graph.bin"))
    if g is None:
        return
    # Node numbers follow the record order, so name nodes by record. -1 = no key.
    ids = []
    for rec in SealedCollection._read_records(os.path.join(snap, "records.bin")):
        k = keys.key(HEAD.unpack_from(rec)[1])
        ids.append(unseal(k, rec, dim)[0] if k else -1)
    w = np.frombuffer(g, "<u4")
    at = 3
    for i in range(int(w[0])):
        level = int(w[at])
        at += 1
        for lv in range(level + 1):
            n = int(w[at])
            if lv == 0:
                for j in w[at + 1 : at + 1 + n]:
                    out.linked_from.setdefault(ids[int(j)], []).append(ids[i])
            at += 1 + n


def from_links(found: Found, id_: int) -> np.ndarray | None:
    """Estimate a vector from graph links alone: average the records that link to it."""
    near = [found.vectors[i] for i in found.linked_from.get(id_, []) if i != id_ and i in found.vectors]
    if not near:
        return None
    v = np.mean(near, axis=0)
    return v / np.linalg.norm(v)


def guess_person(vec: np.ndarray, embed, rounds: int = 2, known: dict | None = None) -> dict:
    """Turn a vector back into facts: try every value of every field and keep
    whichever moves the sentence closest to the vector. `known` fields are fixed."""
    known = known or {}
    vec = vec / np.linalg.norm(vec)
    best = {k: v[0] for k, v in FIELDS.items()} | known
    for _ in range(rounds):
        for name, options in FIELDS.items():
            if name in known:
                continue
            trial = [{**best, name: o} for o in options]
            best = trial[int((embed([sentence(t) for t in trial]) @ vec).argmax())]
    return best
