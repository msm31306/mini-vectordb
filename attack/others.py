"""The same question asked of other databases: after a delete through the normal
API, are the vector and the text still in the data folder?

    python -m venv .venv-others && .venv-others/bin/pip install chromadb qdrant-client numpy
    .venv-others/bin/python attack/others.py chroma
    .venv-others/bin/python attack/others.py qdrant --binary ./qdrant

Everything runs locally with made-up data and default settings. Each database is
checked before and after its own cleanup. We look for the exact bytes: every
32-byte piece of the deleted vectors, and the person's name. So "gone" means gone
from the files. It says nothing about freed disk blocks or earlier backups, and
data stored compressed could be missed: the "before delete" row is the control.
"""
import argparse
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
import time

import numpy as np

N, DIM, VICTIMS = 10_000, 384, 10


def dataset():
    rng = np.random.default_rng(11)
    X = rng.standard_normal((N + 3000, DIM)).astype("<f4")
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    gone = rng.permutation(N)[:VICTIMS].tolist()
    names = {i: f"Person-{i:05d} Zyx{i * 7919 % 99991:05d}wena" for i in range(N + 3000)}
    return X, names, gone


def present(parts, blob):
    if not any(p in blob for p in parts[:4]):  # quick no: searching for all 48 takes seconds
        return False
    return sum(p in blob for p in parts) >= 0.9 * len(parts)


def scan(root, X, names, gone):
    """How many of the deleted people are in the files, and in which files."""
    blobs = {}
    for d, _, fs in os.walk(root):
        for f in fs:
            p = os.path.join(d, f)
            if os.path.isfile(p) and not os.path.islink(p):
                with open(p, "rb") as h:
                    blobs[os.path.relpath(p, root)] = h.read()
    out = {"vectors": 0, "names": 0}
    where = set()
    for i in gone:
        raw = X[i].tobytes()
        parts = [raw[j : j + 32] for j in range(0, len(raw), 32)]
        # Qdrant's log stores requests as CBOR: 0xFA and a big-endian float, repeated.
        # (A few round values are stored shorter, so 90% of the pieces is enough.)
        big = X[i].astype(">f4").tobytes()
        cbor = [b"".join(b"\xfa" + big[j : j + 4] for j in range(k, k + 32, 4)) for k in range(0, len(big), 32)]
        hit = [n for n, b in blobs.items()
               if any(present(form, b) for form in (parts, cbor))]
        named = [n for n, b in blobs.items() if names[i].encode() in b]
        out["vectors"] += bool(hit)
        out["names"] += bool(named)
        where.update(hit + named)
    out["files"] = sorted({os.path.basename(w) for w in where})
    return out


EXTRA = 40_000  # enough to fill Qdrant's 32 MB log segments twice


def add_more(col, X, names):
    for i in range(0, EXTRA, 1000):
        r = range(i, i + 1000)
        col.add(ids=[f"extra-{j}" for j in r], embeddings=-X[[j % N for j in r]])


def run_chroma(a, root, log):
    import chromadb
    from chromadb.config import Settings

    X, names, gone = dataset()

    def client():
        chromadb.api.client.SharedSystemClient.clear_system_cache()
        return chromadb.PersistentClient(root, Settings(anonymized_telemetry=False))

    def restart(c):
        c._system.stop()
        return client()

    c = client()
    col = c.create_collection("people", embedding_function=None)

    def add(lo, hi):
        for i in range(lo, hi, 1000):
            r = range(i, min(i + 1000, hi))
            col.add(ids=[str(j) for j in r], embeddings=X[r.start : r.stop],
                    documents=[f"{names[j]} has a made-up diagnosis" for j in r],
                    metadatas=[{"name": names[j]} for j in r])

    look = lambda stage: log(stage, scan(root, X, names, gone))  # noqa: E731
    add(0, N)
    look("before delete")
    col.delete(ids=[str(i) for i in gone])
    assert not col.get(ids=[str(i) for i in gone])["ids"]
    look("after delete")
    add(N, N + 3000)  # several times the default sync_threshold of 1000
    look("after 3,000 more inserts")
    c = restart(c)
    col = c.get_collection("people", embedding_function=None)
    assert col.count() == N + 3000 - VICTIMS
    look("after restart")
    c._system.stop()
    exe = os.path.join(os.path.dirname(sys.executable), "chroma")
    subprocess.run([exe, "vacuum", "--path", root, "--force"], check=True, stdout=subprocess.DEVNULL)
    look("after `chroma vacuum`")
    c = client()
    col = c.get_collection("people", embedding_function=None)
    others = [str(i) for i in range(N) if i not in gone][: int(N * 0.3)]
    for i in range(0, len(others), 1000):
        col.delete(ids=others[i : i + 1000])
    add_more(col, X, names)
    c = restart(c)
    look("after deleting 30% more, 40,000 inserts")
    c._system.stop()
    subprocess.run([exe, "vacuum", "--path", root, "--force"], check=True, stdout=subprocess.DEVNULL)
    look("after `chroma vacuum` again")
    return {"version": chromadb.__version__, "settings": "defaults"}


def run_qdrant(a, root, log):
    from qdrant_client import QdrantClient, models

    X, names, gone = dataset()
    with socket.socket() as s, socket.socket() as t:
        s.bind(("127.0.0.1", 0))
        t.bind(("127.0.0.1", 0))
        port, grpc = s.getsockname()[1], t.getsockname()[1]
    storage = os.path.join(root, "storage")
    env = {**os.environ, "QDRANT__SERVICE__HOST": "127.0.0.1", "QDRANT__SERVICE__HTTP_PORT": str(port),
           "QDRANT__SERVICE__GRPC_PORT": str(grpc), "QDRANT__STORAGE__STORAGE_PATH": storage,
           "QDRANT__STORAGE__SNAPSHOTS_PATH": os.path.join(root, "snapshots"),
           "QDRANT__TELEMETRY_DISABLED": "true", "QDRANT__LOG_LEVEL": "WARN"}

    def start():
        p = subprocess.Popen([os.path.abspath(a.binary)], env=env, cwd=root, stdout=subprocess.DEVNULL)
        q = QdrantClient(host="127.0.0.1", port=port, timeout=60, check_compatibility=False)
        for _ in range(100):
            try:
                q.get_collections()
                return p, q
            except Exception:  # noqa: BLE001
                time.sleep(0.1)
        raise SystemExit("qdrant did not start")

    def settle(q):
        """Wait until the optimizer has been idle for a while, plus one flush (5 s by default)."""
        calm = 0
        while calm < 8:
            time.sleep(1)
            calm = calm + 1 if q.get_collection("people").status == models.CollectionStatus.GREEN else 0

    look = lambda stage: log(stage, scan(storage, X, names, gone))  # noqa: E731
    p, q = start()
    try:
        q.create_collection("people", vectors_config=models.VectorParams(size=DIM, distance=models.Distance.EUCLID))

        def add(lo, hi):
            for i in range(lo, hi, 500):
                r = range(i, min(i + 500, hi))
                q.upsert("people", wait=True, points=models.Batch(
                    ids=list(r), vectors=X[r.start : r.stop].tolist(),
                    payloads=[{"name": names[j], "text": f"{names[j]} has a made-up diagnosis"} for j in r]))

        add(0, N)
        settle(q)
        look("before delete")
        q.delete("people", models.PointIdsList(points=gone), wait=True)
        assert not q.retrieve("people", gone)
        settle(q)
        look("after delete")
        add(N, N + 3000)
        settle(q)
        look("after 3,000 more inserts")
        p.terminate()
        p.wait()
        p, q = start()
        settle(q)
        assert q.count("people").count == N + 3000 - VICTIMS
        look("after restart")
        # The documented cleanup is the vacuum optimizer. By default it needs 20% of a
        # segment to be deleted, so delete 30% more people and let it run.
        others = [i for i in range(N) if i not in gone][: int(N * 0.3)]
        q.delete("people", models.PointIdsList(points=others), wait=True)
        settle(q)
        look("after deleting 30% more (default vacuum)")
        q.update_collection("people", optimizers_config=models.OptimizersConfigDiff(
            deleted_threshold=0.00001, vacuum_min_vector_number=100))
        q.delete("people", models.PointIdsList(points=[i for i in range(N) if i not in gone][-50:]), wait=True)
        settle(q)
        look("after forcing vacuum (threshold near 0)")
        for i in range(0, EXTRA, 500):
            q.upsert("people", wait=True, points=models.Batch(
                ids=list(range(10**6 + i, 10**6 + i + 500)), vectors=(-X[[j % N for j in range(i, i + 500)]]).tolist()))
        settle(q)
        look("after 40,000 more inserts (log rolled)")
        v = subprocess.run([a.binary, "--version"], capture_output=True, text=True).stdout.split()[-1]
    finally:
        p.terminate()
        p.wait()
    return {"version": v, "settings": "defaults until the vacuum is forced"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("db", choices=["chroma", "qdrant"])
    ap.add_argument("--binary", default="./qdrant")
    ap.add_argument("--out")
    a = ap.parse_args()
    root = tempfile.mkdtemp()
    rows = []

    def log(stage, found):
        rows.append({"stage": stage, **found})
        print(f"{stage:42} vectors {found['vectors']}/{VICTIMS}  names {found['names']}/{VICTIMS}  "
              f"{', '.join(found['files'][:6])}", flush=True)

    try:
        info = (run_chroma if a.db == "chroma" else run_qdrant)(a, root, log)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    report = {"database": a.db, **info, "platform": f"{platform.system()} {platform.machine()}",
              "records": N, "deleted": VICTIMS, "stages": rows}
    print(info)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(report, f, indent=2)
            f.write("\n")


if __name__ == "__main__":
    main()
