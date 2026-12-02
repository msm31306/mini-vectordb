"""System-level numbers: write throughput per fsync policy, and the cost of HTTP.

1. Ingest: upsert 20k SIFT vectors through Collection (WAL + index) with batch
   size 1 and 256, for each fsync policy. Shows why batching writes (group
   commit) matters when every acknowledgement waits for the disk.
2. HTTP: load 100k SIFT vectors into a running server, then measure search
   latency with 1 client and throughput with 8 concurrent clients, next to the
   same search done in-process.

Usage: python bench/run_system.py
"""
import csv
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time

import h5py
import httpx
import numpy as np

from minivectordb.collection import Collection

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")


def load(n, nq):
    with h5py.File(os.path.join(HERE, "data", "sift-128-euclidean.hdf5"), "r") as f:
        return (np.ascontiguousarray(f["train"][:n], np.float32),
                np.ascontiguousarray(f["test"][:nq], np.float32))


def ingest():
    X, _ = load(20_000, 1)
    rows = []
    for policy in ("always", "interval", "never"):
        for bs in (1, 256):
            n = 2_000 if (bs == 1 and policy == "always") else len(X)
            d = tempfile.mkdtemp()
            c = Collection(os.path.join(d, "c"), 128, M=16, ef_construction=100, fsync=policy)
            t = time.perf_counter()
            for i in range(0, n, bs):
                c.upsert(list(range(i, min(i + bs, n))), X[i:i + bs])
            dt = time.perf_counter() - t
            c.close()
            shutil.rmtree(d)
            rows.append(dict(fsync=policy, batch=bs, vectors=n, vectors_per_s=round(n / dt)))
            print(rows[-1])
    write(rows, "ingest.csv")


def percentile(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p / 100 * len(xs)))]


def http():
    X, Q = load(100_000, 2_000)
    d = tempfile.mkdtemp()
    port = 8765
    env = {**os.environ, "MVDB_DATA": d}
    srv = subprocess.Popen([sys.executable, "-m", "uvicorn", "minivectordb.server:app", "--port",
                            str(port), "--log-level", "warning"], env=env)
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(100):
            try:
                httpx.get(url + "/health")
                break
            except httpx.TransportError:
                time.sleep(0.1)
        with httpx.Client(base_url=url, timeout=60) as c:
            c.post("/collections", json={"name": "sift", "dim": 128}).raise_for_status()
            t = time.perf_counter()
            for i in range(0, len(X), 1000):
                items = [{"id": i + j, "vector": v.tolist()} for j, v in enumerate(X[i:i + 1000])]
                c.post("/collections/sift/upsert", json={"items": items}).raise_for_status()
            load_s = time.perf_counter() - t
            print(f"loaded 100k over HTTP in {load_s:.1f}s")
            body = [{"vector": q.tolist(), "k": 10, "ef": 64} for q in Q]
            for b in body[:100]:
                c.post("/collections/sift/search", json=b)
            lat = []
            for b in body[:1000]:
                t = time.perf_counter()
                c.post("/collections/sift/search", json=b).raise_for_status()
                lat.append((time.perf_counter() - t) * 1000)

        def worker(chunk, out):
            with httpx.Client(base_url=url, timeout=60) as cc:
                for b in chunk:
                    cc.post("/collections/sift/search", json=b).raise_for_status()
                out.append(len(chunk))

        done = []
        ths = [threading.Thread(target=worker, args=(body[i::8], done)) for i in range(8)]
        t = time.perf_counter()
        for th in ths:
            th.start()
        for th in ths:
            th.join()
        qps8 = sum(done) / (time.perf_counter() - t)
    finally:
        srv.terminate()
        srv.wait()

    coll = Collection(os.path.join(d, "sift"))
    inproc = []
    for q in Q[:1000]:
        t = time.perf_counter()
        coll.search(q, 10, 64)
        inproc.append((time.perf_counter() - t) * 1000)
    raw = []
    for q in Q[:1000]:
        t = time.perf_counter()
        coll.index.search(q, 10, 64)
        raw.append((time.perf_counter() - t) * 1000)
    coll.close()
    shutil.rmtree(d)
    rows = [
        dict(path="C++ index call", p50_ms=statistics.median(raw), p99_ms=percentile(raw, 99)),
        dict(path="Python Collection.search", p50_ms=statistics.median(inproc), p99_ms=percentile(inproc, 99)),
        dict(path="HTTP (FastAPI + JSON), 1 client", p50_ms=statistics.median(lat), p99_ms=percentile(lat, 99)),
    ]
    for r in rows:
        r["p50_ms"], r["p99_ms"] = round(r["p50_ms"], 3), round(r["p99_ms"], 3)
        print(r)
    print(f"HTTP throughput, 8 clients: {qps8:.0f} req/s")
    rows.append(dict(path="HTTP, 8 concurrent clients (req/s)", p50_ms=round(qps8), p99_ms=""))
    write(rows, "http.csv")


def write(rows, name):
    with open(os.path.join(RES, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    ingest()
    http()
