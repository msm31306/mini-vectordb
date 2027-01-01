"""What does real deletion cost? Plain collections vs erasable ones, same build,
same data, operations interleaved (A/B/A/B) so throttling hits both equally.

    python bench/run_erasure.py [--n 100000] [--dim 128]

Writes bench/results/erasure.json.
"""
import argparse
import json
import os
import platform
import shutil
import tempfile
import time

import numpy as np

from minivectordb.collection import Collection
from minivectordb.sealed import SealedCollection


def pct(xs, p):
    return round(float(np.percentile(xs, p)) * 1000, 3)


def folder_bytes(path):
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--out", default="bench/results/erasure.json")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    centers = rng.standard_normal((500, a.dim))
    def data(n):
        return (centers[rng.integers(0, 500, n)] + 0.6 * rng.standard_normal((n, a.dim))).astype(np.float32)
    X, Q, E = data(a.n), data(2000), data(2000)
    meta = [{"group": i % 50} for i in range(a.n)]
    root = tempfile.mkdtemp()
    def open_(kind, **kw):
        p = os.path.join(root, kind)
        # No auto-compaction: it would add background load to whichever side it hits.
        if kind == "plain":
            return Collection(p, compact_ratio=0, **kw)
        return SealedCollection(p, p + "-keys", compact_ratio=0, **kw)
    kinds = ("plain", "erasable")
    res = {k: {} for k in kinds}
    cs = {k: open_(k, dim=a.dim) for k in kinds}
    t = {k: 0.0 for k in kinds}
    for i in range(0, a.n, 1000):
        for k in kinds:
            s = time.perf_counter()
            cs[k].upsert(list(range(i, min(i + 1000, a.n))), X[i : i + 1000], meta[i : i + 1000])
            t[k] += time.perf_counter() - s
    for k in kinds:
        res[k]["bulk_insert_per_s"] = round(a.n / t[k])

    def timed(fn, reps):
        out = {k: [] for k in kinds}
        for j in range(reps):
            for k in kinds if j % 2 else kinds[::-1]:
                s = time.perf_counter()
                fn(cs[k], j)
                out[k].append(time.perf_counter() - s)
        return out

    def record(name, fn, reps):
        for k, xs in timed(fn, reps).items():
            res[k][f"{name}_p50_ms"], res[k][f"{name}_p95_ms"] = pct(xs, 50), pct(xs, 95)

    record("search", lambda c, j: c.search(Q[j % 2000], 10, 64), 6000)
    record("insert_one", lambda c, j: c.upsert([a.n + j], E[j : j + 1], [{"group": 1}]), 2000)
    record("replace_one", lambda c, j: c.upsert([j], E[j : j + 1], [{"group": 1}]), 300)
    record("delete_one", lambda c, j: c.delete([1000 + j]), 300)
    record("delete_100", lambda c, j: c.delete(list(range(5000 + 100 * j, 5100 + 100 * j))), 30)
    record("search_after_deletes", lambda c, j: c.search(Q[j % 2000], 10, 64), 4000)
    for k in kinds:
        c = cs[k]
        s = time.perf_counter()
        c.compact()
        res[k]["compact_s"] = round(time.perf_counter() - s, 2)
        s = time.perf_counter()
        c.snapshot()
        res[k]["snapshot_s"] = round(time.perf_counter() - s, 2)
        res[k]["snapshot_bytes"] = folder_bytes(os.path.join(root, k, f"snap-{c.snap_seq:06d}"))
        c.close()
        s = time.perf_counter()
        cs[k] = c = open_(k)
        res[k]["open_s"] = round(time.perf_counter() - s, 2)
    # Worst case for a restart: a delete killed the saved graph, then a crash.
    c = cs["erasable"]
    c.delete([a.n - 1])
    c._closed = c.wal._closed = True
    c.keys.close()
    s = time.perf_counter()
    c = open_("erasable")
    res["erasable"]["open_after_delete_and_crash_s"] = round(time.perf_counter() - s, 2)
    assert c.recovery["graph"] == "rebuilt"
    res["erasable"]["key_folder_bytes"] = folder_bytes(os.path.join(root, "erasable-keys"))
    c.close()
    cs["plain"].close()
    shutil.rmtree(root)
    report = {"machine": f"{platform.system()} {platform.machine()}, {os.cpu_count()} cores",
              "n": a.n, "dim": a.dim, "fsync": "always", **res}
    with open(a.out, "w") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
