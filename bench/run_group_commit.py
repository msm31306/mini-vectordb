"""Group commit benchmark: many clients, one vector per write, fsync=always.

Each thread acts like one API client sending single-vector upserts. Without
group commit every write pays its own fsync, so adding clients does not help.
With group commit, writes that arrive while an fsync is running share the next
one, so throughput grows with the number of concurrent writers.

Usage: python bench/run_group_commit.py [--seconds 3] [--out results/group_commit.csv]
"""
import argparse
import csv
import os
import platform
import shutil
import tempfile
import threading
import time

import numpy as np

from minivectordb.collection import Collection

HERE = os.path.dirname(os.path.abspath(__file__))
D = 128


def run(threads: int, seconds: float) -> float:
    d = tempfile.mkdtemp()
    c = Collection(os.path.join(d, "c"), D, M=16, ef_construction=100, fsync="always")
    rng = np.random.default_rng(0)
    X = rng.standard_normal((4096, D)).astype(np.float32)
    counts = [0] * threads
    stop = time.perf_counter() + seconds

    def client(t: int) -> None:
        i = 0
        while time.perf_counter() < stop:
            c.upsert([t * 10_000_000 + i], X[(t * 31 + i) % len(X)][None, :])
            i += 1
        counts[t] = i

    ts = [threading.Thread(target=client, args=(t,)) for t in range(threads)]
    start = time.perf_counter()
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    rate = sum(counts) / (time.perf_counter() - start)
    syncs = getattr(c.wal, "syncs", None) or sum(counts)  # old code: one fsync per write
    c.close()
    shutil.rmtree(d)
    return rate, sum(counts) / max(syncs, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", default=os.path.join(HERE, "results", "group_commit.csv"))
    args = ap.parse_args()
    rows = []
    for n in (1, 2, 4, 8, 16):
        r, per_sync = run(n, args.seconds)
        rows.append(dict(label=args.label, machine=platform.machine(), clients=n,
                         writes_per_s=round(r), writes_per_fsync=round(per_sync, 1)))
        print(rows[-1])
    new = not os.path.exists(args.out)
    with open(args.out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
