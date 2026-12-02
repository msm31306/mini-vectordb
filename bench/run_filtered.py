"""Filtered search: graph traversal with a filter vs brute force over the matches.

A filter that matches few vectors makes HNSW walk most of the graph before it
finds k matches. Below some share, scanning only the matching vectors is both
faster and exact. The index switches strategy at brute_force_ratio (default 2%).

Usage: python bench/run_filtered.py   (needs the cached SIFT1M index from run_ann.py)
"""
import csv
import os
import time

import h5py
import numpy as np

from minivectordb import HNSWIndex

HERE = os.path.dirname(os.path.abspath(__file__))
K, EF, NQ = 10, 64, 300


def main():
    idx = HNSWIndex.load(os.path.join(HERE, "data", "cache", "sift-128-euclidean.mvdb"))
    with h5py.File(os.path.join(HERE, "data", "sift-128-euclidean.hdf5"), "r") as f:
        Q = np.ascontiguousarray(f["test"][:NQ], dtype=np.float32)
    n = len(idx)
    rng = np.random.default_rng(0)
    rows = []
    for sel in [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]:
        allowed = np.sort(rng.choice(n, int(n * sel), replace=False)).astype(np.int64)
        truth = [set(idx.search_exact(q, K, allowed)[0]) for q in Q]
        for strategy, ratio in (("graph", 0.0), ("brute", 1.0), ("auto", 0.02)):
            t = time.perf_counter()
            found = [idx.search(q, K, EF, allowed, ratio)[0] for q in Q]
            dt = time.perf_counter() - t
            rec = float(np.mean([len(set(a) & b) / K for a, b in zip(found, truth)]))
            rows.append(dict(selectivity=sel, strategy=strategy, recall=round(rec, 4),
                             qps=round(NQ / dt, 1)))
            print(rows[-1])
    out = os.path.join(HERE, "results", "filtered.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    main()
