"""Recall vs QPS benchmark: mini-vectordb HNSW vs FAISS HNSW and hnswlib (+ exact baselines).

Fairness rules
- Same algorithm and parameters: M=16, efConstruction=200, sweep efSearch.
- Single thread for both (faiss.omp_set_num_threads(1)).
- Same queries, same ground truth (from the ann-benchmarks file), recall@10.
- Systems are interleaved at every efSearch so thermal throttling (fanless
  MacBook Air) hits both equally. Each point is the median of 3 runs.

Usage:  python bench/run_ann.py sift-128-euclidean [--limit N]
Datasets come from bench/download.sh (ann-benchmarks HDF5 files).
"""
from __future__ import annotations

import argparse
import csv
import os
import platform
import statistics
import time

import faiss
import h5py
import hnswlib
import numpy as np

from minivectordb import HNSWIndex

HERE = os.path.dirname(os.path.abspath(__file__))
EFS = [10, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512]
M, EFC, K = 16, 200, 10


def load(name, limit):
    with h5py.File(os.path.join(HERE, "data", f"{name}.hdf5"), "r") as f:
        X = np.ascontiguousarray(f["train"][:limit] if limit else f["train"][:], dtype=np.float32)
        Q = np.ascontiguousarray(f["test"][:], dtype=np.float32)
        gt = f["neighbors"][:, :K] if not limit else None
        metric = f.attrs["distance"]
    metric = "cosine" if metric == "angular" else "l2"
    if gt is None:  # subset: recompute exact ground truth
        Xn, Qn = (normalize(X), normalize(Q)) if metric == "cosine" else (X, Q)
        flat = faiss.IndexFlatIP(X.shape[1]) if metric == "cosine" else faiss.IndexFlatL2(X.shape[1])
        faiss.omp_set_num_threads(os.cpu_count())
        flat.add(Xn)
        gt = flat.search(Qn, K)[1]
        faiss.omp_set_num_threads(1)
    return X, Q, gt, metric


def normalize(A):
    return A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)


def recall(found, gt):
    return float(np.mean([len(set(a) & set(b)) / K for a, b in zip(found, gt)]))


def timed(fn, reps=3):
    """Median wall time over `reps` runs; returns (seconds, last result)."""
    ts, out = [], None
    for _ in range(reps):
        t = time.perf_counter()
        out = fn()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--limit", type=int, default=0, help="use only the first N base vectors")
    ap.add_argument("--reps", type=int, default=3)
    args = ap.parse_args()
    faiss.omp_set_num_threads(1)

    X, Q, gt, metric = load(args.dataset, args.limit)
    n, d = X.shape
    tag = args.dataset + (f"-{args.limit // 1000}k" if args.limit else "")
    print(f"{tag}: n={n} d={d} queries={len(Q)} metric={metric} machine={platform.machine()}")
    cache = os.path.join(HERE, "data", "cache")
    os.makedirs(cache, exist_ok=True)

    # ---------------- build (or load cached graphs) ----------------
    rows = []
    mine_path = os.path.join(cache, f"{tag}.mvdb")
    if os.path.exists(mine_path):
        mine = HNSWIndex.load(mine_path)
        mine_build = float(open(mine_path + ".time").read())
    else:
        mine = HNSWIndex(d, metric, M=M, ef_construction=EFC)
        t = time.perf_counter()
        mine.add_batch(X, np.arange(n))
        mine_build = time.perf_counter() - t
        mine.save(mine_path)
        open(mine_path + ".time", "w").write(str(mine_build))
    print(f"mini-vectordb build {mine_build:.1f}s, {mine.memory_bytes() / n:.0f} B/vector")

    Xf, Qf = (normalize(X), normalize(Q)) if metric == "cosine" else (X, Q)
    fpath = os.path.join(cache, f"{tag}.faiss")
    if os.path.exists(fpath):
        fidx = faiss.read_index(fpath)
        faiss_build = float(open(fpath + ".time").read())
    else:
        fm = faiss.METRIC_INNER_PRODUCT if metric == "cosine" else faiss.METRIC_L2
        fidx = faiss.IndexHNSWFlat(d, M, fm)
        fidx.hnsw.efConstruction = EFC
        t = time.perf_counter()
        fidx.add(Xf)
        faiss_build = time.perf_counter() - t
        faiss.write_index(fidx, fpath)
        open(fpath + ".time", "w").write(str(faiss_build))
    faiss_bytes = os.path.getsize(fpath)
    print(f"faiss build {faiss_build:.1f}s, {faiss_bytes / n:.0f} B/vector")

    hpath = os.path.join(cache, f"{tag}.hnswlib")
    hidx = hnswlib.Index(space="cosine" if metric == "cosine" else "l2", dim=d)
    if os.path.exists(hpath):
        hidx.load_index(hpath)
        hnsw_build = float(open(hpath + ".time").read())
    else:
        hidx.init_index(max_elements=n, M=M, ef_construction=EFC, random_seed=42)
        t = time.perf_counter()
        hidx.add_items(X, np.arange(n), num_threads=1)
        hnsw_build = time.perf_counter() - t
        hidx.save_index(hpath)
        open(hpath + ".time", "w").write(str(hnsw_build))
    hnsw_bytes = os.path.getsize(hpath)
    print(f"hnswlib build {hnsw_build:.1f}s, {hnsw_bytes / n:.0f} B/vector")

    # ---------------- exact baselines (subset of queries) ----------------
    nq_exact = 200
    t, (I, _) = timed(lambda: mine.search_exact_batch(Q[:nq_exact], K), 1)
    rows.append(dict(system="mini-vectordb exact", ef="", recall=recall(I, gt[:nq_exact]),
                     qps=nq_exact / t, build_s=0, bytes_per_vec=n and mine.memory_bytes() / n))
    flat = faiss.IndexFlatIP(d) if metric == "cosine" else faiss.IndexFlatL2(d)
    flat.add(Xf)
    t, (_, I) = timed(lambda: flat.search(Qf[:nq_exact], K), 1)
    rows.append(dict(system="faiss exact", ef="", recall=recall(I, gt[:nq_exact]),
                     qps=nq_exact / t, build_s=0, bytes_per_vec=4 * d))
    del flat
    for r in rows:
        print(f"{r['system']:28s} recall={r['recall']:.3f} qps={r['qps']:8.0f}")

    # ---------------- HNSW sweep, interleaved ----------------
    variants = [
        ("mini-vectordb", lambda: (setattr(mine, "simd", True), setattr(mine, "prefetch", True))),
        ("mini-vectordb (scalar, no prefetch)",
         lambda: (setattr(mine, "simd", False), setattr(mine, "prefetch", False))),
    ]
    for ef in EFS:
        for name, setup in variants:
            setup()
            t, (I, _) = timed(lambda: mine.search_batch(Q, K, ef), args.reps)
            rows.append(dict(system=name, ef=ef, recall=recall(I, gt), qps=len(Q) / t,
                             build_s=mine_build, bytes_per_vec=mine.memory_bytes() / n))
            print(f"{name:36s} ef={ef:4d} recall={rows[-1]['recall']:.4f} qps={rows[-1]['qps']:8.0f}")
        fidx.hnsw.efSearch = ef
        t, (_, I) = timed(lambda: fidx.search(Qf, K), args.reps)
        rows.append(dict(system="faiss", ef=ef, recall=recall(I, gt), qps=len(Q) / t,
                         build_s=faiss_build, bytes_per_vec=faiss_bytes / n))
        print(f"{'faiss':36s} ef={ef:4d} recall={rows[-1]['recall']:.4f} qps={rows[-1]['qps']:8.0f}")
        hidx.set_ef(ef)
        t, (I, _) = timed(lambda: hidx.knn_query(Q, K, num_threads=1), args.reps)
        rows.append(dict(system="hnswlib", ef=ef, recall=recall(I, gt), qps=len(Q) / t,
                         build_s=hnsw_build, bytes_per_vec=hnsw_bytes / n))
        print(f"{'hnswlib':36s} ef={ef:4d} recall={rows[-1]['recall']:.4f} qps={rows[-1]['qps']:8.0f}")
    mine.simd, mine.prefetch = True, True

    out = os.path.join(HERE, "results", f"{tag}.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})
    print("wrote", out)


if __name__ == "__main__":
    main()
