"""Does repairing the graph after a delete keep recall? Erase 30% of the vectors,
in one batch and one by one, and compare with an index built fresh from the rest.

    python bench/run_erase_recall.py      # writes bench/results/erase_recall.json
"""
import json

import numpy as np

from minivectordb._core import HNSWIndex

N, DIM, QUERIES, K = 20_000, 64, 500, 10


def main():
    rng = np.random.default_rng(0)
    centers = rng.standard_normal((200, DIM))

    def data(n):
        return (centers[rng.integers(0, 200, n)] + 0.6 * rng.standard_normal((n, DIM))).astype(np.float32)

    X, Q = data(N), data(QUERIES)
    gone = rng.permutation(N)[: int(0.3 * N)]
    kept = np.setdiff1d(np.arange(N), gone)

    def build(ids):
        idx = HNSWIndex(DIM, "l2", M=16, ef_construction=200)
        idx.add_batch(X[ids], ids)
        return idx

    fresh, batch, single = build(kept), build(np.arange(N)), build(np.arange(N))
    batch.erase(gone.tolist())
    for g in gone.tolist():
        single.erase([g])
    truth = [set(fresh.search_exact(q, K, None)[0].tolist()) for q in Q]
    out = {"n": N, "dim": DIM, "erased": len(gone), "queries": QUERIES, "recall_at_10": {}}
    for name, idx in (("built_fresh", fresh), ("erased_in_one_batch", batch), ("erased_one_by_one", single)):
        out["recall_at_10"][name] = {
            f"ef_{ef}": sum(len(t & set(idx.search(q, K, ef, None)[0].tolist())) for q, t in zip(Q, truth))
            / (QUERIES * K) for ef in (16, 32, 64)}
    with open("bench/results/erase_recall.json", "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
