# mini-vectordb: plan

## Goal

A small vector database built from scratch: a hand-written HNSW index, a REST API, crash-safe persistence, and an honest recall vs speed benchmark against FAISS on a standard dataset. Same standard as the previous projects: measured numbers, charts, README that leads with the result, plain-language explainer.

## Draft v1 (before review)

- HNSW index in Python + numpy, plus a brute-force baseline.
- FastAPI server: insert, search, delete, optional metadata filter.
- Persistence: snapshot + write-ahead log (WAL).
- Benchmark recall@10 vs QPS against FAISS on SIFT1M.
- Docker, tests, README with charts, docs/EXPLAINED.md.

## Senior review of v1

Reviewing this as someone who has run vector search in production and interviews backend / ML infra candidates:

1. **Pure-Python HNSW makes the headline benchmark meaningless.** A Python inner loop is 100x+ slower than FAISS, so the chart only says "Python is slow". Building SIFT1M would take hours. Fix: write the index in C++17, expose it to Python with pybind11, release the GIL during search. Python stays for the API, tests and benchmarks.
2. **"Benchmark against FAISS" needs to be defined or it is not credible.** Fix: same algorithm (FAISS `IndexHNSWFlat`), same `M` and `efConstruction`, sweep `efSearch`, both single-threaded, same machine. Report the recall@10 vs QPS curve, build time and memory per vector. Ground truth from exact search. Second dataset with cosine distance (GloVe-100) because SIFT is known to be easy.
3. **Delete in HNSW is the part people hand-wave.** Fix: tombstones (deleted nodes still route the graph but never appear in results), plus a documented compaction path (rebuild from live vectors). Say this plainly in the README.
4. **Metadata filtering done naively breaks recall.** If you search then filter, a selective filter returns fewer than k results. Fix: filter during graph traversal, and when the filter matches few items, switch to brute force over the matching ids. This is what real vector DBs do and is a strong interview topic.
5. **Concurrency was not mentioned.** Fix: one reader-writer lock inside the index (many searches in parallel, inserts exclusive). Test concurrent insert + search.
6. **Persistence must be proven, not claimed.** Fix: WAL records with length + CRC32, fsync policy setting, snapshot written to a temp file then atomically renamed, WAL truncated after snapshot. Recovery = load snapshot + replay WAL, ignoring a torn last record. Test it by SIGKILL-ing a real server process mid-write and checking every acknowledged insert survives.
7. **Do not rebuild the graph on startup.** Save the graph itself in a binary format so restart is seconds, not minutes.
8. **JSON over HTTP dominates latency for small vectors.** Fix: benchmark the index in-process (the fair comparison with FAISS), and report HTTP overhead separately with a small load test.
9. **Show one real optimization with before/after.** Profile, find the distance function hot spot, add a NEON (ARM SIMD) kernel, measure the gain. That is a better story than "I wrote HNSW".
10. **Docker is not installed on the Mac.** Write the Dockerfile and verify it in GitHub Actions CI (build + tests on Linux), so it is not an untested file.
11. **Cut Raft.** It is a separate project. Note it as future work.

## Final plan (v2)

| Milestone | What | Done when |
|---|---|---|
| M1 Index core | C++17 brute-force + HNSW (L2, cosine), tombstone delete, pybind11 bindings, GIL released, reader-writer lock | pytest: recall@10 > 0.95 vs brute force on random data, delete never returns deleted ids, concurrent insert + search is safe |
| M2 Storage + API | Binary index save/load, WAL + snapshot + recovery, FastAPI (collections, upsert, search, delete, metadata filter, snapshot), filtered search with brute-force fallback | Crash test passes (SIGKILL, restart, all acked writes present), filter tests pass |
| M3 Benchmark | Dataset script (SIFT1M, GloVe-100 from ann-benchmarks), runner vs FAISS HNSW + exact, recall/QPS sweep, build time, memory, NEON optimization before/after, HTTP overhead test, charts | CSVs + PNG charts in `bench/results/` |
| M4 Ship | Dockerfile, GitHub Actions CI, README (result first), docs/EXPLAINED.md with interview questions, LinkedIn draft | CI green, pushed |

Push to `github.com/msm31306/mini-vectordb` after each milestone.

Future work: Raft replication, product quantization (compress vectors), multi-threaded build.
