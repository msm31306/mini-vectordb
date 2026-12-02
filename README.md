# mini-vectordb

**A vector database written from scratch. On SIFT1M at 0.99 recall@10, on one core of an Apple M3, its hand-written HNSW index runs 5,930 queries/s: 18% faster than FAISS (5,030) and 2x faster than hnswlib (2,930) on the same graph settings. Writes survive `kill -9`.**

Measured on an Apple M3 MacBook Air (fanless, 24 GB), one thread per library, M=16, efConstruction=200, 10,000 queries, median of 3 runs.

![Recall vs QPS, SIFT1M](bench/results/sift-128-euclidean_recall_qps.png)

## What it is

- **HNSW index in C++17** (`src/cpp/hnsw.hpp`, ~670 lines with save/load), written from the paper. Includes the neighbor-selection heuristic, tombstone deletes, filtered search, checksummed binary save/load, and a reader-writer lock: many searches run in parallel, and an insert briefly blocks them while it links its node. Exposed to Python with pybind11; every call that does real work (search, add, save, load) releases the GIL.
- **NEON (ARM) and AVX2 (x86) distance kernels** plus memory prefetching during graph walks. Together they doubled search speed.
- **Durable storage:** a write-ahead log with CRC32 checksums and real group commit (concurrent writers share one fsync), atomic snapshots with their own CRC32, and crash recovery that drops a torn last record.
- **Background compaction:** deletes are tombstones; once they pass 20% of the graph, the index is rebuilt in the background while reads and writes continue.
- **Metadata filters** through an inverted index. Search switches between filtered graph search and brute force depending on how selective the filter is.
- **REST API** (FastAPI): collections, upsert, search, delete, get, snapshot, compact.
- **Tests:** 57 pytest tests, including a real `kill -9` crash test, group commit ordering, and corrupted snapshot files. A C++ stress test runs clean under ThreadSanitizer and AddressSanitizer/UBSan. CI on Linux (tests, sanitizers, Docker build and smoke test); the NEON path is tested locally on Apple Silicon.

New to vector search? Read [docs/EXPLAINED.md](docs/EXPLAINED.md) (plain-language explanation plus interview questions).

## Results

### Recall vs speed (single thread, queries/s at a given recall@10)

| Dataset | Recall@10 | mini-vectordb | FAISS HNSW | hnswlib | mini-vectordb before SIMD + prefetch |
|---|---:|---:|---:|---:|---:|
| SIFT1M (1M x 128, L2) | 0.90 | **19,800** | 17,160 | 9,160 | 9,570 |
| | 0.95 | **12,970** | 11,980 | 6,470 | 6,550 |
| | 0.99 | **5,930** | 5,030 | 2,930 | 3,060 |
| GloVe-100 (1.18M x 100, cosine) | 0.80 | **7,250** | 5,980 | 3,680 | 3,720 |
| | 0.90 | **2,310** | 1,710 | 1,230 | 1,240 |

Values are interpolated between measured `efSearch` points (raw: [sift CSV](bench/results/sift-128-euclidean.csv), [glove CSV](bench/results/glove-100-angular.csv)). Brute force for reference: 88 queries/s (mine) and 95 (FAISS `IndexFlatL2`) on SIFT1M, both exact.

| Build (1 thread) | mini-vectordb | FAISS HNSW | hnswlib |
|---|---:|---:|---:|
| SIFT1M | **241 s** | 275 s | 457 s |
| GloVe-100 | **344 s** | 424 s | 695 s |
| Memory per vector, SIFT1M | 662 B* | 656 B | 661 B |

\* Vectors + graph in RAM. It leaves out the id hash map (about 40 more bytes per vector), so mine is really about 700 B. The FAISS and hnswlib numbers are their saved file sizes.

![Recall vs QPS, GloVe-100](bench/results/glove-100-angular_recall_qps.png)

### How to read these numbers

- **Same algorithm, so the same recall.** At each `efSearch` all three reach almost the same recall (FAISS is slightly higher at small ef). That is a correctness check: my graph is as good as the reference implementations. The speed difference is engineering.
- **The win over hnswlib is an ARM detail, not a better algorithm.** hnswlib has hand-written SSE/AVX kernels but no NEON path, so on Apple Silicon it runs scalar code. It lands right on top of my own "before optimization" line. On an x86 server hnswlib would be much closer.
- **FAISS is the fairer rival.** It has ARM SIMD. Mine is 8 to 35% faster at equal recall. My best guess is prefetching plus less per-query overhead: FAISS's HNSW is general-purpose (pluggable distance computers, more bookkeeping). I haven't profiled FAISS to confirm.
- **GloVe is harder than SIFT.** The same settings only reach 0.93 recall at ef=512. Word embeddings have high intrinsic dimension and hub points that attract many links. Reaching 0.95+ needs larger `M`.
- **Caveat:** this is one fanless laptop. I interleaved the systems at every ef point so thermal throttling hits them equally, and took the median of 3 runs.
- **On x86 the lead disappears.** A quick check on a 4-vCPU Intel Xeon cloud VM (100k synthetic clustered vectors, AVX2 path, same settings) put them close together: hnswlib was fastest at every ef (3 to 17% ahead of mine), and mine was level with FAISS. That run used synthetic data, so treat it as a sanity check, not a result. The 18% is an Apple M3 number.

### The optimization: before and after

| SIFT1M, ef=64 | queries/s | change |
|---|---:|---:|
| Scalar distance, no prefetch | 5,550 | |
| + NEON SIMD distance (16 floats per loop iteration) and prefetching the next neighbor's vector | 11,140 | **2.0x** |

Build time also dropped about 2.8x (measured on 20k vectors). The compiler does not vectorize the plain float loop because reordering float additions changes the result, so the kernel is written with intrinsics.

### Filtered search: when to leave the graph

![Filtered search](bench/results/filtered_search.png)

With a filter, HNSW has to walk past non-matching nodes. When only 0.1% of vectors match, filtered graph search manages 23 queries/s, while scanning just the matching ids gets 38,700 (with exact results). The crossover is between 1% and 3% (at 1% brute force is 19x faster, at 3% the graph is 1.3x faster). The index switches automatically at 2% (`brute_force_ratio`), so the "auto" line follows the better of the two. ([CSV](bench/results/filtered.csv))

While building this I found the first filtered version spent most of its time on setup, not search: it built a 1M-entry bitmap with hash lookups on every query. Replacing that with a binary search over sorted allowed ids made 30%-selectivity queries 2.3x faster (1,050 to 2,380 queries/s).

### Durability costs: batching and group commit

| fsync policy | batch 1 (vectors/s) | batch 256 (vectors/s) |
|---|---:|---:|
| `always` (sync before every ack) | 338 | **19,720** |
| `interval` (sync every 100 ms) | 21,150 | 25,330 |
| `never` | 22,510 | 25,480 |

On macOS a real sync (`F_FULLFSYNC`, which also flushes the drive's cache) costs about 3 ms. With one vector per request that caps writes at ~340/s. Batching 256 vectors behind one sync is 58x faster with the same guarantee. ([CSV](bench/results/ingest.csv))

Batching only helps a client that sends big requests. **Group commit** helps many clients that each send one vector: while one fsync is running, new writes pile up, and the next fsync covers all of them. Writes are still applied in log order and only become visible once they are on disk.

| Concurrent clients, 1 vector each, `fsync=always` | before (vectors/s) | with group commit | writes per fsync |
|---|---:|---:|---:|
| 1 | 1,650 | 1,580 | 1.0 |
| 4 | 1,530 | 2,630 | 1.5 |
| 16 | 1,510 | **2,920** | 1.8 |

![Group commit](bench/results/group_commit.png)

Measured on a Linux cloud VM where an fsync costs only 0.3 ms, so Python and the graph insert are the bottleneck and the gain is 1.9x. Before the change, adding clients did nothing because every write held the lock through its own fsync. ([CSV](bench/results/group_commit.csv), `python bench/run_group_commit.py`)

### What HTTP costs

| Path (100k SIFT vectors, ef=64) | p50 | p99 |
|---|---:|---:|
| C++ index call | 0.065 ms | 0.085 ms |
| Python `Collection.search` | 0.068 ms | 0.092 ms |
| HTTP (FastAPI + JSON), 1 client | 0.59 ms | 0.70 ms |

The search takes 65 microseconds and the HTTP layer adds 9x that, mostly JSON-encoding 128 floats and FastAPI request handling. With 8 concurrent clients the server handles 3,460 searches/s. A production system would use a binary protocol (gRPC with raw float arrays) for exactly this reason. ([CSV](bench/results/http.csv))

### Crash safety

`tests/test_crash.py` starts a real server, writes from 3 threads, sends `SIGKILL`, restarts, and checks that every acknowledged write is present with the exact vector. It runs twice: with and without a snapshot taken mid-run. Other tests cover a torn last record, a corrupted checksum, and a crash halfway through a snapshot.

## Run it

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pip install --no-build-isolation -e .
pytest -q
```

Server:

```bash
MVDB_DATA=./data uvicorn minivectordb.server:app --port 8000
```

or with Docker:

```bash
docker build -t mini-vectordb . && docker run -p 8000:8000 -v mvdb:/data mini-vectordb
```

```bash
curl -X POST localhost:8000/collections -H 'content-type: application/json' \
  -d '{"name": "docs", "dim": 3, "metric": "cosine"}'
curl -X POST localhost:8000/collections/docs/upsert -H 'content-type: application/json' \
  -d '{"items": [{"id": 1, "vector": [1, 0, 0], "metadata": {"lang": "en"}},
                 {"id": 2, "vector": [0, 1, 0], "metadata": {"lang": "de"}}]}'
curl -X POST localhost:8000/collections/docs/search -H 'content-type: application/json' \
  -d '{"vector": [0.9, 0.1, 0], "k": 5, "ef": 64, "filter": {"lang": {"$in": ["en", "de"]}}}'
```

Endpoints: `POST /collections`, `GET /collections[/{name}]`, `DELETE /collections/{name}`, `POST /collections/{name}/upsert | search | delete | snapshot | compact`, `GET /collections/{name}/items/{id}`, `GET /health`. Interactive docs at `/docs`.

As a library:

```python
from minivectordb import HNSWIndex
idx = HNSWIndex(dim=128, metric="l2", M=16, ef_construction=200)
idx.add_batch(vectors, ids)
ids, dists = idx.search(query, k=10, ef=64)
```

Reproduce the benchmarks (about 1.5 hours on a laptop, ~1 GB of data):

```bash
pip install hnswlib
bench/download.sh
python bench/run_ann.py sift-128-euclidean
python bench/run_ann.py glove-100-angular
python bench/run_filtered.py
python bench/run_system.py
python bench/run_group_commit.py
python bench/plot.py
```

## Design notes and limits

- **Deletes are tombstones.** Deleted nodes keep routing the graph and are skipped in results. Compaction rebuilds from live vectors, automatically once tombstones pass 20% (or on `POST /compact`). The rebuild runs in the background; writes made during it are replayed onto the new graph before the swap.
- **Writes are ordered** per collection (one WAL), but their fsyncs are shared by group commit. Searches run in parallel. Graph build is single-threaded.
- **Snapshots block writes** of that collection while they are written (seconds at 1M vectors). Searches, including filtered ones, continue.
- **Corruption is detected, not repaired.** WAL records and snapshot files carry CRC32 checksums. A bad WAL tail is cut off; a bad snapshot stops startup with a clear error instead of loading garbage.
- **Filters** support equality and `$in` on scalar fields, ANDed across fields. `true` and `1` are different values; `1` and `1.0` are the same (like JSON numbers). No range filters yet.
- **IDs are signed 64-bit integers.** Anything else, and NaN/inf in vectors or metadata, is rejected with a 422.
- **x86 builds use AVX2 + FMA**, so they need a 2013 or newer CPU.

## Project layout

```
src/cpp/hnsw.hpp        HNSW index (insert, search, filters, deletes, locking)
src/cpp/distance.hpp    scalar, NEON and AVX2 distance kernels
src/cpp/bindings.cpp    pybind11 bindings
minivectordb/wal.py     write-ahead log
minivectordb/collection.py  collection: WAL + snapshots + metadata + filters
minivectordb/server.py  FastAPI server
bench/                  benchmark scripts, results, charts
tests/                  pytest suite + C++ sanitizer stress test
docs/PLAN.md            plan and the senior review that shaped it
docs/EXPLAINED.md       plain-language explainer + interview questions
```

## Future work

Raft replication, product quantization to cut memory 8 to 32x, multi-threaded build, range filters, a gRPC endpoint with binary vectors.
