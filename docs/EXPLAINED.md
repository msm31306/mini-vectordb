# Vector search, explained

## The problem

An embedding model turns text, images or audio into a list of numbers (a vector), so that similar things get vectors that are close together. "Find documents like this one" becomes "find the vectors closest to this vector". That is the core of semantic search, recommendations and RAG (retrieval for LLMs).

The obvious way is to compare the query with every stored vector and keep the closest 10. That is **brute force**, and it is exact. It is also slow at scale: 1 million SIFT vectors x 128 numbers = 128 million multiply-adds per query. The 512 MB of vectors must stream from memory for every query, so one Apple M3 core manages about 90 queries per second (measured: 88), and it gets linearly worse as data grows.

**Approximate nearest neighbor (ANN)** search gives up a little accuracy for a lot of speed. We measure accuracy as **recall@10**: of the true 10 nearest neighbors, how many did we return? 0.95 means 9.5 out of 10 on average.

## HNSW: a map with highways

HNSW (Hierarchical Navigable Small World) builds a graph: every vector is a node, linked to some of its nearest neighbors.

**Searching one layer (greedy walk):** start at some node. Look at its neighbors. Move to whichever is closest to the query. Repeat until no neighbor is closer. Like asking for directions in a city: each person points you to someone who lives closer to your destination.

A pure greedy walk gets stuck in local dead ends, so we keep a list of the best `ef` candidates found so far, not just one, and keep expanding the most promising one until nothing better turns up. **`ef` is the main speed vs accuracy knob**: bigger list, more nodes visited, higher recall, slower.

**The hierarchy (the "H"):** walking a city street by street is slow if you start far away. So every node also gets a random level: all nodes are on level 0, about 1 in 16 is also on level 1, 1 in 256 on level 2, and so on. Upper levels are sparse, with long links: highways. A search starts at the top level, takes the highway to the right region, drops a level, and refines, until it does the careful `ef`-wide search on level 0.

**Building it:** insert vectors one at a time. Each new vector does a search to find its nearest neighbors on each of its levels, then links to `M` of them (and they link back). If a neighbor now has too many links, it keeps only its best ones.

**The neighbor-selection trick:** the naive choice is "link to the M closest". But if those M are all in one tight clump, they add nothing beyond the first one. HNSW keeps a candidate only if it is closer to the new node than to any neighbor already picked. This spreads links in different directions, which keeps the graph navigable. Without it recall drops sharply on clustered data.

## Parameters

| Knob | What it does | Trade-off |
|---|---|---|
| `M` (16) | links per node (level 0 gets 2M) | more = better recall, more memory, slower build |
| `efConstruction` (200) | candidate list size while building | more = better graph, slower build |
| `efSearch` (`ef`) | candidate list size while searching | more = better recall, slower queries; tune per request |

## Deletes: tombstones

Removing a node from the graph would cut paths that other searches rely on. So a delete only marks the node as dead (a tombstone). Searches still walk through it but never return it. The cost: dead nodes still take memory and search time. Compaction rebuilds the graph from live vectors only. It starts by itself once tombstones are over 20% of the graph, and runs in the background: it copies the live vectors, builds a new graph while the old one keeps serving reads and writes, replays the writes that happened meanwhile, then swaps. Real systems (Lucene, Milvus, Qdrant) do the same thing under different names.

## Filters: when to leave the graph

"Find similar products, but only in stock and in category=shoes". Two naive options both break:

- **search then filter:** get the top 10, drop the ones that don't match. With a 1% filter you usually end up with 0 results.
- **filter during the graph walk:** walk through non-matching nodes but only collect matching ones. Correct, but with a 1% filter the walk must visit a huge part of the graph to find 10 matches.

The fix: if few vectors match, skip the graph and scan only the matching ones exactly. The matching ids come from an **inverted index** (field -> value -> set of ids), so finding them is cheap. mini-vectordb switches at 2% by default; the benchmark (`filtered_search.png`) shows where the crossover is.

## Durability: the write-ahead log

The index lives in RAM. If the process dies, RAM is gone. The rule every database follows: **write it to the log on disk first, then apply it, then say "OK".**

- Each write becomes a record in the WAL: `[length][checksum][data]`.
- `fsync` forces the record onto the disk before we acknowledge. On macOS plain `fsync` is not enough (the drive may keep data in its own cache), so we use `F_FULLFSYNC`, like SQLite does.
- After a crash we replay the log. A crash in the middle of writing leaves a half record at the end; its length or checksum will not match, so we cut it off. That write was never acknowledged, so nothing promised is lost.
- Snapshot files carry a checksum too, and loading checks that every graph link points to a real node. A damaged snapshot stops startup with an error instead of crashing later or returning wrong results.

**fsync policies:** `always` (sync before every OK, safest, slowest), `interval` (sync every 100 ms in the background, may lose the last 100 ms on power loss, like Redis), `never`. Because one fsync costs about the same for 1 record or 256, batching writes into one request multiplies throughput.

**Group commit** does the same for many small clients. Each write is appended to the log in order, then waits for the disk. If an fsync is already running, it just waits for the next one; the first waiter becomes the "leader" and runs one fsync that covers everyone who is waiting. Then the writes are applied to the index in log order, so a reader never sees a write that is not yet on disk, and replay after a crash produces exactly the same state. Postgres, MySQL and Kafka all do this.

**Snapshots** stop the log from growing forever. Save the whole index to a new folder, then atomically switch a `CURRENT` pointer file to it (write temp file, then `rename`, which is atomic), then delete the old snapshot and log. A crash at any step leaves `CURRENT` pointing to a complete snapshot plus a log with everything after it.

The test `tests/test_crash.py` proves it: start a real server, write from 3 threads, `kill -9` it, restart, check every acknowledged id is there with the right vector.

## Why C++ for the core

A Python loop does maybe 10-50 million simple operations per second; one HNSW query at high recall does thousands of distance computations of 128 multiply-adds each. Written in Python the benchmark would only measure the Python interpreter. The core is C++17, exposed with pybind11. Every call that does real work releases Python's GIL, so the API server's threads can search in parallel. A reader-writer lock inside the index lets many searches run at once; an insert takes the lock alone for the fraction of a millisecond it needs to link its node.

## The optimizations that mattered

1. **SIMD (NEON on Apple Silicon, AVX2 on Intel/AMD).** The distance function is where nearly all the time goes. The compiler will not vectorize a float sum on its own, because changing the order of float additions changes the result slightly and it must keep your order. So we write it with NEON intrinsics: 4 accumulators x 4 lanes = 16 floats per loop iteration using fused multiply-add. About 2x faster search and 2.8x faster build.
2. **Prefetching.** Graph search jumps randomly around memory, so the CPU keeps waiting for vectors to arrive from RAM. While computing the distance to one neighbor, we tell the CPU to start loading the next neighbor's vector. About 20% faster on 200k+ vectors, where data no longer fits in cache.

## Interview questions you should be able to answer

1. **Why not just brute force?** Linear in data size. Fine under ~100k vectors or with a GPU; at millions it is too slow per query. Also exact search is the ground truth for measuring recall.
2. **What does `ef` trade off?** Recall vs latency, per query, with no rebuild. `M` and `efConstruction` are fixed at build time.
3. **HNSW vs IVF (FAISS IndexIVF)?** IVF clusters vectors with k-means and searches only the nearest clusters. Less memory, faster build, easier to compress with product quantization, but usually lower recall at the same speed. HNSW is faster and more accurate but memory-heavy (the graph adds ~150 bytes per vector here, on top of 512 bytes for a 128-dim vector).
4. **How do deletes work in HNSW?** Tombstones plus periodic rebuild. Explain why physically removing nodes damages the graph.
5. **Filtered search: what goes wrong and how do you fix it?** Post-filtering returns too few results; in-graph filtering gets slow for selective filters; switch to brute force over the matches below a threshold.
6. **What happens if the server crashes mid-write?** Walk through WAL, checksum, torn tail, replay, snapshot pointer swap.
7. **How do you make many small durable writes fast?** Group commit: one fsync covers every writer waiting at that moment. Explain why the apply order must match the log order.
8. **Is fsync enough?** Not on macOS (`F_FULLFSYNC`); and the directory must be fsynced after a rename so the new name survives.
9. **How would you scale this to 1 billion vectors?** Shard by id across machines and merge top-k from each shard; compress vectors with product quantization (8-32x less memory); keep the graph in RAM and full vectors on SSD (DiskANN); replicate each shard with Raft for availability.
10. **Why release the GIL?** Without it, only one Python thread runs at a time, so concurrent API requests would search one after another.
11. **How did you make the benchmark fair?** Same algorithm and parameters, one thread each, same queries and ground truth, interleaved runs so thermal throttling hits everyone equally, median of 3 runs. And say where it does not generalize: the lead over FAISS and hnswlib is on Apple Silicon; on x86 they are close.
