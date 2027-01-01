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

## Deletes: tombstones, and why they are not enough

The usual way to delete from HNSW is a tombstone. Removing a node would cut paths that other searches rely on, so the node is only marked as dead. Searches still walk through it but never return it. Later a compaction rebuilds the graph from live vectors only, in the background: it copies the live vectors, builds a new graph while the old one keeps serving, replays the writes that happened meanwhile, then swaps.

That makes a record disappear from search results. It does not make the data disappear. I checked my own database after a delete and found the vector and the name still in the snapshot file, in the log, in every backup, and even in free disk blocks after a compaction. And a vector is not anonymous: if you have the embedding model, you can guess sentences until one lands on the same spot.

**The fix: encrypt, then lose the key.** Every record has its own key. All copies on disk are encrypted with it. Deleting means destroying that one key, and then every copy is noise, also the backup on a drive in another building.

**Destroying a key is harder than it sounds.** A key file also has old copies on disk. So the keys form a tree: each page of keys is encrypted with a key from the page above it, and only the top key is stored in the open, in a tiny file that is overwritten in place. Destroying any key means rewriting 4 small pages and replacing that one top key.

**Links leak too.** Even without the vector, the graph says who its neighbors were. If all neighbors are diabetes patients, the deleted one probably was too. So the graph file has its own key, replaced on every delete, and in memory the node is really taken out. Its neighbors get new links, chosen from the neighbors of the deleted node, so that searches still find their way.

The price: a delete takes milliseconds instead of a fraction of one, and after a crash right after a delete the graph has to be rebuilt. The full design and its limits are in [DELETION.md](DELETION.md).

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
4. **How do deletes work in HNSW?** Usually tombstones plus periodic rebuild. Here the node is taken out and its neighbors are linked to each other. Explain why removing it without that repair damages the graph.
5. **Filtered search: what goes wrong and how do you fix it?** Post-filtering returns too few results; in-graph filtering gets slow for selective filters; switch to brute force over the matches below a threshold.
6. **What happens if the server crashes mid-write?** Walk through WAL, checksum, torn tail, replay, snapshot pointer swap.
7. **How do you make many small durable writes fast?** Group commit: one fsync covers every writer waiting at that moment. Explain why the apply order must match the log order.
8. **Is fsync enough?** Not on macOS (`F_FULLFSYNC`); and the directory must be fsynced after a rename so the new name survives.
9. **How would you scale this to 1 billion vectors?** Shard by id across machines and merge top-k from each shard; compress vectors with product quantization (8-32x less memory); keep the graph in RAM and full vectors on SSD (DiskANN); replicate each shard with Raft for availability.
10. **Why release the GIL?** Without it, only one Python thread runs at a time, so concurrent API requests would search one after another.
11. **How did you make the benchmark fair?** Same algorithm and parameters, one thread each, same queries and ground truth, interleaved runs so thermal throttling hits everyone equally, median of 3 runs. And say where it does not generalize: the lead over FAISS and hnswlib is on Apple Silicon; on x86 they are close.
12. **Is a deleted vector really gone in a normal vector database?** Not at once. It stays in files until a compaction, and in backups after that. Researchers showed it ("Ghost Vectors", 2026). I reproduced it in my own database, and then built a fix.
13. **Why not overwrite the record on disk?** You would have to find every copy: log, snapshots, backups, blocks the filesystem moved. Destroying one key reaches all of them at once.
14. **Where is the weak point of destroying keys?** The key store. If it was copied before the delete, the record can be read. So it lives in its own folder that is never backed up, and losing it loses the data.
15. **Why a tree of keys and not a list?** A list would have to be rewritten and erased completely on every delete. With a tree only 4 pages change, and only the 512-byte root has to be erased in place.
16. **What happens if the power fails in the middle of a delete?** The log record is on disk before the key is touched. On restart the log says which keys must go, and they are destroyed before the server answers anything.
17. **Why encrypt the graph links?** In my test, links alone gave away the diagnosis of 98 of 100 deleted patients.
18. **Does this make the app GDPR compliant?** No software can claim that alone. It covers the database. The original files, the application's logs and a model that read the text need their own answer.
