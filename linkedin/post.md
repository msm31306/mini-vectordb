I built a vector database from scratch, and its search index ended up 18% faster than FAISS on the standard SIFT1M benchmark.

mini-vectordb is the engine behind semantic search and RAG, written by hand: an HNSW graph index in C++ with Python bindings, a REST API, and storage that survives a crash.

The numbers (1 million vectors, one CPU core, Apple M3 laptop):
- 5,930 searches/s at 0.99 recall@10, vs 5,030 for FAISS and 2,930 for hnswlib with the same graph settings
- Same recall as both at every setting, so the graph itself is correct; the speed comes from engineering
- Index build 241 s vs 275 s (FAISS) and 457 s (hnswlib)

What moved the needle:
1. NEON SIMD distance kernels plus prefetching the next vector during the graph walk: 2x faster search. Compilers won't vectorize a float sum for you, because reordering float math changes the result.
2. Filtered search: with a filter matching 0.1% of the data, graph search does 23 queries/s and brute force over the matches does 38,700. The index switches strategy automatically.
3. Group commit: a real disk sync on macOS takes about 3 ms, so 1 write per sync caps out at 338 writes/s. Batching 256 per sync gives 19,700/s with the same guarantee.

Honest caveats: hnswlib has no ARM SIMD path, so part of that gap is Apple Silicon specific. And the HTTP layer adds 9x the search time itself (0.59 ms vs 0.065 ms), which is why production systems use binary protocols.

Durability is tested, not claimed: a test starts the server, writes from 3 threads, kill -9s it, and checks every acknowledged write survived.

Code, charts and a plain-language explainer: https://github.com/msm31306/mini-vectordb

#VectorSearch #MachineLearning #Backend #CPlusPlus #MLInfrastructure
