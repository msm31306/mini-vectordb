I built a vector database from scratch, and on my laptop its search index ran 18% faster than FAISS on the standard SIFT1M benchmark.

Vector databases are what power semantic search and RAG: you store embeddings and ask "which stored vectors are closest to this one?" mini-vectordb does that with an HNSW graph index I wrote in C++ from the original paper, with Python bindings, a REST API, metadata filters and storage that survives a crash.

Photo 1 is the main result. It shows speed (queries per second) against accuracy (recall@10) on 1 million vectors, one CPU core, Apple M3. At 0.99 recall mine does 5,930 searches/s, FAISS 5,030 and hnswlib 2,930. The dashed line is my own code before optimization. NEON SIMD distance functions plus prefetching the next vector during the graph walk doubled its speed.

Photo 2 shows filtered search ("find similar items, but only category=shoes"). When only 0.1% of items match, walking the graph manages 23 searches/s, while scanning just the matching items does 38,700. The database picks the faster strategy on its own based on how many items match.

Photo 3 shows group commit. Every write has to be forced to disk (fsync) before the server says OK, and in my first version each write waited for its own fsync while holding a lock, so adding more clients added nothing. Now writes that arrive while one fsync is running share the next one. With 16 clients that's 1.9x more writes per second, and writes still never become visible before they are on disk.

Photo 4 is the repo.

Two honest notes:
1. The speed lead is an Apple Silicon result. hnswlib has no ARM SIMD path, and on an Intel cloud VM the three libraries came out close, with hnswlib slightly ahead.
2. A code review of my first version found real bugs: filtered searches waited behind disk syncs, bad input could crash requests with a 500, and a filter for true also matched 1. All are fixed now, each with a test (57 tests, including a kill -9 crash test).

Code, charts and a plain-language explainer: https://github.com/msm31306/mini-vectordb

I'm a recent computer engineering graduate looking for junior backend or ML infrastructure roles. If your team works on search, databases or ML infra, I'd love to talk.

#VectorSearch #Databases #CPlusPlus #BackendEngineering #MLInfrastructure

---

Images to attach, in this order:
1. 1_recall_vs_speed.png (SIFT1M: mini-vectordb vs FAISS vs hnswlib)
2. 2_filtered_search.png (graph vs brute force by filter selectivity)
3. 3_group_commit.png (writes per second vs concurrent clients)
4. 4_readme_top.png (the top of the README on GitHub)
