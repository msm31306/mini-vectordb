// Hierarchical Navigable Small World (HNSW) index, written from the paper:
// Malkov & Yashunin, "Efficient and robust approximate nearest neighbor search
// using Hierarchical Navigable Small World graphs" (2016).
//
// Design notes
// - Vectors live in one flat float array (row i = internal id i).
// - Level 0 links are a flat array with stride (M0 + 1): [count, n1, n2, ...].
//   Upper-level links are stored per node, only for nodes that have them.
// - Two kinds of delete. remove() leaves a tombstone: the node keeps routing the
//   graph but never appears in results. erase() takes the node out for real:
//   its links are cut, its neighbors are reconnected and its vector is wiped.
//   Compaction = rebuild from live vectors (done in Python).
// - One reader-writer lock: many searches run at once; an insert or delete is
//   exclusive, so it briefly blocks searches while it runs. A second lock,
//   taken first, keeps writers apart, so erase() can plan its repairs while
//   searches continue.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <queue>
#include <random>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "distance.hpp"

namespace mvdb {

enum class Metric : int32_t { L2 = 0, Cosine = 1 };

using DistFn = float (*)(const float*, const float*, size_t);

struct SearchResult {
    std::vector<int64_t> ids;
    std::vector<float> distances;
};

// Overwrite memory in a way the compiler may not optimize away.
inline void secure_wipe(void* p, size_t n) {
    if (!n) return;
    std::memset(p, 0, n);
    __asm__ __volatile__("" : : "r"(p) : "memory");
}

// Allocator that wipes memory before freeing it. A growing std::vector copies
// itself and frees the old block, which would leave old vectors in the heap.
template <class T>
struct WipingAlloc {
    using value_type = T;
    WipingAlloc() = default;
    template <class U>
    WipingAlloc(const WipingAlloc<U>&) {}
    T* allocate(size_t n) { return std::allocator<T>().allocate(n); }
    void deallocate(T* p, size_t n) {
        secure_wipe(p, n * sizeof(T));
        std::allocator<T>().deallocate(p, n);
    }
    template <class U>
    bool operator==(const WipingAlloc<U>&) const { return true; }
    template <class U>
    bool operator!=(const WipingAlloc<U>&) const { return false; }
};
template <class T>
using WipedVec = std::vector<T, WipingAlloc<T>>;

// Per-thread "visited" marks. Instead of clearing an array every query we bump
// an epoch counter; a node is visited if mark[node] == epoch.
struct VisitedList {
    std::vector<uint32_t> mark;
    uint32_t epoch = 0;
    void reset(size_t n) {
        if (mark.size() < n) mark.resize(n, 0);
        if (++epoch == 0) {  // wrapped around: clear for real
            std::fill(mark.begin(), mark.end(), 0);
            epoch = 1;
        }
    }
    bool visit(uint32_t i) {  // returns true if it was already visited
        if (mark[i] == epoch) return true;
        mark[i] = epoch;
        return false;
    }
};

class HNSWIndex {
public:
    using Pair = std::pair<float, uint32_t>;  // (distance, internal id)

    HNSWIndex(int dim, Metric metric = Metric::L2, int M = 16, int ef_construction = 200,
              uint64_t seed = 42)
        : dim_(dim), metric_(metric), M_(M), M0_(2 * M), ef_construction_(ef_construction),
          mult_(1.0 / std::log(double(M))), rng_(seed) {
        if (dim <= 0) throw std::invalid_argument("dim must be > 0");
        if (M < 2) throw std::invalid_argument("M must be >= 2");
        set_simd(true);
    }

    // ---------- configuration ----------
    int dim() const { return dim_; }
    Metric metric() const { return metric_; }
    int M() const { return M_; }
    int ef_construction() const { return ef_construction_; }
    bool simd() const { return simd_; }
    void set_simd(bool on);  // defined in hnsw_impl.hpp
    bool prefetch() const { return prefetch_; }
    void set_prefetch(bool on) { prefetch_ = on; }

    size_t size() const {  // live vectors
        std::shared_lock lk(mu_);
        return id_map_.size();
    }
    size_t capacity_used() const {  // includes tombstones
        std::shared_lock lk(mu_);
        return ext_ids_.size();
    }
    int max_level() const {
        std::shared_lock lk(mu_);
        return max_level_;
    }

    // ---------- writes ----------
    // Insert or replace the vector stored under external id `ext`.
    void add(const float* vec, int64_t ext) {
        WipedVec<float> v(vec, vec + dim_);
        if (metric_ == Metric::Cosine) normalize(v.data(), dim_);
        std::lock_guard wl(writer_mu_);
        std::unique_lock lk(mu_);
        auto it = id_map_.find(ext);
        if (it != id_map_.end()) {  // upsert: tombstone the old copy
            deleted_[it->second] = 1;
            id_map_.erase(it);
        }
        insert_locked(v.data(), ext);
    }

    // Physically remove records, plus every tombstone left by add() or remove().
    // Returns how many of `exts` existed.
    size_t erase(const std::vector<int64_t>& exts);  // defined in hnsw_impl.hpp

    bool remove(int64_t ext) {
        std::lock_guard wl(writer_mu_);
        std::unique_lock lk(mu_);
        auto it = id_map_.find(ext);
        if (it == id_map_.end()) return false;
        deleted_[it->second] = 1;
        id_map_.erase(it);
        return true;
    }

    bool contains(int64_t ext) const {
        std::shared_lock lk(mu_);
        return id_map_.count(ext) > 0;
    }

    // ---------- reads ----------
    // Approximate k-NN. If `allowed` is non-null, only those external ids may be
    // returned. When the allowed set is small (<= brute_force_ratio * live),
    // HNSW would have to wander most of the graph to find them, so we scan them
    // directly instead.
    SearchResult search(const float* query, int k, int ef,
                        const std::vector<int64_t>* allowed = nullptr,
                        double brute_force_ratio = 0.02) const {
        std::vector<float> q(query, query + dim_);
        if (metric_ == Metric::Cosine) normalize(q.data(), dim_);
        std::shared_lock lk(mu_);
        if (id_map_.empty() || k <= 0) return {};
        if (allowed) {
            if (double(allowed->size()) <= brute_force_ratio * double(id_map_.size()))
                return exact_locked(q.data(), k, allowed);
            // Graph path: check membership with a binary search over the sorted
            // allowed ids. Only the few thousand nodes the walk visits pay for a
            // check, instead of building an O(n) bitmap on every query.
            if (std::is_sorted(allowed->begin(), allowed->end()))
                return hnsw_locked(q.data(), k, ef, allowed);
            std::vector<int64_t> sorted(*allowed);
            std::sort(sorted.begin(), sorted.end());
            return hnsw_locked(q.data(), k, ef, &sorted);
        }
        return hnsw_locked(q.data(), k, ef, nullptr);
    }

    // Exact k-NN by scanning every live vector (the brute-force baseline).
    SearchResult search_exact(const float* query, int k,
                              const std::vector<int64_t>* allowed = nullptr) const {
        std::vector<float> q(query, query + dim_);
        if (metric_ == Metric::Cosine) normalize(q.data(), dim_);
        std::shared_lock lk(mu_);
        if (id_map_.empty() || k <= 0) return {};
        return exact_locked(q.data(), k, allowed);
    }

    // Stored (normalized, for cosine) vector of an external id.
    std::vector<float> get(int64_t ext) const {
        std::shared_lock lk(mu_);
        auto it = id_map_.find(ext);
        if (it == id_map_.end()) throw std::out_of_range("id not found");
        const float* p = vec(it->second);
        return std::vector<float>(p, p + dim_);
    }

    std::vector<int64_t> ids() const {
        std::shared_lock lk(mu_);
        std::vector<int64_t> out;
        out.reserve(id_map_.size());
        for (uint32_t i = 0; i < ext_ids_.size(); ++i)
            if (!deleted_[i]) out.push_back(ext_ids_[i]);
        return out;
    }

    // All live (external id, stored vector) pairs, in internal-id order.
    void export_live(std::vector<int64_t>& ids_out, WipedVec<float>& vecs_out) const {
        std::shared_lock lk(mu_);
        ids_out.clear();
        vecs_out.clear();
        ids_out.reserve(id_map_.size());
        vecs_out.reserve(id_map_.size() * size_t(dim_));
        for (uint32_t i = 0; i < ext_ids_.size(); ++i) {
            if (deleted_[i]) continue;
            ids_out.push_back(ext_ids_[i]);
            vecs_out.insert(vecs_out.end(), vec(i), vec(i) + dim_);
        }
    }

    // Bytes used by vectors + graph. Excludes the external->internal id hash
    // map (roughly 40 more bytes per live vector with libstdc++/libc++).
    size_t memory_bytes() const {
        std::shared_lock lk(mu_);
        size_t b = data_.size() * sizeof(float) + l0_.size() * sizeof(uint32_t) +
                   ext_ids_.size() * (sizeof(int64_t) + sizeof(int32_t) + 1);
        for (auto& u : upper_) b += u.size() * sizeof(uint32_t);
        return b;
    }

    // ---------- persistence ----------
    void save(const std::string& path) const;
    static std::unique_ptr<HNSWIndex> load(const std::string& path);

    // The graph alone: no vectors and no external ids. Nodes are numbered in
    // export_live() order, so erased slots leave no trace in it.
    std::string graph_bytes() const;
    // Rebuild an index from graph_bytes() plus the vectors and ids in that order.
    static std::unique_ptr<HNSWIndex> from_graph(const std::string& graph, const float* vecs,
                                                 const int64_t* ids, size_t n, int dim,
                                                 Metric metric, int M, int ef_construction);

private:
    static constexpr uint8_t kTombstone = 1;  // still routes, vector still there
    static constexpr uint8_t kErased = 2;     // empty slot: no links, vector wiped

    // ---- data ----
    int dim_;
    Metric metric_;
    int M_, M0_, ef_construction_;
    double mult_;
    bool simd_ = true;
    bool prefetch_ = true;
    DistFn dist_fn_ = nullptr;
    std::mt19937_64 rng_;

    WipedVec<float> data_;               // n * dim
    std::vector<int64_t> ext_ids_;       // internal -> external
    std::vector<int32_t> levels_;        // top level of each node
    std::vector<uint8_t> deleted_;       // 0 = live, kTombstone or kErased
    WipedVec<uint32_t> l0_;              // n * (M0 + 1)
    std::vector<WipedVec<uint32_t>> upper_;  // per node: levels 1..L, stride M+1
    std::unordered_map<int64_t, uint32_t> id_map_;  // live external -> internal
    int max_level_ = -1;
    uint32_t entry_ = 0;

    mutable std::shared_mutex mu_;
    std::mutex writer_mu_;  // taken before mu_ by everything that changes the index

    // ---- helpers ----
    void check_structure() const;  // throws if following the graph could read out of bounds

    const float* vec(uint32_t i) const { return data_.data() + size_t(i) * dim_; }

    float dist(const float* a, const float* b) const {
        return dist_fn_(a, b, dim_);
    }

    uint32_t* links(uint32_t node, int level) {
        if (level == 0) return l0_.data() + size_t(node) * (M0_ + 1);
        return upper_[node].data() + size_t(level - 1) * (M_ + 1);
    }
    const uint32_t* links(uint32_t node, int level) const {
        return const_cast<HNSWIndex*>(this)->links(node, level);
    }
    int max_links(int level) const { return level == 0 ? M0_ : M_; }

    int random_level() {
        std::uniform_real_distribution<double> u(0.0, 1.0);
        double r = u(rng_);
        if (r <= 0.0) r = 1e-12;
        return int(-std::log(r) * mult_);
    }

    static VisitedList& visited_list() {
        thread_local VisitedList vl;
        return vl;
    }

    // Greedy beam search on one layer. Returns up to `ef` best nodes as a
    // max-heap (worst on top). Nodes not in `ok` (sorted external ids) or deleted are
    // still walked through but never put in the result.
    std::priority_queue<Pair> search_layer(const float* q, uint32_t ep, int ef, int level,
                                           const std::vector<int64_t>* ok,
                                           bool skip_deleted) const {
        auto allowed = [&](uint32_t i) {
            if (skip_deleted && deleted_[i]) return false;
            if (ok && !std::binary_search(ok->begin(), ok->end(), ext_ids_[i])) return false;
            return true;
        };
        VisitedList& vl = visited_list();
        vl.reset(ext_ids_.size());

        std::priority_queue<Pair> top;  // results, worst on top
        std::priority_queue<Pair, std::vector<Pair>, std::greater<Pair>> cand;  // best on top

        float d = dist(q, vec(ep));
        float bound = std::numeric_limits<float>::max();
        if (allowed(ep)) {
            top.emplace(d, ep);
            bound = d;
        }
        cand.emplace(d, ep);
        vl.visit(ep);

        while (!cand.empty()) {
            auto [cd, c] = cand.top();
            if (cd > bound && int(top.size()) >= ef) break;
            cand.pop();
            const uint32_t* ln = links(c, level);
            uint32_t cnt = ln[0];
            // Graph search jumps around memory, so most vector reads are cache
            // misses. Ask the CPU to start loading the next neighbor's vector
            // while we compute the distance to the current one.
            if (prefetch_ && cnt) __builtin_prefetch(vec(ln[1]));
            for (uint32_t j = 1; j <= cnt; ++j) {
                uint32_t nb = ln[j];
                if (prefetch_ && j < cnt) {
                    const char* p = reinterpret_cast<const char*>(vec(ln[j + 1]));
                    for (size_t off = 0; off < dim_ * sizeof(float); off += 64)
                        __builtin_prefetch(p + off);
                }
                if (vl.visit(nb)) continue;
                float dn = dist(q, vec(nb));
                if (int(top.size()) < ef || dn < bound) {
                    cand.emplace(dn, nb);
                    if (allowed(nb)) {
                        top.emplace(dn, nb);
                        if (int(top.size()) > ef) top.pop();
                        bound = top.top().first;
                    }
                }
            }
        }
        return top;
    }

    // Neighbor selection heuristic (paper, Algorithm 4): keep a candidate only
    // if it is closer to the base node than to every neighbor already kept.
    // This spreads links in different directions instead of one tight cluster.
    std::vector<uint32_t> select_neighbors(std::vector<Pair> cands, int m) const {
        std::sort(cands.begin(), cands.end());
        std::vector<uint32_t> out;
        if (int(cands.size()) <= m) {
            for (auto& p : cands) out.push_back(p.second);
            return out;
        }
        for (auto& [d, c] : cands) {
            if (int(out.size()) >= m) break;
            bool good = true;
            for (uint32_t s : out) {
                if (dist(vec(c), vec(s)) < d) {
                    good = false;
                    break;
                }
            }
            if (good) out.push_back(c);
        }
        return out;
    }

    void insert_locked(const float* v, int64_t ext) {
        uint32_t id = uint32_t(ext_ids_.size());
        int level = random_level();

        data_.insert(data_.end(), v, v + dim_);
        ext_ids_.push_back(ext);
        levels_.push_back(level);
        deleted_.push_back(0);
        l0_.resize(l0_.size() + M0_ + 1, 0);
        upper_.emplace_back(size_t(level) * (M_ + 1), 0);
        id_map_[ext] = id;

        if (max_level_ < 0) {  // first node
            entry_ = id;
            max_level_ = level;
            return;
        }

        uint32_t ep = entry_;
        // 1. Greedy walk down the layers above the new node's level.
        for (int l = max_level_; l > level; --l) {
            float best = dist(v, vec(ep));
            bool changed = true;
            while (changed) {
                changed = false;
                const uint32_t* ln = links(ep, l);
                for (uint32_t j = 1; j <= ln[0]; ++j) {
                    float d = dist(v, vec(ln[j]));
                    if (d < best) {
                        best = d;
                        ep = ln[j];
                        changed = true;
                    }
                }
            }
        }
        // 2. On each layer the node lives in, find ef_construction candidates
        //    and link to the best M of them (both directions).
        for (int l = std::min(level, max_level_); l >= 0; --l) {
            auto top = search_layer(v, ep, ef_construction_, l, nullptr, false);
            std::vector<Pair> cands;
            cands.reserve(top.size());
            while (!top.empty()) {
                cands.push_back(top.top());
                top.pop();
            }
            ep = std::min_element(cands.begin(), cands.end())->second;
            auto nbrs = select_neighbors(cands, M_);  // M per layer, like the paper/hnswlib

            uint32_t* my = links(id, l);
            my[0] = uint32_t(nbrs.size());
            std::copy(nbrs.begin(), nbrs.end(), my + 1);

            int maxl = max_links(l);
            for (uint32_t nb : nbrs) {
                uint32_t* theirs = links(nb, l);
                if (int(theirs[0]) < maxl) {
                    theirs[++theirs[0]] = id;
                } else {  // full: re-pick the best maxl among old links + new node
                    std::vector<Pair> pool;
                    pool.reserve(maxl + 1);
                    const float* nv = vec(nb);
                    pool.emplace_back(dist(nv, v), id);
                    for (uint32_t j = 1; j <= theirs[0]; ++j)
                        pool.emplace_back(dist(nv, vec(theirs[j])), theirs[j]);
                    auto kept = select_neighbors(pool, maxl);
                    theirs[0] = uint32_t(kept.size());
                    std::copy(kept.begin(), kept.end(), theirs + 1);
                }
            }
        }
        if (level > max_level_) {
            max_level_ = level;
            entry_ = id;
        }
    }

    SearchResult hnsw_locked(const float* q, int k, int ef,
                             const std::vector<int64_t>* ok) const {
        ef = std::max(ef, k);
        uint32_t ep = entry_;
        for (int l = max_level_; l > 0; --l) {
            float best = dist(q, vec(ep));
            bool changed = true;
            while (changed) {
                changed = false;
                const uint32_t* ln = links(ep, l);
                for (uint32_t j = 1; j <= ln[0]; ++j) {
                    float d = dist(q, vec(ln[j]));
                    if (d < best) {
                        best = d;
                        ep = ln[j];
                        changed = true;
                    }
                }
            }
        }
        auto top = search_layer(q, ep, ef, 0, ok, true);
        while (int(top.size()) > k) top.pop();
        return to_result(top);
    }

    SearchResult exact_locked(const float* q, int k, const std::vector<int64_t>* allowed) const {
        std::priority_queue<Pair> top;
        auto consider = [&](uint32_t i) {
            float d = dist(q, vec(i));
            if (int(top.size()) < k) top.emplace(d, i);
            else if (d < top.top().first) {
                top.pop();
                top.emplace(d, i);
            }
        };
        if (allowed) {
            for (int64_t e : *allowed) {
                auto it = id_map_.find(e);
                if (it != id_map_.end()) consider(it->second);
            }
        } else {
            for (uint32_t i = 0; i < ext_ids_.size(); ++i)
                if (!deleted_[i]) consider(i);
        }
        return to_result(top);
    }

    SearchResult to_result(std::priority_queue<Pair>& top) const {
        SearchResult r;
        size_t n = top.size();
        r.ids.resize(n);
        r.distances.resize(n);
        for (size_t i = n; i-- > 0;) {
            r.ids[i] = ext_ids_[top.top().second];
            r.distances[i] = top.top().first;
            top.pop();
        }
        return r;
    }
};

}  // namespace mvdb

#include "hnsw_impl.hpp"
