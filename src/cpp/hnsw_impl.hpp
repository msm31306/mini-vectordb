// Out-of-line parts of HNSWIndex: kernel selection and the binary file format.
#pragma once

namespace mvdb {

inline void HNSWIndex::set_simd(bool on) {
    simd_ = on;
    if (on)
        dist_fn_ = metric_ == Metric::L2 ? &l2_simd : &cos_simd;
    else
        dist_fn_ = metric_ == Metric::L2 ? &l2_scalar : &cos_scalar;
}

namespace io {
static const char kMagic[8] = {'M', 'V', 'D', 'B', 'H', 'N', 'S', 'W'};
// v1: no checksum. v2: CRC32 of everything before the trailer, stored after the
// end marker. v1 files still load (no checksum to verify).
static const uint32_t kVersion = 2;

// CRC-32 (same polynomial as zlib), table driven, ~1 GB/s.
inline uint32_t crc32_update(uint32_t crc, const void* data, size_t n) {
    static const auto table = [] {
        std::vector<uint32_t> t(256);
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            t[i] = c;
        }
        return t;
    }();
    const auto* p = static_cast<const unsigned char*>(data);
    crc = ~crc;
    for (size_t i = 0; i < n; ++i) crc = table[(crc ^ p[i]) & 0xFF] ^ (crc >> 8);
    return ~crc;
}

// Output stream that keeps a running CRC of everything written.
struct Writer {
    std::ofstream f;
    uint32_t crc = 0;
    explicit Writer(const std::string& path) : f(path, std::ios::binary | std::ios::trunc) {}
    void raw(const void* p, size_t n) {
        f.write(static_cast<const char*>(p), std::streamsize(n));
        crc = crc32_update(crc, p, n);
    }
    template <class T>
    void put(const T& x) { raw(&x, sizeof(T)); }
    template <class T, class A>
    void put_vec(const std::vector<T, A>& v) {
        uint64_t n = v.size();
        put(n);
        if (n) raw(v.data(), n * sizeof(T));
    }
};

// Input stream that keeps a running CRC and refuses to allocate more than the
// file can possibly hold (a corrupted length must not trigger a huge alloc).
struct Reader {
    std::ifstream f;
    uint64_t remaining = 0;
    uint32_t crc = 0;
    explicit Reader(const std::string& path) : f(path, std::ios::binary | std::ios::ate) {
        if (f) {
            remaining = uint64_t(f.tellg());
            f.seekg(0);
        }
    }
    void raw(void* p, size_t n) {
        if (n > remaining) throw std::runtime_error("index file truncated");
        f.read(static_cast<char*>(p), std::streamsize(n));
        if (!f) throw std::runtime_error("index file truncated");
        remaining -= n;
        crc = crc32_update(crc, p, n);
    }
    template <class T>
    void get(T& x) { raw(&x, sizeof(T)); }
    template <class T, class A>
    void get_vec(std::vector<T, A>& v) {
        uint64_t n;
        get(n);
        if (n > remaining / sizeof(T)) throw std::runtime_error("index file corrupted (bad length)");
        v.resize(n);
        if (n) raw(v.data(), n * sizeof(T));
    }
};
}  // namespace io

// Layout: magic, version, header fields, then each array as (length, bytes),
// then the magic again as an end marker, then a CRC32 of all preceding bytes.
// A half-written or bit-flipped file is rejected instead of loaded.
inline void HNSWIndex::save(const std::string& path) const {
    std::shared_lock lk(mu_);
    io::Writer w(path);
    if (!w.f) throw std::runtime_error("cannot open " + path);
    w.raw(io::kMagic, 8);
    w.put(io::kVersion);
    w.put(int32_t(dim_));
    w.put(int32_t(metric_));
    w.put(int32_t(M_));
    w.put(int32_t(ef_construction_));
    w.put(int32_t(max_level_));
    w.put(entry_);
    w.put_vec(data_);
    w.put_vec(ext_ids_);
    w.put_vec(levels_);
    w.put_vec(deleted_);
    w.put_vec(l0_);
    for (const auto& u : upper_) w.put_vec(u);
    w.raw(io::kMagic, 8);
    uint32_t crc = w.crc;
    w.f.write(reinterpret_cast<const char*>(&crc), sizeof(crc));
    w.f.flush();
    if (!w.f) throw std::runtime_error("write failed: " + path);
}

inline std::unique_ptr<HNSWIndex> HNSWIndex::load(const std::string& path) {
    io::Reader r(path);
    if (!r.f) throw std::runtime_error("cannot open " + path);
    auto bad = [](const char* what) {
        return std::runtime_error(std::string("index file corrupted: ") + what);
    };
    char magic[8];
    r.raw(magic, 8);
    if (std::memcmp(magic, io::kMagic, 8) != 0) throw std::runtime_error("not an index file");
    uint32_t version;
    r.get(version);
    if (version != 1 && version != 2) throw std::runtime_error("unsupported index version");
    int32_t dim, metric, M, efc, max_level;
    uint32_t entry;
    r.get(dim);
    r.get(metric);
    r.get(M);
    r.get(efc);
    r.get(max_level);
    r.get(entry);
    if (dim <= 0 || M < 2 || M > 4096 || (metric != 0 && metric != 1) || max_level < -1)
        throw bad("header");
    auto holder = std::make_unique<HNSWIndex>(dim, Metric(metric), M, efc);
    HNSWIndex& idx = *holder;
    idx.max_level_ = max_level;
    idx.entry_ = entry;
    r.get_vec(idx.data_);
    r.get_vec(idx.ext_ids_);
    r.get_vec(idx.levels_);
    r.get_vec(idx.deleted_);
    r.get_vec(idx.l0_);
    size_t n = idx.ext_ids_.size();
    if (idx.data_.size() != n * size_t(dim) || idx.levels_.size() != n ||
        idx.deleted_.size() != n || idx.l0_.size() != n * size_t(idx.M0_ + 1))
        throw bad("array sizes");
    idx.upper_.resize(n);
    for (size_t i = 0; i < n; ++i) r.get_vec(idx.upper_[i]);
    r.raw(magic, 8);
    if (std::memcmp(magic, io::kMagic, 8) != 0)
        throw std::runtime_error("index file truncated (no end marker)");
    if (version >= 2) {
        uint32_t expect = r.crc, stored;
        r.get(stored);
        if (stored != expect) throw bad("checksum mismatch");
    }

    idx.check_structure();
    for (uint32_t i = 0; i < n; ++i)
        if (!idx.deleted_[i]) idx.id_map_[idx.ext_ids_[i]] = i;
    // Re-seed the level generator so new inserts after a reload don't repeat
    // the same level sequence as the first inserts.
    idx.rng_.seed(0x9E3779B97F4A7C15ULL ^ n);
    return holder;
}

// Checks that a file which passes its checksum, but was written by buggy code,
// still cannot make search read out of bounds.
inline void HNSWIndex::check_structure() const {
    auto bad = [](const char* what) {
        return std::runtime_error(std::string("index file corrupted: ") + what);
    };
    size_t n = ext_ids_.size();
    if (n == 0 ? max_level_ != -1
               : (entry_ >= n || max_level_ < 0 || levels_[entry_] != max_level_))
        throw bad("entry point");
    for (uint32_t i = 0; i < n; ++i) {
        int32_t lv = levels_[i];
        if (lv < 0 || lv > max_level_) throw bad("node level");
        if (upper_[i].size() != size_t(lv) * size_t(M_ + 1)) throw bad("upper links size");
        for (int l = 0; l <= lv; ++l) {
            const uint32_t* ln = links(i, l);
            if (ln[0] > uint32_t(max_links(l))) throw bad("link count");
            for (uint32_t j = 1; j <= ln[0]; ++j)
                if (ln[j] >= n || levels_[ln[j]] < l) throw bad("link target");
        }
    }
}

// Physical delete.
//
// Links are one-directional, so finding who points at a node means scanning
// every link list. We scan once for the whole batch, without blocking searches
// (writer_mu_ keeps other writers out). A node that pointed at a dead node is
// offered the dead node's own neighbors as replacements, chosen with the same
// heuristic as an insert. Its links to live nodes stay. Only the final patching blocks searches.
inline size_t HNSWIndex::erase(const std::vector<int64_t>& exts) {
    std::lock_guard wl(writer_mu_);
    const size_t n = ext_ids_.size();
    std::vector<uint8_t> dead(n, 0);
    std::vector<uint32_t> victims;
    for (int64_t e : exts) {
        auto it = id_map_.find(e);
        if (it != id_map_.end() && !dead[it->second]) {
            dead[it->second] = 1;
            victims.push_back(it->second);
        }
    }
    const size_t found = victims.size();
    for (uint32_t i = 0; i < n; ++i)
        if (deleted_[i] == kTombstone) {
            dead[i] = 1;
            victims.push_back(i);
        }
    if (victims.empty()) return 0;

    struct Patch {
        uint32_t node;
        int level;
        std::vector<uint32_t> links;
    };
    std::vector<Patch> patches;
    // Live nodes a victim pointed at. If the victim was their only way in, they
    // would become unreachable, so we count who still points at them (level 0).
    std::unordered_map<uint32_t, uint32_t> in_links;
    std::vector<uint8_t> flag(dead);  // 1 = dead, 2 = counted in in_links
    for (uint32_t v : victims) {
        const uint32_t* ln = links(v, 0);
        for (uint32_t j = 1; j <= ln[0]; ++j)
            if (!dead[ln[j]]) {
                in_links.emplace(ln[j], 0);
                flag[ln[j]] = 2;
            }
    }

    std::vector<uint32_t> seen(n, 0), walk, pool_ids;  // seen[x] == stamp: already offered
    uint32_t stamp = 0;
    for (uint32_t p = 0; p < n; ++p) {
        if (dead[p]) continue;
        for (int l = 0; l <= levels_[p]; ++l) {
            const uint32_t* ln = links(p, l);
            uint8_t any = 0;
            for (uint32_t j = 1; j <= ln[0]; ++j) any |= flag[ln[j]];
            if (!(any & 1)) {  // almost every node: nothing to repair
                if (l == 0 && any)
                    for (uint32_t j = 1; j <= ln[0]; ++j)
                        if (flag[ln[j]] == 2) ++in_links[ln[j]];
                continue;
            }
            // Walk through dead neighbors (and dead neighbors of those), nearest
            // first, to the live nodes behind them. Both limits keep the cost per
            // node constant when a large cluster is deleted in one call.
            ++stamp;
            seen[p] = stamp;
            walk.clear();
            pool_ids.clear();
            auto offer = [&](uint32_t x) {
                if (seen[x] == stamp) return;
                seen[x] = stamp;
                (dead[x] ? walk : pool_ids).push_back(x);
            };
            for (uint32_t j = 1; j <= ln[0]; ++j) offer(ln[j]);
            for (size_t w = 0; w < walk.size() && w < 1024 && pool_ids.size() < 256; ++w) {
                const uint32_t* dl = links(walk[w], l);
                for (uint32_t j = 1; j <= dl[0]; ++j) offer(dl[j]);
            }
            std::vector<Pair> pool;
            pool.reserve(pool_ids.size());
            for (uint32_t x : pool_ids) pool.emplace_back(dist(vec(p), vec(x)), x);
            if (l == 0 && pool.empty()) {
                // No live node in reach. Rare, so find the nearest ones by scanning.
                std::priority_queue<Pair> near;
                for (uint32_t x = 0; x < n; ++x) {
                    if (dead[x] || x == p) continue;
                    float d = dist(vec(p), vec(x));
                    if (near.size() < size_t(M0_)) near.emplace(d, x);
                    else if (d < near.top().first) {
                        near.pop();
                        near.emplace(d, x);
                    }
                }
                for (; !near.empty(); near.pop()) pool.push_back(near.top());
            }
            // Keep every live link (it may be the only way to that node) and fill
            // the free places with the best of the others.
            std::vector<uint32_t> kept;
            ++stamp;
            for (uint32_t j = 1; j <= ln[0]; ++j)
                if (!dead[ln[j]]) {
                    kept.push_back(ln[j]);
                    seen[ln[j]] = stamp;
                }
            for (uint32_t x : select_neighbors(std::move(pool), max_links(l)))
                if (seen[x] != stamp && kept.size() < size_t(max_links(l))) kept.push_back(x);
            if (l == 0)
                for (uint32_t x : kept)
                    if (flag[x] == 2) ++in_links[x];
            patches.push_back({p, l, std::move(kept)});
        }
    }

    std::unique_lock lk(mu_);
    for (const auto& pt : patches) {
        uint32_t* ln = links(pt.node, pt.level);
        size_t cap = size_t(max_links(pt.level)) + 1;
        secure_wipe(ln, cap * sizeof(uint32_t));
        ln[0] = uint32_t(pt.links.size());
        std::copy(pt.links.begin(), pt.links.end(), ln + 1);
    }
    for (uint32_t v : victims) {
        if (!deleted_[v]) id_map_.erase(ext_ids_[v]);
        secure_wipe(data_.data() + size_t(v) * dim_, size_t(dim_) * sizeof(float));
        secure_wipe(links(v, 0), size_t(M0_ + 1) * sizeof(uint32_t));
        WipedVec<uint32_t>().swap(upper_[v]);
        ext_ids_[v] = 0;
        levels_[v] = 0;
        deleted_[v] = kErased;
    }
    // Give stranded nodes a way back in: a link from one of their own neighbors.
    // If those are all full, one link is replaced, but never the last link that
    // leads to some other node. That needs the in-link count of every node,
    // which is only worked out when it comes to this.
    std::vector<uint32_t> in_count;
    for (const auto& [q, count] : in_links) {
        if (count) continue;
        const uint32_t* ql = links(q, 0);
        bool done = false;
        for (uint32_t j = 1; j <= ql[0] && !done; ++j) {
            uint32_t* nl = links(ql[j], 0);
            if (nl[0] < uint32_t(M0_)) {
                nl[++nl[0]] = q;
                if (!in_count.empty()) ++in_count[q];
                done = true;
            }
        }
        if (done) continue;
        if (in_count.empty()) {
            in_count.assign(n, 0);
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t* ln = links(i, 0);
                for (uint32_t j = 1; j <= ln[0]; ++j) ++in_count[ln[j]];
            }
        }
        for (uint32_t j = 1; j <= ql[0] && !done; ++j) {
            uint32_t* nl = links(ql[j], 0);
            for (uint32_t s = nl[0]; s >= 1 && !done; --s) {
                if (in_count[nl[s]] < 2) continue;
                --in_count[nl[s]];
                ++in_count[q];
                nl[s] = q;
                done = true;
            }
        }
    }
    if (id_map_.empty()) {
        data_.clear();
        ext_ids_.clear();
        levels_.clear();
        deleted_.clear();
        l0_.clear();
        upper_.clear();
        max_level_ = -1;
        entry_ = 0;
    } else if (dead[entry_]) {
        max_level_ = -1;
        for (uint32_t i = 0; i < n; ++i)
            if (!deleted_[i] && levels_[i] > max_level_) {
                max_level_ = levels_[i];
                entry_ = i;
            }
    }
    return found;
}

inline std::string HNSWIndex::graph_bytes() const {
    std::shared_lock lk(mu_);
    for (uint8_t d : deleted_)
        if (d == kTombstone)
            throw std::runtime_error("graph_bytes() needs an index without tombstones; call erase first");
    std::vector<uint32_t> renum(ext_ids_.size(), 0);
    uint32_t live = 0;
    for (uint32_t i = 0; i < ext_ids_.size(); ++i)
        if (!deleted_[i]) renum[i] = live++;
    std::string out;
    auto put = [&](uint32_t x) { out.append(reinterpret_cast<const char*>(&x), 4); };
    out.reserve(size_t(live) * (M0_ + 3) * 4 + 16);
    put(live);
    put(uint32_t(max_level_));
    put(live ? renum[entry_] : 0);
    for (uint32_t i = 0; i < ext_ids_.size(); ++i) {
        if (deleted_[i]) continue;
        put(uint32_t(levels_[i]));
        for (int l = 0; l <= levels_[i]; ++l) {
            const uint32_t* ln = links(i, l);
            put(ln[0]);
            for (uint32_t j = 1; j <= ln[0]; ++j) put(renum[ln[j]]);
        }
    }
    return out;
}

inline std::unique_ptr<HNSWIndex> HNSWIndex::from_graph(const std::string& g, const float* vecs,
                                                        const int64_t* ids, size_t n, int dim,
                                                        Metric metric, int M, int efc) {
    auto bad = [](const char* what) {
        return std::runtime_error(std::string("graph corrupted: ") + what);
    };
    size_t off = 0;
    auto get = [&]() {
        uint32_t x;
        if (off + 4 > g.size()) throw bad("too short");
        std::memcpy(&x, g.data() + off, 4);
        off += 4;
        return x;
    };
    if (get() != n) throw bad("record count");
    auto holder = std::make_unique<HNSWIndex>(dim, metric, M, efc);
    HNSWIndex& idx = *holder;
    idx.max_level_ = int32_t(get());
    idx.entry_ = get();
    idx.data_.assign(vecs, vecs + n * size_t(dim));
    idx.ext_ids_.assign(ids, ids + n);
    idx.deleted_.assign(n, 0);
    idx.levels_.resize(n);
    idx.l0_.assign(n * size_t(idx.M0_ + 1), 0);
    idx.upper_.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t lv = get();
        if (lv > 64) throw bad("node level");
        idx.levels_[i] = int32_t(lv);
        idx.upper_[i].assign(size_t(lv) * (M + 1), 0);
        for (int l = 0; l <= int(lv); ++l) {
            uint32_t cnt = get();
            if (cnt > uint32_t(idx.max_links(l))) throw bad("link count");
            uint32_t* ln = idx.links(i, l);
            ln[0] = cnt;
            for (uint32_t j = 1; j <= cnt; ++j) ln[j] = get();
        }
    }
    if (off != g.size()) throw bad("trailing bytes");
    idx.check_structure();
    for (uint32_t i = 0; i < n; ++i)
        if (!idx.id_map_.emplace(ids[i], i).second) throw bad("duplicate id");
    idx.rng_.seed(0x9E3779B97F4A7C15ULL ^ n);
    return holder;
}

}  // namespace mvdb
