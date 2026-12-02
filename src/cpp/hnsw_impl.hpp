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
static const uint32_t kVersion = 1;

template <class T>
void put(std::ofstream& f, const T& x) {
    f.write(reinterpret_cast<const char*>(&x), sizeof(T));
}
template <class T>
void put_vec(std::ofstream& f, const std::vector<T>& v) {
    uint64_t n = v.size();
    put(f, n);
    if (n) f.write(reinterpret_cast<const char*>(v.data()), std::streamsize(n * sizeof(T)));
}
template <class T>
void get(std::ifstream& f, T& x) {
    f.read(reinterpret_cast<char*>(&x), sizeof(T));
    if (!f) throw std::runtime_error("index file truncated");
}
template <class T>
void get_vec(std::ifstream& f, std::vector<T>& v) {
    uint64_t n;
    get(f, n);
    v.resize(n);
    if (n) f.read(reinterpret_cast<char*>(v.data()), std::streamsize(n * sizeof(T)));
    if (!f) throw std::runtime_error("index file truncated");
}
}  // namespace io

// Layout: magic, version, header fields, then each array as (length, bytes),
// then the magic again as an end marker so a half-written file is rejected.
inline void HNSWIndex::save(const std::string& path) const {
    std::shared_lock lk(mu_);
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("cannot open " + path);
    f.write(io::kMagic, 8);
    io::put(f, io::kVersion);
    io::put(f, int32_t(dim_));
    io::put(f, int32_t(metric_));
    io::put(f, int32_t(M_));
    io::put(f, int32_t(ef_construction_));
    io::put(f, int32_t(max_level_));
    io::put(f, entry_);
    io::put_vec(f, data_);
    io::put_vec(f, ext_ids_);
    io::put_vec(f, levels_);
    io::put_vec(f, deleted_);
    io::put_vec(f, l0_);
    for (const auto& u : upper_) io::put_vec(f, u);
    f.write(io::kMagic, 8);
    f.flush();
    if (!f) throw std::runtime_error("write failed: " + path);
}

inline std::unique_ptr<HNSWIndex> HNSWIndex::load(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    char magic[8];
    f.read(magic, 8);
    if (!f || std::memcmp(magic, io::kMagic, 8) != 0) throw std::runtime_error("not an index file");
    uint32_t version;
    io::get(f, version);
    if (version != io::kVersion) throw std::runtime_error("unsupported index version");
    int32_t dim, metric, M, efc, max_level;
    uint32_t entry;
    io::get(f, dim);
    io::get(f, metric);
    io::get(f, M);
    io::get(f, efc);
    io::get(f, max_level);
    io::get(f, entry);
    auto holder = std::make_unique<HNSWIndex>(dim, Metric(metric), M, efc);
    HNSWIndex& idx = *holder;
    idx.max_level_ = max_level;
    idx.entry_ = entry;
    io::get_vec(f, idx.data_);
    io::get_vec(f, idx.ext_ids_);
    io::get_vec(f, idx.levels_);
    io::get_vec(f, idx.deleted_);
    io::get_vec(f, idx.l0_);
    size_t n = idx.ext_ids_.size();
    idx.upper_.resize(n);
    for (size_t i = 0; i < n; ++i) io::get_vec(f, idx.upper_[i]);
    f.read(magic, 8);
    if (!f || std::memcmp(magic, io::kMagic, 8) != 0)
        throw std::runtime_error("index file truncated (no end marker)");
    for (uint32_t i = 0; i < n; ++i)
        if (!idx.deleted_[i]) idx.id_map_[idx.ext_ids_[i]] = i;
    // Re-seed the level generator so new inserts after a reload don't repeat
    // the same level sequence as the first inserts.
    idx.rng_.seed(0x9E3779B97F4A7C15ULL ^ n);
    return holder;
}

}  // namespace mvdb
