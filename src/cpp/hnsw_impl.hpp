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
    template <class T>
    void put_vec(const std::vector<T>& v) {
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
    template <class T>
    void get_vec(std::vector<T>& v) {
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

    // Structural checks, so a file that passes the checksum but was written by
    // buggy code still cannot make search read out of bounds.
    if (n == 0 ? max_level != -1 : (entry >= n || max_level < 0 || idx.levels_[entry] != max_level))
        throw bad("entry point");
    for (uint32_t i = 0; i < n; ++i) {
        int32_t lv = idx.levels_[i];
        if (lv < 0 || lv > max_level) throw bad("node level");
        if (idx.upper_[i].size() != size_t(lv) * size_t(M + 1)) throw bad("upper links size");
        for (int l = 0; l <= lv; ++l) {
            const uint32_t* ln = idx.links(i, l);
            if (ln[0] > uint32_t(idx.max_links(l))) throw bad("link count");
            for (uint32_t j = 1; j <= ln[0]; ++j)
                if (ln[j] >= n || idx.levels_[ln[j]] < l) throw bad("link target");
        }
    }
    for (uint32_t i = 0; i < n; ++i)
        if (!idx.deleted_[i]) idx.id_map_[idx.ext_ids_[i]] = i;
    // Re-seed the level generator so new inserts after a reload don't repeat
    // the same level sequence as the first inserts.
    idx.rng_.seed(0x9E3779B97F4A7C15ULL ^ n);
    return holder;
}

}  // namespace mvdb
