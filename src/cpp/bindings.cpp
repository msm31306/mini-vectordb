// Python bindings. Every call that does real work (add, search, save, load,
// export) releases the GIL so other Python threads (e.g. other API requests)
// keep running. Small lookups (len, contains, get) keep it; they are microseconds.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "hnsw.hpp"

namespace py = pybind11;
using mvdb::HNSWIndex;
using mvdb::Metric;

using FArr = py::array_t<float, py::array::c_style | py::array::forcecast>;
using IArr = py::array_t<int64_t, py::array::c_style | py::array::forcecast>;

static Metric parse_metric(const std::string& m) {
    if (m == "l2") return Metric::L2;
    if (m == "cosine") return Metric::Cosine;
    throw std::invalid_argument("metric must be 'l2' or 'cosine'");
}

static const float* check_vec(const HNSWIndex& idx, const FArr& v) {
    if (v.ndim() != 1 || v.shape(0) != idx.dim())
        throw std::invalid_argument("vector must have shape (" + std::to_string(idx.dim()) + ",)");
    return v.data();
}

static void check_mat(const HNSWIndex& idx, const FArr& m) {
    if (m.ndim() != 2 || m.shape(1) != idx.dim())
        throw std::invalid_argument("matrix must have shape (n, " + std::to_string(idx.dim()) + ")");
}

static std::optional<std::vector<int64_t>> to_allowed(const std::optional<IArr>& a) {
    if (!a) return std::nullopt;
    return std::vector<int64_t>(a->data(), a->data() + a->size());
}

static py::tuple pack(const mvdb::SearchResult& r) {
    py::array_t<int64_t> ids(r.ids.size());
    py::array_t<float> d(r.distances.size());
    std::copy(r.ids.begin(), r.ids.end(), ids.mutable_data());
    std::copy(r.distances.begin(), r.distances.end(), d.mutable_data());
    return py::make_tuple(ids, d);
}

// Batch search: rows shorter than k (tiny or heavily filtered index) are padded
// with id -1 and distance +inf.
template <class F>
static py::tuple batch(const HNSWIndex& idx, const FArr& Q, int k, F&& one) {
    check_mat(idx, Q);
    ssize_t nq = Q.shape(0);
    py::array_t<int64_t> ids({nq, ssize_t(k)});
    py::array_t<float> dist({nq, ssize_t(k)});
    auto I = ids.mutable_unchecked<2>();
    auto D = dist.mutable_unchecked<2>();
    const float* q = Q.data();
    {
        py::gil_scoped_release nogil;
        for (ssize_t i = 0; i < nq; ++i) {
            auto r = one(q + i * idx.dim());
            for (ssize_t j = 0; j < k; ++j) {
                bool have = j < ssize_t(r.ids.size());
                I(i, j) = have ? r.ids[j] : -1;
                D(i, j) = have ? r.distances[j] : std::numeric_limits<float>::infinity();
            }
        }
    }
    return py::make_tuple(ids, dist);
}

PYBIND11_MODULE(_core, m) {
    m.doc() = "HNSW vector index written from scratch in C++";
    m.attr("SIMD") = MVDB_SIMD;

    py::class_<HNSWIndex>(m, "HNSWIndex")
        .def(py::init([](int dim, const std::string& metric, int M, int ef_construction,
                         uint64_t seed) {
                 return std::make_unique<HNSWIndex>(dim, parse_metric(metric), M,
                                                    ef_construction, seed);
             }),
             py::arg("dim"), py::arg("metric") = "l2", py::arg("M") = 16,
             py::arg("ef_construction") = 200, py::arg("seed") = 42)
        .def_property_readonly("dim", &HNSWIndex::dim)
        .def_property_readonly("metric",
                               [](const HNSWIndex& i) {
                                   return i.metric() == Metric::L2 ? "l2" : "cosine";
                               })
        .def_property_readonly("M", &HNSWIndex::M)
        .def_property_readonly("ef_construction", &HNSWIndex::ef_construction)
        .def_property_readonly("max_level", &HNSWIndex::max_level)
        .def_property("simd", &HNSWIndex::simd, &HNSWIndex::set_simd)
        .def_property("prefetch", &HNSWIndex::prefetch, &HNSWIndex::set_prefetch)
        .def("__len__", &HNSWIndex::size)
        .def("__contains__", &HNSWIndex::contains)
        .def("slots_used", &HNSWIndex::capacity_used,
             "Number of stored nodes including tombstones")
        .def("memory_bytes", &HNSWIndex::memory_bytes)
        .def("add",
             [](HNSWIndex& idx, const FArr& v, int64_t id) {
                 const float* p = check_vec(idx, v);
                 py::gil_scoped_release nogil;
                 idx.add(p, id);
             },
             py::arg("vector"), py::arg("id"))
        .def("add_batch",
             [](HNSWIndex& idx, const FArr& X, const IArr& ids) {
                 check_mat(idx, X);
                 if (ids.ndim() != 1 || ids.shape(0) != X.shape(0))
                     throw std::invalid_argument("ids must have shape (n,)");
                 const float* x = X.data();
                 const int64_t* id = ids.data();
                 ssize_t n = X.shape(0);
                 py::gil_scoped_release nogil;
                 for (ssize_t i = 0; i < n; ++i) idx.add(x + i * idx.dim(), id[i]);
             },
             py::arg("vectors"), py::arg("ids"))
        .def("remove",
             [](HNSWIndex& idx, int64_t id) {
                 py::gil_scoped_release nogil;
                 return idx.remove(id);
             },
             py::arg("id"))
        .def("erase",
             [](HNSWIndex& idx, const IArr& ids) {
                 std::vector<int64_t> v(ids.data(), ids.data() + ids.size());
                 py::gil_scoped_release nogil;
                 return idx.erase(v);
             },
             py::arg("ids"),
             "Physically remove records: cut and repair links, wipe vectors. Returns how many existed.")
        .def("graph_bytes",
             [](const HNSWIndex& idx) {
                 std::string g;
                 {
                     py::gil_scoped_release nogil;
                     g = idx.graph_bytes();
                 }
                 return py::bytes(g);
             },
             "The links only, without vectors or ids, in export_live() order")
        .def_static("from_graph",
             [](const py::bytes& graph, const FArr& X, const IArr& ids, const std::string& metric,
                int M, int efc) {
                 if (X.ndim() != 2 || ids.ndim() != 1 || ids.shape(0) != X.shape(0))
                     throw std::invalid_argument("vectors must be (n, dim) and ids (n,)");
                 std::string g = graph;
                 const float* x = X.data();
                 const int64_t* id = ids.data();
                 size_t n = X.shape(0);
                 int dim = int(X.shape(1));
                 Metric m = parse_metric(metric);
                 py::gil_scoped_release nogil;
                 return HNSWIndex::from_graph(g, x, id, n, dim, m, M, efc);
             },
             py::arg("graph"), py::arg("vectors"), py::arg("ids"), py::arg("metric"),
             py::arg("M"), py::arg("ef_construction"))
        .def("get", [](const HNSWIndex& idx, int64_t id) {
            auto v = idx.get(id);
            py::array_t<float> out(v.size());
            std::copy(v.begin(), v.end(), out.mutable_data());
            return out;
        })
        .def("ids", [](const HNSWIndex& idx) {
            auto v = idx.ids();
            py::array_t<int64_t> out(v.size());
            std::copy(v.begin(), v.end(), out.mutable_data());
            return out;
        })
        .def("export_live",
             [](const HNSWIndex& idx) {
                 std::vector<int64_t> ids;
                 mvdb::WipedVec<float> vecs;
                 {
                     py::gil_scoped_release nogil;
                     idx.export_live(ids, vecs);
                 }
                 py::array_t<int64_t> I(ids.size());
                 py::array_t<float> X({ssize_t(ids.size()), ssize_t(idx.dim())});
                 std::copy(ids.begin(), ids.end(), I.mutable_data());
                 std::copy(vecs.begin(), vecs.end(), X.mutable_data());
                 return py::make_tuple(I, X);
             },
             "All live ids and their stored vectors, as (ids, matrix)")
        .def("search",
             [](const HNSWIndex& idx, const FArr& q, int k, int ef,
                const std::optional<IArr>& allowed, double ratio) {
                 const float* p = check_vec(idx, q);
                 auto al = to_allowed(allowed);
                 mvdb::SearchResult r;
                 {
                     py::gil_scoped_release nogil;
                     r = idx.search(p, k, ef, al ? &*al : nullptr, ratio);
                 }
                 return pack(r);
             },
             py::arg("query"), py::arg("k") = 10, py::arg("ef") = 64,
             py::arg("allowed") = py::none(), py::arg("brute_force_ratio") = 0.02)
        .def("search_exact",
             [](const HNSWIndex& idx, const FArr& q, int k, const std::optional<IArr>& allowed) {
                 const float* p = check_vec(idx, q);
                 auto al = to_allowed(allowed);
                 mvdb::SearchResult r;
                 {
                     py::gil_scoped_release nogil;
                     r = idx.search_exact(p, k, al ? &*al : nullptr);
                 }
                 return pack(r);
             },
             py::arg("query"), py::arg("k") = 10, py::arg("allowed") = py::none())
        .def("search_batch",
             [](const HNSWIndex& idx, const FArr& Q, int k, int ef) {
                 return batch(idx, Q, k, [&](const float* q) { return idx.search(q, k, ef); });
             },
             py::arg("queries"), py::arg("k") = 10, py::arg("ef") = 64)
        .def("search_exact_batch",
             [](const HNSWIndex& idx, const FArr& Q, int k) {
                 return batch(idx, Q, k, [&](const float* q) { return idx.search_exact(q, k); });
             },
             py::arg("queries"), py::arg("k") = 10)
        .def("save",
             [](const HNSWIndex& idx, const std::string& path) {
                 py::gil_scoped_release nogil;
                 idx.save(path);
             })
        .def_static("load", [](const std::string& path) {
            py::gil_scoped_release nogil;
            return HNSWIndex::load(path);
        });
}
