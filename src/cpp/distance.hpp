// Distance kernels. All return "smaller is closer".
//   L2:     squared Euclidean distance
//   Cosine: 1 - dot(a, b), vectors are normalized on insert and query
#pragma once
#include <cmath>
#include <cstddef>

namespace mvdb {

inline float l2_scalar(const float* a, const float* b, size_t d) {
    float s = 0.f;
    for (size_t i = 0; i < d; ++i) {
        float t = a[i] - b[i];
        s += t * t;
    }
    return s;
}

inline float dot_scalar(const float* a, const float* b, size_t d) {
    float s = 0.f;
    for (size_t i = 0; i < d; ++i) s += a[i] * b[i];
    return s;
}

inline float cos_scalar(const float* a, const float* b, size_t d) {
    return 1.f - dot_scalar(a, b, d);
}

inline void normalize(float* v, size_t d) {
    float n = std::sqrt(dot_scalar(v, v, d));
    if (n > 0.f)
        for (size_t i = 0; i < d; ++i) v[i] /= n;
}

}  // namespace mvdb
