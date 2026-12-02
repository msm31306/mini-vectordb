// Distance kernels. All return "smaller is closer".
//   L2:     squared Euclidean distance
//   Cosine: 1 - dot(a, b), vectors are normalized on insert and query
#pragma once
#include <cmath>
#include <cstddef>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#define MVDB_SIMD "neon"
#elif defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define MVDB_SIMD "avx2"
#else
#define MVDB_SIMD "none"
#endif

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

// ---------------------------------------------------------------------------
// SIMD kernels. The scalar loops above cannot be vectorized by the compiler
// because float addition is not associative (changing the order changes the
// result), and without -ffast-math it must keep the exact order. Here we
// choose the order ourselves: 4 independent accumulators x 4 lanes = 16 floats
// per iteration, which also hides the latency of each fused multiply-add.
#if defined(__ARM_NEON)
inline float l2_simd(const float* a, const float* b, size_t d) {
    float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0;
    size_t i = 0;
    for (; i + 16 <= d; i += 16) {
        float32x4_t t0 = vsubq_f32(vld1q_f32(a + i), vld1q_f32(b + i));
        float32x4_t t1 = vsubq_f32(vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        float32x4_t t2 = vsubq_f32(vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
        float32x4_t t3 = vsubq_f32(vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
        s0 = vfmaq_f32(s0, t0, t0);
        s1 = vfmaq_f32(s1, t1, t1);
        s2 = vfmaq_f32(s2, t2, t2);
        s3 = vfmaq_f32(s3, t3, t3);
    }
    for (; i + 4 <= d; i += 4) {
        float32x4_t t = vsubq_f32(vld1q_f32(a + i), vld1q_f32(b + i));
        s0 = vfmaq_f32(s0, t, t);
    }
    float s = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    for (; i < d; ++i) {
        float t = a[i] - b[i];
        s += t * t;
    }
    return s;
}

inline float dot_simd(const float* a, const float* b, size_t d) {
    float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0;
    size_t i = 0;
    for (; i + 16 <= d; i += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    for (; i + 4 <= d; i += 4) s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
    float s = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    for (; i < d; ++i) s += a[i] * b[i];
    return s;
}
#elif defined(__AVX2__) && defined(__FMA__)
inline float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);
    return _mm_cvtss_f32(lo);
}

inline float l2_simd(const float* a, const float* b, size_t d) {
    __m256 s0 = _mm256_setzero_ps(), s1 = s0;
    size_t i = 0;
    for (; i + 16 <= d; i += 16) {
        __m256 t0 = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        __m256 t1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8));
        s0 = _mm256_fmadd_ps(t0, t0, s0);
        s1 = _mm256_fmadd_ps(t1, t1, s1);
    }
    float s = hsum256(_mm256_add_ps(s0, s1));
    for (; i < d; ++i) {
        float t = a[i] - b[i];
        s += t * t;
    }
    return s;
}

inline float dot_simd(const float* a, const float* b, size_t d) {
    __m256 s0 = _mm256_setzero_ps(), s1 = s0;
    size_t i = 0;
    for (; i + 16 <= d; i += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    }
    float s = hsum256(_mm256_add_ps(s0, s1));
    for (; i < d; ++i) s += a[i] * b[i];
    return s;
}
#else
inline float l2_simd(const float* a, const float* b, size_t d) { return l2_scalar(a, b, d); }
inline float dot_simd(const float* a, const float* b, size_t d) { return dot_scalar(a, b, d); }
#endif

inline float cos_simd(const float* a, const float* b, size_t d) {
    return 1.f - dot_simd(a, b, d);
}

}  // namespace mvdb
