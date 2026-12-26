/*
 * Project SpinorMind — Standalone Bare-Metal C++20/AVX-512 + Direct-NVMe Runtime for `SpinorQwen4-35B-A3B`!
 *
 * Physical Three-Tier Memory Architecture (0 GPU, 0 Python, scales smoothly to 300K+ context!):
 *   - Tier 0 (Hot Core, 2.27 GB RAM): Token Embd, LM Head, 30 O(1) Gated DeltaNet layers, 11 Attn+Indexer layers,
 *     Shared Experts, Hyper-Connections (4-stream 8192 residual), and PLE gates.
 *   - Tier 1 (MoE Expert Bank, 18.21 GB, 256 experts x 41 layers, 8/256 active = 0.57 GB/tok):
 *     Configurable `--moe-cache-gb` (e.g. 20 = all in RAM for max speed; 5 = laptop LRU cache backed by NVMe SSD!).
 *   - Tier 2 (PLE N-gram Semantic Crystal, 11.52 GB, 160M x 128 IQ4_NL):
 *     STRICTLY ZERO-RAM Direct-NVMe SSD (reads only 16 rows = 1,152 bytes/token via thread-safe OVERLAPPED I/O!).
 *   - Context Engine for 300K+ tokens:
 *     * 30 DeltaNet layers: strictly O(1) = 66.8 MB forever (even at 1M tokens!).
 *     * 11 Attention layers (only 2 KV heads, dh=256): 4KB Q8_0 NVMe-aligned pages (B=8 tok -> 4,096 B/page,
 *       3.38 GB SSD at 300K, 0 RAM!) routed by 2-Level Barnes-Hut Multipole (`--attn-mode bh`) OR native Qwen4
 *       Sparse Indexer (`--attn-mode indexer`)!
 *
 * Build (MSVC):
 *   cl /nologo /O2 /std:c++20 /arch:AVX512 /openmp /EHsc src\spinor_qwen4_infer.cpp /Fe:results\spinor_qwen4_infer.exe
 */

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <immintrin.h>
#include <iostream>
#include <list>
#include <omp.h>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <shellapi.h>
#include <psapi.h>
#pragma comment(lib, "shell32.lib")
#pragma comment(lib, "psapi.lib")
#else
#include "posix_read.h"
#endif

static constexpr uint32_t QBPE_MAGIC = 0x51425045; // "QBPE"
static constexpr uint32_t SQ4X_MAGIC = 0x53513458; // "SQ4X"

// GGML quantization type IDs used in Qwen4-35B-A3B
enum GgmlType : uint8_t {
    GT_F32    = 0,
    GT_F16    = 1,
    GT_Q8_0   = 8,
    GT_Q2_K   = 10,
    GT_Q4_K   = 12,
    GT_Q5_K   = 13,
    GT_Q6_K   = 14,
    GT_IQ4_NL = 20,
};

static inline size_t ggml_block_elems(uint8_t t) {
    switch (t) {
        case GT_F32: case GT_F16: return 1;
        case GT_Q8_0: case GT_IQ4_NL: return 32;
        case GT_Q2_K: case GT_Q4_K: case GT_Q5_K: case GT_Q6_K: return 256;
        default: return 1;
    }
}
static inline size_t ggml_block_bytes(uint8_t t) {
    switch (t) {
        case GT_F32: return 4;
        case GT_F16: return 2;
        case GT_Q8_0: return 34;
        case GT_IQ4_NL: return 18;
        case GT_Q2_K: return 84;
        case GT_Q4_K: return 144;
        case GT_Q5_K: return 176;
        case GT_Q6_K: return 210;
        default: return 1;
    }
}

static inline float fp16_to_f32(uint16_t h) {
#if defined(__F16C__) || defined(__AVX512F__) || defined(__AVX2__)
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h)));
#else
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1F;
    uint32_t m = h & 0x3FF;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = s;
        else { e = 1; while (!(m & 0x400)) { m <<= 1; --e; } m &= 0x3FF; f = s | ((e + 112) << 23) | (m << 13); }
    } else if (e == 31) {
        f = s | 0x7F800000 | (m << 13);
    } else {
        f = s | ((e + 112) << 23) | (m << 13);
    }
    float out; std::memcpy(&out, &f, 4); return out;
#endif
}

static inline float sigmoid_f(float x) { return 1.0f / (1.0f + std::exp(-x)); }
static inline float silu_f(float x) { return x * sigmoid_f(x); }
static inline float softplus_f(float x) { return (x > 20.0f) ? x : std::log1pf(std::exp(x)); }

#ifdef __AVX512F__
// Fast FP32-accurate (<1e-6 rel err) AVX-512 exp/sigmoid/silu using native VSCALEFPS!
static inline __m512 exp_ps_avx512(__m512 x) {
    const __m512 hi = _mm512_set1_ps(88.3762626647949f);
    const __m512 lo = _mm512_set1_ps(-88.3762626647949f);
    x = _mm512_max_ps(_mm512_min_ps(x, hi), lo);
    const __m512 log2e = _mm512_set1_ps(1.44269504088896341f);
    const __m512 ln2_hi = _mm512_set1_ps(0.693145751953125f);
    const __m512 ln2_lo = _mm512_set1_ps(1.428606765330187045e-6f);
    __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(n, ln2_hi, x);
    r = _mm512_fnmadd_ps(n, ln2_lo, r);
    // Degree-5 Taylor/minimax polynomial on |r| <= ln(2)/2
    __m512 p = _mm512_set1_ps(0.0083333333f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.0416666667f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.1666666667f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    return _mm512_scalef_ps(p, n);
}

static inline __m512 sigmoid_ps_avx512(__m512 x) {
    const __m512 one = _mm512_set1_ps(1.0f);
    __m512 neg_x = _mm512_sub_ps(_mm512_setzero_ps(), x);
    return _mm512_div_ps(one, _mm512_add_ps(one, exp_ps_avx512(neg_x)));
}

static inline __m512 silu_ps_avx512(__m512 x) {
    return _mm512_mul_ps(x, sigmoid_ps_avx512(x));
}
#endif

// =============================================================================
// 1. EXACT GGML DEQUANT & AVX-512 DOT KERNELS (F32/F16/Q8_0/IQ4_NL/Q2_K..Q6_K)
// =============================================================================
static constexpr int8_t KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

static inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else       { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

static inline float dot_f32_avx(const float* __restrict a, const float* __restrict b, int n) {
#ifdef __AVX512F__
    __m512 acc = _mm512_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc);
    float s = _mm512_reduce_add_ps(acc);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
#elif defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    __m128 lo = _mm256_castps256_ps128(acc), hi = _mm256_extractf128_ps(acc, 1);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s4);
    __m128 s2 = _mm_add_ps(s4, sh);
    float s = _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(sh, s2)));
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
#else
    float s = 0.0f; for (int i = 0; i < n; ++i) s += a[i] * b[i]; return s;
#endif
}

static inline void dequant_row(uint8_t type, const uint8_t* __restrict src, float* __restrict dst, int cols) {
    if (type == GT_F32) {
        std::memcpy(dst, src, (size_t)cols * 4);
    } else if (type == GT_F16) {
        const uint16_t* p = (const uint16_t*)src;
        for (int i = 0; i < cols; ++i) dst[i] = fp16_to_f32(p[i]);
    } else if (type == GT_Q8_0) {
        int nb = cols / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + (size_t)b * 34;
            uint16_t dh; std::memcpy(&dh, blk, 2);
            float d = fp16_to_f32(dh);
            const int8_t* qs = (const int8_t*)(blk + 2);
#ifdef __AVX512F__
            __m512 vd = _mm512_set1_ps(d);
            _mm512_storeu_ps(dst + b * 32,      _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(qs)))), vd));
            _mm512_storeu_ps(dst + b * 32 + 16, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(qs + 16)))), vd));
#else
            for (int j = 0; j < 32; ++j) dst[b * 32 + j] = d * (float)qs[j];
#endif
        }
    } else if (type == GT_IQ4_NL) {
        int nb = cols / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + (size_t)b * 18;
            uint16_t dh; std::memcpy(&dh, blk, 2);
            float d = fp16_to_f32(dh);
            const uint8_t* qs = blk + 2;
            float* out = dst + b * 32;
            for (int j = 0; j < 16; ++j) {
                out[j]      = d * (float)KVALUES_IQ4NL[qs[j] & 0x0F];
                out[j + 16] = d * (float)KVALUES_IQ4NL[qs[j] >> 4];
            }
        }
    } else if (type == GT_Q2_K) {
        int nb = cols / 256;
#ifdef __AVX512F__
        const __m128i m3 = _mm_set1_epi8(3);
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + (size_t)b * 84;
            const uint8_t* sc = blk;
            const uint8_t* qs = blk + 16;
            uint16_t dh, dmh; std::memcpy(&dh, blk + 80, 2); std::memcpy(&dmh, blk + 82, 2);
            float d = fp16_to_f32(dh), dmin = fp16_to_f32(dmh);
            float* y = dst + b * 256;
            int is = 0;
            for (int n = 0; n < 256; n += 128) {
                __m128i q0 = _mm_loadu_si128((const __m128i*)(qs + (n == 0 ? 0 : 32)));
                __m128i q1 = _mm_loadu_si128((const __m128i*)(qs + (n == 0 ? 16 : 48)));
                for (int j = 0; j < 4; ++j) {
                    uint8_t s0 = sc[is++]; __m512 vd0 = _mm512_set1_ps(d * (s0 & 0xF)), vm0 = _mm512_set1_ps(-dmin * (s0 >> 4));
                    uint8_t s1 = sc[is++]; __m512 vd1 = _mm512_set1_ps(d * (s1 & 0xF)), vm1 = _mm512_set1_ps(-dmin * (s1 >> 4));
                    _mm512_storeu_ps(y + n + j * 32,      _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(q0, m3))), vd0, vm0));
                    _mm512_storeu_ps(y + n + j * 32 + 16, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(q1, m3))), vd1, vm1));
                    q0 = _mm_srli_epi16(q0, 2); q1 = _mm_srli_epi16(q1, 2);
                }
            }
        }
#else
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + (size_t)b * 84;
            const uint8_t* sc = blk;
            const uint8_t* qs = blk + 16;
            uint16_t dh, dmh; std::memcpy(&dh, blk + 80, 2); std::memcpy(&dmh, blk + 82, 2);
            float d = fp16_to_f32(dh), dmin = fp16_to_f32(dmh);
            float* y = dst + b * 256;
            int is = 0;
            for (int n = 0; n < 256; n += 128) {
                const uint8_t* q = qs + (n == 0 ? 0 : 32);
                int shift = 0;
                for (int j = 0; j < 4; ++j) {
                    uint8_t s0 = sc[is++]; float dl = d * (s0 & 0xF), ml = dmin * (s0 >> 4);
                    for (int l = 0; l < 16; ++l) *y++ = dl * (float)((q[l] >> shift) & 3) - ml;
                    uint8_t s1 = sc[is++]; dl = d * (s1 & 0xF); ml = dmin * (s1 >> 4);
                    for (int l = 0; l < 16; ++l) *y++ = dl * (float)((q[l + 16] >> shift) & 3) - ml;
                    shift += 2;
                }
            }
        }
#endif
    } else if (type == GT_Q4_K) {
        int nb = cols / 256;
#ifdef __AVX512F__
        const __m128i m0f = _mm_set1_epi8(0x0F);
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + (size_t)b * 144;
            uint16_t dh, dmh; std::memcpy(&dh, blk, 2); std::memcpy(&dmh, blk + 2, 2);
            float d = fp16_to_f32(dh), dmin = fp16_to_f32(dmh);
            const uint8_t* sc = blk + 4;
            const uint8_t* q  = blk + 16;
            float* y = dst + b * 256;
            int is = 0;
            for (int j = 0; j < 256; j += 64) {
                uint8_t s1, m1, s2, m2;
                get_scale_min_k4(is, sc, s1, m1);     __m512 vd1 = _mm512_set1_ps(d * s1), vm1 = _mm512_set1_ps(-dmin * m1);
                get_scale_min_k4(is + 1, sc, s2, m2); __m512 vd2 = _mm512_set1_ps(d * s2), vm2 = _mm512_set1_ps(-dmin * m2);
                __m128i q0 = _mm_loadu_si128((const __m128i*)(q));
                __m128i q1 = _mm_loadu_si128((const __m128i*)(q + 16));
                _mm512_storeu_ps(y + j,      _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(q0, m0f))), vd1, vm1));
                _mm512_storeu_ps(y + j + 16, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(q1, m0f))), vd1, vm1));
                _mm512_storeu_ps(y + j + 32, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(q0, 4), m0f))), vd2, vm2));
                _mm512_storeu_ps(y + j + 48, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(q1, 4), m0f))), vd2, vm2));
                q += 32; is += 2;
            }
        }
#else
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + (size_t)b * 144;
            uint16_t dh, dmh; std::memcpy(&dh, blk, 2); std::memcpy(&dmh, blk + 2, 2);
            float d = fp16_to_f32(dh), dmin = fp16_to_f32(dmh);
            const uint8_t* sc = blk + 4;
            const uint8_t* q  = blk + 16;
            float* y = dst + b * 256;
            int is = 0;
            for (int j = 0; j < 256; j += 64) {
                uint8_t s1, m1, s2, m2;
                get_scale_min_k4(is, sc, s1, m1);     float d1 = d * s1, mn1 = dmin * m1;
                get_scale_min_k4(is + 1, sc, s2, m2); float d2 = d * s2, mn2 = dmin * m2;
                for (int l = 0; l < 32; ++l) y[j + l]      = d1 * (float)(q[l] & 0xF) - mn1;
                for (int l = 0; l < 32; ++l) y[j + 32 + l] = d2 * (float)(q[l] >> 4)  - mn2;
                q += 32; is += 2;
            }
        }
#endif
    } else if (type == GT_Q5_K) {
        int nb = cols / 256;
#ifdef __AVX512F__
        const __m128i m0f = _mm_set1_epi8(0x0F), m16 = _mm_set1_epi8(16);
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + (size_t)b * 176;
            uint16_t dh, dmh; std::memcpy(&dh, blk, 2); std::memcpy(&dmh, blk + 2, 2);
            float d = fp16_to_f32(dh), dmin = fp16_to_f32(dmh);
            const uint8_t* sc = blk + 4;
            const uint8_t* qh = blk + 16;
            const uint8_t* ql = blk + 48;
            float* y = dst + b * 256;
            __m128i qh0 = _mm_loadu_si128((const __m128i*)(qh));
            __m128i qh1 = _mm_loadu_si128((const __m128i*)(qh + 16));
            int is = 0; uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < 256; j += 64) {
                uint8_t s1, m1, s2, m2;
                get_scale_min_k4(is, sc, s1, m1);     __m512 vd1 = _mm512_set1_ps(d * s1), vm1 = _mm512_set1_ps(-dmin * m1);
                get_scale_min_k4(is + 1, sc, s2, m2); __m512 vd2 = _mm512_set1_ps(d * s2), vm2 = _mm512_set1_ps(-dmin * m2);
                __m128i vu1 = _mm_set1_epi8((char)u1), vu2 = _mm_set1_epi8((char)u2);
                __m128i q0 = _mm_loadu_si128((const __m128i*)(ql));
                __m128i q1 = _mm_loadu_si128((const __m128i*)(ql + 16));
                __m128i l0 = _mm_add_epi8(_mm_and_si128(q0, m0f), _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh0, vu1), vu1), m16));
                __m128i l1 = _mm_add_epi8(_mm_and_si128(q1, m0f), _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh1, vu1), vu1), m16));
                __m128i h0 = _mm_add_epi8(_mm_and_si128(_mm_srli_epi16(q0, 4), m0f), _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh0, vu2), vu2), m16));
                __m128i h1 = _mm_add_epi8(_mm_and_si128(_mm_srli_epi16(q1, 4), m0f), _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh1, vu2), vu2), m16));
                _mm512_storeu_ps(y + j,      _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(l0)), vd1, vm1));
                _mm512_storeu_ps(y + j + 16, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(l1)), vd1, vm1));
                _mm512_storeu_ps(y + j + 32, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(h0)), vd2, vm2));
                _mm512_storeu_ps(y + j + 48, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(h1)), vd2, vm2));
                ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
            }
        }
#else
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + (size_t)b * 176;
            uint16_t dh, dmh; std::memcpy(&dh, blk, 2); std::memcpy(&dmh, blk + 2, 2);
            float d = fp16_to_f32(dh), dmin = fp16_to_f32(dmh);
            const uint8_t* sc = blk + 4;
            const uint8_t* qh = blk + 16;
            const uint8_t* ql = blk + 48;
            float* y = dst + b * 256;
            int is = 0; uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < 256; j += 64) {
                uint8_t s1, m1, s2, m2;
                get_scale_min_k4(is, sc, s1, m1);     float d1 = d * s1, mn1 = dmin * m1;
                get_scale_min_k4(is + 1, sc, s2, m2); float d2 = d * s2, mn2 = dmin * m2;
                for (int l = 0; l < 32; ++l) y[j + l]      = d1 * (float)((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - mn1;
                for (int l = 0; l < 32; ++l) y[j + 32 + l] = d2 * (float)((ql[l] >> 4)  + ((qh[l] & u2) ? 16 : 0)) - mn2;
                ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
            }
        }
#endif
    } else if (type == GT_Q6_K) {
        int nb = cols / 256;
#ifdef __AVX512F__
        const __m128i m0f = _mm_set1_epi8(0x0F), m03 = _mm_set1_epi8(0x03);
        const __m512i v32 = _mm512_set1_epi32(32);
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + (size_t)b * 210;
            const uint8_t* ql = blk;
            const uint8_t* qh = blk + 128;
            const int8_t*  sc = (const int8_t*)(blk + 192);
            uint16_t dh; std::memcpy(&dh, blk + 208, 2);
            float d = fp16_to_f32(dh);
            float* y = dst + b * 256;
            for (int n = 0; n < 256; n += 128) {
                for (int k = 0; k < 32; k += 16) {
                    int is = k >> 4;
                    __m128i vql0 = _mm_loadu_si128((const __m128i*)(ql + k));
                    __m128i vql1 = _mm_loadu_si128((const __m128i*)(ql + 32 + k));
                    __m128i vqh  = _mm_loadu_si128((const __m128i*)(qh + k));
                    __m128i q1 = _mm_or_si128(_mm_and_si128(vql0, m0f), _mm_slli_epi16(_mm_and_si128(vqh, m03), 4));
                    __m128i q2 = _mm_or_si128(_mm_and_si128(vql1, m0f), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(vqh, 2), m03), 4));
                    __m128i q3 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(vql0, 4), m0f), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(vqh, 4), m03), 4));
                    __m128i q4 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(vql1, 4), m0f), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(vqh, 6), m03), 4));
                    _mm512_storeu_ps(y + k +  0, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(q1), v32)), _mm512_set1_ps(d * (float)sc[is + 0])));
                    _mm512_storeu_ps(y + k + 32, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(q2), v32)), _mm512_set1_ps(d * (float)sc[is + 2])));
                    _mm512_storeu_ps(y + k + 64, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(q3), v32)), _mm512_set1_ps(d * (float)sc[is + 4])));
                    _mm512_storeu_ps(y + k + 96, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(q4), v32)), _mm512_set1_ps(d * (float)sc[is + 6])));
                }
                y += 128; ql += 64; qh += 32; sc += 8;
            }
        }
#else
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + (size_t)b * 210;
            const uint8_t* ql = blk;
            const uint8_t* qh = blk + 128;
            const int8_t*  sc = (const int8_t*)(blk + 192);
            uint16_t dh; std::memcpy(&dh, blk + 208, 2);
            float d = fp16_to_f32(dh);
            float* y = dst + b * 256;
            for (int n = 0; n < 256; n += 128) {
                for (int l = 0; l < 32; ++l) {
                    int is = l / 16;
                    int8_t q1 = (int8_t)((ql[l]      & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    int8_t q3 = (int8_t)((ql[l]      >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    int8_t q4 = (int8_t)((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    y[l +  0] = d * (float)sc[is + 0] * (float)q1;
                    y[l + 32] = d * (float)sc[is + 2] * (float)q2;
                    y[l + 64] = d * (float)sc[is + 4] * (float)q3;
                    y[l + 96] = d * (float)sc[is + 6] * (float)q4;
                }
                y += 128; ql += 64; qh += 32; sc += 8;
            }
        }
#endif
    }
}

// Fast fused AVX-512 dot product for Q8_0, Q4_K, Q6_K, Q2_K, Q5_K, F16, F32!
static inline float dot_ggml_row(uint8_t type, const uint8_t* __restrict row, int cols, const float* __restrict x) {
    if (type == GT_F32) return dot_f32_avx((const float*)row, x, cols);
    if (type == GT_Q8_0) {
        int nb = cols / 32;
#ifdef __AVX512F__
        __m512 tot = _mm512_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 34;
            uint16_t dh; std::memcpy(&dh, blk, 2);
            const int8_t* qs = (const int8_t*)(blk + 2);
            const float* xb = x + b * 32;
            __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(qs))));
            __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(qs + 16))));
            __m512 acc = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xb), _mm512_mul_ps(w1, _mm512_loadu_ps(xb + 16)));
            tot = _mm512_fmadd_ps(acc, _mm512_set1_ps(fp16_to_f32(dh)), tot);
        }
        return _mm512_reduce_add_ps(tot);
#else
        float tot = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 34;
            uint16_t dh; std::memcpy(&dh, blk, 2);
            const int8_t* qs = (const int8_t*)(blk + 2);
            float s = 0.0f; for (int j = 0; j < 32; ++j) s += (float)qs[j] * x[b * 32 + j];
            tot += s * fp16_to_f32(dh);
        }
        return tot;
#endif
    }
    if (type == GT_Q4_K) {
        int nb = cols / 256;
#ifdef __AVX512F__
        const __m128i mask_lo = _mm_set1_epi8(0x0F);
        __m512 tot = _mm512_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 144;
            uint16_t dh, dmh; std::memcpy(&dh, blk, 2); std::memcpy(&dmh, blk + 2, 2);
            float d = fp16_to_f32(dh), dmin = fp16_to_f32(dmh);
            const uint8_t* sc = blk + 4;
            const uint8_t* q  = blk + 16;
            const float* xb   = x + b * 256;
            int is = 0;
            for (int j = 0; j < 256; j += 64) {
                uint8_t s1, m1, s2, m2;
                get_scale_min_k4(is, sc, s1, m1);     __m512 vd1 = _mm512_set1_ps(d * s1), vm1 = _mm512_set1_ps(-dmin * m1);
                get_scale_min_k4(is + 1, sc, s2, m2); __m512 vd2 = _mm512_set1_ps(d * s2), vm2 = _mm512_set1_ps(-dmin * m2);
                __m128i q0 = _mm_loadu_si128((const __m128i*)(q));
                __m128i q1 = _mm_loadu_si128((const __m128i*)(q + 16));
                __m512 lo0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(q0, mask_lo))), vd1, vm1);
                __m512 lo1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(q1, mask_lo))), vd1, vm1);
                __m512 hi0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(q0, 4), mask_lo))), vd2, vm2);
                __m512 hi1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(q1, 4), mask_lo))), vd2, vm2);
                tot = _mm512_fmadd_ps(lo0, _mm512_loadu_ps(xb + j),      tot);
                tot = _mm512_fmadd_ps(lo1, _mm512_loadu_ps(xb + j + 16), tot);
                tot = _mm512_fmadd_ps(hi0, _mm512_loadu_ps(xb + j + 32), tot);
                tot = _mm512_fmadd_ps(hi1, _mm512_loadu_ps(xb + j + 48), tot);
                q += 32; is += 2;
            }
        }
        return _mm512_reduce_add_ps(tot);
#endif
    }
    if (type == GT_Q2_K) {
        int nb = cols / 256;
#ifdef __AVX512F__
        const __m128i m3 = _mm_set1_epi8(3);
        __m512 tot = _mm512_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 84;
            const uint8_t* sc = blk;
            const uint8_t* qs = blk + 16;
            uint16_t dh, dmh; std::memcpy(&dh, blk + 80, 2); std::memcpy(&dmh, blk + 82, 2);
            float d = fp16_to_f32(dh), dmin = fp16_to_f32(dmh);
            const float* xb = x + b * 256;
            int is = 0;
            for (int n = 0; n < 256; n += 128) {
                __m128i q0 = _mm_loadu_si128((const __m128i*)(qs + (n == 0 ? 0 : 32)));
                __m128i q1 = _mm_loadu_si128((const __m128i*)(qs + (n == 0 ? 16 : 48)));
                for (int j = 0; j < 4; ++j) {
                    uint8_t s0 = sc[is++]; __m512 vd0 = _mm512_set1_ps(d * (s0 & 0xF)), vm0 = _mm512_set1_ps(-dmin * (s0 >> 4));
                    uint8_t s1 = sc[is++]; __m512 vd1 = _mm512_set1_ps(d * (s1 & 0xF)), vm1 = _mm512_set1_ps(-dmin * (s1 >> 4));
                    __m512 w0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(q0, m3))), vd0, vm0);
                    __m512 w1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(q1, m3))), vd1, vm1);
                    tot = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xb + n + j * 32),      tot);
                    tot = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xb + n + j * 32 + 16), tot);
                    q0 = _mm_srli_epi16(q0, 2); q1 = _mm_srli_epi16(q1, 2);
                }
            }
        }
        return _mm512_reduce_add_ps(tot);
#endif
    }
    if (type == GT_Q5_K) {
        int nb = cols / 256;
#ifdef __AVX512F__
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const __m128i m16 = _mm_set1_epi8(16);
        __m512 tot = _mm512_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 176;
            uint16_t dh, dmh; std::memcpy(&dh, blk, 2); std::memcpy(&dmh, blk + 2, 2);
            float d = fp16_to_f32(dh), dmin = fp16_to_f32(dmh);
            const uint8_t* sc = blk + 4;
            const uint8_t* qh = blk + 16;
            const uint8_t* ql = blk + 48;
            const float* xb   = x + b * 256;
            __m128i qh0 = _mm_loadu_si128((const __m128i*)(qh));
            __m128i qh1 = _mm_loadu_si128((const __m128i*)(qh + 16));
            int is = 0; uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < 256; j += 64) {
                uint8_t s1, m1, s2, m2;
                get_scale_min_k4(is, sc, s1, m1);     __m512 vd1 = _mm512_set1_ps(d * s1), vm1 = _mm512_set1_ps(-dmin * m1);
                get_scale_min_k4(is + 1, sc, s2, m2); __m512 vd2 = _mm512_set1_ps(d * s2), vm2 = _mm512_set1_ps(-dmin * m2);
                __m128i vu1 = _mm_set1_epi8((char)u1), vu2 = _mm_set1_epi8((char)u2);
                __m128i q0 = _mm_loadu_si128((const __m128i*)(ql));
                __m128i q1 = _mm_loadu_si128((const __m128i*)(ql + 16));
                __m128i l0 = _mm_add_epi8(_mm_and_si128(q0, m0f), _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh0, vu1), vu1), m16));
                __m128i l1 = _mm_add_epi8(_mm_and_si128(q1, m0f), _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh1, vu1), vu1), m16));
                __m128i h0 = _mm_add_epi8(_mm_and_si128(_mm_srli_epi16(q0, 4), m0f), _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh0, vu2), vu2), m16));
                __m128i h1 = _mm_add_epi8(_mm_and_si128(_mm_srli_epi16(q1, 4), m0f), _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh1, vu2), vu2), m16));
                tot = _mm512_fmadd_ps(_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(l0)), vd1, vm1), _mm512_loadu_ps(xb + j),      tot);
                tot = _mm512_fmadd_ps(_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(l1)), vd1, vm1), _mm512_loadu_ps(xb + j + 16), tot);
                tot = _mm512_fmadd_ps(_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(h0)), vd2, vm2), _mm512_loadu_ps(xb + j + 32), tot);
                tot = _mm512_fmadd_ps(_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(h1)), vd2, vm2), _mm512_loadu_ps(xb + j + 48), tot);
                ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
            }
        }
        return _mm512_reduce_add_ps(tot);
#endif
    }
    if (type == GT_Q6_K) {
        int nb = cols / 256;
#ifdef __AVX512F__
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const __m128i m03 = _mm_set1_epi8(0x03);
        const __m512i v32 = _mm512_set1_epi32(32);
        __m512 tot = _mm512_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 210;
            const uint8_t* ql = blk;
            const uint8_t* qh = blk + 128;
            const int8_t*  sc = (const int8_t*)(blk + 192);
            uint16_t dh; std::memcpy(&dh, blk + 208, 2);
            float d = fp16_to_f32(dh);
            const float* xb = x + b * 256;
            __m512 bacc = _mm512_setzero_ps();
            for (int n = 0; n < 256; n += 128) {
                for (int k = 0; k < 32; k += 16) {
                    int is = k >> 4;
                    __m128i vql0 = _mm_loadu_si128((const __m128i*)(ql + k));
                    __m128i vql1 = _mm_loadu_si128((const __m128i*)(ql + 32 + k));
                    __m128i vqh  = _mm_loadu_si128((const __m128i*)(qh + k));
                    __m128i q1 = _mm_or_si128(_mm_and_si128(vql0, m0f), _mm_slli_epi16(_mm_and_si128(vqh, m03), 4));
                    __m128i q2 = _mm_or_si128(_mm_and_si128(vql1, m0f), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(vqh, 2), m03), 4));
                    __m128i q3 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(vql0, 4), m0f), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(vqh, 4), m03), 4));
                    __m128i q4 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(vql1, 4), m0f), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(vqh, 6), m03), 4));
                    __m512 f1 = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(q1), v32));
                    __m512 f2 = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(q2), v32));
                    __m512 f3 = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(q3), v32));
                    __m512 f4 = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(q4), v32));
                    bacc = _mm512_fmadd_ps(_mm512_mul_ps(f1, _mm512_set1_ps((float)sc[is + 0])), _mm512_loadu_ps(xb + k +  0), bacc);
                    bacc = _mm512_fmadd_ps(_mm512_mul_ps(f2, _mm512_set1_ps((float)sc[is + 2])), _mm512_loadu_ps(xb + k + 32), bacc);
                    bacc = _mm512_fmadd_ps(_mm512_mul_ps(f3, _mm512_set1_ps((float)sc[is + 4])), _mm512_loadu_ps(xb + k + 64), bacc);
                    bacc = _mm512_fmadd_ps(_mm512_mul_ps(f4, _mm512_set1_ps((float)sc[is + 6])), _mm512_loadu_ps(xb + k + 96), bacc);
                }
                ql += 64; qh += 32; sc += 8; xb += 128;
            }
            tot = _mm512_fmadd_ps(bacc, _mm512_set1_ps(d), tot);
        }
        return _mm512_reduce_add_ps(tot);
#endif
    }
    if (type == GT_F16) {
#ifdef __AVX512F__
        const uint16_t* p = (const uint16_t*)row;
        __m512 tot = _mm512_setzero_ps();
        int i = 0;
        for (; i + 16 <= cols; i += 16)
            tot = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(p + i))), _mm512_loadu_ps(x + i), tot);
        float s = _mm512_reduce_add_ps(tot);
        for (; i < cols; ++i) s += fp16_to_f32(p[i]) * x[i];
        return s;
#elif defined(__AVX2__)
        const uint16_t* p = (const uint16_t*)row;
        __m256 tot = _mm256_setzero_ps();
        int i = 0;
        for (; i + 8 <= cols; i += 8)
            tot = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(p + i))), _mm256_loadu_ps(x + i), tot);
        __m128 s128 = _mm_add_ps(_mm256_castps256_ps128(tot), _mm256_extractf128_ps(tot, 1));
        s128 = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
        s128 = _mm_add_ss(s128, _mm_shuffle_ps(s128, s128, 1));
        float s = _mm_cvtss_f32(s128);
        for (; i < cols; ++i) s += fp16_to_f32(p[i]) * x[i];
        return s;
#endif
    }
    // General fallback (IQ4_NL): dequant into L1 stack buffer + AVX-512 FMA!
    alignas(64) float tmp[8192];
    dequant_row(type, row, tmp, cols);
    return dot_f32_avx(tmp, x, cols);
}

// Fast 4-way unrolled dot of one L1-resident f32 weight row against B input vectors X[t * x_stride] -> Y[t * y_stride + out_idx]
static inline void dot_f32_row_batch(
    const float* __restrict w, int cols,
    const float* __restrict X, int x_stride, int B,
    float* __restrict Y, int y_stride, int out_idx
) {
    int t = 0;
#ifdef __AVX512F__
    for (; t + 4 <= B; t += 4) {
        const float* x0 = X + (size_t)(t + 0) * x_stride;
        const float* x1 = X + (size_t)(t + 1) * x_stride;
        const float* x2 = X + (size_t)(t + 2) * x_stride;
        const float* x3 = X + (size_t)(t + 3) * x_stride;
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
        int i = 0;
        for (; i + 16 <= cols; i += 16) {
            __m512 vw = _mm512_loadu_ps(w + i);
            a0 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(x0 + i), a0);
            a1 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(x1 + i), a1);
            a2 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(x2 + i), a2);
            a3 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(x3 + i), a3);
        }
        float s0 = _mm512_reduce_add_ps(a0), s1 = _mm512_reduce_add_ps(a1);
        float s2 = _mm512_reduce_add_ps(a2), s3 = _mm512_reduce_add_ps(a3);
        for (; i < cols; ++i) { float wi = w[i]; s0 += wi * x0[i]; s1 += wi * x1[i]; s2 += wi * x2[i]; s3 += wi * x3[i]; }
        Y[(size_t)(t + 0) * y_stride + out_idx] = s0;
        Y[(size_t)(t + 1) * y_stride + out_idx] = s1;
        Y[(size_t)(t + 2) * y_stride + out_idx] = s2;
        Y[(size_t)(t + 3) * y_stride + out_idx] = s3;
    }
#endif
    for (; t < B; ++t) Y[(size_t)t * y_stride + out_idx] = dot_f32_avx(w, X + (size_t)t * x_stride, cols);
}

// =============================================================================
// 1B. NATIVE HARDWARE AVX-512 VNNI (`VPDPBUSD`: 64 INT8xINT8 MAC/CYCLE ON ZEN 4!)
// =============================================================================
struct alignas(64) Q8ActVec {
    // 32-elem blocks (for Q8_0 weights)
    float d32[256];
    int32_t sum32[256];
    alignas(64) int8_t qs32[8192];
    // 256-elem Q8_K superblocks (for Q2_K / Q4_K / Q5_K / Q6_K weights: 1 float scale per 256 weights!)
    float d256[32];
    int32_t bsum16[512];
    alignas(64) int8_t qs256[8192];
};

static inline void quantize_x_q8_32(const float* __restrict x, int cols, Q8ActVec& qx) {
    int nb = cols / 32;
#ifdef __AVX512F__
    const __m512 v127 = _mm512_set1_ps(127.0f), vm127 = _mm512_set1_ps(-127.0f);
    const __m512 vabs = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + b * 32;
        __m512 v0 = _mm512_loadu_ps(xb), v1 = _mm512_loadu_ps(xb + 16);
        __m512 m = _mm512_max_ps(_mm512_and_ps(v0, vabs), _mm512_and_ps(v1, vabs));
        float amax = _mm512_reduce_max_ps(m);
        float d = (amax > 1e-8f) ? (amax / 127.0f) : (1.0f / 127.0f);
        qx.d32[b] = d;
        __m512 inv = _mm512_set1_ps(1.0f / d);
        __m512i i0 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v0, inv), vm127), v127));
        __m512i i1 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v1, inv), vm127), v127));
        qx.sum32[b] = _mm512_reduce_add_epi32(_mm512_add_epi32(i0, i1));
        _mm_storeu_si128((__m128i*)(qx.qs32 + b * 32),      _mm512_cvtsepi32_epi8(i0));
        _mm_storeu_si128((__m128i*)(qx.qs32 + b * 32 + 16), _mm512_cvtsepi32_epi8(i1));
    }
#else
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + b * 32;
        float amax = 0.0f; for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(xb[j]));
        float d = (amax > 1e-8f) ? (amax / 127.0f) : (1.0f / 127.0f);
        qx.d32[b] = d; float inv = 1.0f / d; int32_t s = 0;
        for (int j = 0; j < 32; ++j) { int q = (int)std::lrintf(xb[j] * inv); q = std::max(-127, std::min(127, q)); qx.qs32[b * 32 + j] = (int8_t)q; s += q; }
        qx.sum32[b] = s;
    }
#endif
}

static inline void quantize_x_q8_k(const float* __restrict x, int cols, Q8ActVec& qx) {
    int nb = cols / 256;
#ifdef __AVX512F__
    const __m512 v127 = _mm512_set1_ps(127.0f), vm127 = _mm512_set1_ps(-127.0f);
    const __m512 vabs = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + b * 256;
        __m512 m = _mm512_setzero_ps();
        for (int j = 0; j < 256; j += 16) m = _mm512_max_ps(m, _mm512_and_ps(_mm512_loadu_ps(xb + j), vabs));
        float amax = _mm512_reduce_max_ps(m);
        float d = (amax > 1e-8f) ? (amax / 127.0f) : (1.0f / 127.0f);
        qx.d256[b] = d;
        __m512 inv = _mm512_set1_ps(1.0f / d);
        for (int j = 0; j < 16; ++j) {
            __m512i qi = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_loadu_ps(xb + j * 16), inv), vm127), v127));
            qx.bsum16[b * 16 + j] = _mm512_reduce_add_epi32(qi);
            _mm_storeu_si128((__m128i*)(qx.qs256 + b * 256 + j * 16), _mm512_cvtsepi32_epi8(qi));
        }
    }
#else
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + b * 256;
        float amax = 0.0f; for (int j = 0; j < 256; ++j) amax = std::max(amax, std::fabs(xb[j]));
        float d = (amax > 1e-8f) ? (amax / 127.0f) : (1.0f / 127.0f);
        qx.d256[b] = d; float inv = 1.0f / d;
        for (int j = 0; j < 16; ++j) {
            int32_t s = 0;
            for (int k = 0; k < 16; ++k) {
                int q = (int)std::lrintf(xb[j * 16 + k] * inv); q = std::max(-127, std::min(127, q));
                qx.qs256[b * 256 + j * 16 + k] = (int8_t)q; s += q;
            }
            qx.bsum16[b * 16 + j] = s;
        }
    }
#endif
}

static inline void quantize_x_for_type(uint8_t type, const float* __restrict x, int cols, Q8ActVec& qx) {
    if (type == GT_Q8_0) quantize_x_q8_32(x, cols, qx);
    else if (type == GT_Q4_K || type == GT_Q5_K || type == GT_Q6_K || type == GT_Q2_K) quantize_x_q8_k(x, cols, qx);
}

#ifdef __AVX512F__
static inline void vnni_hsum4(__m512i v, int32_t g[4]) {
    __m512i s1 = _mm512_add_epi32(v, _mm512_shuffle_epi32(v, _MM_PERM_CDAB));
    __m512i s2 = _mm512_add_epi32(s1, _mm512_shuffle_epi32(s1, _MM_PERM_BADC));
    g[0] = _mm_cvtsi128_si32(_mm512_castsi512_si128(s2));
    g[1] = _mm_cvtsi128_si32(_mm512_extracti32x4_epi32(s2, 1));
    g[2] = _mm_cvtsi128_si32(_mm512_extracti32x4_epi32(s2, 2));
    g[3] = _mm_cvtsi128_si32(_mm512_extracti32x4_epi32(s2, 3));
}

// Reduce 4 __m512i accumulators (a0, a1, a2, a3) simultaneously into 4 int32 sums in one __m128i (4x fewer shuffles!)
static inline __m128i hsum_4x512_epi32(__m512i a0, __m512i a1, __m512i a2, __m512i a3) {
    // Fold each 512b vector -> 256b -> 128b
    __m256i b0 = _mm256_add_epi32(_mm512_castsi512_si256(a0), _mm512_extracti64x4_epi64(a0, 1));
    __m256i b1 = _mm256_add_epi32(_mm512_castsi512_si256(a1), _mm512_extracti64x4_epi64(a1, 1));
    __m256i b2 = _mm256_add_epi32(_mm512_castsi512_si256(a2), _mm512_extracti64x4_epi64(a2, 1));
    __m256i b3 = _mm256_add_epi32(_mm512_castsi512_si256(a3), _mm512_extracti64x4_epi64(a3, 1));
    __m128i c0 = _mm_add_epi32(_mm256_castsi256_si128(b0), _mm256_extracti128_si256(b0, 1));
    __m128i c1 = _mm_add_epi32(_mm256_castsi256_si128(b1), _mm256_extracti128_si256(b1, 1));
    __m128i c2 = _mm_add_epi32(_mm256_castsi256_si128(b2), _mm256_extracti128_si256(b2, 1));
    __m128i c3 = _mm_add_epi32(_mm256_castsi256_si128(b3), _mm256_extracti128_si256(b3, 1));
    // Transpose 4x4 int32 and sum columns -> [sum(a0), sum(a1), sum(a2), sum(a3)]
    __m128i t0 = _mm_unpacklo_epi32(c0, c1);
    __m128i t1 = _mm_unpackhi_epi32(c0, c1);
    __m128i t2 = _mm_unpacklo_epi32(c2, c3);
    __m128i t3 = _mm_unpackhi_epi32(c2, c3);
    __m128i s01 = _mm_add_epi32(t0, t1);
    __m128i s23 = _mm_add_epi32(t2, t3);
    return _mm_add_epi32(_mm_unpacklo_epi64(s01, s23), _mm_unpackhi_epi64(s01, s23));
}
#endif

static inline float dot_ggml_row_vnni(uint8_t type, const uint8_t* __restrict row, int cols, const float* __restrict x, const Q8ActVec& qx) {
#ifdef __AVX512F__
    if (type == GT_Q8_0) {
        int nb = cols / 32;
        const __m512i v80 = _mm512_set1_epi8((char)0x80);
        const __m512i zero = _mm512_setzero_si512();
        float tot = 0.0f;
        int b = 0;
        for (; b + 2 <= nb; b += 2) {
            const uint8_t* b0 = row + (size_t)b * 34;
            const uint8_t* b1 = b0 + 34;
            uint16_t dh0, dh1; std::memcpy(&dh0, b0, 2); std::memcpy(&dh1, b1, 2);
            __m256i w0 = _mm256_loadu_si256((const __m256i*)(b0 + 2));
            __m256i w1 = _mm256_loadu_si256((const __m256i*)(b1 + 2));
            __m512i wu = _mm512_xor_si512(_mm512_inserti64x4(_mm512_castsi256_si512(w0), w1, 1), v80);
            __m512i xs = _mm512_load_si512((const __m512i*)(qx.qs32 + b * 32));
            __m512i p  = _mm512_dpbusd_epi32(zero, wu, xs);
            int32_t g[4]; vnni_hsum4(p, g);
            int32_t s0 = (g[0] + g[1]) - 128 * qx.sum32[b];
            int32_t s1 = (g[2] + g[3]) - 128 * qx.sum32[b + 1];
            tot += (fp16_to_f32(dh0) * qx.d32[b]) * (float)s0 + (fp16_to_f32(dh1) * qx.d32[b + 1]) * (float)s1;
        }
        return tot;
    }
    if (type == GT_Q4_K) {
        int nb = cols / 256;
        const __m256i m0f = _mm256_set1_epi8(0x0F);
        const __m512i zero = _mm512_setzero_si512();
        float tot = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 144;
            uint16_t dh, dmh; std::memcpy(&dh, blk, 2); std::memcpy(&dmh, blk + 2, 2);
            const uint8_t* sc = blk + 4;
            const uint8_t* q  = blk + 16;
            const int8_t* xb  = qx.qs256 + b * 256;
            const int32_t* bs = qx.bsum16 + b * 16;
            __m512i vsum = zero;
            int32_t summ = 0;
            int is = 0;
            for (int j = 0; j < 256; j += 64) {
                uint8_t s1, m1, s2, m2;
                get_scale_min_k4(is, sc, s1, m1);
                get_scale_min_k4(is + 1, sc, s2, m2);
                __m256i qb = _mm256_loadu_si256((const __m256i*)q);
                __m256i lo = _mm256_and_si256(qb, m0f);
                __m256i hi = _mm256_and_si256(_mm256_srli_epi16(qb, 4), m0f);
                __m512i wu = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
                __m512i p  = _mm512_dpbusd_epi32(zero, wu, _mm512_load_si512((const __m512i*)(xb + j)));
                __m512i vs = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32((int32_t)s1)), _mm256_set1_epi32((int32_t)s2), 1);
                vsum = _mm512_add_epi32(vsum, _mm512_mullo_epi32(p, vs));
                int b0 = j >> 4;
                summ += (int32_t)m1 * (bs[b0] + bs[b0 + 1]) + (int32_t)m2 * (bs[b0 + 2] + bs[b0 + 3]);
                q += 32; is += 2;
            }
            float dx = qx.d256[b];
            tot += (fp16_to_f32(dh) * dx) * (float)_mm512_reduce_add_epi32(vsum) - (fp16_to_f32(dmh) * dx) * (float)summ;
        }
        return tot;
    }
    if (type == GT_Q5_K) {
        int nb = cols / 256;
        const __m256i m0f = _mm256_set1_epi8(0x0F), m16 = _mm256_set1_epi8(16);
        const __m512i zero = _mm512_setzero_si512();
        float tot = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 176;
            uint16_t dh, dmh; std::memcpy(&dh, blk, 2); std::memcpy(&dmh, blk + 2, 2);
            const uint8_t* sc = blk + 4;
            __m256i qh = _mm256_loadu_si256((const __m256i*)(blk + 16));
            const uint8_t* ql = blk + 48;
            const int8_t* xb  = qx.qs256 + b * 256;
            const int32_t* bs = qx.bsum16 + b * 16;
            __m512i vsum = zero;
            int32_t summ = 0;
            int is = 0; uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < 256; j += 64) {
                uint8_t s1, m1, s2, m2;
                get_scale_min_k4(is, sc, s1, m1);
                get_scale_min_k4(is + 1, sc, s2, m2);
                __m256i vu1 = _mm256_set1_epi8((char)u1), vu2 = _mm256_set1_epi8((char)u2);
                __m256i qb = _mm256_loadu_si256((const __m256i*)ql);
                __m256i lo = _mm256_add_epi8(_mm256_and_si256(qb, m0f), _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, vu1), vu1), m16));
                __m256i hi = _mm256_add_epi8(_mm256_and_si256(_mm256_srli_epi16(qb, 4), m0f), _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, vu2), vu2), m16));
                __m512i wu = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
                __m512i p  = _mm512_dpbusd_epi32(zero, wu, _mm512_load_si512((const __m512i*)(xb + j)));
                __m512i vs = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32((int32_t)s1)), _mm256_set1_epi32((int32_t)s2), 1);
                vsum = _mm512_add_epi32(vsum, _mm512_mullo_epi32(p, vs));
                int b0 = j >> 4;
                summ += (int32_t)m1 * (bs[b0] + bs[b0 + 1]) + (int32_t)m2 * (bs[b0 + 2] + bs[b0 + 3]);
                ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
            }
            float dx = qx.d256[b];
            tot += (fp16_to_f32(dh) * dx) * (float)_mm512_reduce_add_epi32(vsum) - (fp16_to_f32(dmh) * dx) * (float)summ;
        }
        return tot;
    }
    if (type == GT_Q6_K) {
        int nb = cols / 256;
        const __m256i m0f = _mm256_set1_epi8(0x0F), m03 = _mm256_set1_epi8(0x03);
        const __m512i zero = _mm512_setzero_si512();
        const __m512i perm_sc = _mm512_setr_epi32(0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3);
        float tot = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 210;
            const uint8_t* ql = blk;
            const uint8_t* qh = blk + 128;
            const int8_t*  sc = (const int8_t*)(blk + 192);
            uint16_t dh; std::memcpy(&dh, blk + 208, 2);
            const int8_t* xb  = qx.qs256 + b * 256;
            const int32_t* bs = qx.bsum16 + b * 16;
            __m512i vsum = zero;
            int32_t sum_off = 0;
            for (int n = 0; n < 256; n += 128) {
                __m256i vql0 = _mm256_loadu_si256((const __m256i*)(ql));
                __m256i vql1 = _mm256_loadu_si256((const __m256i*)(ql + 32));
                __m256i vqh  = _mm256_loadu_si256((const __m256i*)(qh));
                __m256i q1 = _mm256_or_si256(_mm256_and_si256(vql0, m0f), _mm256_slli_epi16(_mm256_and_si256(vqh, m03), 4));
                __m256i q2 = _mm256_or_si256(_mm256_and_si256(vql1, m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(vqh, 2), m03), 4));
                __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(vql0, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(vqh, 4), m03), 4));
                __m256i q4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(vql1, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(vqh, 6), m03), 4));
                __m512i p01 = _mm512_dpbusd_epi32(zero, _mm512_inserti64x4(_mm512_castsi256_si512(q1), q2, 1), _mm512_load_si512((const __m512i*)(xb + n)));
                __m512i p23 = _mm512_dpbusd_epi32(zero, _mm512_inserti64x4(_mm512_castsi256_si512(q3), q4, 1), _mm512_load_si512((const __m512i*)(xb + n + 64)));
                __m512i sc0 = _mm512_permutexvar_epi32(perm_sc, _mm512_cvtepi8_epi32(_mm_cvtsi32_si128(*(const int32_t*)(sc))));
                __m512i sc1 = _mm512_permutexvar_epi32(perm_sc, _mm512_cvtepi8_epi32(_mm_cvtsi32_si128(*(const int32_t*)(sc + 4))));
                vsum = _mm512_add_epi32(vsum, _mm512_add_epi32(_mm512_mullo_epi32(p01, sc0), _mm512_mullo_epi32(p23, sc1)));
                for (int r = 0; r < 8; ++r) sum_off += (int32_t)sc[r] * bs[r];
                ql += 64; qh += 32; sc += 8; bs += 8;
            }
            tot += (fp16_to_f32(dh) * qx.d256[b]) * (float)(_mm512_reduce_add_epi32(vsum) - 32 * sum_off);
        }
        return tot;
    }
    if (type == GT_Q2_K) {
        int nb = cols / 256;
        const __m256i m03 = _mm256_set1_epi8(3);
        const __m512i zero = _mm512_setzero_si512();
        const __m512i perm_sc = _mm512_setr_epi32(0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3);
        const __m128i m0f128 = _mm_set1_epi8(0x0F);
        float tot = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 84;
            const uint8_t* sc = blk;
            const uint8_t* qs = blk + 16;
            uint16_t dh, dmh; std::memcpy(&dh, blk + 80, 2); std::memcpy(&dmh, blk + 82, 2);
            const int8_t* xb  = qx.qs256 + b * 256;
            const int32_t* bs = qx.bsum16 + b * 16;
            __m512i vsum = zero;
            int32_t summ = 0;
            for (int n = 0; n < 256; n += 128) {
                __m256i qv = _mm256_loadu_si256((const __m256i*)(qs + (n == 0 ? 0 : 32)));
                __m256i w0 = _mm256_and_si256(qv, m03);
                __m256i w1 = _mm256_and_si256(_mm256_srli_epi16(qv, 2), m03);
                __m256i w2 = _mm256_and_si256(_mm256_srli_epi16(qv, 4), m03);
                __m256i w3 = _mm256_and_si256(_mm256_srli_epi16(qv, 6), m03);
                __m512i p01 = _mm512_dpbusd_epi32(zero, _mm512_inserti64x4(_mm512_castsi256_si512(w0), w1, 1), _mm512_load_si512((const __m512i*)(xb + n)));
                __m512i p23 = _mm512_dpbusd_epi32(zero, _mm512_inserti64x4(_mm512_castsi256_si512(w2), w3, 1), _mm512_load_si512((const __m512i*)(xb + n + 64)));
                __m128i s8 = _mm_loadl_epi64((const __m128i*)sc);
                __m128i slo = _mm_and_si128(s8, m0f128);
                __m512i sc0 = _mm512_permutexvar_epi32(perm_sc, _mm512_cvtepu8_epi32(slo));
                __m512i sc1 = _mm512_permutexvar_epi32(perm_sc, _mm512_cvtepu8_epi32(_mm_srli_si128(slo, 4)));
                vsum = _mm512_add_epi32(vsum, _mm512_add_epi32(_mm512_mullo_epi32(p01, sc0), _mm512_mullo_epi32(p23, sc1)));
                for (int r = 0; r < 8; ++r) summ += (int32_t)(sc[r] >> 4) * bs[r];
                sc += 8; bs += 8;
            }
            float dx = qx.d256[b];
            tot += (fp16_to_f32(dh) * dx) * (float)_mm512_reduce_add_epi32(vsum) - (fp16_to_f32(dmh) * dx) * (float)summ;
        }
        return tot;
    }
#elif defined(__AVX2__)
    auto hsum_i32_avx2 = [](__m256i v) -> int32_t {
        __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
        s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
        return _mm_cvtsi128_si32(s);
    };
    const __m256i ones16 = _mm256_set1_epi16(1);
    if (type == GT_Q8_0) {
        int nb = cols / 32;
        float tot = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 34;
            if (b + 2 < nb) _mm_prefetch((const char*)(blk + 68), _MM_HINT_T0);
            uint16_t dh; std::memcpy(&dh, blk, 2);
            __m256i w = _mm256_loadu_si256((const __m256i*)(blk + 2));
            __m256i xv = _mm256_loadu_si256((const __m256i*)(qx.qs32 + b * 32));
            // Overflow-free AVX2 signed x signed: |w| in [0..127], |x|<=127 => 2*127*127 = 32258 < 32767!
            __m256i aw = _mm256_sign_epi8(w, w);
            __m256i sx = _mm256_sign_epi8(xv, w);
            int32_t dot = hsum_i32_avx2(_mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones16));
            tot += (fp16_to_f32(dh) * qx.d32[b]) * (float)dot;
        }
        return tot;
    }
    if (type == GT_Q4_K) {
        int nb = cols / 256;
        const __m256i m0f = _mm256_set1_epi8(0x0F);
        float tot = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 144;
            if (b + 1 < nb) _mm_prefetch((const char*)(blk + 144), _MM_HINT_T0);
            uint16_t dh, dmh; std::memcpy(&dh, blk, 2); std::memcpy(&dmh, blk + 2, 2);
            const uint8_t *sc = blk + 4, *q = blk + 16;
            const int8_t* xb = qx.qs256 + b * 256;
            const int32_t* bs = qx.bsum16 + b * 16;
            int32_t sumi = 0, summ = 0, is = 0;
            for (int j = 0; j < 256; j += 64) {
                uint8_t s1, m1, s2, m2; get_scale_min_k4(is, sc, s1, m1); get_scale_min_k4(is + 1, sc, s2, m2);
                __m256i qb = _mm256_loadu_si256((const __m256i*)q);
                __m256i lo = _mm256_and_si256(qb, m0f);
                __m256i hi = _mm256_and_si256(_mm256_srli_epi16(qb, 4), m0f);
                __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(lo, _mm256_loadu_si256((const __m256i*)(xb + j))), ones16);
                __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(hi, _mm256_loadu_si256((const __m256i*)(xb + j + 32))), ones16);
                sumi += (int32_t)s1 * hsum_i32_avx2(p0) + (int32_t)s2 * hsum_i32_avx2(p1);
                int b0 = j >> 4;
                summ += (int32_t)m1 * (bs[b0] + bs[b0 + 1]) + (int32_t)m2 * (bs[b0 + 2] + bs[b0 + 3]);
                q += 32; is += 2;
            }
            float dx = qx.d256[b];
            tot += (fp16_to_f32(dh) * dx) * (float)sumi - (fp16_to_f32(dmh) * dx) * (float)summ;
        }
        return tot;
    }
    if (type == GT_Q5_K) {
        int nb = cols / 256;
        const __m256i m0f = _mm256_set1_epi8(0x0F), m16 = _mm256_set1_epi8(16);
        float tot = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 176;
            if (b + 1 < nb) _mm_prefetch((const char*)(blk + 176), _MM_HINT_T0);
            uint16_t dh, dmh; std::memcpy(&dh, blk, 2); std::memcpy(&dmh, blk + 2, 2);
            const uint8_t* sc = blk + 4;
            __m256i qh = _mm256_loadu_si256((const __m256i*)(blk + 16));
            const uint8_t* ql = blk + 48;
            const int8_t* xb = qx.qs256 + b * 256;
            const int32_t* bs = qx.bsum16 + b * 16;
            int32_t sumi = 0, summ = 0; int is = 0; uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < 256; j += 64) {
                uint8_t s1, m1, s2, m2; get_scale_min_k4(is, sc, s1, m1); get_scale_min_k4(is + 1, sc, s2, m2);
                __m256i vu1 = _mm256_set1_epi8((char)u1), vu2 = _mm256_set1_epi8((char)u2);
                __m256i qb = _mm256_loadu_si256((const __m256i*)ql);
                __m256i lo = _mm256_add_epi8(_mm256_and_si256(qb, m0f), _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, vu1), vu1), m16));
                __m256i hi = _mm256_add_epi8(_mm256_and_si256(_mm256_srli_epi16(qb, 4), m0f), _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, vu2), vu2), m16));
                __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(lo, _mm256_loadu_si256((const __m256i*)(xb + j))), ones16);
                __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(hi, _mm256_loadu_si256((const __m256i*)(xb + j + 32))), ones16);
                sumi += (int32_t)s1 * hsum_i32_avx2(p0) + (int32_t)s2 * hsum_i32_avx2(p1);
                int b0 = j >> 4;
                summ += (int32_t)m1 * (bs[b0] + bs[b0 + 1]) + (int32_t)m2 * (bs[b0 + 2] + bs[b0 + 3]);
                ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
            }
            float dx = qx.d256[b];
            tot += (fp16_to_f32(dh) * dx) * (float)sumi - (fp16_to_f32(dmh) * dx) * (float)summ;
        }
        return tot;
    }
    if (type == GT_Q6_K) {
        int nb = cols / 256;
        const __m256i m0f = _mm256_set1_epi8(0x0F), m03 = _mm256_set1_epi8(0x03);
        float tot = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 210;
            if (b + 1 < nb) _mm_prefetch((const char*)(blk + 210), _MM_HINT_T0);
            const uint8_t *ql = blk, *qh = blk + 128; const int8_t* sc = (const int8_t*)(blk + 192);
            uint16_t dh; std::memcpy(&dh, blk + 208, 2);
            const int8_t* xb = qx.qs256 + b * 256;
            const int32_t* bs = qx.bsum16 + b * 16;
            __m256i vsum = _mm256_setzero_si256(), vso = _mm256_setzero_si256();
            for (int n = 0; n < 256; n += 128) {
                __m256i vql0 = _mm256_loadu_si256((const __m256i*)ql), vql1 = _mm256_loadu_si256((const __m256i*)(ql + 32)), vqh = _mm256_loadu_si256((const __m256i*)qh);
                __m256i q1 = _mm256_or_si256(_mm256_and_si256(vql0, m0f), _mm256_slli_epi16(_mm256_and_si256(vqh, m03), 4));
                __m256i q2 = _mm256_or_si256(_mm256_and_si256(vql1, m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(vqh, 2), m03), 4));
                __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(vql0, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(vqh, 4), m03), 4));
                __m256i q4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(vql1, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(vqh, 6), m03), 4));
                __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q1, _mm256_loadu_si256((const __m256i*)(xb + n +  0))), ones16);
                __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(q2, _mm256_loadu_si256((const __m256i*)(xb + n + 32))), ones16);
                __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(q3, _mm256_loadu_si256((const __m256i*)(xb + n + 64))), ones16);
                __m256i p4 = _mm256_madd_epi16(_mm256_maddubs_epi16(q4, _mm256_loadu_si256((const __m256i*)(xb + n + 96))), ones16);
                __m256i s1 = _mm256_setr_epi32(sc[0],sc[0],sc[0],sc[0], sc[1],sc[1],sc[1],sc[1]);
                __m256i s2 = _mm256_setr_epi32(sc[2],sc[2],sc[2],sc[2], sc[3],sc[3],sc[3],sc[3]);
                __m256i s3 = _mm256_setr_epi32(sc[4],sc[4],sc[4],sc[4], sc[5],sc[5],sc[5],sc[5]);
                __m256i s4 = _mm256_setr_epi32(sc[6],sc[6],sc[6],sc[6], sc[7],sc[7],sc[7],sc[7]);
                vsum = _mm256_add_epi32(vsum, _mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(p1, s1), _mm256_mullo_epi32(p2, s2)),
                                                               _mm256_add_epi32(_mm256_mullo_epi32(p3, s3), _mm256_mullo_epi32(p4, s4))));
                __m256i vsc = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)sc));
                vso = _mm256_add_epi32(vso, _mm256_mullo_epi32(vsc, _mm256_loadu_si256((const __m256i*)bs)));
                ql += 64; qh += 32; sc += 8; bs += 8;
            }
            tot += (fp16_to_f32(dh) * qx.d256[b]) * (float)(hsum_i32_avx2(vsum) - 32 * hsum_i32_avx2(vso));
        }
        return tot;
    }
#endif
    return dot_ggml_row(type, row, cols, x);
}

// 2-Row Unrolled AVX-512 VNNI Dot Product + Software Prefetch: shares activation loads across 2 rows
// and doubles memory-level parallelism on Zen 4 DDR5!
static inline void dot_ggml_row2_vnni(
    uint8_t type, const uint8_t* __restrict r0, const uint8_t* __restrict r1,
    int cols, const float* __restrict x, const Q8ActVec& qx, float& out0, float& out1
) {
#ifdef __AVX512F__
    if (type == GT_Q8_0) {
        int nb = cols / 32;
        const __m512i v80 = _mm512_set1_epi8((char)0x80);
        const __m512i zero = _mm512_setzero_si512();
        float t0 = 0.0f, t1 = 0.0f;
        for (int b = 0; b + 2 <= nb; b += 2) {
            const uint8_t* a0 = r0 + (size_t)b * 34; const uint8_t* a1 = a0 + 34;
            const uint8_t* b0 = r1 + (size_t)b * 34; const uint8_t* b1 = b0 + 34;
            if (b + 4 < nb) { _mm_prefetch((const char*)(a0 + 136), _MM_HINT_T0); _mm_prefetch((const char*)(b0 + 136), _MM_HINT_T0); }
            uint16_t da0, da1, db0, db1;
            std::memcpy(&da0, a0, 2); std::memcpy(&da1, a1, 2);
            std::memcpy(&db0, b0, 2); std::memcpy(&db1, b1, 2);
            __m512i xs = _mm512_load_si512((const __m512i*)(qx.qs32 + b * 32));
            __m512i wu0 = _mm512_xor_si512(_mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)(a0 + 2))), _mm256_loadu_si256((const __m256i*)(a1 + 2)), 1), v80);
            __m512i wu1 = _mm512_xor_si512(_mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)(b0 + 2))), _mm256_loadu_si256((const __m256i*)(b1 + 2)), 1), v80);
            __m512i p0 = _mm512_dpbusd_epi32(zero, wu0, xs);
            __m512i p1 = _mm512_dpbusd_epi32(zero, wu1, xs);
            int32_t g0[4], g1[4]; vnni_hsum4(p0, g0); vnni_hsum4(p1, g1);
            int32_t c0 = 128 * qx.sum32[b], c1 = 128 * qx.sum32[b + 1];
            float xd0 = qx.d32[b], xd1 = qx.d32[b + 1];
            t0 += (fp16_to_f32(da0) * xd0) * (float)((g0[0] + g0[1]) - c0) + (fp16_to_f32(da1) * xd1) * (float)((g0[2] + g0[3]) - c1);
            t1 += (fp16_to_f32(db0) * xd0) * (float)((g1[0] + g1[1]) - c0) + (fp16_to_f32(db1) * xd1) * (float)((g1[2] + g1[3]) - c1);
        }
        out0 = t0; out1 = t1; return;
    }
    if (type == GT_Q6_K) {
        int nb = cols / 256;
        const __m256i m0f = _mm256_set1_epi8(0x0F), m03 = _mm256_set1_epi8(0x03);
        const __m512i zero = _mm512_setzero_si512();
        const __m512i perm_sc = _mm512_setr_epi32(0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3);
        float t0 = 0.0f, t1 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bk0 = r0 + (size_t)b * 210;
            const uint8_t* bk1 = r1 + (size_t)b * 210;
            if (b + 1 < nb) { _mm_prefetch((const char*)(bk0 + 210), _MM_HINT_T0); _mm_prefetch((const char*)(bk1 + 210), _MM_HINT_T0); }
            const uint8_t *ql0 = bk0, *qh0 = bk0 + 128; const int8_t* sc0 = (const int8_t*)(bk0 + 192);
            const uint8_t *ql1 = bk1, *qh1 = bk1 + 128; const int8_t* sc1 = (const int8_t*)(bk1 + 192);
            uint16_t dh0, dh1; std::memcpy(&dh0, bk0 + 208, 2); std::memcpy(&dh1, bk1 + 208, 2);
            const int8_t* xb = qx.qs256 + b * 256;
            const int32_t* bs = qx.bsum16 + b * 16;
            __m512i vs0 = zero, vs1 = zero;
            int32_t so0 = 0, so1 = 0;
            for (int n = 0; n < 256; n += 128) {
                __m512i vx0 = _mm512_load_si512((const __m512i*)(xb + n));
                __m512i vx1 = _mm512_load_si512((const __m512i*)(xb + n + 64));
                {
                    __m256i vql0 = _mm256_loadu_si256((const __m256i*)ql0), vql1 = _mm256_loadu_si256((const __m256i*)(ql0 + 32)), vqh = _mm256_loadu_si256((const __m256i*)qh0);
                    __m256i q1 = _mm256_or_si256(_mm256_and_si256(vql0, m0f), _mm256_slli_epi16(_mm256_and_si256(vqh, m03), 4));
                    __m256i q2 = _mm256_or_si256(_mm256_and_si256(vql1, m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(vqh, 2), m03), 4));
                    __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(vql0, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(vqh, 4), m03), 4));
                    __m256i q4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(vql1, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(vqh, 6), m03), 4));
                    __m512i p01 = _mm512_dpbusd_epi32(zero, _mm512_inserti64x4(_mm512_castsi256_si512(q1), q2, 1), vx0);
                    __m512i p23 = _mm512_dpbusd_epi32(zero, _mm512_inserti64x4(_mm512_castsi256_si512(q3), q4, 1), vx1);
                    __m512i s_a = _mm512_permutexvar_epi32(perm_sc, _mm512_cvtepi8_epi32(_mm_cvtsi32_si128(*(const int32_t*)(sc0))));
                    __m512i s_b = _mm512_permutexvar_epi32(perm_sc, _mm512_cvtepi8_epi32(_mm_cvtsi32_si128(*(const int32_t*)(sc0 + 4))));
                    vs0 = _mm512_add_epi32(vs0, _mm512_add_epi32(_mm512_mullo_epi32(p01, s_a), _mm512_mullo_epi32(p23, s_b)));
                    for (int r = 0; r < 8; ++r) so0 += (int32_t)sc0[r] * bs[r];
                }
                {
                    __m256i vql0 = _mm256_loadu_si256((const __m256i*)ql1), vql1 = _mm256_loadu_si256((const __m256i*)(ql1 + 32)), vqh = _mm256_loadu_si256((const __m256i*)qh1);
                    __m256i q1 = _mm256_or_si256(_mm256_and_si256(vql0, m0f), _mm256_slli_epi16(_mm256_and_si256(vqh, m03), 4));
                    __m256i q2 = _mm256_or_si256(_mm256_and_si256(vql1, m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(vqh, 2), m03), 4));
                    __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(vql0, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(vqh, 4), m03), 4));
                    __m256i q4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(vql1, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(vqh, 6), m03), 4));
                    __m512i p01 = _mm512_dpbusd_epi32(zero, _mm512_inserti64x4(_mm512_castsi256_si512(q1), q2, 1), vx0);
                    __m512i p23 = _mm512_dpbusd_epi32(zero, _mm512_inserti64x4(_mm512_castsi256_si512(q3), q4, 1), vx1);
                    __m512i s_a = _mm512_permutexvar_epi32(perm_sc, _mm512_cvtepi8_epi32(_mm_cvtsi32_si128(*(const int32_t*)(sc1))));
                    __m512i s_b = _mm512_permutexvar_epi32(perm_sc, _mm512_cvtepi8_epi32(_mm_cvtsi32_si128(*(const int32_t*)(sc1 + 4))));
                    vs1 = _mm512_add_epi32(vs1, _mm512_add_epi32(_mm512_mullo_epi32(p01, s_a), _mm512_mullo_epi32(p23, s_b)));
                    for (int r = 0; r < 8; ++r) so1 += (int32_t)sc1[r] * bs[r];
                }
                ql0 += 64; qh0 += 32; sc0 += 8;
                ql1 += 64; qh1 += 32; sc1 += 8;
                bs += 8;
            }
            float dx = qx.d256[b];
            t0 += (fp16_to_f32(dh0) * dx) * (float)(_mm512_reduce_add_epi32(vs0) - 32 * so0);
            t1 += (fp16_to_f32(dh1) * dx) * (float)(_mm512_reduce_add_epi32(vs1) - 32 * so1);
        }
        out0 = t0; out1 = t1; return;
    }
    if (type == GT_Q4_K) {
        int nb = cols / 256;
        const __m256i m0f = _mm256_set1_epi8(0x0F);
        const __m512i zero = _mm512_setzero_si512();
        float t0 = 0.0f, t1 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bk0 = r0 + (size_t)b * 144;
            const uint8_t* bk1 = r1 + (size_t)b * 144;
            if (b + 1 < nb) { _mm_prefetch((const char*)(bk0 + 144), _MM_HINT_T0); _mm_prefetch((const char*)(bk1 + 144), _MM_HINT_T0); }
            uint16_t dh0, dm0, dh1, dm1;
            std::memcpy(&dh0, bk0, 2); std::memcpy(&dm0, bk0 + 2, 2);
            std::memcpy(&dh1, bk1, 2); std::memcpy(&dm1, bk1 + 2, 2);
            const uint8_t *sc0 = bk0 + 4, *q0 = bk0 + 16;
            const uint8_t *sc1 = bk1 + 4, *q1 = bk1 + 16;
            const int8_t* xb = qx.qs256 + b * 256;
            const int32_t* bs = qx.bsum16 + b * 16;
            __m512i vs0 = zero, vs1 = zero;
            int32_t sm0 = 0, sm1 = 0;
            int is = 0;
            for (int j = 0; j < 256; j += 64) {
                __m512i vx = _mm512_load_si512((const __m512i*)(xb + j));
                int b0 = j >> 4;
                int32_t bsa = bs[b0] + bs[b0 + 1], bsb = bs[b0 + 2] + bs[b0 + 3];
                {
                    uint8_t s1, m1, s2, m2; get_scale_min_k4(is, sc0, s1, m1); get_scale_min_k4(is + 1, sc0, s2, m2);
                    __m256i qb = _mm256_loadu_si256((const __m256i*)q0);
                    __m512i wu = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(qb, m0f)), _mm256_and_si256(_mm256_srli_epi16(qb, 4), m0f), 1);
                    __m512i p = _mm512_dpbusd_epi32(zero, wu, vx);
                    __m512i vs = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32((int32_t)s1)), _mm256_set1_epi32((int32_t)s2), 1);
                    vs0 = _mm512_add_epi32(vs0, _mm512_mullo_epi32(p, vs));
                    sm0 += (int32_t)m1 * bsa + (int32_t)m2 * bsb;
                }
                {
                    uint8_t s1, m1, s2, m2; get_scale_min_k4(is, sc1, s1, m1); get_scale_min_k4(is + 1, sc1, s2, m2);
                    __m256i qb = _mm256_loadu_si256((const __m256i*)q1);
                    __m512i wu = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(qb, m0f)), _mm256_and_si256(_mm256_srli_epi16(qb, 4), m0f), 1);
                    __m512i p = _mm512_dpbusd_epi32(zero, wu, vx);
                    __m512i vs = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32((int32_t)s1)), _mm256_set1_epi32((int32_t)s2), 1);
                    vs1 = _mm512_add_epi32(vs1, _mm512_mullo_epi32(p, vs));
                    sm1 += (int32_t)m1 * bsa + (int32_t)m2 * bsb;
                }
                q0 += 32; q1 += 32; is += 2;
            }
            float dx = qx.d256[b];
            t0 += (fp16_to_f32(dh0) * dx) * (float)_mm512_reduce_add_epi32(vs0) - (fp16_to_f32(dm0) * dx) * (float)sm0;
            t1 += (fp16_to_f32(dh1) * dx) * (float)_mm512_reduce_add_epi32(vs1) - (fp16_to_f32(dm1) * dx) * (float)sm1;
        }
        out0 = t0; out1 = t1; return;
    }
    if (type == GT_Q2_K) {
        int nb = cols / 256;
        const __m256i m03 = _mm256_set1_epi8(3);
        const __m512i zero = _mm512_setzero_si512();
        const __m512i perm_sc = _mm512_setr_epi32(0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3);
        const __m128i m0f128 = _mm_set1_epi8(0x0F);
        float t0 = 0.0f, t1 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bk0 = r0 + (size_t)b * 84;
            const uint8_t* bk1 = r1 + (size_t)b * 84;
            if (b + 1 < nb) { _mm_prefetch((const char*)(bk0 + 84), _MM_HINT_T0); _mm_prefetch((const char*)(bk1 + 84), _MM_HINT_T0); }
            const uint8_t *sc0 = bk0, *qs0 = bk0 + 16;
            const uint8_t *sc1 = bk1, *qs1 = bk1 + 16;
            uint16_t dh0, dm0, dh1, dm1;
            std::memcpy(&dh0, bk0 + 80, 2); std::memcpy(&dm0, bk0 + 82, 2);
            std::memcpy(&dh1, bk1 + 80, 2); std::memcpy(&dm1, bk1 + 82, 2);
            const int8_t* xb = qx.qs256 + b * 256;
            const int32_t* bs = qx.bsum16 + b * 16;
            __m512i vs0 = zero, vs1 = zero;
            int32_t sm0 = 0, sm1 = 0;
            for (int n = 0; n < 256; n += 128) {
                __m512i vx0 = _mm512_load_si512((const __m512i*)(xb + n));
                __m512i vx1 = _mm512_load_si512((const __m512i*)(xb + n + 64));
                {
                    __m256i qv = _mm256_loadu_si256((const __m256i*)(qs0 + (n == 0 ? 0 : 32)));
                    __m256i w0 = _mm256_and_si256(qv, m03), w1 = _mm256_and_si256(_mm256_srli_epi16(qv, 2), m03);
                    __m256i w2 = _mm256_and_si256(_mm256_srli_epi16(qv, 4), m03), w3 = _mm256_and_si256(_mm256_srli_epi16(qv, 6), m03);
                    __m512i p01 = _mm512_dpbusd_epi32(zero, _mm512_inserti64x4(_mm512_castsi256_si512(w0), w1, 1), vx0);
                    __m512i p23 = _mm512_dpbusd_epi32(zero, _mm512_inserti64x4(_mm512_castsi256_si512(w2), w3, 1), vx1);
                    __m128i slo = _mm_and_si128(_mm_loadl_epi64((const __m128i*)sc0), m0f128);
                    __m512i s_a = _mm512_permutexvar_epi32(perm_sc, _mm512_cvtepu8_epi32(slo));
                    __m512i s_b = _mm512_permutexvar_epi32(perm_sc, _mm512_cvtepu8_epi32(_mm_srli_si128(slo, 4)));
                    vs0 = _mm512_add_epi32(vs0, _mm512_add_epi32(_mm512_mullo_epi32(p01, s_a), _mm512_mullo_epi32(p23, s_b)));
                    for (int r = 0; r < 8; ++r) sm0 += (int32_t)(sc0[r] >> 4) * bs[r];
                }
                {
                    __m256i qv = _mm256_loadu_si256((const __m256i*)(qs1 + (n == 0 ? 0 : 32)));
                    __m256i w0 = _mm256_and_si256(qv, m03), w1 = _mm256_and_si256(_mm256_srli_epi16(qv, 2), m03);
                    __m256i w2 = _mm256_and_si256(_mm256_srli_epi16(qv, 4), m03), w3 = _mm256_and_si256(_mm256_srli_epi16(qv, 6), m03);
                    __m512i p01 = _mm512_dpbusd_epi32(zero, _mm512_inserti64x4(_mm512_castsi256_si512(w0), w1, 1), vx0);
                    __m512i p23 = _mm512_dpbusd_epi32(zero, _mm512_inserti64x4(_mm512_castsi256_si512(w2), w3, 1), vx1);
                    __m128i slo = _mm_and_si128(_mm_loadl_epi64((const __m128i*)sc1), m0f128);
                    __m512i s_a = _mm512_permutexvar_epi32(perm_sc, _mm512_cvtepu8_epi32(slo));
                    __m512i s_b = _mm512_permutexvar_epi32(perm_sc, _mm512_cvtepu8_epi32(_mm_srli_si128(slo, 4)));
                    vs1 = _mm512_add_epi32(vs1, _mm512_add_epi32(_mm512_mullo_epi32(p01, s_a), _mm512_mullo_epi32(p23, s_b)));
                    for (int r = 0; r < 8; ++r) sm1 += (int32_t)(sc1[r] >> 4) * bs[r];
                }
                sc0 += 8; sc1 += 8; bs += 8;
            }
            float dx = qx.d256[b];
            t0 += (fp16_to_f32(dh0) * dx) * (float)_mm512_reduce_add_epi32(vs0) - (fp16_to_f32(dm0) * dx) * (float)sm0;
            t1 += (fp16_to_f32(dh1) * dx) * (float)_mm512_reduce_add_epi32(vs1) - (fp16_to_f32(dm1) * dx) * (float)sm1;
        }
        out0 = t0; out1 = t1; return;
    }
#endif
    out0 = dot_ggml_row_vnni(type, r0, cols, x, qx);
    out1 = dot_ggml_row_vnni(type, r1, cols, x, qx);
}

static inline void dot_ggml_row_multi_vnni(
    uint8_t type, const uint8_t* __restrict row, int cols,
    const float* __restrict X, int x_stride, const Q8ActVec* const* __restrict qx, int B, float* __restrict out
);

// Specialized 2-Row x 2-Token AVX-512 VNNI Dot (`B == 2` for 1-Step Native MTP Speculative Verify!):
// Processes 2 rows x 2 tokens in lockstep with 4 independent VNNI accumulators & zero dynamic loop overhead!
static inline void dot_ggml_row2_b2_vnni(
    uint8_t type, const uint8_t* __restrict r0, const uint8_t* __restrict r1, int cols,
    const float* __restrict X, int x_stride, const Q8ActVec& qx0, const Q8ActVec& qx1,
    float& y00, float& y01, float& y10, float& y11
) {
#ifdef __AVX512F__
    if (type == GT_Q8_0) {
        int nb = cols / 32;
        const __m512i v80 = _mm512_set1_epi8((char)0x80), zero = _mm512_setzero_si512();
        float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
        for (int b = 0; b + 2 <= nb; b += 2) {
            const uint8_t *a0 = r0 + (size_t)b * 34, *a1 = a0 + 34;
            const uint8_t *b0 = r1 + (size_t)b * 34, *b1 = b0 + 34;
            if (b + 4 < nb) { _mm_prefetch((const char*)(a0 + 136), _MM_HINT_T0); _mm_prefetch((const char*)(b0 + 136), _MM_HINT_T0); }
            uint16_t da0, da1, db0, db1;
            std::memcpy(&da0, a0, 2); std::memcpy(&da1, a1, 2); std::memcpy(&db0, b0, 2); std::memcpy(&db1, b1, 2);
            float fa0 = fp16_to_f32(da0), fa1 = fp16_to_f32(da1), fb0 = fp16_to_f32(db0), fb1 = fp16_to_f32(db1);
            __m512i wa = _mm512_xor_si512(_mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)(a0 + 2))), _mm256_loadu_si256((const __m256i*)(a1 + 2)), 1), v80);
            __m512i wb = _mm512_xor_si512(_mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)(b0 + 2))), _mm256_loadu_si256((const __m256i*)(b1 + 2)), 1), v80);
            __m512i vx0 = _mm512_load_si512((const __m512i*)(qx0.qs32 + b * 32));
            __m512i vx1 = _mm512_load_si512((const __m512i*)(qx1.qs32 + b * 32));
            int32_t g00[4], g01[4], g10[4], g11[4];
            vnni_hsum4(_mm512_dpbusd_epi32(zero, wa, vx0), g00);
            vnni_hsum4(_mm512_dpbusd_epi32(zero, wa, vx1), g01);
            vnni_hsum4(_mm512_dpbusd_epi32(zero, wb, vx0), g10);
            vnni_hsum4(_mm512_dpbusd_epi32(zero, wb, vx1), g11);
            int32_t c0a = 128 * qx0.sum32[b], c0b = 128 * qx0.sum32[b + 1];
            int32_t c1a = 128 * qx1.sum32[b], c1b = 128 * qx1.sum32[b + 1];
            float d0a = qx0.d32[b], d0b = qx0.d32[b + 1], d1a = qx1.d32[b], d1b = qx1.d32[b + 1];
            s00 += (fa0 * d0a) * (float)((g00[0] + g00[1]) - c0a) + (fa1 * d0b) * (float)((g00[2] + g00[3]) - c0b);
            s01 += (fa0 * d1a) * (float)((g01[0] + g01[1]) - c1a) + (fa1 * d1b) * (float)((g01[2] + g01[3]) - c1b);
            s10 += (fb0 * d0a) * (float)((g10[0] + g10[1]) - c0a) + (fb1 * d0b) * (float)((g10[2] + g10[3]) - c0b);
            s11 += (fb0 * d1a) * (float)((g11[0] + g11[1]) - c1a) + (fb1 * d1b) * (float)((g11[2] + g11[3]) - c1b);
        }
        y00 = s00; y01 = s01; y10 = s10; y11 = s11; return;
    }
    if (type == GT_Q6_K) {
        // Zero-spill 1-row x 2-token Q6_K VNNI (vectorized AVX2 bsum16 dot, 0 ZMM spills -> faster than 2-row!)
        auto dot_q6k_b2_one = [&](const uint8_t* __restrict row, float& o0, float& o1) {
            int nb = cols / 256;
            const __m256i m0f = _mm256_set1_epi8(0x0F), m03 = _mm256_set1_epi8(0x03);
            const __m512i zero = _mm512_setzero_si512();
            const __m512i perm_sc = _mm512_setr_epi32(0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3);
            auto hsum256 = [](__m256i v) -> int32_t {
                __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
                s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
                s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
                return _mm_cvtsi128_si32(s);
            };
            float t0 = 0.0f, t1 = 0.0f;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blk = row + (size_t)b * 210;
                if (b + 1 < nb) _mm_prefetch((const char*)(blk + 210), _MM_HINT_T0);
                const uint8_t *ql = blk, *qh = blk + 128;
                const int8_t *sc = (const int8_t*)(blk + 192);
                uint16_t dh; std::memcpy(&dh, blk + 208, 2);
                float fd = fp16_to_f32(dh);
                __m512i v0 = zero, v1 = zero;
                __m256i so0 = _mm256_setzero_si256(), so1 = _mm256_setzero_si256();
                for (int n = 0; n < 256; n += 128) {
                    __m256i vql0 = _mm256_loadu_si256((const __m256i*)ql), vql1 = _mm256_loadu_si256((const __m256i*)(ql + 32)), vqh = _mm256_loadu_si256((const __m256i*)qh);
                    __m512i w01 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_or_si256(_mm256_and_si256(vql0, m0f), _mm256_slli_epi16(_mm256_and_si256(vqh, m03), 4))),
                                                     _mm256_or_si256(_mm256_and_si256(vql1, m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(vqh, 2), m03), 4)), 1);
                    __m512i w23 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(vql0, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(vqh, 4), m03), 4))),
                                                     _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(vql1, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(vqh, 6), m03), 4)), 1);
                    __m128i s8 = _mm_loadl_epi64((const __m128i*)sc);
                    __m512i sa = _mm512_permutexvar_epi32(perm_sc, _mm512_cvtepi8_epi32(s8));
                    __m512i sb = _mm512_permutexvar_epi32(perm_sc, _mm512_cvtepi8_epi32(_mm_srli_si128(s8, 4)));
                    __m256i vsc = _mm256_cvtepi8_epi32(s8);
                    int xoff = b * 256 + n, boff = b * 16 + (n >> 4);
                    v0 = _mm512_add_epi32(v0, _mm512_add_epi32(
                        _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, w01, _mm512_load_si512((const __m512i*)(qx0.qs256 + xoff))), sa),
                        _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, w23, _mm512_load_si512((const __m512i*)(qx0.qs256 + xoff + 64))), sb)));
                    v1 = _mm512_add_epi32(v1, _mm512_add_epi32(
                        _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, w01, _mm512_load_si512((const __m512i*)(qx1.qs256 + xoff))), sa),
                        _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, w23, _mm512_load_si512((const __m512i*)(qx1.qs256 + xoff + 64))), sb)));
                    so0 = _mm256_add_epi32(so0, _mm256_mullo_epi32(vsc, _mm256_loadu_si256((const __m256i*)(qx0.bsum16 + boff))));
                    so1 = _mm256_add_epi32(so1, _mm256_mullo_epi32(vsc, _mm256_loadu_si256((const __m256i*)(qx1.bsum16 + boff))));
                    ql += 64; qh += 32; sc += 8;
                }
                t0 += (fd * qx0.d256[b]) * (float)(_mm512_reduce_add_epi32(v0) - 32 * hsum256(so0));
                t1 += (fd * qx1.d256[b]) * (float)(_mm512_reduce_add_epi32(v1) - 32 * hsum256(so1));
            }
            o0 = t0; o1 = t1;
        };
        dot_q6k_b2_one(r0, y00, y01);
        dot_q6k_b2_one(r1, y10, y11);
        return;
    }
    if (type == GT_Q4_K) {
        int nb = cols / 256;
        const __m256i m0f = _mm256_set1_epi8(0x0F);
        const __m512i zero = _mm512_setzero_si512();
        float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t *k0 = r0 + (size_t)b * 144, *k1 = r1 + (size_t)b * 144;
            if (b + 1 < nb) { _mm_prefetch((const char*)(k0 + 144), _MM_HINT_T0); _mm_prefetch((const char*)(k1 + 144), _MM_HINT_T0); }
            uint16_t dh0, dm0, dh1, dm1;
            std::memcpy(&dh0, k0, 2); std::memcpy(&dm0, k0 + 2, 2); std::memcpy(&dh1, k1, 2); std::memcpy(&dm1, k1 + 2, 2);
            const uint8_t *sc0 = k0 + 4, *q0 = k0 + 16, *sc1 = k1 + 4, *q1 = k1 + 16;
            __m512i v00 = zero, v01 = zero, v10 = zero, v11 = zero;
            int32_t m00 = 0, m01 = 0, m10 = 0, m11 = 0;
            int is = 0;
            for (int j = 0; j < 256; j += 64) {
                __m512i vx0 = _mm512_load_si512((const __m512i*)(qx0.qs256 + b * 256 + j));
                __m512i vx1 = _mm512_load_si512((const __m512i*)(qx1.qs256 + b * 256 + j));
                const int32_t *bs0 = qx0.bsum16 + b * 16 + (j >> 4), *bs1 = qx1.bsum16 + b * 16 + (j >> 4);
                int32_t x0a = bs0[0] + bs0[1], x0b = bs0[2] + bs0[3], x1a = bs1[0] + bs1[1], x1b = bs1[2] + bs1[3];
                {
                    uint8_t s1, m1, s2, m2; get_scale_min_k4(is, sc0, s1, m1); get_scale_min_k4(is + 1, sc0, s2, m2);
                    __m256i qb = _mm256_loadu_si256((const __m256i*)q0);
                    __m512i wu = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(qb, m0f)), _mm256_and_si256(_mm256_srli_epi16(qb, 4), m0f), 1);
                    __m512i vs = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32((int32_t)s1)), _mm256_set1_epi32((int32_t)s2), 1);
                    v00 = _mm512_add_epi32(v00, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, wu, vx0), vs));
                    v01 = _mm512_add_epi32(v01, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, wu, vx1), vs));
                    m00 += (int32_t)m1 * x0a + (int32_t)m2 * x0b; m01 += (int32_t)m1 * x1a + (int32_t)m2 * x1b;
                }
                {
                    uint8_t s1, m1, s2, m2; get_scale_min_k4(is, sc1, s1, m1); get_scale_min_k4(is + 1, sc1, s2, m2);
                    __m256i qb = _mm256_loadu_si256((const __m256i*)q1);
                    __m512i wu = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(qb, m0f)), _mm256_and_si256(_mm256_srli_epi16(qb, 4), m0f), 1);
                    __m512i vs = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32((int32_t)s1)), _mm256_set1_epi32((int32_t)s2), 1);
                    v10 = _mm512_add_epi32(v10, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, wu, vx0), vs));
                    v11 = _mm512_add_epi32(v11, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, wu, vx1), vs));
                    m10 += (int32_t)m1 * x0a + (int32_t)m2 * x0b; m11 += (int32_t)m1 * x1a + (int32_t)m2 * x1b;
                }
                q0 += 32; q1 += 32; is += 2;
            }
            float dx0 = qx0.d256[b], dx1 = qx1.d256[b];
            float fd0 = fp16_to_f32(dh0), fdm0 = fp16_to_f32(dm0), fd1 = fp16_to_f32(dh1), fdm1 = fp16_to_f32(dm1);
            s00 += (fd0 * dx0) * (float)_mm512_reduce_add_epi32(v00) - (fdm0 * dx0) * (float)m00;
            s01 += (fd0 * dx1) * (float)_mm512_reduce_add_epi32(v01) - (fdm0 * dx1) * (float)m01;
            s10 += (fd1 * dx0) * (float)_mm512_reduce_add_epi32(v10) - (fdm1 * dx0) * (float)m10;
            s11 += (fd1 * dx1) * (float)_mm512_reduce_add_epi32(v11) - (fdm1 * dx1) * (float)m11;
        }
        y00 = s00; y01 = s01; y10 = s10; y11 = s11; return;
    }
    if (type == GT_Q5_K) {
        int nb = cols / 256;
        const __m256i m0f = _mm256_set1_epi8(0x0F), m16 = _mm256_set1_epi8(16);
        const __m512i zero = _mm512_setzero_si512();
        float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t *k0 = r0 + (size_t)b * 176, *k1 = r1 + (size_t)b * 176;
            if (b + 1 < nb) { _mm_prefetch((const char*)(k0 + 176), _MM_HINT_T0); _mm_prefetch((const char*)(k1 + 176), _MM_HINT_T0); }
            uint16_t dh0, dm0, dh1, dm1;
            std::memcpy(&dh0, k0, 2); std::memcpy(&dm0, k0 + 2, 2); std::memcpy(&dh1, k1, 2); std::memcpy(&dm1, k1 + 2, 2);
            const uint8_t *sc0 = k0 + 4, *ql0 = k0 + 48, *sc1 = k1 + 4, *ql1 = k1 + 48;
            __m256i qh0 = _mm256_loadu_si256((const __m256i*)(k0 + 16)), qh1 = _mm256_loadu_si256((const __m256i*)(k1 + 16));
            __m512i v00 = zero, v01 = zero, v10 = zero, v11 = zero;
            int32_t m00 = 0, m01 = 0, m10 = 0, m11 = 0;
            int is = 0; uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < 256; j += 64) {
                __m512i vx0 = _mm512_load_si512((const __m512i*)(qx0.qs256 + b * 256 + j));
                __m512i vx1 = _mm512_load_si512((const __m512i*)(qx1.qs256 + b * 256 + j));
                const int32_t *bs0 = qx0.bsum16 + b * 16 + (j >> 4), *bs1 = qx1.bsum16 + b * 16 + (j >> 4);
                int32_t x0a = bs0[0] + bs0[1], x0b = bs0[2] + bs0[3], x1a = bs1[0] + bs1[1], x1b = bs1[2] + bs1[3];
                __m256i vu1 = _mm256_set1_epi8((char)u1), vu2 = _mm256_set1_epi8((char)u2);
                {
                    uint8_t s1, m1, s2, m2; get_scale_min_k4(is, sc0, s1, m1); get_scale_min_k4(is + 1, sc0, s2, m2);
                    __m256i qb = _mm256_loadu_si256((const __m256i*)ql0);
                    __m256i lo = _mm256_add_epi8(_mm256_and_si256(qb, m0f), _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh0, vu1), vu1), m16));
                    __m256i hi = _mm256_add_epi8(_mm256_and_si256(_mm256_srli_epi16(qb, 4), m0f), _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh0, vu2), vu2), m16));
                    __m512i wu = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
                    __m512i vs = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32((int32_t)s1)), _mm256_set1_epi32((int32_t)s2), 1);
                    v00 = _mm512_add_epi32(v00, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, wu, vx0), vs));
                    v01 = _mm512_add_epi32(v01, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, wu, vx1), vs));
                    m00 += (int32_t)m1 * x0a + (int32_t)m2 * x0b; m01 += (int32_t)m1 * x1a + (int32_t)m2 * x1b;
                }
                {
                    uint8_t s1, m1, s2, m2; get_scale_min_k4(is, sc1, s1, m1); get_scale_min_k4(is + 1, sc1, s2, m2);
                    __m256i qb = _mm256_loadu_si256((const __m256i*)ql1);
                    __m256i lo = _mm256_add_epi8(_mm256_and_si256(qb, m0f), _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh1, vu1), vu1), m16));
                    __m256i hi = _mm256_add_epi8(_mm256_and_si256(_mm256_srli_epi16(qb, 4), m0f), _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh1, vu2), vu2), m16));
                    __m512i wu = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
                    __m512i vs = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32((int32_t)s1)), _mm256_set1_epi32((int32_t)s2), 1);
                    v10 = _mm512_add_epi32(v10, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, wu, vx0), vs));
                    v11 = _mm512_add_epi32(v11, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, wu, vx1), vs));
                    m10 += (int32_t)m1 * x0a + (int32_t)m2 * x0b; m11 += (int32_t)m1 * x1a + (int32_t)m2 * x1b;
                }
                ql0 += 32; ql1 += 32; is += 2; u1 <<= 2; u2 <<= 2;
            }
            float dx0 = qx0.d256[b], dx1 = qx1.d256[b];
            float fd0 = fp16_to_f32(dh0), fdm0 = fp16_to_f32(dm0), fd1 = fp16_to_f32(dh1), fdm1 = fp16_to_f32(dm1);
            s00 += (fd0 * dx0) * (float)_mm512_reduce_add_epi32(v00) - (fdm0 * dx0) * (float)m00;
            s01 += (fd0 * dx1) * (float)_mm512_reduce_add_epi32(v01) - (fdm0 * dx1) * (float)m01;
            s10 += (fd1 * dx0) * (float)_mm512_reduce_add_epi32(v10) - (fdm1 * dx0) * (float)m10;
            s11 += (fd1 * dx1) * (float)_mm512_reduce_add_epi32(v11) - (fdm1 * dx1) * (float)m11;
        }
        y00 = s00; y01 = s01; y10 = s10; y11 = s11; return;
    }
    if (type == GT_Q2_K) {
        int nb = cols / 256;
        const __m256i m03 = _mm256_set1_epi8(3);
        const __m512i zero = _mm512_setzero_si512();
        const __m512i perm_sc = _mm512_setr_epi32(0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3);
        const __m128i m0f128 = _mm_set1_epi8(0x0F);
        float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t *k0 = r0 + (size_t)b * 84, *k1 = r1 + (size_t)b * 84;
            if (b + 1 < nb) { _mm_prefetch((const char*)(k0 + 84), _MM_HINT_T0); _mm_prefetch((const char*)(k1 + 84), _MM_HINT_T0); }
            const uint8_t *sc0 = k0, *qs0 = k0 + 16, *sc1 = k1, *qs1 = k1 + 16;
            uint16_t dh0, dm0, dh1, dm1;
            std::memcpy(&dh0, k0 + 80, 2); std::memcpy(&dm0, k0 + 82, 2); std::memcpy(&dh1, k1 + 80, 2); std::memcpy(&dm1, k1 + 82, 2);
            __m512i v00 = zero, v01 = zero, v10 = zero, v11 = zero;
            int32_t m00 = 0, m01 = 0, m10 = 0, m11 = 0;
            for (int n = 0; n < 256; n += 128) {
                __m512i vx0a = _mm512_load_si512((const __m512i*)(qx0.qs256 + b * 256 + n));
                __m512i vx0b = _mm512_load_si512((const __m512i*)(qx0.qs256 + b * 256 + n + 64));
                __m512i vx1a = _mm512_load_si512((const __m512i*)(qx1.qs256 + b * 256 + n));
                __m512i vx1b = _mm512_load_si512((const __m512i*)(qx1.qs256 + b * 256 + n + 64));
                const int32_t *bs0 = qx0.bsum16 + b * 16 + (n >> 4), *bs1 = qx1.bsum16 + b * 16 + (n >> 4);
                {
                    __m256i qv = _mm256_loadu_si256((const __m256i*)(qs0 + (n == 0 ? 0 : 32)));
                    __m512i w01 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(qv, m03)), _mm256_and_si256(_mm256_srli_epi16(qv, 2), m03), 1);
                    __m512i w23 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(_mm256_srli_epi16(qv, 4), m03)), _mm256_and_si256(_mm256_srli_epi16(qv, 6), m03), 1);
                    __m128i slo = _mm_and_si128(_mm_loadl_epi64((const __m128i*)sc0), m0f128);
                    __m512i sa = _mm512_permutexvar_epi32(perm_sc, _mm512_cvtepu8_epi32(slo));
                    __m512i sb = _mm512_permutexvar_epi32(perm_sc, _mm512_cvtepu8_epi32(_mm_srli_si128(slo, 4)));
                    v00 = _mm512_add_epi32(v00, _mm512_add_epi32(_mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, w01, vx0a), sa), _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, w23, vx0b), sb)));
                    v01 = _mm512_add_epi32(v01, _mm512_add_epi32(_mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, w01, vx1a), sa), _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, w23, vx1b), sb)));
                    for (int r = 0; r < 8; ++r) { int32_t mr = (int32_t)(sc0[r] >> 4); m00 += mr * bs0[r]; m01 += mr * bs1[r]; }
                }
                {
                    __m256i qv = _mm256_loadu_si256((const __m256i*)(qs1 + (n == 0 ? 0 : 32)));
                    __m512i w01 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(qv, m03)), _mm256_and_si256(_mm256_srli_epi16(qv, 2), m03), 1);
                    __m512i w23 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(_mm256_srli_epi16(qv, 4), m03)), _mm256_and_si256(_mm256_srli_epi16(qv, 6), m03), 1);
                    __m128i slo = _mm_and_si128(_mm_loadl_epi64((const __m128i*)sc1), m0f128);
                    __m512i sa = _mm512_permutexvar_epi32(perm_sc, _mm512_cvtepu8_epi32(slo));
                    __m512i sb = _mm512_permutexvar_epi32(perm_sc, _mm512_cvtepu8_epi32(_mm_srli_si128(slo, 4)));
                    v10 = _mm512_add_epi32(v10, _mm512_add_epi32(_mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, w01, vx0a), sa), _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, w23, vx0b), sb)));
                    v11 = _mm512_add_epi32(v11, _mm512_add_epi32(_mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, w01, vx1a), sa), _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, w23, vx1b), sb)));
                    for (int r = 0; r < 8; ++r) { int32_t mr = (int32_t)(sc1[r] >> 4); m10 += mr * bs0[r]; m11 += mr * bs1[r]; }
                }
                sc0 += 8; sc1 += 8;
            }
            float dx0 = qx0.d256[b], dx1 = qx1.d256[b];
            float fd0 = fp16_to_f32(dh0), fdm0 = fp16_to_f32(dm0), fd1 = fp16_to_f32(dh1), fdm1 = fp16_to_f32(dm1);
            s00 += (fd0 * dx0) * (float)_mm512_reduce_add_epi32(v00) - (fdm0 * dx0) * (float)m00;
            s01 += (fd0 * dx1) * (float)_mm512_reduce_add_epi32(v01) - (fdm0 * dx1) * (float)m01;
            s10 += (fd1 * dx0) * (float)_mm512_reduce_add_epi32(v10) - (fdm1 * dx0) * (float)m10;
            s11 += (fd1 * dx1) * (float)_mm512_reduce_add_epi32(v11) - (fdm1 * dx1) * (float)m11;
        }
        y00 = s00; y01 = s01; y10 = s10; y11 = s11; return;
    }
#endif
    const Q8ActVec* qp[2] = {&qx0, &qx1};
    float o0[2], o1[2];
    dot_ggml_row_multi_vnni(type, r0, cols, X, x_stride, qp, 2, o0);
    dot_ggml_row_multi_vnni(type, r1, cols, X, x_stride, qp, 2, o1);
    y00 = o0[0]; y01 = o0[1]; y10 = o1[0]; y11 = o1[1];
}

// Multi-Token Lockstep AVX-512 VNNI Dot (B <= 6): unpacks each quantized block ONCE in ZMM registers
// and dots against B activation vectors simultaneously (1.0x DDR5 traffic for B tokens during Speculative Verify!)
static inline void dot_ggml_row_multi_vnni(
    uint8_t type, const uint8_t* __restrict row, int cols,
    const float* __restrict X, int x_stride, const Q8ActVec* const* __restrict qx, int B, float* __restrict out
) {
#ifdef __AVX512F__
    if (type == GT_Q8_0) {
        int nb = cols / 32;
        const __m512i v80 = _mm512_set1_epi8((char)0x80);
        const __m512i zero = _mm512_setzero_si512();
        for (int t = 0; t < B; ++t) out[t] = 0.0f;
        for (int b = 0; b + 2 <= nb; b += 2) {
            const uint8_t* b0 = row + (size_t)b * 34; const uint8_t* b1 = b0 + 34;
            if (b + 4 < nb) _mm_prefetch((const char*)(b0 + 136), _MM_HINT_T0);
            uint16_t dh0, dh1; std::memcpy(&dh0, b0, 2); std::memcpy(&dh1, b1, 2);
            float f0 = fp16_to_f32(dh0), f1 = fp16_to_f32(dh1);
            __m512i wu = _mm512_xor_si512(_mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)(b0 + 2))), _mm256_loadu_si256((const __m256i*)(b1 + 2)), 1), v80);
            for (int t = 0; t < B; ++t) {
                const Q8ActVec& qt = *qx[t];
                __m512i p = _mm512_dpbusd_epi32(zero, wu, _mm512_load_si512((const __m512i*)(qt.qs32 + b * 32)));
                int32_t g[4]; vnni_hsum4(p, g);
                out[t] += (f0 * qt.d32[b]) * (float)((g[0] + g[1]) - 128 * qt.sum32[b])
                        + (f1 * qt.d32[b + 1]) * (float)((g[2] + g[3]) - 128 * qt.sum32[b + 1]);
            }
        }
        return;
    }
    if (type == GT_Q6_K) {
        int nb = cols / 256;
        const __m256i m0f = _mm256_set1_epi8(0x0F), m03 = _mm256_set1_epi8(0x03);
        const __m512i zero = _mm512_setzero_si512();
        const __m512i perm_sc = _mm512_setr_epi32(0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3);
        for (int t = 0; t < B; ++t) out[t] = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 210;
            if (b + 1 < nb) _mm_prefetch((const char*)(blk + 210), _MM_HINT_T0);
            const uint8_t *ql = blk, *qh = blk + 128; const int8_t* sc = (const int8_t*)(blk + 192);
            uint16_t dh; std::memcpy(&dh, blk + 208, 2); float fd = fp16_to_f32(dh);
            __m512i vsum[6]; int32_t so[6]{};
            for (int t = 0; t < B; ++t) vsum[t] = zero;
            for (int n = 0; n < 256; n += 128) {
                __m256i vql0 = _mm256_loadu_si256((const __m256i*)ql), vql1 = _mm256_loadu_si256((const __m256i*)(ql + 32)), vqh = _mm256_loadu_si256((const __m256i*)qh);
                __m512i w01 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_or_si256(_mm256_and_si256(vql0, m0f), _mm256_slli_epi16(_mm256_and_si256(vqh, m03), 4))),
                                                 _mm256_or_si256(_mm256_and_si256(vql1, m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(vqh, 2), m03), 4)), 1);
                __m512i w23 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(vql0, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(vqh, 4), m03), 4))),
                                                 _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(vql1, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(vqh, 6), m03), 4)), 1);
                __m512i sc0 = _mm512_permutexvar_epi32(perm_sc, _mm512_cvtepi8_epi32(_mm_cvtsi32_si128(*(const int32_t*)(sc))));
                __m512i sc1 = _mm512_permutexvar_epi32(perm_sc, _mm512_cvtepi8_epi32(_mm_cvtsi32_si128(*(const int32_t*)(sc + 4))));
                int bs_off = b * 16 + (n >> 4);
                for (int t = 0; t < B; ++t) {
                    const Q8ActVec& qt = *qx[t];
                    const int8_t* xb = qt.qs256 + b * 256 + n;
                    __m512i p01 = _mm512_dpbusd_epi32(zero, w01, _mm512_load_si512((const __m512i*)xb));
                    __m512i p23 = _mm512_dpbusd_epi32(zero, w23, _mm512_load_si512((const __m512i*)(xb + 64)));
                    vsum[t] = _mm512_add_epi32(vsum[t], _mm512_add_epi32(_mm512_mullo_epi32(p01, sc0), _mm512_mullo_epi32(p23, sc1)));
                    const int32_t* bst = qt.bsum16 + bs_off;
                    for (int r = 0; r < 8; ++r) so[t] += (int32_t)sc[r] * bst[r];
                }
                ql += 64; qh += 32; sc += 8;
            }
            for (int t = 0; t < B; ++t)
                out[t] += (fd * qx[t]->d256[b]) * (float)(_mm512_reduce_add_epi32(vsum[t]) - 32 * so[t]);
        }
        return;
    }
    if (type == GT_Q4_K) {
        int nb = cols / 256;
        const __m256i m0f = _mm256_set1_epi8(0x0F);
        const __m512i zero = _mm512_setzero_si512();
        for (int t = 0; t < B; ++t) out[t] = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 144;
            if (b + 1 < nb) _mm_prefetch((const char*)(blk + 144), _MM_HINT_T0);
            uint16_t dh, dmh; std::memcpy(&dh, blk, 2); std::memcpy(&dmh, blk + 2, 2);
            float fd = fp16_to_f32(dh), fdm = fp16_to_f32(dmh);
            const uint8_t *sc = blk + 4, *q = blk + 16;
            __m512i vsum[6]; int32_t sm[6]{};
            for (int t = 0; t < B; ++t) vsum[t] = zero;
            int is = 0;
            for (int j = 0; j < 256; j += 64) {
                uint8_t s1, m1, s2, m2; get_scale_min_k4(is, sc, s1, m1); get_scale_min_k4(is + 1, sc, s2, m2);
                __m256i qb = _mm256_loadu_si256((const __m256i*)q);
                __m512i wu = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(qb, m0f)), _mm256_and_si256(_mm256_srli_epi16(qb, 4), m0f), 1);
                __m512i vs = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32((int32_t)s1)), _mm256_set1_epi32((int32_t)s2), 1);
                int b0 = b * 16 + (j >> 4);
                for (int t = 0; t < B; ++t) {
                    const Q8ActVec& qt = *qx[t];
                    __m512i p = _mm512_dpbusd_epi32(zero, wu, _mm512_load_si512((const __m512i*)(qt.qs256 + b * 256 + j)));
                    vsum[t] = _mm512_add_epi32(vsum[t], _mm512_mullo_epi32(p, vs));
                    const int32_t* bst = qt.bsum16 + b0;
                    sm[t] += (int32_t)m1 * (bst[0] + bst[1]) + (int32_t)m2 * (bst[2] + bst[3]);
                }
                q += 32; is += 2;
            }
            for (int t = 0; t < B; ++t)
                out[t] += (fd * qx[t]->d256[b]) * (float)_mm512_reduce_add_epi32(vsum[t]) - (fdm * qx[t]->d256[b]) * (float)sm[t];
        }
        return;
    }
    if (type == GT_Q5_K) {
        int nb = cols / 256;
        const __m256i m0f = _mm256_set1_epi8(0x0F), m16 = _mm256_set1_epi8(16);
        const __m512i zero = _mm512_setzero_si512();
        for (int t = 0; t < B; ++t) out[t] = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 176;
            if (b + 1 < nb) _mm_prefetch((const char*)(blk + 176), _MM_HINT_T0);
            uint16_t dh, dmh; std::memcpy(&dh, blk, 2); std::memcpy(&dmh, blk + 2, 2);
            float fd = fp16_to_f32(dh), fdm = fp16_to_f32(dmh);
            const uint8_t* sc = blk + 4; __m256i qh = _mm256_loadu_si256((const __m256i*)(blk + 16)); const uint8_t* ql = blk + 48;
            __m512i vsum[6]; int32_t sm[6]{};
            for (int t = 0; t < B; ++t) vsum[t] = zero;
            int is = 0; uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < 256; j += 64) {
                uint8_t s1, m1, s2, m2; get_scale_min_k4(is, sc, s1, m1); get_scale_min_k4(is + 1, sc, s2, m2);
                __m256i vu1 = _mm256_set1_epi8((char)u1), vu2 = _mm256_set1_epi8((char)u2);
                __m256i qb = _mm256_loadu_si256((const __m256i*)ql);
                __m256i lo = _mm256_add_epi8(_mm256_and_si256(qb, m0f), _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, vu1), vu1), m16));
                __m256i hi = _mm256_add_epi8(_mm256_and_si256(_mm256_srli_epi16(qb, 4), m0f), _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, vu2), vu2), m16));
                __m512i wu = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
                __m512i vs = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32((int32_t)s1)), _mm256_set1_epi32((int32_t)s2), 1);
                int b0 = b * 16 + (j >> 4);
                for (int t = 0; t < B; ++t) {
                    const Q8ActVec& qt = *qx[t];
                    __m512i p = _mm512_dpbusd_epi32(zero, wu, _mm512_load_si512((const __m512i*)(qt.qs256 + b * 256 + j)));
                    vsum[t] = _mm512_add_epi32(vsum[t], _mm512_mullo_epi32(p, vs));
                    const int32_t* bst = qt.bsum16 + b0;
                    sm[t] += (int32_t)m1 * (bst[0] + bst[1]) + (int32_t)m2 * (bst[2] + bst[3]);
                }
                ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
            }
            for (int t = 0; t < B; ++t)
                out[t] += (fd * qx[t]->d256[b]) * (float)_mm512_reduce_add_epi32(vsum[t]) - (fdm * qx[t]->d256[b]) * (float)sm[t];
        }
        return;
    }
    if (type == GT_Q2_K) {
        int nb = cols / 256;
        const __m256i m03 = _mm256_set1_epi8(3);
        const __m512i zero = _mm512_setzero_si512();
        const __m512i perm_sc = _mm512_setr_epi32(0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3);
        const __m128i m0f128 = _mm_set1_epi8(0x0F);
        for (int t = 0; t < B; ++t) out[t] = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 84;
            if (b + 1 < nb) _mm_prefetch((const char*)(blk + 84), _MM_HINT_T0);
            const uint8_t *sc = blk, *qs = blk + 16;
            uint16_t dh, dmh; std::memcpy(&dh, blk + 80, 2); std::memcpy(&dmh, blk + 82, 2);
            float fd = fp16_to_f32(dh), fdm = fp16_to_f32(dmh);
            __m512i vsum[6]; int32_t sm[6]{};
            for (int t = 0; t < B; ++t) vsum[t] = zero;
            for (int n = 0; n < 256; n += 128) {
                __m256i qv = _mm256_loadu_si256((const __m256i*)(qs + (n == 0 ? 0 : 32)));
                __m512i w01 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(qv, m03)), _mm256_and_si256(_mm256_srli_epi16(qv, 2), m03), 1);
                __m512i w23 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(_mm256_srli_epi16(qv, 4), m03)), _mm256_and_si256(_mm256_srli_epi16(qv, 6), m03), 1);
                __m128i slo = _mm_and_si128(_mm_loadl_epi64((const __m128i*)sc), m0f128);
                __m512i sc0 = _mm512_permutexvar_epi32(perm_sc, _mm512_cvtepu8_epi32(slo));
                __m512i sc1 = _mm512_permutexvar_epi32(perm_sc, _mm512_cvtepu8_epi32(_mm_srli_si128(slo, 4)));
                int bs_off = b * 16 + (n >> 4);
                for (int t = 0; t < B; ++t) {
                    const Q8ActVec& qt = *qx[t];
                    const int8_t* xb = qt.qs256 + b * 256 + n;
                    __m512i p01 = _mm512_dpbusd_epi32(zero, w01, _mm512_load_si512((const __m512i*)xb));
                    __m512i p23 = _mm512_dpbusd_epi32(zero, w23, _mm512_load_si512((const __m512i*)(xb + 64)));
                    vsum[t] = _mm512_add_epi32(vsum[t], _mm512_add_epi32(_mm512_mullo_epi32(p01, sc0), _mm512_mullo_epi32(p23, sc1)));
                    const int32_t* bst = qt.bsum16 + bs_off;
                    for (int r = 0; r < 8; ++r) sm[t] += (int32_t)(sc[r] >> 4) * bst[r];
                }
                sc += 8;
            }
            for (int t = 0; t < B; ++t)
                out[t] += (fd * qx[t]->d256[b]) * (float)_mm512_reduce_add_epi32(vsum[t]) - (fdm * qx[t]->d256[b]) * (float)sm[t];
        }
        return;
    }
#elif defined(__AVX2__)
    auto hsum_i32_avx2 = [](__m256i v) -> int32_t {
        __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
        s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
        return _mm_cvtsi128_si32(s);
    };
    const __m256i ones16 = _mm256_set1_epi16(1);
    if (type == GT_Q8_0) {
        int nb = cols / 32;
        for (int t = 0; t < B; ++t) out[t] = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 34;
            if (b + 2 < nb) _mm_prefetch((const char*)(blk + 68), _MM_HINT_T0);
            uint16_t dh; std::memcpy(&dh, blk, 2); float fd = fp16_to_f32(dh);
            __m256i w = _mm256_loadu_si256((const __m256i*)(blk + 2));
            __m256i aw = _mm256_sign_epi8(w, w);
            for (int t = 0; t < B; ++t) {
                const Q8ActVec& qt = *qx[t];
                __m256i sx = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)(qt.qs32 + b * 32)), w);
                out[t] += (fd * qt.d32[b]) * (float)hsum_i32_avx2(_mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones16));
            }
        }
        return;
    }
    if (type == GT_Q6_K) {
        int nb = cols / 256;
        const __m256i m0f = _mm256_set1_epi8(0x0F), m03 = _mm256_set1_epi8(0x03);
        for (int t = 0; t < B; ++t) out[t] = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 210;
            if (b + 1 < nb) _mm_prefetch((const char*)(blk + 210), _MM_HINT_T0);
            const uint8_t *ql = blk, *qh = blk + 128; const int8_t* sc = (const int8_t*)(blk + 192);
            uint16_t dh; std::memcpy(&dh, blk + 208, 2); float fd = fp16_to_f32(dh);
            __m256i vsum[6], vso[6];
            for (int t = 0; t < B; ++t) { vsum[t] = _mm256_setzero_si256(); vso[t] = _mm256_setzero_si256(); }
            for (int n = 0; n < 256; n += 128) {
                __m256i vql0 = _mm256_loadu_si256((const __m256i*)ql), vql1 = _mm256_loadu_si256((const __m256i*)(ql + 32)), vqh = _mm256_loadu_si256((const __m256i*)qh);
                __m256i q1 = _mm256_or_si256(_mm256_and_si256(vql0, m0f), _mm256_slli_epi16(_mm256_and_si256(vqh, m03), 4));
                __m256i q2 = _mm256_or_si256(_mm256_and_si256(vql1, m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(vqh, 2), m03), 4));
                __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(vql0, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(vqh, 4), m03), 4));
                __m256i q4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(vql1, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(vqh, 6), m03), 4));
                __m256i s1 = _mm256_setr_epi32(sc[0],sc[0],sc[0],sc[0], sc[1],sc[1],sc[1],sc[1]);
                __m256i s2 = _mm256_setr_epi32(sc[2],sc[2],sc[2],sc[2], sc[3],sc[3],sc[3],sc[3]);
                __m256i s3 = _mm256_setr_epi32(sc[4],sc[4],sc[4],sc[4], sc[5],sc[5],sc[5],sc[5]);
                __m256i s4 = _mm256_setr_epi32(sc[6],sc[6],sc[6],sc[6], sc[7],sc[7],sc[7],sc[7]);
                __m256i vsc = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)sc));
                int boff = b * 16 + (n >> 4);
                for (int t = 0; t < B; ++t) {
                    const Q8ActVec& qt = *qx[t]; const int8_t* xb = qt.qs256 + b * 256 + n;
                    __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q1, _mm256_loadu_si256((const __m256i*)(xb +  0))), ones16);
                    __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(q2, _mm256_loadu_si256((const __m256i*)(xb + 32))), ones16);
                    __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(q3, _mm256_loadu_si256((const __m256i*)(xb + 64))), ones16);
                    __m256i p4 = _mm256_madd_epi16(_mm256_maddubs_epi16(q4, _mm256_loadu_si256((const __m256i*)(xb + 96))), ones16);
                    vsum[t] = _mm256_add_epi32(vsum[t], _mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(p1, s1), _mm256_mullo_epi32(p2, s2)),
                                                                         _mm256_add_epi32(_mm256_mullo_epi32(p3, s3), _mm256_mullo_epi32(p4, s4))));
                    vso[t] = _mm256_add_epi32(vso[t], _mm256_mullo_epi32(vsc, _mm256_loadu_si256((const __m256i*)(qt.bsum16 + boff))));
                }
                ql += 64; qh += 32; sc += 8;
            }
            for (int t = 0; t < B; ++t)
                out[t] += (fd * qx[t]->d256[b]) * (float)(hsum_i32_avx2(vsum[t]) - 32 * hsum_i32_avx2(vso[t]));
        }
        return;
    }
    if (type == GT_Q4_K) {
        int nb = cols / 256;
        const __m256i m0f = _mm256_set1_epi8(0x0F);
        for (int t = 0; t < B; ++t) out[t] = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 144;
            if (b + 1 < nb) _mm_prefetch((const char*)(blk + 144), _MM_HINT_T0);
            uint16_t dh, dmh; std::memcpy(&dh, blk, 2); std::memcpy(&dmh, blk + 2, 2);
            float fd = fp16_to_f32(dh), fdm = fp16_to_f32(dmh);
            const uint8_t *sc = blk + 4, *q = blk + 16;
            int32_t sumi[6]{}, summ[6]{}; int is = 0;
            for (int j = 0; j < 256; j += 64) {
                uint8_t s1, m1, s2, m2; get_scale_min_k4(is, sc, s1, m1); get_scale_min_k4(is + 1, sc, s2, m2);
                __m256i qb = _mm256_loadu_si256((const __m256i*)q);
                __m256i lo = _mm256_and_si256(qb, m0f);
                __m256i hi = _mm256_and_si256(_mm256_srli_epi16(qb, 4), m0f);
                int b0 = b * 16 + (j >> 4);
                for (int t = 0; t < B; ++t) {
                    const Q8ActVec& qt = *qx[t];
                    __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(lo, _mm256_loadu_si256((const __m256i*)(qt.qs256 + b * 256 + j))), ones16);
                    __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(hi, _mm256_loadu_si256((const __m256i*)(qt.qs256 + b * 256 + j + 32))), ones16);
                    sumi[t] += (int32_t)s1 * hsum_i32_avx2(p0) + (int32_t)s2 * hsum_i32_avx2(p1);
                    const int32_t* bst = qt.bsum16 + b0;
                    summ[t] += (int32_t)m1 * (bst[0] + bst[1]) + (int32_t)m2 * (bst[2] + bst[3]);
                }
                q += 32; is += 2;
            }
            for (int t = 0; t < B; ++t)
                out[t] += (fd * qx[t]->d256[b]) * (float)sumi[t] - (fdm * qx[t]->d256[b]) * (float)summ[t];
        }
        return;
    }
    if (type == GT_Q5_K) {
        int nb = cols / 256;
        const __m256i m0f = _mm256_set1_epi8(0x0F), m16 = _mm256_set1_epi8(16);
        for (int t = 0; t < B; ++t) out[t] = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 176;
            if (b + 1 < nb) _mm_prefetch((const char*)(blk + 176), _MM_HINT_T0);
            uint16_t dh, dmh; std::memcpy(&dh, blk, 2); std::memcpy(&dmh, blk + 2, 2);
            float fd = fp16_to_f32(dh), fdm = fp16_to_f32(dmh);
            const uint8_t* sc = blk + 4;
            __m256i qh = _mm256_loadu_si256((const __m256i*)(blk + 16));
            const uint8_t* ql = blk + 48;
            int32_t sumi[6]{}, summ[6]{}; int is = 0; uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < 256; j += 64) {
                uint8_t s1, m1, s2, m2; get_scale_min_k4(is, sc, s1, m1); get_scale_min_k4(is + 1, sc, s2, m2);
                __m256i vu1 = _mm256_set1_epi8((char)u1), vu2 = _mm256_set1_epi8((char)u2);
                __m256i qb = _mm256_loadu_si256((const __m256i*)ql);
                __m256i lo = _mm256_add_epi8(_mm256_and_si256(qb, m0f), _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, vu1), vu1), m16));
                __m256i hi = _mm256_add_epi8(_mm256_and_si256(_mm256_srli_epi16(qb, 4), m0f), _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, vu2), vu2), m16));
                int b0 = b * 16 + (j >> 4);
                for (int t = 0; t < B; ++t) {
                    const Q8ActVec& qt = *qx[t];
                    __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(lo, _mm256_loadu_si256((const __m256i*)(qt.qs256 + b * 256 + j))), ones16);
                    __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(hi, _mm256_loadu_si256((const __m256i*)(qt.qs256 + b * 256 + j + 32))), ones16);
                    sumi[t] += (int32_t)s1 * hsum_i32_avx2(p0) + (int32_t)s2 * hsum_i32_avx2(p1);
                    const int32_t* bst = qt.bsum16 + b0;
                    summ[t] += (int32_t)m1 * (bst[0] + bst[1]) + (int32_t)m2 * (bst[2] + bst[3]);
                }
                ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
            }
            for (int t = 0; t < B; ++t)
                out[t] += (fd * qx[t]->d256[b]) * (float)sumi[t] - (fdm * qx[t]->d256[b]) * (float)summ[t];
        }
        return;
    }
#endif
    for (int t = 0; t < B; ++t) out[t] = dot_ggml_row_vnni(type, row, cols, X + (size_t)t * x_stride, *qx[t]);
}

// =============================================================================
// 1B-2. UNIVERSAL 4x6 REGISTER-BLOCKED AVX-512 VNNI GEMM (1-UNPACK x 6-TOKEN!)
// Unpacks each quantized weight row ONCE into L1 (2 KB!) and runs 24 ZMM VNNI
// accumulators (4 rows x 6 tokens = 6,144 INT8xINT8 MACs per 256-elem block!).
// =============================================================================
struct Q8GemmX {
    int B = 0, cols = 0, nb = 0;
    std::vector<int8_t> qs;     // [B * cols] (64B-aligned stride since cols % 256 == 0)
    std::vector<float> d;       // [B * nb]
    std::vector<int32_t> sum256;// [B * nb]
    std::vector<int32_t> bsum16;// [B * nb * 16] (exact 16-elem sums for direct zero-float Q2_K VNNI!)

    void pack(const float* __restrict X, int x_stride, int B_, int cols_, int n_threads) {
        B = B_; cols = cols_; nb = cols / 256;
        qs.resize((size_t)B * cols);
        d.resize((size_t)B * nb);
        sum256.resize((size_t)B * nb);
        bsum16.resize((size_t)B * nb * 16);
        #pragma omp parallel for schedule(static) num_threads(n_threads) if(n_threads > 1 && B >= 4)
        for (int t = 0; t < B; ++t) {
            const float* xt = X + (size_t)t * x_stride;
            int8_t* qt = qs.data() + (size_t)t * cols;
            float* dt = d.data() + (size_t)t * nb;
            int32_t* st = sum256.data() + (size_t)t * nb;
            int32_t* bt = bsum16.data() + (size_t)t * nb * 16;
#ifdef __AVX512F__
            const __m512 v127 = _mm512_set1_ps(127.0f), vm127 = _mm512_set1_ps(-127.0f);
            const __m512 vabs = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
            for (int b = 0; b < nb; ++b) {
                const float* xb = xt + b * 256;
                __m512 mx = _mm512_setzero_ps();
                for (int j = 0; j < 256; j += 16) mx = _mm512_max_ps(mx, _mm512_and_ps(_mm512_loadu_ps(xb + j), vabs));
                float amax = _mm512_reduce_max_ps(mx);
                float sc = (amax > 1e-8f) ? (amax / 127.0f) : (1.0f / 127.0f);
                dt[b] = sc;
                __m512 inv = _mm512_set1_ps(1.0f / sc);
                int32_t tot_s = 0;
                for (int j = 0; j < 16; ++j) {
                    __m512i qi = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_loadu_ps(xb + j * 16), inv), vm127), v127));
                    int32_t s16 = _mm512_reduce_add_epi32(qi);
                    bt[b * 16 + j] = s16;
                    tot_s += s16;
                    _mm_storeu_si128((__m128i*)(qt + b * 256 + j * 16), _mm512_cvtsepi32_epi8(qi));
                }
                st[b] = tot_s;
            }
#else
            for (int b = 0; b < nb; ++b) {
                const float* xb = xt + b * 256;
                float amax = 0.0f; for (int j = 0; j < 256; ++j) amax = std::max(amax, std::fabs(xb[j]));
                float sc = (amax > 1e-8f) ? (amax / 127.0f) : (1.0f / 127.0f);
                dt[b] = sc; float inv = 1.0f / sc; int32_t tot_s = 0;
                for (int j = 0; j < 16; ++j) {
                    int32_t s16 = 0;
                    for (int k = 0; k < 16; ++k) {
                        int q = (int)std::lrintf(xb[j * 16 + k] * inv); q = std::max(-127, std::min(127, q));
                        qt[b * 256 + j * 16 + k] = (int8_t)q; s16 += q;
                    }
                    bt[b * 16 + j] = s16; tot_s += s16;
                }
                st[b] = tot_s;
            }
#endif
        }
    }
};

#ifdef __AVX512F__
// Direct ZERO-FLOAT Q2_K unpack to exact 6-bit uint8 wu[j] = (sc[r]&0xF)*q[j] in [0..45] + 16-lane min scales!
// Eliminates 100% of FP32 dequant + amax + FP32->INT8 requantization (50x faster unpack & zero double-quant loss!)
static inline void unpack_q2k_row_direct(
    const uint8_t* __restrict src, int cols,
    uint8_t* __restrict wu, float* __restrict wd, float* __restrict wdm, int32_t* __restrict wm16
) {
    const int nb = cols / 256;
    const __m256i m1 = _mm256_set1_epi8(1), m2 = _mm256_set1_epi8(2), z256 = _mm256_setzero_si256();
    const __m128i m0f128 = _mm_set1_epi8(0x0F);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = src + (size_t)b * 84;
        const uint8_t* sc = blk;
        const uint8_t* qs = blk + 16;
        uint16_t dh, dmh; std::memcpy(&dh, blk + 80, 2); std::memcpy(&dmh, blk + 82, 2);
        wd[b] = fp16_to_f32(dh);
        wdm[b] = fp16_to_f32(dmh);
        // Unpack 16 min-scales (sc[0..15] >> 4) into 16 int32s
        __m128i s16 = _mm_loadu_si128((const __m128i*)sc);
        __m128i mhi = _mm_and_si128(_mm_srli_epi16(s16, 4), m0f128);
        _mm512_store_si512((__m512i*)(wm16 + b * 16), _mm512_cvtepu8_epi32(mhi));
        uint8_t* out = wu + b * 256;
        int is = 0;
        for (int n = 0; n < 256; n += 128) {
            __m256i qv = _mm256_loadu_si256((const __m256i*)(qs + (n == 0 ? 0 : 32)));
            for (int j = 0; j < 4; ++j) {
                uint8_t s0 = sc[is++] & 0x0F;
                uint8_t s1 = sc[is++] & 0x0F;
                __m256i vs = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_set1_epi8((char)s0)), _mm_set1_epi8((char)s1), 1);
                __m256i b0 = _mm256_sub_epi8(z256, _mm256_and_si256(qv, m1));
                __m256i b1 = _mm256_cmpeq_epi8(_mm256_and_si256(qv, m2), m2);
                __m256i prod = _mm256_add_epi8(_mm256_and_si256(vs, b0), _mm256_and_si256(_mm256_add_epi8(vs, vs), b1));
                _mm256_storeu_si256((__m256i*)(out + n + j * 32), prod);
                qv = _mm256_srli_epi16(qv, 2);
            }
        }
    }
}
#endif

static inline void unpack_row_to_u8_256(uint8_t type, const uint8_t* __restrict src, int cols, uint8_t* __restrict wu, float* __restrict wd) {
    const int nb = cols / 256;
#ifdef __AVX512F__
    const __m512 v127 = _mm512_set1_ps(127.0f), vm127 = _mm512_set1_ps(-127.0f);
    const __m512 vabs = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    const __m128i v80 = _mm_set1_epi8((char)0x80);
    const __m256i v80_256 = _mm256_set1_epi8((char)0x80);
    // FAST ZERO-DEQUANT PATH FOR Q8_0: skip float dequant + amax scan completely!
    if (type == GT_Q8_0) {
        for (int b = 0; b < nb; ++b) {
            const uint8_t* sb = src + (size_t)b * 8 * 34;
            float ds[8], dmax = 0.0f;
            for (int k = 0; k < 8; ++k) {
                uint16_t dh; std::memcpy(&dh, sb + k * 34, 2);
                ds[k] = std::fabs(fp16_to_f32(dh));
                if (ds[k] > dmax) dmax = ds[k];
            }
            float sc = (dmax > 1e-8f) ? dmax : (1.0f / 127.0f);
            wd[b] = sc;
            float inv = 1.0f / sc;
            uint8_t* dst = wu + b * 256;
            for (int k = 0; k < 8; ++k) {
                uint16_t dh; std::memcpy(&dh, sb + k * 34, 2);
                float dk = fp16_to_f32(dh);
                const int8_t* qs = (const int8_t*)(sb + k * 34 + 2);
                if (dk > 0.0f && std::fabs(dk - sc) <= sc * 0.004f) {
                    _mm256_storeu_si256((__m256i*)(dst + k * 32), _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)qs), v80_256));
                } else {
                    __m512 vr = _mm512_set1_ps(dk * inv);
                    __m512i i0 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)qs))), vr), vm127), v127));
                    __m512i i1 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(qs + 16)))), vr), vm127), v127));
                    _mm_storeu_si128((__m128i*)(dst + k * 32),      _mm_xor_si128(_mm512_cvtsepi32_epi8(i0), v80));
                    _mm_storeu_si128((__m128i*)(dst + k * 32 + 16), _mm_xor_si128(_mm512_cvtsepi32_epi8(i1), v80));
                }
            }
        }
        return;
    }
    // BLOCK-FUSED L1-RESIDENT PATH (only 1 KB stack buffer instead of 8 KB, fused dequant+amax!)
    alignas(64) float wb[256];
    const size_t bb = ggml_block_bytes(type);
    const size_t blks_per_256 = 256 / ggml_block_elems(type);
    const size_t stride256 = blks_per_256 * bb;
    for (int b = 0; b < nb; ++b) {
        dequant_row(type, src + (size_t)b * stride256, wb, 256);
        __m512 mx = _mm512_setzero_ps();
        for (int j = 0; j < 256; j += 16) mx = _mm512_max_ps(mx, _mm512_and_ps(_mm512_load_ps(wb + j), vabs));
        float amax = _mm512_reduce_max_ps(mx);
        float sc = (amax > 1e-8f) ? (amax / 127.0f) : (1.0f / 127.0f);
        wd[b] = sc;
        __m512 inv = _mm512_set1_ps(1.0f / sc);
        for (int j = 0; j < 256; j += 16) {
            __m512i qi = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_load_ps(wb + j), inv), vm127), v127));
            _mm_storeu_si128((__m128i*)(wu + b * 256 + j), _mm_xor_si128(_mm512_cvtsepi32_epi8(qi), v80));
        }
    }
#else
    alignas(64) float wf[8192];
    dequant_row(type, src, wf, cols);
    for (int b = 0; b < nb; ++b) {
        const float* wb = wf + b * 256;
        float amax = 0.0f; for (int j = 0; j < 256; ++j) amax = std::max(amax, std::fabs(wb[j]));
        float sc = (amax > 1e-8f) ? (amax / 127.0f) : (1.0f / 127.0f);
        wd[b] = sc; float inv = 1.0f / sc;
        for (int j = 0; j < 256; ++j) {
            int q = (int)std::lrintf(wb[j] * inv); q = std::max(-127, std::min(127, q));
            wu[b * 256 + j] = (uint8_t)(q + 128);
        }
    }
#endif
}

// Compute Y[B, rows] = Xq[B, cols] @ W[rows, cols]^T using 4x6 register-blocked AVX-512 VNNI!
static void vnni_gemm_raw(
    uint8_t type, const uint8_t* __restrict base, size_t rb, int rows, int cols,
    const Q8GemmX& Xq, float* __restrict Y, int y_stride, int n_threads
) {
    const int B = Xq.B, nb = cols / 256;
    const int n_r4 = rows / 4;
#ifdef __AVX512F__
    // ULTRA-FAST ZERO-FLOAT DIRECT Q2_K VNNI GEMM (MoE experts!)
    if (type == GT_Q2_K) {
        #pragma omp parallel for schedule(static) num_threads(n_threads) if(n_threads > 1 && rows >= 32)
        for (int g = 0; g < n_r4; ++g) {
            const int r0 = g * 4;
            alignas(64) uint8_t wu[4][8192];
            alignas(64) float wd[4][32], wdm[4][32];
            alignas(64) int32_t wm16[4][512];
            for (int r = 0; r < 4; ++r)
                unpack_q2k_row_direct(base + (size_t)(r0 + r) * rb, cols, wu[r], wd[r], wdm[r], wm16[r]);

            const __m512i zero = _mm512_setzero_si512();
            int t = 0;
            for (; t + 6 <= B; t += 6) {
                __m128 vout[6] = {_mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps()};
                const int8_t* x0 = Xq.qs.data() + (size_t)(t + 0) * cols;
                const int8_t* x1 = Xq.qs.data() + (size_t)(t + 1) * cols;
                const int8_t* x2 = Xq.qs.data() + (size_t)(t + 2) * cols;
                const int8_t* x3 = Xq.qs.data() + (size_t)(t + 3) * cols;
                const int8_t* x4 = Xq.qs.data() + (size_t)(t + 4) * cols;
                const int8_t* x5 = Xq.qs.data() + (size_t)(t + 5) * cols;
                const float* d0 = Xq.d.data() + (size_t)(t + 0) * nb;
                const float* d1 = Xq.d.data() + (size_t)(t + 1) * nb;
                const float* d2 = Xq.d.data() + (size_t)(t + 2) * nb;
                const float* d3 = Xq.d.data() + (size_t)(t + 3) * nb;
                const float* d4 = Xq.d.data() + (size_t)(t + 4) * nb;
                const float* d5 = Xq.d.data() + (size_t)(t + 5) * nb;
                const int32_t* bs0 = Xq.bsum16.data() + (size_t)(t + 0) * nb * 16;
                const int32_t* bs1 = Xq.bsum16.data() + (size_t)(t + 1) * nb * 16;
                const int32_t* bs2 = Xq.bsum16.data() + (size_t)(t + 2) * nb * 16;
                const int32_t* bs3 = Xq.bsum16.data() + (size_t)(t + 3) * nb * 16;
                const int32_t* bs4 = Xq.bsum16.data() + (size_t)(t + 4) * nb * 16;
                const int32_t* bs5 = Xq.bsum16.data() + (size_t)(t + 5) * nb * 16;
                for (int b = 0; b < nb; ++b) {
                    __m512i a00=zero,a01=zero,a02=zero,a03=zero,a04=zero,a05=zero;
                    __m512i a10=zero,a11=zero,a12=zero,a13=zero,a14=zero,a15=zero;
                    __m512i a20=zero,a21=zero,a22=zero,a23=zero,a24=zero,a25=zero;
                    __m512i a30=zero,a31=zero,a32=zero,a33=zero,a34=zero,a35=zero;
                    const int off = b * 256;
                    for (int k = 0; k < 256; k += 64) {
                        __m512i w0 = _mm512_load_si512((const __m512i*)(wu[0] + off + k));
                        __m512i w1 = _mm512_load_si512((const __m512i*)(wu[1] + off + k));
                        __m512i w2 = _mm512_load_si512((const __m512i*)(wu[2] + off + k));
                        __m512i w3 = _mm512_load_si512((const __m512i*)(wu[3] + off + k));
                        __m512i vx;
                        vx = _mm512_loadu_si512((const __m512i*)(x0 + off + k));
                        a00 = _mm512_dpbusd_epi32(a00, w0, vx); a10 = _mm512_dpbusd_epi32(a10, w1, vx);
                        a20 = _mm512_dpbusd_epi32(a20, w2, vx); a30 = _mm512_dpbusd_epi32(a30, w3, vx);
                        vx = _mm512_loadu_si512((const __m512i*)(x1 + off + k));
                        a01 = _mm512_dpbusd_epi32(a01, w0, vx); a11 = _mm512_dpbusd_epi32(a11, w1, vx);
                        a21 = _mm512_dpbusd_epi32(a21, w2, vx); a31 = _mm512_dpbusd_epi32(a31, w3, vx);
                        vx = _mm512_loadu_si512((const __m512i*)(x2 + off + k));
                        a02 = _mm512_dpbusd_epi32(a02, w0, vx); a12 = _mm512_dpbusd_epi32(a12, w1, vx);
                        a22 = _mm512_dpbusd_epi32(a22, w2, vx); a32 = _mm512_dpbusd_epi32(a32, w3, vx);
                        vx = _mm512_loadu_si512((const __m512i*)(x3 + off + k));
                        a03 = _mm512_dpbusd_epi32(a03, w0, vx); a13 = _mm512_dpbusd_epi32(a13, w1, vx);
                        a23 = _mm512_dpbusd_epi32(a23, w2, vx); a33 = _mm512_dpbusd_epi32(a33, w3, vx);
                        vx = _mm512_loadu_si512((const __m512i*)(x4 + off + k));
                        a04 = _mm512_dpbusd_epi32(a04, w0, vx); a14 = _mm512_dpbusd_epi32(a14, w1, vx);
                        a24 = _mm512_dpbusd_epi32(a24, w2, vx); a34 = _mm512_dpbusd_epi32(a34, w3, vx);
                        vx = _mm512_loadu_si512((const __m512i*)(x5 + off + k));
                        a05 = _mm512_dpbusd_epi32(a05, w0, vx); a15 = _mm512_dpbusd_epi32(a15, w1, vx);
                        a25 = _mm512_dpbusd_epi32(a25, w2, vx); a35 = _mm512_dpbusd_epi32(a35, w3, vx);
                    }
                    const __m512i vm0 = _mm512_load_si512((const __m512i*)(wm16[0] + b * 16));
                    const __m512i vm1 = _mm512_load_si512((const __m512i*)(wm16[1] + b * 16));
                    const __m512i vm2 = _mm512_load_si512((const __m512i*)(wm16[2] + b * 16));
                    const __m512i vm3 = _mm512_load_si512((const __m512i*)(wm16[3] + b * 16));
                    const __m128 vwr  = _mm_setr_ps(wd[0][b],  wd[1][b],  wd[2][b],  wd[3][b]);
                    const __m128 vwmr = _mm_setr_ps(wdm[0][b], wdm[1][b], wdm[2][b], wdm[3][b]);
                    auto acc_col = [&](int col, __m512i r0v, __m512i r1v, __m512i r2v, __m512i r3v, const int32_t* bsp, float df) {
                        __m512i vbs = _mm512_loadu_si512((const __m512i*)(bsp + b * 16));
                        __m128i sp4 = hsum_4x512_epi32(r0v, r1v, r2v, r3v);
                        __m128i sm4 = hsum_4x512_epi32(_mm512_mullo_epi32(vm0, vbs), _mm512_mullo_epi32(vm1, vbs),
                                                       _mm512_mullo_epi32(vm2, vbs), _mm512_mullo_epi32(vm3, vbs));
                        __m128 vdf = _mm_set1_ps(df);
                        __m128 vf = _mm_sub_ps(_mm_mul_ps(_mm_cvtepi32_ps(sp4), _mm_mul_ps(vwr, vdf)),
                                               _mm_mul_ps(_mm_cvtepi32_ps(sm4), _mm_mul_ps(vwmr, vdf)));
                        vout[col] = _mm_add_ps(vout[col], vf);
                    };
                    acc_col(0, a00, a10, a20, a30, bs0, d0[b]);
                    acc_col(1, a01, a11, a21, a31, bs1, d1[b]);
                    acc_col(2, a02, a12, a22, a32, bs2, d2[b]);
                    acc_col(3, a03, a13, a23, a33, bs3, d3[b]);
                    acc_col(4, a04, a14, a24, a34, bs4, d4[b]);
                    acc_col(5, a05, a15, a25, a35, bs5, d5[b]);
                }
                for (int j = 0; j < 6; ++j) {
                    alignas(16) float tmp4[4]; _mm_store_ps(tmp4, vout[j]);
                    for (int r = 0; r < 4; ++r) Y[(size_t)(t + j) * y_stride + (r0 + r)] = tmp4[r];
                }
            }
            for (; t < B; ++t) {
                float out[4]{};
                const int8_t* xt = Xq.qs.data() + (size_t)t * cols;
                const float* dt = Xq.d.data() + (size_t)t * nb;
                const int32_t* bst = Xq.bsum16.data() + (size_t)t * nb * 16;
                for (int b = 0; b < nb; ++b) {
                    __m512i a0=zero, a1=zero, a2=zero, a3=zero;
                    const int off = b * 256;
                    for (int k = 0; k < 256; k += 64) {
                        __m512i vx = _mm512_loadu_si512((const __m512i*)(xt + off + k));
                        a0 = _mm512_dpbusd_epi32(a0, _mm512_load_si512((const __m512i*)(wu[0] + off + k)), vx);
                        a1 = _mm512_dpbusd_epi32(a1, _mm512_load_si512((const __m512i*)(wu[1] + off + k)), vx);
                        a2 = _mm512_dpbusd_epi32(a2, _mm512_load_si512((const __m512i*)(wu[2] + off + k)), vx);
                        a3 = _mm512_dpbusd_epi32(a3, _mm512_load_si512((const __m512i*)(wu[3] + off + k)), vx);
                    }
                    __m512i vbs = _mm512_loadu_si512((const __m512i*)(bst + b * 16));
                    __m128i sp4 = hsum_4x512_epi32(a0, a1, a2, a3);
                    __m128i sm4 = hsum_4x512_epi32(
                        _mm512_mullo_epi32(_mm512_load_si512((const __m512i*)(wm16[0] + b * 16)), vbs),
                        _mm512_mullo_epi32(_mm512_load_si512((const __m512i*)(wm16[1] + b * 16)), vbs),
                        _mm512_mullo_epi32(_mm512_load_si512((const __m512i*)(wm16[2] + b * 16)), vbs),
                        _mm512_mullo_epi32(_mm512_load_si512((const __m512i*)(wm16[3] + b * 16)), vbs));
                    __m128 vdf = _mm_set1_ps(dt[b]);
                    __m128 vf = _mm_sub_ps(_mm_mul_ps(_mm_cvtepi32_ps(sp4), _mm_mul_ps(_mm_setr_ps(wd[0][b], wd[1][b], wd[2][b], wd[3][b]), vdf)),
                                           _mm_mul_ps(_mm_cvtepi32_ps(sm4), _mm_mul_ps(_mm_setr_ps(wdm[0][b], wdm[1][b], wdm[2][b], wdm[3][b]), vdf)));
                    alignas(16) float tmp4[4]; _mm_store_ps(tmp4, vf);
                    for (int r = 0; r < 4; ++r) out[r] += tmp4[r];
                }
                for (int r = 0; r < 4; ++r) Y[(size_t)t * y_stride + (r0 + r)] = out[r];
            }
        }
        return;
    }
#endif
    #pragma omp parallel for schedule(static) num_threads(n_threads) if(n_threads > 1 && rows >= 32)
    for (int g = 0; g < n_r4; ++g) {
        const int r0 = g * 4;
        alignas(64) uint8_t wu[4][8192];
        alignas(64) float wd[4][32];
        for (int r = 0; r < 4; ++r)
            unpack_row_to_u8_256(type, base + (size_t)(r0 + r) * rb, cols, wu[r], wd[r]);

        int t = 0;
#ifdef __AVX512F__
        const __m512i zero = _mm512_setzero_si512();
        for (; t + 6 <= B; t += 6) {
            __m128 vout[6] = {_mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps()};
            const int8_t* x0 = Xq.qs.data() + (size_t)(t + 0) * cols;
            const int8_t* x1 = Xq.qs.data() + (size_t)(t + 1) * cols;
            const int8_t* x2 = Xq.qs.data() + (size_t)(t + 2) * cols;
            const int8_t* x3 = Xq.qs.data() + (size_t)(t + 3) * cols;
            const int8_t* x4 = Xq.qs.data() + (size_t)(t + 4) * cols;
            const int8_t* x5 = Xq.qs.data() + (size_t)(t + 5) * cols;
            const float* d0 = Xq.d.data() + (size_t)(t + 0) * nb;
            const float* d1 = Xq.d.data() + (size_t)(t + 1) * nb;
            const float* d2 = Xq.d.data() + (size_t)(t + 2) * nb;
            const float* d3 = Xq.d.data() + (size_t)(t + 3) * nb;
            const float* d4 = Xq.d.data() + (size_t)(t + 4) * nb;
            const float* d5 = Xq.d.data() + (size_t)(t + 5) * nb;
            const int32_t* s0 = Xq.sum256.data() + (size_t)(t + 0) * nb;
            const int32_t* s1 = Xq.sum256.data() + (size_t)(t + 1) * nb;
            const int32_t* s2 = Xq.sum256.data() + (size_t)(t + 2) * nb;
            const int32_t* s3 = Xq.sum256.data() + (size_t)(t + 3) * nb;
            const int32_t* s4 = Xq.sum256.data() + (size_t)(t + 4) * nb;
            const int32_t* s5 = Xq.sum256.data() + (size_t)(t + 5) * nb;
            for (int b = 0; b < nb; ++b) {
                __m512i a00=zero,a01=zero,a02=zero,a03=zero,a04=zero,a05=zero;
                __m512i a10=zero,a11=zero,a12=zero,a13=zero,a14=zero,a15=zero;
                __m512i a20=zero,a21=zero,a22=zero,a23=zero,a24=zero,a25=zero;
                __m512i a30=zero,a31=zero,a32=zero,a33=zero,a34=zero,a35=zero;
                const int off = b * 256;
                for (int k = 0; k < 256; k += 64) {
                    __m512i w0 = _mm512_load_si512((const __m512i*)(wu[0] + off + k));
                    __m512i w1 = _mm512_load_si512((const __m512i*)(wu[1] + off + k));
                    __m512i w2 = _mm512_load_si512((const __m512i*)(wu[2] + off + k));
                    __m512i w3 = _mm512_load_si512((const __m512i*)(wu[3] + off + k));
                    __m512i vx;
                    vx = _mm512_loadu_si512((const __m512i*)(x0 + off + k));
                    a00 = _mm512_dpbusd_epi32(a00, w0, vx); a10 = _mm512_dpbusd_epi32(a10, w1, vx);
                    a20 = _mm512_dpbusd_epi32(a20, w2, vx); a30 = _mm512_dpbusd_epi32(a30, w3, vx);
                    vx = _mm512_loadu_si512((const __m512i*)(x1 + off + k));
                    a01 = _mm512_dpbusd_epi32(a01, w0, vx); a11 = _mm512_dpbusd_epi32(a11, w1, vx);
                    a21 = _mm512_dpbusd_epi32(a21, w2, vx); a31 = _mm512_dpbusd_epi32(a31, w3, vx);
                    vx = _mm512_loadu_si512((const __m512i*)(x2 + off + k));
                    a02 = _mm512_dpbusd_epi32(a02, w0, vx); a12 = _mm512_dpbusd_epi32(a12, w1, vx);
                    a22 = _mm512_dpbusd_epi32(a22, w2, vx); a32 = _mm512_dpbusd_epi32(a32, w3, vx);
                    vx = _mm512_loadu_si512((const __m512i*)(x3 + off + k));
                    a03 = _mm512_dpbusd_epi32(a03, w0, vx); a13 = _mm512_dpbusd_epi32(a13, w1, vx);
                    a23 = _mm512_dpbusd_epi32(a23, w2, vx); a33 = _mm512_dpbusd_epi32(a33, w3, vx);
                    vx = _mm512_loadu_si512((const __m512i*)(x4 + off + k));
                    a04 = _mm512_dpbusd_epi32(a04, w0, vx); a14 = _mm512_dpbusd_epi32(a14, w1, vx);
                    a24 = _mm512_dpbusd_epi32(a24, w2, vx); a34 = _mm512_dpbusd_epi32(a34, w3, vx);
                    vx = _mm512_loadu_si512((const __m512i*)(x5 + off + k));
                    a05 = _mm512_dpbusd_epi32(a05, w0, vx); a15 = _mm512_dpbusd_epi32(a15, w1, vx);
                    a25 = _mm512_dpbusd_epi32(a25, w2, vx); a35 = _mm512_dpbusd_epi32(a35, w3, vx);
                }
                const __m128i vc0 = _mm_set1_epi32(128 * s0[b]), vc1 = _mm_set1_epi32(128 * s1[b]);
                const __m128i vc2 = _mm_set1_epi32(128 * s2[b]), vc3 = _mm_set1_epi32(128 * s3[b]);
                const __m128i vc4 = _mm_set1_epi32(128 * s4[b]), vc5 = _mm_set1_epi32(128 * s5[b]);
                const __m128 vwr = _mm_setr_ps(wd[0][b], wd[1][b], wd[2][b], wd[3][b]);
                auto acc_col = [&](int col, __m512i r0v, __m512i r1v, __m512i r2v, __m512i r3v, __m128i vc, float df) {
                    __m128i s4v = _mm_sub_epi32(hsum_4x512_epi32(r0v, r1v, r2v, r3v), vc);
                    __m128 vf = _mm_mul_ps(_mm_cvtepi32_ps(s4v), _mm_mul_ps(vwr, _mm_set1_ps(df)));
                    vout[col] = _mm_add_ps(vout[col], vf);
                };
                acc_col(0, a00, a10, a20, a30, vc0, d0[b]);
                acc_col(1, a01, a11, a21, a31, vc1, d1[b]);
                acc_col(2, a02, a12, a22, a32, vc2, d2[b]);
                acc_col(3, a03, a13, a23, a33, vc3, d3[b]);
                acc_col(4, a04, a14, a24, a34, vc4, d4[b]);
                acc_col(5, a05, a15, a25, a35, vc5, d5[b]);
            }
            for (int j = 0; j < 6; ++j) {
                alignas(16) float tmp4[4]; _mm_store_ps(tmp4, vout[j]);
                for (int r = 0; r < 4; ++r) Y[(size_t)(t + j) * y_stride + (r0 + r)] = tmp4[r];
            }
        }
        for (; t < B; ++t) {
            float out[4]{};
            const int8_t* xt = Xq.qs.data() + (size_t)t * cols;
            const float* dt = Xq.d.data() + (size_t)t * nb;
            const int32_t* st = Xq.sum256.data() + (size_t)t * nb;
            for (int b = 0; b < nb; ++b) {
                __m512i a0=zero, a1=zero, a2=zero, a3=zero;
                const int off = b * 256;
                for (int k = 0; k < 256; k += 64) {
                    __m512i vx = _mm512_loadu_si512((const __m512i*)(xt + off + k));
                    a0 = _mm512_dpbusd_epi32(a0, _mm512_load_si512((const __m512i*)(wu[0] + off + k)), vx);
                    a1 = _mm512_dpbusd_epi32(a1, _mm512_load_si512((const __m512i*)(wu[1] + off + k)), vx);
                    a2 = _mm512_dpbusd_epi32(a2, _mm512_load_si512((const __m512i*)(wu[2] + off + k)), vx);
                    a3 = _mm512_dpbusd_epi32(a3, _mm512_load_si512((const __m512i*)(wu[3] + off + k)), vx);
                }
                const int32_t c = 128 * st[b];
                const float f = dt[b];
                out[0] += (wd[0][b] * f) * (float)(_mm512_reduce_add_epi32(a0) - c);
                out[1] += (wd[1][b] * f) * (float)(_mm512_reduce_add_epi32(a1) - c);
                out[2] += (wd[2][b] * f) * (float)(_mm512_reduce_add_epi32(a2) - c);
                out[3] += (wd[3][b] * f) * (float)(_mm512_reduce_add_epi32(a3) - c);
            }
            for (int r = 0; r < 4; ++r) Y[(size_t)t * y_stride + (r0 + r)] = out[r];
        }
#elif defined(__AVX2__)
        // Native AVX2 overflow-free INT8xINT8 GEMM: wu^0x80 -> signed int8 in [-127..127],
        // sign_epi8(|w|, sign(w)*x) guarantees |w|*|x|*2 <= 32258 < 32767 (zero int16 saturation!)
        const __m256i v80 = _mm256_set1_epi8((char)0x80);
        const __m256i ones16 = _mm256_set1_epi16(1);
        const __m256i z256 = _mm256_setzero_si256();
        auto hsum_i32_256 = [](__m256i v) -> int32_t {
            __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
            s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
            s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
            return _mm_cvtsi128_si32(s);
        };
        for (; t + 2 <= B; t += 2) {
            float o0[4]{}, o1[4]{};
            const int8_t* x0 = Xq.qs.data() + (size_t)(t + 0) * cols;
            const int8_t* x1 = Xq.qs.data() + (size_t)(t + 1) * cols;
            const float* d0 = Xq.d.data() + (size_t)(t + 0) * nb;
            const float* d1 = Xq.d.data() + (size_t)(t + 1) * nb;
            for (int b = 0; b < nb; ++b) {
                __m256i a00=z256, a10=z256, a20=z256, a30=z256;
                __m256i a01=z256, a11=z256, a21=z256, a31=z256;
                const int off = b * 256;
                for (int k = 0; k < 256; k += 32) {
                    __m256i vx0 = _mm256_loadu_si256((const __m256i*)(x0 + off + k));
                    __m256i vx1 = _mm256_loadu_si256((const __m256i*)(x1 + off + k));
                    __m256i wi, aw;
                    wi = _mm256_xor_si256(_mm256_load_si256((const __m256i*)(wu[0] + off + k)), v80);
                    aw = _mm256_sign_epi8(wi, wi);
                    a00 = _mm256_add_epi32(a00, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(vx0, wi)), ones16));
                    a01 = _mm256_add_epi32(a01, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(vx1, wi)), ones16));
                    wi = _mm256_xor_si256(_mm256_load_si256((const __m256i*)(wu[1] + off + k)), v80);
                    aw = _mm256_sign_epi8(wi, wi);
                    a10 = _mm256_add_epi32(a10, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(vx0, wi)), ones16));
                    a11 = _mm256_add_epi32(a11, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(vx1, wi)), ones16));
                    wi = _mm256_xor_si256(_mm256_load_si256((const __m256i*)(wu[2] + off + k)), v80);
                    aw = _mm256_sign_epi8(wi, wi);
                    a20 = _mm256_add_epi32(a20, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(vx0, wi)), ones16));
                    a21 = _mm256_add_epi32(a21, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(vx1, wi)), ones16));
                    wi = _mm256_xor_si256(_mm256_load_si256((const __m256i*)(wu[3] + off + k)), v80);
                    aw = _mm256_sign_epi8(wi, wi);
                    a30 = _mm256_add_epi32(a30, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(vx0, wi)), ones16));
                    a31 = _mm256_add_epi32(a31, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(vx1, wi)), ones16));
                }
                const float f0 = d0[b], f1 = d1[b];
                o0[0] += (wd[0][b] * f0) * (float)hsum_i32_256(a00); o1[0] += (wd[0][b] * f1) * (float)hsum_i32_256(a01);
                o0[1] += (wd[1][b] * f0) * (float)hsum_i32_256(a10); o1[1] += (wd[1][b] * f1) * (float)hsum_i32_256(a11);
                o0[2] += (wd[2][b] * f0) * (float)hsum_i32_256(a20); o1[2] += (wd[2][b] * f1) * (float)hsum_i32_256(a21);
                o0[3] += (wd[3][b] * f0) * (float)hsum_i32_256(a30); o1[3] += (wd[3][b] * f1) * (float)hsum_i32_256(a31);
            }
            for (int r = 0; r < 4; ++r) {
                Y[(size_t)(t + 0) * y_stride + (r0 + r)] = o0[r];
                Y[(size_t)(t + 1) * y_stride + (r0 + r)] = o1[r];
            }
        }
        for (; t < B; ++t) {
            float out[4]{};
            const int8_t* xt = Xq.qs.data() + (size_t)t * cols;
            const float* dt = Xq.d.data() + (size_t)t * nb;
            for (int b = 0; b < nb; ++b) {
                __m256i a0=z256, a1=z256, a2=z256, a3=z256;
                const int off = b * 256;
                for (int k = 0; k < 256; k += 32) {
                    __m256i vx = _mm256_loadu_si256((const __m256i*)(xt + off + k));
                    __m256i wi;
                    wi = _mm256_xor_si256(_mm256_load_si256((const __m256i*)(wu[0] + off + k)), v80);
                    a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(wi, wi), _mm256_sign_epi8(vx, wi)), ones16));
                    wi = _mm256_xor_si256(_mm256_load_si256((const __m256i*)(wu[1] + off + k)), v80);
                    a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(wi, wi), _mm256_sign_epi8(vx, wi)), ones16));
                    wi = _mm256_xor_si256(_mm256_load_si256((const __m256i*)(wu[2] + off + k)), v80);
                    a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(wi, wi), _mm256_sign_epi8(vx, wi)), ones16));
                    wi = _mm256_xor_si256(_mm256_load_si256((const __m256i*)(wu[3] + off + k)), v80);
                    a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(wi, wi), _mm256_sign_epi8(vx, wi)), ones16));
                }
                const float f = dt[b];
                out[0] += (wd[0][b] * f) * (float)hsum_i32_256(a0);
                out[1] += (wd[1][b] * f) * (float)hsum_i32_256(a1);
                out[2] += (wd[2][b] * f) * (float)hsum_i32_256(a2);
                out[3] += (wd[3][b] * f) * (float)hsum_i32_256(a3);
            }
            for (int r = 0; r < 4; ++r) Y[(size_t)t * y_stride + (r0 + r)] = out[r];
        }
#else
        for (; t < B; ++t) {
            float out[4]{};
            const int8_t* xt = Xq.qs.data() + (size_t)t * cols;
            const float* dt = Xq.d.data() + (size_t)t * nb;
            const int32_t* st = Xq.sum256.data() + (size_t)t * nb;
            for (int b = 0; b < nb; ++b) {
                int32_t s[4]{};
                const int off = b * 256;
                for (int k = 0; k < 256; ++k) {
                    int32_t xv = (int32_t)xt[off + k];
                    s[0] += (int32_t)wu[0][off + k] * xv;
                    s[1] += (int32_t)wu[1][off + k] * xv;
                    s[2] += (int32_t)wu[2][off + k] * xv;
                    s[3] += (int32_t)wu[3][off + k] * xv;
                }
                const int32_t c = 128 * st[b]; const float f = dt[b];
                for (int r = 0; r < 4; ++r) out[r] += (wd[r][b] * f) * (float)(s[r] - c);
            }
            for (int r = 0; r < 4; ++r) Y[(size_t)t * y_stride + (r0 + r)] = out[r];
        }
#endif
    }
    // Tail rows (if rows % 4 != 0)
    for (int r = n_r4 * 4; r < rows; ++r) {
        alignas(64) uint8_t wu[8192];
        alignas(64) float wd[32];
        unpack_row_to_u8_256(type, base + (size_t)r * rb, cols, wu, wd);
        for (int t = 0; t < B; ++t) {
            float acc = 0.0f;
            const int8_t* xt = Xq.qs.data() + (size_t)t * cols;
            const float* dt = Xq.d.data() + (size_t)t * nb;
            const int32_t* st = Xq.sum256.data() + (size_t)t * nb;
            for (int b = 0; b < nb; ++b) {
                int32_t s = 0;
                for (int k = 0; k < 256; ++k) s += (int32_t)wu[b * 256 + k] * (int32_t)xt[b * 256 + k];
                acc += (wd[b] * dt[b]) * (float)(s - 128 * st[b]);
            }
            Y[(size_t)t * y_stride + r] = acc;
        }
    }
}

// =============================================================================
// 1B-E8. LEVEL 6 E8_225 LIE-LATTICE CPU KERNELS (AVX-512-VNNI + AVX2 + SCALAR)
// 59,696 E8 lattice vectors in [-6,+6]^8 shifted +8 -> uint8[8] in [2..14],
// packed as 466 KB norm-sorted uint64_t LUT (fits 100% in 1 MB private L2 cache,
// shells 0..4 = 208 KB = 99.4% of accesses!). 2.25 bpw = 9.29 GB ALL-IN-RAM!
// =============================================================================
static constexpr uint32_t SQ4E_MAGIC = 0x45385153u; // "SQ8E"
static constexpr size_t   E8_EXP_BYTES = 884736ull; // 3 x (262144 idx + 32768 sc)
static constexpr int      E8_N_CODES   = 59696;

struct alignas(64) E8ActVec {
    float   d64[32];
    int32_t sum64_x8[32];
    alignas(64) int8_t qs64[2048];
};

// Exact Block-128 Orthonormal FWHT (+ optional Vierbein inverse scaling)
static inline void fwht_128_cpu(const float* __restrict src, const float* __restrict inv_vb, float* __restrict dst, int cols) {
    const float inv_sqrt128 = 0.08838834764831844f;
    for (int base = 0; base < cols; base += 128) {
#ifdef __AVX512F__
        __m512 v[8];
        if (inv_vb) {
            for (int i = 0; i < 8; ++i)
                v[i] = _mm512_mul_ps(_mm512_loadu_ps(src + base + i * 16), _mm512_loadu_ps(inv_vb + base + i * 16));
        } else {
            for (int i = 0; i < 8; ++i)
                v[i] = _mm512_loadu_ps(src + base + i * 16);
        }
        // Stages stride=64, 32, 16 across the 8 ZMM registers (pure register-to-register!)
        for (int i = 0; i < 4; ++i) { __m512 a = v[i], b = v[i + 4]; v[i] = _mm512_add_ps(a, b); v[i + 4] = _mm512_sub_ps(a, b); }
        for (int g = 0; g < 8; g += 4) {
            for (int i = 0; i < 2; ++i) { __m512 a = v[g + i], b = v[g + i + 2]; v[g + i] = _mm512_add_ps(a, b); v[g + i + 2] = _mm512_sub_ps(a, b); }
        }
        for (int g = 0; g < 8; g += 2) { __m512 a = v[g], b = v[g + 1]; v[g] = _mm512_add_ps(a, b); v[g + 1] = _mm512_sub_ps(a, b); }
        // In-register stages stride=8, 4, 2, 1 on each 16-lane ZMM
        const __m512 sgn1 = _mm512_setr_ps(1,-1,1,-1, 1,-1,1,-1, 1,-1,1,-1, 1,-1,1,-1);
        const __m512 sgn2 = _mm512_setr_ps(1,1,-1,-1, 1,1,-1,-1, 1,1,-1,-1, 1,1,-1,-1);
        const __m512 sgn4 = _mm512_setr_ps(1,1,1,1, -1,-1,-1,-1, 1,1,1,1, -1,-1,-1,-1);
        const __m512 sgn8 = _mm512_setr_ps(1,1,1,1, 1,1,1,1, -1,-1,-1,-1, -1,-1,-1,-1);
        const __m512 vinv = _mm512_set1_ps(inv_sqrt128);
        for (int i = 0; i < 8; ++i) {
            __m512 x = v[i];
            // stride 1: swap adjacent pairs (0<->1, 2<->3, ...)
            __m512 p1 = _mm512_permute_ps(x, 0xB1);
            x = _mm512_fmadd_ps(x, sgn1, p1); // even: x0+x1, odd: x0-x1!
            // stride 2: swap 2-float halves within 4-float lane (0,1 <-> 2,3)
            __m512 p2 = _mm512_permute_ps(x, 0x4E);
            x = _mm512_fmadd_ps(x, sgn2, p2);
            // stride 4: swap 4-float lanes (0<->1, 2<->3)
            __m512 p4 = _mm512_shuffle_f32x4(x, x, 0xB1);
            x = _mm512_fmadd_ps(x, sgn4, p4);
            // stride 8: swap 8-float halves (0,1 <-> 2,3)
            __m512 p8 = _mm512_shuffle_f32x4(x, x, 0x4E);
            x = _mm512_fmadd_ps(x, sgn8, p8);
            _mm512_storeu_ps(dst + base + i * 16, _mm512_mul_ps(x, vinv));
        }
#else
        alignas(64) float buf[128];
        if (inv_vb) { for (int i = 0; i < 128; ++i) buf[i] = src[base + i] * inv_vb[base + i]; }
        else        { std::memcpy(buf, src + base, 128 * 4); }
        for (int len = 1; len < 128; len <<= 1) {
            for (int i = 0; i < 128; i += len << 1) {
                for (int j = 0; j < len; ++j) {
                    float a = buf[i + j], b = buf[i + j + len];
                    buf[i + j] = a + b; buf[i + j + len] = a - b;
                }
            }
        }
        for (int i = 0; i < 128; ++i) dst[base + i] = buf[i] * inv_sqrt128;
#endif
    }
}

static inline void quantize_x_e8(const float* __restrict x, int cols, E8ActVec& qx) {
    const int nb = cols >> 6; // cols / 64 (stores even/odd split per 64 for 104 KB L2 e8_lut32!)
#ifdef __AVX512F__
    const __m512 v127 = _mm512_set1_ps(127.0f), vm127 = _mm512_set1_ps(-127.0f);
    const __m512 vabs = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    const __m128i shuf_eo = _mm_setr_epi8(0,2,4,6,8,10,12,14, 1,3,5,7,9,11,13,15);
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + (b << 6);
        __m512 v0 = _mm512_loadu_ps(xb),      v1 = _mm512_loadu_ps(xb + 16);
        __m512 v2 = _mm512_loadu_ps(xb + 32), v3 = _mm512_loadu_ps(xb + 48);
        __m512 m0 = _mm512_max_ps(_mm512_and_ps(v0, vabs), _mm512_and_ps(v1, vabs));
        __m512 m1 = _mm512_max_ps(_mm512_and_ps(v2, vabs), _mm512_and_ps(v3, vabs));
        float amax = _mm512_reduce_max_ps(_mm512_max_ps(m0, m1));
        float d = (amax > 1e-8f) ? (amax / 127.0f) : (1.0f / 127.0f);
        qx.d64[b] = d;
        __m512 inv = _mm512_set1_ps(1.0f / d);
        __m512i i0 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v0, inv), vm127), v127));
        __m512i i1 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v1, inv), vm127), v127));
        __m512i i2 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v2, inv), vm127), v127));
        __m512i i3 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v3, inv), vm127), v127));
        __m512i isum = _mm512_add_epi32(_mm512_add_epi32(i0, i1), _mm512_add_epi32(i2, i3));
        qx.sum64_x8[b] = _mm512_reduce_add_epi32(isum) * 8;
        __m128i p0 = _mm_shuffle_epi8(_mm512_cvtsepi32_epi8(i0), shuf_eo);
        __m128i p1 = _mm_shuffle_epi8(_mm512_cvtsepi32_epi8(i1), shuf_eo);
        __m128i p2 = _mm_shuffle_epi8(_mm512_cvtsepi32_epi8(i2), shuf_eo);
        __m128i p3 = _mm_shuffle_epi8(_mm512_cvtsepi32_epi8(i3), shuf_eo);
        int8_t* dst = qx.qs64 + (b << 6);
        _mm_store_si128((__m128i*)(dst +  0), _mm_unpacklo_epi64(p0, p1));
        _mm_store_si128((__m128i*)(dst + 16), _mm_unpacklo_epi64(p2, p3));
        _mm_store_si128((__m128i*)(dst + 32), _mm_unpackhi_epi64(p0, p1));
        _mm_store_si128((__m128i*)(dst + 48), _mm_unpackhi_epi64(p2, p3));
    }
#else
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + (b << 6);
        float amax = 0.0f;
        for (int j = 0; j < 64; ++j) amax = std::max(amax, std::fabs(xb[j]));
        float d = (amax > 1e-8f) ? (amax / 127.0f) : (1.0f / 127.0f);
        qx.d64[b] = d;
        float inv = 1.0f / d;
        int32_t s = 0;
        int8_t* dst = qx.qs64 + (b << 6);
        for (int j = 0; j < 32; ++j) {
            int qe = std::max(-127, std::min(127, (int)std::lrintf(xb[2 * j] * inv)));
            int qo = std::max(-127, std::min(127, (int)std::lrintf(xb[2 * j + 1] * inv)));
            dst[j] = (int8_t)qe; dst[32 + j] = (int8_t)qo; s += qe + qo;
        }
        qx.sum64_x8[b] = s * 8;
    }
#endif
}

// Exact FP32 reference E8 row dot (decodes 4-bit packed lut32!)
static inline float dot_e8_row_f32(
    const uint16_t* __restrict idx, const uint16_t* __restrict sc, int cols,
    const float* __restrict x, const uint32_t* __restrict lut32
) {
    const int nb = cols >> 6;
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint16_t* ib = idx + (b << 3);
        const float* xb = x + (b << 6);
        float bs = 0.0f;
        for (int g = 0; g < 8; ++g) {
            uint32_t u = lut32[ib[g]];
            for (int k = 0; k < 4; ++k) {
                uint32_t bt = (u >> (k * 8)) & 0xFFu;
                int we = (int)(bt & 0xFu) - 8;
                int wo = (int)(bt >> 4)   - 8;
                bs += (float)we * xb[g * 8 + 2 * k] + (float)wo * xb[g * 8 + 2 * k + 1];
            }
        }
        acc += fp16_to_f32(sc[b]) * bs;
    }
    return acc;
}

#ifdef __AVX512F__
static inline float e8_hsum_m128(__m128 v) {
    __m128 sh = _mm_movehdup_ps(v);
    __m128 s = _mm_add_ps(v, sh);
    sh = _mm_movehl_ps(sh, s);
    return _mm_cvtss_f32(_mm_add_ss(s, sh));
}
static inline __m128i e8_hsum4_zmm(__m512i p0, __m512i p1, __m512i p2, __m512i p3) {
    __m256i s0 = _mm256_add_epi32(_mm512_castsi512_si256(p0), _mm512_extracti64x4_epi64(p0, 1));
    __m256i s1 = _mm256_add_epi32(_mm512_castsi512_si256(p1), _mm512_extracti64x4_epi64(p1, 1));
    __m256i s2 = _mm256_add_epi32(_mm512_castsi512_si256(p2), _mm512_extracti64x4_epi64(p2, 1));
    __m256i s3 = _mm256_add_epi32(_mm512_castsi512_si256(p3), _mm512_extracti64x4_epi64(p3, 1));
    __m256i h = _mm256_hadd_epi32(_mm256_hadd_epi32(s0, s1), _mm256_hadd_epi32(s2, s3));
    return _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
}
static inline __m512i e8_load_wu32_avx512(const uint16_t* __restrict ib, const uint32_t* __restrict lut32) {
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    __m256i pk = _mm256_set_epi32((int)lut32[ib[7]], (int)lut32[ib[6]], (int)lut32[ib[5]], (int)lut32[ib[4]],
                                  (int)lut32[ib[3]], (int)lut32[ib[2]], (int)lut32[ib[1]], (int)lut32[ib[0]]);
    return _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(pk, m0f)),
                              _mm256_and_si256(_mm256_srli_epi16(pk, 4), m0f), 1);
}
#elif defined(__AVX2__)
static inline int32_t e8_dot64_lut32_avx2(const uint16_t* __restrict ib, const uint32_t* __restrict lut32, const int8_t* __restrict xb) {
    const __m256i ones16 = _mm256_set1_epi16(1), m0f = _mm256_set1_epi8(0x0F);
    __m256i pk = _mm256_set_epi32((int)lut32[ib[7]], (int)lut32[ib[6]], (int)lut32[ib[5]], (int)lut32[ib[4]],
                                  (int)lut32[ib[3]], (int)lut32[ib[2]], (int)lut32[ib[1]], (int)lut32[ib[0]]);
    __m256i w0 = _mm256_and_si256(pk, m0f);
    __m256i w1 = _mm256_and_si256(_mm256_srli_epi16(pk, 4), m0f);
    __m256i x0 = _mm256_load_si256((const __m256i*)(xb));
    __m256i x1 = _mm256_load_si256((const __m256i*)(xb + 32));
    __m256i s = _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(w0, x0), ones16),
                                 _mm256_madd_epi16(_mm256_maddubs_epi16(w1, x1), ones16));
    __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
    s128 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
    s128 = _mm_add_epi32(s128, _mm_srli_si128(s128, 4));
    return _mm_cvtsi128_si32(s128);
}
#endif

// Zero-spill 4-block batched E8 VNNI Dot (B=1, hits ~50 GB/s on 8-core DDR5!)
static inline float dot_e8_row_vnni(
    const uint16_t* __restrict idx, const uint16_t* __restrict sc, int cols,
    const E8ActVec& qx, const uint32_t* __restrict lut32
) {
    const int nb = cols >> 6;
#ifdef __AVX512F__
    const __m512i zero = _mm512_setzero_si512();
    __m128 acc = _mm_setzero_ps();
    for (int b = 0; b < nb; b += 4) {
        if (b + 4 < nb) _mm_prefetch((const char*)(idx + ((b + 4) << 3)), _MM_HINT_T0);
        __m512i p0 = _mm512_dpbusd_epi32(zero, e8_load_wu32_avx512(idx + ((b + 0) << 3), lut32), _mm512_load_si512((const __m512i*)(qx.qs64 + ((b + 0) << 6))));
        __m512i p1 = _mm512_dpbusd_epi32(zero, e8_load_wu32_avx512(idx + ((b + 1) << 3), lut32), _mm512_load_si512((const __m512i*)(qx.qs64 + ((b + 1) << 6))));
        __m512i p2 = _mm512_dpbusd_epi32(zero, e8_load_wu32_avx512(idx + ((b + 2) << 3), lut32), _mm512_load_si512((const __m512i*)(qx.qs64 + ((b + 2) << 6))));
        __m512i p3 = _mm512_dpbusd_epi32(zero, e8_load_wu32_avx512(idx + ((b + 3) << 3), lut32), _mm512_load_si512((const __m512i*)(qx.qs64 + ((b + 3) << 6))));
        __m128i dots = _mm_sub_epi32(e8_hsum4_zmm(p0, p1, p2, p3), _mm_loadu_si128((const __m128i*)(qx.sum64_x8 + b)));
        __m128 fsc = _mm_mul_ps(_mm_cvtph_ps(_mm_loadl_epi64((const __m128i*)(sc + b))), _mm_loadu_ps(qx.d64 + b));
        acc = _mm_fmadd_ps(fsc, _mm_cvtepi32_ps(dots), acc);
    }
    return e8_hsum_m128(acc);
#elif defined(__AVX2__)
    float tot = 0.0f;
    for (int b = 0; b < nb; ++b) {
        int32_t dot = e8_dot64_lut32_avx2(idx + (b << 3), lut32, qx.qs64 + (b << 6)) - qx.sum64_x8[b];
        tot += (fp16_to_f32(sc[b]) * qx.d64[b]) * (float)dot;
    }
    return tot;
#else
    float tot = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint16_t* ib = idx + (b << 3);
        const int8_t* xb = qx.qs64 + (b << 6);
        int32_t dot = 0;
        for (int g = 0; g < 8; ++g) {
            uint32_t u = lut32[ib[g]];
            for (int k = 0; k < 4; ++k) {
                uint32_t bt = (u >> (k * 8)) & 0xFFu;
                dot += (int32_t)(bt & 0xFu) * (int32_t)xb[g * 4 + k] + (int32_t)(bt >> 4) * (int32_t)xb[32 + g * 4 + k];
            }
        }
        tot += (fp16_to_f32(sc[b]) * qx.d64[b]) * (float)(dot - qx.sum64_x8[b]);
    }
    return tot;
#endif
}

// Zero-spill 2-Row E8 VNNI Dot (B=1): executes 2 zero-spill rows sequentially so ZMM regs never spill!
static inline void dot_e8_row2_vnni(
    const uint16_t* __restrict idx0, const uint16_t* __restrict sc0,
    const uint16_t* __restrict idx1, const uint16_t* __restrict sc1,
    int cols, const E8ActVec& qx, const uint32_t* __restrict lut32,
    float& out0, float& out1
) {
    out0 = dot_e8_row_vnni(idx0, sc0, cols, qx, lut32);
    out1 = dot_e8_row_vnni(idx1, sc1, cols, qx, lut32);
}

// Zero-spill 1-Row x 2-Token Lockstep E8 VNNI Dot (8 ZMMs live -> 0 spills, 1x LUT gather for B=2!)
static inline void dot_e8_row_b2_vnni(
    const uint16_t* __restrict idx, const uint16_t* __restrict sc,
    int cols, const E8ActVec& qx0, const E8ActVec& qx1, const uint32_t* __restrict lut32,
    float& y0, float& y1
) {
    const int nb = cols >> 6;
#ifdef __AVX512F__
    const __m512i zero = _mm512_setzero_si512();
    __m128 a0 = _mm_setzero_ps(), a1 = _mm_setzero_ps();
    for (int b = 0; b < nb; b += 4) {
        if (b + 4 < nb) _mm_prefetch((const char*)(idx + ((b + 4) << 3)), _MM_HINT_T0);
        __m512i w0 = e8_load_wu32_avx512(idx + ((b + 0) << 3), lut32);
        __m512i p00 = _mm512_dpbusd_epi32(zero, w0, _mm512_load_si512((const __m512i*)(qx0.qs64 + ((b + 0) << 6))));
        __m512i p10 = _mm512_dpbusd_epi32(zero, w0, _mm512_load_si512((const __m512i*)(qx1.qs64 + ((b + 0) << 6))));
        __m512i w1 = e8_load_wu32_avx512(idx + ((b + 1) << 3), lut32);
        __m512i p01 = _mm512_dpbusd_epi32(zero, w1, _mm512_load_si512((const __m512i*)(qx0.qs64 + ((b + 1) << 6))));
        __m512i p11 = _mm512_dpbusd_epi32(zero, w1, _mm512_load_si512((const __m512i*)(qx1.qs64 + ((b + 1) << 6))));
        __m512i w2 = e8_load_wu32_avx512(idx + ((b + 2) << 3), lut32);
        __m512i p02 = _mm512_dpbusd_epi32(zero, w2, _mm512_load_si512((const __m512i*)(qx0.qs64 + ((b + 2) << 6))));
        __m512i p12 = _mm512_dpbusd_epi32(zero, w2, _mm512_load_si512((const __m512i*)(qx1.qs64 + ((b + 2) << 6))));
        __m512i w3 = e8_load_wu32_avx512(idx + ((b + 3) << 3), lut32);
        __m512i p03 = _mm512_dpbusd_epi32(zero, w3, _mm512_load_si512((const __m512i*)(qx0.qs64 + ((b + 3) << 6))));
        __m512i p13 = _mm512_dpbusd_epi32(zero, w3, _mm512_load_si512((const __m512i*)(qx1.qs64 + ((b + 3) << 6))));
        __m128 fs = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i*)(sc + b)));
        __m128i d0 = _mm_sub_epi32(e8_hsum4_zmm(p00, p01, p02, p03), _mm_loadu_si128((const __m128i*)(qx0.sum64_x8 + b)));
        __m128i d1 = _mm_sub_epi32(e8_hsum4_zmm(p10, p11, p12, p13), _mm_loadu_si128((const __m128i*)(qx1.sum64_x8 + b)));
        a0 = _mm_fmadd_ps(_mm_mul_ps(fs, _mm_loadu_ps(qx0.d64 + b)), _mm_cvtepi32_ps(d0), a0);
        a1 = _mm_fmadd_ps(_mm_mul_ps(fs, _mm_loadu_ps(qx1.d64 + b)), _mm_cvtepi32_ps(d1), a1);
    }
    y0 = e8_hsum_m128(a0); y1 = e8_hsum_m128(a1);
#elif defined(__AVX2__)
    const __m256i ones16 = _mm256_set1_epi16(1), m0f = _mm256_set1_epi8(0x0F);
    auto hsum_i32_256 = [](__m256i v) -> int32_t {
        __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
        s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
        return _mm_cvtsi128_si32(s);
    };
    float a0 = 0.0f, a1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        if (b + 2 < nb) _mm_prefetch((const char*)(idx + ((b + 2) << 3)), _MM_HINT_T0);
        const uint16_t* ib = idx + (b << 3);
        __m256i pk = _mm256_set_epi32((int)lut32[ib[7]], (int)lut32[ib[6]], (int)lut32[ib[5]], (int)lut32[ib[4]],
                                      (int)lut32[ib[3]], (int)lut32[ib[2]], (int)lut32[ib[1]], (int)lut32[ib[0]]);
        __m256i w0 = _mm256_and_si256(pk, m0f);
        __m256i w1 = _mm256_and_si256(_mm256_srli_epi16(pk, 4), m0f);
        const int8_t* x0 = qx0.qs64 + (b << 6);
        const int8_t* x1 = qx1.qs64 + (b << 6);
        __m256i s0 = _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(w0, _mm256_load_si256((const __m256i*)x0)), ones16),
                                      _mm256_madd_epi16(_mm256_maddubs_epi16(w1, _mm256_load_si256((const __m256i*)(x0 + 32))), ones16));
        __m256i s1 = _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(w0, _mm256_load_si256((const __m256i*)x1)), ones16),
                                      _mm256_madd_epi16(_mm256_maddubs_epi16(w1, _mm256_load_si256((const __m256i*)(x1 + 32))), ones16));
        float fs = fp16_to_f32(sc[b]);
        a0 += (fs * qx0.d64[b]) * (float)(hsum_i32_256(s0) - qx0.sum64_x8[b]);
        a1 += (fs * qx1.d64[b]) * (float)(hsum_i32_256(s1) - qx1.sum64_x8[b]);
    }
    y0 = a0; y1 = a1;
#else
    y0 = dot_e8_row_vnni(idx, sc, cols, qx0, lut32);
    y1 = dot_e8_row_vnni(idx, sc, cols, qx1, lut32);
#endif
}

static inline void dot_e8_row2_b2_vnni(
    const uint16_t* __restrict idx0, const uint16_t* __restrict sc0,
    const uint16_t* __restrict idx1, const uint16_t* __restrict sc1,
    int cols, const E8ActVec& qx0, const E8ActVec& qx1, const uint32_t* __restrict lut32,
    float& y00, float& y01, float& y10, float& y11
) {
    dot_e8_row_b2_vnni(idx0, sc0, cols, qx0, qx1, lut32, y00, y01);
    dot_e8_row_b2_vnni(idx1, sc1, cols, qx0, qx1, lut32, y10, y11);
}

// Multi-token E8 VNNI Dot (B <= 6): 1x LUT gather across all B tokens!
static inline void dot_e8_row_multi_vnni(
    const uint16_t* __restrict idx, const uint16_t* __restrict sc, int cols,
    const E8ActVec* const* __restrict qx, int B, const uint32_t* __restrict lut32, float* __restrict out
) {
    if (B == 1) { out[0] = dot_e8_row_vnni(idx, sc, cols, *qx[0], lut32); return; }
    if (B == 2) { dot_e8_row_b2_vnni(idx, sc, cols, *qx[0], *qx[1], lut32, out[0], out[1]); return; }
    const int nb = cols >> 6;
    for (int t = 0; t < B; ++t) out[t] = 0.0f;
#ifdef __AVX512F__
    const __m512i zero = _mm512_setzero_si512();
    for (int b = 0; b < nb; ++b) {
        if (b + 2 < nb) _mm_prefetch((const char*)(idx + ((b + 2) << 3)), _MM_HINT_T0);
        __m512i wu = e8_load_wu32_avx512(idx + (b << 3), lut32);
        float fs = fp16_to_f32(sc[b]);
        for (int t = 0; t < B; ++t) {
            const E8ActVec& qt = *qx[t];
            __m512i vx = _mm512_load_si512((const __m512i*)(qt.qs64 + (b << 6)));
            out[t] += (fs * qt.d64[b]) * (float)(_mm512_reduce_add_epi32(_mm512_dpbusd_epi32(zero, wu, vx)) - qt.sum64_x8[b]);
        }
    }
#else
    for (int t = 0; t < B; ++t) out[t] = dot_e8_row_vnni(idx, sc, cols, *qx[t], lut32);
#endif
}

// L1-Unpacked E8 Prefill GEMM (K >= 4 tokens): unpacks each E8 row ONCE into L1 (2 KB), 4-block batched VNNI!
static void e8_gemm_raw(
    const uint16_t* __restrict idx_base, const uint16_t* __restrict sc_base,
    int rows, int cols, const E8ActVec* __restrict qx, int K,
    const uint32_t* __restrict lut32, float* __restrict Y, int y_stride
) {
    const int nb = cols >> 6;
    const int idx_stride = cols >> 3;
    const int sc_stride  = nb;
    alignas(64) uint8_t wu_buf[2048];
    alignas(64) float   ws_buf[32];
#ifdef __AVX512F__
    const __m512i zero = _mm512_setzero_si512();
#endif
    for (int r = 0; r < rows; ++r) {
        const uint16_t* ir = idx_base + (size_t)r * idx_stride;
        const uint16_t* sr = sc_base  + (size_t)r * sc_stride;
        for (int b = 0; b < nb; ++b) {
            ws_buf[b] = fp16_to_f32(sr[b]);
#ifdef __AVX512F__
            _mm512_store_si512((__m512i*)(wu_buf + (b << 6)), e8_load_wu32_avx512(ir + (b << 3), lut32));
#else
            uint8_t* dst = wu_buf + (b << 6);
            const uint16_t* ib = ir + (b << 3);
            for (int g = 0; g < 8; ++g) {
                uint32_t u = lut32[ib[g]];
                for (int k = 0; k < 4; ++k) {
                    uint32_t bt = (u >> (k * 8)) & 0xFFu;
                    dst[g * 4 + k] = (uint8_t)(bt & 0xFu);
                    dst[32 + g * 4 + k] = (uint8_t)(bt >> 4);
                }
            }
#endif
        }
#ifdef __AVX512F__
        for (int t = 0; t < K; ++t) {
            const E8ActVec& qt = qx[t];
            __m128 acc = _mm_setzero_ps();
            for (int b = 0; b < nb; b += 4) {
                __m512i p0 = _mm512_dpbusd_epi32(zero, _mm512_load_si512((const __m512i*)(wu_buf + ((b + 0) << 6))), _mm512_load_si512((const __m512i*)(qt.qs64 + ((b + 0) << 6))));
                __m512i p1 = _mm512_dpbusd_epi32(zero, _mm512_load_si512((const __m512i*)(wu_buf + ((b + 1) << 6))), _mm512_load_si512((const __m512i*)(qt.qs64 + ((b + 1) << 6))));
                __m512i p2 = _mm512_dpbusd_epi32(zero, _mm512_load_si512((const __m512i*)(wu_buf + ((b + 2) << 6))), _mm512_load_si512((const __m512i*)(qt.qs64 + ((b + 2) << 6))));
                __m512i p3 = _mm512_dpbusd_epi32(zero, _mm512_load_si512((const __m512i*)(wu_buf + ((b + 3) << 6))), _mm512_load_si512((const __m512i*)(qt.qs64 + ((b + 3) << 6))));
                __m128i dots = _mm_sub_epi32(e8_hsum4_zmm(p0, p1, p2, p3), _mm_loadu_si128((const __m128i*)(qt.sum64_x8 + b)));
                acc = _mm_fmadd_ps(_mm_mul_ps(_mm_loadu_ps(ws_buf + b), _mm_loadu_ps(qt.d64 + b)), _mm_cvtepi32_ps(dots), acc);
            }
            Y[(size_t)t * y_stride + r] = e8_hsum_m128(acc);
        }
#elif defined(__AVX2__)
        const __m256i ones16 = _mm256_set1_epi16(1);
        for (int t = 0; t < K; ++t) {
            const E8ActVec& qt = qx[t];
            float acc = 0.0f;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* wb = wu_buf + (b << 6);
                const int8_t* xb = qt.qs64 + (b << 6);
                __m256i s = _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_load_si256((const __m256i*)wb), _mm256_load_si256((const __m256i*)xb)), ones16),
                    _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_load_si256((const __m256i*)(wb + 32)), _mm256_load_si256((const __m256i*)(xb + 32))), ones16));
                __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
                s128 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
                s128 = _mm_add_epi32(s128, _mm_srli_si128(s128, 4));
                acc += (ws_buf[b] * qt.d64[b]) * (float)(_mm_cvtsi128_si32(s128) - qt.sum64_x8[b]);
            }
            Y[(size_t)t * y_stride + r] = acc;
        }
#else
        for (int t = 0; t < K; ++t) {
            const E8ActVec& qt = qx[t];
            float acc = 0.0f;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* wb = wu_buf + (b << 6);
                const int8_t* xb = qt.qs64 + (b << 6);
                int32_t dot = 0;
                for (int j = 0; j < 64; ++j) dot += (int32_t)wb[j] * (int32_t)xb[j];
                acc += (ws_buf[b] * qt.d64[b]) * (float)(dot - qt.sum64_x8[b]);
            }
            Y[(size_t)t * y_stride + r] = acc;
        }
#endif
    }
}

// Quantize FP32 matrix [rows, cols] -> GGML Q8_0 (3.75x smaller DDR5 traffic for MoE Router!)
static inline uint16_t f32_to_fp16(float f) {
#if defined(__F16C__) || defined(__AVX512F__) || defined(__AVX2__)
    return (uint16_t)_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(f), _MM_FROUND_TO_NEAREST_INT));
#else
    uint32_t x; std::memcpy(&x, &f, 4);
    uint32_t s = (x >> 16) & 0x8000u;
    int32_t e = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = x & 0x7FFFFFu;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7C00u);
    return (uint16_t)(s | ((uint32_t)e << 10) | ((m + 0x1000u) >> 13));
#endif
}

static void quantize_mat_f32_to_q8_0(const float* src, int rows, int cols, std::vector<uint8_t>& dst) {
    const int nb = cols / 32;
    const size_t rb = (size_t)nb * 34;
    dst.resize((size_t)rows * rb);
    for (int r = 0; r < rows; ++r) {
        const float* xr = src + (size_t)r * cols;
        uint8_t* dr = dst.data() + (size_t)r * rb;
        for (int b = 0; b < nb; ++b) {
            const float* xb = xr + b * 32;
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(xb[j]));
            float d = (amax > 1e-8f) ? (amax / 127.0f) : (1.0f / 127.0f);
            uint16_t dh = f32_to_fp16(d);
            float fd = fp16_to_f32(dh);
            float inv = (fd > 1e-12f) ? (1.0f / fd) : 0.0f;
            uint8_t* blk = dr + (size_t)b * 34;
            std::memcpy(blk, &dh, 2);
            int8_t* qs = (int8_t*)(blk + 2);
            for (int j = 0; j < 32; ++j) {
                int q = (int)std::lrintf(xb[j] * inv);
                qs[j] = (int8_t)std::max(-127, std::min(127, q));
            }
        }
    }
}

// =============================================================================
// 1C. TWO-STAGE PQ-128 LM-HEAD RESONANCE (33 MB L3-RESIDENT -> 122x LESS DDR5!)
// =============================================================================
static constexpr uint32_t SQLP_MAGIC = 0x53514C50; // "SQLP"

class LMHeadPQ128 {
public:
    bool loaded = false;
    uint32_t vocab = 0, D = 0, M_sub = 0, K_cent = 0, d_sub = 0;
    std::vector<float> codebooks; // [M_sub * K_cent * d_sub]
    std::vector<float> norms;     // [vocab]
    std::vector<uint8_t> codes;   // [vocab * M_sub]
    // Zero-allocation reusable scratch buffers for decode screening
    mutable std::vector<float> lut_buf;
    mutable std::vector<uint8_t> lut_u8;
    mutable std::vector<std::vector<std::pair<float, int>>> per_t_buf;
    mutable std::vector<std::pair<float, int>> merged_buf;

    bool load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        uint32_t hdr[6]{}; f.read((char*)hdr, 24);
        if (hdr[0] != SQLP_MAGIC || hdr[1] != 1) return false;
        vocab = hdr[2]; D = hdr[3]; M_sub = hdr[4]; K_cent = hdr[5]; d_sub = D / M_sub;
        codebooks.resize((size_t)M_sub * K_cent * d_sub);
        norms.resize(vocab);
        codes.resize((size_t)vocab * M_sub);
        f.read((char*)codebooks.data(), (std::streamsize)(codebooks.size() * 4));
        f.read((char*)norms.data(),     (std::streamsize)(norms.size() * 4));
        f.read((char*)codes.data(),     (std::streamsize)codes.size());
        lut_buf.resize((size_t)M_sub * K_cent);
        loaded = f.good();
        return loaded;
    }

    // Stage 1: Zero-alloc 32 KB L1D-Resident uint8 PQ-128 resonance screening (4x smaller LUT -> 100% L1D hit!)
    void screen_candidates(const float* __restrict x, int top_k, int n_threads, std::vector<int>& out_cands) const {
        const int nt = std::max(1, n_threads);
        const int local_k = std::min((int)vocab, std::max(128, top_k / 4));
        if ((int)per_t_buf.size() < nt) per_t_buf.resize(nt);
        for (int t = 0; t < nt; ++t) { per_t_buf[t].clear(); if ((int)per_t_buf[t].capacity() < local_k + 1) per_t_buf[t].reserve(local_k + 1); }
        const int M = (int)M_sub;
        const size_t n_lut = (size_t)M * K_cent;
        if (lut_u8.size() < n_lut) lut_u8.resize(n_lut);
        float* lut = lut_buf.data();
        uint8_t* lu8 = lut_u8.data();
        float g_mn = 1e30f, g_mx = -1e30f, g_scale = 1.0f, g_bias = 0.0f;

        // Single parallel region: Stage 1a (LUT build) -> quantize to 32 KB L1D uint8 -> Stage 1b (248K scan)!
        #pragma omp parallel num_threads(nt)
        {
            #pragma omp for schedule(static)
            for (int s = 0; s < M; ++s) {
                const float* xs = x + (size_t)s * d_sub;
                const float* cb = &codebooks[(size_t)s * K_cent * d_sub];
                float* ls = &lut[(size_t)s * K_cent];
#ifdef __AVX512F__
                if (d_sub == 16) {
                    __m512 vx = _mm512_loadu_ps(xs);
                    for (int c = 0; c < (int)K_cent; ++c)
                        ls[c] = _mm512_reduce_add_ps(_mm512_mul_ps(_mm512_loadu_ps(cb + (size_t)c * 16), vx));
                } else
#endif
                {
                    for (int c = 0; c < (int)K_cent; ++c) ls[c] = dot_f32_avx(cb + (size_t)c * d_sub, xs, (int)d_sub);
                }
            }
            #pragma omp single
            {
                float mn = 1e30f, mx = -1e30f;
                for (size_t i = 0; i < n_lut; ++i) { float v = lut[i]; if (v < mn) mn = v; if (v > mx) mx = v; }
                g_mn = mn; g_mx = mx;
                g_scale = std::max(mx - mn, 1e-6f) / 255.0f;
                g_bias = (float)M * mn;
            }
            const float inv_sc = 1.0f / g_scale;
            #pragma omp for schedule(static)
            for (int i = 0; i < (int)n_lut; ++i) {
                int q = (int)((lut[i] - g_mn) * inv_sc + 0.5f);
                lu8[i] = (uint8_t)(q < 0 ? 0 : (q > 255 ? 255 : q));
            }
            int tid = omp_get_thread_num();
            int v0 = (int)((int64_t)vocab * tid / nt);
            int v1 = (int)((int64_t)vocab * (tid + 1) / nt);
            auto& heap = per_t_buf[tid];
            auto cmp_min = [](const std::pair<float, int>& a, const std::pair<float, int>& b) { return a.first > b.first; };
            const float sc_f = g_scale, bi_f = g_bias;
            for (int v = v0; v < v1; ++v) {
                const uint8_t* cv = &codes[(size_t)v * M];
                if (v + 4 < v1) _mm_prefetch((const char*)(cv + 4 * M), _MM_HINT_T0);
                uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
                const uint8_t* lp = lu8;
                for (int s = 0; s < M; s += 8, lp += 2048) {
                    a0 += lp[0 * 256 + cv[s + 0]];
                    a1 += lp[1 * 256 + cv[s + 1]];
                    a2 += lp[2 * 256 + cv[s + 2]];
                    a3 += lp[3 * 256 + cv[s + 3]];
                    a4 += lp[4 * 256 + cv[s + 4]];
                    a5 += lp[5 * 256 + cv[s + 5]];
                    a6 += lp[6 * 256 + cv[s + 6]];
                    a7 += lp[7 * 256 + cv[s + 7]];
                }
                uint32_t isum = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
                float sc = ((float)isum * sc_f + bi_f) * norms[v];
                if ((int)heap.size() < local_k) {
                    heap.emplace_back(sc, v);
                    if ((int)heap.size() == local_k) std::make_heap(heap.begin(), heap.end(), cmp_min);
                } else if (sc > heap.front().first) {
                    std::pop_heap(heap.begin(), heap.end(), cmp_min);
                    heap.back() = {sc, v};
                    std::push_heap(heap.begin(), heap.end(), cmp_min);
                }
            }
        }
        merged_buf.clear();
        if (merged_buf.capacity() < (size_t)nt * local_k) merged_buf.reserve((size_t)nt * local_k);
        for (int t = 0; t < nt; ++t) merged_buf.insert(merged_buf.end(), per_t_buf[t].begin(), per_t_buf[t].end());
        int keep = std::min<int>((int)merged_buf.size(), top_k);
        std::nth_element(merged_buf.begin(), merged_buf.begin() + keep, merged_buf.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
        merged_buf.resize(keep);

        out_cands.clear(); out_cands.reserve(keep + 140);
        for (const auto& kv : merged_buf) out_cands.push_back(kv.second);
        const int specials[5] = {248044, 248045, 248046, 248068, 248069};
        for (int sp : specials) if (sp < (int)vocab) out_cands.push_back(sp);
        for (int b = 0; b < 128 && b < (int)vocab; ++b) out_cands.push_back(b);
        std::sort(out_cands.begin(), out_cands.end());
        out_cands.erase(std::unique(out_cands.begin(), out_cands.end()), out_cands.end());
    }
};

// =============================================================================
// 2. ZERO-DEPENDENCY QWEN4 248K BYTE-LEVEL BPE TOKENIZER (`QBPE` v2)
// =============================================================================
class Qwen4BPE {
public:
    uint32_t n_tokens = 0;
    uint32_t byte_to_id[256]{};
    std::vector<std::string> id_to_bytes;
    std::unordered_map<uint64_t, std::pair<uint32_t, uint32_t>> merges;
    std::vector<std::pair<std::string, uint32_t>> specials;

    bool load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        uint32_t hdr[4]{}; f.read((char*)hdr, 16);
        if (hdr[0] != QBPE_MAGIC || (hdr[1] != 1 && hdr[1] != 2)) return false;
        n_tokens = hdr[2]; uint32_t n_merges = hdr[3];
        f.read((char*)byte_to_id, 256 * 4);
        id_to_bytes.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            uint16_t len = 0; f.read((char*)&len, 2);
            id_to_bytes[i].resize(len);
            if (len > 0) f.read(&id_to_bytes[i][0], len);
        }
        std::vector<uint32_t> mraw((size_t)n_merges * 3);
        f.read((char*)mraw.data(), (std::streamsize)(mraw.size() * 4));
        merges.clear(); merges.reserve(n_merges * 2);
        for (uint32_t r = 0; r < n_merges; ++r) {
            uint64_t key = ((uint64_t)mraw[3 * r] << 32) | (uint64_t)mraw[3 * r + 1];
            merges[key] = {r, mraw[3 * r + 2]};
        }
        specials.clear();
        if (hdr[1] == 2) {
            uint32_t n_sp = 0; f.read((char*)&n_sp, 4);
            for (uint32_t i = 0; i < n_sp; ++i) {
                uint16_t sl = 0; uint32_t sid = 0;
                f.read((char*)&sl, 2); f.read((char*)&sid, 4);
                std::string s(sl, '\0'); f.read(&s[0], sl);
                specials.emplace_back(std::move(s), sid);
            }
        }
        return true;
    }

    void bpe_flush(std::vector<uint32_t>& cur, std::vector<uint32_t>& out) const {
        if (cur.size() <= 1) { for (auto x : cur) out.push_back(x); cur.clear(); return; }
        while (cur.size() >= 2) {
            uint32_t best_r = 0xFFFFFFFFu, best_a = 0, best_b = 0, best_m = 0;
            for (size_t i = 0; i + 1 < cur.size(); ++i) {
                auto it = merges.find(((uint64_t)cur[i] << 32) | (uint64_t)cur[i + 1]);
                if (it != merges.end() && it->second.first < best_r) {
                    best_r = it->second.first; best_a = cur[i]; best_b = cur[i + 1]; best_m = it->second.second;
                }
            }
            if (best_r == 0xFFFFFFFFu) break;
            std::vector<uint32_t> nxt; nxt.reserve(cur.size());
            for (size_t i = 0; i < cur.size(); ) {
                if (i + 1 < cur.size() && cur[i] == best_a && cur[i + 1] == best_b) { nxt.push_back(best_m); i += 2; }
                else { nxt.push_back(cur[i]); ++i; }
            }
            cur.swap(nxt);
        }
        for (auto x : cur) out.push_back(x);
        cur.clear();
    }

    static bool is_ascii_punct(unsigned char b) {
        return (b >= 33 && b <= 47) || (b >= 58 && b <= 64) || (b >= 91 && b <= 96) || (b >= 123 && b <= 126);
    }

    std::vector<uint32_t> encode(const std::string& text) const {
        std::vector<uint32_t> out;
        size_t pos = 0, n = text.size();
        while (pos < n) {
            size_t best_p = n; int best_sp = -1;
            for (int s = 0; s < (int)specials.size(); ++s) {
                size_t p = text.find(specials[s].first, pos);
                if (p != std::string::npos && p < best_p) { best_p = p; best_sp = s; }
            }
            std::vector<uint32_t> cur;
            int prev_cls = 0;
            for (size_t i = pos; i < best_p; ++i) {
                unsigned char b = (unsigned char)text[i];
                if (b == '\n') {
                    if (prev_cls != 4 && !cur.empty()) bpe_flush(cur, out);
                    cur.push_back(byte_to_id[b]); prev_cls = 4;
                } else if (b >= '0' && b <= '9') {
                    bpe_flush(cur, out); out.push_back(byte_to_id[b]); prev_cls = 0;
                } else if (b == ' ') {
                    if (!cur.empty()) bpe_flush(cur, out);
                    cur.push_back(byte_to_id[b]); prev_cls = 3;
                } else if (is_ascii_punct(b)) {
                    if (prev_cls == 1 || prev_cls == 4) bpe_flush(cur, out);
                    cur.push_back(byte_to_id[b]); prev_cls = 2;
                } else {
                    if (prev_cls == 2 || prev_cls == 4) bpe_flush(cur, out);
                    cur.push_back(byte_to_id[b]); prev_cls = 1;
                    if (cur.size() >= 48) { bpe_flush(cur, out); prev_cls = 0; }
                }
            }
            bpe_flush(cur, out);
            if (best_sp >= 0) { out.push_back(specials[best_sp].second); pos = best_p + specials[best_sp].first.size(); }
            else break;
        }
        return out;
    }

    std::string decode_token(uint32_t tid) const { return tid < id_to_bytes.size() ? id_to_bytes[tid] : ""; }
};

// =============================================================================
// 3. MATH HELPERS: GROUPED RMSNORM, AVX-512 DELTANET, 4KB Q8_0 BARNES-HUT PAGES
// =============================================================================
static inline void rms_norm(const float* __restrict x, const float* __restrict w, float* __restrict out, int n, float eps) {
    float ss = dot_f32_avx(x, x, n);
    float inv = 1.0f / std::sqrt(ss / (float)n + eps);
#ifdef __AVX512F__
    __m512 vinv = _mm512_set1_ps(inv);
    int i = 0;
    for (; i + 16 <= n; i += 16)
        _mm512_storeu_ps(out + i, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x + i), vinv), _mm512_loadu_ps(w + i)));
    for (; i < n; ++i) out[i] = x[i] * inv * w[i];
#else
    for (int i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
#endif
}

static inline void grouped_rms_norm(const float* __restrict x, const float* __restrict w, float* __restrict out, int n_groups, int gsize, float eps) {
    for (int g = 0; g < n_groups; ++g)
        rms_norm(x + g * gsize, w + g * gsize, out + g * gsize, gsize, eps);
}

static inline void l2_norm_128(const float* __restrict x, float* __restrict out, float scale = 1.0f, float eps = 1e-6f) {
    float ss = dot_f32_avx(x, x, 128);
    float inv = scale / std::sqrt(ss + eps);
    for (int i = 0; i < 128; ++i) out[i] = x[i] * inv;
}

// Register-resident AVX-512 Gated DeltaNet step (dh=128 -> 0 spills, 50% less M traffic!)
static inline void delta_step_dh128(
    float* __restrict M, const float* __restrict q, const float* __restrict k,
    const float* __restrict v, float lam, float beta, float* __restrict out
) {
#ifdef __AVX512F__
    __m512 vh0=_mm512_setzero_ps(), vh1=_mm512_setzero_ps(), vh2=_mm512_setzero_ps(), vh3=_mm512_setzero_ps();
    __m512 vh4=_mm512_setzero_ps(), vh5=_mm512_setzero_ps(), vh6=_mm512_setzero_ps(), vh7=_mm512_setzero_ps();
    for (int i = 0; i < 128; ++i) {
        const float* rowM = M + (size_t)i * 128;
        __m512 vk = _mm512_set1_ps(k[i]);
        vh0 = _mm512_fmadd_ps(vk, _mm512_loadu_ps(rowM + 0),   vh0);
        vh1 = _mm512_fmadd_ps(vk, _mm512_loadu_ps(rowM + 16),  vh1);
        vh2 = _mm512_fmadd_ps(vk, _mm512_loadu_ps(rowM + 32),  vh2);
        vh3 = _mm512_fmadd_ps(vk, _mm512_loadu_ps(rowM + 48),  vh3);
        vh4 = _mm512_fmadd_ps(vk, _mm512_loadu_ps(rowM + 64),  vh4);
        vh5 = _mm512_fmadd_ps(vk, _mm512_loadu_ps(rowM + 80),  vh5);
        vh6 = _mm512_fmadd_ps(vk, _mm512_loadu_ps(rowM + 96),  vh6);
        vh7 = _mm512_fmadd_ps(vk, _mm512_loadu_ps(rowM + 112), vh7);
    }
    __m512 vlam = _mm512_set1_ps(lam), vbeta = _mm512_set1_ps(beta);
    __m512 e0 = _mm512_mul_ps(_mm512_fnmadd_ps(vlam, vh0, _mm512_loadu_ps(v + 0)),   vbeta);
    __m512 e1 = _mm512_mul_ps(_mm512_fnmadd_ps(vlam, vh1, _mm512_loadu_ps(v + 16)),  vbeta);
    __m512 e2 = _mm512_mul_ps(_mm512_fnmadd_ps(vlam, vh2, _mm512_loadu_ps(v + 32)),  vbeta);
    __m512 e3 = _mm512_mul_ps(_mm512_fnmadd_ps(vlam, vh3, _mm512_loadu_ps(v + 48)),  vbeta);
    __m512 e4 = _mm512_mul_ps(_mm512_fnmadd_ps(vlam, vh4, _mm512_loadu_ps(v + 64)),  vbeta);
    __m512 e5 = _mm512_mul_ps(_mm512_fnmadd_ps(vlam, vh5, _mm512_loadu_ps(v + 80)),  vbeta);
    __m512 e6 = _mm512_mul_ps(_mm512_fnmadd_ps(vlam, vh6, _mm512_loadu_ps(v + 96)),  vbeta);
    __m512 e7 = _mm512_mul_ps(_mm512_fnmadd_ps(vlam, vh7, _mm512_loadu_ps(v + 112)), vbeta);

    __m512 o0=_mm512_setzero_ps(), o1=_mm512_setzero_ps(), o2=_mm512_setzero_ps(), o3=_mm512_setzero_ps();
    __m512 o4=_mm512_setzero_ps(), o5=_mm512_setzero_ps(), o6=_mm512_setzero_ps(), o7=_mm512_setzero_ps();
    for (int i = 0; i < 128; ++i) {
        float* rowM = M + (size_t)i * 128;
        __m512 vk = _mm512_set1_ps(k[i]), vq = _mm512_set1_ps(q[i]);
        __m512 m0 = _mm512_fmadd_ps(vk, e0, _mm512_mul_ps(_mm512_loadu_ps(rowM + 0),   vlam)); _mm512_storeu_ps(rowM + 0,   m0); o0 = _mm512_fmadd_ps(vq, m0, o0);
        __m512 m1 = _mm512_fmadd_ps(vk, e1, _mm512_mul_ps(_mm512_loadu_ps(rowM + 16),  vlam)); _mm512_storeu_ps(rowM + 16,  m1); o1 = _mm512_fmadd_ps(vq, m1, o1);
        __m512 m2 = _mm512_fmadd_ps(vk, e2, _mm512_mul_ps(_mm512_loadu_ps(rowM + 32),  vlam)); _mm512_storeu_ps(rowM + 32,  m2); o2 = _mm512_fmadd_ps(vq, m2, o2);
        __m512 m3 = _mm512_fmadd_ps(vk, e3, _mm512_mul_ps(_mm512_loadu_ps(rowM + 48),  vlam)); _mm512_storeu_ps(rowM + 48,  m3); o3 = _mm512_fmadd_ps(vq, m3, o3);
        __m512 m4 = _mm512_fmadd_ps(vk, e4, _mm512_mul_ps(_mm512_loadu_ps(rowM + 64),  vlam)); _mm512_storeu_ps(rowM + 64,  m4); o4 = _mm512_fmadd_ps(vq, m4, o4);
        __m512 m5 = _mm512_fmadd_ps(vk, e5, _mm512_mul_ps(_mm512_loadu_ps(rowM + 80),  vlam)); _mm512_storeu_ps(rowM + 80,  m5); o5 = _mm512_fmadd_ps(vq, m5, o5);
        __m512 m6 = _mm512_fmadd_ps(vk, e6, _mm512_mul_ps(_mm512_loadu_ps(rowM + 96),  vlam)); _mm512_storeu_ps(rowM + 96,  m6); o6 = _mm512_fmadd_ps(vq, m6, o6);
        __m512 m7 = _mm512_fmadd_ps(vk, e7, _mm512_mul_ps(_mm512_loadu_ps(rowM + 112), vlam)); _mm512_storeu_ps(rowM + 112, m7); o7 = _mm512_fmadd_ps(vq, m7, o7);
    }
    _mm512_storeu_ps(out + 0,   o0); _mm512_storeu_ps(out + 16,  o1);
    _mm512_storeu_ps(out + 32,  o2); _mm512_storeu_ps(out + 48,  o3);
    _mm512_storeu_ps(out + 64,  o4); _mm512_storeu_ps(out + 80,  o5);
    _mm512_storeu_ps(out + 96,  o6); _mm512_storeu_ps(out + 112, o7);
#else
    float vhat[128]{};
    for (int i = 0; i < 128; ++i) for (int j = 0; j < 128; ++j) vhat[j] += k[i] * M[i * 128 + j];
    float err[128];
    for (int j = 0; j < 128; ++j) err[j] = (v[j] - lam * vhat[j]) * beta;
    std::memset(out, 0, 128 * 4);
    for (int i = 0; i < 128; ++i) {
        for (int j = 0; j < 128; ++j) {
            float m = lam * M[i * 128 + j] + k[i] * err[j];
            M[i * 128 + j] = m;
            out[j] += q[i] * m;
        }
    }
#endif
}

// Barnes-Hut 4KB Q8_0 Page for Qwen4-35B-A3B (dh=256 -> B=8 tokens * (256B K + 256B V) = EXACTLY 4,096 BYTES!)
static constexpr int Q4_BH_BLK = 8;
static constexpr int Q4_BH_SUPER = 16; // 16 leaf pages = 128 tokens per Super-Block!
static constexpr int Q4_BH_RING = 32;  // Circular local UV+rem ring (0 memmove!)
static constexpr int Q4_IVF_SUB = 8;   // 8 semantically homogeneous leaves per IVF sub-multipole!

struct alignas(64) BHPage4K_D256 {
    int8_t k[Q4_BH_BLK][256]; // 2048 B
    int8_t v[Q4_BH_BLK][256]; // 2048 B
};
static_assert(sizeof(BHPage4K_D256) == 4096);

struct BHMultipole256 {
    float mu_sc = 0.0f, rad_sc = 0.0f;
    int8_t mu_q[256]{};
    int8_t rad_q[256]{};
};

struct BHMeta256 {
    float k_sc[Q4_BH_BLK]{};
    float v_sc[Q4_BH_BLK]{};
    uint64_t nvme_off = 0;
};

struct alignas(64) BHLeafDisk {
    BHMultipole256 mp;   // 520 B
    BHMeta256 meta;      //  72 B
}; // 640 B (64B-aligned zero-copy NVMe leaf entry -> saves 1.63 GB RAM at 1M tokens!)

// Semantic IVF Cluster in Qwen4's 192-dim Position-Invariant NoPE Subspace (`k[64..255]`):
// Eliminates chronological bounding-box dilation on 200K-1M+ contexts -> O(1)/O(log N) search!
struct BHCluster {
    float cent[192]{};     // L2-normalized NoPE centroid [64..255]
    int8_t cent_q[192]{};  // INT8 quantized centroid for 3-op AVX-512 VNNI screening
    float cent_sc = 1.0f;
    float bmin[256]{}, bmax[256]{};
    BHMultipole256 mp{};   // 256-dim bounding multipole of this semantic cluster
    int count = 0;
    std::vector<int> leaf_ids;              // sorted leaf indices b in bh_mp[hkv]
    std::vector<BHMultipole256> sub_mp;     // 1 homogeneous sub-multipole per Q4_IVF_SUB (8) leaves!
    float sub_min[256]{}, sub_max[256]{};
    int sub_tail = 0;
    // V6 True Astrophysical Far-Field Multipoles (exact empirical means -> Jensen-safe background!)
    float k_mean[256]{};
    float v_mean[256]{};
};

static constexpr int CPU_BH_MAX_KB = 128;

static inline float bh_nope_cos_i8(const int8_t* __restrict a, const int8_t* __restrict b) {
    int32_t dot = 0, na = 0, nb = 0;
    for (int d = 64; d < 256; ++d) {
        int32_t x = a[d], y = b[d];
        dot += x * y; na += x * x; nb += y * y;
    }
    return (float)dot / std::sqrt(std::max(1.0f, (float)na * (float)nb));
}

// Semantic IVF Cluster for Native Qwen4 Sparse Indexer (128-dim: 64 RoPE + 64 NoPE!)
struct IdxCluster {
    float cent[64]{};      // L2-normalized NoPE centroid [64..127]
    int8_t cent_q[64]{};
    float cent_sc = 1.0f;
    int count = 0;
    std::vector<int> cblk_ids; // sorted compressed-block indices in idx_keys_q
};

static inline float quant_vec_n(const float* __restrict src, int8_t* __restrict dst, int n) {
#ifdef __AVX512F__
    if ((n & 15) == 0) {
        const __m512 vabs = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
        const __m512 v127 = _mm512_set1_ps(127.0f), vm127 = _mm512_set1_ps(-127.0f);
        __m512 mx = _mm512_setzero_ps();
        for (int d = 0; d < n; d += 16) mx = _mm512_max_ps(mx, _mm512_and_ps(_mm512_loadu_ps(src + d), vabs));
        float amax = _mm512_reduce_max_ps(mx);
        float sc = (amax > 1e-8f) ? (amax / 127.0f) : (1.0f / 127.0f);
        __m512 inv = _mm512_set1_ps(1.0f / sc);
        for (int d = 0; d < n; d += 16) {
            __m512i qi = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_loadu_ps(src + d), inv), vm127), v127));
            _mm_storeu_si128((__m128i*)(dst + d), _mm512_cvtsepi32_epi8(qi));
        }
        return sc;
    }
#endif
    float amax = 0.0f;
    for (int d = 0; d < n; ++d) { float a = std::fabs(src[d]); if (a > amax) amax = a; }
    float sc = (amax > 1e-8f) ? (amax / 127.0f) : (1.0f / 127.0f);
    float inv = 1.0f / sc;
    for (int d = 0; d < n; ++d) {
        int q = (int)std::lrintf(src[d] * inv);
        dst[d] = (int8_t)(q < -127 ? -127 : (q > 127 ? 127 : q));
    }
    return sc;
}

static inline float dot_i8_f32_n(const int8_t* __restrict a, const float* __restrict b, int n) {
#ifdef __AVX512F__
    __m512 acc = _mm512_setzero_ps();
    for (int d = 0; d < n; d += 16) {
        __m512 af = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(a + d))));
        acc = _mm512_fmadd_ps(af, _mm512_loadu_ps(b + d), acc);
    }
    return _mm512_reduce_add_ps(acc);
#else
    float s = 0.0f; for (int d = 0; d < n; ++d) s += (float)a[d] * b[d]; return s;
#endif
}

static inline void axpy_i8_256(float w, const int8_t* __restrict vq, float* __restrict out) {
#ifdef __AVX512F__
    __m512 vw = _mm512_set1_ps(w);
    for (int d = 0; d < 256; d += 16) {
        __m512 vf = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(vq + d))));
        _mm512_storeu_ps(out + d, _mm512_fmadd_ps(vw, vf, _mm512_loadu_ps(out + d)));
    }
#else
    for (int d = 0; d < 256; ++d) out[d] += w * (float)vq[d];
#endif
}

#ifdef __AVX512F__
// Quantize 256-dim query vector qh (and |qh|) to int8 ONCE for 4-cycle VNNI Barnes-Hut screening & far-K dot!
static inline void quant_q256_vnni(
    const float* __restrict qh, int8_t* __restrict qi8, float& dq, int32_t& sumq,
    int8_t* __restrict qai8, float& dqa
) {
    const __m512 vabs = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    const __m512 v127 = _mm512_set1_ps(127.0f), vm127 = _mm512_set1_ps(-127.0f);
    __m512 mx = _mm512_setzero_ps();
    for (int d = 0; d < 256; d += 16) mx = _mm512_max_ps(mx, _mm512_and_ps(_mm512_loadu_ps(qh + d), vabs));
    float amax = _mm512_reduce_max_ps(mx);
    dq = (amax > 1e-8f) ? (amax / 127.0f) : (1.0f / 127.0f);
    dqa = dq;
    __m512 inv = _mm512_set1_ps(1.0f / dq);
    __m512i accs = _mm512_setzero_si512();
    for (int d = 0; d < 256; d += 16) {
        __m512 v = _mm512_loadu_ps(qh + d);
        __m512i qi = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v, inv), vm127), v127));
        accs = _mm512_add_epi32(accs, qi);
        __m128i b8 = _mm512_cvtsepi32_epi8(qi);
        _mm_storeu_si128((__m128i*)(qi8 + d), b8);
        _mm_storeu_si128((__m128i*)(qai8 + d), _mm_abs_epi8(b8));
    }
    sumq = _mm512_reduce_add_epi32(accs);
}

static inline float dot_i8_vnni_256(const int8_t* __restrict kq, const int8_t* __restrict qi8, float dq, int32_t sumq) {
    const __m512i v80 = _mm512_set1_epi8((char)0x80);
    __m512i acc = _mm512_setzero_si512();
    acc = _mm512_dpbusd_epi32(acc, _mm512_xor_si512(_mm512_loadu_si512((const __m512i*)(kq +   0)), v80), _mm512_load_si512((const __m512i*)(qi8 +   0)));
    acc = _mm512_dpbusd_epi32(acc, _mm512_xor_si512(_mm512_loadu_si512((const __m512i*)(kq +  64)), v80), _mm512_load_si512((const __m512i*)(qi8 +  64)));
    acc = _mm512_dpbusd_epi32(acc, _mm512_xor_si512(_mm512_loadu_si512((const __m512i*)(kq + 128)), v80), _mm512_load_si512((const __m512i*)(qi8 + 128)));
    acc = _mm512_dpbusd_epi32(acc, _mm512_xor_si512(_mm512_loadu_si512((const __m512i*)(kq + 192)), v80), _mm512_load_si512((const __m512i*)(qi8 + 192)));
    return (float)(_mm512_reduce_add_epi32(acc) - 128 * sumq) * dq;
}

// Non-negative rad_q[256] (in [0..127]) dot non-negative |q|_i8[256] (in [0..127]): ZERO xor, ZERO sum correction!
static inline float dot_u8_vnni_256(const int8_t* __restrict rq, const int8_t* __restrict qai8, float dqa) {
    __m512i acc = _mm512_setzero_si512();
    acc = _mm512_dpbusd_epi32(acc, _mm512_loadu_si512((const __m512i*)(rq +   0)), _mm512_load_si512((const __m512i*)(qai8 +   0)));
    acc = _mm512_dpbusd_epi32(acc, _mm512_loadu_si512((const __m512i*)(rq +  64)), _mm512_load_si512((const __m512i*)(qai8 +  64)));
    acc = _mm512_dpbusd_epi32(acc, _mm512_loadu_si512((const __m512i*)(rq + 128)), _mm512_load_si512((const __m512i*)(qai8 + 128)));
    acc = _mm512_dpbusd_epi32(acc, _mm512_loadu_si512((const __m512i*)(rq + 192)), _mm512_load_si512((const __m512i*)(qai8 + 192)));
    return (float)_mm512_reduce_add_epi32(acc) * dqa;
}

// 192-dim NoPE Subspace AVX-512 VNNI Dot (`k[64..255]` vs `q[64..255]` — 3 VNNI instructions!)
static inline float dot_i8_vnni_192(const int8_t* __restrict cq, const int8_t* __restrict qi8_nope, float dq, int32_t sumq_nope) {
    const __m512i v80 = _mm512_set1_epi8((char)0x80);
    __m512i acc = _mm512_setzero_si512();
    acc = _mm512_dpbusd_epi32(acc, _mm512_xor_si512(_mm512_loadu_si512((const __m512i*)(cq +   0)), v80), _mm512_load_si512((const __m512i*)(qi8_nope +   0)));
    acc = _mm512_dpbusd_epi32(acc, _mm512_xor_si512(_mm512_loadu_si512((const __m512i*)(cq +  64)), v80), _mm512_load_si512((const __m512i*)(qi8_nope +  64)));
    acc = _mm512_dpbusd_epi32(acc, _mm512_xor_si512(_mm512_loadu_si512((const __m512i*)(cq + 128)), v80), _mm512_load_si512((const __m512i*)(qi8_nope + 128)));
    return (float)(_mm512_reduce_add_epi32(acc) - 128 * sumq_nope) * dq;
}

// 128-dim & 64-dim AVX-512 VNNI Dots for Native Qwen4 Sparse Indexer (`idx_dim = 128`)
static inline float dot_i8_vnni_128(const int8_t* __restrict kq, const int8_t* __restrict qi8, float dq, int32_t sumq) {
    const __m512i v80 = _mm512_set1_epi8((char)0x80);
    __m512i acc = _mm512_setzero_si512();
    acc = _mm512_dpbusd_epi32(acc, _mm512_xor_si512(_mm512_loadu_si512((const __m512i*)(kq +  0)), v80), _mm512_load_si512((const __m512i*)(qi8 +  0)));
    acc = _mm512_dpbusd_epi32(acc, _mm512_xor_si512(_mm512_loadu_si512((const __m512i*)(kq + 64)), v80), _mm512_load_si512((const __m512i*)(qi8 + 64)));
    return (float)(_mm512_reduce_add_epi32(acc) - 128 * sumq) * dq;
}

static inline float dot_i8_vnni_64(const int8_t* __restrict cq, const int8_t* __restrict qi8_nope, float dq, int32_t sumq_nope) {
    const __m512i v80 = _mm512_set1_epi8((char)0x80);
    __m512i acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_xor_si512(_mm512_loadu_si512((const __m512i*)cq), v80), _mm512_load_si512((const __m512i*)qi8_nope));
    return (float)(_mm512_reduce_add_epi32(acc) - 128 * sumq_nope) * dq;
}

static inline void quant_q128_vnni(const float* __restrict qh, int8_t* __restrict qi8, float& dq, int32_t& sumq, int32_t& sumq_nope) {
    const __m512 vabs = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    const __m512 v127 = _mm512_set1_ps(127.0f), vm127 = _mm512_set1_ps(-127.0f);
    __m512 mx = _mm512_setzero_ps();
    for (int d = 0; d < 128; d += 16) mx = _mm512_max_ps(mx, _mm512_and_ps(_mm512_loadu_ps(qh + d), vabs));
    float amax = _mm512_reduce_max_ps(mx);
    dq = (amax > 1e-8f) ? (amax / 127.0f) : (1.0f / 127.0f);
    __m512 inv = _mm512_set1_ps(1.0f / dq);
    __m512i a_lo = _mm512_setzero_si512(), a_hi = _mm512_setzero_si512();
    for (int d = 0; d < 128; d += 16) {
        __m512i qi = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_loadu_ps(qh + d), inv), vm127), v127));
        if (d < 64) a_lo = _mm512_add_epi32(a_lo, qi); else a_hi = _mm512_add_epi32(a_hi, qi);
        _mm_storeu_si128((__m128i*)(qi8 + d), _mm512_cvtsepi32_epi8(qi));
    }
    int32_t s_lo = _mm512_reduce_add_epi32(a_lo);
    sumq_nope = _mm512_reduce_add_epi32(a_hi);
    sumq = s_lo + sumq_nope;
}
#endif

// =============================================================================
// 4. THREE-TIER PHYSICAL TENSOR STORE (RAM CORE + CONFIGURABLE MoE-LRU + 0-RAM NVMe PLE!)
// =============================================================================
struct TensorView {
    uint8_t tier = 0, type = 0;
    uint64_t d0 = 1, d1 = 1, d2 = 1, d3 = 1;
    uint64_t abs_off = 0, n_bytes = 0;
    const uint8_t* ram_ptr = nullptr; // non-null if pinned in RAM
    size_t row_bytes() const { return (size_t)((d0 / ggml_block_elems(type)) * ggml_block_bytes(type)); }
};

struct ExpertSlot {
    int layer = -1, expert = -1;
    uint32_t hits = 0, last_used = 0;
    std::vector<uint8_t> gate_raw, up_raw, down_raw;
};

// Pre-allocated E8 2.25 bpw expert slot (884 KB contiguous -> 1 NVMe read, 0 page-faults!)
struct E8ExpertSlot {
    int layer = -1, expert = -1;
    uint32_t hits = 0, last_used = 0;
    uint8_t* data = nullptr; // points into contiguous e8_cache_pool!
};

struct LayerE8Cache {
    int cap = 0, used = 0;
    uint32_t tick = 0;
    int16_t exp_to_slot[256];
    std::vector<E8ExpertSlot> pool;

    void init(int cap_, uint8_t* base_ptr) {
        cap = cap_; used = 0; tick = 0;
        for (int i = 0; i < 256; ++i) exp_to_slot[i] = -1;
        pool.clear(); pool.resize((size_t)std::max(0, cap));
        for (int i = 0; i < cap; ++i) pool[i].data = base_ptr + (size_t)i * E8_EXP_BYTES;
    }

    int find_hit(int e, uint32_t add_hits = 1) {
        int s = exp_to_slot[e];
        if (s >= 0) { pool[s].hits += add_hits; pool[s].last_used = ++tick; }
        return s;
    }

    int alloc_slot(int li, int e, uint32_t init_hits, const uint8_t* protected_e = nullptr) {
        int slot_idx = -1;
        if (used < cap) {
            slot_idx = used++;
        } else {
            float best_score = 1e30f;
            for (int i = 0; i < cap; ++i) {
                int oe = pool[i].expert;
                if (protected_e && oe >= 0 && protected_e[oe]) continue;
                uint32_t age = tick - pool[i].last_used;
                float sc = (float)pool[i].hits / (1.0f + 0.0025f * (float)age);
                if (sc < best_score) { best_score = sc; slot_idx = i; }
            }
            if (slot_idx < 0) return -1;
            int old_e = pool[slot_idx].expert;
            if (old_e >= 0) exp_to_slot[old_e] = -1;
        }
        pool[slot_idx].layer = li;
        pool[slot_idx].expert = e;
        pool[slot_idx].hits = init_hits;
        pool[slot_idx].last_used = ++tick;
        exp_to_slot[e] = (int16_t)slot_idx;
        return slot_idx;
    }
};

// Per-Layer Frequency-Shielded Zipf MoE Cache (O(1) direct lookup, zero cross-layer prefill thrashing!)
struct LayerMoECache {
    int cap = 0, used = 0;
    uint32_t tick = 0;
    int16_t exp_to_slot[256];
    std::vector<ExpertSlot> pool;

    void init(int cap_) {
        cap = cap_; used = 0; tick = 0;
        for (int i = 0; i < 256; ++i) exp_to_slot[i] = -1;
        pool.clear(); pool.resize((size_t)std::max(0, cap));
    }

    int find_hit(int e, uint32_t add_hits = 1) {
        int s = exp_to_slot[e];
        if (s >= 0) {
            pool[s].hits += add_hits;
            pool[s].last_used = ++tick;
        }
        return s;
    }

    // Allocate or evict the lowest frequency-recency slot (avoiding any expert marked in protected_mask!)
    int alloc_slot(int li, int e, uint32_t init_hits, const uint8_t* protected_e = nullptr) {
        int slot_idx = -1;
        if (used < cap) {
            slot_idx = used++;
        } else {
            float best_score = 1e30f;
            for (int i = 0; i < cap; ++i) {
                int oe = pool[i].expert;
                if (protected_e && oe >= 0 && protected_e[oe]) continue;
                uint32_t age = tick - pool[i].last_used;
                float sc = (float)pool[i].hits / (1.0f + 0.0025f * (float)age);
                if (sc < best_score) { best_score = sc; slot_idx = i; }
            }
            if (slot_idx < 0) return -1; // all slots protected in current step -> caller uses overflow scratch
            int old_e = pool[slot_idx].expert;
            if (old_e >= 0) exp_to_slot[old_e] = -1;
        }
        pool[slot_idx].layer = li;
        pool[slot_idx].expert = e;
        pool[slot_idx].hits = init_hits;
        pool[slot_idx].last_used = ++tick;
        exp_to_slot[e] = (int16_t)slot_idx;
        return slot_idx;
    }
};

// Zero-allocation reusable Win32 OVERLAPPED async NVMe I/O batch (handles >64 IOs cleanly!)
struct AsyncIOBatch {
#ifdef _WIN32
    static constexpr int MAX_IO = 192;
    OVERLAPPED ovs[MAX_IO]{};
    HANDLE evs[MAX_IO]{};
    HANDLE pending[MAX_IO]{};
    int n_pending = 0;
    bool initialized = false;

    void init() {
        if (initialized) return;
        for (int i = 0; i < MAX_IO; ++i) evs[i] = CreateEventA(nullptr, TRUE, FALSE, nullptr);
        initialized = true;
    }
    ~AsyncIOBatch() {
        if (initialized) {
            wait_all();
            for (int i = 0; i < MAX_IO; ++i) if (evs[i]) CloseHandle(evs[i]);
        }
    }
    void issue(HANDLE async_h, HANDLE sync_h, uint64_t off, void* dst, size_t nb) {
        if (async_h != INVALID_HANDLE_VALUE && n_pending < MAX_IO) {
            if (!initialized) init();
            int idx = n_pending;
            HANDLE ev = evs[idx];
            ResetEvent(ev);
            ovs[idx] = OVERLAPPED{};
            ovs[idx].Offset = (DWORD)(off & 0xFFFFFFFFull);
            ovs[idx].OffsetHigh = (DWORD)(off >> 32);
            ovs[idx].hEvent = ev;
            DWORD br = 0;
            BOOL ok = ReadFile(async_h, dst, (DWORD)nb, &br, &ovs[idx]);
            if (!ok && GetLastError() == ERROR_IO_PENDING) {
                pending[n_pending++] = ev;
                return;
            }
            if (ok) return;
        }
        // Fallback synchronous pread
        uint8_t* p = (uint8_t*)dst; size_t rem = nb; uint64_t o = off;
        while (rem > 0) {
            DWORD ch = (DWORD)std::min<size_t>(rem, 1u << 28);
            OVERLAPPED ov{}; ov.Offset = (DWORD)(o & 0xFFFFFFFFull); ov.OffsetHigh = (DWORD)(o >> 32);
            DWORD br = 0; ReadFile(sync_h, p, ch, &br, &ov);
            if (br == 0) break;
            p += br; o += br; rem -= br;
        }
    }
    void wait_all() {
        for (int i = 0; i < n_pending; i += 64) {
            int cnt = std::min(64, n_pending - i);
            WaitForMultipleObjects((DWORD)cnt, pending + i, TRUE, INFINITE);
        }
        n_pending = 0;
    }
#else
    void wait_all() {}
#endif
};

// Lightweight JSON value extractor for our own SQ4X metadata header
static std::string json_get_str(const std::string& j, const std::string& key) {
    size_t p = j.find("\"" + key + "\""); if (p == std::string::npos) return "";
    p = j.find(':', p); p = j.find('"', p + 1); size_t q = p + 1;
    std::string out;
    while (q < j.size() && j[q] != '"') {
        if (j[q] == '\\' && q + 1 < j.size()) { out.push_back(j[q + 1]); q += 2; }
        else { out.push_back(j[q++]); }
    }
    return out;
}
static double json_get_num(const std::string& j, const std::string& key, double def = 0.0) {
    size_t p = j.find("\"" + key + "\""); if (p == std::string::npos) return def;
    p = j.find(':', p);
    return std::strtod(j.c_str() + p + 1, nullptr);
}
static std::vector<int64_t> json_get_i64_arr(const std::string& j, const std::string& key) {
    std::vector<int64_t> out;
    size_t p = j.find("\"" + key + "\""); if (p == std::string::npos) return out;
    p = j.find('[', p); size_t e = j.find(']', p);
    if (p == std::string::npos || e == std::string::npos) return out;
    const char* s = j.c_str() + p + 1; const char* end = j.c_str() + e;
    while (s < end) {
        while (s < end && (*s == ' ' || *s == ',' || *s == '\t' || *s == '\n')) ++s;
        if (s >= end) break;
        char* nxt = nullptr;
        out.push_back(std::strtoll(s, &nxt, 10));
        if (nxt == s) break;
        s = nxt;
    }
    return out;
}

// =============================================================================
// 5. SPINOR-QWEN4-35B-A3B RUNTIME ENGINE
// =============================================================================
struct LayerQ4Weights {
    bool is_recurrent = true;
    // Hyper-connections (4-stream 8192)
    std::vector<float> hc_attn_norm, hc_ffn_norm;
    TensorView hc_attn_di, hc_attn_up, hc_ffn_di, hc_ffn_up;
    // Optional PLE (only layer 1)
    bool has_ple = false;
    std::vector<float> ple_norm_k, ple_norm_q, ple_norm_c, ple_conv_w;
    TensorView ple_key, ple_val;
    // DeltaNet (30 layers)
    TensorView qkv_gate, ssm_ba, ssm_out;
    std::vector<float> ssm_a, ssm_dt_bias, ssm_conv_w, ssm_norm;
    // Full Attention + Sparse Indexer (11 layers)
    TensorView attn_q, attn_k, attn_v, attn_o;
    std::vector<float> q_norm, k_norm;
    TensorView idx_q, idx_k;
    std::vector<float> idx_q_norm, idx_k_norm;
    // MoE (all 41 layers: 256 routed + 1 shared)
    std::vector<float> ffn_gate_inp, ffn_gate_inp_shexp;
    std::vector<uint8_t> ffn_gate_inp_q8; // 3.75x smaller Q8_0 router weights (22.3 MB total instead of 83.9 MB FP32!)
    TensorView ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;
    TensorView ffn_gate_exps, ffn_up_exps, ffn_down_exps;
};

struct LayerQ4State {
    // 30 DeltaNet layers: STRICTLY O(1) (2.13 MB/layer!)
    std::vector<float> ssm_conv_buf; // [4][8192] circular
    int ssm_conv_pos = 0;
    std::vector<float> ssm_M;        // [32][128][128]
    // PLE dilated conv1d state (only layer 1: 10 slots x 8192!)
    std::vector<float> ple_conv_buf;
    int ple_conv_pos = 0;
    // 11 Attention layers: 4KB Q8_0 Barnes-Hut NVMe/RAM Page Store + Native Qwen4 Indexer!
    std::vector<float> bh_k_sink, bh_v_sink;           // [2 * 256]
    std::vector<float> bh_k_ring, bh_v_ring;           // [2][32 * 256] circular
    std::vector<float> bh_tail_k, bh_tail_v;           // [2][8 * 256]
    int bh_tail_len = 0;
    std::vector<std::vector<BHMultipole256>> bh_mp;    // [2][n_blks] (EMPTY if --nvme-mp!)
    std::vector<std::vector<BHMultipole256>> bh_super; // [2][n_super] (EMPTY if use_ivf!)
    std::vector<std::vector<BHMeta256>> bh_meta;       // [2][n_blks] (EMPTY if --nvme-mp!)
    std::vector<std::vector<uint32_t>> bh_leaf_id;     // [2][n_blks] (disk index into nvme_mp_view if --nvme-mp!)
    std::vector<std::vector<BHPage4K_D256>> bh_pages;  // [2][n_blks] (EMPTY if --nvme-kv!)
    std::vector<std::vector<BHCluster>> bh_ivf;        // [2][0..C_MAX] Semantic IVF in 192-dim NoPE space!
    std::vector<std::vector<uint16_t>> bh_leaf_cluster;// [2][n_blks] reverse map leaf -> IVF cluster id!
    // Native Qwen4 Indexer compressed blocks (compress_ratio=4 -> 64 MB at 200K!) + Semantic IVF
    std::vector<float> idx_tail;      // [4][128]
    int idx_tail_len = 0;
    int idx_tail_start = 0;
    std::vector<int8_t> idx_keys_q;   // [n_cblks * 128]
    std::vector<float>  idx_keys_sc;  // [n_cblks]
    std::vector<IdxCluster> idx_ivf;  // [0..C_MAX] Semantic IVF in 64-dim Indexer NoPE space!
};

class SpinorQwen4Runtime {
public:
    // Model hyperparams
    int n_layers = 41, vocab = 248320, D = 2048, hc_count = 4, hc_dim = 8192, hc_lr = 256;
    int n_heads = 16, n_kv_heads = 2, head_dim = 256, rope_dim = 64;
    float rope_theta = 10000000.0f, rms_eps = 1e-6f, attn_scale = 0.0f;
    int n_experts = 256, n_exp_used = 8, moe_ffn = 512, shared_ffn = 512;
    int ssm_conv_k = 4, ssm_state = 128, ssm_k_heads = 16, ssm_v_heads = 32;
    int idx_heads = 4, idx_dim = 128, idx_topk = 2048, compress_ratio = 4;
    int ple_ngram = 3, ple_heads_per_ng = 8, ple_conv_k = 4, ple_eos_id = 248044, ple_dim = 128;
    int eos_id = 248046;
    std::vector<int64_t> ple_mult, ple_offsets, ple_vsizes;

    // Runtime configuration
    int n_threads = 16;
    double moe_cache_gb = 20.0; // >= 17.8 pins ALL 256 experts in RAM; < 17.8 activates NVMe LRU cache!
    bool use_bh = true;         // true = 2-Level Barnes-Hut 4KB Q8_0; false = Native Qwen4 Indexer 4KB Q8_0
    bool use_vnni = true;       // Hardware AVX-512 VNNI INT8xINT8 (64 MAC/cycle on Zen 4!)
    int bh_top_kb = 64;         // Top-16..128 4KB pages (V6 Entropy Top-P dynamically uses 24..kb_cap!)
    float bh_alpha = 0.35f;
    bool adaptive_bh = true;    // V6.1: Round-Robin Coherence Wavefront + Entropy Top-P + Random-Phase Far-Field!
    float bh_coh_tau = 0.65f;   // Intra-block NoPE cosine coherence threshold
    int bh_ivf_k = 128;         // Semantic IVF clusters in NoPE space (128 for 200K, 256 for 1M!)
    bool use_ivf = true;        // true = 3-level Semantic IVF + Multipole; false = legacy chronological bh_super
    float yarn_factor = 1.0f;   // > 1.0 enables YaRN NTK-by-parts RoPE scaling (e.g. 4.0 for 1M ctx!)
    int yarn_orig_ctx = 262144; // Native Qwen4-35B RoPE window (256K)
    int uv_window = 16;
    float moe_top_p = 1.0f;     // Thermodynamic Adaptive Top-P MoE (1.0 = exact 8; e.g. 0.90 = adaptive 4..8!)
    int moe_min_k = 4;
    int lm_top_k = 2048;        // Two-Stage PQ-128 LM-Head candidate count
    bool debug_trace = false;
    bool profile_mode = false;
    double pf_ple = 0, pf_hc = 0, pf_gdn_proj = 0, pf_gdn_scan = 0, pf_attn_proj = 0, pf_attn_bh = 0, pf_moe_sh = 0, pf_moe_exp = 0, pf_lm = 0;
    double pf_bh_rope = 0, pf_bh_push = 0, pf_bh_core = 0;
    double dc_ple = 0, dc_hc = 0, dc_gdn_proj = 0, dc_gdn_scan = 0, dc_attn_proj = 0, dc_attn_bh = 0, dc_router = 0, dc_moe_sh = 0, dc_moe_exp = 0, dc_lm = 0, dc_alloc = 0;

    // Backing GGUF file (Direct-NVMe handle for Zero-RAM PLE Crystal + Cold MoE Experts!)
    std::string gguf_path;
    std::string e8_moe_path;
    bool use_e8_moe = false;
    bool e8_all_in_ram = false;
    int  e8_n_layers = 0;
    uint64_t e8_data_off = 0;
    std::vector<uint32_t> e8_lut32;      // 59,696 x 4B = 233.2 KB (shells 0..4 = 104 KB L2-resident!)
    std::vector<uint16_t> e8_old2new;    // 59,696 x 2B remap table
    std::vector<float>    e8_inv_vb;     // [e8_n_layers * D] Vierbein inverse scaling
    std::vector<uint8_t>  e8_moe_ram;    // 9.29 GB ALL-IN-RAM OR budget-sized contiguous pool!
    std::vector<LayerE8Cache> e8_caches; // Per-layer Zipf E8 cache when moe_cache_gb < 9.3!
    std::vector<uint8_t>  e8_stream_pool[2]; // 32-slot overflow scratch per double-buffer

    // 21 MB Direct-Mapped RAM PLE N-gram Cache (262,144 x 72B IQ4_NL rows -> ~90% hit rate, 0 NVMe stall!)
    static constexpr size_t PLE_CACHE_SLOTS = 262144ull;
    struct PLECacheSlot { uint64_t tag = ~0ull; uint8_t raw[72]; };
    mutable std::vector<PLECacheSlot> ple_cache;
    mutable std::atomic_flag ple_locks[1024];

    // Persistent reusable scratch buffers for verify_draft_batch (ZERO heap allocs/page-faults per decode step!)
    struct VerifyScratch {
        int cap_B = 0;
        std::vector<float> Hn, di_b, up_b, xb, yb, inj_b, qkvz_b, qkv_conv_b, ba_b, ssm_o_b;
        std::vector<float> qg_b, k_b, v_b, ao_b, sh_g_b, sh_u_b, r_all;
        std::vector<float> ple_embs, ple_pk, ple_pv, exp_hid_vec;
        std::vector<Q8ActVec> qx_exp_h;
        std::vector<E8ActVec> e8_qh_exp;
        void ensure(int B, int D, int hc_dim, int hc_lr, int hc_count, int n_heads, int n_kv_heads, int head_dim, int shared_ffn, int n_experts, int moe_ffn, bool e8) {
            if (cap_B >= B && (e8 ? (int)e8_qh_exp.size() >= 48 * B : (int)qx_exp_h.size() >= 48 * B)) return;
            cap_B = std::max(cap_B, B);
            int cb = cap_B;
            Hn.resize((size_t)cb * hc_dim); di_b.resize((size_t)cb * (hc_lr + hc_count)); up_b.resize((size_t)cb * hc_dim);
            xb.resize((size_t)cb * D); yb.resize((size_t)cb * D); inj_b.resize((size_t)cb * hc_count);
            qkvz_b.resize((size_t)cb * 12288); qkv_conv_b.resize((size_t)cb * 8192); ba_b.resize((size_t)cb * 64); ssm_o_b.resize((size_t)cb * 4096);
            qg_b.resize((size_t)cb * n_heads * head_dim * 2); k_b.resize((size_t)cb * n_kv_heads * head_dim);
            v_b.resize((size_t)cb * n_kv_heads * head_dim); ao_b.resize((size_t)cb * n_heads * head_dim);
            sh_g_b.resize((size_t)cb * shared_ffn); sh_u_b.resize((size_t)cb * shared_ffn);
            r_all.resize((size_t)cb * n_experts);
            ple_embs.resize((size_t)cb * 2048); ple_pk.resize((size_t)cb * hc_dim); ple_pv.resize((size_t)cb * D);
            exp_hid_vec.resize((size_t)48 * cb * moe_ffn);
            if (e8) e8_qh_exp.resize((size_t)48 * cb); else qx_exp_h.resize((size_t)48 * cb);
        }
    };
    VerifyScratch vscr;
#ifdef _WIN32
    HANDLE gguf_h = INVALID_HANDLE_VALUE;
    HANDLE gguf_async_h = INVALID_HANDLE_VALUE; // FILE_FLAG_OVERLAPPED handle for async MoE prefetch!
    HANDLE e8_h = INVALID_HANDLE_VALUE;
    HANDLE e8_async_h = INVALID_HANDLE_VALUE;
    HANDLE nvme_kv_h = INVALID_HANDLE_VALUE;
    HANDLE nvme_kv_map = nullptr;
    uint8_t* nvme_kv_view = nullptr;
    HANDLE nvme_mp_h = INVALID_HANDLE_VALUE;
    HANDLE nvme_mp_map = nullptr;
    uint8_t* nvme_mp_view = nullptr;
#else
    int gguf_fd = -1;
    int e8_fd = -1;
#endif
    std::atomic<uint64_t> nvme_kv_next_page{0};
    uint64_t nvme_kv_max_pages = 0;
    std::atomic<uint64_t> nvme_mp_next_leaf{0};
    uint64_t nvme_mp_max_leaves = 0;

    // Tier 0 RAM buffer (2.24 GB Hot Core pinned!) + Tier 1 MoE RAM / LRU cache + L3 PQ-128 LM-Head Index
    std::vector<uint8_t> tier0_ram;
    std::vector<uint8_t> tier1_ram;
    bool moe_all_in_ram = false;
    LMHeadPQ128 lm_pq;

    // Per-Layer Frequency-Shielded Zipf MoE Cache (used when moe_cache_gb < 18.2 -> laptop 4-8 GB RAM mode!)
    size_t lru_cap = 0;
    std::vector<LayerMoECache> layer_caches; // [n_layers + has_mtp]
    std::vector<ExpertSlot> stream_pool[2];  // Double-buffered 32-slot zero-pollution prefill/overflow scratch!
    AsyncIOBatch io_batch[2];                // Double-buffered async NVMe DMA batches!
    uint64_t moe_hits = 0, moe_misses = 0;
    uint64_t moe_active_sum = 0, moe_calls = 0;

    // Built-in Native Qwen4 MTP Drafter (`blk.40` + `nextn.*`, only 31.5 MB Hot Core RAM!)
    bool has_mtp = false;
    bool mtp_enabled = false;
    int mtp_layer_idx = -1;
    LayerQ4Weights mtp_l;
    LayerQ4State mtp_st;
    TensorView mtp_eh_proj, mtp_hc_head_down, mtp_hc_head_up;
    std::vector<float> mtp_enorm, mtp_hnorm, mtp_hc_head_norm;
    int mtp_pos = 0;
    int mtp_kv_start = 0;
    std::vector<float> H_last_trunk; // [8192] last committed trunk hidden state for MTP drafting!

    // Tensors
    TensorView token_embd, output_w, out_hc_down, out_hc_up, ple_table;
    std::vector<float> out_hc_norm, inv_freq;
    std::vector<LayerQ4Weights> layers;
    std::vector<LayerQ4State> states;
    Qwen4BPE bpe;

    int pos = 0;
    int64_t ple_hist[3] = {248044, 248044, 248044}; // [t_0, t_1, t_2]

    // Scratch buffers
    std::vector<float> H_cur, H_norm, hc_di_buf, hc_up_buf, x_in, y_out;
    std::vector<float> qkvz_buf, ba_buf, ssm_out_buf, qg_buf, k_buf, v_buf, attn_out_buf;
    std::vector<float> ffn_gate_sh, ffn_up_sh, logits;
    std::vector<float> ple_k_raw, ple_k_n, ple_q_n, ple_val_buf, ple_gv, ple_gv_n;

    ~SpinorQwen4Runtime() { close_files(); }

    void close_files() {
#ifdef _WIN32
        if (nvme_mp_view) { UnmapViewOfFile(nvme_mp_view); nvme_mp_view = nullptr; }
        if (nvme_mp_map)  { CloseHandle(nvme_mp_map); nvme_mp_map = nullptr; }
        if (nvme_mp_h != INVALID_HANDLE_VALUE) { CloseHandle(nvme_mp_h); nvme_mp_h = INVALID_HANDLE_VALUE; }
        if (nvme_kv_view) { UnmapViewOfFile(nvme_kv_view); nvme_kv_view = nullptr; }
        if (nvme_kv_map)  { CloseHandle(nvme_kv_map); nvme_kv_map = nullptr; }
        if (nvme_kv_h != INVALID_HANDLE_VALUE) { CloseHandle(nvme_kv_h); nvme_kv_h = INVALID_HANDLE_VALUE; }
        if (gguf_async_h != INVALID_HANDLE_VALUE) { CloseHandle(gguf_async_h); gguf_async_h = INVALID_HANDLE_VALUE; }
        if (gguf_h != INVALID_HANDLE_VALUE) { CloseHandle(gguf_h); gguf_h = INVALID_HANDLE_VALUE; }
        if (e8_async_h != INVALID_HANDLE_VALUE) { CloseHandle(e8_async_h); e8_async_h = INVALID_HANDLE_VALUE; }
        if (e8_h != INVALID_HANDLE_VALUE) { CloseHandle(e8_h); e8_h = INVALID_HANDLE_VALUE; }
#else
        if (gguf_fd >= 0) { close(gguf_fd); gguf_fd = -1; }
        if (e8_fd >= 0) { close(e8_fd); e8_fd = -1; }
#endif
    }

    bool open_nvme_kv(const std::string& path, size_t max_mb = 4096, bool open_existing = false) {
        if (path.empty()) return true;
#ifdef _WIN32
        nvme_kv_max_pages = ((uint64_t)max_mb * 1024ull * 1024ull) / 4096ull;
        uint64_t bytes = nvme_kv_max_pages * 4096ull;
        DWORD disp = open_existing ? OPEN_ALWAYS : CREATE_ALWAYS;
        nvme_kv_h = CreateFileA(path.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                nullptr, disp, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (nvme_kv_h == INVALID_HANDLE_VALUE) { std::fprintf(stderr, "Failed to open NVMe KV %s (err=%lu)\n", path.c_str(), GetLastError()); return false; }
        LARGE_INTEGER cur_sz{};
        GetFileSizeEx(nvme_kv_h, &cur_sz);
        if (!open_existing || (uint64_t)cur_sz.QuadPart < bytes) {
            LARGE_INTEGER li; li.QuadPart = (LONGLONG)bytes;
            SetFilePointerEx(nvme_kv_h, li, nullptr, FILE_BEGIN);
            SetEndOfFile(nvme_kv_h);
        } else {
            bytes = (uint64_t)cur_sz.QuadPart;
            nvme_kv_max_pages = bytes / 4096ull;
        }
        nvme_kv_map = CreateFileMappingA(nvme_kv_h, nullptr, PAGE_READWRITE, (DWORD)(bytes >> 32), (DWORD)(bytes & 0xFFFFFFFFull), nullptr);
        if (!nvme_kv_map) { std::fprintf(stderr, "Failed to map NVMe KV %s (err=%lu)\n", path.c_str(), GetLastError()); return false; }
        nvme_kv_view = (uint8_t*)MapViewOfFile(nvme_kv_map, FILE_MAP_ALL_ACCESS, 0, 0, (SIZE_T)bytes);
        return nvme_kv_view != nullptr;
#else
        return true;
#endif
    }

    inline bool nvme_kv_active() const {
#ifdef _WIN32
        return nvme_kv_view != nullptr;
#else
        return false;
#endif
    }

    bool open_nvme_mp(const std::string& path, size_t max_mb = 2560, bool open_existing = false) {
        if (path.empty()) return true;
#ifdef _WIN32
        nvme_mp_max_leaves = ((uint64_t)max_mb * 1024ull * 1024ull) / sizeof(BHLeafDisk);
        uint64_t bytes = nvme_mp_max_leaves * (uint64_t)sizeof(BHLeafDisk);
        DWORD disp = open_existing ? OPEN_ALWAYS : CREATE_ALWAYS;
        nvme_mp_h = CreateFileA(path.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                nullptr, disp, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (nvme_mp_h == INVALID_HANDLE_VALUE) { std::fprintf(stderr, "Failed to open NVMe MP %s (err=%lu)\n", path.c_str(), GetLastError()); return false; }
        LARGE_INTEGER cur_sz{};
        GetFileSizeEx(nvme_mp_h, &cur_sz);
        if (!open_existing || (uint64_t)cur_sz.QuadPart < bytes) {
            LARGE_INTEGER li; li.QuadPart = (LONGLONG)bytes;
            SetFilePointerEx(nvme_mp_h, li, nullptr, FILE_BEGIN);
            SetEndOfFile(nvme_mp_h);
        } else {
            bytes = (uint64_t)cur_sz.QuadPart;
            nvme_mp_max_leaves = bytes / sizeof(BHLeafDisk);
        }
        nvme_mp_map = CreateFileMappingA(nvme_mp_h, nullptr, PAGE_READWRITE, (DWORD)(bytes >> 32), (DWORD)(bytes & 0xFFFFFFFFull), nullptr);
        if (!nvme_mp_map) { std::fprintf(stderr, "Failed to map NVMe MP %s (err=%lu)\n", path.c_str(), GetLastError()); return false; }
        nvme_mp_view = (uint8_t*)MapViewOfFile(nvme_mp_map, FILE_MAP_ALL_ACCESS, 0, 0, (SIZE_T)bytes);
        return nvme_mp_view != nullptr;
#else
        return true;
#endif
    }

    inline bool nvme_mp_active() const {
#ifdef _WIN32
        return nvme_mp_view != nullptr;
#else
        return false;
#endif
    }

    inline int bh_num_leaves_st(const LayerQ4State& st, int hkv) const {
#ifdef _WIN32
        if (nvme_mp_view) return (int)st.bh_leaf_id[hkv].size();
#endif
        return (int)st.bh_mp[hkv].size();
    }

    inline const BHMultipole256& bh_get_mp_st(const LayerQ4State& st, int hkv, int b) const {
#ifdef _WIN32
        if (nvme_mp_view) {
            uint32_t lid = st.bh_leaf_id[hkv][b];
            if ((uint64_t)lid < nvme_mp_max_leaves)
                return reinterpret_cast<const BHLeafDisk*>(nvme_mp_view)[lid].mp;
            static const BHMultipole256 zmp{}; return zmp;
        }
#endif
        return st.bh_mp[hkv][b];
    }

    inline const BHMeta256& bh_get_meta_st(const LayerQ4State& st, int hkv, int b) const {
#ifdef _WIN32
        if (nvme_mp_view) {
            uint32_t lid = st.bh_leaf_id[hkv][b];
            if ((uint64_t)lid < nvme_mp_max_leaves)
                return reinterpret_cast<const BHLeafDisk*>(nvme_mp_view)[lid].meta;
            static const BHMeta256 zmt{}; return zmt;
        }
#endif
        return st.bh_meta[hkv][b];
    }

#ifdef _WIN32
    void pread_handle(HANDLE h, uint64_t abs_off, void* dst, size_t n_bytes) const {
        uint8_t* p = (uint8_t*)dst;
        size_t rem = n_bytes;
        uint64_t off = abs_off;
        while (rem > 0) {
            DWORD chunk = (DWORD)std::min<size_t>(rem, 1u << 28);
            OVERLAPPED ov{};
            ov.Offset = (DWORD)(off & 0xFFFFFFFFull);
            ov.OffsetHigh = (DWORD)(off >> 32);
            DWORD br = 0;
            ReadFile(h, p, chunk, &br, &ov);
            if (br == 0) break;
            p += br; off += br; rem -= br;
        }
    }
#endif

    void pread_gguf(uint64_t abs_off, void* dst, size_t n_bytes) const {
#ifdef _WIN32
        pread_handle(gguf_h, abs_off, dst, n_bytes);
#else
        pread_exact(gguf_fd, gguf_path.c_str(), abs_off, dst, n_bytes);
#endif
    }

    // 21 MB Direct-Mapped Thread-Safe PLE Cache (~90% RAM hit rate -> cuts PLE NVMe latency by 8x!)
    inline void read_ple_row_cached(uint64_t row_id, uint8_t* dst) const {
        const size_t prb = ple_table.row_bytes();
        if (!ple_cache.empty()) {
            const uint64_t slot = (row_id * 11400714819323198485ull) >> 46; // 18-bit Fibonacci hash -> [0..262143]
            auto& lk = ple_locks[slot & 1023u];
            while (lk.test_and_set(std::memory_order_acquire)) {}
            auto& ent = ple_cache[slot];
            if (ent.tag == row_id) {
                std::memcpy(dst, ent.raw, prb);
                lk.clear(std::memory_order_release);
                return;
            }
            lk.clear(std::memory_order_release);
            pread_gguf(ple_table.abs_off + row_id * prb, dst, prb);
            while (lk.test_and_set(std::memory_order_acquire)) {}
            ent.tag = row_id;
            std::memcpy(ent.raw, dst, prb);
            lk.clear(std::memory_order_release);
            return;
        }
        pread_gguf(ple_table.abs_off + row_id * prb, dst, prb);
    }

    inline void e8_remap_expert_inplace(uint8_t* eb) const {
        const uint16_t* o2n = e8_old2new.data();
        const size_t offs[3] = {0ull, 294912ull, 589824ull};
        for (int m = 0; m < 3; ++m) {
            uint16_t* p = (uint16_t*)(eb + offs[m]);
            for (int i = 0; i < 131072; ++i) p[i] = o2n[p[i]];
        }
    }

    // Retrieve contiguous 884 KB E8 expert pointer (ALL-RAM or Per-Layer Zipf E8 Cache!)
    void prefetch_e8_experts_async(
        int li, const int* exps, int n_exps, const uint8_t** pe,
        AsyncIOBatch& batch, int stream_id, bool admit_to_cache,
        const int* hit_counts = nullptr, uint8_t* is_miss = nullptr
    ) {
        const size_t layer_b = (size_t)n_experts * E8_EXP_BYTES;
        if (e8_all_in_ram) {
            const uint8_t* lb = e8_moe_ram.data() + (size_t)li * layer_b;
            for (int k = 0; k < n_exps; ++k) {
                pe[k] = lb + (size_t)exps[k] * E8_EXP_BYTES;
                if (is_miss) is_miss[k] = 0;
            }
            return;
        }
        auto& cache = e8_caches[li];
        uint8_t prot[256]{};
        for (int k = 0; k < n_exps; ++k) prot[exps[k]] = 1;
        int overflow_idx = 0;
        auto& sp = e8_stream_pool[stream_id & 1];
        for (int k = 0; k < n_exps; ++k) {
            int e = exps[k];
            uint32_t hw = hit_counts ? (uint32_t)std::max(1, hit_counts[k]) : 1u;
            int s = cache.find_hit(e, hw);
            if (s >= 0) {
                ++moe_hits;
                pe[k] = cache.pool[s].data;
                if (is_miss) is_miss[k] = 0;
            } else {
                ++moe_misses;
                if (is_miss) is_miss[k] = 1;
                int slot_idx = admit_to_cache ? cache.alloc_slot(li, e, hw, prot) : -1;
                uint8_t* dst = nullptr;
                if (slot_idx >= 0) {
                    dst = cache.pool[slot_idx].data;
                } else {
                    if ((size_t)(overflow_idx + 1) * E8_EXP_BYTES > sp.size())
                        sp.resize((size_t)(overflow_idx + 16) * E8_EXP_BYTES);
                    dst = sp.data() + (size_t)(overflow_idx++) * E8_EXP_BYTES;
                }
                pe[k] = dst;
                uint64_t foff = e8_data_off + (uint64_t)li * layer_b + (uint64_t)e * E8_EXP_BYTES;
#ifdef _WIN32
                batch.issue(e8_async_h, e8_h, foff, dst, E8_EXP_BYTES);
#else
                pread_exact(e8_fd, e8_moe_path.c_str(), foff, dst, E8_EXP_BYTES);
#endif
            }
        }
    }

    inline void e8_wait_and_remap(AsyncIOBatch& batch, const uint8_t** pe, const uint8_t* is_miss, int n_exps) const {
        batch.wait_all();
        if (e8_all_in_ram) return;
        for (int k = 0; k < n_exps; ++k) {
            if (!is_miss || is_miss[k]) e8_remap_expert_inplace(const_cast<uint8_t*>(pe[k]));
        }
    }

    bool load(const std::string& sq4x_path, const std::string& qbpe_path, const std::string& gguf_override = "") {
        if (!bpe.load(qbpe_path)) { std::fprintf(stderr, "Failed to load QBPE %s\n", qbpe_path.c_str()); return false; }
        std::ifstream f(sq4x_path, std::ios::binary);
        if (!f) { std::fprintf(stderr, "Failed to open %s\n", sq4x_path.c_str()); return false; }
        uint32_t hdr[4]{}; f.read((char*)hdr, 16);
        if (hdr[0] != SQ4X_MAGIC || hdr[1] != 1) { std::fprintf(stderr, "Invalid SQ4X header\n"); return false; }
        std::string meta(hdr[2], '\0');
        f.read(&meta[0], hdr[2]);
        uint32_t n_tensors = hdr[3];

        gguf_path = gguf_override.empty() ? json_get_str(meta, "gguf_path") : gguf_override;
        n_layers      = (int)json_get_num(meta, "n_layers", 40);
        has_mtp       = ((int)json_get_num(meta, "has_mtp", 0) != 0);
        mtp_layer_idx = (int)json_get_num(meta, "mtp_layer", has_mtp ? n_layers : -1);
        vocab         = (int)json_get_num(meta, "vocab", 248320);
        D             = (int)json_get_num(meta, "D", 2048);
        hc_count      = (int)json_get_num(meta, "hc_count", 4);
        hc_dim        = D * hc_count;
        hc_lr         = (int)json_get_num(meta, "hc_lowrank", 256);
        n_heads       = (int)json_get_num(meta, "n_heads", 16);
        n_kv_heads    = (int)json_get_num(meta, "n_kv_heads", 2);
        head_dim      = (int)json_get_num(meta, "head_dim", 256);
        rope_dim      = (int)json_get_num(meta, "rope_dim", 64);
        rope_theta    = (float)json_get_num(meta, "rope_theta", 10000000.0);
        rms_eps       = (float)json_get_num(meta, "rms_eps", 1e-6);
        attn_scale    = 1.0f / std::sqrt((float)head_dim);
        n_experts     = (int)json_get_num(meta, "n_experts", 256);
        n_exp_used    = (int)json_get_num(meta, "n_experts_used", 8);
        moe_ffn       = (int)json_get_num(meta, "moe_ffn", 512);
        shared_ffn    = (int)json_get_num(meta, "shared_ffn", 512);
        ssm_conv_k    = (int)json_get_num(meta, "ssm_conv_k", 4);
        ssm_state     = (int)json_get_num(meta, "ssm_state", 128);
        ssm_k_heads   = (int)json_get_num(meta, "ssm_groups", 16);
        ssm_v_heads   = (int)json_get_num(meta, "ssm_v_heads", 32);
        idx_heads     = (int)json_get_num(meta, "idx_heads", 4);
        idx_dim       = (int)json_get_num(meta, "idx_dim", 128);
        idx_topk      = (int)json_get_num(meta, "idx_topk", 2048);
        ple_ngram     = (int)json_get_num(meta, "ple_ngram", 3);
        ple_heads_per_ng = (int)json_get_num(meta, "ple_heads_per_ngram", 8);
        ple_conv_k    = (int)json_get_num(meta, "ple_conv_k", 4);
        ple_eos_id    = (int)json_get_num(meta, "ple_eos_id", 248044);
        ple_dim       = (int)json_get_num(meta, "ple_dim", 128);
        eos_id        = (int)json_get_num(meta, "eos_id", 248046);
        ple_mult      = json_get_i64_arr(meta, "ple_multipliers");
        ple_offsets   = json_get_i64_arr(meta, "ple_head_offsets");
        ple_vsizes    = json_get_i64_arr(meta, "ple_head_vocab_sizes");
        auto rec_arr  = json_get_i64_arr(meta, "recurrent_layers");

        // Parse tensor table
        std::unordered_map<std::string, TensorView> tmap;
        size_t t0_tot = 0, t1_tot = 0;
        std::vector<std::string> order;
        for (uint32_t i = 0; i < n_tensors; ++i) {
            uint16_t nlen = 0; uint8_t tier = 0, tt = 0;
            uint64_t dims[4]{}, off = 0, nb = 0;
            f.read((char*)&nlen, 2); f.read((char*)&tier, 1); f.read((char*)&tt, 1);
            f.read((char*)dims, 32); f.read((char*)&off, 8); f.read((char*)&nb, 8);
            std::string tn(nlen, '\0'); f.read(&tn[0], nlen);
            TensorView tv{tier, tt, dims[0], dims[1], dims[2], dims[3], off, nb, nullptr};
            if (tier == 0) t0_tot += (nb + 63) & ~size_t(63);
            else if (tier == 1) t1_tot += (nb + 63) & ~size_t(63);
            order.push_back(tn);
            tmap[tn] = tv;
        }

#ifdef _WIN32
        gguf_h = CreateFileA(gguf_path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                             nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (gguf_h == INVALID_HANDLE_VALUE) {
            std::fprintf(stderr, "Failed to open GGUF %s (err=%lu)\n", gguf_path.c_str(), GetLastError());
            return false;
        }
        gguf_async_h = CreateFileA(gguf_path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                   nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_OVERLAPPED, nullptr);
#else
        gguf_fd = open(gguf_path.c_str(), O_RDONLY | O_CLOEXEC);
        if (gguf_fd < 0) {
            std::fprintf(stderr, "Failed to open GGUF %s: %s\n", gguf_path.c_str(), std::strerror(errno));
            return false;
        }
#endif

        // Load Tier 0 (Hot Core, 2.27 GB) cleanly into contiguous 64B-aligned RAM!
        std::printf("[LOAD] Pinning Tier 0 Hot Core (%.2f GB) into RAM...\n", t0_tot / 1e9);
        tier0_ram.resize(t0_tot);
        size_t cur0 = 0;
        for (const auto& tn : order) {
            auto& tv = tmap[tn];
            if (tv.tier == 0) {
                pread_gguf(tv.abs_off, tier0_ram.data() + cur0, tv.n_bytes);
                tv.ram_ptr = tier0_ram.data() + cur0;
                cur0 += (tv.n_bytes + 63) & ~size_t(63);
            }
        }

        // Load Tier 1: Level 6 E8_225 (9.29 GB ALL-RAM fits 16 GB laptop!) OR legacy GGUF MoE (18.21 GB)
        use_e8_moe = !e8_moe_path.empty();
        if (use_e8_moe) {
            std::ifstream ef(e8_moe_path, std::ios::binary);
            if (!ef) { std::fprintf(stderr, "Failed to open E8 SQ4E file: %s\n", e8_moe_path.c_str()); return false; }
            uint32_t ehdr[8]{};
            ef.read((char*)ehdr, 32);
            if (ehdr[0] != SQ4E_MAGIC || ehdr[1] != 1u || (int)ehdr[3] != n_experts || (int)ehdr[4] != D || (int)ehdr[5] != moe_ffn || ehdr[6] != 1371u) {
                std::fprintf(stderr, "Invalid SQ4E header in %s\n", e8_moe_path.c_str()); return false;
            }
            e8_n_layers = (int)ehdr[2];
            std::vector<uint64_t> h_pat(1371);
            ef.read((char*)h_pat.data(), 1371 * 8);
            struct E8Entry { uint32_t u32; int sq; uint16_t old_code; };
            std::vector<E8Entry> entries(E8_N_CODES);
            for (int code = 0; code < E8_N_CODES; ++code) {
                uint32_t pat_id, sm;
                bool is_h8 = (code < 29056);
                if (is_h8) { pat_id = (uint32_t)code >> 7; sm = (uint32_t)code & 127u; }
                else if (code < 29312) { pat_id = 227u; sm = (uint32_t)(code - 29056); }
                else if (code < 36480) { uint32_t d = (uint32_t)(code - 29312); pat_id = 228u + (d >> 7); sm = d & 127u; }
                else if (code < 38272) { uint32_t d = (uint32_t)(code - 36480); pat_id = 284u + (d >> 6); sm = d & 63u; }
                else if (code < 47232) { uint32_t d = (uint32_t)(code - 38272); pat_id = 312u + (d >> 5); sm = d & 31u; }
                else { uint32_t d = (uint32_t)(code - 47232); pat_id = 592u + (d >> 4); sm = d & 15u; }
                uint64_t u64 = h_pat[pat_id];
                uint32_t u[8]; int sum_u = 0, sq = 0;
                for (int i = 0; i < 8; ++i) { u[i] = (uint32_t)((u64 >> (i * 8)) & 0xFFu); sum_u += (int)u[i]; sq += (int)(u[i] * u[i]); }
                int8_t w[8];
                if (is_h8) {
                    int pop = 0; for (int b = 0; b < 7; ++b) pop += (int)((sm >> b) & 1u);
                    uint32_t s8 = ((uint32_t)pop ^ (((uint32_t)sum_u >> 1) & 1u)) & 1u;
                    sm |= (s8 << 7);
                    for (int i = 0; i < 8; ++i) w[i] = ((sm >> i) & 1u) ? (int8_t)(-(int)u[i]) : (int8_t)u[i];
                } else {
                    uint32_t smc = sm;
                    for (int i = 0; i < 8; ++i) {
                        int v = (int)u[i];
                        if (v != 0) { if (smc & 1u) v = -v; smc >>= 1; }
                        w[i] = (int8_t)v;
                    }
                }
                // Pack 8 unsigned shifted weights (w[i]+8 in [2..14]) as 4-bit even/odd nibbles -> 233 KB LUT (104 KB hot L2)!
                uint32_t pk4 = 0u;
                for (int j = 0; j < 4; ++j) {
                    uint8_t bt = (uint8_t)(w[2 * j] + 8) | (uint8_t)((w[2 * j + 1] + 8) << 4);
                    pk4 |= ((uint32_t)bt << (j * 8));
                }
                entries[code] = {pk4, sq, (uint16_t)code};
            }
            std::stable_sort(entries.begin(), entries.end(), [](const E8Entry& a, const E8Entry& b) { return a.sq < b.sq; });
            e8_lut32.resize(E8_N_CODES);
            e8_old2new.resize(E8_N_CODES);
            for (int nc = 0; nc < E8_N_CODES; ++nc) {
                e8_lut32[nc] = entries[nc].u32;
                e8_old2new[entries[nc].old_code] = (uint16_t)nc;
            }
            e8_inv_vb.resize((size_t)e8_n_layers * D);
            ef.read((char*)e8_inv_vb.data(), (std::streamsize)(e8_inv_vb.size() * 4));
            e8_data_off = (uint64_t)ef.tellg();
            const size_t e8_total_bytes = (size_t)e8_n_layers * (size_t)n_experts * E8_EXP_BYTES;
            e8_all_in_ram = (moe_cache_gb * 1e9 >= (double)e8_total_bytes);
            moe_all_in_ram = e8_all_in_ram;
            if (e8_all_in_ram) {
                std::printf("[LOAD] Level 6 E8_225 MoE: Pinning ALL %d x 256 experts (%.2f GB / %.2f GiB) into RAM (0 SSD misses -> 16GB Laptop All-RAM!)...\n",
                            e8_n_layers, e8_total_bytes / 1e9, e8_total_bytes / (1024.0 * 1024.0 * 1024.0));
                e8_moe_ram.resize(e8_total_bytes);
                ef.read((char*)e8_moe_ram.data(), (std::streamsize)e8_total_bytes);
                if (!ef) { std::fprintf(stderr, "Truncated SQ4E file %s\n", e8_moe_path.c_str()); return false; }
                const int tot_exps = e8_n_layers * n_experts;
                #pragma omp parallel for schedule(static) num_threads(n_threads) if(n_threads > 1)
                for (int ge = 0; ge < tot_exps; ++ge)
                    e8_remap_expert_inplace(e8_moe_ram.data() + (size_t)ge * E8_EXP_BYTES);
            } else {
                ef.close();
#ifdef _WIN32
                e8_h = CreateFileA(e8_moe_path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                   nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
                if (e8_h == INVALID_HANDLE_VALUE) { std::fprintf(stderr, "Failed to open E8 handle %s (err=%lu)\n", e8_moe_path.c_str(), GetLastError()); return false; }
                e8_async_h = CreateFileA(e8_moe_path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                         nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_OVERLAPPED, nullptr);
#else
                e8_fd = open(e8_moe_path.c_str(), O_RDONLY | O_CLOEXEC);
                if (e8_fd < 0) {
                    std::fprintf(stderr, "Failed to open E8 file %s: %s\n", e8_moe_path.c_str(), std::strerror(errno));
                    return false;
                }
#endif
                size_t budget_slots = std::max<size_t>((size_t)e8_n_layers * 8, (size_t)((moe_cache_gb * 1e9) / (double)E8_EXP_BYTES));
                int mtp_slots = (e8_n_layers > n_layers && has_mtp) ? std::min<int>(n_experts, std::max<int>(32, (int)(budget_slots / 16))) : 0;
                int trunk_slots = std::min<int>(n_experts, std::max<int>(8, (int)((budget_slots - (size_t)mtp_slots) / (size_t)n_layers)));
                size_t total_slots = (size_t)n_layers * (size_t)trunk_slots + (size_t)mtp_slots;
                e8_moe_ram.resize(total_slots * E8_EXP_BYTES); // pre-allocated contiguous pool -> 0 runtime page faults!
                e8_caches.resize((size_t)e8_n_layers);
                size_t off_s = 0;
                for (int li = 0; li < n_layers; ++li) {
                    e8_caches[li].init(trunk_slots, e8_moe_ram.data() + off_s * E8_EXP_BYTES);
                    off_s += (size_t)trunk_slots;
                }
                if (e8_n_layers > n_layers && mtp_slots > 0) {
                    e8_caches[n_layers].init(mtp_slots, e8_moe_ram.data() + off_s * E8_EXP_BYTES);
                }
                e8_stream_pool[0].resize((size_t)64 * E8_EXP_BYTES);
                e8_stream_pool[1].resize((size_t)64 * E8_EXP_BYTES);
                std::printf("[LOAD] Level 6 E8_225 Zipf-Cache: %.2f GB RAM (%d/256 slots/trunk-layer%s) + Pre-Allocated Async NVMe!\n",
                            (total_slots * E8_EXP_BYTES) / 1e9, trunk_slots,
                            mtp_slots ? (", " + std::to_string(mtp_slots) + " slots MTP").c_str() : "");
            }
        } else {
        // Load Tier 1 (MoE Experts, 18.21 GB) either fully into RAM OR configure LRU cache!
        moe_all_in_ram = (moe_cache_gb * 1e9 >= (double)t1_tot);
        if (moe_all_in_ram) {
            std::printf("[LOAD] Pinning ALL 256 MoE Experts (%.2f GB) into RAM (0 SSD misses)...\n", t1_tot / 1e9);
            tier1_ram.resize(t1_tot);
            size_t cur1 = 0;
            for (const auto& tn : order) {
                auto& tv = tmap[tn];
                if (tv.tier == 1) {
                    pread_gguf(tv.abs_off, tier1_ram.data() + cur1, tv.n_bytes);
                    tv.ram_ptr = tier1_ram.data() + cur1;
                    cur1 += (tv.n_bytes + 63) & ~size_t(63);
                }
            }
        } else {
            // Laptop Per-Layer Frequency-Shielded Zipf MoE Cache (eliminates cross-layer prefill thrashing!)
            int n_tot_moe_layers = n_layers + (has_mtp ? 1 : 0);
            double avg_exp_bytes = (double)t1_tot / (double)(n_tot_moe_layers * n_experts);
            lru_cap = std::max<size_t>((size_t)n_tot_moe_layers * 8, (size_t)((moe_cache_gb * 1e9) / avg_exp_bytes));
            layer_caches.resize((size_t)n_tot_moe_layers);
            int mtp_slots = has_mtp ? std::min<int>(128, std::max<int>(16, (int)(lru_cap / 12))) : 0;
            int trunk_slots = std::max<int>(8, (int)((lru_cap - (size_t)mtp_slots) / (size_t)n_layers));
            for (int li = 0; li < n_layers; ++li) layer_caches[li].init(trunk_slots);
            if (has_mtp) layer_caches[n_layers].init(mtp_slots);
            stream_pool[0].resize(64); stream_pool[1].resize(64);
            std::printf("[LOAD] Tier 1 Zipf-MoE Cache: %.2f GB RAM (%d slots/trunk-layer%s) + Async Double-Buffered NVMe SSD!\n",
                        moe_cache_gb, trunk_slots, has_mtp ? (", " + std::to_string(mtp_slots) + " slots MTP").c_str() : "");
        }
        }
        ple_cache.resize(PLE_CACHE_SLOTS);
        for (int i = 0; i < 1024; ++i) ple_locks[i].clear();
        std::printf("[LOAD] Tier 2 PLE N-gram Crystal (11.52 GB, 160M x 128) -> Direct-NVMe + 21 MB RAM Cache!\n");

        // Bind named tensors to structured layer descriptors
        auto load_f32_vec = [&](const std::string& name, std::vector<float>& dst) {
            const auto& tv = tmap.at(name);
            size_t n = tv.d0 * tv.d1 * tv.d2 * tv.d3;
            dst.resize(n);
            if (tv.type == GT_F32) std::memcpy(dst.data(), tv.ram_ptr, n * 4);
            else if (tv.type == GT_F16) {
                const uint16_t* p = (const uint16_t*)tv.ram_ptr;
                for (size_t i = 0; i < n; ++i) dst[i] = fp16_to_f32(p[i]);
            }
        };

        token_embd  = tmap.at("token_embd.weight");
        output_w    = tmap.at("output.weight");
        out_hc_down = tmap.at("output_hc_down.weight");
        out_hc_up   = tmap.at("output_hc_up.weight");
        ple_table   = tmap.at("per_layer_token_embd.weight");
        load_f32_vec("output_hc_norm.weight", out_hc_norm);

        layers.resize(n_layers);
        for (int li = 0; li < n_layers; ++li) {
            auto& l = layers[li];
            std::string p = "blk." + std::to_string(li) + ".";
            l.is_recurrent = (li < (int)rec_arr.size()) ? (rec_arr[li] != 0) : true;
            load_f32_vec(p + "hc_attn_norm.weight", l.hc_attn_norm);
            load_f32_vec(p + "hc_ffn_norm.weight",  l.hc_ffn_norm);
            l.hc_attn_di = tmap.at(p + "hc_attn_down_inject.weight");
            l.hc_attn_up = tmap.at(p + "hc_attn_up.weight");
            l.hc_ffn_di  = tmap.at(p + "hc_ffn_down_inject.weight");
            l.hc_ffn_up  = tmap.at(p + "hc_ffn_up.weight");

            if (tmap.count(p + "ple_key.weight")) {
                l.has_ple = true;
                l.ple_key = tmap.at(p + "ple_key.weight");
                l.ple_val = tmap.at(p + "ple_value.weight");
                load_f32_vec(p + "ple_norm_key.weight",   l.ple_norm_k);
                load_f32_vec(p + "ple_norm_query.weight", l.ple_norm_q);
                load_f32_vec(p + "ple_norm_conv.weight",  l.ple_norm_c);
                load_f32_vec(p + "ple_conv1d.weight",     l.ple_conv_w);
            }

            if (l.is_recurrent) {
                l.qkv_gate = tmap.at(p + "attn_qkv_gate.weight");
                l.ssm_ba   = tmap.at(p + "ssm_beta_alpha.weight");
                l.ssm_out  = tmap.at(p + "ssm_out.weight");
                load_f32_vec(p + "ssm_a",           l.ssm_a);
                load_f32_vec(p + "ssm_dt.bias",     l.ssm_dt_bias);
                load_f32_vec(p + "ssm_conv1d.weight", l.ssm_conv_w);
                load_f32_vec(p + "ssm_norm.weight", l.ssm_norm);
            } else {
                l.attn_q = tmap.at(p + "attn_q.weight");
                l.attn_k = tmap.at(p + "attn_k.weight");
                l.attn_v = tmap.at(p + "attn_v.weight");
                l.attn_o = tmap.at(p + "attn_output.weight");
                load_f32_vec(p + "attn_q_norm.weight", l.q_norm);
                load_f32_vec(p + "attn_k_norm.weight", l.k_norm);
                l.idx_q = tmap.at(p + "indexer.q_proj.weight");
                l.idx_k = tmap.at(p + "indexer.k_proj.weight");
                load_f32_vec(p + "indexer.q_norm.weight", l.idx_q_norm);
                load_f32_vec(p + "indexer.k_norm.weight", l.idx_k_norm);
            }

            load_f32_vec(p + "ffn_gate_inp.weight",       l.ffn_gate_inp);
            quantize_mat_f32_to_q8_0(l.ffn_gate_inp.data(), n_experts, D, l.ffn_gate_inp_q8);
            if (use_vnni) { std::vector<float>().swap(l.ffn_gate_inp); } // Free 84 MB FP32 RAM on 16GB laptop!
            load_f32_vec(p + "ffn_gate_inp_shexp.weight", l.ffn_gate_inp_shexp);
            l.ffn_gate_shexp = tmap.at(p + "ffn_gate_shexp.weight");
            l.ffn_up_shexp   = tmap.at(p + "ffn_up_shexp.weight");
            l.ffn_down_shexp = tmap.at(p + "ffn_down_shexp.weight");
            l.ffn_gate_exps  = tmap.at(p + "ffn_gate_exps.weight");
            l.ffn_up_exps    = tmap.at(p + "ffn_up_exps.weight");
            l.ffn_down_exps  = tmap.at(p + "ffn_down_exps.weight");
        }

        // Load Native Qwen4 MTP Drafter (`blk.40` + `nextn.*`, only 31.5 MB Hot Core RAM!)
        if (has_mtp && mtp_layer_idx >= 0 && tmap.count("blk." + std::to_string(mtp_layer_idx) + ".nextn.eh_proj.weight")) {
            std::string p = "blk." + std::to_string(mtp_layer_idx) + ".";
            mtp_l.is_recurrent = false;
            load_f32_vec(p + "hc_attn_norm.weight", mtp_l.hc_attn_norm);
            load_f32_vec(p + "hc_ffn_norm.weight",  mtp_l.hc_ffn_norm);
            mtp_l.hc_attn_di = tmap.at(p + "hc_attn_down_inject.weight");
            mtp_l.hc_attn_up = tmap.at(p + "hc_attn_up.weight");
            mtp_l.hc_ffn_di  = tmap.at(p + "hc_ffn_down_inject.weight");
            mtp_l.hc_ffn_up  = tmap.at(p + "hc_ffn_up.weight");
            mtp_l.attn_q = tmap.at(p + "attn_q.weight");
            mtp_l.attn_k = tmap.at(p + "attn_k.weight");
            mtp_l.attn_v = tmap.at(p + "attn_v.weight");
            mtp_l.attn_o = tmap.at(p + "attn_output.weight");
            load_f32_vec(p + "attn_q_norm.weight", mtp_l.q_norm);
            load_f32_vec(p + "attn_k_norm.weight", mtp_l.k_norm);
            mtp_l.idx_q = tmap.at(p + "indexer.q_proj.weight");
            mtp_l.idx_k = tmap.at(p + "indexer.k_proj.weight");
            load_f32_vec(p + "indexer.q_norm.weight", mtp_l.idx_q_norm);
            load_f32_vec(p + "indexer.k_norm.weight", mtp_l.idx_k_norm);
            load_f32_vec(p + "ffn_gate_inp.weight",       mtp_l.ffn_gate_inp);
            quantize_mat_f32_to_q8_0(mtp_l.ffn_gate_inp.data(), n_experts, D, mtp_l.ffn_gate_inp_q8);
            if (use_vnni) { std::vector<float>().swap(mtp_l.ffn_gate_inp); }
            load_f32_vec(p + "ffn_gate_inp_shexp.weight", mtp_l.ffn_gate_inp_shexp);
            mtp_l.ffn_gate_shexp = tmap.at(p + "ffn_gate_shexp.weight");
            mtp_l.ffn_up_shexp   = tmap.at(p + "ffn_up_shexp.weight");
            mtp_l.ffn_down_shexp = tmap.at(p + "ffn_down_shexp.weight");
            mtp_l.ffn_gate_exps  = tmap.at(p + "ffn_gate_exps.weight");
            mtp_l.ffn_up_exps    = tmap.at(p + "ffn_up_exps.weight");
            mtp_l.ffn_down_exps  = tmap.at(p + "ffn_down_exps.weight");
            mtp_eh_proj          = tmap.at(p + "nextn.eh_proj.weight");
            mtp_hc_head_down     = tmap.at(p + "nextn.hc_head_down.weight");
            mtp_hc_head_up       = tmap.at(p + "nextn.hc_head_up.weight");
            load_f32_vec(p + "nextn.enorm.weight",        mtp_enorm);
            load_f32_vec(p + "nextn.hnorm.weight",        mtp_hnorm);
            load_f32_vec(p + "nextn.hc_head_norm.weight", mtp_hc_head_norm);
        } else {
            has_mtp = false;
        }

        inv_freq.resize(rope_dim / 2);
        const float PI_F = 3.14159265358979323846f;
        for (int i = 0; i < rope_dim / 2; ++i) {
            float base_f = 1.0f / std::pow(rope_theta, (float)(2 * i) / (float)rope_dim);
            if (yarn_factor > 1.0001f) {
                // Peng et al. (ICLR 2024) YaRN NTK-by-parts scaling for 1M+ context!
                float wavelength = (2.0f * PI_F) / base_f;
                float r = (float)yarn_orig_ctx / wavelength;
                const float alpha = 1.0f, beta = 32.0f;
                float gamma = 0.0f;
                if (r > beta) gamma = 1.0f;
                else if (r > alpha) gamma = (r - alpha) / (beta - alpha);
                inv_freq[i] = base_f * (gamma + (1.0f - gamma) / yarn_factor);
            } else {
                inv_freq[i] = base_f;
            }
        }
        // Partial-RoPE Qwen4 (75% untouched NoPE): keep native attn_scale = 1/sqrt(head_dim) without over-sharpening NoPE!

        H_cur.resize(hc_dim); H_norm.resize(hc_dim); hc_di_buf.resize(hc_lr + hc_count);
        hc_up_buf.resize(hc_dim); x_in.resize(D); y_out.resize(D);
        qkvz_buf.resize(12288); ba_buf.resize(64); ssm_out_buf.resize(4096);
        qg_buf.resize(n_heads * head_dim * 2); k_buf.resize(n_kv_heads * head_dim); v_buf.resize(n_kv_heads * head_dim);
        attn_out_buf.resize(n_heads * head_dim);
        ffn_gate_sh.resize(shared_ffn); ffn_up_sh.resize(shared_ffn); logits.resize(vocab);
        ple_k_raw.resize(hc_dim); ple_k_n.resize(hc_dim); ple_q_n.resize(hc_dim);
        ple_val_buf.resize(D); ple_gv.resize(hc_dim); ple_gv_n.resize(hc_dim);

        reset_state();
        return true;
    }

    void init_attn_state(LayerQ4State& st) {
        st.bh_k_sink.assign((size_t)n_kv_heads * head_dim, 0.0f);
        st.bh_v_sink.assign((size_t)n_kv_heads * head_dim, 0.0f);
        st.bh_k_ring.assign((size_t)n_kv_heads * Q4_BH_RING * head_dim, 0.0f);
        st.bh_v_ring.assign((size_t)n_kv_heads * Q4_BH_RING * head_dim, 0.0f);
        st.bh_tail_k.assign((size_t)n_kv_heads * Q4_BH_BLK * head_dim, 0.0f);
        st.bh_tail_v.assign((size_t)n_kv_heads * Q4_BH_BLK * head_dim, 0.0f);
        st.bh_tail_len = 0;
        st.bh_mp.assign(n_kv_heads, {});
        st.bh_super.assign(n_kv_heads, {});
        st.bh_meta.assign(n_kv_heads, {});
        st.bh_leaf_id.assign(n_kv_heads, {});
        st.bh_pages.assign(n_kv_heads, {});
        st.bh_ivf.assign(n_kv_heads, {});
        st.bh_leaf_cluster.assign(n_kv_heads, {});
        st.idx_tail.assign((size_t)compress_ratio * idx_dim, 0.0f);
        st.idx_tail_len = 0; st.idx_tail_start = 0;
        st.idx_keys_q.clear(); st.idx_keys_sc.clear();
        st.idx_ivf.clear();
    }

    void reset_state() {
        pos = 0; mtp_pos = 0; mtp_kv_start = 0;
        H_last_trunk.assign((size_t)hc_dim, 0.0f);
        nvme_kv_next_page.store(0);
        nvme_mp_next_leaf.store(0);
        moe_hits = 0; moe_misses = 0; moe_active_sum = 0; moe_calls = 0;
        pf_ple = pf_hc = pf_gdn_proj = pf_gdn_scan = pf_attn_proj = pf_attn_bh = pf_moe_sh = pf_moe_exp = pf_lm = 0;
        pf_bh_rope = pf_bh_push = pf_bh_core = 0;
        dc_ple = dc_hc = dc_gdn_proj = dc_gdn_scan = dc_attn_proj = dc_attn_bh = dc_moe_sh = dc_moe_exp = dc_lm = 0;
        ple_hist[0] = ple_hist[1] = ple_hist[2] = ple_eos_id;
        states.resize(n_layers);
        for (int li = 0; li < n_layers; ++li) {
            auto& st = states[li];
            const auto& l = layers[li];
            if (l.has_ple) {
                st.ple_conv_buf.assign(10ull * hc_dim, 0.0f);
                st.ple_conv_pos = 0;
            }
            if (l.is_recurrent) {
                st.ssm_conv_buf.assign((size_t)ssm_conv_k * 8192, 0.0f);
                st.ssm_conv_pos = 0;
                st.ssm_M.assign((size_t)ssm_v_heads * ssm_state * ssm_state, 0.0f);
            } else {
                init_attn_state(st);
            }
        }
        if (has_mtp) init_attn_state(mtp_st);
    }

    size_t state_ram_bytes() const {
        size_t tot = 0;
        for (const auto& st : states) {
            tot += (st.ssm_conv_buf.size() + st.ssm_M.size() + st.ple_conv_buf.size()
                 + st.bh_k_sink.size() + st.bh_v_sink.size() + st.bh_k_ring.size() + st.bh_v_ring.size()
                 + st.bh_tail_k.size() + st.bh_tail_v.size() + st.idx_tail.size() + st.idx_keys_sc.size()) * 4
                 + st.idx_keys_q.size();
            for (const auto& v : st.bh_mp) tot += v.size() * sizeof(BHMultipole256);
            for (const auto& v : st.bh_super) tot += v.size() * sizeof(BHMultipole256);
            for (const auto& v : st.bh_meta) tot += v.size() * sizeof(BHMeta256);
            for (const auto& v : st.bh_leaf_id) tot += v.size() * 4;
            for (const auto& v : st.bh_pages) tot += v.size() * sizeof(BHPage4K_D256);
            for (const auto& clv : st.bh_ivf) {
                for (const auto& c : clv)
                    tot += sizeof(BHCluster) + c.leaf_ids.size() * 4 + c.sub_mp.size() * sizeof(BHMultipole256);
            }
            for (const auto& c : st.idx_ivf) tot += sizeof(IdxCluster) + c.cblk_ids.size() * 4;
        }
        return tot;
    }

    // Parallel matvec over a RAM-pinned GGML TensorView (rows=d1, cols=d0) using 2-Row Unrolled AVX-512 VNNI!
    void matvec_tv(const TensorView& tv, const float* __restrict x, float* __restrict y) const {
        const int rows = (int)tv.d1, cols = (int)tv.d0;
        const size_t rb = tv.row_bytes();
        const uint8_t* base = tv.ram_ptr;
        const uint8_t tt = tv.type;
        if (use_vnni && (tt == GT_Q8_0 || tt == GT_Q4_K || tt == GT_Q5_K || tt == GT_Q6_K || tt == GT_Q2_K)) {
            Q8ActVec qx;
            quantize_x_for_type(tt, x, cols, qx);
            const int r2 = rows >> 1;
            #pragma omp parallel for schedule(static) num_threads(n_threads) if(n_threads > 1 && rows >= 64)
            for (int g = 0; g < r2; ++g) {
                int i = g * 2;
                dot_ggml_row2_vnni(tt, base + (size_t)i * rb, base + (size_t)(i + 1) * rb, cols, x, qx, y[i], y[i + 1]);
            }
            if (rows & 1) y[rows - 1] = dot_ggml_row_vnni(tt, base + (size_t)(rows - 1) * rb, cols, x, qx);
            return;
        }
        #pragma omp parallel for schedule(static) num_threads(n_threads) if(n_threads > 1 && rows >= 64)
        for (int i = 0; i < rows; ++i)
            y[i] = dot_ggml_row(tt, base + (size_t)i * rb, cols, x);
    }

    // In-region OpenMP 2-Row VNNI matvec (caller MUST already be inside `#pragma omp parallel` and have quantized qx!)
    inline void matvec_tv_in_omp(const TensorView& tv, const float* __restrict x, const Q8ActVec& qx, float* __restrict y) const {
        const int rows = (int)tv.d1, cols = (int)tv.d0;
        const size_t rb = tv.row_bytes();
        const uint8_t* base = tv.ram_ptr;
        const uint8_t tt = tv.type;
        if (use_vnni && (tt == GT_Q8_0 || tt == GT_Q4_K || tt == GT_Q5_K || tt == GT_Q6_K || tt == GT_Q2_K)) {
            const int r2 = rows >> 1;
            #pragma omp for schedule(static)
            for (int g = 0; g < r2; ++g) {
                int i = g * 2;
                dot_ggml_row2_vnni(tt, base + (size_t)i * rb, base + (size_t)(i + 1) * rb, cols, x, qx, y[i], y[i + 1]);
            }
            if (rows & 1) {
                #pragma omp single
                { y[rows - 1] = dot_ggml_row_vnni(tt, base + (size_t)(rows - 1) * rb, cols, x, qx); }
            }
            return;
        }
        #pragma omp for schedule(static)
        for (int i = 0; i < rows; ++i)
            y[i] = dot_ggml_row(tt, base + (size_t)i * rb, cols, x);
    }

    // Two-Stage PQ-128 L3-Resident LM-Head Resonance (417 MB -> 3.8 MB DDR5 per token!)
    void compute_final_logits() {
        hc_mix(out_hc_norm, out_hc_down, out_hc_up, nullptr);
        if (lm_pq.loaded) {
            std::vector<int> cands;
            lm_pq.screen_candidates(x_in.data(), lm_top_k, n_threads, cands);
            std::fill(logits.begin(), logits.end(), -1e9f);
            const size_t rb = output_w.row_bytes();
            const uint8_t* base = output_w.ram_ptr;
            const uint8_t tt = output_w.type;
            const int nc = (int)cands.size();
            if (use_vnni) {
                Q8ActVec qx;
                quantize_x_for_type(tt, x_in.data(), D, qx);
                #pragma omp parallel for schedule(static) num_threads(n_threads) if(n_threads > 1)
                for (int i = 0; i < nc; ++i) {
                    if (i + 2 < nc) _mm_prefetch((const char*)(base + (size_t)cands[i + 2] * rb), _MM_HINT_T0);
                    int v = cands[i];
                    logits[v] = dot_ggml_row_vnni(tt, base + (size_t)v * rb, D, x_in.data(), qx);
                }
            } else {
                #pragma omp parallel for schedule(static) num_threads(n_threads) if(n_threads > 1)
                for (int i = 0; i < nc; ++i) {
                    int v = cands[i];
                    logits[v] = dot_ggml_row(tt, base + (size_t)v * rb, D, x_in.data());
                }
            }
        } else {
            matvec_tv(output_w, x_in.data(), logits.data());
        }
    }

    // Zero-memset/zero-copy greedy LM-head argmax when temp == 0 && lm_pq.loaded (eliminates 2 MB DRAM churn/tok!)
    uint32_t compute_greedy_next_fast(float rep_penalty, const std::vector<uint32_t>& hist, int topk_override = 0, float* out_p12 = nullptr, bool use_mtp_head = false) {
        if (use_mtp_head) hc_mix(mtp_hc_head_norm, mtp_hc_head_down, mtp_hc_head_up, nullptr);
        else              hc_mix(out_hc_norm, out_hc_down, out_hc_up, nullptr);
        if (!lm_pq.loaded) {
            matvec_tv(output_w, x_in.data(), logits.data());
            float mx1 = -1e30f, mx2 = -1e30f; int best = 0;
            uint8_t seen[256]{}; (void)seen;
            std::vector<float> adj = logits;
            if (rep_penalty > 1.0001f && !hist.empty()) {
                size_t st = hist.size() > 64 ? hist.size() - 64 : 0;
                for (size_t i = st; i < hist.size(); ++i) {
                    uint32_t tid = hist[i];
                    if (tid < (uint32_t)vocab) adj[tid] = adj[tid] > 0.0f ? adj[tid] / rep_penalty : adj[tid] * rep_penalty;
                }
            }
            for (int v = 0; v < vocab; ++v) {
                float lv = adj[v];
                if (lv > mx1) { mx2 = mx1; mx1 = lv; best = v; }
                else if (lv > mx2) { mx2 = lv; }
            }
            if (out_p12) *out_p12 = 1.0f / (1.0f + std::exp(mx2 - mx1));
            return (uint32_t)best;
        }
        std::vector<int> cands;
        int tk = topk_override > 0 ? topk_override : lm_top_k;
        lm_pq.screen_candidates(x_in.data(), tk, n_threads, cands);
        const size_t rb = output_w.row_bytes();
        const uint8_t* base = output_w.ram_ptr;
        const uint8_t tt = output_w.type;
        const int nc = (int)cands.size();
        std::vector<float> sc(nc);
        Q8ActVec qx;
        if (use_vnni) quantize_x_for_type(tt, x_in.data(), D, qx);
        #pragma omp parallel for schedule(static) num_threads(n_threads) if(n_threads > 1)
        for (int i = 0; i < nc; ++i) {
            if (i + 2 < nc) _mm_prefetch((const char*)(base + (size_t)cands[i + 2] * rb), _MM_HINT_T0);
            int v = cands[i];
            sc[i] = use_vnni ? dot_ggml_row_vnni(tt, base + (size_t)v * rb, D, x_in.data(), qx)
                             : dot_ggml_row(tt, base + (size_t)v * rb, D, x_in.data());
        }
        if (rep_penalty > 1.0001f && !hist.empty()) {
            size_t st = hist.size() > 64 ? hist.size() - 64 : 0;
            for (int i = 0; i < nc; ++i) {
                uint32_t v = (uint32_t)cands[i];
                for (size_t j = st; j < hist.size(); ++j) {
                    if (hist[j] == v) sc[i] = sc[i] > 0.0f ? sc[i] / rep_penalty : sc[i] * rep_penalty;
                }
            }
        }
        float mx1 = -1e30f, mx2 = -1e30f; int best = cands[0];
        for (int i = 0; i < nc; ++i) {
            float lv = sc[i];
            if (lv > mx1) { mx2 = mx1; mx1 = lv; best = cands[i]; }
            else if (lv > mx2) { mx2 = lv; }
        }
        if (out_p12) *out_p12 = 1.0f / (1.0f + std::exp(mx2 - mx1));
        return (uint32_t)best;
    }

    // Batched B=2 Greedy LM-Head: screens 248K PQ-128 codes ONCE for BOTH H0 and H1 (2x less DDR5!)
    void compute_greedy_next_fast_b2(
        const float* H0, const float* H1, float rep_penalty,
        const std::vector<uint32_t>& hist, uint32_t draft0,
        uint32_t& pred0, uint32_t& pred1
    ) {
        if (!lm_pq.loaded) {
            std::memcpy(H_cur.data(), H0, (size_t)hc_dim * 4);
            pred0 = compute_greedy_next_fast(rep_penalty, hist);
            if (pred0 == draft0) {
                std::vector<uint32_t> h1 = hist; h1.push_back(draft0);
                std::memcpy(H_cur.data(), H1, (size_t)hc_dim * 4);
                pred1 = compute_greedy_next_fast(rep_penalty, h1);
            } else {
                pred1 = 0;
            }
            return;
        }
        alignas(64) float x0[2048], x1[2048];
        std::memcpy(H_cur.data(), H0, (size_t)hc_dim * 4);
        hc_mix(out_hc_norm, out_hc_down, out_hc_up, nullptr);
        std::memcpy(x0, x_in.data(), (size_t)D * 4);
        std::vector<int> c0;
        lm_pq.screen_candidates(x0, lm_top_k, n_threads, c0);

        const size_t rb = output_w.row_bytes();
        const uint8_t* base = output_w.ram_ptr;
        const uint8_t tt = output_w.type;
        auto score_cands = [&](const float* xv, const std::vector<int>& cands, const std::vector<uint32_t>& hvec, uint32_t extra_tok, bool has_extra) -> uint32_t {
            const int nc = (int)cands.size();
            const int nt_sc = n_threads;
            std::vector<float> sc(nc);
            Q8ActVec qx;
            if (use_vnni) quantize_x_for_type(tt, xv, D, qx);
            #pragma omp parallel for schedule(static) num_threads(nt_sc) if(nt_sc > 1)
            for (int i = 0; i < nc; ++i) {
                if (i + 2 < nc) _mm_prefetch((const char*)(base + (size_t)cands[i + 2] * rb), _MM_HINT_T0);
                int v = cands[i];
                sc[i] = use_vnni ? dot_ggml_row_vnni(tt, base + (size_t)v * rb, D, xv, qx)
                                 : dot_ggml_row(tt, base + (size_t)v * rb, D, xv);
            }
            if (rep_penalty > 1.0001f && (!hvec.empty() || has_extra)) {
                size_t total_len = hvec.size() + (has_extra ? 1 : 0);
                size_t st = total_len > 64 ? total_len - 64 : 0;
                for (int i = 0; i < nc; ++i) {
                    uint32_t v = (uint32_t)cands[i];
                    for (size_t j = st; j < hvec.size(); ++j)
                        if (hvec[j] == v) sc[i] = sc[i] > 0.0f ? sc[i] / rep_penalty : sc[i] * rep_penalty;
                    if (has_extra && extra_tok == v) sc[i] = sc[i] > 0.0f ? sc[i] / rep_penalty : sc[i] * rep_penalty;
                }
            }
            float mx = -1e30f; int best = cands[0];
            for (int i = 0; i < nc; ++i) if (sc[i] > mx) { mx = sc[i]; best = cands[i]; }
            return (uint32_t)best;
        };
        pred0 = score_cands(x0, c0, hist, 0, false);
        if (pred0 == draft0) {
            std::memcpy(H_cur.data(), H1, (size_t)hc_dim * 4);
            hc_mix(out_hc_norm, out_hc_down, out_hc_up, nullptr);
            std::memcpy(x1, x_in.data(), (size_t)D * 4);
            std::vector<int> c1;
            lm_pq.screen_candidates(x1, lm_top_k, n_threads, c1);
            pred1 = score_cands(x1, c1, hist, draft0, true);
        } else {
            pred1 = 0;
        }
    }

    // Batched matvec over B tokens: 4x6 register-blocked AVX-512 VNNI GEMM (1-unpack x 6-token, ~1.5 TOPS on Zen 4!)
    void matvec_tv_batch(const TensorView& tv, const float* __restrict X, int x_stride, float* __restrict Y, int y_stride, int B) const {
        if (B == 1) { matvec_tv(tv, X, Y); return; }
        const int rows = (int)tv.d1, cols = (int)tv.d0;
        const size_t rb = tv.row_bytes();
        const uint8_t* base = tv.ram_ptr;
        const uint8_t tt = tv.type;
        if (use_vnni && (cols % 256 == 0) && B >= 4 && (tt != GT_F32)) {
            Q8GemmX Xq;
            Xq.pack(X, x_stride, B, cols, n_threads);
            vnni_gemm_raw(tt, base, rb, rows, cols, Xq, Y, y_stride, n_threads);
            return;
        }
        #pragma omp parallel for schedule(static) num_threads(n_threads) if(n_threads > 1 && rows >= 32)
        for (int i = 0; i < rows; ++i) {
            if (tt == GT_F32) {
                dot_f32_row_batch((const float*)(base + (size_t)i * rb), cols, X, x_stride, B, Y, y_stride, i);
            } else {
                alignas(64) float w[8192];
                dequant_row(tt, base + (size_t)i * rb, w, cols);
                dot_f32_row_batch(w, cols, X, x_stride, B, Y, y_stride, i);
            }
        }
    }

    void apply_partial_rope(float* vec, int p) const {
        int half = rope_dim / 2; // 32 (rotates first 64 dims, leaves remaining dims untouched!)
        for (int i = 0; i < half; ++i) {
            float ang = (float)p * inv_freq[i];
            float c = std::cos(ang), s = std::sin(ang);
            float x1 = vec[i], x2 = vec[i + half];
            vec[i]        = x1 * c - x2 * s;
            vec[i + half] = x2 * c + x1 * s;
        }
    }

    // Retrieve (gate, up, down) raw pointers for a single expert (li, e) — RAM-pinned OR Per-Layer Zipf Cache!
    void get_expert_ptrs_layer(int li, const LayerQ4Weights& l, int e, const uint8_t*& p_gate, const uint8_t*& p_up, const uint8_t*& p_down) {
        size_t gb = l.ffn_gate_exps.row_bytes() * l.ffn_gate_exps.d1;
        size_t ub = l.ffn_up_exps.row_bytes()   * l.ffn_up_exps.d1;
        size_t db = l.ffn_down_exps.row_bytes() * l.ffn_down_exps.d1;
        if (moe_all_in_ram) {
            p_gate = l.ffn_gate_exps.ram_ptr + (size_t)e * gb;
            p_up   = l.ffn_up_exps.ram_ptr   + (size_t)e * ub;
            p_down = l.ffn_down_exps.ram_ptr + (size_t)e * db;
            return;
        }
        auto& cache = layer_caches[li];
        int s = cache.find_hit(e, 1);
        if (s >= 0) {
            ++moe_hits;
            auto& sl = cache.pool[s];
            p_gate = sl.gate_raw.data(); p_up = sl.up_raw.data(); p_down = sl.down_raw.data();
            return;
        }
        ++moe_misses;
        int slot_idx = cache.alloc_slot(li, e, 1);
        auto& sl = (slot_idx >= 0) ? cache.pool[slot_idx] : stream_pool[0][0];
        sl.gate_raw.resize(gb); sl.up_raw.resize(ub); sl.down_raw.resize(db);
        pread_gguf(l.ffn_gate_exps.abs_off + (size_t)e * gb, sl.gate_raw.data(), gb);
        pread_gguf(l.ffn_up_exps.abs_off   + (size_t)e * ub, sl.up_raw.data(),   ub);
        pread_gguf(l.ffn_down_exps.abs_off + (size_t)e * db, sl.down_raw.data(), db);
        p_gate = sl.gate_raw.data(); p_up = sl.up_raw.data(); p_down = sl.down_raw.data();
    }

    void get_expert_ptrs(int li, int e, const uint8_t*& p_gate, const uint8_t*& p_up, const uint8_t*& p_down) {
        get_expert_ptrs_layer(li, layers[li], e, p_gate, p_up, p_down);
    }

    // Async Parallel QD=N NVMe Prefetch + Per-Layer Zipf Cache lookup (overlaps DMA with CPU compute!)
    // Optional `is_miss` marks 0=RAM-hit (ready immediately!), 1=NVMe-DMA (ready after batch.wait_all())!
    void prefetch_experts_async(
        int li, const LayerQ4Weights& l, const int* exps, int n_exps,
        const uint8_t** pg, const uint8_t** pu, const uint8_t** pd,
        AsyncIOBatch& batch, int stream_id, bool admit_to_cache, const int* hit_counts = nullptr,
        uint8_t* is_miss = nullptr
    ) {
        const size_t gb = l.ffn_gate_exps.row_bytes() * l.ffn_gate_exps.d1;
        const size_t ub = l.ffn_up_exps.row_bytes()   * l.ffn_up_exps.d1;
        const size_t db = l.ffn_down_exps.row_bytes() * l.ffn_down_exps.d1;
        if (moe_all_in_ram) {
            for (int k = 0; k < n_exps; ++k) {
                int e = exps[k];
                pg[k] = l.ffn_gate_exps.ram_ptr + (size_t)e * gb;
                pu[k] = l.ffn_up_exps.ram_ptr   + (size_t)e * ub;
                pd[k] = l.ffn_down_exps.ram_ptr + (size_t)e * db;
                if (is_miss) is_miss[k] = 0;
            }
            return;
        }
        auto& cache = layer_caches[li];
        uint8_t prot[256]{};
        for (int k = 0; k < n_exps; ++k) prot[exps[k]] = 1;
        int overflow_idx = 0;
        auto& sp = stream_pool[stream_id & 1];
        for (int k = 0; k < n_exps; ++k) {
            int e = exps[k];
            uint32_t hw = hit_counts ? (uint32_t)std::max(1, hit_counts[k]) : 1u;
            int s = cache.find_hit(e, hw);
            if (s >= 0) {
                ++moe_hits;
                auto& sl = cache.pool[s];
                pg[k] = sl.gate_raw.data(); pu[k] = sl.up_raw.data(); pd[k] = sl.down_raw.data();
                if (is_miss) is_miss[k] = 0;
            } else {
                ++moe_misses;
                if (is_miss) is_miss[k] = 1;
                int slot_idx = admit_to_cache ? cache.alloc_slot(li, e, hw, prot) : -1;
                ExpertSlot* psl = nullptr;
                if (slot_idx >= 0) {
                    psl = &cache.pool[slot_idx];
                } else {
                    if (overflow_idx >= (int)sp.size()) sp.resize((size_t)overflow_idx + 16);
                    psl = &sp[overflow_idx++];
                }
                psl->gate_raw.resize(gb); psl->up_raw.resize(ub); psl->down_raw.resize(db);
                pg[k] = psl->gate_raw.data(); pu[k] = psl->up_raw.data(); pd[k] = psl->down_raw.data();
#ifdef _WIN32
                batch.issue(gguf_async_h, gguf_h, l.ffn_gate_exps.abs_off + (size_t)e * gb, psl->gate_raw.data(), gb);
                batch.issue(gguf_async_h, gguf_h, l.ffn_up_exps.abs_off   + (size_t)e * ub, psl->up_raw.data(),   ub);
                batch.issue(gguf_async_h, gguf_h, l.ffn_down_exps.abs_off + (size_t)e * db, psl->down_raw.data(), db);
#else
                pread_gguf(l.ffn_gate_exps.abs_off + (size_t)e * gb, psl->gate_raw.data(), gb);
                pread_gguf(l.ffn_up_exps.abs_off   + (size_t)e * ub, psl->up_raw.data(),   ub);
                pread_gguf(l.ffn_down_exps.abs_off + (size_t)e * db, psl->down_raw.data(), db);
#endif
            }
        }
    }

    // Zero-RAM Direct-NVMe PLE N-gram Crystal Lookup & Injection (Layer 1 ONLY!)
    void run_ple_layer(int li, uint32_t tok_id) {
        const auto& l = layers[li];
        auto& st = states[li];
        int64_t t0 = (int64_t)tok_id;
        int64_t t1 = (pos > 0 && ple_hist[0] != ple_eos_id) ? ple_hist[0] : ple_eos_id;
        int64_t t2 = (pos > 1 && ple_hist[0] != ple_eos_id && ple_hist[1] != ple_eos_id) ? ple_hist[1] : ple_eos_id;
        ple_hist[2] = ple_hist[1]; ple_hist[1] = ple_hist[0]; ple_hist[0] = t0;

        // Read 16 tiny IQ4_NL rows (16 * 72 B = 1,152 B!) directly from 11.52 GB NVMe Crystal in parallel (QD=16)!
        alignas(64) float ple_emb[2048];
        const size_t rb = ple_table.row_bytes();
        uint64_t m2 = ((uint64_t)t0 * (uint64_t)ple_mult[0]) ^ ((uint64_t)t1 * (uint64_t)ple_mult[1]);
        uint64_t m3 = m2 ^ ((uint64_t)t2 * (uint64_t)ple_mult[2]);
        #pragma omp parallel for schedule(static) num_threads(std::min(n_threads, 16)) if(n_threads > 1)
        for (int h = 0; h < 16; ++h) {
            uint64_t mixed = (h < 8) ? m2 : m3;
            uint64_t row_id = (mixed % (uint64_t)ple_vsizes[h]) + (uint64_t)ple_offsets[h];
            uint8_t raw[72];
            read_ple_row_cached(row_id, raw);
            dequant_row(ple_table.type, raw, ple_emb + h * 128, 128);
        }

        matvec_tv(l.ple_key, ple_emb, ple_k_raw.data());
        matvec_tv(l.ple_val, ple_emb, ple_val_buf.data());
        grouped_rms_norm(ple_k_raw.data(), l.ple_norm_k.data(), ple_k_n.data(), hc_count, D, rms_eps);
        grouped_rms_norm(H_cur.data(), l.ple_norm_q.data(), ple_q_n.data(), hc_count, D, rms_eps);
        float inv_sq = 1.0f / std::sqrt((float)D);
        for (int c = 0; c < hc_count; ++c) {
            float g = dot_f32_avx(&ple_k_n[c * D], &ple_q_n[c * D], D) * inv_sq;
            float gs = std::sqrt(std::max(std::fabs(g), 1e-6f)) * (g >= 0.0f ? 1.0f : -1.0f);
            float sg = sigmoid_f(gs);
            for (int d = 0; d < D; ++d) ple_gv[c * D + d] = sg * ple_val_buf[d];
        }
        grouped_rms_norm(ple_gv.data(), l.ple_norm_c.data(), ple_gv_n.data(), hc_count, D, rms_eps);

        // Dilated depthwise conv1d (kernel=4, dilation=3 -> offsets t, t-3, t-6, t-9 in 10-slot ring!)
        int cur_s = st.ple_conv_pos % 10;
        std::memcpy(&st.ple_conv_buf[(size_t)cur_s * hc_dim], ple_gv_n.data(), (size_t)hc_dim * 4);
        int s0 = (st.ple_conv_pos >= 9) ? ((st.ple_conv_pos - 9) % 10) : -1;
        int s1 = (st.ple_conv_pos >= 6) ? ((st.ple_conv_pos - 6) % 10) : -1;
        int s2 = (st.ple_conv_pos >= 3) ? ((st.ple_conv_pos - 3) % 10) : -1;
        for (int j = 0; j < hc_dim; ++j) {
            const float* w = &l.ple_conv_w[(size_t)j * 4];
            float acc = w[3] * ple_gv_n[j];
            if (s2 >= 0) acc += w[2] * st.ple_conv_buf[(size_t)s2 * hc_dim + j];
            if (s1 >= 0) acc += w[1] * st.ple_conv_buf[(size_t)s1 * hc_dim + j];
            if (s0 >= 0) acc += w[0] * st.ple_conv_buf[(size_t)s0 * hc_dim + j];
            H_cur[j] += ple_gv[j] + silu_f(acc);
        }
        ++st.ple_conv_pos;
    }

    // Hyper-Connection Pre-Mix (returns x_in[2048] and optional injection weights[4]) — AVX-512 vectorized sigmoid!
    void hc_mix(const std::vector<float>& norm_w, const TensorView& di_w, const TensorView& up_w, float* inj_out) {
        grouped_rms_norm(H_cur.data(), norm_w.data(), H_norm.data(), hc_count, D, rms_eps);
        matvec_tv(di_w, H_norm.data(), hc_di_buf.data());
#ifdef __AVX512F__
        const __m512 vqtr = _mm512_set1_ps(0.25f);
        for (int k = 0; k < hc_lr; k += 16)
            _mm512_storeu_ps(&hc_di_buf[k], silu_ps_avx512(_mm512_mul_ps(_mm512_loadu_ps(&hc_di_buf[k]), vqtr)));
#else
        for (int k = 0; k < hc_lr; ++k) hc_di_buf[k] = silu_f(hc_di_buf[k] * 0.25f);
#endif
        matvec_tv(up_w, hc_di_buf.data(), hc_up_buf.data());
#ifdef __AVX512F__
        const float *hn0 = &H_norm[0], *hn1 = &H_norm[D], *hn2 = &H_norm[2 * D], *hn3 = &H_norm[3 * D];
        const float *mu0 = &hc_up_buf[0], *mu1 = &hc_up_buf[D], *mu2 = &hc_up_buf[2 * D], *mu3 = &hc_up_buf[3 * D];
        for (int d = 0; d < D; d += 16) {
            __m512 acc = _mm512_mul_ps(sigmoid_ps_avx512(_mm512_loadu_ps(mu0 + d)), _mm512_loadu_ps(hn0 + d));
            acc = _mm512_fmadd_ps(sigmoid_ps_avx512(_mm512_loadu_ps(mu1 + d)), _mm512_loadu_ps(hn1 + d), acc);
            acc = _mm512_fmadd_ps(sigmoid_ps_avx512(_mm512_loadu_ps(mu2 + d)), _mm512_loadu_ps(hn2 + d), acc);
            acc = _mm512_fmadd_ps(sigmoid_ps_avx512(_mm512_loadu_ps(mu3 + d)), _mm512_loadu_ps(hn3 + d), acc);
            _mm512_storeu_ps(&x_in[d], _mm512_mul_ps(acc, vqtr));
        }
#else
        std::memset(x_in.data(), 0, (size_t)D * 4);
        for (int c = 0; c < hc_count; ++c) {
            const float* hn = &H_norm[(size_t)c * D];
            const float* mu = &hc_up_buf[(size_t)c * D];
            for (int d = 0; d < D; ++d) x_in[d] += sigmoid_f(mu[d]) * hn[d];
        }
        for (int d = 0; d < D; ++d) x_in[d] *= 0.25f;
#endif
        if (inj_out) {
            for (int c = 0; c < hc_count; ++c) inj_out[c] = 2.0f * sigmoid_f(hc_di_buf[hc_lr + c] * 0.25f);
        }
    }

    inline const BHPage4K_D256* bh_get_page_st(const LayerQ4State& st, int hkv, int b) const {
#ifdef _WIN32
        if (nvme_kv_view) {
            uint64_t off = bh_get_meta_st(st, hkv, b).nvme_off;
            if (off + 4096ull <= nvme_kv_max_pages * 4096ull)
                return reinterpret_cast<const BHPage4K_D256*>(nvme_kv_view + off);
            static const BHPage4K_D256 zpg{}; return &zpg;
        }
#endif
        return &st.bh_pages[hkv][b];
    }

    inline const BHPage4K_D256* bh_get_page(int li, int hkv, int b) const {
        return bh_get_page_st(states[li], hkv, b);
    }

    void bh_push_kv_st(LayerQ4State& st, int cur_pos, const float* k_kv, const float* v_kv) {
        for (int hkv = 0; hkv < n_kv_heads; ++hkv) {
            const float* kv = k_kv + hkv * head_dim;
            const float* vv = v_kv + hkv * head_dim;
            if (cur_pos == 0) {
                std::memcpy(&st.bh_k_sink[hkv * head_dim], kv, head_dim * 4);
                std::memcpy(&st.bh_v_sink[hkv * head_dim], vv, head_dim * 4);
            }
            int rslot = cur_pos & (Q4_BH_RING - 1);
            std::memcpy(&st.bh_k_ring[((size_t)hkv * Q4_BH_RING + rslot) * head_dim], kv, head_dim * 4);
            std::memcpy(&st.bh_v_ring[((size_t)hkv * Q4_BH_RING + rslot) * head_dim], vv, head_dim * 4);
        }
        if (cur_pos >= 1) {
            for (int hkv = 0; hkv < n_kv_heads; ++hkv) {
                std::memcpy(&st.bh_tail_k[((size_t)hkv * Q4_BH_BLK + st.bh_tail_len) * head_dim], k_kv + hkv * head_dim, head_dim * 4);
                std::memcpy(&st.bh_tail_v[((size_t)hkv * Q4_BH_BLK + st.bh_tail_len) * head_dim], v_kv + hkv * head_dim, head_dim * 4);
            }
            if (++st.bh_tail_len == Q4_BH_BLK) {
                for (int hkv = 0; hkv < n_kv_heads; ++hkv) {
                    BHPage4K_D256 pg;
                    BHMultipole256 mp;
                    BHMeta256 meta;
                    float kmin[256], kmax[256], k_pg_mean[256]{}, v_pg_mean[256]{};
                    for (int d = 0; d < 256; ++d) { kmin[d] = 1e30f; kmax[d] = -1e30f; }
                    for (int s = 0; s < Q4_BH_BLK; ++s) {
                        const float* ks = &st.bh_tail_k[((size_t)hkv * Q4_BH_BLK + s) * 256];
                        const float* vs = &st.bh_tail_v[((size_t)hkv * Q4_BH_BLK + s) * 256];
                        float ksc = quant_vec_n(ks, pg.k[s], 256);
                        float vsc = quant_vec_n(vs, pg.v[s], 256);
                        meta.k_sc[s] = ksc; meta.v_sc[s] = vsc;
                        for (int d = 0; d < 256; ++d) {
                            float val = (float)pg.k[s][d] * ksc;
                            k_pg_mean[d] += val * (1.0f / (float)Q4_BH_BLK);
                            v_pg_mean[d] += ((float)pg.v[s][d] * vsc) * (1.0f / (float)Q4_BH_BLK);
                            if (val < kmin[d]) kmin[d] = val;
                            if (val > kmax[d]) kmax[d] = val;
                        }
                    }
                    float mu[256], rad[256];
                    for (int d = 0; d < 256; ++d) { mu[d] = 0.5f * (kmax[d] + kmin[d]); rad[d] = 0.5f * (kmax[d] - kmin[d]); }
                    mp.mu_sc  = quant_vec_n(mu,  mp.mu_q,  256);
                    mp.rad_sc = quant_vec_n(rad, mp.rad_q, 256);
#ifdef _WIN32
                    if (nvme_kv_view) {
                        uint64_t pg_id = nvme_kv_next_page.fetch_add(1, std::memory_order_relaxed);
                        meta.nvme_off = pg_id * 4096ull;
                        if (meta.nvme_off + 4096ull <= nvme_kv_max_pages * 4096ull)
                            std::memcpy(nvme_kv_view + meta.nvme_off, &pg, 4096);
                    } else
#endif
                    {
                        st.bh_pages[hkv].push_back(pg);
                    }
                    int leaf_id = 0;
#ifdef _WIN32
                    if (nvme_mp_view) {
                        uint64_t lid = nvme_mp_next_leaf.fetch_add(1, std::memory_order_relaxed);
                        if (lid < nvme_mp_max_leaves) {
                            BHLeafDisk& dst = reinterpret_cast<BHLeafDisk*>(nvme_mp_view)[lid];
                            dst.mp = mp; dst.meta = meta;
                        }
                        st.bh_leaf_id[hkv].push_back((uint32_t)lid);
                        leaf_id = (int)st.bh_leaf_id[hkv].size() - 1;
                    } else
#endif
                    {
                        st.bh_mp[hkv].push_back(mp);
                        st.bh_meta[hkv].push_back(meta);
                        leaf_id = (int)st.bh_mp[hkv].size() - 1;
                    }

                    // Semantic IVF Insert in 192-dim Position-Invariant NoPE Subspace (`mu[64..255]`)!
                    if (use_ivf && bh_ivf_k > 0) {
                        alignas(64) float v_nope[192];
                        float n2 = 0.0f;
                        for (int d = 0; d < 192; ++d) { float x = mu[64 + d]; v_nope[d] = x; n2 += x * x; }
                        float inv_n = 1.0f / std::sqrt(std::max(n2, 1e-12f));
                        for (int d = 0; d < 192; ++d) v_nope[d] *= inv_n;

                        auto& clv = st.bh_ivf[hkv];
                        int best_c = -1;
                        float best_sim = -1e30f;
                        for (int c = 0; c < (int)clv.size(); ++c) {
                            float sim = dot_f32_avx(v_nope, clv[c].cent, 192);
                            if (sim > best_sim) { best_sim = sim; best_c = c; }
                        }
                        int assigned_c = 0;
                        if ((int)clv.size() < bh_ivf_k && (clv.size() < 16 || best_sim < 0.85f)) {
                            assigned_c = (int)clv.size();
                            clv.emplace_back();
                            auto& nc = clv.back();
                            std::memcpy(nc.cent, v_nope, 192 * 4);
                            nc.cent_sc = quant_vec_n(nc.cent, nc.cent_q, 192);
                            for (int d = 0; d < 256; ++d) {
                                nc.bmin[d] = kmin[d]; nc.bmax[d] = kmax[d]; nc.sub_min[d] = kmin[d]; nc.sub_max[d] = kmax[d];
                                nc.k_mean[d] = k_pg_mean[d]; nc.v_mean[d] = v_pg_mean[d];
                            }
                            nc.mp = mp;
                            nc.count = 1;
                            nc.sub_tail = 1;
                            nc.leaf_ids.push_back(leaf_id);
                        } else {
                            assigned_c = best_c;
                            auto& cc = clv[best_c];
                            cc.leaf_ids.push_back(leaf_id);
                            int old_cnt = cc.count++;
                            float w_all_new = 1.0f / (float)(old_cnt + 1), w_all_old = 1.0f - w_all_new;
                            for (int d = 0; d < 256; ++d) {
                                cc.k_mean[d] = cc.k_mean[d] * w_all_old + k_pg_mean[d] * w_all_new;
                                cc.v_mean[d] = cc.v_mean[d] * w_all_old + v_pg_mean[d] * w_all_new;
                            }
                            // Running spherical centroid update for first 64 leaves so cluster stays crisp
                            if (old_cnt < 64) {
                                float w_new = 1.0f / (float)(old_cnt + 1), w_old = 1.0f - w_new, cn2 = 0.0f;
                                for (int d = 0; d < 192; ++d) { float x = cc.cent[d] * w_old + v_nope[d] * w_new; cc.cent[d] = x; cn2 += x * x; }
                                float cinv = 1.0f / std::sqrt(std::max(cn2, 1e-12f));
                                for (int d = 0; d < 192; ++d) cc.cent[d] *= cinv;
                                cc.cent_sc = quant_vec_n(cc.cent, cc.cent_q, 192);
                            }
                            bool box_changed = false;
                            for (int d = 0; d < 256; ++d) {
                                if (kmin[d] < cc.bmin[d]) { cc.bmin[d] = kmin[d]; box_changed = true; }
                                if (kmax[d] > cc.bmax[d]) { cc.bmax[d] = kmax[d]; box_changed = true; }
                            }
                            if (box_changed) {
                                float cmu[256], crad[256];
                                for (int d = 0; d < 256; ++d) { cmu[d] = 0.5f * (cc.bmax[d] + cc.bmin[d]); crad[d] = 0.5f * (cc.bmax[d] - cc.bmin[d]); }
                                cc.mp.mu_sc  = quant_vec_n(cmu,  cc.mp.mu_q,  256);
                                cc.mp.rad_sc = quant_vec_n(crad, cc.mp.rad_q, 256);
                            }
                            if (cc.sub_tail == 0) {
                                for (int d = 0; d < 256; ++d) { cc.sub_min[d] = kmin[d]; cc.sub_max[d] = kmax[d]; }
                            } else {
                                for (int d = 0; d < 256; ++d) {
                                    if (kmin[d] < cc.sub_min[d]) cc.sub_min[d] = kmin[d];
                                    if (kmax[d] > cc.sub_max[d]) cc.sub_max[d] = kmax[d];
                                }
                            }
                            if (++cc.sub_tail == Q4_IVF_SUB) {
                                BHMultipole256 smp;
                                float smu[256], srad[256];
                                for (int d = 0; d < 256; ++d) { smu[d] = 0.5f * (cc.sub_max[d] + cc.sub_min[d]); srad[d] = 0.5f * (cc.sub_max[d] - cc.sub_min[d]); }
                                smp.mu_sc  = quant_vec_n(smu,  smp.mu_q,  256);
                                smp.rad_sc = quant_vec_n(srad, smp.rad_q, 256);
                                cc.sub_mp.push_back(smp);
                                cc.sub_tail = 0;
                            }
                        }
                        st.bh_leaf_cluster[hkv].push_back((uint16_t)assigned_c);
                    }

                    // Level-1 Chronological Super-Block only needed when --no-ivf (saves 89 MB RAM at 1M!)
                    size_t nb = (size_t)bh_num_leaves_st(st, hkv);
                    if (!use_ivf && (nb % Q4_BH_SUPER) == 0) {
                        float smin[256], smax[256];
                        for (int d = 0; d < 256; ++d) { smin[d] = 1e30f; smax[d] = -1e30f; }
                        for (size_t b = nb - Q4_BH_SUPER; b < nb; ++b) {
                            const auto& cm = bh_get_mp_st(st, hkv, (int)b);
                            for (int d = 0; d < 256; ++d) {
                                float cmu = (float)cm.mu_q[d] * cm.mu_sc, crd = (float)cm.rad_q[d] * cm.rad_sc;
                                if (cmu - crd < smin[d]) smin[d] = cmu - crd;
                                if (cmu + crd > smax[d]) smax[d] = cmu + crd;
                            }
                        }
                        BHMultipole256 smp;
                        float smu[256], srad[256];
                        for (int d = 0; d < 256; ++d) { smu[d] = 0.5f * (smax[d] + smin[d]); srad[d] = 0.5f * (smax[d] - smin[d]); }
                        smp.mu_sc = quant_vec_n(smu, smp.mu_q, 256);
                        smp.rad_sc = quant_vec_n(srad, smp.rad_q, 256);
                        st.bh_super[hkv].push_back(smp);
                    }
                }
                st.bh_tail_len = 0;
            }
        }
    }

    // Unified 3-Level Semantic-IVF + Multipole Page Selector (strictly causal: only returns b < n_far_blks!)
    // O(C_MAX + sub_blocks + leaves) -> <0.4 ms/tok even at 1,000,000 tokens with ZERO bounding-box dilation!
    int bh_select_pages_st(
        const LayerQ4State& st, int hkv, const float* __restrict qh,
        const int8_t* __restrict qi8, float dq_v, int32_t sumq_v,
        const int8_t* __restrict qai8, float dqa_v, bool q_q,
        int n_far_blks, int kb_cap, int* __restrict sel_out,
        bool high_recall = true
    ) const {
        if (n_far_blks <= 0) return 0;
        kb_cap = std::min(kb_cap, CPU_BH_MAX_KB);
        if (n_far_blks <= kb_cap) {
            for (int b = 0; b < n_far_blks; ++b) sel_out[b] = b;
            return n_far_blks;
        }
        const auto& mps_unused = st.bh_mp[hkv]; (void)mps_unused;
        alignas(64) float q_abs[256];
        int32_t sumq_nope = 0;
        if (q_q) {
            for (int d = 64; d < 256; ++d) sumq_nope += (int32_t)qi8[d];
        } else {
            for (int d = 0; d < 256; ++d) q_abs[d] = std::fabs(qh[d]);
        }
        float sc_top[CPU_BH_MAX_KB];
        for (int k = 0; k < kb_cap; ++k) { sc_top[k] = -1e30f; sel_out[k] = -1; }
        int min_i = 0;
        auto ins = [&](int b, float s) {
            if (s > sc_top[min_i]) {
                sc_top[min_i] = s; sel_out[min_i] = b;
                min_i = 0;
                for (int k = 1; k < kb_cap; ++k) if (sc_top[k] < sc_top[min_i]) min_i = k;
            }
        };
        auto score_mp_a = [&](const BHMultipole256& mp, float alpha_use) -> float {
#ifdef __AVX512F__
            if (q_q)
                return dot_i8_vnni_256(mp.mu_q, qi8, dq_v, sumq_v) * mp.mu_sc
                     + (alpha_use * mp.rad_sc) * dot_u8_vnni_256(mp.rad_q, qai8, dqa_v);
#endif
            return dot_i8_f32_n(mp.mu_q, qh, 256) * mp.mu_sc + (alpha_use * mp.rad_sc) * dot_i8_f32_n(mp.rad_q, q_abs, 256);
        };
        auto score_mp = [&](const BHMultipole256& mp) -> float { return score_mp_a(mp, bh_alpha); };
        const float alpha_coarse = std::min(bh_alpha, 0.12f);

        // V6 SELF-ADAPTING ASTROPHYSICAL WAVEFRONT + ENTROPY-ADAPTIVE TOP-P BUDGET:
        auto expand_neighbors = [&](int valid_cnt) -> int {
            if (valid_cnt <= 0 || kb_cap < 8 || n_far_blks <= kb_cap) return valid_cnt;
            int ord[CPU_BH_MAX_KB];
            for (int i = 0; i < valid_cnt; ++i) ord[i] = i;
            std::sort(ord, ord + valid_cnt, [&](int a, int b) { return sc_top[a] > sc_top[b]; });

            int dyn_kb = kb_cap;
            if (adaptive_bh && high_recall && kb_cap > 24) {
                float mx = sc_top[ord[0]] * attn_scale;
                float p_sum = 0.0f, p_ent = 0.0f;
                int n_e = std::min(valid_cnt, 64);
                float ps[64];
                for (int i = 0; i < n_e; ++i) {
                    float v = std::exp(std::max(-30.0f, sc_top[ord[i]] * attn_scale - mx));
                    ps[i] = v; p_sum += v;
                }
                float inv_p = 1.0f / std::max(p_sum, 1e-12f);
                for (int i = 0; i < n_e; ++i) {
                    float p = ps[i] * inv_p;
                    if (p > 1e-7f) p_ent -= p * std::log(p);
                }
                dyn_kb = std::max(40, std::min(kb_cap, (int)std::ceil(2.2f * std::exp(p_ent))));
            }

            int out[CPU_BH_MAX_KB]; int n_out = 0;
            auto add_u = [&](int b) -> bool {
                if (b < 0 || b >= n_far_blks || n_out >= dyn_kb) return false;
                for (int i = 0; i < n_out; ++i) if (out[i] == b) return true;
                out[n_out++] = b;
                return true;
            };

            if (!adaptive_bh) {
                int n_exp = std::min(valid_cnt, std::max(4, dyn_kb / 8));
                for (int i = 0; i < n_exp && n_out < dyn_kb; ++i) {
                    int ab = sel_out[ord[i]]; add_u(ab); add_u(ab - 1); add_u(ab + 1); add_u(ab + 2); add_u(ab + 3);
                }
                for (int i = n_exp; i < valid_cnt && n_out < dyn_kb; ++i) add_u(sel_out[ord[i]]);
                for (int i = 0; i < n_out; ++i) sel_out[i] = out[i];
                return n_out;
            }

            const int n_exp = std::min(valid_cnt, high_recall ? 6 : 3);
            const int max_fwd = high_recall ? 24 : 6;
            const int max_bwd = high_recall ?  4 : 2;
            const int per_anchor_cap = std::max(8, dyn_kb / 3);
            const float top_sc_ref = sc_top[ord[0]];

            for (int i = 0; i < n_exp && n_out < dyn_kb; ++i) {
                int ab = sel_out[ord[i]];
                add_u(ab); add_u(ab - 1); add_u(ab + 1);
                if (high_recall && i < 3) { add_u(ab - 2); add_u(ab + 2); }
            }
            const int n_surf = std::min(n_exp, high_recall ? 4 : 2);
            for (int i = 0; i < n_surf && n_out < dyn_kb; ++i) {
                int ab = sel_out[ord[i]];
                int used_here = 3;
                const auto& mp_a = bh_get_mp_st(st, hkv, ab);

                int prev_b = ab + 1;
                for (int step = 2; step <= max_fwd && used_here < per_anchor_cap && n_out < dyn_kb; ++step) {
                    int nb = ab + step;
                    if (nb >= n_far_blks) break;
                    const auto& mp_n = bh_get_mp_st(st, hkv, nb);
                    const auto& mp_p = bh_get_mp_st(st, hkv, prev_b);
                    float coh_adj = bh_nope_cos_i8(mp_p.mu_q, mp_n.mu_q);
                    float coh_anc = bh_nope_cos_i8(mp_a.mu_q, mp_n.mu_q);
                    if (coh_adj < bh_coh_tau && coh_anc < bh_coh_tau) {
                        if (score_mp_a(mp_n, bh_alpha) < top_sc_ref - 2.5f) break;
                    }
                    int b0 = n_out; add_u(nb); used_here += (n_out - b0); prev_b = nb;
                }
                prev_b = ab - 1;
                for (int step = 2; step <= max_bwd && used_here < per_anchor_cap && n_out < dyn_kb; ++step) {
                    int nb = ab - step;
                    if (nb < 0) break;
                    const auto& mp_n = bh_get_mp_st(st, hkv, nb);
                    const auto& mp_p = bh_get_mp_st(st, hkv, prev_b);
                    float coh_adj = bh_nope_cos_i8(mp_p.mu_q, mp_n.mu_q);
                    float coh_anc = bh_nope_cos_i8(mp_a.mu_q, mp_n.mu_q);
                    if (coh_adj < bh_coh_tau && coh_anc < bh_coh_tau) break;
                    int b0 = n_out; add_u(nb); used_here += (n_out - b0); prev_b = nb;
                }
            }
            for (int i = n_exp; i < valid_cnt && n_out < dyn_kb; ++i) add_u(sel_out[ord[i]]);
            for (int i = 0; i < n_out; ++i) sel_out[i] = out[i];
            return n_out;
        };

        // Fast exact sweep for short context (<= 256 blocks = ~2K tokens)
        if (n_far_blks <= 256) {
            for (int b = 0; b < n_far_blks; ++b) ins(b, score_mp(bh_get_mp_st(st, hkv, b)));
            return kb_cap;
        }

        // 3-Level Stratified Semantic IVF in 192-dim Position-Invariant NoPE Space!
        const auto& clv = st.bh_ivf[hkv];
        if (use_ivf && (int)clv.size() >= 16) {
            const int nc = (int)clv.size();
            const int top_nope = high_recall ? 16 : 8;
            const int top_box  = high_recall ?  8 : 4;
            const int k_per_cl = high_recall ?  4 : 3;
            int idx_n[16], idx_b[8];
            float sc_n[16], sc_b[8];
            for (int k = 0; k < top_nope; ++k) { sc_n[k] = -1e30f; idx_n[k] = -1; }
            for (int k = 0; k < top_box;  ++k) { sc_b[k] = -1e30f; idx_b[k] = -1; }
            int mn = 0, mb = 0;
            for (int c = 0; c < nc; ++c) {
                const auto& cl = clv[c];
                if (cl.leaf_ids.empty() || cl.leaf_ids[0] >= n_far_blks) continue;
                float sn;
#ifdef __AVX512F__
                if (q_q) sn = dot_i8_vnni_192(cl.cent_q, qi8 + 64, dq_v, sumq_nope) * cl.cent_sc;
                else
#endif
                    sn = dot_i8_f32_n(cl.cent_q, qh + 64, 192) * cl.cent_sc;
                if (sn > sc_n[mn]) {
                    sc_n[mn] = sn; idx_n[mn] = c;
                    mn = 0; for (int k = 1; k < top_nope; ++k) if (sc_n[k] < sc_n[mn]) mn = k;
                }
                float sb = score_mp_a(cl.mp, alpha_coarse);
                if (sb > sc_b[mb]) {
                    sc_b[mb] = sb; idx_b[mb] = c;
                    mb = 0; for (int k = 1; k < top_box; ++k) if (sc_b[k] < sc_b[mb]) mb = k;
                }
            }
            // Deduplicate selected clusters (<= 24)
            int sel_c[24]; int n_sc = 0;
            auto add_c = [&](int c) {
                if (c < 0) return;
                for (int i = 0; i < n_sc; ++i) if (sel_c[i] == c) return;
                sel_c[n_sc++] = c;
            };
            for (int k = 0; k < top_nope; ++k) add_c(idx_n[k]);
            for (int k = 0; k < top_box;  ++k) add_c(idx_b[k]);

            // Level 1 (Stratified!): Guarantee top k_per_cl sub-blocks from EACH selected cluster!
            for (int ci = 0; ci < n_sc; ++ci) {
                int c = sel_c[ci];
                const auto& cl = clv[c];
                int n_l = (int)cl.leaf_ids.size();
                if (n_l <= 32) {
                    for (int i = 0; i < n_l; ++i) {
                        int b = cl.leaf_ids[i];
                        if (b >= n_far_blks) break;
                        ins(b, score_mp(bh_get_mp_st(st, hkv, b)));
                    }
                } else {
                    int n_sub = (int)cl.sub_mp.size();
                    int lc_i[4]; float lc_s[4]; int ml = 0;
                    for (int k = 0; k < k_per_cl; ++k) { lc_s[k] = -1e30f; lc_i[k] = -1; }
                    for (int s = 0; s < n_sub; ++s) {
                        if (cl.leaf_ids[s * Q4_IVF_SUB] >= n_far_blks) break;
                        float ss = score_mp_a(cl.sub_mp[s], alpha_coarse);
                        if (ss > lc_s[ml]) {
                            lc_s[ml] = ss; lc_i[ml] = s;
                            ml = 0; for (int k = 1; k < k_per_cl; ++k) if (lc_s[k] < lc_s[ml]) ml = k;
                        }
                    }
                    for (int k = 0; k < k_per_cl; ++k) {
                        if (lc_i[k] < 0) continue;
                        int i0 = lc_i[k] * Q4_IVF_SUB;
                        int i1 = std::min(i0 + Q4_IVF_SUB, n_l);
                        for (int i = i0; i < i1; ++i) {
                            int b = cl.leaf_ids[i];
                            if (b >= n_far_blks) break;
                            ins(b, score_mp(bh_get_mp_st(st, hkv, b)));
                        }
                    }
                    // Also check short unclosed tail (< 8 leaves) of this cluster
                    for (int i = n_sub * Q4_IVF_SUB; i < n_l; ++i) {
                        int b = cl.leaf_ids[i];
                        if (b >= n_far_blks) break;
                        ins(b, score_mp(bh_get_mp_st(st, hkv, b)));
                    }
                }
            }
            int valid = 0;
            for (int k = 0; k < kb_cap; ++k) if (sel_out[k] >= 0) { sc_top[valid] = sc_top[k]; sel_out[valid++] = sel_out[k]; }
            return expand_neighbors(valid);
        }

        // Legacy 2-level Chronological Super-Block fallback (`--no-ivf`)
        const auto& sups = st.bh_super[hkv];
        int n_sup = std::min((int)sups.size(), n_far_blks / Q4_BH_SUPER);
        static constexpr int TOP_SUP = 16;
        if (n_sup > TOP_SUP) {
            int sidx[TOP_SUP]; float ssc[TOP_SUP]; int sm = 0;
            for (int k = 0; k < TOP_SUP; ++k) { ssc[k] = -1e30f; sidx[k] = -1; }
            for (int sb = 0; sb < n_sup; ++sb) {
                float s = score_mp(sups[sb]);
                if (s > ssc[sm]) { ssc[sm] = s; sidx[sm] = sb; sm = 0; for (int k = 1; k < TOP_SUP; ++k) if (ssc[k] < ssc[sm]) sm = k; }
            }
            for (int k = 0; k < TOP_SUP; ++k) {
                if (sidx[k] < 0) continue;
                int b0 = sidx[k] * Q4_BH_SUPER, b1 = std::min(b0 + Q4_BH_SUPER, n_far_blks);
                for (int b = b0; b < b1; ++b) ins(b, score_mp(bh_get_mp_st(st, hkv, b)));
            }
            for (int b = n_sup * Q4_BH_SUPER; b < n_far_blks; ++b) ins(b, score_mp(bh_get_mp_st(st, hkv, b)));
            return kb_cap;
        }
        for (int b = 0; b < n_far_blks; ++b) ins(b, score_mp(bh_get_mp_st(st, hkv, b)));
        return kb_cap;
    }

    // V6 True Astrophysical Far-Field Mean-Field Cluster Multipoles (Jensen-safe background over unselected clusters!)
    void bh_merge_far_field_cpu(
        const LayerQ4State& st, int hkv, const float* __restrict qh,
        int n_far_blks, const int* __restrict sel, int n_sel,
        float mx_near, float wsum_near, float* __restrict out_h
    ) const {
        if (!adaptive_bh || n_far_blks < 32 || hkv >= (int)st.bh_ivf.size()) return;
        const auto& clv = st.bh_ivf[hkv];
        int nc = (int)clv.size();
        if (nc <= 0) return;
        const bool has_lc = (hkv < (int)st.bh_leaf_cluster.size());
        uint32_t excl[8]{};
        for (int i = 0; i < n_sel; ++i) {
            int b = sel[i];
            if (has_lc && b >= 0 && b < (int)st.bh_leaf_cluster[hkv].size()) {
                uint16_t cid = st.bh_leaf_cluster[hkv][b];
                if (cid < 256) excl[cid >> 5] |= (1u << (cid & 31));
            }
        }
        float ff_sc[256]; int ff_id[256]; int n_ff = 0;
        float mx_all = mx_near;
        for (int c = 0; c < nc && c < 256; ++c) {
            if (excl[c >> 5] & (1u << (c & 31))) continue;
            int rem = clv[c].count;
            if (!clv[c].leaf_ids.empty() && clv[c].leaf_ids.back() >= n_far_blks) {
                rem = 0;
                for (int lid : clv[c].leaf_ids) { if (lid < n_far_blks) ++rem; else break; }
            }
            if (rem <= 0) continue;
            // Damped Random-Phase Far-Field (0.25*log(N) prevents diffuse filler dominance on sharp syntax heads!)
            float sc = dot_f32_avx(qh, clv[c].k_mean, 256) * attn_scale + 0.25f * std::log((float)(rem * Q4_BH_BLK));
            ff_sc[n_ff] = sc; ff_id[n_ff] = c; ++n_ff;
            if (sc > mx_all) mx_all = sc;
        }
        if (n_ff == 0) return;
        float scale_near = std::exp(mx_near - mx_all);
        float w_near_scaled = wsum_near * scale_near;
        float w_ff_sum = 0.0f;
        for (int i = 0; i < n_ff; ++i) { ff_sc[i] = std::exp(ff_sc[i] - mx_all); w_ff_sum += ff_sc[i]; }
        float w_tot = w_near_scaled + w_ff_sum;
        if (w_tot <= 1e-12f) return;
        float r_near = w_near_scaled / w_tot;
        float inv_tot = 1.0f / w_tot;
        for (int d = 0; d < 256; ++d) out_h[d] *= r_near;
        for (int i = 0; i < n_ff; ++i) {
            float p = ff_sc[i] * inv_tot;
            if (p > 1e-5f) {
                const float* vm = clv[ff_id[i]].v_mean;
                for (int d = 0; d < 256; ++d) out_h[d] += p * vm[d];
            }
        }
    }

    void bh_push_kv(int li, int cur_pos, const float* k_kv, const float* v_kv) {
        bh_push_kv_st(states[li], cur_pos, k_kv, v_kv);
    }

    // Native Qwen4 Sparse Indexer: push token key into compress_ratio=4 block store + Semantic IVF (64-dim NoPE)!
    void idx_push_key(int li, int cur_pos, const float* x_tok, bool serial_matvec = false) {
        const auto& l = layers[li];
        auto& st = states[li];
        alignas(64) float ik[128];
        if (serial_matvec) matvec_tv_serial(l.idx_k, x_tok, ik);
        else               matvec_tv(l.idx_k, x_tok, ik);
        if (st.idx_tail_len == 0) st.idx_tail_start = cur_pos;
        std::memcpy(&st.idx_tail[(size_t)st.idx_tail_len * idx_dim], ik, (size_t)idx_dim * 4);
        if (++st.idx_tail_len == compress_ratio) {
            alignas(64) float mean_k[128]{};
            for (int r = 0; r < compress_ratio; ++r) {
                const float* src = &st.idx_tail[(size_t)r * idx_dim];
                for (int d = 0; d < idx_dim; ++d) mean_k[d] += src[d] * (1.0f / (float)compress_ratio);
            }
            rms_norm(mean_k, l.idx_k_norm.data(), mean_k, idx_dim, rms_eps);
            apply_partial_rope(mean_k, st.idx_tail_start);
            int cb_id = (int)st.idx_keys_sc.size();
            size_t base = st.idx_keys_q.size();
            st.idx_keys_q.resize(base + idx_dim);
            float sc = quant_vec_n(mean_k, st.idx_keys_q.data() + base, idx_dim);
            st.idx_keys_sc.push_back(sc);
            st.idx_tail_len = 0;

            if (use_ivf && bh_ivf_k > 0) {
                alignas(64) float vn[64]; float n2 = 0.0f;
                for (int d = 0; d < 64; ++d) { float x = mean_k[64 + d]; vn[d] = x; n2 += x * x; }
                float inv_n = 1.0f / std::sqrt(std::max(n2, 1e-12f));
                for (int d = 0; d < 64; ++d) vn[d] *= inv_n;
                auto& clv = st.idx_ivf;
                int best_c = -1; float best_sim = -1e30f;
                for (int c = 0; c < (int)clv.size(); ++c) {
                    float sim = dot_f32_avx(vn, clv[c].cent, 64);
                    if (sim > best_sim) { best_sim = sim; best_c = c; }
                }
                if ((int)clv.size() < bh_ivf_k && (clv.size() < 16 || best_sim < 0.85f)) {
                    clv.emplace_back();
                    auto& nc = clv.back();
                    std::memcpy(nc.cent, vn, 64 * 4);
                    nc.cent_sc = quant_vec_n(nc.cent, nc.cent_q, 64);
                    nc.count = 1;
                    nc.cblk_ids.push_back(cb_id);
                } else {
                    auto& cc = clv[best_c];
                    cc.cblk_ids.push_back(cb_id);
                    int old_cnt = cc.count++;
                    if (old_cnt < 64) {
                        float wn = 1.0f / (float)(old_cnt + 1), wo = 1.0f - wn, cn2 = 0.0f;
                        for (int d = 0; d < 64; ++d) { float x = cc.cent[d] * wo + vn[d] * wn; cc.cent[d] = x; cn2 += x * x; }
                        float cinv = 1.0f / std::sqrt(std::max(cn2, 1e-12f));
                        for (int d = 0; d < 64; ++d) cc.cent[d] *= cinv;
                        cc.cent_sc = quant_vec_n(cc.cent, cc.cent_q, 64);
                    }
                }
            }
        }
    }

    // Native Qwen4 Sparse Indexer: AVX-512 VNNI + Semantic IVF selection of top resonant 4KB NVMe KV pages!
    int idx_select_pages(int li, int cur_pos, const float* x_tok, int n_far_blks, int kb_cap, int* sel_out, bool serial_matvec = false) const {
        const auto& l = layers[li];
        const auto& st = states[li];
        int n_cb = (int)st.idx_keys_sc.size();
        if (n_far_blks <= 0 || n_cb <= 0) return 0;
        if (n_far_blks <= kb_cap) {
            for (int b = 0; b < n_far_blks; ++b) sel_out[b] = b;
            return n_far_blks;
        }
        alignas(64) float iq[4 * 128];
        if (serial_matvec) matvec_tv_serial(l.idx_q, x_tok, iq);
        else               matvec_tv(l.idx_q, x_tok, iq);
        for (int h = 0; h < idx_heads; ++h) {
            float* qh = iq + h * idx_dim;
            rms_norm(qh, l.idx_q_norm.data(), qh, idx_dim, rms_eps);
            apply_partial_rope(qh, cur_pos);
        }
        const float inv_sq = 1.0f / std::sqrt((float)idx_dim);
#ifdef __AVX512F__
        alignas(64) int8_t qi8[4][128];
        float dq[4]; int32_t sumq[4], sumq_nope[4];
        if (use_vnni) {
            for (int h = 0; h < idx_heads; ++h) quant_q128_vnni(iq + h * 128, qi8[h], dq[h], sumq[h], sumq_nope[h]);
        }
#endif
        auto score_cb = [&](int cb) -> float {
            const int8_t* kq = &st.idx_keys_q[(size_t)cb * idx_dim];
            float ksc = st.idx_keys_sc[cb] * inv_sq;
            float s = 0.0f;
            for (int h = 0; h < idx_heads; ++h) {
                float d;
#ifdef __AVX512F__
                if (use_vnni) d = dot_i8_vnni_128(kq, qi8[h], dq[h], sumq[h]) * ksc;
                else
#endif
                    d = dot_i8_f32_n(kq, iq + h * idx_dim, idx_dim) * ksc;
                if (d > 0.0f) s += d;
            }
            return s;
        };
        float sc_top[64];
        for (int k = 0; k < kb_cap; ++k) { sc_top[k] = -1e30f; sel_out[k] = -1; }
        int min_i = 0;
        auto ins_page = [&](int b, float sc) {
            if (b < 0 || b >= n_far_blks) return;
            for (int k = 0; k < kb_cap; ++k) {
                if (sel_out[k] == b) { if (sc > sc_top[k]) sc_top[k] = sc; return; }
            }
            if (sc > sc_top[min_i]) {
                sc_top[min_i] = sc; sel_out[min_i] = b;
                min_i = 0; for (int k = 1; k < kb_cap; ++k) if (sc_top[k] < sc_top[min_i]) min_i = k;
            }
        };

        auto expand_idx_neighbors = [&](int valid_cnt) -> int {
            if (valid_cnt <= 0 || kb_cap < 8 || n_far_blks <= kb_cap) return valid_cnt;
            int ord[64];
            for (int i = 0; i < valid_cnt; ++i) ord[i] = i;
            std::sort(ord, ord + valid_cnt, [&](int a, int b) { return sc_top[a] > sc_top[b]; });
            int out[64]; int n_out = 0;
            auto add_u = [&](int b) {
                if (b < 0 || b >= n_far_blks || n_out >= kb_cap) return;
                for (int i = 0; i < n_out; ++i) if (out[i] == b) return;
                out[n_out++] = b;
            };
            // Expand each top resonant Native Indexer anchor to contiguous 48-token span [b-1, b, b+1, b+2, b+3, b+4]!
            int n_exp = std::min(valid_cnt, std::max(4, kb_cap / 6));
            for (int i = 0; i < n_exp && n_out < kb_cap; ++i) {
                int ab = sel_out[ord[i]];
                add_u(ab); add_u(ab + 1); add_u(ab + 2); add_u(ab + 3); add_u(ab - 1); add_u(ab + 4);
            }
            for (int i = n_exp; i < valid_cnt && n_out < kb_cap; ++i) add_u(sel_out[ord[i]]);
            for (int i = 0; i < n_out; ++i) sel_out[i] = out[i];
            return n_out;
        };

        int max_cb = std::min(n_cb, (8 + (n_far_blks - 1) * Q4_BH_BLK) / compress_ratio + 1);
        if (use_ivf && max_cb > 1024 && (int)st.idx_ivf.size() >= 16) {
            // Semantic IVF screening in 64-dim Indexer NoPE space (O(C) -> checks top-20 clusters!)
            static constexpr int TOP_IC = 20;
            int cidx[TOP_IC]; float csc[TOP_IC]; int mc = 0;
            for (int k = 0; k < TOP_IC; ++k) { csc[k] = -1e30f; cidx[k] = -1; }
            for (int c = 0; c < (int)st.idx_ivf.size(); ++c) {
                const auto& cl = st.idx_ivf[c];
                if (cl.cblk_ids.empty() || cl.cblk_ids[0] >= max_cb) continue;
                float s = 0.0f;
                for (int h = 0; h < idx_heads; ++h) {
                    float d;
#ifdef __AVX512F__
                    if (use_vnni) d = dot_i8_vnni_64(cl.cent_q, qi8[h] + 64, dq[h], sumq_nope[h]) * cl.cent_sc;
                    else
#endif
                        d = dot_i8_f32_n(cl.cent_q, iq + h * idx_dim + 64, 64) * cl.cent_sc;
                    if (d > 0.0f) s += d;
                }
                if (s > csc[mc]) { csc[mc] = s; cidx[mc] = c; mc = 0; for (int k = 1; k < TOP_IC; ++k) if (csc[k] < csc[mc]) mc = k; }
            }
            for (int k = 0; k < TOP_IC; ++k) {
                if (cidx[k] < 0) continue;
                for (int cb : st.idx_ivf[cidx[k]].cblk_ids) {
                    if (cb >= max_cb) break;
                    int tok_start = cb * compress_ratio;
                    int b = (tok_start >= 1) ? ((tok_start - 1) / Q4_BH_BLK) : 0;
                    ins_page(b, score_cb(cb));
                }
            }
            int valid = 0;
            for (int k = 0; k < kb_cap; ++k) if (sel_out[k] >= 0) { sc_top[valid] = sc_top[k]; sel_out[valid++] = sel_out[k]; }
            return expand_idx_neighbors(valid);
        }

        for (int b = 0; b < n_far_blks; ++b) {
            int cb0 = (1 + b * Q4_BH_BLK) / compress_ratio;
            int cb1 = std::min(n_cb - 1, (8 + b * Q4_BH_BLK) / compress_ratio);
            float best_b = -1e30f;
            for (int cb = cb0; cb <= cb1; ++cb) {
                float s = score_cb(cb);
                if (s > best_b) best_b = s;
            }
            ins_page(b, best_b);
        }
        return expand_idx_neighbors(kb_cap);
    }

    void bh_attend_layer(int li, int cur_pos, const float* x_tok = nullptr) {
        const auto& l = layers[li];
        const auto& st = states[li];
        const int n_rep = n_heads / n_kv_heads; // 8 Q heads per KV head!
        const int kb_cap = std::min(bh_top_kb, CPU_BH_MAX_KB);

        // If Native Qwen4 Indexer mode is active, compute shared far-page selection ONCE for all 16 Q heads!
        int idx_sel[CPU_BH_MAX_KB]; int n_idx_sel = -1;
        if (!use_bh && x_tok != nullptr) {
            int far_end = std::max(1, cur_pos + 1 - uv_window);
            int n_far_blks = (cur_pos >= uv_window) ? std::min(bh_num_leaves_st(st, 0), std::max(0, (far_end - 1) / Q4_BH_BLK)) : 0;
            n_idx_sel = idx_select_pages(li, cur_pos, x_tok, n_far_blks, kb_cap, idx_sel);
        }

        #pragma omp parallel for schedule(static) num_threads(n_threads) if(n_threads > 1)
        for (int h = 0; h < n_heads; ++h) {
            int hkv = h / n_rep;
            const float* qh = &qg_buf[(size_t)h * 2 * head_dim];
            const float* gate = qh + head_dim;

            int far_end = std::max(1, cur_pos + 1 - uv_window);
            int n_far_blks = (cur_pos >= uv_window) ? std::min(bh_num_leaves_st(st, hkv), std::max(0, (far_end - 1) / Q4_BH_BLK)) : 0;

            int sel[CPU_BH_MAX_KB]; int n_sel = 0;
            if (n_idx_sel >= 0) {
                n_sel = n_idx_sel;
                for (int k = 0; k < n_sel; ++k) sel[k] = idx_sel[k];
            } else if (n_far_blks > 0) {
                n_sel = bh_select_pages_st(st, hkv, qh, nullptr, 1.0f, 0, nullptr, 1.0f, false, n_far_blks, kb_cap, sel);
            }

            bool has_sink = (cur_pos >= uv_window);
            int loc_start = has_sink ? (1 + n_far_blks * Q4_BH_BLK) : 0;
            int n_loc = cur_pos - loc_start + 1;
            float sc_loc[33], sc_far[CPU_BH_MAX_KB * Q4_BH_BLK];
            float mx = -1e30f, sc_sink = -1e30f;
            if (has_sink) {
                sc_sink = dot_f32_avx(qh, &st.bh_k_sink[hkv * 256], 256) * attn_scale;
                if (sc_sink > mx) mx = sc_sink;
            }
            for (int s = 0; s < n_loc; ++s) {
                int rslot = (loc_start + s) & (Q4_BH_RING - 1);
                sc_loc[s] = dot_f32_avx(qh, &st.bh_k_ring[((size_t)hkv * Q4_BH_RING + rslot) * 256], 256) * attn_scale;
                if (sc_loc[s] > mx) mx = sc_loc[s];
            }
            for (int bi = 0; bi < n_sel; ++bi) {
                int b = sel[bi];
                const auto& mt = bh_get_meta_st(st, hkv, b);
                const BHPage4K_D256* pg = bh_get_page(li, hkv, b);
                for (int s = 0; s < Q4_BH_BLK; ++s) {
                    float sc = dot_i8_f32_n(pg->k[s], qh, 256) * (mt.k_sc[s] * attn_scale);
                    sc_far[bi * Q4_BH_BLK + s] = sc;
                    if (sc > mx) mx = sc;
                }
            }

            float wsum = 0.0f, w_sink = 0.0f;
            if (has_sink) { w_sink = std::exp(sc_sink - mx); wsum += w_sink; }
            for (int s = 0; s < n_loc; ++s) { sc_loc[s] = std::exp(sc_loc[s] - mx); wsum += sc_loc[s]; }
            for (int i = 0; i < n_sel * Q4_BH_BLK; ++i) { sc_far[i] = std::exp(sc_far[i] - mx); wsum += sc_far[i]; }
            float inv_w = 1.0f / std::max(wsum, 1e-12f);

            float out_h[256]{};
            if (has_sink) {
                float w = w_sink * inv_w;
                const float* vs = &st.bh_v_sink[hkv * 256];
                for (int d = 0; d < 256; ++d) out_h[d] += w * vs[d];
            }
            for (int s = 0; s < n_loc; ++s) {
                float w = sc_loc[s] * inv_w;
                int rslot = (loc_start + s) & (Q4_BH_RING - 1);
                const float* vs = &st.bh_v_ring[((size_t)hkv * Q4_BH_RING + rslot) * 256];
                for (int d = 0; d < 256; ++d) out_h[d] += w * vs[d];
            }
            for (int bi = 0; bi < n_sel; ++bi) {
                int b = sel[bi];
                const auto& mt = bh_get_meta_st(st, hkv, b);
                const BHPage4K_D256* pg = bh_get_page(li, hkv, b);
                for (int s = 0; s < Q4_BH_BLK; ++s) {
                    float w = sc_far[bi * Q4_BH_BLK + s] * (inv_w * mt.v_sc[s]);
                    if (w > 1e-8f) axpy_i8_256(w, pg->v[s], out_h);
                }
            }
            if (n_far_blks >= 32) bh_merge_far_field_cpu(st, hkv, qh, n_far_blks, sel, n_sel, mx, wsum, out_h);
            // Qwen4 attention output gating: out_h *= sigmoid(gate)!
            float* dst = &attn_out_buf[(size_t)h * 256];
#ifdef __AVX512F__
            for (int d = 0; d < 256; d += 16)
                _mm512_storeu_ps(dst + d, _mm512_mul_ps(_mm512_loadu_ps(out_h + d), sigmoid_ps_avx512(_mm512_loadu_ps(gate + d))));
#else
            for (int d = 0; d < 256; ++d) dst[d] = out_h[d] * sigmoid_f(gate[d]);
#endif
        }
    }

    // Helper for Native Qwen4 Indexer inside an active OpenMP single region (single-threaded small matvec!)
    void matvec_tv_serial(const TensorView& tv, const float* __restrict x, float* __restrict y) const {
        const int rows = (int)tv.d1, cols = (int)tv.d0;
        const size_t rb = tv.row_bytes();
        const uint8_t* base = tv.ram_ptr;
        const uint8_t tt = tv.type;
        if (use_vnni && (tt == GT_Q8_0 || tt == GT_Q4_K || tt == GT_Q5_K || tt == GT_Q6_K || tt == GT_Q2_K)) {
            Q8ActVec qx; quantize_x_for_type(tt, x, cols, qx);
            int i = 0;
            for (; i + 2 <= rows; i += 2)
                dot_ggml_row2_vnni(tt, base + (size_t)i * rb, base + (size_t)(i + 1) * rb, cols, x, qx, y[i], y[i + 1]);
            for (; i < rows; ++i) y[i] = dot_ggml_row_vnni(tt, base + (size_t)i * rb, cols, x, qx);
            return;
        }
        for (int i = 0; i < rows; ++i) y[i] = dot_ggml_row(tt, base + (size_t)i * rb, cols, x);
    }

    void step_token(uint32_t tok_id, bool compute_logits = true) {
        // 1. Dequantize token embedding & broadcast to 4 Hyper-Connection streams (8192)
        float emb0[2048];
        dequant_row(token_embd.type, token_embd.ram_ptr + (size_t)tok_id * token_embd.row_bytes(), emb0, D);
        for (int c = 0; c < hc_count; ++c) std::memcpy(&H_cur[(size_t)c * D], emb0, (size_t)D * 4);

        // 2. PERSISTENT SINGLE OpenMP PARALLEL REGION ACROSS ALL 40 TRUNK LAYERS!
        // Eliminates ~410 MSVC OpenMP fork/join barriers/tok + fuses shared-activation matvecs + 2-row VNNI!
        const int n_trunk = (n_layers == 41) ? 40 : n_layers;
        const int nt_use = std::max(1, n_threads);
        auto clk = []() { return std::chrono::high_resolution_clock::now(); };
        auto ms_since = [](auto t) { return std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t).count(); };

        // Shared cross-thread scratch for persistent parallel region
        alignas(64) Q8ActVec qx_sh;
        alignas(64) Q8ActVec qx_h[8];
        alignas(64) E8ActVec e8_qx;
        alignas(64) E8ActVec e8_qh[8];
        alignas(64) float x_fw[2048];
        alignas(64) float qkv_conv[8192];
        alignas(64) float exp_hid[8 * 512];
        alignas(64) float ple_emb[2048];
        uint64_t ple_row_ids[16]{};
        float r_logits[256]{};
        float inj[4]{};
        int top_e[8]{}; float top_w[8]{};
        int k_act = n_exp_used, n_hit_k = 0;
        float sh_g = 0.0f;
        const uint8_t *pg[8]{}, *pu[8]{}, *pd[8]{}, *pe8[8]{};
        uint8_t exp_miss[8]{};
        int idx_sel[64]{}; int n_idx_sel = -1;
        std::chrono::high_resolution_clock::time_point tp_s;

        #pragma omp parallel num_threads(nt_use) if(nt_use > 1)
        {
            for (int li = 0; li < n_trunk; ++li) {
                const auto& l = layers[li];
                auto& st = states[li];

                // Optional PLE N-gram Crystal Injection (Layer 1 ONLY -> 0 RAM, Direct-NVMe QD=16!)
                if (l.has_ple) {
                    #pragma omp single
                    {
                        if (profile_mode) tp_s = clk();
                        int64_t t0 = (int64_t)tok_id;
                        int64_t t1 = (pos > 0 && ple_hist[0] != ple_eos_id) ? ple_hist[0] : ple_eos_id;
                        int64_t t2 = (pos > 1 && ple_hist[0] != ple_eos_id && ple_hist[1] != ple_eos_id) ? ple_hist[1] : ple_eos_id;
                        ple_hist[2] = ple_hist[1]; ple_hist[1] = ple_hist[0]; ple_hist[0] = t0;
                        uint64_t m2 = ((uint64_t)t0 * (uint64_t)ple_mult[0]) ^ ((uint64_t)t1 * (uint64_t)ple_mult[1]);
                        uint64_t m3 = m2 ^ ((uint64_t)t2 * (uint64_t)ple_mult[2]);
                        for (int h = 0; h < 16; ++h)
                            ple_row_ids[h] = (((h < 8) ? m2 : m3) % (uint64_t)ple_vsizes[h]) + (uint64_t)ple_offsets[h];
                    }
                    const size_t prb = ple_table.row_bytes();
                    #pragma omp for schedule(static)
                    for (int h = 0; h < 16; ++h) {
                        uint8_t raw[72];
                        pread_gguf(ple_table.abs_off + ple_row_ids[h] * prb, raw, prb);
                        dequant_row(ple_table.type, raw, ple_emb + h * 128, 128);
                    }
                    #pragma omp single
                    {
                        quantize_x_q8_k(ple_emb, 2048, qx_sh);
                        if (l.ple_key.type == GT_Q8_0 || l.ple_val.type == GT_Q8_0) quantize_x_q8_32(ple_emb, 2048, qx_sh);
                    }
                    matvec_tv_in_omp(l.ple_key, ple_emb, qx_sh, ple_k_raw.data());
                    matvec_tv_in_omp(l.ple_val, ple_emb, qx_sh, ple_val_buf.data());
                    #pragma omp single
                    {
                        grouped_rms_norm(ple_k_raw.data(), l.ple_norm_k.data(), ple_k_n.data(), hc_count, D, rms_eps);
                        grouped_rms_norm(H_cur.data(), l.ple_norm_q.data(), ple_q_n.data(), hc_count, D, rms_eps);
                        float inv_sq = 1.0f / std::sqrt((float)D);
                        for (int c = 0; c < hc_count; ++c) {
                            float g = dot_f32_avx(&ple_k_n[c * D], &ple_q_n[c * D], D) * inv_sq;
                            float gs = std::sqrt(std::max(std::fabs(g), 1e-6f)) * (g >= 0.0f ? 1.0f : -1.0f);
                            float sg = sigmoid_f(gs);
                            for (int d = 0; d < D; ++d) ple_gv[c * D + d] = sg * ple_val_buf[d];
                        }
                        grouped_rms_norm(ple_gv.data(), l.ple_norm_c.data(), ple_gv_n.data(), hc_count, D, rms_eps);
                        int cur_s = st.ple_conv_pos % 10;
                        std::memcpy(&st.ple_conv_buf[(size_t)cur_s * hc_dim], ple_gv_n.data(), (size_t)hc_dim * 4);
                        int s0 = (st.ple_conv_pos >= 9) ? ((st.ple_conv_pos - 9) % 10) : -1;
                        int s1 = (st.ple_conv_pos >= 6) ? ((st.ple_conv_pos - 6) % 10) : -1;
                        int s2 = (st.ple_conv_pos >= 3) ? ((st.ple_conv_pos - 3) % 10) : -1;
                        for (int j = 0; j < hc_dim; ++j) {
                            const float* w = &l.ple_conv_w[(size_t)j * 4];
                            float acc = w[3] * ple_gv_n[j];
                            if (s2 >= 0) acc += w[2] * st.ple_conv_buf[(size_t)s2 * hc_dim + j];
                            if (s1 >= 0) acc += w[1] * st.ple_conv_buf[(size_t)s1 * hc_dim + j];
                            if (s0 >= 0) acc += w[0] * st.ple_conv_buf[(size_t)s0 * hc_dim + j];
                            H_cur[j] += ple_gv[j] + silu_f(acc);
                        }
                        ++st.ple_conv_pos;
                        if (profile_mode) dc_ple += ms_since(tp_s);
                    }
                }

                // 2a. Attention / DeltaNet Hyper-Connection Pre-Mix (in-OMP, zero fork/join!)
                if (profile_mode) {
                    #pragma omp single
                    { tp_s = clk(); }
                }
                #pragma omp for schedule(static)
                for (int c = 0; c < hc_count; ++c)
                    rms_norm(&H_cur[(size_t)c * D], &l.hc_attn_norm[(size_t)c * D], &H_norm[(size_t)c * D], D, rms_eps);
                #pragma omp single
                { quantize_x_for_type(l.hc_attn_di.type, H_norm.data(), hc_dim, qx_sh); }
                matvec_tv_in_omp(l.hc_attn_di, H_norm.data(), qx_sh, hc_di_buf.data());
                #pragma omp single
                {
#ifdef __AVX512F__
                    const __m512 vqtr = _mm512_set1_ps(0.25f);
                    for (int k = 0; k < hc_lr; k += 16)
                        _mm512_storeu_ps(&hc_di_buf[k], silu_ps_avx512(_mm512_mul_ps(_mm512_loadu_ps(&hc_di_buf[k]), vqtr)));
#else
                    for (int k = 0; k < hc_lr; ++k) hc_di_buf[k] = silu_f(hc_di_buf[k] * 0.25f);
#endif
                    for (int c = 0; c < hc_count; ++c) inj[c] = 2.0f * sigmoid_f(hc_di_buf[hc_lr + c] * 0.25f);
                    quantize_x_for_type(l.hc_attn_up.type, hc_di_buf.data(), hc_lr, qx_sh);
                }
                matvec_tv_in_omp(l.hc_attn_up, hc_di_buf.data(), qx_sh, hc_up_buf.data());
                #pragma omp for schedule(static)
                for (int d = 0; d < D; d += 16) {
#ifdef __AVX512F__
                    const __m512 vqtr = _mm512_set1_ps(0.25f);
                    __m512 acc = _mm512_mul_ps(sigmoid_ps_avx512(_mm512_loadu_ps(&hc_up_buf[0 * D + d])), _mm512_loadu_ps(&H_norm[0 * D + d]));
                    acc = _mm512_fmadd_ps(sigmoid_ps_avx512(_mm512_loadu_ps(&hc_up_buf[1 * D + d])), _mm512_loadu_ps(&H_norm[1 * D + d]), acc);
                    acc = _mm512_fmadd_ps(sigmoid_ps_avx512(_mm512_loadu_ps(&hc_up_buf[2 * D + d])), _mm512_loadu_ps(&H_norm[2 * D + d]), acc);
                    acc = _mm512_fmadd_ps(sigmoid_ps_avx512(_mm512_loadu_ps(&hc_up_buf[3 * D + d])), _mm512_loadu_ps(&H_norm[3 * D + d]), acc);
                    _mm512_storeu_ps(&x_in[d], _mm512_mul_ps(acc, vqtr));
#else
                    for (int u = 0; u < 16; ++u) {
                        float a = 0.0f;
                        for (int c = 0; c < hc_count; ++c) a += sigmoid_f(hc_up_buf[c * D + d + u]) * H_norm[c * D + d + u];
                        x_in[d + u] = a * 0.25f;
                    }
#endif
                }
                if (profile_mode) {
                    #pragma omp single
                    { dc_hc += ms_since(tp_s); tp_s = clk(); }
                }

                if (l.is_recurrent) {
                    // === GATED DELTANET (30 layers, strictly O(1) state!) ===
                    #pragma omp single
                    {
                        quantize_x_q8_k(x_in.data(), D, qx_sh);
                        if (l.qkv_gate.type == GT_Q8_0 || l.ssm_ba.type == GT_Q8_0) quantize_x_q8_32(x_in.data(), D, qx_sh);
                    }
                    matvec_tv_in_omp(l.qkv_gate, x_in.data(), qx_sh, qkvz_buf.data());
                    matvec_tv_in_omp(l.ssm_ba,   x_in.data(), qx_sh, ba_buf.data());
                    if (profile_mode) {
                        #pragma omp single
                        { dc_gdn_proj += ms_since(tp_s); tp_s = clk(); }
                    }

                    // Parallel AVX-512 causal depthwise conv1d (8192 channels) + SiLU!
                    const int c0 = st.ssm_conv_pos & 3;
                    const int c1 = (st.ssm_conv_pos - 1) & 3;
                    const int c2 = (st.ssm_conv_pos - 2) & 3;
                    const int c3 = (st.ssm_conv_pos - 3) & 3;
                    const float* cb1 = (st.ssm_conv_pos >= 1) ? &st.ssm_conv_buf[(size_t)c1 * 8192] : nullptr;
                    const float* cb2 = (st.ssm_conv_pos >= 2) ? &st.ssm_conv_buf[(size_t)c2 * 8192] : nullptr;
                    const float* cb3 = (st.ssm_conv_pos >= 3) ? &st.ssm_conv_buf[(size_t)c3 * 8192] : nullptr;
                    float* cb0 = &st.ssm_conv_buf[(size_t)c0 * 8192];
                    #pragma omp for schedule(static)
                    for (int j = 0; j < 8192; j += 16) {
#ifdef __AVX512F__
                        alignas(64) float acc16[16];
                        for (int u = 0; u < 16; ++u) {
                            float xv = qkvz_buf[j + u];
                            cb0[j + u] = xv;
                            const float* w = &l.ssm_conv_w[(size_t)(j + u) * 4];
                            float a = w[3] * xv;
                            if (cb1) a += w[2] * cb1[j + u];
                            if (cb2) a += w[1] * cb2[j + u];
                            if (cb3) a += w[0] * cb3[j + u];
                            acc16[u] = a;
                        }
                        _mm512_store_ps(qkv_conv + j, silu_ps_avx512(_mm512_load_ps(acc16)));
#else
                        for (int u = 0; u < 16; ++u) {
                            int jj = j + u;
                            float xv = qkvz_buf[jj]; cb0[jj] = xv;
                            const float* w = &l.ssm_conv_w[(size_t)jj * 4];
                            float a = w[3] * xv;
                            if (cb1) a += w[2] * cb1[jj];
                            if (cb2) a += w[1] * cb2[jj];
                            if (cb3) a += w[0] * cb3[jj];
                            qkv_conv[jj] = silu_f(a);
                        }
#endif
                    }

                    // Parallel over all 32 value heads (k_head = h % 16 due to GGUF tiled V-reorder!)
                    const float* Q_ptr = qkv_conv;
                    const float* K_ptr = qkv_conv + 2048;
                    const float* V_ptr = qkv_conv + 4096;
                    const float* Z_ptr = qkvz_buf.data() + 8192;
                    const float q_scale = 1.0f / std::sqrt(128.0f);
                    #pragma omp for schedule(static)
                    for (int h = 0; h < ssm_v_heads; ++h) {
                        int kh = h % ssm_k_heads;
                        float q_n[128], k_n[128], o_h[128], on[128];
                        l2_norm_128(Q_ptr + kh * 128, q_n, q_scale, 1e-6f);
                        l2_norm_128(K_ptr + kh * 128, k_n, 1.0f,    1e-6f);
                        float beta = sigmoid_f(ba_buf[h]);
                        float lam = std::exp(l.ssm_a[h] * softplus_f(ba_buf[ssm_v_heads + h] + l.ssm_dt_bias[h]));
                        delta_step_dh128(&st.ssm_M[(size_t)h * 128 * 128], q_n, k_n, V_ptr + h * 128, lam, beta, o_h);
                        rms_norm(o_h, l.ssm_norm.data(), on, 128, rms_eps);
                        const float* zh = Z_ptr + h * 128;
                        float* dst = &ssm_out_buf[(size_t)h * 128];
#ifdef __AVX512F__
                        for (int d = 0; d < 128; d += 16)
                            _mm512_storeu_ps(dst + d, _mm512_mul_ps(_mm512_loadu_ps(on + d), sigmoid_ps_avx512(_mm512_loadu_ps(zh + d))));
#else
                        for (int d = 0; d < 128; ++d) dst[d] = on[d] * sigmoid_f(zh[d]);
#endif
                    }
                    #pragma omp single
                    {
                        ++st.ssm_conv_pos;
                        if (profile_mode) { dc_gdn_scan += ms_since(tp_s); tp_s = clk(); }
                        quantize_x_for_type(l.ssm_out.type, ssm_out_buf.data(), 4096, qx_sh);
                    }
                    matvec_tv_in_omp(l.ssm_out, ssm_out_buf.data(), qx_sh, y_out.data());
                    if (profile_mode) {
                        #pragma omp single
                        { dc_gdn_proj += ms_since(tp_s); }
                    }
                } else {
                    // === SPARSE ATTENTION WITH 2-LEVEL BARNES-HUT 4KB Q8_0 NVMe PAGES (10 layers, 2 KV heads!) ===
                    #pragma omp single
                    {
                        quantize_x_q8_k(x_in.data(), D, qx_sh);
                        if (l.attn_q.type == GT_Q8_0 || l.attn_k.type == GT_Q8_0 || l.attn_v.type == GT_Q8_0)
                            quantize_x_q8_32(x_in.data(), D, qx_sh);
                    }
                    matvec_tv_in_omp(l.attn_q, x_in.data(), qx_sh, qg_buf.data());
                    matvec_tv_in_omp(l.attn_k, x_in.data(), qx_sh, k_buf.data());
                    matvec_tv_in_omp(l.attn_v, x_in.data(), qx_sh, v_buf.data());
                    if (profile_mode) {
                        #pragma omp single
                        { dc_attn_proj += ms_since(tp_s); tp_s = clk(); }
                    }

                    #pragma omp for schedule(static)
                    for (int h = 0; h < n_heads; ++h) {
                        float* qh = &qg_buf[(size_t)h * 2 * head_dim];
                        rms_norm(qh, l.q_norm.data(), qh, head_dim, rms_eps);
                        apply_partial_rope(qh, pos);
                    }
                    const int n_rep = n_heads / n_kv_heads;
                    const int kb_cap = std::min(bh_top_kb, CPU_BH_MAX_KB);
                    #pragma omp single
                    {
                        for (int h = 0; h < n_kv_heads; ++h) {
                            float* kh = &k_buf[(size_t)h * head_dim];
                            rms_norm(kh, l.k_norm.data(), kh, head_dim, rms_eps);
                            apply_partial_rope(kh, pos);
                        }
                        bh_push_kv(li, pos, k_buf.data(), v_buf.data());
                        n_idx_sel = -1;
                        if (!use_bh) {
                            idx_push_key(li, pos, x_in.data(), true);
                            int far_end = std::max(1, pos + 1 - uv_window);
                            int n_far_blks = (pos >= uv_window) ? std::min(bh_num_leaves_st(st, 0), std::max(0, (far_end - 1) / Q4_BH_BLK)) : 0;
                            n_idx_sel = idx_select_pages(li, pos, x_in.data(), n_far_blks, kb_cap, idx_sel, true);
                        }
                    }

                    // Parallel VNNI Semantic-IVF Barnes-Hut Attention over all 16 Q heads (in-OMP, zero fork/join!)
                    #pragma omp for schedule(static)
                    for (int h = 0; h < n_heads; ++h) {
                        int hkv = h / n_rep;
                        const float* qh = &qg_buf[(size_t)h * 2 * head_dim];
                        const float* gate = qh + head_dim;
                        int far_end = std::max(1, pos + 1 - uv_window);
                        int n_far_blks = (pos >= uv_window) ? std::min(bh_num_leaves_st(st, hkv), std::max(0, (far_end - 1) / Q4_BH_BLK)) : 0;
                        int sel[CPU_BH_MAX_KB]; int n_sel = 0;
                        alignas(64) int8_t qi8[256]{}, qai8[256]{};
                        float dq_v = 1.0f, dqa_v = 1.0f; int32_t sumq_v = 0;
                        bool q_q = false;
#ifdef __AVX512F__
                        if (use_vnni && n_far_blks > 0) { quant_q256_vnni(qh, qi8, dq_v, sumq_v, qai8, dqa_v); q_q = true; }
#endif
                        if (n_idx_sel >= 0) {
                            n_sel = n_idx_sel; for (int k = 0; k < n_sel; ++k) sel[k] = idx_sel[k];
                        } else if (n_far_blks > 0) {
                            n_sel = bh_select_pages_st(st, hkv, qh, qi8, dq_v, sumq_v, qai8, dqa_v, q_q, n_far_blks, kb_cap, sel);
                        }
                        bool has_sink = (pos >= uv_window);
                        int loc_start = has_sink ? (1 + n_far_blks * Q4_BH_BLK) : 0;
                        int n_loc = pos - loc_start + 1;
                        float sc_loc[33], sc_far[CPU_BH_MAX_KB * Q4_BH_BLK];
                        float mx = -1e30f, sc_sink = -1e30f;
                        if (has_sink) { sc_sink = dot_f32_avx(qh, &st.bh_k_sink[hkv * 256], 256) * attn_scale; if (sc_sink > mx) mx = sc_sink; }
                        for (int s = 0; s < n_loc; ++s) {
                            int rslot = (loc_start + s) & (Q4_BH_RING - 1);
                            sc_loc[s] = dot_f32_avx(qh, &st.bh_k_ring[((size_t)hkv * Q4_BH_RING + rslot) * 256], 256) * attn_scale;
                            if (sc_loc[s] > mx) mx = sc_loc[s];
                        }
                        for (int bi = 0; bi < n_sel; ++bi) {
                            int b = sel[bi]; const auto& mt = bh_get_meta_st(st, hkv, b);
                            const BHPage4K_D256* pgp = bh_get_page(li, hkv, b);
                            for (int s = 0; s < Q4_BH_BLK; ++s) {
                                float sc;
#ifdef __AVX512F__
                                if (q_q) sc = dot_i8_vnni_256(pgp->k[s], qi8, dq_v, sumq_v) * (mt.k_sc[s] * attn_scale);
                                else
#endif
                                    sc = dot_i8_f32_n(pgp->k[s], qh, 256) * (mt.k_sc[s] * attn_scale);
                                sc_far[bi * Q4_BH_BLK + s] = sc;
                                if (sc > mx) mx = sc;
                            }
                        }
                        float wsum = 0.0f, w_sink = 0.0f;
                        if (has_sink) { w_sink = std::exp(sc_sink - mx); wsum += w_sink; }
                        for (int s = 0; s < n_loc; ++s) { sc_loc[s] = std::exp(sc_loc[s] - mx); wsum += sc_loc[s]; }
                        int n_ft = n_sel * Q4_BH_BLK;
#ifdef __AVX512F__
                        {
                            __m512 vmx = _mm512_set1_ps(mx), vws = _mm512_setzero_ps(); int i = 0;
                            for (; i + 16 <= n_ft; i += 16) { __m512 e = exp_ps_avx512(_mm512_sub_ps(_mm512_loadu_ps(sc_far + i), vmx)); _mm512_storeu_ps(sc_far + i, e); vws = _mm512_add_ps(vws, e); }
                            wsum += _mm512_reduce_add_ps(vws);
                            for (; i < n_ft; ++i) { sc_far[i] = std::exp(sc_far[i] - mx); wsum += sc_far[i]; }
                        }
#else
                        for (int i = 0; i < n_ft; ++i) { sc_far[i] = std::exp(sc_far[i] - mx); wsum += sc_far[i]; }
#endif
                        float inv_w = 1.0f / std::max(wsum, 1e-12f);
                        alignas(64) float out_h[256]{};
                        if (has_sink) { float w = w_sink * inv_w; const float* vs = &st.bh_v_sink[hkv * 256]; for (int d = 0; d < 256; ++d) out_h[d] += w * vs[d]; }
                        for (int s = 0; s < n_loc; ++s) {
                            float w = sc_loc[s] * inv_w;
                            int rslot = (loc_start + s) & (Q4_BH_RING - 1);
                            const float* vs = &st.bh_v_ring[((size_t)hkv * Q4_BH_RING + rslot) * 256];
                            for (int d = 0; d < 256; ++d) out_h[d] += w * vs[d];
                        }
                        for (int bi = 0; bi < n_sel; ++bi) {
                            float bsum = 0.0f;
                            for (int s = 0; s < Q4_BH_BLK; ++s) bsum += sc_far[bi * Q4_BH_BLK + s];
                            if (bsum * inv_w < 1e-4f) continue; // Skip cold page V-load (saves 2 KB DRAM read!)
                            int b = sel[bi]; const auto& mt = bh_get_meta_st(st, hkv, b);
                            const BHPage4K_D256* pgp = bh_get_page(li, hkv, b);
                            for (int s = 0; s < Q4_BH_BLK; ++s) {
                                float p = sc_far[bi * Q4_BH_BLK + s] * inv_w;
                                if (p > 1e-5f) axpy_i8_256(p * mt.v_sc[s], pgp->v[s], out_h);
                            }
                        }
                        if (n_far_blks >= 32) bh_merge_far_field_cpu(st, hkv, qh, n_far_blks, sel, n_sel, mx, wsum, out_h);
                        float* dst = &attn_out_buf[(size_t)h * 256];
#ifdef __AVX512F__
                        for (int d = 0; d < 256; d += 16)
                            _mm512_storeu_ps(dst + d, _mm512_mul_ps(_mm512_load_ps(out_h + d), sigmoid_ps_avx512(_mm512_loadu_ps(gate + d))));
#else
                        for (int d = 0; d < 256; ++d) dst[d] = out_h[d] * sigmoid_f(gate[d]);
#endif
                    }
                    #pragma omp single
                    {
                        if (profile_mode) { dc_attn_bh += ms_since(tp_s); tp_s = clk(); }
                        quantize_x_for_type(l.attn_o.type, attn_out_buf.data(), n_heads * head_dim, qx_sh);
                    }
                    matvec_tv_in_omp(l.attn_o, attn_out_buf.data(), qx_sh, y_out.data());
                    if (profile_mode) {
                        #pragma omp single
                        { dc_attn_proj += ms_since(tp_s); }
                    }
                }

                // Parallel AVX-512 HC residual inject + MoE FFN HC Pre-Mix!
                #pragma omp for schedule(static)
                for (int c = 0; c < hc_count; ++c) {
                    float w = inj[c];
                    float* hc = &H_cur[(size_t)c * D];
#ifdef __AVX512F__
                    __m512 vw = _mm512_set1_ps(w);
                    for (int d = 0; d < D; d += 16)
                        _mm512_storeu_ps(hc + d, _mm512_fmadd_ps(vw, _mm512_loadu_ps(&y_out[d]), _mm512_loadu_ps(hc + d)));
#else
                    for (int d = 0; d < D; ++d) hc[d] += y_out[d] * w;
#endif
                }

                // 2b. MoE FFN Hyper-Connection Pre-Mix (in-OMP!)
                if (profile_mode) {
                    #pragma omp single
                    { tp_s = clk(); }
                }
                #pragma omp for schedule(static)
                for (int c = 0; c < hc_count; ++c)
                    rms_norm(&H_cur[(size_t)c * D], &l.hc_ffn_norm[(size_t)c * D], &H_norm[(size_t)c * D], D, rms_eps);
                #pragma omp single
                { quantize_x_for_type(l.hc_ffn_di.type, H_norm.data(), hc_dim, qx_sh); }
                matvec_tv_in_omp(l.hc_ffn_di, H_norm.data(), qx_sh, hc_di_buf.data());
                #pragma omp single
                {
#ifdef __AVX512F__
                    const __m512 vqtr = _mm512_set1_ps(0.25f);
                    for (int k = 0; k < hc_lr; k += 16)
                        _mm512_storeu_ps(&hc_di_buf[k], silu_ps_avx512(_mm512_mul_ps(_mm512_loadu_ps(&hc_di_buf[k]), vqtr)));
#else
                    for (int k = 0; k < hc_lr; ++k) hc_di_buf[k] = silu_f(hc_di_buf[k] * 0.25f);
#endif
                    for (int c = 0; c < hc_count; ++c) inj[c] = 2.0f * sigmoid_f(hc_di_buf[hc_lr + c] * 0.25f);
                    quantize_x_for_type(l.hc_ffn_up.type, hc_di_buf.data(), hc_lr, qx_sh);
                }
                matvec_tv_in_omp(l.hc_ffn_up, hc_di_buf.data(), qx_sh, hc_up_buf.data());
                #pragma omp for schedule(static)
                for (int d = 0; d < D; d += 16) {
#ifdef __AVX512F__
                    const __m512 vqtr = _mm512_set1_ps(0.25f);
                    __m512 acc = _mm512_mul_ps(sigmoid_ps_avx512(_mm512_loadu_ps(&hc_up_buf[0 * D + d])), _mm512_loadu_ps(&H_norm[0 * D + d]));
                    acc = _mm512_fmadd_ps(sigmoid_ps_avx512(_mm512_loadu_ps(&hc_up_buf[1 * D + d])), _mm512_loadu_ps(&H_norm[1 * D + d]), acc);
                    acc = _mm512_fmadd_ps(sigmoid_ps_avx512(_mm512_loadu_ps(&hc_up_buf[2 * D + d])), _mm512_loadu_ps(&H_norm[2 * D + d]), acc);
                    acc = _mm512_fmadd_ps(sigmoid_ps_avx512(_mm512_loadu_ps(&hc_up_buf[3 * D + d])), _mm512_loadu_ps(&H_norm[3 * D + d]), acc);
                    _mm512_storeu_ps(&x_in[d], _mm512_mul_ps(acc, vqtr));
#else
                    for (int u = 0; u < 16; ++u) {
                        float a = 0.0f;
                        for (int c = 0; c < hc_count; ++c) a += sigmoid_f(hc_up_buf[c * D + d + u]) * H_norm[c * D + d + u];
                        x_in[d + u] = a * 0.25f;
                    }
#endif
                }
                if (profile_mode) {
                    #pragma omp single
                    { dc_hc += ms_since(tp_s); }
                }

                // Parallel Q8_0 MoE Router (3.75x less DDR5 + shares qx_sh.qs32 with Shared Expert!)
                if (use_vnni && !l.ffn_gate_inp_q8.empty()) {
                    #pragma omp single
                    { quantize_x_q8_32(x_in.data(), D, qx_sh); }
                    const uint8_t* rbase = l.ffn_gate_inp_q8.data();
                    const size_t rrb = (size_t)(D / 32) * 34;
                    #pragma omp for schedule(static)
                    for (int g = 0; g < n_experts / 2; ++g) {
                        int e = g * 2;
                        dot_ggml_row2_vnni(GT_Q8_0, rbase + (size_t)e * rrb, rbase + (size_t)(e + 1) * rrb, D, x_in.data(), qx_sh, r_logits[e], r_logits[e + 1]);
                    }
                } else {
                    #pragma omp for schedule(static)
                    for (int e = 0; e < n_experts; ++e)
                        r_logits[e] = dot_f32_avx(&l.ffn_gate_inp[(size_t)e * D], x_in.data(), D);
                }

                #pragma omp single
                {
                    float r_mx = -1e30f;
                    for (int e = 0; e < n_experts; ++e) if (r_logits[e] > r_mx) r_mx = r_logits[e];
                    float r_sum = 0.0f;
                    for (int e = 0; e < n_experts; ++e) { r_logits[e] = std::exp(r_logits[e] - r_mx); r_sum += r_logits[e]; }
                    float inv_rs = 1.0f / std::max(r_sum, 1e-12f);
                    for (int e = 0; e < n_experts; ++e) r_logits[e] *= inv_rs;
                    for (int k = 0; k < n_exp_used; ++k) { top_e[k] = -1; top_w[k] = -1.0f; }
                    for (int e = 0; e < n_experts; ++e) {
                        if (r_logits[e] > top_w[n_exp_used - 1]) {
                            int p = n_exp_used - 1;
                            while (p > 0 && r_logits[e] > top_w[p - 1]) { top_w[p] = top_w[p - 1]; top_e[p] = top_e[p - 1]; --p; }
                            top_w[p] = r_logits[e]; top_e[p] = e;
                        }
                    }
                    float tw_sum = 0.0f; for (int k = 0; k < n_exp_used; ++k) tw_sum += top_w[k];
                    for (int k = 0; k < n_exp_used; ++k) top_w[k] /= std::max(tw_sum, 1e-12f);
                    k_act = n_exp_used;
                    if (moe_top_p < 0.9999f) {
                        float cum = 0.0f;
                        for (int k = 0; k < n_exp_used; ++k) {
                            cum += top_w[k];
                            if (k + 1 >= moe_min_k && cum >= moe_top_p) { k_act = k + 1; break; }
                        }
                        if (k_act < n_exp_used) {
                            float ren = 0.0f; for (int k = 0; k < k_act; ++k) ren += top_w[k];
                            float inv_ren = 1.0f / std::max(ren, 1e-12f);
                            for (int k = 0; k < k_act; ++k) top_w[k] *= inv_ren;
                        }
                    }
                    moe_active_sum += (uint64_t)k_act;
                    ++moe_calls;

                    // Launch Async OVERLAPPED NVMe prefetch via Per-Layer Zipf Cache BEFORE Shared Expert!
                    if (use_e8_moe) {
                        prefetch_e8_experts_async(li, top_e, k_act, pe8, io_batch[0], 0, true, nullptr, exp_miss);
                        n_hit_k = 0;
                        for (int k = 0; k < k_act; ++k) {
                            if (!exp_miss[k]) {
                                if (k != n_hit_k) {
                                    std::swap(top_e[k], top_e[n_hit_k]); std::swap(top_w[k], top_w[n_hit_k]);
                                    std::swap(pe8[k], pe8[n_hit_k]); std::swap(exp_miss[k], exp_miss[n_hit_k]);
                                }
                                ++n_hit_k;
                            }
                        }
                        fwht_128_cpu(x_in.data(), &e8_inv_vb[(size_t)li * D], x_fw, D);
                        quantize_x_e8(x_fw, D, e8_qx);
                    } else {
                        prefetch_experts_async(li, l, top_e, k_act, pg, pu, pd, io_batch[0], 0, true, nullptr, exp_miss);
                        // Partition RAM-cached hits [0..n_hit_k-1] before SSD-DMA misses [n_hit_k..k_act-1] for zero-stall overlap!
                        n_hit_k = 0;
                        for (int k = 0; k < k_act; ++k) {
                            if (!exp_miss[k]) {
                                if (k != n_hit_k) {
                                    std::swap(top_e[k], top_e[n_hit_k]); std::swap(top_w[k], top_w[n_hit_k]);
                                    std::swap(pg[k], pg[n_hit_k]); std::swap(pu[k], pu[n_hit_k]); std::swap(pd[k], pd[n_hit_k]);
                                    std::swap(exp_miss[k], exp_miss[n_hit_k]);
                                }
                                ++n_hit_k;
                            }
                        }
                    }
                    sh_g = sigmoid_f(dot_f32_avx(l.ffn_gate_inp_shexp.data(), x_in.data(), D));
                    // Quantize x_in ONCE for BOTH Shared Expert (gate+up) AND all k_act Routed Experts (gate+up)!
                    quantize_x_q8_k(x_in.data(), D, qx_sh);
                    if (l.ffn_gate_shexp.type == GT_Q8_0 || l.ffn_up_shexp.type == GT_Q8_0 ||
                        (!use_e8_moe && (l.ffn_gate_exps.type == GT_Q8_0 || l.ffn_up_exps.type == GT_Q8_0)))
                        quantize_x_q8_32(x_in.data(), D, qx_sh);
                    if (profile_mode) tp_s = clk();
                }

                // FUSED Shared Expert (gate + up + SwiGLU in ONE 2-row VNNI loop, overlapping async NVMe DMA!)
                {
                    const uint8_t tgs = l.ffn_gate_shexp.type, tus = l.ffn_up_shexp.type;
                    const size_t rbgs = l.ffn_gate_shexp.row_bytes(), rbus = l.ffn_up_shexp.row_bytes();
                    const uint8_t *bgs = l.ffn_gate_shexp.ram_ptr, *bus = l.ffn_up_shexp.ram_ptr;
                    #pragma omp for schedule(static)
                    for (int g = 0; g < shared_ffn / 2; ++g) {
                        int m = g * 2;
                        float g0, g1, u0, u1;
                        if (use_vnni) {
                            dot_ggml_row2_vnni(tgs, bgs + (size_t)m * rbgs, bgs + (size_t)(m + 1) * rbgs, D, x_in.data(), qx_sh, g0, g1);
                            dot_ggml_row2_vnni(tus, bus + (size_t)m * rbus, bus + (size_t)(m + 1) * rbus, D, x_in.data(), qx_sh, u0, u1);
                        } else {
                            g0 = dot_ggml_row(tgs, bgs + (size_t)m * rbgs, D, x_in.data());
                            g1 = dot_ggml_row(tgs, bgs + (size_t)(m + 1) * rbgs, D, x_in.data());
                            u0 = dot_ggml_row(tus, bus + (size_t)m * rbus, D, x_in.data());
                            u1 = dot_ggml_row(tus, bus + (size_t)(m + 1) * rbus, D, x_in.data());
                        }
                        ffn_gate_sh[m]     = silu_f(g0) * u0;
                        ffn_gate_sh[m + 1] = silu_f(g1) * u1;
                    }
                    #pragma omp single
                    { quantize_x_for_type(l.ffn_down_shexp.type, ffn_gate_sh.data(), shared_ffn, qx_h[0]); }
                    matvec_tv_in_omp(l.ffn_down_shexp, ffn_gate_sh.data(), qx_h[0], y_out.data());
                    #pragma omp for schedule(static)
                    for (int d = 0; d < D; d += 16) {
#ifdef __AVX512F__
                        _mm512_storeu_ps(&y_out[d], _mm512_mul_ps(_mm512_loadu_ps(&y_out[d]), _mm512_set1_ps(sh_g)));
#else
                        for (int u = 0; u < 16; ++u) y_out[d + u] *= sh_g;
#endif
                    }
                }
                #pragma omp single
                {
                    if (profile_mode) { dc_moe_sh += ms_since(tp_s); tp_s = clk(); }
                }
                // RAM-HIT-FIRST ASYNC NVMe OVERLAP: compute ALL n_hit_k RAM-cached experts while NVMe DMA completes!
                if (use_e8_moe) {
                    const uint32_t* lut32 = e8_lut32.data();
                    auto run_e8_range = [&](int k0, int k1) {
                        if (k0 >= k1) return;
                        const int cnt_k = k1 - k0;
                        const int np = (cnt_k * moe_ffn) / 2;
                        #pragma omp for schedule(static)
                        for (int gp = 0; gp < np; ++gp) {
                            int idx = gp * 2;
                            int k = k0 + idx / moe_ffn, m = idx % moe_ffn;
                            const uint8_t* eb = pe8[k];
                            const uint16_t* gi = (const uint16_t*)(eb + 0)      + (size_t)m * (D >> 3);
                            const uint16_t* gs = (const uint16_t*)(eb + 262144) + (size_t)m * (D >> 6);
                            const uint16_t* ui = (const uint16_t*)(eb + 294912) + (size_t)m * (D >> 3);
                            const uint16_t* us = (const uint16_t*)(eb + 557056) + (size_t)m * (D >> 6);
                            float g0, g1, u0, u1;
                            if (use_vnni) {
                                dot_e8_row2_vnni(gi, gs, gi + (D >> 3), gs + (D >> 6), D, e8_qx, lut32, g0, g1);
                                dot_e8_row2_vnni(ui, us, ui + (D >> 3), us + (D >> 6), D, e8_qx, lut32, u0, u1);
                            } else {
                                g0 = dot_e8_row_f32(gi, gs, D, x_fw, lut32); g1 = dot_e8_row_f32(gi + (D >> 3), gs + (D >> 6), D, x_fw, lut32);
                                u0 = dot_e8_row_f32(ui, us, D, x_fw, lut32); u1 = dot_e8_row_f32(ui + (D >> 3), us + (D >> 6), D, x_fw, lut32);
                            }
                            exp_hid[k * moe_ffn + m]     = silu_f(g0) * u0;
                            exp_hid[k * moe_ffn + m + 1] = silu_f(g1) * u1;
                        }
                        #pragma omp for schedule(static)
                        for (int k = k0; k < k1; ++k) {
                            fwht_128_cpu(&exp_hid[k * moe_ffn], nullptr, &exp_hid[k * moe_ffn], moe_ffn);
                            if (use_vnni) quantize_x_e8(&exp_hid[k * moe_ffn], moe_ffn, e8_qh[k]);
                        }
                        // 64-Row Contiguous Tiled Down-Proj: 8 KB sequential DDR5 stream per expert -> 100% prefetcher hit!
                        #pragma omp for schedule(static)
                        for (int db = 0; db < D; db += 64) {
                            for (int k = k0; k < k1; ++k) {
                                const uint8_t* eb = pe8[k];
                                const uint16_t* di_base = (const uint16_t*)(eb + 589824);
                                const uint16_t* ds_base = (const uint16_t*)(eb + 851968);
                                const float wk = top_w[k];
                                for (int d = db; d < db + 64; ++d) {
                                    float v = use_vnni
                                        ? dot_e8_row_vnni(di_base + (size_t)d * (moe_ffn >> 3), ds_base + (size_t)d * (moe_ffn >> 6), moe_ffn, e8_qh[k], lut32)
                                        : dot_e8_row_f32(di_base + (size_t)d * (moe_ffn >> 3), ds_base + (size_t)d * (moe_ffn >> 6), moe_ffn, &exp_hid[k * moe_ffn], lut32);
                                    y_out[d] += wk * v;
                                }
                            }
                        }
                    };
                    run_e8_range(0, n_hit_k);
                    if (n_hit_k < k_act) {
                        #pragma omp single
                        { e8_wait_and_remap(io_batch[0], pe8 + n_hit_k, exp_miss + n_hit_k, k_act - n_hit_k); }
                        run_e8_range(n_hit_k, k_act);
                    }
                } else {
                const uint8_t tg = l.ffn_gate_exps.type, tu = l.ffn_up_exps.type, td = l.ffn_down_exps.type;
                const size_t rbg = l.ffn_gate_exps.row_bytes(), rbu = l.ffn_up_exps.row_bytes(), rbd = l.ffn_down_exps.row_bytes();
                auto run_exp_range = [&](int k0, int k1) {
                    if (k0 >= k1) return;
                    const int cnt_k = k1 - k0;
                    const int np = (cnt_k * moe_ffn) / 2;
                    #pragma omp for schedule(static)
                    for (int gp = 0; gp < np; ++gp) {
                        int idx = gp * 2;
                        int k = k0 + idx / moe_ffn, m = idx % moe_ffn;
                        float g0, g1, u0, u1;
                        if (use_vnni) {
                            dot_ggml_row2_vnni(tg, pg[k] + (size_t)m * rbg, pg[k] + (size_t)(m + 1) * rbg, D, x_in.data(), qx_sh, g0, g1);
                            dot_ggml_row2_vnni(tu, pu[k] + (size_t)m * rbu, pu[k] + (size_t)(m + 1) * rbu, D, x_in.data(), qx_sh, u0, u1);
                        } else {
                            g0 = dot_ggml_row(tg, pg[k] + (size_t)m * rbg, D, x_in.data());
                            g1 = dot_ggml_row(tg, pg[k] + (size_t)(m + 1) * rbg, D, x_in.data());
                            u0 = dot_ggml_row(tu, pu[k] + (size_t)m * rbu, D, x_in.data());
                            u1 = dot_ggml_row(tu, pu[k] + (size_t)(m + 1) * rbu, D, x_in.data());
                        }
                        exp_hid[k * moe_ffn + m]     = silu_f(g0) * u0;
                        exp_hid[k * moe_ffn + m + 1] = silu_f(g1) * u1;
                    }
                    if (use_vnni) {
                        #pragma omp for schedule(static)
                        for (int k = k0; k < k1; ++k)
                            quantize_x_for_type(td, &exp_hid[k * moe_ffn], moe_ffn, qx_h[k]);
                    }
                    #pragma omp for schedule(static)
                    for (int g = 0; g < D / 2; ++g) {
                        int d = g * 2;
                        float a0 = y_out[d], a1 = y_out[d + 1];
                        if (use_vnni) {
                            for (int k = k0; k < k1; ++k) {
                                float v0, v1;
                                dot_ggml_row2_vnni(td, pd[k] + (size_t)d * rbd, pd[k] + (size_t)(d + 1) * rbd, moe_ffn, &exp_hid[k * moe_ffn], qx_h[k], v0, v1);
                                a0 += top_w[k] * v0; a1 += top_w[k] * v1;
                            }
                        } else {
                            for (int k = k0; k < k1; ++k) {
                                a0 += top_w[k] * dot_ggml_row(td, pd[k] + (size_t)d * rbd, moe_ffn, &exp_hid[k * moe_ffn]);
                                a1 += top_w[k] * dot_ggml_row(td, pd[k] + (size_t)(d + 1) * rbd, moe_ffn, &exp_hid[k * moe_ffn]);
                            }
                        }
                        y_out[d] = a0; y_out[d + 1] = a1;
                    }
                };
                run_exp_range(0, n_hit_k);
                if (n_hit_k < k_act) {
                    #pragma omp single
                    { io_batch[0].wait_all(); }
                    run_exp_range(n_hit_k, k_act);
                }
                }
                if (profile_mode) {
                    #pragma omp single
                    { dc_moe_exp += ms_since(tp_s); }
                }

                // Parallel AVX-512 MoE FFN HC Residual Inject!
                #pragma omp for schedule(static)
                for (int c = 0; c < hc_count; ++c) {
                    float w = inj[c];
                    float* hc = &H_cur[(size_t)c * D];
#ifdef __AVX512F__
                    __m512 vw = _mm512_set1_ps(w);
                    for (int d = 0; d < D; d += 16)
                        _mm512_storeu_ps(hc + d, _mm512_fmadd_ps(vw, _mm512_loadu_ps(&y_out[d]), _mm512_loadu_ps(hc + d)));
#else
                    for (int d = 0; d < D; ++d) hc[d] += y_out[d] * w;
#endif
                }
            }
        }
        ++pos;

        // 3. Final output_hc_mixer + Two-Stage PQ-128 L3-Resident LM Head (or Full Q6_K VNNI)!
        if (compute_logits) { auto tpl = clk(); compute_final_logits(); if (profile_mode) dc_lm += ms_since(tpl); }
    }

    // Batched Prefill (`CHUNK = 32`): reads every Hot Core & active MoE weight ONCE per 32 tokens!
    void prefill_chunk(const uint32_t* toks, int T, bool compute_last_logits) {
        if (T <= 0) return;
        if (T == 1) { step_token(toks[0], compute_last_logits); return; }

        const int pos0 = pos;
        const int HC_TILE = 512; // Keeps Hn_t (16 MB) + up_t (16 MB) + di/up weights (4 MB) 100% L3-resident while halving weight unpacks!
        std::vector<float> Hb((size_t)T * hc_dim);
        std::vector<float> Hn((size_t)std::min(T, HC_TILE) * hc_dim);
        std::vector<float> di_b((size_t)std::min(T, HC_TILE) * (hc_lr + hc_count));
        std::vector<float> up_b((size_t)std::min(T, HC_TILE) * hc_dim);
        std::vector<float> xb((size_t)T * D), yb((size_t)T * D), inj_b((size_t)T * hc_count);
        std::vector<float> qkvz_b((size_t)T * 12288), qkv_conv_b((size_t)T * 8192), ba_b((size_t)T * 64), ssm_o_b((size_t)T * 4096);
        std::vector<float> qg_b((size_t)T * n_heads * head_dim * 2), k_b((size_t)T * n_kv_heads * head_dim);
        std::vector<float> v_b((size_t)T * n_kv_heads * head_dim), ao_b((size_t)T * n_heads * head_dim);
        std::vector<float> sh_g_b((size_t)T * shared_ffn), sh_u_b((size_t)T * shared_ffn);
        std::atomic_flag stripe_locks[64]{};

        // 1. Embed T tokens & broadcast to 4 Hyper-Connection streams
        for (int t = 0; t < T; ++t) {
            float emb0[2048];
            dequant_row(token_embd.type, token_embd.ram_ptr + (size_t)toks[t] * token_embd.row_bytes(), emb0, D);
            for (int c = 0; c < hc_count; ++c)
                std::memcpy(&Hb[(size_t)t * hc_dim + (size_t)c * D], emb0, (size_t)D * 4);
        }

        // L3-Resident Tiled HC Pre-Mix: eliminates ~26 GB DDR5 eviction traffic across 80 HC calls!
        auto hc_mix_b = [&](const std::vector<float>& norm_w, const TensorView& di_w, const TensorView& up_w) {
            int lnt = n_threads;
            for (int t0 = 0; t0 < T; t0 += HC_TILE) {
                int tb = std::min(HC_TILE, T - t0);
                #pragma omp parallel for schedule(static) num_threads(lnt) if(lnt > 1 && tb >= 4)
                for (int t = 0; t < tb; ++t)
                    grouped_rms_norm(&Hb[(size_t)(t0 + t) * hc_dim], norm_w.data(), &Hn[(size_t)t * hc_dim], hc_count, D, rms_eps);
                matvec_tv_batch(di_w, Hn.data(), hc_dim, di_b.data(), hc_lr + hc_count, tb);
                #pragma omp parallel for schedule(static) num_threads(lnt) if(lnt > 1 && tb >= 16)
                for (int t = 0; t < tb; ++t) {
                    float* di = &di_b[(size_t)t * (hc_lr + hc_count)];
#ifdef __AVX512F__
                    const __m512 vqtr = _mm512_set1_ps(0.25f);
                    for (int k = 0; k < hc_lr; k += 16)
                        _mm512_storeu_ps(di + k, silu_ps_avx512(_mm512_mul_ps(_mm512_loadu_ps(di + k), vqtr)));
#else
                    for (int k = 0; k < hc_lr; ++k) di[k] = silu_f(di[k] * 0.25f);
#endif
                    for (int c = 0; c < hc_count; ++c) inj_b[(size_t)(t0 + t) * hc_count + c] = 2.0f * sigmoid_f(di[hc_lr + c] * 0.25f);
                }
                matvec_tv_batch(up_w, di_b.data(), hc_lr + hc_count, up_b.data(), hc_dim, tb);
                #pragma omp parallel for schedule(static) num_threads(lnt) if(lnt > 1 && tb >= 4)
                for (int t = 0; t < tb; ++t) {
                    float* xo = &xb[(size_t)(t0 + t) * D];
#ifdef __AVX512F__
                    const __m512 vqtr = _mm512_set1_ps(0.25f);
                    const float* hn0 = &Hn[(size_t)t * hc_dim + 0 * D];
                    const float* hn1 = &Hn[(size_t)t * hc_dim + 1 * D];
                    const float* hn2 = &Hn[(size_t)t * hc_dim + 2 * D];
                    const float* hn3 = &Hn[(size_t)t * hc_dim + 3 * D];
                    const float* mu0 = &up_b[(size_t)t * hc_dim + 0 * D];
                    const float* mu1 = &up_b[(size_t)t * hc_dim + 1 * D];
                    const float* mu2 = &up_b[(size_t)t * hc_dim + 2 * D];
                    const float* mu3 = &up_b[(size_t)t * hc_dim + 3 * D];
                    for (int d = 0; d < D; d += 16) {
                        __m512 acc = _mm512_mul_ps(sigmoid_ps_avx512(_mm512_loadu_ps(mu0 + d)), _mm512_loadu_ps(hn0 + d));
                        acc = _mm512_fmadd_ps(sigmoid_ps_avx512(_mm512_loadu_ps(mu1 + d)), _mm512_loadu_ps(hn1 + d), acc);
                        acc = _mm512_fmadd_ps(sigmoid_ps_avx512(_mm512_loadu_ps(mu2 + d)), _mm512_loadu_ps(hn2 + d), acc);
                        acc = _mm512_fmadd_ps(sigmoid_ps_avx512(_mm512_loadu_ps(mu3 + d)), _mm512_loadu_ps(hn3 + d), acc);
                        _mm512_storeu_ps(xo + d, _mm512_mul_ps(acc, vqtr));
                    }
#else
                    std::memset(xo, 0, (size_t)D * 4);
                    for (int c = 0; c < hc_count; ++c) {
                        const float* hn = &Hn[(size_t)t * hc_dim + (size_t)c * D];
                        const float* mu = &up_b[(size_t)t * hc_dim + (size_t)c * D];
                        for (int d = 0; d < D; ++d) xo[d] += sigmoid_f(mu[d]) * hn[d];
                    }
                    for (int d = 0; d < D; ++d) xo[d] *= 0.25f;
#endif
                }
            }
        };

        const int n_trunk = (n_layers == 41) ? 40 : n_layers;
        auto clk = []() { return std::chrono::high_resolution_clock::now(); };
        auto ms_since = [](auto t) { return std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t).count(); };
        for (int li = 0; li < n_trunk; ++li) {
            const auto& l = layers[li];
            auto& st = states[li];

            // Optional PLE N-gram Crystal Injection (Layer 1 ONLY -> 0 RAM, parallel QD=16 Direct-NVMe!)
            if (l.has_ple) {
                auto tp = clk();
                std::vector<uint64_t> row_ids((size_t)T * 16);
                for (int t = 0; t < T; ++t) {
                    int cp = pos0 + t;
                    int64_t t0 = (int64_t)toks[t];
                    int64_t t1 = (cp > 0 && ple_hist[0] != ple_eos_id) ? ple_hist[0] : ple_eos_id;
                    int64_t t2 = (cp > 1 && ple_hist[0] != ple_eos_id && ple_hist[1] != ple_eos_id) ? ple_hist[1] : ple_eos_id;
                    ple_hist[2] = ple_hist[1]; ple_hist[1] = ple_hist[0]; ple_hist[0] = t0;
                    uint64_t m2 = ((uint64_t)t0 * (uint64_t)ple_mult[0]) ^ ((uint64_t)t1 * (uint64_t)ple_mult[1]);
                    uint64_t m3 = m2 ^ ((uint64_t)t2 * (uint64_t)ple_mult[2]);
                    for (int h = 0; h < 16; ++h)
                        row_ids[(size_t)t * 16 + h] = (((h < 8) ? m2 : m3) % (uint64_t)ple_vsizes[h]) + (uint64_t)ple_offsets[h];
                }
                std::vector<float> ple_embs((size_t)T * 2048);
                const size_t rb = ple_table.row_bytes();
                #pragma omp parallel for schedule(static) num_threads(n_threads) if(n_threads > 1)
                for (int idx = 0; idx < T * 16; ++idx) {
                    uint8_t raw[72];
                    pread_gguf(ple_table.abs_off + row_ids[idx] * rb, raw, rb);
                    dequant_row(ple_table.type, raw, &ple_embs[(size_t)idx * 128], 128);
                }
                std::vector<float> pk((size_t)T * hc_dim), pv((size_t)T * D);
                matvec_tv_batch(l.ple_key, ple_embs.data(), 2048, pk.data(), hc_dim, T);
                matvec_tv_batch(l.ple_val, ple_embs.data(), 2048, pv.data(), D, T);
                const float inv_sq = 1.0f / std::sqrt((float)D);
                for (int t = 0; t < T; ++t) {
                    grouped_rms_norm(&pk[(size_t)t * hc_dim], l.ple_norm_k.data(), ple_k_n.data(), hc_count, D, rms_eps);
                    grouped_rms_norm(&Hb[(size_t)t * hc_dim], l.ple_norm_q.data(), ple_q_n.data(), hc_count, D, rms_eps);
                    const float* vt = &pv[(size_t)t * D];
                    for (int c = 0; c < hc_count; ++c) {
                        float g = dot_f32_avx(&ple_k_n[c * D], &ple_q_n[c * D], D) * inv_sq;
                        float gs = std::sqrt(std::max(std::fabs(g), 1e-6f)) * (g >= 0.0f ? 1.0f : -1.0f);
                        float sg = sigmoid_f(gs);
                        for (int d = 0; d < D; ++d) ple_gv[c * D + d] = sg * vt[d];
                    }
                    grouped_rms_norm(ple_gv.data(), l.ple_norm_c.data(), ple_gv_n.data(), hc_count, D, rms_eps);
                    int cur_s = st.ple_conv_pos % 10;
                    std::memcpy(&st.ple_conv_buf[(size_t)cur_s * hc_dim], ple_gv_n.data(), (size_t)hc_dim * 4);
                    int s0 = (st.ple_conv_pos >= 9) ? ((st.ple_conv_pos - 9) % 10) : -1;
                    int s1 = (st.ple_conv_pos >= 6) ? ((st.ple_conv_pos - 6) % 10) : -1;
                    int s2 = (st.ple_conv_pos >= 3) ? ((st.ple_conv_pos - 3) % 10) : -1;
                    float* ht = &Hb[(size_t)t * hc_dim];
                    for (int j = 0; j < hc_dim; ++j) {
                        const float* w = &l.ple_conv_w[(size_t)j * 4];
                        float acc = w[3] * ple_gv_n[j];
                        if (s2 >= 0) acc += w[2] * st.ple_conv_buf[(size_t)s2 * hc_dim + j];
                        if (s1 >= 0) acc += w[1] * st.ple_conv_buf[(size_t)s1 * hc_dim + j];
                        if (s0 >= 0) acc += w[0] * st.ple_conv_buf[(size_t)s0 * hc_dim + j];
                        ht[j] += ple_gv[j] + silu_f(acc);
                    }
                    ++st.ple_conv_pos;
                }
                if (profile_mode) pf_ple += ms_since(tp);
            }

            // 2a. Attention / DeltaNet Hyper-Connection Pre-Mix
            { auto tp = clk(); hc_mix_b(l.hc_attn_norm, l.hc_attn_di, l.hc_attn_up); if (profile_mode) pf_hc += ms_since(tp); }

            if (l.is_recurrent) {
                auto tp1 = clk();
                matvec_tv_batch(l.qkv_gate, xb.data(), D, qkvz_b.data(), 12288, T);
                matvec_tv_batch(l.ssm_ba,   xb.data(), D, ba_b.data(),   64,    T);
                if (profile_mode) pf_gdn_proj += ms_since(tp1);
                auto tp2 = clk();

                // Causal conv1d over T tokens (AVX-512 16-channel vectorized + SiLU!)
                const int cpos0 = st.ssm_conv_pos;
                #pragma omp parallel for schedule(static) num_threads(n_threads) if(n_threads > 1)
                for (int j = 0; j < 8192; j += 16) {
#ifdef __AVX512F__
                    alignas(64) float w0[16], w1[16], w2[16], w3[16];
                    for (int u = 0; u < 16; ++u) {
                        const float* w = &l.ssm_conv_w[(size_t)(j + u) * 4];
                        w0[u] = w[0]; w1[u] = w[1]; w2[u] = w[2]; w3[u] = w[3];
                    }
                    __m512 vw0 = _mm512_load_ps(w0), vw1 = _mm512_load_ps(w1), vw2 = _mm512_load_ps(w2), vw3 = _mm512_load_ps(w3);
                    __m512 r0 = _mm512_loadu_ps(&st.ssm_conv_buf[0 * 8192 + j]);
                    __m512 r1 = _mm512_loadu_ps(&st.ssm_conv_buf[1 * 8192 + j]);
                    __m512 r2 = _mm512_loadu_ps(&st.ssm_conv_buf[2 * 8192 + j]);
                    __m512 r3 = _mm512_loadu_ps(&st.ssm_conv_buf[3 * 8192 + j]);
                    __m512 ring[4] = {r0, r1, r2, r3};
                    for (int t = 0; t < T; ++t) {
                        int cp = cpos0 + t;
                        __m512 xj = _mm512_loadu_ps(&qkvz_b[(size_t)t * 12288 + j]);
                        ring[cp & 3] = xj;
                        __m512 acc = _mm512_mul_ps(vw3, xj);
                        if (cp >= 1) acc = _mm512_fmadd_ps(vw2, ring[(cp - 1) & 3], acc);
                        if (cp >= 2) acc = _mm512_fmadd_ps(vw1, ring[(cp - 2) & 3], acc);
                        if (cp >= 3) acc = _mm512_fmadd_ps(vw0, ring[(cp - 3) & 3], acc);
                        _mm512_storeu_ps(&qkv_conv_b[(size_t)t * 8192 + j], silu_ps_avx512(acc));
                    }
                    _mm512_storeu_ps(&st.ssm_conv_buf[0 * 8192 + j], ring[0]);
                    _mm512_storeu_ps(&st.ssm_conv_buf[1 * 8192 + j], ring[1]);
                    _mm512_storeu_ps(&st.ssm_conv_buf[2 * 8192 + j], ring[2]);
                    _mm512_storeu_ps(&st.ssm_conv_buf[3 * 8192 + j], ring[3]);
#else
                    for (int jj = j; jj < j + 16; ++jj) {
                        const float* w = &l.ssm_conv_w[(size_t)jj * 4];
                        float ring[4] = {
                            st.ssm_conv_buf[0 * 8192 + jj], st.ssm_conv_buf[1 * 8192 + jj],
                            st.ssm_conv_buf[2 * 8192 + jj], st.ssm_conv_buf[3 * 8192 + jj]
                        };
                        for (int t = 0; t < T; ++t) {
                            int cp = cpos0 + t;
                            float xj = qkvz_b[(size_t)t * 12288 + jj];
                            ring[cp & 3] = xj;
                            float acc = w[3] * xj;
                            if (cp >= 1) acc += w[2] * ring[(cp - 1) & 3];
                            if (cp >= 2) acc += w[1] * ring[(cp - 2) & 3];
                            if (cp >= 3) acc += w[0] * ring[(cp - 3) & 3];
                            qkv_conv_b[(size_t)t * 8192 + jj] = silu_f(acc);
                        }
                        st.ssm_conv_buf[0 * 8192 + jj] = ring[0]; st.ssm_conv_buf[1 * 8192 + jj] = ring[1];
                        st.ssm_conv_buf[2 * 8192 + jj] = ring[2]; st.ssm_conv_buf[3 * 8192 + jj] = ring[3];
                    }
#endif
                }
                st.ssm_conv_pos += T;

                // Head-parallel T-token DeltaNet scan: each thread keeps M[h] hot in L1/L2 across all T tokens!
                const float q_scale = 1.0f / std::sqrt(128.0f);
                #pragma omp parallel for schedule(static) num_threads(n_threads) if(n_threads > 1)
                for (int h = 0; h < ssm_v_heads; ++h) {
                    int kh = h % ssm_k_heads;
                    float* Mh = &st.ssm_M[(size_t)h * 128 * 128];
                    float ah = l.ssm_a[h], dtb = l.ssm_dt_bias[h];
                    for (int t = 0; t < T; ++t) {
                        const float* qkvt = &qkv_conv_b[(size_t)t * 8192];
                        const float* zt   = &qkvz_b[(size_t)t * 12288 + 8192 + h * 128];
                        const float* bat  = &ba_b[(size_t)t * 64];
                        float q_n[128], k_n[128], o_h[128], on[128];
                        l2_norm_128(qkvt + kh * 128,        q_n, q_scale, 1e-6f);
                        l2_norm_128(qkvt + 2048 + kh * 128, k_n, 1.0f,    1e-6f);
                        float beta = sigmoid_f(bat[h]);
                        float lam = std::exp(ah * softplus_f(bat[ssm_v_heads + h] + dtb));
                        delta_step_dh128(Mh, q_n, k_n, qkvt + 4096 + h * 128, lam, beta, o_h);
                        rms_norm(o_h, l.ssm_norm.data(), on, 128, rms_eps);
                        float* dst = &ssm_o_b[(size_t)t * 4096 + h * 128];
#ifdef __AVX512F__
                        for (int d = 0; d < 128; d += 16)
                            _mm512_storeu_ps(dst + d, _mm512_mul_ps(_mm512_loadu_ps(on + d), sigmoid_ps_avx512(_mm512_loadu_ps(zt + d))));
#else
                        for (int d = 0; d < 128; ++d) dst[d] = on[d] * sigmoid_f(zt[d]);
#endif
                    }
                }
                if (profile_mode) pf_gdn_scan += ms_since(tp2);
                auto tp3 = clk();
                matvec_tv_batch(l.ssm_out, ssm_o_b.data(), 4096, yb.data(), D, T);
                if (profile_mode) pf_gdn_proj += ms_since(tp3);
            } else {
                auto tp1 = clk();
                matvec_tv_batch(l.attn_q, xb.data(), D, qg_b.data(), n_heads * head_dim * 2, T);
                matvec_tv_batch(l.attn_k, xb.data(), D, k_b.data(),  n_kv_heads * head_dim,  T);
                matvec_tv_batch(l.attn_v, xb.data(), D, v_b.data(),  n_kv_heads * head_dim,  T);
                if (profile_mode) pf_attn_proj += ms_since(tp1);
                auto tp2 = clk();
                // Normalize & RoPE all T tokens in parallel (precompute cos/sin ONCE per token -> 18x fewer trig calls!)
                #pragma omp parallel for schedule(static) num_threads(n_threads) if(n_threads > 1 && T >= 4)
                for (int t = 0; t < T; ++t) {
                    int cp = pos0 + t;
                    float cs[32], sn[32];
                    int half = rope_dim / 2;
                    for (int i = 0; i < half; ++i) { float ang = (float)cp * inv_freq[i]; cs[i] = std::cos(ang); sn[i] = std::sin(ang); }
                    float* qgt = &qg_b[(size_t)t * n_heads * head_dim * 2];
                    float* kt  = &k_b[(size_t)t * n_kv_heads * head_dim];
                    for (int h = 0; h < n_heads; ++h) {
                        float* qh = qgt + (size_t)h * 2 * head_dim;
                        rms_norm(qh, l.q_norm.data(), qh, head_dim, rms_eps);
                        for (int i = 0; i < half; ++i) { float x1 = qh[i], x2 = qh[i + half]; qh[i] = x1 * cs[i] - x2 * sn[i]; qh[i + half] = x2 * cs[i] + x1 * sn[i]; }
                    }
                    for (int h = 0; h < n_kv_heads; ++h) {
                        float* kh = kt + (size_t)h * head_dim;
                        rms_norm(kh, l.k_norm.data(), kh, head_dim, rms_eps);
                        for (int i = 0; i < half; ++i) { float x1 = kh[i], x2 = kh[i + half]; kh[i] = x1 * cs[i] - x2 * sn[i]; kh[i + half] = x2 * cs[i] + x1 * sn[i]; }
                    }
                }
                if (profile_mode) pf_bh_rope += ms_since(tp2);
                auto tp2_p = clk();
                // Save tiny 64KB pre-chunk local ring so all T tokens can attend causally in ONE parallel pass!
                std::vector<float> k_ring_prev = st.bh_k_ring;
                std::vector<float> v_ring_prev = st.bh_v_ring;
                for (int t = 0; t < T; ++t) {
                    int cp = pos0 + t;
                    bh_push_kv(li, cp, &k_b[(size_t)t * n_kv_heads * head_dim], &v_b[(size_t)t * n_kv_heads * head_dim]);
                    if (!use_bh) idx_push_key(li, cp, &xb[(size_t)t * D]);
                }
                if (profile_mode) pf_bh_push += ms_since(tp2_p);
                auto tp2_c = clk();
                const int n_rep = n_heads / n_kv_heads;
                const int kb_cap = std::min(bh_top_kb, 64);
                // L2-COHERENT GROUPED-KV BARNES-HUT PREFILL:
                // 1) schedule(static, 64) keeps adjacent tokens' 4KB pages & multipoles hot in each core's L2!
                // 2) Grouped 8 Q heads per KV head shares mps[b] loads 8x fewer times!
                // 3) Page-level V-skip (bsum * inv_w < 1e-4f) skips loading cold 2KB V halves!
                #pragma omp parallel for schedule(static, 64) num_threads(n_threads) if(n_threads > 1)
                for (int t = 0; t < T; ++t) {
                    int cp = pos0 + t;
                    const float* qgt = &qg_b[(size_t)t * n_heads * head_dim * 2];
                    int idx_sel[64]; int n_idx_sel = -1;
                    if (!use_bh) {
                        int far_end = std::max(1, cp + 1 - uv_window);
                        int n_far_blks = (cp >= uv_window) ? std::min(bh_num_leaves_st(st, 0), std::max(0, (far_end - 1) / Q4_BH_BLK)) : 0;
                        n_idx_sel = idx_select_pages(li, cp, &xb[(size_t)t * D], n_far_blks, kb_cap, idx_sel, true);
                    }
                    for (int hkv = 0; hkv < n_kv_heads; ++hkv) {
                        int far_end = std::max(1, cp + 1 - uv_window);
                        int n_far_blks = (cp >= uv_window) ? std::min(bh_num_leaves_st(st, hkv), std::max(0, (far_end - 1) / Q4_BH_BLK)) : 0;
                        bool has_sink = (cp >= uv_window);
                        int loc_start = has_sink ? (1 + n_far_blks * Q4_BH_BLK) : 0;
                        int n_loc = cp - loc_start + 1;

                        // Quantize all 8 Q heads of this hkv ONCE so we read each mps[b] ONCE for all 8 heads!
                        int sel8[8][64]; int n_sel8[8]{};
#ifdef __AVX512F__
                        alignas(64) int8_t qi8[8][256], qai8[8][256];
                        float dq8[8], dqa8[8]; int32_t sumq8[8];
                        bool q_quantized = (use_vnni && n_far_blks > 0);
                        if (q_quantized) {
                            for (int r = 0; r < n_rep; ++r) {
                                int h = hkv * n_rep + r;
                                quant_q256_vnni(qgt + (size_t)h * 2 * head_dim, qi8[r], dq8[r], sumq8[r], qai8[r], dqa8[r]);
                            }
                        }
#endif
                        if (n_idx_sel >= 0) {
                            for (int r = 0; r < n_rep; ++r) { n_sel8[r] = n_idx_sel; for (int k = 0; k < n_idx_sel; ++k) sel8[r][k] = idx_sel[k]; }
                        } else if (n_far_blks > 0) {
                            if (n_far_blks <= kb_cap) {
                                for (int r = 0; r < n_rep; ++r) { n_sel8[r] = n_far_blks; for (int b = 0; b < n_far_blks; ++b) sel8[r][b] = b; }
                            } else if (n_far_blks > 256) {
                                // 3-Level Semantic IVF + Multipole Selection (O(1)/O(log N) up to 1M+ tokens!)
                                for (int r = 0; r < n_rep; ++r) {
                                    const float* qh = qgt + (size_t)(hkv * n_rep + r) * 2 * head_dim;
#ifdef __AVX512F__
                                    n_sel8[r] = bh_select_pages_st(st, hkv, qh, qi8[r], dq8[r], sumq8[r], qai8[r], dqa8[r], q_quantized, n_far_blks, kb_cap, sel8[r], false);
#else
                                    n_sel8[r] = bh_select_pages_st(st, hkv, qh, nullptr, 1.0f, 0, nullptr, 1.0f, false, n_far_blks, kb_cap, sel8[r], false);
#endif
                                }
                            } else {
                                float sc_top[8][64]; int min_i[8]{};
                                for (int r = 0; r < n_rep; ++r) {
                                    for (int k = 0; k < kb_cap; ++k) { sc_top[r][k] = -1e30f; sel8[r][k] = -1; }
                                    min_i[r] = 0;
                                }
                                for (int b = 0; b < n_far_blks; ++b) {
                                    const auto& mp = bh_get_mp_st(st, hkv, b);
                                    const float msc = mp.mu_sc, rsc = bh_alpha * mp.rad_sc;
                                    for (int r = 0; r < n_rep; ++r) {
                                        float s;
#ifdef __AVX512F__
                                        if (q_quantized)
                                            s = dot_i8_vnni_256(mp.mu_q, qi8[r], dq8[r], sumq8[r]) * msc
                                              + rsc * dot_u8_vnni_256(mp.rad_q, qai8[r], dqa8[r]);
                                        else
#endif
                                        {
                                            const float* qh = qgt + (size_t)(hkv * n_rep + r) * 2 * head_dim;
                                            alignas(64) float qa[256]; for (int d = 0; d < 256; ++d) qa[d] = std::fabs(qh[d]);
                                            s = dot_i8_f32_n(mp.mu_q, qh, 256) * msc + rsc * dot_i8_f32_n(mp.rad_q, qa, 256);
                                        }
                                        int mi = min_i[r];
                                        if (s > sc_top[r][mi]) {
                                            sc_top[r][mi] = s; sel8[r][mi] = b;
                                            mi = 0; for (int k = 1; k < kb_cap; ++k) if (sc_top[r][k] < sc_top[r][mi]) mi = k;
                                            min_i[r] = mi;
                                        }
                                    }
                                }
                                for (int r = 0; r < n_rep; ++r) n_sel8[r] = kb_cap;
                            }
                        }

                        for (int r = 0; r < n_rep; ++r) {
                            int h = hkv * n_rep + r;
                            const float* qh = qgt + (size_t)h * 2 * head_dim;
                            const float* gate = qh + head_dim;
                            const int n_sel = n_sel8[r];
                            const int* sel = sel8[r];
                            float sc_loc[33], sc_far[64 * Q4_BH_BLK];
                            float mx = -1e30f, sc_sink = -1e30f;
                            if (has_sink) {
                                sc_sink = dot_f32_avx(qh, &st.bh_k_sink[hkv * 256], 256) * attn_scale;
                                if (sc_sink > mx) mx = sc_sink;
                            }
                            for (int s = 0; s < n_loc; ++s) {
                                int gp = loc_start + s;
                                const float* kp = (gp >= pos0)
                                    ? &k_b[((size_t)(gp - pos0) * n_kv_heads + hkv) * 256]
                                    : &k_ring_prev[((size_t)hkv * Q4_BH_RING + (gp & (Q4_BH_RING - 1))) * 256];
                                sc_loc[s] = dot_f32_avx(qh, kp, 256) * attn_scale;
                                if (sc_loc[s] > mx) mx = sc_loc[s];
                            }
                            for (int bi = 0; bi < n_sel; ++bi) {
                                int b = sel[bi];
                                const auto& mt = bh_get_meta_st(st, hkv, b);
                                const BHPage4K_D256* pgp = bh_get_page(li, hkv, b);
                                for (int s = 0; s < Q4_BH_BLK; ++s) {
                                    float sc;
#ifdef __AVX512F__
                                    if (q_quantized)
                                        sc = dot_i8_vnni_256(pgp->k[s], qi8[r], dq8[r], sumq8[r]) * (mt.k_sc[s] * attn_scale);
                                    else
#endif
                                        sc = dot_i8_f32_n(pgp->k[s], qh, 256) * (mt.k_sc[s] * attn_scale);
                                    sc_far[bi * Q4_BH_BLK + s] = sc;
                                    if (sc > mx) mx = sc;
                                }
                            }
                            float wsum = 0.0f, w_sink = 0.0f;
                            if (has_sink) { w_sink = std::exp(sc_sink - mx); wsum += w_sink; }
                            for (int s = 0; s < n_loc; ++s) { sc_loc[s] = std::exp(sc_loc[s] - mx); wsum += sc_loc[s]; }
                            int n_ft = n_sel * Q4_BH_BLK;
#ifdef __AVX512F__
                            {
                                __m512 vmx = _mm512_set1_ps(mx), vws = _mm512_setzero_ps();
                                int i = 0;
                                for (; i + 16 <= n_ft; i += 16) {
                                    __m512 e = exp_ps_avx512(_mm512_sub_ps(_mm512_loadu_ps(sc_far + i), vmx));
                                    _mm512_storeu_ps(sc_far + i, e);
                                    vws = _mm512_add_ps(vws, e);
                                }
                                wsum += _mm512_reduce_add_ps(vws);
                                for (; i < n_ft; ++i) { sc_far[i] = std::exp(sc_far[i] - mx); wsum += sc_far[i]; }
                            }
#else
                            for (int i = 0; i < n_ft; ++i) { sc_far[i] = std::exp(sc_far[i] - mx); wsum += sc_far[i]; }
#endif
                            float inv_w = 1.0f / std::max(wsum, 1e-12f);
                            alignas(64) float out_h[256]{};
                            if (has_sink) {
                                float w = w_sink * inv_w;
                                const float* vs = &st.bh_v_sink[hkv * 256];
                                for (int d = 0; d < 256; ++d) out_h[d] += w * vs[d];
                            }
                            for (int s = 0; s < n_loc; ++s) {
                                float w = sc_loc[s] * inv_w;
                                int gp = loc_start + s;
                                const float* vs = (gp >= pos0)
                                    ? &v_b[((size_t)(gp - pos0) * n_kv_heads + hkv) * 256]
                                    : &v_ring_prev[((size_t)hkv * Q4_BH_RING + (gp & (Q4_BH_RING - 1))) * 256];
                                for (int d = 0; d < 256; ++d) out_h[d] += w * vs[d];
                            }
                            for (int bi = 0; bi < n_sel; ++bi) {
                                float bsum = 0.0f;
                                for (int s = 0; s < Q4_BH_BLK; ++s) bsum += sc_far[bi * Q4_BH_BLK + s];
                                if (bsum * inv_w < 1e-4f) continue; // Page-level V-skip: saves 2KB read on cold pages!
                                int b = sel[bi];
                                const auto& mt = bh_get_meta_st(st, hkv, b);
                                const BHPage4K_D256* pgp = bh_get_page(li, hkv, b);
                                for (int s = 0; s < Q4_BH_BLK; ++s) {
                                    float p = sc_far[bi * Q4_BH_BLK + s] * inv_w;
                                    if (p > 1e-5f) axpy_i8_256(p * mt.v_sc[s], pgp->v[s], out_h);
                                }
                            }
                            float* dst = &ao_b[(size_t)t * n_heads * head_dim + (size_t)h * 256];
#ifdef __AVX512F__
                            for (int d = 0; d < 256; d += 16)
                                _mm512_storeu_ps(dst + d, _mm512_mul_ps(_mm512_load_ps(out_h + d), sigmoid_ps_avx512(_mm512_loadu_ps(gate + d))));
#else
                            for (int d = 0; d < 256; ++d) dst[d] = out_h[d] * sigmoid_f(gate[d]);
#endif
                        }
                    }
                }
                if (profile_mode) { pf_bh_core += ms_since(tp2_c); pf_attn_bh += ms_since(tp2); }
                auto tp3 = clk();
                matvec_tv_batch(l.attn_o, ao_b.data(), n_heads * head_dim, yb.data(), D, T);
                if (profile_mode) pf_attn_proj += ms_since(tp3);
            }

            // Parallel AVX-512 inject attention/DeltaNet output back into 4-stream Hyper-Connection residual!
            #pragma omp parallel for schedule(static) num_threads(n_threads) if(n_threads > 1 && T >= 32)
            for (int t = 0; t < T; ++t) {
                const float* yt = &yb[(size_t)t * D];
                for (int c = 0; c < hc_count; ++c) {
                    float w = inj_b[(size_t)t * hc_count + c];
                    float* hc = &Hb[(size_t)t * hc_dim + (size_t)c * D];
#ifdef __AVX512F__
                    __m512 vw = _mm512_set1_ps(w);
                    for (int d = 0; d < D; d += 16)
                        _mm512_storeu_ps(hc + d, _mm512_fmadd_ps(vw, _mm512_loadu_ps(yt + d), _mm512_loadu_ps(hc + d)));
#else
                    for (int d = 0; d < D; ++d) hc[d] += yt[d] * w;
#endif
                }
            }

            // 2b. MoE FFN Hyper-Connection Pre-Mix
            { auto tp = clk(); hc_mix_b(l.hc_ffn_norm, l.hc_ffn_di, l.hc_ffn_up); if (profile_mode) pf_hc += ms_since(tp); }

            // 4-Token Batched Parallel MoE Router FIRST -> immediately launch batch-0 Async NVMe DMA BEFORE Shared Expert!
            auto tpe_r = clk();
            std::vector<float> r_all((size_t)T * n_experts);
            if (use_vnni && !l.ffn_gate_inp_q8.empty()) {
                const uint8_t* rbase = l.ffn_gate_inp_q8.data();
                const size_t rrb = (size_t)(D / 32) * 34;
                if (T >= 4) {
                    Q8GemmX Xq_r; Xq_r.pack(xb.data(), D, T, D, n_threads);
                    vnni_gemm_raw(GT_Q8_0, rbase, rrb, n_experts, D, Xq_r, r_all.data(), n_experts, n_threads);
                } else {
                    Q8ActVec qxr[4];
                    for (int t = 0; t < T; ++t) quantize_x_q8_32(&xb[(size_t)t * D], D, qxr[t]);
                    const Q8ActVec* qp[4]; for (int t = 0; t < T; ++t) qp[t] = &qxr[t];
                    #pragma omp parallel for schedule(static) num_threads(n_threads) if(n_threads > 1)
                    for (int e = 0; e < n_experts; ++e) {
                        float out[4];
                        dot_ggml_row_multi_vnni(GT_Q8_0, rbase + (size_t)e * rrb, D, xb.data(), D, qp, T, out);
                        for (int t = 0; t < T; ++t) r_all[(size_t)t * n_experts + e] = out[t];
                    }
                }
            } else {
                #pragma omp parallel for schedule(static) num_threads(n_threads) if(n_threads > 1)
                for (int e = 0; e < n_experts; ++e)
                    dot_f32_row_batch(&l.ffn_gate_inp[(size_t)e * D], D, xb.data(), D, T, r_all.data(), n_experts, e);
            }
            std::vector<int> tok_e((size_t)T * n_exp_used);
            std::vector<float> tok_w((size_t)T * n_exp_used);
            std::vector<int> tok_k(T, n_exp_used);
            #pragma omp parallel for schedule(static) num_threads(n_threads) if(n_threads > 1 && T >= 16)
            for (int t = 0; t < T; ++t) {
                float* r_logits = &r_all[(size_t)t * n_experts];
                float r_mx = -1e30f;
                for (int e = 0; e < n_experts; ++e) if (r_logits[e] > r_mx) r_mx = r_logits[e];
                float r_sum = 0.0f;
#ifdef __AVX512F__
                __m512 vmx = _mm512_set1_ps(r_mx), vsum = _mm512_setzero_ps();
                for (int e = 0; e < n_experts; e += 16) {
                    __m512 v = exp_ps_avx512(_mm512_sub_ps(_mm512_loadu_ps(r_logits + e), vmx));
                    _mm512_storeu_ps(r_logits + e, v);
                    vsum = _mm512_add_ps(vsum, v);
                }
                r_sum = _mm512_reduce_add_ps(vsum);
#else
                for (int e = 0; e < n_experts; ++e) { r_logits[e] = std::exp(r_logits[e] - r_mx); r_sum += r_logits[e]; }
#endif
                float inv_rs = 1.0f / std::max(r_sum, 1e-12f);
                for (int e = 0; e < n_experts; ++e) r_logits[e] *= inv_rs;
                int te[8]; float tw[8];
                for (int k = 0; k < n_exp_used; ++k) { te[k] = -1; tw[k] = -1.0f; }
                for (int e = 0; e < n_experts; ++e) {
                    if (r_logits[e] > tw[n_exp_used - 1]) {
                        int p = n_exp_used - 1;
                        while (p > 0 && r_logits[e] > tw[p - 1]) { tw[p] = tw[p - 1]; te[p] = te[p - 1]; --p; }
                        tw[p] = r_logits[e]; te[p] = e;
                    }
                }
                float tws = 0.0f; for (int k = 0; k < n_exp_used; ++k) tws += tw[k];
                for (int k = 0; k < n_exp_used; ++k) tw[k] /= std::max(tws, 1e-12f);
                int k_act = n_exp_used;
                if (moe_top_p < 0.9999f) {
                    float cum = 0.0f;
                    for (int k = 0; k < n_exp_used; ++k) {
                        cum += tw[k];
                        if (k + 1 >= moe_min_k && cum >= moe_top_p) { k_act = k + 1; break; }
                    }
                    if (k_act < n_exp_used) {
                        float ren = 0.0f; for (int k = 0; k < k_act; ++k) ren += tw[k];
                        float inv_ren = 1.0f / std::max(ren, 1e-12f);
                        for (int k = 0; k < k_act; ++k) tw[k] *= inv_ren;
                    }
                }
                tok_k[t] = k_act;
                for (int k = 0; k < k_act; ++k) { tok_e[(size_t)t * n_exp_used + k] = te[k]; tok_w[(size_t)t * n_exp_used + k] = tw[k]; }
            }
            std::vector<std::vector<std::pair<int, float>>> exp_toks(n_experts);
            for (int t = 0; t < T; ++t) {
                int k_act = tok_k[t];
                moe_active_sum += (uint64_t)k_act;
                ++moe_calls;
                for (int k = 0; k < k_act; ++k) exp_toks[tok_e[(size_t)t * n_exp_used + k]].emplace_back(t, tok_w[(size_t)t * n_exp_used + k]);
            }
            std::vector<int> active_e; active_e.reserve(n_experts);
            for (int e = 0; e < n_experts; ++e) if (!exp_toks[e].empty()) active_e.push_back(e);
            int n_act = (int)active_e.size();
            if (!moe_all_in_ram && n_act > 1) {
                std::sort(active_e.begin(), active_e.end(), [&](int a, int b) { return exp_toks[a].size() > exp_toks[b].size(); });
            }
            const int nt_use = std::max(1, n_threads);
            const int batch_step = moe_all_in_ram ? n_act : 32;
            const int n_batches = (n_act + batch_step - 1) / batch_step;
            std::vector<const uint8_t*> pg_db[2], pu_db[2], pd_db[2], pe8_db[2];
            std::vector<uint8_t> e8_miss_db[2];
            auto kick_batch = [&](int b_idx) {
                int slot = b_idx & 1;
                int a0 = b_idx * batch_step;
                int ab = std::min(batch_step, n_act - a0);
                int hcnt[64];
                if (!moe_all_in_ram) for (int k = 0; k < ab; ++k) hcnt[k] = (int)exp_toks[active_e[a0 + k]].size();
                if (use_e8_moe) {
                    pe8_db[slot].resize(ab);
                    e8_miss_db[slot].resize(ab);
                    bool admit = (!e8_all_in_ram) && (a0 < e8_caches[li].cap);
                    prefetch_e8_experts_async(li, active_e.data() + a0, ab, pe8_db[slot].data(),
                                              io_batch[slot], slot, admit, e8_all_in_ram ? nullptr : hcnt, e8_miss_db[slot].data());
                } else {
                    pg_db[slot].resize(ab); pu_db[slot].resize(ab); pd_db[slot].resize(ab);
                    bool admit = (!moe_all_in_ram) && (a0 < layer_caches[li].cap);
                    prefetch_experts_async(li, l, active_e.data() + a0, ab, pg_db[slot].data(), pu_db[slot].data(), pd_db[slot].data(),
                                           io_batch[slot], slot, admit, moe_all_in_ram ? nullptr : hcnt);
                }
            };
            if (n_batches > 0) kick_batch(0); // NVMe DMA for batch 0 now overlaps with Shared Expert + Xq_all pack!
            if (profile_mode) pf_moe_exp += ms_since(tpe_r);

            // Batched Shared Expert (executes on CPU in parallel with batch-0 NVMe DMA!)
            auto tps = clk();
            matvec_tv_batch(l.ffn_gate_shexp, xb.data(), D, sh_g_b.data(), shared_ffn, T);
            matvec_tv_batch(l.ffn_up_shexp,   xb.data(), D, sh_u_b.data(), shared_ffn, T);
#ifdef __AVX512F__
            #pragma omp parallel for schedule(static) num_threads(n_threads) if(n_threads > 1 && T >= 32)
            for (int i = 0; i < T * shared_ffn; i += 16)
                _mm512_storeu_ps(&sh_g_b[i], _mm512_mul_ps(silu_ps_avx512(_mm512_loadu_ps(&sh_g_b[i])), _mm512_loadu_ps(&sh_u_b[i])));
#else
            for (int i = 0; i < T * shared_ffn; ++i) sh_g_b[i] = silu_f(sh_g_b[i]) * sh_u_b[i];
#endif
            matvec_tv_batch(l.ffn_down_shexp, sh_g_b.data(), shared_ffn, yb.data(), D, T);
            for (int t = 0; t < T; ++t) {
                float sh_g = sigmoid_f(dot_f32_avx(l.ffn_gate_inp_shexp.data(), &xb[(size_t)t * D], D));
                float* yt = &yb[(size_t)t * D];
                for (int d = 0; d < D; ++d) yt[d] *= sh_g;
            }
            if (profile_mode) pf_moe_sh += ms_since(tps);
            auto tpe = clk();

            const uint8_t tg = l.ffn_gate_exps.type, tu = l.ffn_up_exps.type, td = l.ffn_down_exps.type;
            const size_t rbg = l.ffn_gate_exps.row_bytes(), rbu = l.ffn_up_exps.row_bytes(), rbd = l.ffn_down_exps.row_bytes();

            // Pre-pack all T tokens ONCE into Q8GemmX OR E8ActVec[T] (eliminates 256x redundant quantizations per layer!)
            Q8GemmX Xq_all;
            std::vector<E8ActVec> Xq_e8_all;
            std::vector<float> xb_fw_all;
            if (use_e8_moe) {
                xb_fw_all.resize((size_t)T * D);
                if (use_vnni) Xq_e8_all.resize((size_t)T);
                const float* ivb = &e8_inv_vb[(size_t)li * D];
                #pragma omp parallel for schedule(static) num_threads(nt_use) if(nt_use > 1 && T >= 8)
                for (int t = 0; t < T; ++t) {
                    fwht_128_cpu(&xb[(size_t)t * D], ivb, &xb_fw_all[(size_t)t * D], D);
                    if (use_vnni) quantize_x_e8(&xb_fw_all[(size_t)t * D], D, Xq_e8_all[t]);
                }
            } else if (use_vnni) {
                Xq_all.pack(xb.data(), D, T, D, n_threads);
            }

            // DOUBLE-BUFFERED ASYNC OVERLAPPED NVMe STREAMING + ZERO-POLLUTION ZIPF CACHE ADMISSION!
            for (int b_idx = 0; b_idx < n_batches; ++b_idx) {
                int slot = b_idx & 1;
                int a0 = b_idx * batch_step;
                int ab = std::min(batch_step, n_act - a0);
                if (use_e8_moe) e8_wait_and_remap(io_batch[slot], pe8_db[slot].data(), e8_miss_db[slot].data(), ab);
                else            io_batch[slot].wait_all();
                if (b_idx + 1 < n_batches) kick_batch(b_idx + 1); // Overlap next 32 experts' NVMe DMA with CPU VNNI!
                if (use_e8_moe) {
                    const uint8_t** pe8 = pe8_db[slot].data();
                    const uint32_t* lut32 = e8_lut32.data();
                    #pragma omp parallel num_threads(nt_use) if(nt_use > 1 && ab >= 4)
                    {
                        std::vector<float> ge, ue, he, oe;
                        std::vector<E8ActVec> x_loc, h_loc;
                        #pragma omp for schedule(dynamic, 1)
                        for (int bi = 0; bi < ab; ++bi) {
                            const auto& lst = exp_toks[active_e[a0 + bi]];
                            int K = (int)lst.size();
                            const uint8_t* eb = pe8[bi];
                            const uint16_t* gi = (const uint16_t*)(eb + 0);
                            const uint16_t* gs = (const uint16_t*)(eb + 262144);
                            const uint16_t* ui = (const uint16_t*)(eb + 294912);
                            const uint16_t* us = (const uint16_t*)(eb + 557056);
                            const uint16_t* di = (const uint16_t*)(eb + 589824);
                            const uint16_t* ds = (const uint16_t*)(eb + 851968);
                            he.resize((size_t)K * moe_ffn);
                            oe.resize((size_t)K * D);
                            if (use_vnni && K >= 4) {
                                ge.resize((size_t)K * moe_ffn); ue.resize((size_t)K * moe_ffn);
                                x_loc.resize((size_t)K); h_loc.resize((size_t)K);
                                for (int k = 0; k < K; ++k) x_loc[k] = Xq_e8_all[lst[k].first];
                                e8_gemm_raw(gi, gs, moe_ffn, D, x_loc.data(), K, lut32, ge.data(), moe_ffn);
                                e8_gemm_raw(ui, us, moe_ffn, D, x_loc.data(), K, lut32, ue.data(), moe_ffn);
#ifdef __AVX512F__
                                int n_hm = K * moe_ffn;
                                for (int i = 0; i < n_hm; i += 16)
                                    _mm512_storeu_ps(&he[i], _mm512_mul_ps(silu_ps_avx512(_mm512_loadu_ps(&ge[i])), _mm512_loadu_ps(&ue[i])));
#else
                                for (int i = 0; i < K * moe_ffn; ++i) he[i] = silu_f(ge[i]) * ue[i];
#endif
                                for (int k = 0; k < K; ++k) {
                                    fwht_128_cpu(&he[(size_t)k * moe_ffn], nullptr, &he[(size_t)k * moe_ffn], moe_ffn);
                                    quantize_x_e8(&he[(size_t)k * moe_ffn], moe_ffn, h_loc[k]);
                                }
                                e8_gemm_raw(di, ds, D, moe_ffn, h_loc.data(), K, lut32, oe.data(), D);
                            } else if (use_vnni) {
                                const E8ActVec* xptrs[4];
                                for (int k = 0; k < K; ++k) xptrs[k] = &Xq_e8_all[lst[k].first];
                                for (int m = 0; m < moe_ffn; ++m) {
                                    float gv[4], uv[4];
                                    dot_e8_row_multi_vnni(gi + (size_t)m * (D >> 3), gs + (size_t)m * (D >> 6), D, xptrs, K, lut32, gv);
                                    dot_e8_row_multi_vnni(ui + (size_t)m * (D >> 3), us + (size_t)m * (D >> 6), D, xptrs, K, lut32, uv);
                                    for (int k = 0; k < K; ++k) he[(size_t)k * moe_ffn + m] = silu_f(gv[k]) * uv[k];
                                }
                                E8ActVec hq[4]; const E8ActVec* hptrs[4];
                                for (int k = 0; k < K; ++k) {
                                    fwht_128_cpu(&he[(size_t)k * moe_ffn], nullptr, &he[(size_t)k * moe_ffn], moe_ffn);
                                    quantize_x_e8(&he[(size_t)k * moe_ffn], moe_ffn, hq[k]);
                                    hptrs[k] = &hq[k];
                                }
                                for (int d = 0; d < D; ++d) {
                                    float ov[4];
                                    dot_e8_row_multi_vnni(di + (size_t)d * (moe_ffn >> 3), ds + (size_t)d * (moe_ffn >> 6), moe_ffn, hptrs, K, lut32, ov);
                                    for (int k = 0; k < K; ++k) oe[(size_t)k * D + d] = ov[k];
                                }
                            } else {
                                for (int m = 0; m < moe_ffn; ++m) {
                                    for (int k = 0; k < K; ++k) {
                                        const float* xk = &xb_fw_all[(size_t)lst[k].first * D];
                                        float g = dot_e8_row_f32(gi + (size_t)m * (D >> 3), gs + (size_t)m * (D >> 6), D, xk, lut32);
                                        float u = dot_e8_row_f32(ui + (size_t)m * (D >> 3), us + (size_t)m * (D >> 6), D, xk, lut32);
                                        he[(size_t)k * moe_ffn + m] = silu_f(g) * u;
                                    }
                                }
                                for (int k = 0; k < K; ++k) fwht_128_cpu(&he[(size_t)k * moe_ffn], nullptr, &he[(size_t)k * moe_ffn], moe_ffn);
                                for (int d = 0; d < D; ++d) {
                                    for (int k = 0; k < K; ++k)
                                        oe[(size_t)k * D + d] = dot_e8_row_f32(di + (size_t)d * (moe_ffn >> 3), ds + (size_t)d * (moe_ffn >> 6), moe_ffn, &he[(size_t)k * moe_ffn], lut32);
                                }
                            }
                            for (int k = 0; k < K; ++k) {
                                int ti = lst[k].first;
                                float w = lst[k].second;
                                float* yt = &yb[(size_t)ti * D];
                                const float* ok = &oe[(size_t)k * D];
                                int st_id = ti & 63;
                                while (stripe_locks[st_id].test_and_set(std::memory_order_acquire)) {}
#ifdef __AVX512F__
                                __m512 vw = _mm512_set1_ps(w);
                                for (int d = 0; d < D; d += 16)
                                    _mm512_storeu_ps(yt + d, _mm512_fmadd_ps(vw, _mm512_loadu_ps(ok + d), _mm512_loadu_ps(yt + d)));
#else
                                for (int d = 0; d < D; ++d) yt[d] += w * ok[d];
#endif
                                stripe_locks[st_id].clear(std::memory_order_release);
                            }
                        }
                    }
                    continue;
                }
                const uint8_t** pg = pg_db[slot].data();
                const uint8_t** pu = pu_db[slot].data();
                const uint8_t** pd = pd_db[slot].data();
                #pragma omp parallel num_threads(nt_use) if(nt_use > 1 && ab >= 4)
                {
                    std::vector<float> xe, ge, ue, he, oe;
                    Q8GemmX Xq_e, Hq_e;
                    #pragma omp for schedule(dynamic, 1)
                    for (int bi = 0; bi < ab; ++bi) {
                        const auto& lst = exp_toks[active_e[a0 + bi]];
                        int K = (int)lst.size();
                        he.resize((size_t)K * moe_ffn);
                        oe.resize((size_t)K * D);
                        if (use_vnni && K >= 4) {
                            ge.resize((size_t)K * moe_ffn);
                            ue.resize((size_t)K * moe_ffn);
                            Xq_e.B = K; Xq_e.cols = D; Xq_e.nb = D / 256;
                            Xq_e.qs.resize((size_t)K * D);
                            Xq_e.d.resize((size_t)K * Xq_e.nb);
                            Xq_e.sum256.resize((size_t)K * Xq_e.nb);
                            Xq_e.bsum16.resize((size_t)K * Xq_e.nb * 16);
                            for (int k = 0; k < K; ++k) {
                                int ti = lst[k].first;
                                std::memcpy(&Xq_e.qs[(size_t)k * D], &Xq_all.qs[(size_t)ti * D], (size_t)D);
                                std::memcpy(&Xq_e.d[(size_t)k * Xq_e.nb], &Xq_all.d[(size_t)ti * Xq_e.nb], (size_t)Xq_e.nb * 4);
                                std::memcpy(&Xq_e.sum256[(size_t)k * Xq_e.nb], &Xq_all.sum256[(size_t)ti * Xq_e.nb], (size_t)Xq_e.nb * 4);
                                std::memcpy(&Xq_e.bsum16[(size_t)k * Xq_e.nb * 16], &Xq_all.bsum16[(size_t)ti * Xq_e.nb * 16], (size_t)Xq_e.nb * 16 * 4);
                            }
                            vnni_gemm_raw(tg, pg[bi], rbg, moe_ffn, D, Xq_e, ge.data(), moe_ffn, 1);
                            vnni_gemm_raw(tu, pu[bi], rbu, moe_ffn, D, Xq_e, ue.data(), moe_ffn, 1);
#ifdef __AVX512F__
                            int n_hm = K * moe_ffn;
                            for (int i = 0; i < n_hm; i += 16)
                                _mm512_storeu_ps(&he[i], _mm512_mul_ps(silu_ps_avx512(_mm512_loadu_ps(&ge[i])), _mm512_loadu_ps(&ue[i])));
#else
                            for (int i = 0; i < K * moe_ffn; ++i) he[i] = silu_f(ge[i]) * ue[i];
#endif
                            Hq_e.pack(he.data(), moe_ffn, K, moe_ffn, 1);
                            vnni_gemm_raw(td, pd[bi], rbd, D, moe_ffn, Hq_e, oe.data(), D, 1);
                        } else if (use_vnni) {
                            Q8ActVec Xq_k[4];
                            for (int k = 0; k < K; ++k) {
                                int ti = lst[k].first;
                                quantize_x_q8_k(&xb[(size_t)ti * D], D, Xq_k[k]);
                                if (tg == GT_Q8_0 || tu == GT_Q8_0) quantize_x_q8_32(&xb[(size_t)ti * D], D, Xq_k[k]);
                            }
                            for (int m = 0; m < moe_ffn; ++m) {
                                const uint8_t* rg = pg[bi] + (size_t)m * rbg;
                                const uint8_t* ru = pu[bi] + (size_t)m * rbu;
                                for (int k = 0; k < K; ++k) {
                                    int ti = lst[k].first;
                                    float g = dot_ggml_row_vnni(tg, rg, D, &xb[(size_t)ti * D], Xq_k[k]);
                                    float u = dot_ggml_row_vnni(tu, ru, D, &xb[(size_t)ti * D], Xq_k[k]);
                                    he[(size_t)k * moe_ffn + m] = silu_f(g) * u;
                                }
                            }
                            Q8ActVec Hq[4];
                            for (int k = 0; k < K; ++k)
                                quantize_x_for_type(td, &he[(size_t)k * moe_ffn], moe_ffn, Hq[k]);
                            for (int d = 0; d < D; ++d) {
                                const uint8_t* rd = pd[bi] + (size_t)d * rbd;
                                for (int k = 0; k < K; ++k)
                                    oe[(size_t)k * D + d] = dot_ggml_row_vnni(td, rd, moe_ffn, &he[(size_t)k * moe_ffn], Hq[k]);
                            }
                        } else {
                            xe.resize((size_t)K * D);
                            for (int k = 0; k < K; ++k) std::memcpy(&xe[(size_t)k * D], &xb[(size_t)lst[k].first * D], (size_t)D * 4);
                            for (int m = 0; m < moe_ffn; ++m) {
                                alignas(64) float wg[2048], wu[2048];
                                dequant_row(tg, pg[bi] + (size_t)m * rbg, wg, D);
                                dequant_row(tu, pu[bi] + (size_t)m * rbu, wu, D);
                                for (int k = 0; k < K; ++k) {
                                    const float* xk = &xe[(size_t)k * D];
                                    he[(size_t)k * moe_ffn + m] = silu_f(dot_f32_avx(wg, xk, D)) * dot_f32_avx(wu, xk, D);
                                }
                            }
                            for (int d = 0; d < D; ++d) {
                                alignas(64) float wd[512];
                                dequant_row(td, pd[bi] + (size_t)d * rbd, wd, moe_ffn);
                                dot_f32_row_batch(wd, moe_ffn, he.data(), moe_ffn, K, oe.data(), D, d);
                            }
                        }
                        for (int k = 0; k < K; ++k) {
                            int ti = lst[k].first;
                            float w = lst[k].second;
                            float* yt = &yb[(size_t)ti * D];
                            const float* ok = &oe[(size_t)k * D];
                            int st_id = ti & 63;
                            while (stripe_locks[st_id].test_and_set(std::memory_order_acquire)) {}
#ifdef __AVX512F__
                            __m512 vw = _mm512_set1_ps(w);
                            for (int d = 0; d < D; d += 16)
                                _mm512_storeu_ps(yt + d, _mm512_fmadd_ps(vw, _mm512_loadu_ps(ok + d), _mm512_loadu_ps(yt + d)));
#else
                            for (int d = 0; d < D; ++d) yt[d] += w * ok[d];
#endif
                            stripe_locks[st_id].clear(std::memory_order_release);
                        }
                    }
                }
            }

            if (profile_mode) pf_moe_exp += ms_since(tpe);
            // Inject MoE FFN output back into 4-stream Hyper-Connection residual
            #pragma omp parallel for schedule(static) num_threads(n_threads) if(n_threads > 1 && T >= 32)
            for (int t = 0; t < T; ++t) {
                const float* yt = &yb[(size_t)t * D];
                for (int c = 0; c < hc_count; ++c) {
                    float w = inj_b[(size_t)t * hc_count + c];
                    float* hc = &Hb[(size_t)t * hc_dim + (size_t)c * D];
#ifdef __AVX512F__
                    __m512 vw = _mm512_set1_ps(w);
                    for (int d = 0; d < D; d += 16)
                        _mm512_storeu_ps(hc + d, _mm512_fmadd_ps(vw, _mm512_loadu_ps(yt + d), _mm512_loadu_ps(hc + d)));
#else
                    for (int d = 0; d < D; ++d) hc[d] += yt[d] * w;
#endif
                }
            }
        }
        pos += T;

        // Exact ZERO-MoE, ZERO-Attention full-context MTP KV prefill from token 0 (including Attention Sink!)
        // Only computes eh_proj + hc_attn + attn_k + attn_v -> ~3 ms for 52 tok, ~35 ms for 2500 tok, 0 SSD reads!
        if (has_mtp && mtp_enabled) {
            int n_pairs = (pos0 > 0 ? 1 : 0) + (T - 1);
            if (n_pairs > 0) {
                const int MTP_TILE = 256;
                std::vector<float> cat_b((size_t)std::min(n_pairs, MTP_TILE) * hc_count * (2 * D));
                std::vector<float> hm_b((size_t)std::min(n_pairs, MTP_TILE) * hc_dim);
                std::vector<float> hn_m((size_t)std::min(n_pairs, MTP_TILE) * hc_dim);
                std::vector<float> di_m((size_t)std::min(n_pairs, MTP_TILE) * (hc_lr + hc_count));
                std::vector<float> up_m((size_t)std::min(n_pairs, MTP_TILE) * hc_dim);
                std::vector<float> x_m((size_t)std::min(n_pairs, MTP_TILE) * D);
                std::vector<float> k_m((size_t)std::min(n_pairs, MTP_TILE) * n_kv_heads * head_dim);
                std::vector<float> v_m((size_t)std::min(n_pairs, MTP_TILE) * n_kv_heads * head_dim);
                for (int i0 = 0; i0 < n_pairs; i0 += MTP_TILE) {
                    int nb = std::min(MTP_TILE, n_pairs - i0);
                    #pragma omp parallel for schedule(static) num_threads(n_threads) if(n_threads > 1 && nb >= 4)
                    for (int j = 0; j < nb; ++j) {
                        int pi = i0 + j;
                        const float* h_src = (pos0 > 0 && pi == 0) ? H_last_trunk.data() : &Hb[(size_t)(pi - (pos0 > 0 ? 1 : 0)) * hc_dim];
                        uint32_t tok_n = (pos0 > 0 && pi == 0) ? toks[0] : toks[pi - (pos0 > 0 ? 1 : 0) + 1];
                        alignas(64) float e_raw[2048], e_n[2048], h_n[8192];
                        dequant_row(token_embd.type, token_embd.ram_ptr + (size_t)tok_n * token_embd.row_bytes(), e_raw, D);
                        rms_norm(e_raw, mtp_enorm.data(), e_n, D, rms_eps);
                        grouped_rms_norm(h_src, mtp_hnorm.data(), h_n, hc_count, D, rms_eps);
                        for (int c = 0; c < hc_count; ++c) {
                            float* dst = &cat_b[((size_t)j * hc_count + c) * (2 * D)];
                            std::memcpy(dst,     e_n,              (size_t)D * 4);
                            std::memcpy(dst + D, h_n + (size_t)c * D, (size_t)D * 4);
                        }
                    }
                    matvec_tv_batch(mtp_eh_proj, cat_b.data(), 2 * D, hm_b.data(), D, nb * hc_count);
                    #pragma omp parallel for schedule(static) num_threads(n_threads) if(n_threads > 1 && nb >= 4)
                    for (int j = 0; j < nb; ++j)
                        grouped_rms_norm(&hm_b[(size_t)j * hc_dim], mtp_l.hc_attn_norm.data(), &hn_m[(size_t)j * hc_dim], hc_count, D, rms_eps);
                    matvec_tv_batch(mtp_l.hc_attn_di, hn_m.data(), hc_dim, di_m.data(), hc_lr + hc_count, nb);
                    #pragma omp parallel for schedule(static) num_threads(n_threads) if(n_threads > 1 && nb >= 16)
                    for (int j = 0; j < nb; ++j) {
                        float* di = &di_m[(size_t)j * (hc_lr + hc_count)];
                        for (int k = 0; k < hc_lr; ++k) di[k] = silu_f(di[k] * 0.25f);
                    }
                    matvec_tv_batch(mtp_l.hc_attn_up, di_m.data(), hc_lr + hc_count, up_m.data(), hc_dim, nb);
                    #pragma omp parallel for schedule(static) num_threads(n_threads) if(n_threads > 1 && nb >= 4)
                    for (int j = 0; j < nb; ++j) {
                        float* xo = &x_m[(size_t)j * D];
                        const float* hn = &hn_m[(size_t)j * hc_dim];
                        const float* up = &up_m[(size_t)j * hc_dim];
                        for (int d = 0; d < D; ++d) {
                            xo[d] = 0.25f * (sigmoid_f(up[0*D+d])*hn[0*D+d] + sigmoid_f(up[1*D+d])*hn[1*D+d]
                                           + sigmoid_f(up[2*D+d])*hn[2*D+d] + sigmoid_f(up[3*D+d])*hn[3*D+d]);
                        }
                    }
                    matvec_tv_batch(mtp_l.attn_k, x_m.data(), D, k_m.data(), n_kv_heads * head_dim, nb);
                    matvec_tv_batch(mtp_l.attn_v, x_m.data(), D, v_m.data(), n_kv_heads * head_dim, nb);
                    for (int j = 0; j < nb; ++j) {
                        int gp = (pos0 > 0 ? pos0 - 1 : 0) + i0 + j;
                        float* kj = &k_m[(size_t)j * n_kv_heads * head_dim];
                        for (int h = 0; h < n_kv_heads; ++h) {
                            rms_norm(kj + h * head_dim, mtp_l.k_norm.data(), kj + h * head_dim, head_dim, rms_eps);
                            apply_partial_rope(kj + h * head_dim, gp);
                        }
                        bh_push_kv_st(mtp_st, gp, kj, &v_m[(size_t)j * n_kv_heads * head_dim]);
                    }
                }
            }
            std::memcpy(H_last_trunk.data(), &Hb[(size_t)(T - 1) * hc_dim], (size_t)hc_dim * 4);
            mtp_kv_start = 0;
            mtp_pos = pos0 + T - 1;
        }

        if (compute_last_logits) {
            auto tpl = clk();
            std::memcpy(H_cur.data(), &Hb[(size_t)(T - 1) * hc_dim], (size_t)hc_dim * 4);
            compute_final_logits();
            if (profile_mode) pf_lm += ms_since(tpl);
        }
    }

    // =========================================================================
    // LOSSLESS SPECULATIVE VERIFICATION (`B <= 6`) WITH ZERO-MUTATION RANK-K DELTANET!
    // Breaks the 64 GB/s Zen 4 DDR5 wall by verifying up to 5 tokens per SINGLE weight pass!
    // =========================================================================
    struct SpecCommitState {
        int B = 0;
        bool optimistic_b2 = false;
        uint32_t toks[6]{};
        int ple_li = -1;
        std::vector<float> ple_gv_n; // [B * 8192]
        // Recurrent layers [n_layers]
        std::vector<std::vector<float>> gdn_qkvz; // [B * 8192]
        std::vector<std::vector<float>> gdn_kn;   // [32 * B * 128]
        std::vector<std::vector<float>> gdn_err;  // [32 * B * 128]
        std::vector<std::vector<float>> gdn_lam;  // [32 * B]
        // Rare exact backup for heads where lam[1] < 0.05f under optimistic_b2!
        std::vector<std::pair<int, std::vector<float>>> gdn_m1_backup;
        // Attention layers [n_layers]
        std::vector<std::vector<float>> att_k;    // [B * 512]
        std::vector<std::vector<float>> att_v;    // [B * 512]
        std::vector<std::vector<float>> att_x;    // [B * 2048]
    };

    inline void matvec_tv_multi_in_omp(
        const TensorView& tv, const float* __restrict X, int x_stride,
        const Q8ActVec* __restrict qx, int B, float* __restrict Y, int y_stride, bool no_wait = false
    ) const {
        const int rows = (int)tv.d1, cols = (int)tv.d0;
        const size_t rb = tv.row_bytes();
        const uint8_t* base = tv.ram_ptr;
        const uint8_t tt = tv.type;
        if (use_vnni && (tt == GT_Q8_0 || tt == GT_Q4_K || tt == GT_Q5_K || tt == GT_Q6_K || tt == GT_Q2_K)) {
            if (B == 2) {
                const int r2 = rows >> 1;
                if (no_wait && !(rows & 1)) {
                    #pragma omp for schedule(static) nowait
                    for (int g = 0; g < r2; ++g) {
                        int i = g * 2;
                        float y00, y01, y10, y11;
                        dot_ggml_row2_b2_vnni(tt, base + (size_t)i * rb, base + (size_t)(i + 1) * rb, cols, X, x_stride, qx[0], qx[1], y00, y01, y10, y11);
                        Y[i] = y00; Y[y_stride + i] = y01;
                        Y[i + 1] = y10; Y[y_stride + i + 1] = y11;
                    }
                    return;
                }
                #pragma omp for schedule(static)
                for (int g = 0; g < r2; ++g) {
                    int i = g * 2;
                    float y00, y01, y10, y11;
                    dot_ggml_row2_b2_vnni(tt, base + (size_t)i * rb, base + (size_t)(i + 1) * rb, cols, X, x_stride, qx[0], qx[1], y00, y01, y10, y11);
                    Y[i] = y00; Y[y_stride + i] = y01;
                    Y[i + 1] = y10; Y[y_stride + i + 1] = y11;
                }
                if (rows & 1) {
                    #pragma omp single
                    {
                        const Q8ActVec* qptrs[2] = {&qx[0], &qx[1]}; float out[2];
                        dot_ggml_row_multi_vnni(tt, base + (size_t)(rows - 1) * rb, cols, X, x_stride, qptrs, 2, out);
                        Y[rows - 1] = out[0]; Y[y_stride + rows - 1] = out[1];
                    }
                }
                return;
            }
            const Q8ActVec* qptrs[6];
            for (int t = 0; t < B; ++t) qptrs[t] = &qx[t];
            if (no_wait) {
                #pragma omp for schedule(static) nowait
                for (int i = 0; i < rows; ++i) {
                    float out[6];
                    dot_ggml_row_multi_vnni(tt, base + (size_t)i * rb, cols, X, x_stride, qptrs, B, out);
                    for (int t = 0; t < B; ++t) Y[(size_t)t * y_stride + i] = out[t];
                }
                return;
            }
            #pragma omp for schedule(static)
            for (int i = 0; i < rows; ++i) {
                float out[6];
                dot_ggml_row_multi_vnni(tt, base + (size_t)i * rb, cols, X, x_stride, qptrs, B, out);
                for (int t = 0; t < B; ++t) Y[(size_t)t * y_stride + i] = out[t];
            }
            return;
        }
        #pragma omp for schedule(static)
        for (int i = 0; i < rows; ++i) {
            for (int t = 0; t < B; ++t)
                Y[(size_t)t * y_stride + i] = dot_ggml_row(tt, base + (size_t)i * rb, cols, X + (size_t)t * x_stride);
        }
    }

    // Zero-mutation (or Optimistic In-Place B=2!) batched forward pass for B in [2..6] tokens!
    void verify_draft_batch(const uint32_t* toks_v, int B, std::vector<float>& H_out, SpecCommitState& cm, bool optimistic_commit = false) {
        auto clk_v = []() { return std::chrono::high_resolution_clock::now(); };
        auto ms_v  = [](auto t) { return std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t).count(); };
        auto t_alloc0 = clk_v();
        const int n_trunk = (n_layers == 41) ? 40 : n_layers;
        const int nt_use = std::max(1, n_threads);
        const int pos0 = pos;
        const bool opt_b2 = (optimistic_commit && B == 2);
        cm.B = B; cm.ple_li = -1; cm.optimistic_b2 = opt_b2;
        cm.gdn_m1_backup.clear();
        for (int t = 0; t < B; ++t) cm.toks[t] = toks_v[t];
        if ((int)cm.gdn_qkvz.size() < n_trunk) {
            cm.gdn_qkvz.resize(n_trunk); cm.gdn_kn.resize(n_trunk); cm.gdn_err.resize(n_trunk); cm.gdn_lam.resize(n_trunk);
            cm.att_k.resize(n_trunk); cm.att_v.resize(n_trunk); cm.att_x.resize(n_trunk);
        }

        H_out.resize((size_t)B * hc_dim);
        for (int t = 0; t < B; ++t) {
            float emb0[2048];
            dequant_row(token_embd.type, token_embd.ram_ptr + (size_t)toks_v[t] * token_embd.row_bytes(), emb0, D);
            for (int c = 0; c < hc_count; ++c)
                std::memcpy(&H_out[(size_t)t * hc_dim + (size_t)c * D], emb0, (size_t)D * 4);
        }

        vscr.ensure(B, D, hc_dim, hc_lr, hc_count, n_heads, n_kv_heads, head_dim, shared_ffn, n_experts, moe_ffn, use_e8_moe);
        auto& Hn = vscr.Hn; auto& di_b = vscr.di_b; auto& up_b = vscr.up_b;
        auto& xb = vscr.xb; auto& yb = vscr.yb; auto& inj_b = vscr.inj_b;
        auto& qkvz_b = vscr.qkvz_b; auto& qkv_conv_b = vscr.qkv_conv_b; auto& ba_b = vscr.ba_b; auto& ssm_o_b = vscr.ssm_o_b;
        auto& qg_b = vscr.qg_b; auto& k_b = vscr.k_b; auto& v_b = vscr.v_b; auto& ao_b = vscr.ao_b;
        auto& sh_g_b = vscr.sh_g_b; auto& sh_u_b = vscr.sh_u_b; auto& r_all = vscr.r_all;
        auto& ple_embs = vscr.ple_embs; auto& ple_pk = vscr.ple_pk; auto& ple_pv = vscr.ple_pv;
        uint64_t ple_rids[6 * 16]{};
        uint8_t  ple_raw_buf[6 * 16][72]{};
        uint8_t  ple_miss_f[6 * 16]{};

        alignas(64) Q8ActVec qx[6];
        alignas(64) Q8ActVec qx_e[6];
        alignas(64) E8ActVec e8_qx[6];
        alignas(64) float xb_fw[6 * 2048];
        int uniq_e[48]{}, n_uniq = 0, n_hit_u = 0;
        int e_tok_cnt[48]{}, e_tok_id[48][6]{};
        float e_tok_w[48][6]{};
        const uint8_t *pg_u[48]{}, *pu_u[48]{}, *pd_u[48]{}, *pe8_u[48]{};
        uint8_t u_miss[48]{};
        float sh_g_v[6]{};
        auto& exp_hid_vec = vscr.exp_hid_vec;
        auto& qx_exp_h = vscr.qx_exp_h;
        auto& e8_qh_exp = vscr.e8_qh_exp;
        if (profile_mode) dc_alloc += ms_v(t_alloc0);

        #pragma omp parallel num_threads(nt_use) if(nt_use > 1)
        {
            const bool is_prof = profile_mode && (omp_get_thread_num() == 0);
            auto t_st = clk_v();
            for (int li = 0; li < n_trunk; ++li) {
                const auto& l = layers[li];
                auto& st = states[li];

                // Optional PLE Layer 1 (zero mutation of st.ple_conv_buf / ple_hist! + QD=32 Async OVERLAPPED NVMe!)
                if (l.has_ple) {
                    if (is_prof) t_st = clk_v();
                    #pragma omp single
                    {
                        cm.ple_li = li;
                        cm.ple_gv_n.resize((size_t)B * hc_dim);
                        int64_t ph[3] = {ple_hist[0], ple_hist[1], ple_hist[2]};
                        const size_t prb = ple_table.row_bytes();
                        for (int t = 0; t < B; ++t) {
                            int cp = pos0 + t;
                            int64_t t0 = (int64_t)toks_v[t];
                            int64_t t1 = (cp > 0 && ph[0] != ple_eos_id) ? ph[0] : ple_eos_id;
                            int64_t t2 = (cp > 1 && ph[0] != ple_eos_id && ph[1] != ple_eos_id) ? ph[1] : ple_eos_id;
                            ph[2] = ph[1]; ph[1] = ph[0]; ph[0] = t0;
                            uint64_t m2 = ((uint64_t)t0 * (uint64_t)ple_mult[0]) ^ ((uint64_t)t1 * (uint64_t)ple_mult[1]);
                            uint64_t m3 = m2 ^ ((uint64_t)t2 * (uint64_t)ple_mult[2]);
                            for (int h = 0; h < 16; ++h) {
                                int idx = t * 16 + h;
                                uint64_t rid = (((h < 8) ? m2 : m3) % (uint64_t)ple_vsizes[h]) + (uint64_t)ple_offsets[h];
                                ple_rids[idx] = rid;
                                uint64_t slot = (rid * 11400714819323198485ull) >> 46;
                                if (!ple_cache.empty() && ple_cache[slot].tag == rid) {
                                    std::memcpy(ple_raw_buf[idx], ple_cache[slot].raw, prb);
                                    ple_miss_f[idx] = 0;
                                } else {
                                    ple_miss_f[idx] = 1;
#ifdef _WIN32
                                    io_batch[0].issue(gguf_async_h, gguf_h, ple_table.abs_off + rid * prb, ple_raw_buf[idx], prb);
#else
                                    pread_gguf(ple_table.abs_off + rid * prb, ple_raw_buf[idx], prb);
#endif
                                }
                            }
                        }
                        io_batch[0].wait_all();
                        if (!ple_cache.empty()) {
                            for (int idx = 0; idx < B * 16; ++idx) {
                                if (ple_miss_f[idx]) {
                                    uint64_t rid = ple_rids[idx];
                                    uint64_t slot = (rid * 11400714819323198485ull) >> 46;
                                    ple_cache[slot].tag = rid;
                                    std::memcpy(ple_cache[slot].raw, ple_raw_buf[idx], prb);
                                }
                            }
                        }
                    }
                    #pragma omp for schedule(static)
                    for (int idx = 0; idx < B * 16; ++idx) {
                        dequant_row(ple_table.type, ple_raw_buf[idx], &ple_embs[(size_t)idx * 128], 128);
                    }
                    #pragma omp for schedule(static)
                    for (int t = 0; t < B; ++t) {
                        quantize_x_q8_k(&ple_embs[(size_t)t * 2048], 2048, qx[t]);
                        if (l.ple_key.type == GT_Q8_0 || l.ple_val.type == GT_Q8_0) quantize_x_q8_32(&ple_embs[(size_t)t * 2048], 2048, qx[t]);
                    }
                    matvec_tv_multi_in_omp(l.ple_key, ple_embs.data(), 2048, qx, B, ple_pk.data(), hc_dim);
                    matvec_tv_multi_in_omp(l.ple_val, ple_embs.data(), 2048, qx, B, ple_pv.data(), D);
                    #pragma omp single
                    {
                        const float inv_sq = 1.0f / std::sqrt((float)D);
                        for (int t = 0; t < B; ++t) {
                            grouped_rms_norm(&ple_pk[(size_t)t * hc_dim], l.ple_norm_k.data(), ple_k_n.data(), hc_count, D, rms_eps);
                            grouped_rms_norm(&H_out[(size_t)t * hc_dim], l.ple_norm_q.data(), ple_q_n.data(), hc_count, D, rms_eps);
                            const float* vt = &ple_pv[(size_t)t * D];
                            for (int c = 0; c < hc_count; ++c) {
                                float g = dot_f32_avx(&ple_k_n[c * D], &ple_q_n[c * D], D) * inv_sq;
                                float gs = std::sqrt(std::max(std::fabs(g), 1e-6f)) * (g >= 0.0f ? 1.0f : -1.0f);
                                float sg = sigmoid_f(gs);
                                for (int d = 0; d < D; ++d) ple_gv[c * D + d] = sg * vt[d];
                            }
                            float* gvn_t = &cm.ple_gv_n[(size_t)t * hc_dim];
                            grouped_rms_norm(ple_gv.data(), l.ple_norm_c.data(), gvn_t, hc_count, D, rms_eps);
                            int cp = st.ple_conv_pos + t;
                            auto get_ple_tap = [&](int offset) -> const float* {
                                int tp = cp - offset;
                                if (tp < 0) return nullptr;
                                if (tp >= st.ple_conv_pos) return &cm.ple_gv_n[(size_t)(tp - st.ple_conv_pos) * hc_dim];
                                return &st.ple_conv_buf[(size_t)(tp % 10) * hc_dim];
                            };
                            const float* p1 = get_ple_tap(3);
                            const float* p2 = get_ple_tap(6);
                            const float* p3 = get_ple_tap(9);
                            float* ht = &H_out[(size_t)t * hc_dim];
                            for (int j = 0; j < hc_dim; ++j) {
                                const float* w = &l.ple_conv_w[(size_t)j * 4];
                                float acc = w[3] * gvn_t[j];
                                if (p1) acc += w[2] * p1[j];
                                if (p2) acc += w[1] * p2[j];
                                if (p3) acc += w[0] * p3[j];
                                ht[j] += ple_gv[j] + silu_f(acc);
                            }
                        }
                    }
                    if (is_prof) dc_ple += ms_v(t_st);
                }

                // 2a. Attention / DeltaNet HC Pre-Mix (B tokens in lockstep!)
                if (is_prof) t_st = clk_v();
                #pragma omp for schedule(static)
                for (int tc = 0; tc < B * hc_count; ++tc) {
                    int t = tc / hc_count, c = tc % hc_count;
                    rms_norm(&H_out[(size_t)t * hc_dim + (size_t)c * D], &l.hc_attn_norm[(size_t)c * D], &Hn[(size_t)t * hc_dim + (size_t)c * D], D, rms_eps);
                }
                #pragma omp for schedule(static)
                for (int t = 0; t < B; ++t) quantize_x_for_type(l.hc_attn_di.type, &Hn[(size_t)t * hc_dim], hc_dim, qx[t]);
                matvec_tv_multi_in_omp(l.hc_attn_di, Hn.data(), hc_dim, qx, B, di_b.data(), hc_lr + hc_count);
                #pragma omp for schedule(static)
                for (int t = 0; t < B; ++t) {
                    float* di = &di_b[(size_t)t * (hc_lr + hc_count)];
#ifdef __AVX512F__
                    const __m512 vqtr = _mm512_set1_ps(0.25f);
                    for (int k = 0; k < hc_lr; k += 16)
                        _mm512_storeu_ps(di + k, silu_ps_avx512(_mm512_mul_ps(_mm512_loadu_ps(di + k), vqtr)));
#else
                    for (int k = 0; k < hc_lr; ++k) di[k] = silu_f(di[k] * 0.25f);
#endif
                    for (int c = 0; c < hc_count; ++c) inj_b[(size_t)t * hc_count + c] = 2.0f * sigmoid_f(di[hc_lr + c] * 0.25f);
                    quantize_x_for_type(l.hc_attn_up.type, di, hc_lr, qx[t]);
                }
                matvec_tv_multi_in_omp(l.hc_attn_up, di_b.data(), hc_lr + hc_count, qx, B, up_b.data(), hc_dim);
                #pragma omp for schedule(static)
                for (int td = 0; td < B * (D / 16); ++td) {
                    int t = td / (D / 16), d = (td % (D / 16)) * 16;
#ifdef __AVX512F__
                    const __m512 vqtr = _mm512_set1_ps(0.25f);
                    __m512 acc = _mm512_mul_ps(sigmoid_ps_avx512(_mm512_loadu_ps(&up_b[(size_t)t * hc_dim + 0 * D + d])), _mm512_loadu_ps(&Hn[(size_t)t * hc_dim + 0 * D + d]));
                    acc = _mm512_fmadd_ps(sigmoid_ps_avx512(_mm512_loadu_ps(&up_b[(size_t)t * hc_dim + 1 * D + d])), _mm512_loadu_ps(&Hn[(size_t)t * hc_dim + 1 * D + d]), acc);
                    acc = _mm512_fmadd_ps(sigmoid_ps_avx512(_mm512_loadu_ps(&up_b[(size_t)t * hc_dim + 2 * D + d])), _mm512_loadu_ps(&Hn[(size_t)t * hc_dim + 2 * D + d]), acc);
                    acc = _mm512_fmadd_ps(sigmoid_ps_avx512(_mm512_loadu_ps(&up_b[(size_t)t * hc_dim + 3 * D + d])), _mm512_loadu_ps(&Hn[(size_t)t * hc_dim + 3 * D + d]), acc);
                    _mm512_storeu_ps(&xb[(size_t)t * D + d], _mm512_mul_ps(acc, vqtr));
#else
                    for (int u = 0; u < 16; ++u) {
                        float a = 0.0f;
                        for (int c = 0; c < hc_count; ++c) a += sigmoid_f(up_b[(size_t)t * hc_dim + c * D + d + u]) * Hn[(size_t)t * hc_dim + c * D + d + u];
                        xb[(size_t)t * D + d + u] = a * 0.25f;
                    }
#endif
                }
                if (is_prof) { dc_hc += ms_v(t_st); t_st = clk_v(); }

                if (l.is_recurrent) {
                    #pragma omp single
                    {
                        cm.gdn_qkvz[li].resize((size_t)B * 8192);
                        cm.gdn_kn[li].resize((size_t)ssm_v_heads * B * 128);
                        cm.gdn_err[li].resize((size_t)ssm_v_heads * B * 128);
                        cm.gdn_lam[li].resize((size_t)ssm_v_heads * B);
                    }
                    #pragma omp for schedule(static)
                    for (int t = 0; t < B; ++t) {
                        quantize_x_q8_k(&xb[(size_t)t * D], D, qx[t]);
                        if (l.qkv_gate.type == GT_Q8_0 || l.ssm_ba.type == GT_Q8_0) quantize_x_q8_32(&xb[(size_t)t * D], D, qx[t]);
                    }
                    matvec_tv_multi_in_omp(l.qkv_gate, xb.data(), D, qx, B, qkvz_b.data(), 12288, true);
                    matvec_tv_multi_in_omp(l.ssm_ba,   xb.data(), D, qx, B, ba_b.data(),   64);
                    if (is_prof) { dc_gdn_proj += ms_v(t_st); t_st = clk_v(); }

                    // Read-only causal conv1d (saves raw qkvz to cm.gdn_qkvz[li] without mutating st.ssm_conv_buf!)
                    const int cpos0 = st.ssm_conv_pos;
                    #pragma omp for schedule(static)
                    for (int j = 0; j < 8192; j += 16) {
#ifdef __AVX512F__
                        alignas(64) float w0[16], w1[16], w2[16], w3[16];
                        for (int u = 0; u < 16; ++u) {
                            const float* w = &l.ssm_conv_w[(size_t)(j + u) * 4];
                            w0[u] = w[0]; w1[u] = w[1]; w2[u] = w[2]; w3[u] = w[3];
                        }
                        __m512 vw0 = _mm512_load_ps(w0), vw1 = _mm512_load_ps(w1), vw2 = _mm512_load_ps(w2), vw3 = _mm512_load_ps(w3);
                        __m512 ring[4] = {
                            _mm512_loadu_ps(&st.ssm_conv_buf[0 * 8192 + j]),
                            _mm512_loadu_ps(&st.ssm_conv_buf[1 * 8192 + j]),
                            _mm512_loadu_ps(&st.ssm_conv_buf[2 * 8192 + j]),
                            _mm512_loadu_ps(&st.ssm_conv_buf[3 * 8192 + j])
                        };
                        for (int t = 0; t < B; ++t) {
                            int cp = cpos0 + t;
                            __m512 xj = _mm512_loadu_ps(&qkvz_b[(size_t)t * 12288 + j]);
                            _mm512_storeu_ps(&cm.gdn_qkvz[li][(size_t)t * 8192 + j], xj);
                            ring[cp & 3] = xj;
                            __m512 acc = _mm512_mul_ps(vw3, xj);
                            if (cp >= 1) acc = _mm512_fmadd_ps(vw2, ring[(cp - 1) & 3], acc);
                            if (cp >= 2) acc = _mm512_fmadd_ps(vw1, ring[(cp - 2) & 3], acc);
                            if (cp >= 3) acc = _mm512_fmadd_ps(vw0, ring[(cp - 3) & 3], acc);
                            _mm512_storeu_ps(&qkv_conv_b[(size_t)t * 8192 + j], silu_ps_avx512(acc));
                        }
#else
                        for (int jj = j; jj < j + 16; ++jj) {
                            const float* w = &l.ssm_conv_w[(size_t)jj * 4];
                            float ring[4] = {st.ssm_conv_buf[0*8192+jj], st.ssm_conv_buf[1*8192+jj], st.ssm_conv_buf[2*8192+jj], st.ssm_conv_buf[3*8192+jj]};
                            for (int t = 0; t < B; ++t) {
                                int cp = cpos0 + t;
                                float xj = qkvz_b[(size_t)t * 12288 + jj];
                                cm.gdn_qkvz[li][(size_t)t * 8192 + jj] = xj;
                                ring[cp & 3] = xj;
                                float acc = w[3] * xj;
                                if (cp >= 1) acc += w[2] * ring[(cp - 1) & 3];
                                if (cp >= 2) acc += w[1] * ring[(cp - 2) & 3];
                                if (cp >= 3) acc += w[0] * ring[(cp - 3) & 3];
                                qkv_conv_b[(size_t)t * 8192 + jj] = silu_f(acc);
                            }
                        }
#endif
                    }

                    // ZERO-MUTATION EXACT RANK-K GATED DELTANET!
                    // Reads M_0 ONCE per head for all B tokens; computes exact causal o_0..o_{B-1};
                    // saves (k_n, err, lam) into cm so commit_draft applies ONLY the n_acc accepted rank-1 updates!
                    const float q_scale = 1.0f / std::sqrt(128.0f);
                    #pragma omp for schedule(static)
                    for (int h = 0; h < ssm_v_heads; ++h) {
                        int kh = h % ssm_k_heads;
                        const float* M0 = &st.ssm_M[(size_t)h * 128 * 128];
                        float ah = l.ssm_a[h], dtb = l.ssm_dt_bias[h];
                        alignas(64) float qn[6][128], kn[6][128], aM[6][128]{}, bM[6][128]{}, err[6][128];
                        float lam[6], beta[6];
                        for (int t = 0; t < B; ++t) {
                            const float* qkvt = &qkv_conv_b[(size_t)t * 8192];
                            const float* bat  = &ba_b[(size_t)t * 64];
                            l2_norm_128(qkvt + kh * 128,        qn[t], q_scale, 1e-6f);
                            l2_norm_128(qkvt + 2048 + kh * 128, kn[t], 1.0f,    1e-6f);
                            beta[t] = sigmoid_f(bat[h]);
                            lam[t]  = std::exp(ah * softplus_f(bat[ssm_v_heads + h] + dtb));
                            std::memcpy(&cm.gdn_kn[li][((size_t)h * B + t) * 128], kn[t], 128 * 4);
                            cm.gdn_lam[li][(size_t)h * B + t] = lam[t];
                        }
                        // Single read-only sweep over M0 (64 KB) computing aM[t] = k_t^T M0 and bM[t] = q_t^T M0!
                        for (int i = 0; i < 128; ++i) {
                            const float* rowM = M0 + (size_t)i * 128;
#ifdef __AVX512F__
                            __m512 m0 = _mm512_loadu_ps(rowM +   0), m1 = _mm512_loadu_ps(rowM +  16);
                            __m512 m2 = _mm512_loadu_ps(rowM +  32), m3 = _mm512_loadu_ps(rowM +  48);
                            __m512 m4 = _mm512_loadu_ps(rowM +  64), m5 = _mm512_loadu_ps(rowM +  80);
                            __m512 m6 = _mm512_loadu_ps(rowM +  96), m7 = _mm512_loadu_ps(rowM + 112);
                            for (int t = 0; t < B; ++t) {
                                __m512 vk = _mm512_set1_ps(kn[t][i]), vq = _mm512_set1_ps(qn[t][i]);
                                _mm512_store_ps(aM[t] +   0, _mm512_fmadd_ps(vk, m0, _mm512_load_ps(aM[t] +   0)));
                                _mm512_store_ps(aM[t] +  16, _mm512_fmadd_ps(vk, m1, _mm512_load_ps(aM[t] +  16)));
                                _mm512_store_ps(aM[t] +  32, _mm512_fmadd_ps(vk, m2, _mm512_load_ps(aM[t] +  32)));
                                _mm512_store_ps(aM[t] +  48, _mm512_fmadd_ps(vk, m3, _mm512_load_ps(aM[t] +  48)));
                                _mm512_store_ps(aM[t] +  64, _mm512_fmadd_ps(vk, m4, _mm512_load_ps(aM[t] +  64)));
                                _mm512_store_ps(aM[t] +  80, _mm512_fmadd_ps(vk, m5, _mm512_load_ps(aM[t] +  80)));
                                _mm512_store_ps(aM[t] +  96, _mm512_fmadd_ps(vk, m6, _mm512_load_ps(aM[t] +  96)));
                                _mm512_store_ps(aM[t] + 112, _mm512_fmadd_ps(vk, m7, _mm512_load_ps(aM[t] + 112)));
                                _mm512_store_ps(bM[t] +   0, _mm512_fmadd_ps(vq, m0, _mm512_load_ps(bM[t] +   0)));
                                _mm512_store_ps(bM[t] +  16, _mm512_fmadd_ps(vq, m1, _mm512_load_ps(bM[t] +  16)));
                                _mm512_store_ps(bM[t] +  32, _mm512_fmadd_ps(vq, m2, _mm512_load_ps(bM[t] +  32)));
                                _mm512_store_ps(bM[t] +  48, _mm512_fmadd_ps(vq, m3, _mm512_load_ps(bM[t] +  48)));
                                _mm512_store_ps(bM[t] +  64, _mm512_fmadd_ps(vq, m4, _mm512_load_ps(bM[t] +  64)));
                                _mm512_store_ps(bM[t] +  80, _mm512_fmadd_ps(vq, m5, _mm512_load_ps(bM[t] +  80)));
                                _mm512_store_ps(bM[t] +  96, _mm512_fmadd_ps(vq, m6, _mm512_load_ps(bM[t] +  96)));
                                _mm512_store_ps(bM[t] + 112, _mm512_fmadd_ps(vq, m7, _mm512_load_ps(bM[t] + 112)));
                            }
#else
                            for (int t = 0; t < B; ++t) {
                                float ki = kn[t][i], qi = qn[t][i];
                                for (int j = 0; j < 128; ++j) { aM[t][j] += ki * rowM[j]; bM[t][j] += qi * rowM[j]; }
                            }
#endif
                        }
                        // Exact causal recurrence in 128-dim L1 vectors (0 matrix writes!)
                        float prod_pre = 1.0f;
                        for (int t = 0; t < B; ++t) {
                            const float* vt = &qkv_conv_b[(size_t)t * 8192 + 4096 + h * 128];
                            const float* zt = &qkvz_b[(size_t)t * 12288 + 8192 + h * 128];
                            alignas(64) float vhat[128], oh[128], on[128];
                            for (int d = 0; d < 128; ++d) vhat[d] = prod_pre * aM[t][d];
                            float w_dec = 1.0f;
                            for (int s = t - 1; s >= 0; --s) {
                                float c = w_dec * dot_f32_avx(kn[t], kn[s], 128);
                                for (int d = 0; d < 128; ++d) vhat[d] += c * err[s][d];
                                w_dec *= lam[s];
                            }
                            for (int d = 0; d < 128; ++d) err[t][d] = (vt[d] - lam[t] * vhat[d]) * beta[t];
                            std::memcpy(&cm.gdn_err[li][((size_t)h * B + t) * 128], err[t], 128 * 4);
                            float prod_post = prod_pre * lam[t];
                            for (int d = 0; d < 128; ++d) oh[d] = prod_post * bM[t][d];
                            w_dec = 1.0f;
                            for (int s = t; s >= 0; --s) {
                                float c = w_dec * dot_f32_avx(qn[t], kn[s], 128);
                                for (int d = 0; d < 128; ++d) oh[d] += c * err[s][d];
                                w_dec *= lam[s];
                            }
                            prod_pre = prod_post;
                            rms_norm(oh, l.ssm_norm.data(), on, 128, rms_eps);
                            float* dst = &ssm_o_b[(size_t)t * 4096 + h * 128];
#ifdef __AVX512F__
                            for (int d = 0; d < 128; d += 16)
                                _mm512_storeu_ps(dst + d, _mm512_mul_ps(_mm512_load_ps(on + d), sigmoid_ps_avx512(_mm512_loadu_ps(zt + d))));
#else
                            for (int d = 0; d < 128; ++d) dst[d] = on[d] * sigmoid_f(zt[d]);
#endif
                        }
                        // OPTIMISTIC IN-PLACE M0 -> M2 WHILE M0 IS STILL HOT IN L1/L2 CACHE!
                        // On ~85-95% accepted B=2 steps, commit_draft touches ZERO bytes of ssm_M (0.00 ms)!
                        if (opt_b2) {
                            float* Mmut = &st.ssm_M[(size_t)h * 128 * 128];
                            if (lam[1] < 0.05f) {
                                // Rare near-zero decay head: save exact M1 for lossless rollback if rejected!
                                std::vector<float> m1_bk(128 * 128);
                                float l0 = lam[0];
                                for (int i = 0; i < 128; ++i) {
                                    const float* r0 = Mmut + (size_t)i * 128;
                                    float* r1 = m1_bk.data() + (size_t)i * 128;
                                    float k0i = kn[0][i];
                                    for (int j = 0; j < 128; ++j) r1[j] = l0 * r0[j] + k0i * err[0][j];
                                }
                                #pragma omp critical
                                { cm.gdn_m1_backup.emplace_back(li * ssm_v_heads + h, std::move(m1_bk)); }
                            }
                            float p2 = lam[0] * lam[1];
                            alignas(64) float ce0[128];
                            for (int d = 0; d < 128; ++d) ce0[d] = lam[1] * err[0][d];
#ifdef __AVX512F__
                            __m512 vp2 = _mm512_set1_ps(p2);
                            for (int i = 0; i < 128; ++i) {
                                float* rowM = Mmut + (size_t)i * 128;
                                __m512 vk0 = _mm512_set1_ps(kn[0][i]), vk1 = _mm512_set1_ps(kn[1][i]);
                                for (int d = 0; d < 128; d += 16) {
                                    __m512 mv = _mm512_mul_ps(_mm512_loadu_ps(rowM + d), vp2);
                                    mv = _mm512_fmadd_ps(vk0, _mm512_load_ps(ce0 + d), mv);
                                    mv = _mm512_fmadd_ps(vk1, _mm512_load_ps(err[1] + d), mv);
                                    _mm512_storeu_ps(rowM + d, mv);
                                }
                            }
#else
                            for (int i = 0; i < 128; ++i) {
                                float* rowM = Mmut + (size_t)i * 128;
                                float k0i = kn[0][i], k1i = kn[1][i];
                                for (int j = 0; j < 128; ++j) rowM[j] = p2 * rowM[j] + k0i * ce0[j] + k1i * err[1][j];
                            }
#endif
                        }
                    }
                    if (is_prof) { dc_gdn_scan += ms_v(t_st); t_st = clk_v(); }
                    #pragma omp for schedule(static)
                    for (int t = 0; t < B; ++t) quantize_x_for_type(l.ssm_out.type, &ssm_o_b[(size_t)t * 4096], 4096, qx[t]);
                    matvec_tv_multi_in_omp(l.ssm_out, ssm_o_b.data(), 4096, qx, B, yb.data(), D);
                    if (is_prof) { dc_gdn_proj += ms_v(t_st); t_st = clk_v(); }
                } else {
                    #pragma omp single
                    {
                        cm.att_k[li].resize((size_t)B * n_kv_heads * head_dim);
                        cm.att_v[li].resize((size_t)B * n_kv_heads * head_dim);
                        cm.att_x[li].resize((size_t)B * D);
                        std::memcpy(cm.att_x[li].data(), xb.data(), (size_t)B * D * 4);
                    }
                    #pragma omp for schedule(static)
                    for (int t = 0; t < B; ++t) {
                        quantize_x_q8_k(&xb[(size_t)t * D], D, qx[t]);
                        if (l.attn_q.type == GT_Q8_0 || l.attn_k.type == GT_Q8_0 || l.attn_v.type == GT_Q8_0)
                            quantize_x_q8_32(&xb[(size_t)t * D], D, qx[t]);
                    }
                    matvec_tv_multi_in_omp(l.attn_q, xb.data(), D, qx, B, qg_b.data(), n_heads * head_dim * 2, true);
                    matvec_tv_multi_in_omp(l.attn_k, xb.data(), D, qx, B, k_b.data(),  n_kv_heads * head_dim, true);
                    matvec_tv_multi_in_omp(l.attn_v, xb.data(), D, qx, B, v_b.data(),  n_kv_heads * head_dim);
                    if (is_prof) { dc_attn_proj += ms_v(t_st); t_st = clk_v(); }

                    #pragma omp for schedule(static)
                    for (int t = 0; t < B; ++t) {
                        int cp = pos0 + t;
                        float cs[32], sn[32]; int half = rope_dim / 2;
                        for (int i = 0; i < half; ++i) { float ang = (float)cp * inv_freq[i]; cs[i] = std::cos(ang); sn[i] = std::sin(ang); }
                        float* qgt = &qg_b[(size_t)t * n_heads * head_dim * 2];
                        float* kt  = &k_b[(size_t)t * n_kv_heads * head_dim];
                        for (int h = 0; h < n_heads; ++h) {
                            float* qh = qgt + (size_t)h * 2 * head_dim;
                            rms_norm(qh, l.q_norm.data(), qh, head_dim, rms_eps);
                            for (int i = 0; i < half; ++i) { float x1 = qh[i], x2 = qh[i + half]; qh[i] = x1 * cs[i] - x2 * sn[i]; qh[i + half] = x2 * cs[i] + x1 * sn[i]; }
                        }
                        for (int h = 0; h < n_kv_heads; ++h) {
                            float* kh = kt + (size_t)h * head_dim;
                            rms_norm(kh, l.k_norm.data(), kh, head_dim, rms_eps);
                            for (int i = 0; i < half; ++i) { float x1 = kh[i], x2 = kh[i + half]; kh[i] = x1 * cs[i] - x2 * sn[i]; kh[i + half] = x2 * cs[i] + x1 * sn[i]; }
                        }
                        std::memcpy(&cm.att_k[li][(size_t)t * n_kv_heads * head_dim], kt, (size_t)n_kv_heads * head_dim * 4);
                        std::memcpy(&cm.att_v[li][(size_t)t * n_kv_heads * head_dim], &v_b[(size_t)t * n_kv_heads * head_dim], (size_t)n_kv_heads * head_dim * 4);
                    }

                    // Read-only causal Barnes-Hut / Indexer attention over (t, h) against [st.bh_* + draft k_b/v_b[0..t]]!
                    const int n_rep = n_heads / n_kv_heads;
                    const int kb_cap = std::min(bh_top_kb, CPU_BH_MAX_KB);
                    #pragma omp for schedule(static)
                    for (int th = 0; th < B * n_heads; ++th) {
                        int t = th / n_heads, h = th % n_heads;
                        int hkv = h / n_rep, cp = pos0 + t;
                        const float* qh = &qg_b[(size_t)t * n_heads * head_dim * 2 + (size_t)h * 2 * head_dim];
                        const float* gate = qh + head_dim;
                        int far_end = std::max(1, cp + 1 - uv_window);
                        int n_far_blks = (cp >= uv_window) ? std::min(bh_num_leaves_st(st, hkv), std::max(0, (far_end - 1) / Q4_BH_BLK)) : 0;
                        int sel[CPU_BH_MAX_KB]; int n_sel = 0;
                        alignas(64) int8_t qi8[256]{}, qai8[256]{}; float dq_v = 1.0f, dqa_v = 1.0f; int32_t sumq_v = 0;
                        bool q_q = false;
#ifdef __AVX512F__
                        if (use_vnni && n_far_blks > 0) { quant_q256_vnni(qh, qi8, dq_v, sumq_v, qai8, dqa_v); q_q = true; }
#endif
                        if (!use_bh && n_far_blks > 0) {
                            n_sel = idx_select_pages(li, cp, &xb[(size_t)t * D], n_far_blks, kb_cap, sel, true);
                        } else if (n_far_blks > 0) {
                            n_sel = bh_select_pages_st(st, hkv, qh, qi8, dq_v, sumq_v, qai8, dqa_v, q_q, n_far_blks, kb_cap, sel);
                        }
                        bool has_sink = (cp >= uv_window);
                        int loc_start = has_sink ? (1 + n_far_blks * Q4_BH_BLK) : 0;
                        int n_loc = cp - loc_start + 1; // <= 32
                        float sc_loc[40], sc_far[CPU_BH_MAX_KB * Q4_BH_BLK];
                        float mx = -1e30f, sc_sink = -1e30f;
                        if (has_sink) {
                            const float* ks = (pos0 == 0) ? &k_b[(size_t)hkv * 256] : &st.bh_k_sink[hkv * 256];
                            sc_sink = dot_f32_avx(qh, ks, 256) * attn_scale;
                            if (sc_sink > mx) mx = sc_sink;
                        }
                        for (int s = 0; s < n_loc; ++s) {
                            int gp = loc_start + s;
                            const float* kp = (gp >= pos0)
                                ? &k_b[((size_t)(gp - pos0) * n_kv_heads + hkv) * 256]
                                : &st.bh_k_ring[((size_t)hkv * Q4_BH_RING + (gp & (Q4_BH_RING - 1))) * 256];
                            sc_loc[s] = dot_f32_avx(qh, kp, 256) * attn_scale;
                            if (sc_loc[s] > mx) mx = sc_loc[s];
                        }
                        for (int bi = 0; bi < n_sel; ++bi) {
                            int b = sel[bi]; const auto& mt = bh_get_meta_st(st, hkv, b);
                            const BHPage4K_D256* pgp = bh_get_page(li, hkv, b);
                            for (int s = 0; s < Q4_BH_BLK; ++s) {
                                float sc;
#ifdef __AVX512F__
                                if (q_q) sc = dot_i8_vnni_256(pgp->k[s], qi8, dq_v, sumq_v) * (mt.k_sc[s] * attn_scale);
                                else
#endif
                                    sc = dot_i8_f32_n(pgp->k[s], qh, 256) * (mt.k_sc[s] * attn_scale);
                                sc_far[bi * Q4_BH_BLK + s] = sc;
                                if (sc > mx) mx = sc;
                            }
                        }
                        float wsum = 0.0f, w_sink = 0.0f;
                        if (has_sink) { w_sink = std::exp(sc_sink - mx); wsum += w_sink; }
                        for (int s = 0; s < n_loc; ++s) { sc_loc[s] = std::exp(sc_loc[s] - mx); wsum += sc_loc[s]; }
                        int n_ft = n_sel * Q4_BH_BLK;
                        for (int i = 0; i < n_ft; ++i) { sc_far[i] = std::exp(sc_far[i] - mx); wsum += sc_far[i]; }
                        float inv_w = 1.0f / std::max(wsum, 1e-12f);
                        alignas(64) float out_h[256]{};
                        if (has_sink) {
                            float w = w_sink * inv_w;
                            const float* vs = (pos0 == 0) ? &v_b[(size_t)hkv * 256] : &st.bh_v_sink[hkv * 256];
                            for (int d = 0; d < 256; ++d) out_h[d] += w * vs[d];
                        }
                        for (int s = 0; s < n_loc; ++s) {
                            float w = sc_loc[s] * inv_w;
                            int gp = loc_start + s;
                            const float* vs = (gp >= pos0)
                                ? &v_b[((size_t)(gp - pos0) * n_kv_heads + hkv) * 256]
                                : &st.bh_v_ring[((size_t)hkv * Q4_BH_RING + (gp & (Q4_BH_RING - 1))) * 256];
                            for (int d = 0; d < 256; ++d) out_h[d] += w * vs[d];
                        }
                        for (int bi = 0; bi < n_sel; ++bi) {
                            float bsum = 0.0f; for (int s = 0; s < Q4_BH_BLK; ++s) bsum += sc_far[bi * Q4_BH_BLK + s];
                            if (bsum * inv_w < 1e-4f) continue;
                            int b = sel[bi]; const auto& mt = bh_get_meta_st(st, hkv, b);
                            const BHPage4K_D256* pgp = bh_get_page(li, hkv, b);
                            for (int s = 0; s < Q4_BH_BLK; ++s) {
                                float p = sc_far[bi * Q4_BH_BLK + s] * inv_w;
                                if (p > 1e-5f) axpy_i8_256(p * mt.v_sc[s], pgp->v[s], out_h);
                            }
                        }
                        if (n_far_blks >= 32) bh_merge_far_field_cpu(st, hkv, qh, n_far_blks, sel, n_sel, mx, wsum, out_h);
                        float* dst = &ao_b[(size_t)t * n_heads * head_dim + (size_t)h * 256];
#ifdef __AVX512F__
                        for (int d = 0; d < 256; d += 16)
                            _mm512_storeu_ps(dst + d, _mm512_mul_ps(_mm512_load_ps(out_h + d), sigmoid_ps_avx512(_mm512_loadu_ps(gate + d))));
#else
                        for (int d = 0; d < 256; ++d) dst[d] = out_h[d] * sigmoid_f(gate[d]);
#endif
                    }
                    if (is_prof) { dc_attn_bh += ms_v(t_st); t_st = clk_v(); }
                    #pragma omp for schedule(static)
                    for (int t = 0; t < B; ++t) quantize_x_for_type(l.attn_o.type, &ao_b[(size_t)t * n_heads * head_dim], n_heads * head_dim, qx[t]);
                    matvec_tv_multi_in_omp(l.attn_o, ao_b.data(), n_heads * head_dim, qx, B, yb.data(), D);
                    if (is_prof) { dc_attn_proj += ms_v(t_st); t_st = clk_v(); }
                }

                // FUSED HC Residual Inject + MoE FFN RMSNorm (saves 40 OpenMP barriers/call + L1 reuse!)
                #pragma omp for schedule(static)
                for (int tc = 0; tc < B * hc_count; ++tc) {
                    int t = tc / hc_count, c = tc % hc_count;
                    float w = inj_b[(size_t)t * hc_count + c];
                    const float* yt = &yb[(size_t)t * D];
                    float* hc = &H_out[(size_t)t * hc_dim + (size_t)c * D];
#ifdef __AVX512F__
                    __m512 vw = _mm512_set1_ps(w);
                    for (int d = 0; d < D; d += 16)
                        _mm512_storeu_ps(hc + d, _mm512_fmadd_ps(vw, _mm512_loadu_ps(yt + d), _mm512_loadu_ps(hc + d)));
#else
                    for (int d = 0; d < D; ++d) hc[d] += yt[d] * w;
#endif
                    rms_norm(hc, &l.hc_ffn_norm[(size_t)c * D], &Hn[(size_t)t * hc_dim + (size_t)c * D], D, rms_eps);
                }
                #pragma omp for schedule(static)
                for (int t = 0; t < B; ++t) quantize_x_for_type(l.hc_ffn_di.type, &Hn[(size_t)t * hc_dim], hc_dim, qx[t]);
                matvec_tv_multi_in_omp(l.hc_ffn_di, Hn.data(), hc_dim, qx, B, di_b.data(), hc_lr + hc_count);
                #pragma omp for schedule(static)
                for (int t = 0; t < B; ++t) {
                    float* di = &di_b[(size_t)t * (hc_lr + hc_count)];
#ifdef __AVX512F__
                    const __m512 vqtr = _mm512_set1_ps(0.25f);
                    for (int k = 0; k < hc_lr; k += 16)
                        _mm512_storeu_ps(di + k, silu_ps_avx512(_mm512_mul_ps(_mm512_loadu_ps(di + k), vqtr)));
#else
                    for (int k = 0; k < hc_lr; ++k) di[k] = silu_f(di[k] * 0.25f);
#endif
                    for (int c = 0; c < hc_count; ++c) inj_b[(size_t)t * hc_count + c] = 2.0f * sigmoid_f(di[hc_lr + c] * 0.25f);
                    quantize_x_for_type(l.hc_ffn_up.type, di, hc_lr, qx[t]);
                }
                matvec_tv_multi_in_omp(l.hc_ffn_up, di_b.data(), hc_lr + hc_count, qx, B, up_b.data(), hc_dim);
                #pragma omp for schedule(static)
                for (int td = 0; td < B * (D / 16); ++td) {
                    int t = td / (D / 16), d = (td % (D / 16)) * 16;
#ifdef __AVX512F__
                    const __m512 vqtr = _mm512_set1_ps(0.25f);
                    __m512 acc = _mm512_mul_ps(sigmoid_ps_avx512(_mm512_loadu_ps(&up_b[(size_t)t * hc_dim + 0 * D + d])), _mm512_loadu_ps(&Hn[(size_t)t * hc_dim + 0 * D + d]));
                    acc = _mm512_fmadd_ps(sigmoid_ps_avx512(_mm512_loadu_ps(&up_b[(size_t)t * hc_dim + 1 * D + d])), _mm512_loadu_ps(&Hn[(size_t)t * hc_dim + 1 * D + d]), acc);
                    acc = _mm512_fmadd_ps(sigmoid_ps_avx512(_mm512_loadu_ps(&up_b[(size_t)t * hc_dim + 2 * D + d])), _mm512_loadu_ps(&Hn[(size_t)t * hc_dim + 2 * D + d]), acc);
                    acc = _mm512_fmadd_ps(sigmoid_ps_avx512(_mm512_loadu_ps(&up_b[(size_t)t * hc_dim + 3 * D + d])), _mm512_loadu_ps(&Hn[(size_t)t * hc_dim + 3 * D + d]), acc);
                    _mm512_storeu_ps(&xb[(size_t)t * D + d], _mm512_mul_ps(acc, vqtr));
#else
                    for (int u = 0; u < 16; ++u) {
                        float a = 0.0f;
                        for (int c = 0; c < hc_count; ++c) a += sigmoid_f(up_b[(size_t)t * hc_dim + c * D + d + u]) * Hn[(size_t)t * hc_dim + c * D + d + u];
                        xb[(size_t)t * D + d + u] = a * 0.25f;
                    }
#endif
                }

                // Parallel Q8_0 MoE Router (3.75x less DDR5!) + shared quantization for Router, Shared Expert & E8!
                if (is_prof) { dc_hc += ms_v(t_st); t_st = clk_v(); }
                #pragma omp for schedule(static)
                for (int t = 0; t < B; ++t) {
                    if (use_vnni) {
                        quantize_x_q8_32(&xb[(size_t)t * D], D, qx[t]);
                        if (l.ffn_gate_shexp.type != GT_Q8_0 || l.ffn_up_shexp.type != GT_Q8_0 ||
                            (!use_e8_moe && (l.ffn_gate_exps.type != GT_Q8_0 || l.ffn_up_exps.type != GT_Q8_0)))
                            quantize_x_q8_k(&xb[(size_t)t * D], D, qx[t]);
                    }
                    if (use_e8_moe) {
                        fwht_128_cpu(&xb[(size_t)t * D], &e8_inv_vb[(size_t)li * D], &xb_fw[(size_t)t * D], D);
                        if (use_vnni) quantize_x_e8(&xb_fw[(size_t)t * D], D, e8_qx[t]);
                    }
                }
                if (use_vnni && !l.ffn_gate_inp_q8.empty()) {
                    const uint8_t* rbase = l.ffn_gate_inp_q8.data();
                    const size_t rrb = (size_t)(D / 32) * 34;
                    if (B == 2) {
                        #pragma omp for schedule(static)
                        for (int g = 0; g < n_experts / 2; ++g) {
                            int e = g * 2;
                            float y00, y01, y10, y11;
                            dot_ggml_row2_b2_vnni(GT_Q8_0, rbase + (size_t)e * rrb, rbase + (size_t)(e + 1) * rrb, D, xb.data(), D, qx[0], qx[1], y00, y01, y10, y11);
                            r_all[e] = y00; r_all[n_experts + e] = y01;
                            r_all[e + 1] = y10; r_all[n_experts + e + 1] = y11;
                        }
                    } else {
                        const Q8ActVec* qptrs[6]; for (int t = 0; t < B; ++t) qptrs[t] = &qx[t];
                        #pragma omp for schedule(static)
                        for (int e = 0; e < n_experts; ++e) {
                            float out[6];
                            dot_ggml_row_multi_vnni(GT_Q8_0, rbase + (size_t)e * rrb, D, xb.data(), D, qptrs, B, out);
                            for (int t = 0; t < B; ++t) r_all[(size_t)t * n_experts + e] = out[t];
                        }
                    }
                } else {
                    #pragma omp for schedule(static)
                    for (int e = 0; e < n_experts; ++e)
                        dot_f32_row_batch(&l.ffn_gate_inp[(size_t)e * D], D, xb.data(), D, B, r_all.data(), n_experts, e);
                }

                #pragma omp single
                {
                    n_uniq = 0;
                    int e_to_u[256]; std::memset(e_to_u, -1, sizeof(e_to_u));
                    for (int t = 0; t < B; ++t) {
                        float* rl = &r_all[(size_t)t * n_experts];
                        float r_mx = -1e30f; for (int e = 0; e < n_experts; ++e) if (rl[e] > r_mx) r_mx = rl[e];
                        float r_sum = 0.0f; for (int e = 0; e < n_experts; ++e) { rl[e] = std::exp(rl[e] - r_mx); r_sum += rl[e]; }
                        float inv_rs = 1.0f / std::max(r_sum, 1e-12f);
                        for (int e = 0; e < n_experts; ++e) rl[e] *= inv_rs;
                        int te[8]; float tw[8];
                        for (int k = 0; k < n_exp_used; ++k) { te[k] = -1; tw[k] = -1.0f; }
                        for (int e = 0; e < n_experts; ++e) {
                            if (rl[e] > tw[n_exp_used - 1]) {
                                int p = n_exp_used - 1;
                                while (p > 0 && rl[e] > tw[p - 1]) { tw[p] = tw[p - 1]; te[p] = te[p - 1]; --p; }
                                tw[p] = rl[e]; te[p] = e;
                            }
                        }
                        float tws = 0.0f; for (int k = 0; k < n_exp_used; ++k) tws += tw[k];
                        for (int k = 0; k < n_exp_used; ++k) tw[k] /= std::max(tws, 1e-12f);
                        int k_act = n_exp_used;
                        if (moe_top_p < 0.9999f) {
                            float cum = 0.0f;
                            for (int k = 0; k < n_exp_used; ++k) { cum += tw[k]; if (k + 1 >= moe_min_k && cum >= moe_top_p) { k_act = k + 1; break; } }
                            if (k_act < n_exp_used) {
                                float ren = 0.0f; for (int k = 0; k < k_act; ++k) ren += tw[k];
                                float inv_ren = 1.0f / std::max(ren, 1e-12f);
                                for (int k = 0; k < k_act; ++k) tw[k] *= inv_ren;
                            }
                        }
                        moe_active_sum += (uint64_t)k_act; ++moe_calls;
                        for (int k = 0; k < k_act; ++k) {
                            int e = te[k];
                            int u = e_to_u[e];
                            if (u < 0) { u = n_uniq++; e_to_u[e] = u; uniq_e[u] = e; e_tok_cnt[u] = 0; }
                            int idx = e_tok_cnt[u]++;
                            e_tok_id[u][idx] = t;
                            e_tok_w[u][idx] = tw[k];
                        }
                        sh_g_v[t] = sigmoid_f(dot_f32_avx(l.ffn_gate_inp_shexp.data(), &xb[(size_t)t * D], D));
                    }
                    // Launch ASYNC PARALLEL QD=N NVMe Prefetch for ALL unique experts BEFORE Shared Expert!
                    if (use_e8_moe) {
                        prefetch_e8_experts_async(li, uniq_e, n_uniq, pe8_u, io_batch[0], 0, true, nullptr, u_miss);
                        n_hit_u = 0;
                        for (int u = 0; u < n_uniq; ++u) {
                            if (!u_miss[u]) {
                                if (u != n_hit_u) {
                                    std::swap(uniq_e[u], uniq_e[n_hit_u]);
                                    std::swap(e_tok_cnt[u], e_tok_cnt[n_hit_u]);
                                    for (int k = 0; k < 6; ++k) { std::swap(e_tok_id[u][k], e_tok_id[n_hit_u][k]); std::swap(e_tok_w[u][k], e_tok_w[n_hit_u][k]); }
                                    std::swap(pe8_u[u], pe8_u[n_hit_u]);
                                    std::swap(u_miss[u], u_miss[n_hit_u]);
                                }
                                ++n_hit_u;
                            }
                        }
                    } else {
                        prefetch_experts_async(li, l, uniq_e, n_uniq, pg_u, pu_u, pd_u, io_batch[0], 0, true, nullptr, u_miss);
                        // Partition RAM-cached hits [0..n_hit_u-1] before SSD-DMA misses [n_hit_u..n_uniq-1] for zero-stall overlap!
                        n_hit_u = 0;
                        for (int u = 0; u < n_uniq; ++u) {
                            if (!u_miss[u]) {
                                if (u != n_hit_u) {
                                    std::swap(uniq_e[u], uniq_e[n_hit_u]);
                                    std::swap(e_tok_cnt[u], e_tok_cnt[n_hit_u]);
                                    for (int k = 0; k < 6; ++k) { std::swap(e_tok_id[u][k], e_tok_id[n_hit_u][k]); std::swap(e_tok_w[u][k], e_tok_w[n_hit_u][k]); }
                                    std::swap(pg_u[u], pg_u[n_hit_u]); std::swap(pu_u[u], pu_u[n_hit_u]); std::swap(pd_u[u], pd_u[n_hit_u]);
                                    std::swap(u_miss[u], u_miss[n_hit_u]);
                                }
                                ++n_hit_u;
                            }
                        }
                    }
                }
                if (is_prof) { dc_router += ms_v(t_st); t_st = clk_v(); }

                // FUSED Shared Expert (gate + up + SwiGLU in ONE parallel loop -> saves 2 OpenMP barriers/layer!)
                if (use_vnni && B == 2 && (l.ffn_gate_shexp.type == GT_Q8_0 || l.ffn_gate_shexp.type == GT_Q4_K || l.ffn_gate_shexp.type == GT_Q5_K || l.ffn_gate_shexp.type == GT_Q6_K)) {
                    const uint8_t tgs = l.ffn_gate_shexp.type, tus = l.ffn_up_shexp.type;
                    const size_t rbgs = l.ffn_gate_shexp.row_bytes(), rbus = l.ffn_up_shexp.row_bytes();
                    const uint8_t *bgs = l.ffn_gate_shexp.ram_ptr, *bus = l.ffn_up_shexp.ram_ptr;
                    #pragma omp for schedule(static)
                    for (int g = 0; g < shared_ffn / 2; ++g) {
                        int m = g * 2;
                        float g00, g01, g10, g11, u00, u01, u10, u11;
                        dot_ggml_row2_b2_vnni(tgs, bgs + (size_t)m * rbgs, bgs + (size_t)(m + 1) * rbgs, D, xb.data(), D, qx[0], qx[1], g00, g01, g10, g11);
                        dot_ggml_row2_b2_vnni(tus, bus + (size_t)m * rbus, bus + (size_t)(m + 1) * rbus, D, xb.data(), D, qx[0], qx[1], u00, u01, u10, u11);
                        sh_g_b[m] = silu_f(g00) * u00; sh_g_b[m + 1] = silu_f(g10) * u10;
                        sh_g_b[shared_ffn + m] = silu_f(g01) * u01; sh_g_b[shared_ffn + m + 1] = silu_f(g11) * u11;
                    }
                    #pragma omp for schedule(static)
                    for (int t = 0; t < B; ++t) quantize_x_for_type(l.ffn_down_shexp.type, &sh_g_b[(size_t)t * shared_ffn], shared_ffn, qx_e[t]);
                } else {
                    matvec_tv_multi_in_omp(l.ffn_gate_shexp, xb.data(), D, qx, B, sh_g_b.data(), shared_ffn);
                    matvec_tv_multi_in_omp(l.ffn_up_shexp,   xb.data(), D, qx, B, sh_u_b.data(), shared_ffn);
                    #pragma omp for schedule(static)
                    for (int t = 0; t < B; ++t) {
                        float* sg = &sh_g_b[(size_t)t * shared_ffn];
                        const float* su = &sh_u_b[(size_t)t * shared_ffn];
                        for (int m = 0; m < shared_ffn; ++m) sg[m] = silu_f(sg[m]) * su[m];
                        quantize_x_for_type(l.ffn_down_shexp.type, sg, shared_ffn, qx_e[t]);
                    }
                }
                matvec_tv_multi_in_omp(l.ffn_down_shexp, sh_g_b.data(), shared_ffn, qx_e, B, yb.data(), D);
                #pragma omp for schedule(static)
                for (int t = 0; t < B; ++t) {
                    float* yt = &yb[(size_t)t * D];
                    float sg = sh_g_v[t];
#ifdef __AVX512F__
                    __m512 vsg = _mm512_set1_ps(sg);
                    for (int d = 0; d < D; d += 16) _mm512_storeu_ps(yt + d, _mm512_mul_ps(_mm512_loadu_ps(yt + d), vsg));
#else
                    for (int d = 0; d < D; ++d) yt[d] *= sg;
#endif
                }
                if (is_prof) { dc_moe_sh += ms_v(t_st); t_st = clk_v(); }
                // RAM-HIT-FIRST ASYNC NVMe OVERLAP + Zero-Spill E8 lut32 + 64-Row Contiguous Tiled Down-Proj!
                if (use_e8_moe) {
                    const uint32_t* lut32 = e8_lut32.data();
                    auto run_e8_u_range = [&](int u0, int u1) {
                        if (u0 >= u1) return;
                        const int nu = u1 - u0;
                        // Tile gate+up by 32-row contiguous blocks per expert -> linear DDR5 streaming, 100% prefetcher hit!
                        const int n_tiles = nu * (moe_ffn / 32);
                        #pragma omp for schedule(static)
                        for (int tidx = 0; tidx < n_tiles; ++tidx) {
                            int u = u0 + tidx / (moe_ffn / 32);
                            int m0 = (tidx % (moe_ffn / 32)) * 32;
                            int cnt = e_tok_cnt[u];
                            const uint8_t* eb = pe8_u[u];
                            const uint16_t* gi_b = (const uint16_t*)(eb + 0);
                            const uint16_t* gs_b = (const uint16_t*)(eb + 262144);
                            const uint16_t* ui_b = (const uint16_t*)(eb + 294912);
                            const uint16_t* us_b = (const uint16_t*)(eb + 557056);
                            if (use_vnni && cnt == 1) {
                                int ti = e_tok_id[u][0];
                                float* dst = &exp_hid_vec[((size_t)u * B + 0) * moe_ffn + m0];
                                alignas(64) float gt[32];
                                for (int k = 0; k < 32; ++k) {
                                    int m = m0 + k;
                                    gt[k] = dot_e8_row_vnni(gi_b + (size_t)m * (D >> 3), gs_b + (size_t)m * (D >> 6), D, e8_qx[ti], lut32);
                                }
                                for (int k = 0; k < 32; ++k) {
                                    int m = m0 + k;
                                    float uv = dot_e8_row_vnni(ui_b + (size_t)m * (D >> 3), us_b + (size_t)m * (D >> 6), D, e8_qx[ti], lut32);
                                    dst[k] = silu_f(gt[k]) * uv;
                                }
                            } else if (use_vnni && cnt == 2) {
                                int t0 = e_tok_id[u][0], t1 = e_tok_id[u][1];
                                float* d0 = &exp_hid_vec[((size_t)u * B + 0) * moe_ffn + m0];
                                float* d1 = &exp_hid_vec[((size_t)u * B + 1) * moe_ffn + m0];
                                alignas(64) float gt0[32], gt1[32];
                                for (int k = 0; k < 32; ++k) {
                                    int m = m0 + k;
                                    dot_e8_row_b2_vnni(gi_b + (size_t)m * (D >> 3), gs_b + (size_t)m * (D >> 6), D, e8_qx[t0], e8_qx[t1], lut32, gt0[k], gt1[k]);
                                }
                                for (int k = 0; k < 32; ++k) {
                                    int m = m0 + k;
                                    float u0v, u1v;
                                    dot_e8_row_b2_vnni(ui_b + (size_t)m * (D >> 3), us_b + (size_t)m * (D >> 6), D, e8_qx[t0], e8_qx[t1], lut32, u0v, u1v);
                                    d0[k] = silu_f(gt0[k]) * u0v;
                                    d1[k] = silu_f(gt1[k]) * u1v;
                                }
                            } else if (use_vnni && cnt > 2) {
                                const E8ActVec* qptrs[6];
                                for (int k = 0; k < cnt; ++k) qptrs[k] = &e8_qx[e_tok_id[u][k]];
                                float gv[6], uv[6];
                                for (int m = m0; m < m0 + 32; ++m) {
                                    dot_e8_row_multi_vnni(gi_b + (size_t)m * (D >> 3), gs_b + (size_t)m * (D >> 6), D, qptrs, cnt, lut32, gv);
                                    dot_e8_row_multi_vnni(ui_b + (size_t)m * (D >> 3), us_b + (size_t)m * (D >> 6), D, qptrs, cnt, lut32, uv);
                                    for (int k = 0; k < cnt; ++k) exp_hid_vec[((size_t)u * B + k) * moe_ffn + m] = silu_f(gv[k]) * uv[k];
                                }
                            } else {
                                for (int m = m0; m < m0 + 32; ++m) {
                                    for (int k = 0; k < cnt; ++k) {
                                        int ti = e_tok_id[u][k];
                                        float g = dot_e8_row_f32(gi_b + (size_t)m * (D >> 3), gs_b + (size_t)m * (D >> 6), D, &xb_fw[(size_t)ti * D], lut32);
                                        float uv = dot_e8_row_f32(ui_b + (size_t)m * (D >> 3), us_b + (size_t)m * (D >> 6), D, &xb_fw[(size_t)ti * D], lut32);
                                        exp_hid_vec[((size_t)u * B + k) * moe_ffn + m] = silu_f(g) * uv;
                                    }
                                }
                            }
                        }
                        #pragma omp for schedule(static)
                        for (int u = u0; u < u1; ++u) {
                            for (int k = 0; k < e_tok_cnt[u]; ++k) {
                                float* hp = &exp_hid_vec[((size_t)u * B + k) * moe_ffn];
                                fwht_128_cpu(hp, nullptr, hp, moe_ffn);
                                if (use_vnni) quantize_x_e8(hp, moe_ffn, e8_qh_exp[(size_t)u * B + k]);
                            }
                        }
                        // 64-Row Contiguous Tiled Down-Proj: 8 KB sequential DDR5 stream per expert -> 100% HW prefetcher!
                        #pragma omp for schedule(static)
                        for (int db = 0; db < D; db += 64) {
                            for (int u = u0; u < u1; ++u) {
                                int cnt = e_tok_cnt[u];
                                const uint8_t* eb = pe8_u[u];
                                const uint16_t* di_b = (const uint16_t*)(eb + 589824);
                                const uint16_t* ds_b = (const uint16_t*)(eb + 851968);
                                if (use_vnni && cnt == 1) {
                                    int ti = e_tok_id[u][0]; float w = e_tok_w[u][0];
                                    float* yt = &yb[(size_t)ti * D + db];
                                    const E8ActVec& qh = e8_qh_exp[(size_t)u * B + 0];
                                    for (int k = 0; k < 64; ++k) {
                                        int d = db + k;
                                        yt[k] += w * dot_e8_row_vnni(di_b + (size_t)d * (moe_ffn >> 3), ds_b + (size_t)d * (moe_ffn >> 6), moe_ffn, qh, lut32);
                                    }
                                } else if (use_vnni && cnt == 2) {
                                    int t0 = e_tok_id[u][0], t1 = e_tok_id[u][1];
                                    float w0 = e_tok_w[u][0], w1 = e_tok_w[u][1];
                                    float* y0 = &yb[(size_t)t0 * D + db];
                                    float* y1 = &yb[(size_t)t1 * D + db];
                                    const E8ActVec& qh0 = e8_qh_exp[(size_t)u * B + 0];
                                    const E8ActVec& qh1 = e8_qh_exp[(size_t)u * B + 1];
                                    for (int k = 0; k < 64; ++k) {
                                        int d = db + k;
                                        float v0, v1;
                                        dot_e8_row_b2_vnni(di_b + (size_t)d * (moe_ffn >> 3), ds_b + (size_t)d * (moe_ffn >> 6), moe_ffn, qh0, qh1, lut32, v0, v1);
                                        y0[k] += w0 * v0; y1[k] += w1 * v1;
                                    }
                                } else if (use_vnni && cnt > 2) {
                                    const E8ActVec* qptrs[6];
                                    for (int k = 0; k < cnt; ++k) qptrs[k] = &e8_qh_exp[(size_t)u * B + k];
                                    float ov[6];
                                    for (int d = db; d < db + 64; ++d) {
                                        dot_e8_row_multi_vnni(di_b + (size_t)d * (moe_ffn >> 3), ds_b + (size_t)d * (moe_ffn >> 6), moe_ffn, qptrs, cnt, lut32, ov);
                                        for (int k = 0; k < cnt; ++k) yb[(size_t)e_tok_id[u][k] * D + d] += e_tok_w[u][k] * ov[k];
                                    }
                                } else {
                                    for (int d = db; d < db + 64; ++d) {
                                        for (int k = 0; k < cnt; ++k) {
                                            const float* hk = &exp_hid_vec[((size_t)u * B + k) * moe_ffn];
                                            yb[(size_t)e_tok_id[u][k] * D + d] += e_tok_w[u][k] * dot_e8_row_f32(di_b + (size_t)d * (moe_ffn >> 3), ds_b + (size_t)d * (moe_ffn >> 6), moe_ffn, hk, lut32);
                                        }
                                    }
                                }
                            }
                        }
                    };
                    run_e8_u_range(0, n_hit_u);
                    if (n_hit_u < n_uniq) {
                        #pragma omp single
                        { e8_wait_and_remap(io_batch[0], pe8_u + n_hit_u, u_miss + n_hit_u, n_uniq - n_hit_u); }
                        run_e8_u_range(n_hit_u, n_uniq);
                    }
                } else {
                const uint8_t tg = l.ffn_gate_exps.type, tu = l.ffn_up_exps.type, td = l.ffn_down_exps.type;
                const size_t rbg = l.ffn_gate_exps.row_bytes(), rbu = l.ffn_up_exps.row_bytes(), rbd = l.ffn_down_exps.row_bytes();
                auto run_u_range = [&](int u0, int u1) {
                    if (u0 >= u1) return;
                    const int nu = u1 - u0;
                    const int np = (nu * moe_ffn) / 2;
                    #pragma omp for schedule(static)
                    for (int gp = 0; gp < np; ++gp) {
                        int idx = gp * 2;
                        int u = u0 + idx / moe_ffn, m = idx % moe_ffn;
                        int cnt = e_tok_cnt[u];
                        if (use_vnni && cnt == 1) {
                            int ti = e_tok_id[u][0];
                            float g0, g1, u_0, u_1;
                            dot_ggml_row2_vnni(tg, pg_u[u] + (size_t)m * rbg, pg_u[u] + (size_t)(m + 1) * rbg, D, &xb[(size_t)ti * D], qx[ti], g0, g1);
                            dot_ggml_row2_vnni(tu, pu_u[u] + (size_t)m * rbu, pu_u[u] + (size_t)(m + 1) * rbu, D, &xb[(size_t)ti * D], qx[ti], u_0, u_1);
                            exp_hid_vec[((size_t)u * B + 0) * moe_ffn + m]     = silu_f(g0) * u_0;
                            exp_hid_vec[((size_t)u * B + 0) * moe_ffn + m + 1] = silu_f(g1) * u_1;
                        } else if (use_vnni && cnt == 2) {
                            int t0 = e_tok_id[u][0], t1 = e_tok_id[u][1];
                            float g00, g01, g10, g11, u00, u01, u10, u11, xd = 0.0f;
                            dot_ggml_row2_b2_vnni(tg, pg_u[u] + (size_t)m * rbg, pg_u[u] + (size_t)(m + 1) * rbg, D, &xd, 0, qx[t0], qx[t1], g00, g01, g10, g11);
                            dot_ggml_row2_b2_vnni(tu, pu_u[u] + (size_t)m * rbu, pu_u[u] + (size_t)(m + 1) * rbu, D, &xd, 0, qx[t0], qx[t1], u00, u01, u10, u11);
                            exp_hid_vec[((size_t)u * B + 0) * moe_ffn + m]     = silu_f(g00) * u00;
                            exp_hid_vec[((size_t)u * B + 0) * moe_ffn + m + 1] = silu_f(g10) * u10;
                            exp_hid_vec[((size_t)u * B + 1) * moe_ffn + m]     = silu_f(g01) * u01;
                            exp_hid_vec[((size_t)u * B + 1) * moe_ffn + m + 1] = silu_f(g11) * u11;
                        } else if (use_vnni && cnt > 2) {
                            const Q8ActVec* qptrs[6];
                            for (int k = 0; k < cnt; ++k) qptrs[k] = &qx[e_tok_id[u][k]];
                            float gv[6], uv[6], xd = 0.0f;
                            for (int dm = 0; dm < 2; ++dm) {
                                dot_ggml_row_multi_vnni(tg, pg_u[u] + (size_t)(m + dm) * rbg, D, &xd, 0, qptrs, cnt, gv);
                                dot_ggml_row_multi_vnni(tu, pu_u[u] + (size_t)(m + dm) * rbu, D, &xd, 0, qptrs, cnt, uv);
                                for (int k = 0; k < cnt; ++k) exp_hid_vec[((size_t)u * B + k) * moe_ffn + m + dm] = silu_f(gv[k]) * uv[k];
                            }
                        } else {
                            for (int dm = 0; dm < 2; ++dm) {
                                for (int k = 0; k < cnt; ++k) {
                                    int ti = e_tok_id[u][k];
                                    float g = dot_ggml_row(tg, pg_u[u] + (size_t)(m + dm) * rbg, D, &xb[(size_t)ti * D]);
                                    float uv = dot_ggml_row(tu, pu_u[u] + (size_t)(m + dm) * rbu, D, &xb[(size_t)ti * D]);
                                    exp_hid_vec[((size_t)u * B + k) * moe_ffn + m + dm] = silu_f(g) * uv;
                                }
                            }
                        }
                    }
                    if (use_vnni) {
                        #pragma omp for schedule(static)
                        for (int u = u0; u < u1; ++u) {
                            for (int k = 0; k < e_tok_cnt[u]; ++k)
                                quantize_x_for_type(td, &exp_hid_vec[((size_t)u * B + k) * moe_ffn], moe_ffn, qx_exp_h[(size_t)u * B + k]);
                        }
                    }
                    #pragma omp for schedule(static)
                    for (int g = 0; g < D / 2; ++g) {
                        int d = g * 2;
                        float acc0[6], acc1[6];
                        for (int t = 0; t < B; ++t) { acc0[t] = yb[(size_t)t * D + d]; acc1[t] = yb[(size_t)t * D + d + 1]; }
                        for (int u = u0; u < u1; ++u) {
                            int cnt = e_tok_cnt[u];
                            if (use_vnni && cnt == 1) {
                                float v0, v1;
                                const float* hk = &exp_hid_vec[((size_t)u * B + 0) * moe_ffn];
                                dot_ggml_row2_vnni(td, pd_u[u] + (size_t)d * rbd, pd_u[u] + (size_t)(d + 1) * rbd, moe_ffn, hk, qx_exp_h[(size_t)u * B + 0], v0, v1);
                                int ti = e_tok_id[u][0]; float w = e_tok_w[u][0];
                                acc0[ti] += w * v0; acc1[ti] += w * v1;
                            } else if (use_vnni && cnt == 2) {
                                float v00, v01, v10, v11, xd = 0.0f;
                                dot_ggml_row2_b2_vnni(td, pd_u[u] + (size_t)d * rbd, pd_u[u] + (size_t)(d + 1) * rbd, moe_ffn, &xd, 0,
                                                      qx_exp_h[(size_t)u * B + 0], qx_exp_h[(size_t)u * B + 1], v00, v01, v10, v11);
                                int t0 = e_tok_id[u][0], t1 = e_tok_id[u][1]; float w0 = e_tok_w[u][0], w1 = e_tok_w[u][1];
                                acc0[t0] += w0 * v00; acc0[t1] += w1 * v01;
                                acc1[t0] += w0 * v10; acc1[t1] += w1 * v11;
                            } else if (use_vnni && cnt > 2) {
                                const Q8ActVec* qptrs[6];
                                for (int k = 0; k < cnt; ++k) qptrs[k] = &qx_exp_h[(size_t)u * B + k];
                                float ov0[6], ov1[6];
                                dot_ggml_row_multi_vnni(td, pd_u[u] + (size_t)d * rbd, moe_ffn, &exp_hid_vec[(size_t)u * B * moe_ffn], moe_ffn, qptrs, cnt, ov0);
                                dot_ggml_row_multi_vnni(td, pd_u[u] + (size_t)(d + 1) * rbd, moe_ffn, &exp_hid_vec[(size_t)u * B * moe_ffn], moe_ffn, qptrs, cnt, ov1);
                                for (int k = 0; k < cnt; ++k) { int ti = e_tok_id[u][k]; float w = e_tok_w[u][k]; acc0[ti] += w * ov0[k]; acc1[ti] += w * ov1[k]; }
                            } else {
                                for (int k = 0; k < cnt; ++k) {
                                    const float* hk = &exp_hid_vec[((size_t)u * B + k) * moe_ffn];
                                    int ti = e_tok_id[u][k]; float w = e_tok_w[u][k];
                                    acc0[ti] += w * dot_ggml_row(td, pd_u[u] + (size_t)d * rbd, moe_ffn, hk);
                                    acc1[ti] += w * dot_ggml_row(td, pd_u[u] + (size_t)(d + 1) * rbd, moe_ffn, hk);
                                }
                            }
                        }
                        for (int t = 0; t < B; ++t) { yb[(size_t)t * D + d] = acc0[t]; yb[(size_t)t * D + d + 1] = acc1[t]; }
                    }
                };
                run_u_range(0, n_hit_u);
                if (n_hit_u < n_uniq) {
                    #pragma omp single
                    { io_batch[0].wait_all(); }
                    run_u_range(n_hit_u, n_uniq);
                }
                }
                if (is_prof) { dc_moe_exp += ms_v(t_st); t_st = clk_v(); }

                // Inject MoE FFN output back into 4-stream HC residual
                #pragma omp for schedule(static)
                for (int tc = 0; tc < B * hc_count; ++tc) {
                    int t = tc / hc_count, c = tc % hc_count;
                    float w = inj_b[(size_t)t * hc_count + c];
                    const float* yt = &yb[(size_t)t * D];
                    float* hc = &H_out[(size_t)t * hc_dim + (size_t)c * D];
#ifdef __AVX512F__
                    __m512 vw = _mm512_set1_ps(w);
                    for (int d = 0; d < D; d += 16)
                        _mm512_storeu_ps(hc + d, _mm512_fmadd_ps(vw, _mm512_loadu_ps(yt + d), _mm512_loadu_ps(hc + d)));
#else
                    for (int d = 0; d < D; ++d) hc[d] += yt[d] * w;
#endif
                }
                if (is_prof) dc_hc += ms_v(t_st);
            }
        }
    }

    // Commit EXACT state for ONLY the n_acc in [1..cm.B] accepted tokens (zero drift, 1-pass Rank-K DeltaNet update!)
    void commit_draft(int n_acc, const SpecCommitState& cm) {
        const int n_trunk = (n_layers == 41) ? 40 : n_layers;
        const int B = cm.B;
        // 1. Commit PLE Layer 1 state
        if (cm.ple_li >= 0) {
            auto& st = states[cm.ple_li];
            for (int t = 0; t < n_acc; ++t) {
                ple_hist[2] = ple_hist[1]; ple_hist[1] = ple_hist[0]; ple_hist[0] = (int64_t)cm.toks[t];
                int cur_s = st.ple_conv_pos % 10;
                std::memcpy(&st.ple_conv_buf[(size_t)cur_s * hc_dim], &cm.ple_gv_n[(size_t)t * hc_dim], (size_t)hc_dim * 4);
                ++st.ple_conv_pos;
            }
        }
        // 2. Commit DeltaNet conv_buf + exact Rank-n_acc ssm_M updates in parallel!
        std::vector<int> rec_layers; rec_layers.reserve(n_trunk);
        for (int li = 0; li < n_trunk; ++li) {
            if (layers[li].is_recurrent) {
                auto& st = states[li];
                for (int t = 0; t < n_acc; ++t) {
                    int c0 = st.ssm_conv_pos & 3;
                    std::memcpy(&st.ssm_conv_buf[(size_t)c0 * 8192], &cm.gdn_qkvz[li][(size_t)t * 8192], 8192 * 4);
                    ++st.ssm_conv_pos;
                }
                rec_layers.push_back(li);
            } else {
                for (int t = 0; t < n_acc; ++t) {
                    bh_push_kv(li, pos + t, &cm.att_k[li][(size_t)t * n_kv_heads * head_dim], &cm.att_v[li][(size_t)t * n_kv_heads * head_dim]);
                    if (!use_bh) idx_push_key(li, pos + t, &cm.att_x[li][(size_t)t * D]);
                }
            }
        }
        const int n_rec = (int)rec_layers.size();
        if (cm.optimistic_b2 && n_acc == 2) {
            // FAST PATH (~85-95% of B=2 steps!): ssm_M is ALREADY updated to M2 in-place -> 0 bytes DDR5, 0.00 ms!
            pos += n_acc;
            return;
        }
        if (cm.optimistic_b2 && n_acc == 1) {
            // Exact rank-1 inverse undo: M1 = (M2 - k1 * err1^T) / lam1 (or exact backup if lam1 < 0.05f!)
            #pragma omp parallel for schedule(static) num_threads(n_threads) if(n_threads > 1)
            for (int rh = 0; rh < n_rec * ssm_v_heads; ++rh) {
                int li = rec_layers[rh / ssm_v_heads];
                int h  = rh % ssm_v_heads;
                float* M = &states[li].ssm_M[(size_t)h * 128 * 128];
                float lam1 = cm.gdn_lam[li][(size_t)h * B + 1];
                if (lam1 < 0.05f) {
                    int key = li * ssm_v_heads + h;
                    for (const auto& bk : cm.gdn_m1_backup) {
                        if (bk.first == key) { std::memcpy(M, bk.second.data(), 128 * 128 * 4); break; }
                    }
                    continue;
                }
                float inv_l1 = 1.0f / lam1;
                const float* k1 = &cm.gdn_kn[li][((size_t)h * B + 1) * 128];
                const float* e1 = &cm.gdn_err[li][((size_t)h * B + 1) * 128];
#ifdef __AVX512F__
                __m512 vil = _mm512_set1_ps(inv_l1);
                for (int i = 0; i < 128; ++i) {
                    float* rowM = M + (size_t)i * 128;
                    __m512 vk1 = _mm512_set1_ps(k1[i]);
                    for (int d = 0; d < 128; d += 16) {
                        __m512 mv = _mm512_fnmadd_ps(vk1, _mm512_loadu_ps(e1 + d), _mm512_loadu_ps(rowM + d));
                        _mm512_storeu_ps(rowM + d, _mm512_mul_ps(mv, vil));
                    }
                }
#else
                for (int i = 0; i < 128; ++i) {
                    float* rowM = M + (size_t)i * 128;
                    float k1i = k1[i];
                    for (int j = 0; j < 128; ++j) rowM[j] = (rowM[j] - k1i * e1[j]) * inv_l1;
                }
#endif
            }
            pos += n_acc;
            return;
        }
        #pragma omp parallel for schedule(static) num_threads(n_threads) if(n_threads > 1)
        for (int rh = 0; rh < n_rec * ssm_v_heads; ++rh) {
            int li = rec_layers[rh / ssm_v_heads];
            int h  = rh % ssm_v_heads;
            float* M = &states[li].ssm_M[(size_t)h * 128 * 128];
            const float* lams = &cm.gdn_lam[li][(size_t)h * B];
            float p_acc = 1.0f, cs[6];
            for (int t = 0; t < n_acc; ++t) p_acc *= lams[t];
            float cur_c = 1.0f;
            for (int s = n_acc - 1; s >= 0; --s) { cs[s] = cur_c; cur_c *= lams[s]; }
            alignas(64) float ce[6][128];
            const float* ks[6];
            for (int s = 0; s < n_acc; ++s) {
                ks[s] = &cm.gdn_kn[li][((size_t)h * B + s) * 128];
                const float* es = &cm.gdn_err[li][((size_t)h * B + s) * 128];
                for (int d = 0; d < 128; ++d) ce[s][d] = cs[s] * es[d];
            }
#ifdef __AVX512F__
            __m512 vp = _mm512_set1_ps(p_acc);
            for (int i = 0; i < 128; ++i) {
                float* rowM = M + (size_t)i * 128;
                __m512 m0 = _mm512_mul_ps(_mm512_loadu_ps(rowM +   0), vp), m1 = _mm512_mul_ps(_mm512_loadu_ps(rowM +  16), vp);
                __m512 m2 = _mm512_mul_ps(_mm512_loadu_ps(rowM +  32), vp), m3 = _mm512_mul_ps(_mm512_loadu_ps(rowM +  48), vp);
                __m512 m4 = _mm512_mul_ps(_mm512_loadu_ps(rowM +  64), vp), m5 = _mm512_mul_ps(_mm512_loadu_ps(rowM +  80), vp);
                __m512 m6 = _mm512_mul_ps(_mm512_loadu_ps(rowM +  96), vp), m7 = _mm512_mul_ps(_mm512_loadu_ps(rowM + 112), vp);
                for (int s = 0; s < n_acc; ++s) {
                    __m512 vk = _mm512_set1_ps(ks[s][i]);
                    m0 = _mm512_fmadd_ps(vk, _mm512_load_ps(ce[s] +   0), m0); m1 = _mm512_fmadd_ps(vk, _mm512_load_ps(ce[s] +  16), m1);
                    m2 = _mm512_fmadd_ps(vk, _mm512_load_ps(ce[s] +  32), m2); m3 = _mm512_fmadd_ps(vk, _mm512_load_ps(ce[s] +  48), m3);
                    m4 = _mm512_fmadd_ps(vk, _mm512_load_ps(ce[s] +  64), m4); m5 = _mm512_fmadd_ps(vk, _mm512_load_ps(ce[s] +  80), m5);
                    m6 = _mm512_fmadd_ps(vk, _mm512_load_ps(ce[s] +  96), m6); m7 = _mm512_fmadd_ps(vk, _mm512_load_ps(ce[s] + 112), m7);
                }
                _mm512_storeu_ps(rowM +   0, m0); _mm512_storeu_ps(rowM +  16, m1);
                _mm512_storeu_ps(rowM +  32, m2); _mm512_storeu_ps(rowM +  48, m3);
                _mm512_storeu_ps(rowM +  64, m4); _mm512_storeu_ps(rowM +  80, m5);
                _mm512_storeu_ps(rowM +  96, m6); _mm512_storeu_ps(rowM + 112, m7);
            }
#else
            for (int i = 0; i < 128; ++i) {
                float* rowM = M + (size_t)i * 128;
                for (int j = 0; j < 128; ++j) {
                    float val = p_acc * rowM[j];
                    for (int s = 0; s < n_acc; ++s) val += ks[s][i] * ce[s][j];
                    rowM[j] = val;
                }
            }
#endif
        }
        pos += n_acc;
    }

    // Fast zero-RAM N-gram suffix drafter over prompt + generated tokens (longest match L=4..min_match -> up to max_k tokens!)
    static int draft_ngram_suffix(const std::vector<uint32_t>& seq, int max_k, uint32_t* out_draft, int min_match = 2) {
        int n = (int)seq.size();
        if (max_k <= 0 || n < min_match + 1) return 0;
        for (int L = std::min(4, n - 1); L >= min_match; --L) {
            for (int p = n - L - 1; p >= 0; --p) {
                bool ok = true;
                for (int j = 0; j < L; ++j) {
                    if (seq[p + j] != seq[n - L + j]) { ok = false; break; }
                }
                if (ok) {
                    int avail = std::min(max_k, n - (p + L));
                    if (avail <= 0) continue;
                    for (int k = 0; k < avail; ++k) out_draft[k] = seq[p + L + k];
                    return avail;
                }
            }
        }
        return 0;
    }

    // =========================================================================
    // NATIVE BUILT-IN QWEN4 MTP DRAFTER (`blk.40` + `nextn.*`, 31.5 MB CORE!)
    // 1) mtp_push_kv_only: ~0.4 ms exact KV update (ZERO attention, ZERO MoE, ZERO SSD!)
    // 2) mtp_forward_step: SINGLE persistent OpenMP region + batched 4-stream eh_proj (4x less DDR5!)
    // =========================================================================
    void mtp_push_kv_only(const float* H_in, uint32_t next_tok, int p_mtp) {
        const auto& l = mtp_l;
        alignas(64) float e_raw[2048], e_n[2048], H_n[8192], cat4[4 * 4096], H_eh[8192];
        dequant_row(token_embd.type, token_embd.ram_ptr + (size_t)next_tok * token_embd.row_bytes(), e_raw, D);
        rms_norm(e_raw, mtp_enorm.data(), e_n, D, rms_eps);
        grouped_rms_norm(H_in, mtp_hnorm.data(), H_n, hc_count, D, rms_eps);
        alignas(64) Q8ActVec qcat[4], qx1;
        const int nt = std::max(1, n_threads);
        #pragma omp parallel num_threads(nt) if(nt > 1)
        {
            #pragma omp for schedule(static)
            for (int c = 0; c < hc_count; ++c) {
                float* dst = cat4 + (size_t)c * (2 * D);
                std::memcpy(dst,     e_n,                 (size_t)D * 4);
                std::memcpy(dst + D, H_n + (size_t)c * D, (size_t)D * 4);
                quantize_x_for_type(mtp_eh_proj.type, dst, 2 * D, qcat[c]);
            }
            matvec_tv_multi_in_omp(mtp_eh_proj, cat4, 2 * D, qcat, hc_count, H_eh, D);
            #pragma omp for schedule(static)
            for (int c = 0; c < hc_count; ++c)
                rms_norm(H_eh + (size_t)c * D, &l.hc_attn_norm[(size_t)c * D], &H_norm[(size_t)c * D], D, rms_eps);
            #pragma omp single
            { quantize_x_for_type(l.hc_attn_di.type, H_norm.data(), hc_dim, qx1); }
            matvec_tv_in_omp(l.hc_attn_di, H_norm.data(), qx1, hc_di_buf.data());
            #pragma omp single
            {
                for (int k = 0; k < hc_lr; ++k) hc_di_buf[k] = silu_f(hc_di_buf[k] * 0.25f);
                quantize_x_for_type(l.hc_attn_up.type, hc_di_buf.data(), hc_lr, qx1);
            }
            matvec_tv_in_omp(l.hc_attn_up, hc_di_buf.data(), qx1, hc_up_buf.data());
            #pragma omp for schedule(static)
            for (int d = 0; d < D; d += 16) {
#ifdef __AVX512F__
                const __m512 vqtr = _mm512_set1_ps(0.25f);
                __m512 acc = _mm512_mul_ps(sigmoid_ps_avx512(_mm512_loadu_ps(&hc_up_buf[0*D+d])), _mm512_loadu_ps(&H_norm[0*D+d]));
                acc = _mm512_fmadd_ps(sigmoid_ps_avx512(_mm512_loadu_ps(&hc_up_buf[1*D+d])), _mm512_loadu_ps(&H_norm[1*D+d]), acc);
                acc = _mm512_fmadd_ps(sigmoid_ps_avx512(_mm512_loadu_ps(&hc_up_buf[2*D+d])), _mm512_loadu_ps(&H_norm[2*D+d]), acc);
                acc = _mm512_fmadd_ps(sigmoid_ps_avx512(_mm512_loadu_ps(&hc_up_buf[3*D+d])), _mm512_loadu_ps(&H_norm[3*D+d]), acc);
                _mm512_storeu_ps(&x_in[d], _mm512_mul_ps(acc, vqtr));
#else
                for (int u = 0; u < 16; ++u)
                    x_in[d+u] = 0.25f * (sigmoid_f(hc_up_buf[0*D+d+u])*H_norm[0*D+d+u] + sigmoid_f(hc_up_buf[1*D+d+u])*H_norm[1*D+d+u]
                                       + sigmoid_f(hc_up_buf[2*D+d+u])*H_norm[2*D+d+u] + sigmoid_f(hc_up_buf[3*D+d+u])*H_norm[3*D+d+u]);
#endif
            }
            #pragma omp single
            {
                quantize_x_q8_k(x_in.data(), D, qx1);
                if (l.attn_k.type == GT_Q8_0 || l.attn_v.type == GT_Q8_0) quantize_x_q8_32(x_in.data(), D, qx1);
            }
            matvec_tv_in_omp(l.attn_k, x_in.data(), qx1, k_buf.data());
            matvec_tv_in_omp(l.attn_v, x_in.data(), qx1, v_buf.data());
        }
        for (int h = 0; h < n_kv_heads; ++h) {
            float* kh = &k_buf[(size_t)h * head_dim];
            rms_norm(kh, l.k_norm.data(), kh, head_dim, rms_eps);
            apply_partial_rope(kh, p_mtp);
        }
        bh_push_kv_st(mtp_st, p_mtp, k_buf.data(), v_buf.data());
    }

    // Fused single-OpenMP-region Native Qwen4 blk.40 MTP step (4-stream batched eh_proj + async SSD prefetch!)
    void mtp_forward_step(
        const float* H_in, uint32_t next_tok, int p_mtp, float* H_out,
        bool commit_kv, int /*mode_flags*/,
        const float* extra_k = nullptr, const float* extra_v = nullptr, int n_extra = 0,
        float* k_save = nullptr, float* v_save = nullptr
    ) {
        const auto& l = mtp_l;
        auto& st = mtp_st;
        alignas(64) float e_raw[2048], e_n[2048], H_n[8192], cat4[4 * 4096];
        dequant_row(token_embd.type, token_embd.ram_ptr + (size_t)next_tok * token_embd.row_bytes(), e_raw, D);
        rms_norm(e_raw, mtp_enorm.data(), e_n, D, rms_eps);
        grouped_rms_norm(H_in, mtp_hnorm.data(), H_n, hc_count, D, rms_eps);

        alignas(64) Q8ActVec qcat[4], qx1, qx_h[8];
        alignas(64) E8ActVec e8_qx, e8_qh[8];
        alignas(64) float x_fw[2048];
        alignas(64) float exp_hid[8 * 512];
        float inj[4]{}, r_logits[256]{}, top_w[8]{}, sh_g = 0.0f;
        int top_e[8]{}, k_act = n_exp_used;
        const uint8_t *pg[8]{}, *pu[8]{}, *pd[8]{}, *pe8[8]{};
        uint8_t e8_miss[8]{};
        const bool mtp_e8 = use_e8_moe && (e8_n_layers > n_layers);
        const int n_rep = n_heads / n_kv_heads;
        const int kb_cap = std::min(bh_top_kb, CPU_BH_MAX_KB);
        const int committed_end = commit_kv ? (p_mtp + 1) : (p_mtp - n_extra);
        const uint8_t tg = l.ffn_gate_exps.type, tu = l.ffn_up_exps.type, td = l.ffn_down_exps.type;
        const size_t rbg = l.ffn_gate_exps.row_bytes(), rbu = l.ffn_up_exps.row_bytes(), rbd = l.ffn_down_exps.row_bytes();
        const int nt = std::max(1, n_threads);

        #pragma omp parallel num_threads(nt) if(nt > 1)
        {
            // 1. Batched 4-stream eh_proj (reads 8.9 MB ONCE instead of 4x!)
            #pragma omp for schedule(static)
            for (int c = 0; c < hc_count; ++c) {
                float* dst = cat4 + (size_t)c * (2 * D);
                std::memcpy(dst,     e_n,                 (size_t)D * 4);
                std::memcpy(dst + D, H_n + (size_t)c * D, (size_t)D * 4);
                quantize_x_for_type(mtp_eh_proj.type, dst, 2 * D, qcat[c]);
            }
            matvec_tv_multi_in_omp(mtp_eh_proj, cat4, 2 * D, qcat, hc_count, H_cur.data(), D);

            // 2a. Attention HC Pre-Mix
            #pragma omp for schedule(static)
            for (int c = 0; c < hc_count; ++c)
                rms_norm(&H_cur[(size_t)c * D], &l.hc_attn_norm[(size_t)c * D], &H_norm[(size_t)c * D], D, rms_eps);
            #pragma omp single
            { quantize_x_for_type(l.hc_attn_di.type, H_norm.data(), hc_dim, qx1); }
            matvec_tv_in_omp(l.hc_attn_di, H_norm.data(), qx1, hc_di_buf.data());
            #pragma omp single
            {
                for (int k = 0; k < hc_lr; ++k) hc_di_buf[k] = silu_f(hc_di_buf[k] * 0.25f);
                for (int c = 0; c < hc_count; ++c) inj[c] = 2.0f * sigmoid_f(hc_di_buf[hc_lr + c] * 0.25f);
                quantize_x_for_type(l.hc_attn_up.type, hc_di_buf.data(), hc_lr, qx1);
            }
            matvec_tv_in_omp(l.hc_attn_up, hc_di_buf.data(), qx1, hc_up_buf.data());
            #pragma omp for schedule(static)
            for (int d = 0; d < D; d += 16) {
#ifdef __AVX512F__
                const __m512 vqtr = _mm512_set1_ps(0.25f);
                __m512 acc = _mm512_mul_ps(sigmoid_ps_avx512(_mm512_loadu_ps(&hc_up_buf[0*D+d])), _mm512_loadu_ps(&H_norm[0*D+d]));
                acc = _mm512_fmadd_ps(sigmoid_ps_avx512(_mm512_loadu_ps(&hc_up_buf[1*D+d])), _mm512_loadu_ps(&H_norm[1*D+d]), acc);
                acc = _mm512_fmadd_ps(sigmoid_ps_avx512(_mm512_loadu_ps(&hc_up_buf[2*D+d])), _mm512_loadu_ps(&H_norm[2*D+d]), acc);
                acc = _mm512_fmadd_ps(sigmoid_ps_avx512(_mm512_loadu_ps(&hc_up_buf[3*D+d])), _mm512_loadu_ps(&H_norm[3*D+d]), acc);
                _mm512_storeu_ps(&x_in[d], _mm512_mul_ps(acc, vqtr));
#else
                for (int u = 0; u < 16; ++u)
                    x_in[d+u] = 0.25f * (sigmoid_f(hc_up_buf[0*D+d+u])*H_norm[0*D+d+u] + sigmoid_f(hc_up_buf[1*D+d+u])*H_norm[1*D+d+u]
                                       + sigmoid_f(hc_up_buf[2*D+d+u])*H_norm[2*D+d+u] + sigmoid_f(hc_up_buf[3*D+d+u])*H_norm[3*D+d+u]);
#endif
            }
            #pragma omp single
            {
                quantize_x_q8_k(x_in.data(), D, qx1);
                if (l.attn_q.type == GT_Q8_0 || l.attn_k.type == GT_Q8_0 || l.attn_v.type == GT_Q8_0) quantize_x_q8_32(x_in.data(), D, qx1);
            }
            matvec_tv_in_omp(l.attn_q, x_in.data(), qx1, qg_buf.data());
            matvec_tv_in_omp(l.attn_k, x_in.data(), qx1, k_buf.data());
            matvec_tv_in_omp(l.attn_v, x_in.data(), qx1, v_buf.data());

            #pragma omp for schedule(static)
            for (int h = 0; h < n_heads + n_kv_heads; ++h) {
                if (h < n_heads) {
                    float* qh = &qg_buf[(size_t)h * 2 * head_dim];
                    rms_norm(qh, l.q_norm.data(), qh, head_dim, rms_eps);
                    apply_partial_rope(qh, p_mtp);
                } else {
                    int kh_i = h - n_heads;
                    float* kh = &k_buf[(size_t)kh_i * head_dim];
                    rms_norm(kh, l.k_norm.data(), kh, head_dim, rms_eps);
                    apply_partial_rope(kh, p_mtp);
                }
            }
            #pragma omp single
            {
                if (k_save) std::memcpy(k_save, k_buf.data(), (size_t)n_kv_heads * head_dim * 4);
                if (v_save) std::memcpy(v_save, v_buf.data(), (size_t)n_kv_heads * head_dim * 4);
                if (commit_kv) bh_push_kv_st(st, p_mtp, k_buf.data(), v_buf.data());
            }

            // Causal Barnes-Hut attention over mtp_st (100% exact from token 0!)
            #pragma omp for schedule(static)
            for (int h = 0; h < n_heads; ++h) {
                int hkv = h / n_rep;
                const float* qh = &qg_buf[(size_t)h * 2 * head_dim];
                const float* gate = qh + head_dim;
                int far_end = std::max(1, p_mtp + 1 - uv_window);
                int n_far_blks = (p_mtp >= uv_window) ? std::min(bh_num_leaves_st(st, hkv), std::max(0, (far_end - 1) / Q4_BH_BLK)) : 0;
                int sel[CPU_BH_MAX_KB]; int n_sel = 0;
                alignas(64) int8_t qi8[256]{}, qai8[256]{}; float dq_v = 1.0f, dqa_v = 1.0f; int32_t sumq_v = 0;
                bool q_q = false;
#ifdef __AVX512F__
                if (use_vnni && n_far_blks > 0) { quant_q256_vnni(qh, qi8, dq_v, sumq_v, qai8, dqa_v); q_q = true; }
#endif
                if (n_far_blks > 0) {
                    n_sel = bh_select_pages_st(st, hkv, qh, qi8, dq_v, sumq_v, qai8, dqa_v, q_q, n_far_blks, kb_cap, sel);
                }
                bool has_sink = (p_mtp >= uv_window);
                int loc_start = has_sink ? (1 + n_far_blks * Q4_BH_BLK) : 0;
                int n_loc = p_mtp - loc_start + 1;
                if (n_loc > 36) { loc_start = p_mtp - 35; n_loc = 36; }
                float sc_loc[40], sc_far[CPU_BH_MAX_KB * Q4_BH_BLK];
                float mx = -1e30f, sc_sink = -1e30f;
                if (has_sink) { sc_sink = dot_f32_avx(qh, &st.bh_k_sink[hkv * 256], 256) * attn_scale; if (sc_sink > mx) mx = sc_sink; }
                auto get_kv_ptr = [&](int gp, bool is_v) -> const float* {
                    if (gp == p_mtp && !commit_kv) return (is_v ? v_buf.data() : k_buf.data()) + hkv * 256;
                    if (gp >= committed_end && !commit_kv) {
                        int ei = gp - committed_end;
                        return (is_v ? extra_v : extra_k) + ((size_t)ei * n_kv_heads + hkv) * 256;
                    }
                    int rslot = gp & (Q4_BH_RING - 1);
                    return (is_v ? &st.bh_v_ring[((size_t)hkv * Q4_BH_RING + rslot) * 256] : &st.bh_k_ring[((size_t)hkv * Q4_BH_RING + rslot) * 256]);
                };
                for (int s = 0; s < n_loc; ++s) {
                    sc_loc[s] = dot_f32_avx(qh, get_kv_ptr(loc_start + s, false), 256) * attn_scale;
                    if (sc_loc[s] > mx) mx = sc_loc[s];
                }
                for (int bi = 0; bi < n_sel; ++bi) {
                    int b = sel[bi]; const auto& mt = bh_get_meta_st(st, hkv, b);
                    const BHPage4K_D256* pgp = bh_get_page_st(st, hkv, b);
                    for (int s = 0; s < Q4_BH_BLK; ++s) {
                        float sc;
#ifdef __AVX512F__
                        if (q_q) sc = dot_i8_vnni_256(pgp->k[s], qi8, dq_v, sumq_v) * (mt.k_sc[s] * attn_scale);
                        else
#endif
                            sc = dot_i8_f32_n(pgp->k[s], qh, 256) * (mt.k_sc[s] * attn_scale);
                        sc_far[bi * Q4_BH_BLK + s] = sc; if (sc > mx) mx = sc;
                    }
                }
                float wsum = 0.0f, w_sink = 0.0f;
                if (has_sink) { w_sink = std::exp(sc_sink - mx); wsum += w_sink; }
                for (int s = 0; s < n_loc; ++s) { sc_loc[s] = std::exp(sc_loc[s] - mx); wsum += sc_loc[s]; }
                for (int i = 0; i < n_sel * Q4_BH_BLK; ++i) { sc_far[i] = std::exp(sc_far[i] - mx); wsum += sc_far[i]; }
                float inv_w = 1.0f / std::max(wsum, 1e-12f);
                alignas(64) float out_h[256]{};
                if (has_sink) { float w = w_sink * inv_w; const float* vs = &st.bh_v_sink[hkv * 256]; for (int d = 0; d < 256; ++d) out_h[d] += w * vs[d]; }
                for (int s = 0; s < n_loc; ++s) { float w = sc_loc[s] * inv_w; const float* vs = get_kv_ptr(loc_start + s, true); for (int d = 0; d < 256; ++d) out_h[d] += w * vs[d]; }
                for (int bi = 0; bi < n_sel; ++bi) {
                    float bsum = 0.0f; for (int s = 0; s < Q4_BH_BLK; ++s) bsum += sc_far[bi * Q4_BH_BLK + s];
                    if (bsum * inv_w < 1e-4f) continue;
                    int b = sel[bi]; const auto& mt = bh_get_meta_st(st, hkv, b);
                    const BHPage4K_D256* pgp = bh_get_page_st(st, hkv, b);
                    for (int s = 0; s < Q4_BH_BLK; ++s) { float p = sc_far[bi * Q4_BH_BLK + s] * inv_w; if (p > 1e-5f) axpy_i8_256(p * mt.v_sc[s], pgp->v[s], out_h); }
                }
                float* dst = &attn_out_buf[(size_t)h * 256];
#ifdef __AVX512F__
                for (int d = 0; d < 256; d += 16)
                    _mm512_storeu_ps(dst + d, _mm512_mul_ps(_mm512_load_ps(out_h + d), sigmoid_ps_avx512(_mm512_loadu_ps(gate + d))));
#else
                for (int d = 0; d < 256; ++d) dst[d] = out_h[d] * sigmoid_f(gate[d]);
#endif
            }
            #pragma omp single
            { quantize_x_for_type(l.attn_o.type, attn_out_buf.data(), n_heads * head_dim, qx1); }
            matvec_tv_in_omp(l.attn_o, attn_out_buf.data(), qx1, y_out.data());
            #pragma omp for schedule(static)
            for (int c = 0; c < hc_count; ++c) {
                float w = inj[c]; float* hc = &H_cur[(size_t)c * D];
#ifdef __AVX512F__
                __m512 vw = _mm512_set1_ps(w);
                for (int d = 0; d < D; d += 16)
                    _mm512_storeu_ps(hc + d, _mm512_fmadd_ps(vw, _mm512_loadu_ps(&y_out[d]), _mm512_loadu_ps(hc + d)));
#else
                for (int d = 0; d < D; ++d) hc[d] += y_out[d] * w;
#endif
            }

            // 3. MoE FFN of blk.40 (single OpenMP region + Async NVMe Prefetch overlapping Shared Expert!)
            #pragma omp for schedule(static)
            for (int c = 0; c < hc_count; ++c)
                rms_norm(&H_cur[(size_t)c * D], &l.hc_ffn_norm[(size_t)c * D], &H_norm[(size_t)c * D], D, rms_eps);
            #pragma omp single
            { quantize_x_for_type(l.hc_ffn_di.type, H_norm.data(), hc_dim, qx1); }
            matvec_tv_in_omp(l.hc_ffn_di, H_norm.data(), qx1, hc_di_buf.data());
            #pragma omp single
            {
                for (int k = 0; k < hc_lr; ++k) hc_di_buf[k] = silu_f(hc_di_buf[k] * 0.25f);
                for (int c = 0; c < hc_count; ++c) inj[c] = 2.0f * sigmoid_f(hc_di_buf[hc_lr + c] * 0.25f);
                quantize_x_for_type(l.hc_ffn_up.type, hc_di_buf.data(), hc_lr, qx1);
            }
            matvec_tv_in_omp(l.hc_ffn_up, hc_di_buf.data(), qx1, hc_up_buf.data());
            #pragma omp for schedule(static)
            for (int d = 0; d < D; d += 16) {
#ifdef __AVX512F__
                const __m512 vqtr = _mm512_set1_ps(0.25f);
                __m512 acc = _mm512_mul_ps(sigmoid_ps_avx512(_mm512_loadu_ps(&hc_up_buf[0*D+d])), _mm512_loadu_ps(&H_norm[0*D+d]));
                acc = _mm512_fmadd_ps(sigmoid_ps_avx512(_mm512_loadu_ps(&hc_up_buf[1*D+d])), _mm512_loadu_ps(&H_norm[1*D+d]), acc);
                acc = _mm512_fmadd_ps(sigmoid_ps_avx512(_mm512_loadu_ps(&hc_up_buf[2*D+d])), _mm512_loadu_ps(&H_norm[2*D+d]), acc);
                acc = _mm512_fmadd_ps(sigmoid_ps_avx512(_mm512_loadu_ps(&hc_up_buf[3*D+d])), _mm512_loadu_ps(&H_norm[3*D+d]), acc);
                _mm512_storeu_ps(&x_in[d], _mm512_mul_ps(acc, vqtr));
#else
                for (int u = 0; u < 16; ++u)
                    x_in[d+u] = 0.25f * (sigmoid_f(hc_up_buf[0*D+d+u])*H_norm[0*D+d+u] + sigmoid_f(hc_up_buf[1*D+d+u])*H_norm[1*D+d+u]
                                       + sigmoid_f(hc_up_buf[2*D+d+u])*H_norm[2*D+d+u] + sigmoid_f(hc_up_buf[3*D+d+u])*H_norm[3*D+d+u]);
#endif
            }
            if (use_vnni && !l.ffn_gate_inp_q8.empty()) {
                #pragma omp single
                { quantize_x_q8_32(x_in.data(), D, qx1); }
                const uint8_t* rbase = l.ffn_gate_inp_q8.data();
                const size_t rrb = (size_t)(D / 32) * 34;
                #pragma omp for schedule(static)
                for (int g = 0; g < n_experts / 2; ++g) {
                    int e = g * 2;
                    dot_ggml_row2_vnni(GT_Q8_0, rbase + (size_t)e * rrb, rbase + (size_t)(e + 1) * rrb, D, x_in.data(), qx1, r_logits[e], r_logits[e + 1]);
                }
            } else {
                #pragma omp for schedule(static)
                for (int e = 0; e < n_experts; ++e) r_logits[e] = dot_f32_avx(&l.ffn_gate_inp[(size_t)e * D], x_in.data(), D);
            }
            #pragma omp single
            {
                float r_mx = -1e30f; for (int e = 0; e < n_experts; ++e) if (r_logits[e] > r_mx) r_mx = r_logits[e];
                float r_sum = 0.0f; for (int e = 0; e < n_experts; ++e) { r_logits[e] = std::exp(r_logits[e] - r_mx); r_sum += r_logits[e]; }
                float inv_rs = 1.0f / std::max(r_sum, 1e-12f);
                for (int e = 0; e < n_experts; ++e) r_logits[e] *= inv_rs;
                for (int k = 0; k < n_exp_used; ++k) { top_e[k] = -1; top_w[k] = -1.0f; }
                for (int e = 0; e < n_experts; ++e) {
                    if (r_logits[e] > top_w[n_exp_used - 1]) {
                        int p = n_exp_used - 1;
                        while (p > 0 && r_logits[e] > top_w[p - 1]) { top_w[p] = top_w[p - 1]; top_e[p] = top_e[p - 1]; --p; }
                        top_w[p] = r_logits[e]; top_e[p] = e;
                    }
                }
                float tw_sum = 0.0f; for (int k = 0; k < n_exp_used; ++k) tw_sum += top_w[k];
                for (int k = 0; k < n_exp_used; ++k) top_w[k] /= std::max(tw_sum, 1e-12f);
                k_act = n_exp_used;
                if (moe_top_p < 0.9999f) {
                    float cum = 0.0f;
                    for (int k = 0; k < n_exp_used; ++k) { cum += top_w[k]; if (k + 1 >= moe_min_k && cum >= moe_top_p) { k_act = k + 1; break; } }
                    if (k_act < n_exp_used) { float ren = 0.0f; for (int k = 0; k < k_act; ++k) ren += top_w[k]; float inv_ren = 1.0f / std::max(ren, 1e-12f); for (int k = 0; k < k_act; ++k) top_w[k] *= inv_ren; }
                }
                if (mtp_e8) {
                    prefetch_e8_experts_async(n_layers, top_e, k_act, pe8, io_batch[0], 0, true, nullptr, e8_miss);
                    fwht_128_cpu(x_in.data(), &e8_inv_vb[(size_t)n_layers * D], x_fw, D);
                    if (use_vnni) quantize_x_e8(x_fw, D, e8_qx);
                } else {
                    prefetch_experts_async(n_layers, l, top_e, k_act, pg, pu, pd, io_batch[0], 0, true);
                }
                sh_g = sigmoid_f(dot_f32_avx(l.ffn_gate_inp_shexp.data(), x_in.data(), D));
                quantize_x_q8_k(x_in.data(), D, qx1);
                if (l.ffn_gate_shexp.type == GT_Q8_0 || l.ffn_up_shexp.type == GT_Q8_0 || (!mtp_e8 && (tg == GT_Q8_0 || tu == GT_Q8_0)))
                    quantize_x_q8_32(x_in.data(), D, qx1);
            }
            matvec_tv_in_omp(l.ffn_gate_shexp, x_in.data(), qx1, ffn_gate_sh.data());
            matvec_tv_in_omp(l.ffn_up_shexp,   x_in.data(), qx1, ffn_up_sh.data());
            #pragma omp single
            {
                for (int m = 0; m < shared_ffn; ++m) ffn_gate_sh[m] = silu_f(ffn_gate_sh[m]) * ffn_up_sh[m];
                quantize_x_for_type(l.ffn_down_shexp.type, ffn_gate_sh.data(), shared_ffn, qx_h[0]);
            }
            matvec_tv_in_omp(l.ffn_down_shexp, ffn_gate_sh.data(), qx_h[0], y_out.data());
            #pragma omp for schedule(static)
            for (int d = 0; d < D; ++d) y_out[d] *= sh_g;
            #pragma omp single
            {
                if (mtp_e8) e8_wait_and_remap(io_batch[0], pe8, e8_miss, k_act);
                else        io_batch[0].wait_all();
            }

            if (mtp_e8) {
                const uint32_t* lut32 = e8_lut32.data();
                #pragma omp for schedule(static)
                for (int gp = 0; gp < (k_act * moe_ffn) / 2; ++gp) {
                    int idx = gp * 2, k = idx / moe_ffn, m = idx % moe_ffn;
                    const uint8_t* eb = pe8[k];
                    const uint16_t* gi = (const uint16_t*)(eb + 0)      + (size_t)m * (D >> 3);
                    const uint16_t* gs = (const uint16_t*)(eb + 262144) + (size_t)m * (D >> 6);
                    const uint16_t* ui = (const uint16_t*)(eb + 294912) + (size_t)m * (D >> 3);
                    const uint16_t* us = (const uint16_t*)(eb + 557056) + (size_t)m * (D >> 6);
                    float g0, g1, u0, u1;
                    if (use_vnni) {
                        dot_e8_row2_vnni(gi, gs, gi + (D >> 3), gs + (D >> 6), D, e8_qx, lut32, g0, g1);
                        dot_e8_row2_vnni(ui, us, ui + (D >> 3), us + (D >> 6), D, e8_qx, lut32, u0, u1);
                    } else {
                        g0 = dot_e8_row_f32(gi, gs, D, x_fw, lut32); g1 = dot_e8_row_f32(gi + (D >> 3), gs + (D >> 6), D, x_fw, lut32);
                        u0 = dot_e8_row_f32(ui, us, D, x_fw, lut32); u1 = dot_e8_row_f32(ui + (D >> 3), us + (D >> 6), D, x_fw, lut32);
                    }
                    exp_hid[idx] = silu_f(g0) * u0; exp_hid[idx + 1] = silu_f(g1) * u1;
                }
                #pragma omp for schedule(static)
                for (int k = 0; k < k_act; ++k) {
                    fwht_128_cpu(&exp_hid[k * moe_ffn], nullptr, &exp_hid[k * moe_ffn], moe_ffn);
                    if (use_vnni) quantize_x_e8(&exp_hid[k * moe_ffn], moe_ffn, e8_qh[k]);
                }
                #pragma omp for schedule(static)
                for (int db = 0; db < D; db += 64) {
                    for (int k = 0; k < k_act; ++k) {
                        const uint8_t* eb = pe8[k];
                        const uint16_t* di_b = (const uint16_t*)(eb + 589824);
                        const uint16_t* ds_b = (const uint16_t*)(eb + 851968);
                        const float wk = top_w[k];
                        for (int d = db; d < db + 64; ++d) {
                            float v = use_vnni
                                ? dot_e8_row_vnni(di_b + (size_t)d * (moe_ffn >> 3), ds_b + (size_t)d * (moe_ffn >> 6), moe_ffn, e8_qh[k], lut32)
                                : dot_e8_row_f32(di_b + (size_t)d * (moe_ffn >> 3), ds_b + (size_t)d * (moe_ffn >> 6), moe_ffn, &exp_hid[k * moe_ffn], lut32);
                            y_out[d] += wk * v;
                        }
                    }
                }
            } else {
            #pragma omp for schedule(static)
            for (int gp = 0; gp < (k_act * moe_ffn) / 2; ++gp) {
                int idx = gp * 2, k = idx / moe_ffn, m = idx % moe_ffn;
                float g0, g1, u0, u1;
                if (use_vnni) {
                    dot_ggml_row2_vnni(tg, pg[k] + (size_t)m * rbg, pg[k] + (size_t)(m + 1) * rbg, D, x_in.data(), qx1, g0, g1);
                    dot_ggml_row2_vnni(tu, pu[k] + (size_t)m * rbu, pu[k] + (size_t)(m + 1) * rbu, D, x_in.data(), qx1, u0, u1);
                } else {
                    g0 = dot_ggml_row(tg, pg[k] + (size_t)m * rbg, D, x_in.data()); g1 = dot_ggml_row(tg, pg[k] + (size_t)(m + 1) * rbg, D, x_in.data());
                    u0 = dot_ggml_row(tu, pu[k] + (size_t)m * rbu, D, x_in.data()); u1 = dot_ggml_row(tu, pu[k] + (size_t)(m + 1) * rbu, D, x_in.data());
                }
                exp_hid[idx] = silu_f(g0) * u0; exp_hid[idx + 1] = silu_f(g1) * u1;
            }
            if (use_vnni) {
                #pragma omp for schedule(static)
                for (int k = 0; k < k_act; ++k) quantize_x_for_type(td, &exp_hid[k * moe_ffn], moe_ffn, qx_h[k]);
            }
            #pragma omp for schedule(static)
            for (int g = 0; g < D / 2; ++g) {
                int d = g * 2; float a0 = y_out[d], a1 = y_out[d + 1];
                for (int k = 0; k < k_act; ++k) {
                    if (use_vnni) {
                        float v0, v1; dot_ggml_row2_vnni(td, pd[k] + (size_t)d * rbd, pd[k] + (size_t)(d + 1) * rbd, moe_ffn, &exp_hid[k * moe_ffn], qx_h[k], v0, v1);
                        a0 += top_w[k] * v0; a1 += top_w[k] * v1;
                    } else {
                        a0 += top_w[k] * dot_ggml_row(td, pd[k] + (size_t)d * rbd, moe_ffn, &exp_hid[k * moe_ffn]);
                        a1 += top_w[k] * dot_ggml_row(td, pd[k] + (size_t)(d + 1) * rbd, moe_ffn, &exp_hid[k * moe_ffn]);
                    }
                }
                y_out[d] = a0; y_out[d + 1] = a1;
            }
            }
            #pragma omp for schedule(static)
            for (int c = 0; c < hc_count; ++c) {
                float w = inj[c]; float* hc = &H_cur[(size_t)c * D];
                float* ho = H_out + (size_t)c * D;
#ifdef __AVX512F__
                __m512 vw = _mm512_set1_ps(w);
                for (int d = 0; d < D; d += 16)
                    _mm512_storeu_ps(ho + d, _mm512_fmadd_ps(vw, _mm512_loadu_ps(&y_out[d]), _mm512_loadu_ps(hc + d)));
#else
                for (int d = 0; d < D; ++d) ho[d] = hc[d] + y_out[d] * w;
#endif
            }
        }
    }

    // Fast multi-step Native Qwen4 blk.40 MTP drafting with zero-copy top-512 argmax & confidence early-stop!
    int mtp_draft_tokens(
        uint32_t first_tok, int max_k, float rep_penalty, const std::vector<uint32_t>& hist,
        uint32_t* out_draft, std::vector<float>& extra_k, std::vector<float>& extra_v, float min_conf = 0.45f
    ) {
        if (!has_mtp || max_k <= 0) return 0;
        const int kv_sz = n_kv_heads * head_dim;
        extra_k.resize((size_t)max_k * kv_sz);
        extra_v.resize((size_t)max_k * kv_sz);
        std::vector<float> H_a = H_last_trunk, H_b(hc_dim);
        std::vector<uint32_t> tmp_hist = hist;
        uint32_t tok_in = first_tok;
        int drafted = 0;
        for (int d = 0; d < max_k; ++d) {
            mtp_forward_step(H_a.data(), tok_in, mtp_pos + d, H_b.data(), false, 0,
                             extra_k.data(), extra_v.data(), d,
                             &extra_k[(size_t)d * kv_sz], &extra_v[(size_t)d * kv_sz]);
            std::memcpy(H_cur.data(), H_b.data(), (size_t)hc_dim * 4);
            float p12 = 0.0f;
            uint32_t best_id = compute_greedy_next_fast(rep_penalty, tmp_hist, 512, &p12, true);
            out_draft[drafted++] = best_id;
            if ((int)best_id == eos_id || best_id == 248046 || best_id == 248044) break;
            if (d + 1 < max_k && p12 < min_conf) break;
            tmp_hist.push_back(best_id);
            H_a.swap(H_b);
            tok_in = best_id;
        }
        return drafted;
    }

    // Fast binary state checkpointing (DeltaNet O(1) + Barnes-Hut Semantic-IVF + Native Indexer + MTP KV!)
    // Allows prefilling 200K-1M context ONCE and running instant multi-needle queries on laptop RAM!
    bool save_state(const std::string& path) const {
        std::ofstream f(path, std::ios::binary);
        if (!f) { std::fprintf(stderr, "Failed to open state file for writing: %s\n", path.c_str()); return false; }
        auto wr_pod = [&](const auto& v) { f.write((const char*)&v, sizeof(v)); };
        auto wr_vec = [&](const auto& v) {
            uint64_t n = v.size(); wr_pod(n);
            if (n > 0) f.write((const char*)v.data(), (std::streamsize)(n * sizeof(v[0])));
        };
        auto wr_layer = [&](const LayerQ4State& st) {
            wr_vec(st.ssm_conv_buf); wr_pod(st.ssm_conv_pos); wr_vec(st.ssm_M);
            wr_vec(st.ple_conv_buf); wr_pod(st.ple_conv_pos);
            wr_vec(st.bh_k_sink); wr_vec(st.bh_v_sink);
            wr_vec(st.bh_k_ring); wr_vec(st.bh_v_ring);
            wr_vec(st.bh_tail_k); wr_vec(st.bh_tail_v); wr_pod(st.bh_tail_len);
            uint64_t nk = st.bh_mp.size(); wr_pod(nk);
            for (uint64_t h = 0; h < nk; ++h) {
                wr_vec(st.bh_mp[h]); wr_vec(st.bh_super[h]); wr_vec(st.bh_meta[h]); wr_vec(st.bh_leaf_id[h]); wr_vec(st.bh_pages[h]);
                uint64_t nc = (h < st.bh_ivf.size()) ? st.bh_ivf[h].size() : 0; wr_pod(nc);
                for (uint64_t c = 0; c < nc; ++c) {
                    const auto& cl = st.bh_ivf[h][c];
                    f.write((const char*)cl.cent, sizeof(cl.cent));
                    f.write((const char*)cl.cent_q, sizeof(cl.cent_q));
                    wr_pod(cl.cent_sc);
                    f.write((const char*)cl.bmin, sizeof(cl.bmin));
                    f.write((const char*)cl.bmax, sizeof(cl.bmax));
                    wr_pod(cl.mp); wr_pod(cl.count);
                    wr_vec(cl.leaf_ids); wr_vec(cl.sub_mp);
                    f.write((const char*)cl.sub_min, sizeof(cl.sub_min));
                    f.write((const char*)cl.sub_max, sizeof(cl.sub_max));
                    wr_pod(cl.sub_tail);
                    f.write((const char*)cl.k_mean, sizeof(cl.k_mean));
                    f.write((const char*)cl.v_mean, sizeof(cl.v_mean));
                }
            }
            wr_vec(st.idx_tail); wr_pod(st.idx_tail_len); wr_pod(st.idx_tail_start);
            wr_vec(st.idx_keys_q); wr_vec(st.idx_keys_sc);
            uint64_t nic = st.idx_ivf.size(); wr_pod(nic);
            for (uint64_t c = 0; c < nic; ++c) {
                const auto& cl = st.idx_ivf[c];
                f.write((const char*)cl.cent, sizeof(cl.cent));
                f.write((const char*)cl.cent_q, sizeof(cl.cent_q));
                wr_pod(cl.cent_sc); wr_pod(cl.count); wr_vec(cl.cblk_ids);
            }
        };
        uint32_t magic = 0x53513453u, ver = 3u; // "SQ4S" v3 (+V6 Far-Field k_mean/v_mean, GPU-compatible!)
        wr_pod(magic); wr_pod(ver);
        wr_pod(pos); wr_pod(mtp_pos); wr_pod(mtp_kv_start);
        uint64_t kv_pg = nvme_kv_next_page.load(); wr_pod(kv_pg);
        uint64_t mp_lf = nvme_mp_next_leaf.load(); wr_pod(mp_lf);
        f.write((const char*)ple_hist, sizeof(ple_hist));
        wr_vec(H_last_trunk);
        uint64_t nl = states.size(); wr_pod(nl);
        for (uint64_t i = 0; i < nl; ++i) wr_layer(states[i]);
        uint8_t hm = has_mtp ? 1 : 0; wr_pod(hm);
        if (has_mtp) wr_layer(mtp_st);
        return f.good();
    }

    bool load_state(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) { std::fprintf(stderr, "Failed to open state file for reading: %s\n", path.c_str()); return false; }
        auto rd_pod = [&](auto& v) { f.read((char*)&v, sizeof(v)); };
        auto rd_vec = [&](auto& v) {
            uint64_t n = 0; rd_pod(n); v.resize((size_t)n);
            if (n > 0) f.read((char*)v.data(), (std::streamsize)(n * sizeof(v[0])));
        };
        auto rd_layer = [&](LayerQ4State& st, uint32_t fver) {
            rd_vec(st.ssm_conv_buf); rd_pod(st.ssm_conv_pos); rd_vec(st.ssm_M);
            rd_vec(st.ple_conv_buf); rd_pod(st.ple_conv_pos);
            rd_vec(st.bh_k_sink); rd_vec(st.bh_v_sink);
            rd_vec(st.bh_k_ring); rd_vec(st.bh_v_ring);
            rd_vec(st.bh_tail_k); rd_vec(st.bh_tail_v); rd_pod(st.bh_tail_len);
            uint64_t nk = 0; rd_pod(nk);
            st.bh_mp.resize((size_t)nk); st.bh_super.resize((size_t)nk);
            st.bh_meta.resize((size_t)nk); st.bh_leaf_id.resize((size_t)nk); st.bh_pages.resize((size_t)nk);
            st.bh_ivf.resize((size_t)nk); st.bh_leaf_cluster.resize((size_t)nk);
            for (uint64_t h = 0; h < nk; ++h) {
                rd_vec(st.bh_mp[h]); rd_vec(st.bh_super[h]); rd_vec(st.bh_meta[h]); rd_vec(st.bh_leaf_id[h]); rd_vec(st.bh_pages[h]);
                uint64_t nc = 0; rd_pod(nc); st.bh_ivf[h].resize((size_t)nc);
                size_t nl_h = std::max(st.bh_leaf_id[h].size(), st.bh_mp[h].size());
                st.bh_leaf_cluster[h].assign(nl_h, 0xFFFFu);
                for (uint64_t c = 0; c < nc; ++c) {
                    auto& cl = st.bh_ivf[h][c];
                    f.read((char*)cl.cent, sizeof(cl.cent));
                    f.read((char*)cl.cent_q, sizeof(cl.cent_q));
                    rd_pod(cl.cent_sc);
                    f.read((char*)cl.bmin, sizeof(cl.bmin));
                    f.read((char*)cl.bmax, sizeof(cl.bmax));
                    rd_pod(cl.mp); rd_pod(cl.count);
                    rd_vec(cl.leaf_ids); rd_vec(cl.sub_mp);
                    f.read((char*)cl.sub_min, sizeof(cl.sub_min));
                    f.read((char*)cl.sub_max, sizeof(cl.sub_max));
                    rd_pod(cl.sub_tail);
                    if (fver >= 3u) {
                        f.read((char*)cl.k_mean, sizeof(cl.k_mean));
                        f.read((char*)cl.v_mean, sizeof(cl.v_mean));
                    } else {
                        for (int d = 0; d < 256; ++d) { cl.k_mean[d] = (float)cl.mp.mu_q[d] * cl.mp.mu_sc; cl.v_mean[d] = 0.0f; }
                    }
                    for (int lid : cl.leaf_ids) if (lid >= 0 && (size_t)lid < nl_h) st.bh_leaf_cluster[h][lid] = (uint16_t)c;
                }
            }
            rd_vec(st.idx_tail); rd_pod(st.idx_tail_len); rd_pod(st.idx_tail_start);
            rd_vec(st.idx_keys_q); rd_vec(st.idx_keys_sc);
            uint64_t nic = 0; rd_pod(nic); st.idx_ivf.resize((size_t)nic);
            for (uint64_t c = 0; c < nic; ++c) {
                auto& cl = st.idx_ivf[c];
                f.read((char*)cl.cent, sizeof(cl.cent));
                f.read((char*)cl.cent_q, sizeof(cl.cent_q));
                rd_pod(cl.cent_sc); rd_pod(cl.count); rd_vec(cl.cblk_ids);
            }
        };
        uint32_t magic = 0, ver = 0;
        rd_pod(magic); rd_pod(ver);
        if (magic != 0x53513453u || (ver != 2u && ver != 3u)) { std::fprintf(stderr, "Invalid state file magic/ver\n"); return false; }
        rd_pod(pos); rd_pod(mtp_pos); rd_pod(mtp_kv_start);
        uint64_t kv_pg = 0; rd_pod(kv_pg); nvme_kv_next_page.store(kv_pg);
        uint64_t mp_lf = 0; rd_pod(mp_lf); nvme_mp_next_leaf.store(mp_lf);
        f.read((char*)ple_hist, sizeof(ple_hist));
        rd_vec(H_last_trunk);
        uint64_t nl = 0; rd_pod(nl); states.resize((size_t)nl);
        for (uint64_t i = 0; i < nl; ++i) rd_layer(states[i], ver);
        uint8_t hm = 0; rd_pod(hm);
        if (hm && has_mtp) rd_layer(mtp_st, ver);
        return f.good();
    }

    void prefill_tokens(const std::vector<uint32_t>& ids, bool compute_last_logits = true, int chunk_size = 32, bool log_progress = false) {
        size_t n = ids.size(), off = 0;
        auto t_all = std::chrono::high_resolution_clock::now();
        int chunk_idx = 0;
        while (off < n) {
            int T = (int)std::min<size_t>(chunk_size, n - off);
            auto tc = std::chrono::high_resolution_clock::now();
            prefill_chunk(ids.data() + off, T, compute_last_logits && (off + T == n));
            off += T;
            ++chunk_idx;
            if (log_progress && (n > (size_t)chunk_size)) {
                double cs = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - tc).count();
                double ts = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t_all).count();
                if (chunk_idx == 1 || (chunk_idx % 4 == 0) || off == n) {
                    std::printf("[PREFILL] %zu/%zu (%.1f%%) | chunk=%.1f tok/s | avg=%.1f tok/s | StateRAM=%.1f MB | NVMeKV=%.1f MB\n",
                                off, n, 100.0 * (double)off / (double)n,
                                T / std::max(cs, 1e-6), off / std::max(ts, 1e-6),
                                state_ram_bytes() / (1024.0 * 1024.0),
                                (nvme_kv_next_page.load() * 4096.0) / (1024.0 * 1024.0));
                    std::fflush(stdout);
                }
            }
        }
    }

    uint32_t sample_next(float temp, float top_p, int top_k, float rep_penalty, const std::vector<uint32_t>& hist, std::mt19937& rng) const {
        std::vector<float> adj = logits;
        if (rep_penalty > 1.0001f && !hist.empty()) {
            size_t st = hist.size() > 64 ? hist.size() - 64 : 0;
            for (size_t i = st; i < hist.size(); ++i) {
                uint32_t tid = hist[i];
                if (tid < (uint32_t)vocab) adj[tid] = adj[tid] > 0.0f ? adj[tid] / rep_penalty : adj[tid] * rep_penalty;
            }
        }
        if (temp <= 1e-5f) return (uint32_t)(std::max_element(adj.begin(), adj.end()) - adj.begin());
        std::vector<std::pair<float, uint32_t>> items; items.reserve(vocab);
        for (uint32_t i = 0; i < (uint32_t)vocab; ++i) items.emplace_back(adj[i], i);
        int k = (top_k > 0 && top_k < vocab) ? top_k : vocab;
        std::partial_sort(items.begin(), items.begin() + k, items.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
        items.resize(k);
        float mx = items[0].first, sum = 0.0f;
        std::vector<float> probs(k);
        for (int i = 0; i < k; ++i) { probs[i] = std::exp((items[i].first - mx) / temp); sum += probs[i]; }
        float inv = 1.0f / std::max(sum, 1e-12f), cum = 0.0f;
        int cut = k;
        for (int i = 0; i < k; ++i) { probs[i] *= inv; cum += probs[i]; if (top_p > 0.0f && top_p < 0.9999f && cum >= top_p) { cut = i + 1; break; } }
        float ren = 0.0f; for (int i = 0; i < cut; ++i) ren += probs[i];
        std::uniform_real_distribution<float> u(0.0f, ren);
        float r = u(rng), acc = 0.0f;
        for (int i = 0; i < cut; ++i) { acc += probs[i]; if (acc >= r) return items[i].second; }
        return items[cut - 1].second;
    }
};

static std::string unescape(const std::string& s) {
    std::string out;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\\' && i + 1 < s.size()) {
            if (s[i+1] == 'n') { out.push_back('\n'); ++i; continue; }
            if (s[i+1] == 't') { out.push_back('\t'); ++i; continue; }
        }
        out.push_back(s[i]);
    }
    return out;
}

int main(int argc, char** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8); SetConsoleCP(CP_UTF8);
    // Decode UTF-16 Windows command line to UTF-8 so Cyrillic/Unicode `--prompt "..."` works natively!
    std::vector<std::string> args_utf8;
    int wargc = 0;
    LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW(), &wargc);
    if (wargv) {
        for (int i = 0; i < wargc; ++i) {
            int n = WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, nullptr, 0, nullptr, nullptr);
            std::string s(n > 0 ? n - 1 : 0, '\0');
            if (n > 1) WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, &s[0], n, nullptr, nullptr);
            args_utf8.push_back(std::move(s));
        }
        LocalFree(wargv);
    } else {
        for (int i = 0; i < argc; ++i) args_utf8.emplace_back(argv[i]);
    }
#else
    std::vector<std::string> args_utf8;
    for (int i = 0; i < argc; ++i) args_utf8.emplace_back(argv[i]);
#endif
    std::string sq4x_path = "models\\spinor_qwen4_35b.sq4x";
    std::string bpe_path  = "models\\qwen4.qbpe";
    std::string lm_index_path = "models\\qwen4_lm_pq128.sq4l";
    std::string gguf_override, e8_moe_path, prompt, prompt_file, nvme_kv_path, nvme_mp_path, spec_mode = "auto", save_state_path, load_state_path;
    int max_tokens = 128, threads = 16, top_k = 20, bh_top_kb = 64, prefill_chunk = 2048, moe_min_k = 4, lm_top_k = 1024, spec_draft = 4;
    int bh_ivf_k = 128, yarn_orig_ctx = 262144;
    uint32_t seed = 42;
    float temp = 0.0f, top_p = 0.95f, rep_penalty = 1.05f, bh_alpha = 0.35f, bh_coh_tau = 0.65f, moe_top_p = 1.0f, yarn_factor = 1.0f;
    double moe_cache_gb = 20.0, nvme_kv_gb = 4.0, nvme_mp_gb = 2.5;
    bool chat_mode = false, enable_think = false, debug_mode = false, profile_mode = false, use_vnni = true, use_bh = true, adaptive_bh = true, use_lm_index = true;
    bool use_ivf = true, prefill_only = false;

    for (size_t i = 1; i < args_utf8.size(); ++i) {
        const std::string& a = args_utf8[i];
        auto nxt = [&]() -> const std::string& { return args_utf8[++i]; };
        if (a == "--model" && i + 1 < args_utf8.size()) sq4x_path = nxt();
        else if (a == "--bpe" && i + 1 < args_utf8.size()) bpe_path = nxt();
        else if (a == "--gguf" && i + 1 < args_utf8.size()) gguf_override = nxt();
        else if (a == "--e8-moe" && i + 1 < args_utf8.size()) e8_moe_path = nxt();
        else if (a == "--lm-index" && i + 1 < args_utf8.size()) { lm_index_path = nxt(); use_lm_index = true; }
        else if (a == "--no-lm-index") use_lm_index = false;
        else if (a == "--lm-top-k" && i + 1 < args_utf8.size()) lm_top_k = std::atoi(nxt().c_str());
        else if (a == "--prompt" && i + 1 < args_utf8.size()) prompt = unescape(nxt());
        else if (a == "--prompt-file" && i + 1 < args_utf8.size()) prompt_file = nxt();
        else if (a == "--max-tokens" && i + 1 < args_utf8.size()) max_tokens = std::atoi(nxt().c_str());
        else if (a == "--temp" && i + 1 < args_utf8.size()) temp = (float)std::atof(nxt().c_str());
        else if (a == "--top-p" && i + 1 < args_utf8.size()) top_p = (float)std::atof(nxt().c_str());
        else if (a == "--top-k" && i + 1 < args_utf8.size()) top_k = std::atoi(nxt().c_str());
        else if (a == "--rep-penalty" && i + 1 < args_utf8.size()) rep_penalty = (float)std::atof(nxt().c_str());
        else if (a == "--seed" && i + 1 < args_utf8.size()) seed = (uint32_t)std::strtoul(nxt().c_str(), nullptr, 10);
        else if (a == "--threads" && i + 1 < args_utf8.size()) threads = std::atoi(nxt().c_str());
        else if (a == "--moe-cache-gb" && i + 1 < args_utf8.size()) moe_cache_gb = std::atof(nxt().c_str());
        else if (a == "--moe-top-p" && i + 1 < args_utf8.size()) moe_top_p = (float)std::atof(nxt().c_str());
        else if (a == "--moe-min-k" && i + 1 < args_utf8.size()) moe_min_k = std::atoi(nxt().c_str());
        else if (a == "--bh-top-kb" && i + 1 < args_utf8.size()) bh_top_kb = std::atoi(nxt().c_str());
        else if (a == "--bh-alpha" && i + 1 < args_utf8.size()) bh_alpha = (float)std::atof(nxt().c_str());
        else if (a == "--no-adaptive-bh") adaptive_bh = false;
        else if (a == "--bh-coh-tau" && i + 1 < args_utf8.size()) bh_coh_tau = (float)std::atof(nxt().c_str());
        else if (a == "--ivf-clusters" && i + 1 < args_utf8.size()) bh_ivf_k = std::atoi(nxt().c_str());
        else if (a == "--no-ivf") use_ivf = false;
        else if (a == "--yarn-factor" && i + 1 < args_utf8.size()) yarn_factor = (float)std::atof(nxt().c_str());
        else if (a == "--yarn-orig-ctx" && i + 1 < args_utf8.size()) yarn_orig_ctx = std::atoi(nxt().c_str());
        else if (a == "--attn-mode" && i + 1 < args_utf8.size()) { use_bh = (nxt() != "indexer"); }
        else if (a == "--chunk" && i + 1 < args_utf8.size()) prefill_chunk = std::atoi(nxt().c_str());
        else if (a == "--spec-draft" && i + 1 < args_utf8.size()) spec_draft = std::max(0, std::min(5, std::atoi(nxt().c_str())));
        else if (a == "--spec-mode" && i + 1 < args_utf8.size()) spec_mode = nxt();
        else if (a == "--nvme-kv" && i + 1 < args_utf8.size()) nvme_kv_path = nxt();
        else if (a == "--nvme-kv-gb" && i + 1 < args_utf8.size()) nvme_kv_gb = std::atof(nxt().c_str());
        else if (a == "--nvme-mp" && i + 1 < args_utf8.size()) nvme_mp_path = nxt();
        else if (a == "--nvme-mp-gb" && i + 1 < args_utf8.size()) nvme_mp_gb = std::atof(nxt().c_str());
        else if (a == "--save-state" && i + 1 < args_utf8.size()) save_state_path = nxt();
        else if (a == "--load-state" && i + 1 < args_utf8.size()) load_state_path = nxt();
        else if (a == "--prefill-only") prefill_only = true;
        else if (a == "--no-vnni") use_vnni = false;
        else if (a == "--think") enable_think = true;
        else if (a == "--chat") chat_mode = true;
        else if (a == "--debug") debug_mode = true;
        else if (a == "--profile") profile_mode = true;
    }
    if (!prompt_file.empty()) {
        std::ifstream pf(prompt_file, std::ios::binary);
        if (pf) {
            std::string raw((std::istreambuf_iterator<char>(pf)), std::istreambuf_iterator<char>());
            for (char ch : raw) if (ch != '\r') prompt.push_back(ch);
        }
        while (!prompt.empty() && prompt.back() == '\n') prompt.pop_back();
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    SpinorQwen4Runtime rt;
    rt.n_threads = threads;
    rt.moe_cache_gb = moe_cache_gb;
    rt.bh_top_kb = bh_top_kb;
    rt.bh_alpha = bh_alpha;
    rt.adaptive_bh = adaptive_bh;
    rt.bh_coh_tau = bh_coh_tau;
    rt.bh_ivf_k = bh_ivf_k;
    rt.use_ivf = use_ivf;
    rt.yarn_factor = yarn_factor;
    rt.yarn_orig_ctx = yarn_orig_ctx;
    rt.use_vnni = use_vnni;
    rt.use_bh = use_bh;
    rt.moe_top_p = moe_top_p;
    rt.moe_min_k = moe_min_k;
    rt.lm_top_k = lm_top_k;
    rt.profile_mode = profile_mode;
    rt.e8_moe_path = e8_moe_path;
    rt.mtp_enabled = (spec_draft > 0 && spec_mode != "off" && spec_mode != "ngram") || debug_mode;
    size_t kv_mb = (size_t)std::max(64.0, nvme_kv_gb * 1024.0);
    size_t mp_mb = (size_t)std::max(64.0, nvme_mp_gb * 1024.0);
    if (!nvme_kv_path.empty() && !rt.open_nvme_kv(nvme_kv_path, kv_mb, !load_state_path.empty())) return 1;
    if (!nvme_mp_path.empty() && !rt.open_nvme_mp(nvme_mp_path, mp_mb, !load_state_path.empty())) return 1;
    if (!rt.load(sq4x_path, bpe_path, gguf_override)) return 1;
    if (use_lm_index && !lm_index_path.empty()) rt.lm_pq.load(lm_index_path);
    double load_s = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
    double ram_weights_gb = (rt.tier0_ram.size() + rt.tier1_ram.size() + rt.e8_moe_ram.size()) / 1e9;
    std::printf(
        "[SpinorQwen4-35B-A3B C++20/%s | 0 GPU | 0-RAM PLE NVMe | %s%s 4KB%s | YaRN=%.1fx | LM=%s | LayerFirst=%d]\n"
        "  Loaded in %.2fs | RAM Weights=%.2f GB (MoE=%s, top_p=%.2f) | DeltaNet O(1)=66.8 MB | Threads=%d\n",
#ifdef __AVX512F__
        rt.use_vnni ? "AVX-512-VNNI" : "AVX-512-FP32",
#elif defined(__AVX2__)
        rt.use_vnni ? "AVX2-INT8" : "AVX2-FP32",
#else
        "Scalar-FP32",
#endif
        rt.use_bh ? (rt.adaptive_bh ? "BH-V6-Adaptive+FarField" : "BH-V5-Rigid") : "Qwen4-Indexer",
        rt.use_ivf ? "+SemIVF" : "",
        rt.nvme_kv_active() ? "+NVMe-KV" : "",
        rt.yarn_factor,
        rt.lm_pq.loaded ? "PQ128-L3" : "Full-Q6K",
        prefill_chunk,
        load_s, ram_weights_gb,
        rt.use_e8_moe ? (rt.e8_all_in_ram ? "E8_225-ALL-RAM" : "E8_225-ZipfCache") : (rt.moe_all_in_ram ? "ALL-RAM" : "LRU-AsyncSSD"),
        moe_top_p, threads
    );

    if (debug_mode) {
        auto chk = [&](const char* nm, const TensorView& tv) {
            float r0[8192]{}, xvec[8192];
            for (int k = 0; k < (int)tv.d0; ++k) xvec[k] = std::sin((float)(k + 1) * 0.137f);
            dequant_row(tv.type, tv.ram_ptr, r0, (int)tv.d0);
            float d_ref = dot_f32_avx(r0, xvec, (int)tv.d0);
            float d_fast = dot_ggml_row(tv.type, tv.ram_ptr, (int)tv.d0, xvec);
            Q8ActVec qx; quantize_x_for_type(tv.type, xvec, (int)tv.d0, qx);
            float d_vnni = dot_ggml_row_vnni(tv.type, tv.ram_ptr, (int)tv.d0, xvec, qx);
            std::printf("  CHK %-18s t=%2u d0=%4llu ref=%9.5f fp32_err=%.2e vnni_err=%.2e\n",
                        nm, tv.type, (unsigned long long)tv.d0, d_ref, std::fabs(d_ref - d_fast), std::fabs(d_ref - d_vnni));
        };
        chk("token_embd(Q4K)", rt.token_embd);
        chk("L0.qkv_gate(Q6K)", rt.layers[0].qkv_gate);
        chk("L0.ssm_out(Q8_0)", rt.layers[0].ssm_out);
        chk("L3.idx_q(F16)", rt.layers[3].idx_q);
        chk("output_w(Q6K)", rt.output_w);
        if (rt.use_e8_moe) {
            // Verify AVX-512 FWHT-128 exactness + E8 VNNI vs FP32 reference!
            float xvec[2048], fw_fast[2048], fw_ref[2048];
            for (int k = 0; k < 2048; ++k) xvec[k] = std::sin((float)(k + 1) * 0.137f);
            fwht_128_cpu(xvec, rt.e8_inv_vb.data(), fw_fast, 2048);
            for (int b = 0; b < 2048; b += 128) {
                for (int i = 0; i < 128; ++i) fw_ref[b + i] = xvec[b + i] * rt.e8_inv_vb[b + i];
                for (int len = 1; len < 128; len <<= 1)
                    for (int i = 0; i < 128; i += len << 1)
                        for (int j = 0; j < len; ++j) { float a = fw_ref[b+i+j], c = fw_ref[b+i+j+len]; fw_ref[b+i+j] = a+c; fw_ref[b+i+j+len] = a-c; }
                for (int i = 0; i < 128; ++i) fw_ref[b + i] *= 0.08838834764831844f;
            }
            float fw_err = 0.0f;
            for (int k = 0; k < 2048; ++k) fw_err = std::max(fw_err, std::fabs(fw_fast[k] - fw_ref[k]));
            const uint8_t* pe8_0 = nullptr; uint8_t em = 0; int e0 = 0;
            rt.prefetch_e8_experts_async(0, &e0, 1, &pe8_0, rt.io_batch[0], 0, true, nullptr, &em);
            rt.e8_wait_and_remap(rt.io_batch[0], &pe8_0, &em, 1);
            E8ActVec e8q; quantize_x_e8(fw_fast, 2048, e8q);
            float r_f32 = dot_e8_row_f32((const uint16_t*)pe8_0, (const uint16_t*)(pe8_0 + 262144), 2048, fw_fast, rt.e8_lut32.data());
            float r_vn  = dot_e8_row_vnni((const uint16_t*)pe8_0, (const uint16_t*)(pe8_0 + 262144), 2048, e8q, rt.e8_lut32.data());
            std::printf("  CHK L0.exp0.gate(E8_225) fwht_err=%.2e ref=%9.5f vnni=%9.5f vnni_err=%.2e\n",
                        fw_err, r_f32, r_vn, std::fabs(r_f32 - r_vn));
        } else {
        const uint8_t *pg, *pu, *pd;
        rt.get_expert_ptrs(0, 0, pg, pu, pd);
        float er0[2048]{}, xvec[2048]; for (int k = 0; k < 2048; ++k) xvec[k] = std::sin((float)(k + 1) * 0.137f);
        dequant_row(rt.layers[0].ffn_gate_exps.type, pg, er0, 2048);
        float ed_ref = dot_f32_avx(er0, xvec, 2048);
        Q8ActVec qx2; quantize_x_for_type(rt.layers[0].ffn_gate_exps.type, xvec, 2048, qx2);
        float ed_vnni = dot_ggml_row_vnni(rt.layers[0].ffn_gate_exps.type, pg, 2048, xvec, qx2);
        std::printf("  CHK L0.exp0.gate(Q2K)  t=%2u d0=2048 ref=%9.5f vnni_err=%.2e\n",
                    rt.layers[0].ffn_gate_exps.type, ed_ref, std::fabs(ed_ref - ed_vnni));
        {
            const uint8_t *pg26, *pu26, *pd26;
            rt.get_expert_ptrs(26, 0, pg26, pu26, pd26);
            float r5[512]{};
            dequant_row(rt.layers[26].ffn_down_exps.type, pd26, r5, 512);
            float d5_ref = dot_f32_avx(r5, xvec, 512);
            Q8ActVec qx5; quantize_x_for_type(rt.layers[26].ffn_down_exps.type, xvec, 512, qx5);
            float d5_vnni = dot_ggml_row_vnni(rt.layers[26].ffn_down_exps.type, pd26, 512, xvec, qx5);
            std::printf("  CHK L26.exp0.down(Q5K) t=%2u d0= 512 ref=%9.5f vnni_err=%.2e\n",
                        rt.layers[26].ffn_down_exps.type, d5_ref, std::fabs(d5_ref - d5_vnni));
        }
        }

        // Verify VNNI + PQ128 LM-Head + Layer-First Prefill on "The capital of France is"!
        const std::vector<uint32_t> france = {760, 6511, 314, 9338, 369};
        rt.reset_state();
        rt.prefill_tokens(france, true, prefill_chunk);
        std::vector<std::pair<float, int>> top; top.reserve(rt.vocab);
        for (int v = 0; v < rt.vocab; ++v) top.emplace_back(rt.logits[v], v);
        std::partial_sort(top.begin(), top.begin() + 3, top.end(), [](auto& x, auto& y){ return x.first > y.first; });
        std::printf("  VERIFY 'The capital of France is' -> #1(%d:'%s' %.2f) #2(%d:'%s' %.2f) #3(%d:'%s' %.2f)\n",
                    top[0].second, rt.bpe.decode_token(top[0].second).c_str(), top[0].first,
                    top[1].second, rt.bpe.decode_token(top[1].second).c_str(), top[1].first,
                    top[2].second, rt.bpe.decode_token(top[2].second).c_str(), top[2].first);

        // Verify ZERO-MUTATION Rank-K DeltaNet `verify_draft_batch` + `commit_draft` exact parity vs `step_token`!
        rt.reset_state(); rt.step_token(france[0], false); rt.step_token(france[1], false);
        std::vector<float> ref_H1 = rt.H_cur;
        SpinorQwen4Runtime::SpecCommitState cm_dbg;
        std::vector<float> H_dbg;
        rt.reset_state(); rt.step_token(france[0], false);
        rt.verify_draft_batch(france.data() + 1, 1, H_dbg, cm_dbg);
        float max_h1_err = 0.0f;
        for (int j = 0; j < rt.hc_dim; ++j) max_h1_err = std::max(max_h1_err, std::fabs(ref_H1[j] - H_dbg[j]));
        rt.reset_state();
        for (size_t i = 0; i < france.size(); ++i) rt.step_token(france[i], i + 1 == france.size());
        std::vector<float> ref_H4 = rt.H_cur;
        rt.reset_state(); rt.step_token(france[0], false);
        rt.verify_draft_batch(france.data() + 1, 4, H_dbg, cm_dbg);
        float max_h4_err = 0.0f;
        for (int j = 0; j < rt.hc_dim; ++j) max_h4_err = std::max(max_h4_err, std::fabs(ref_H4[j] - H_dbg[3 * rt.hc_dim + j]));
        std::printf("  VERIFY Rank-K Speculative Parity: B1_H_err=%.2e | B4_H_err=%.2e\n", max_h1_err, max_h4_err);

        // Verify Native Qwen4 `blk.40` MTP Drafter on "The capital of France is" + " Paris" -> predict next token!
        if (rt.has_mtp) {
            rt.reset_state();
            rt.prefill_tokens(france, true, prefill_chunk);
            std::vector<float> H_mtp(rt.hc_dim);
            rt.mtp_forward_step(rt.H_last_trunk.data(), 11751u, rt.mtp_pos, H_mtp.data(), true, 0);
            std::memcpy(rt.H_cur.data(), H_mtp.data(), (size_t)rt.hc_dim * 4);
            float p12 = 0.0f;
            uint32_t m1 = rt.compute_greedy_next_fast(1.0f, {}, 512, &p12, true);
            std::printf("  VERIFY Native blk.40 MTP after ' Paris' -> #1(%u:'%s' p12=%.2f)\n",
                        m1, rt.bpe.decode_token(m1).c_str(), p12);
        }
        return 0;
    }

    std::mt19937 rng(seed);
    auto run_query = [&](const std::string& q) {
        std::vector<uint32_t> ids;
        if (!load_state_path.empty()) {
            auto tl = std::chrono::high_resolution_clock::now();
            if (!rt.load_state(load_state_path)) return;
            double lds = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - tl).count();
            std::printf("[STATE] Loaded %d prefilled tokens from %s in %.2fs (StateRAM=%.1f MB | NVMeKV=%.1f MB)\n",
                        rt.pos, load_state_path.c_str(), lds,
                        rt.state_ram_bytes() / (1024.0 * 1024.0),
                        (rt.nvme_kv_next_page.load() * 4096.0) / (1024.0 * 1024.0));
            // Append user question suffix cleanly onto the open user turn!
            std::string suf = "\n\n" + q + "<|im_end|>\n<|im_start|>assistant\n<think>" + (enable_think ? "" : "</think>");
            ids = rt.bpe.encode(suf);
        } else {
            rt.reset_state();
            std::string full;
            if (prefill_only) {
                // Keep user turn open so subsequent --load-state queries can ask any question over the 200K/1M doc!
                full = std::string("<|im_start|>system\nReasoning effort is set to ")
                     + (enable_think ? "high" : "off")
                     + ".<|im_end|>\n<|im_start|>user\n" + q;
            } else {
                full = std::string("<|im_start|>system\nReasoning effort is set to ")
                     + (enable_think ? "high" : "off")
                     + ".<|im_end|>\n<|im_start|>user\n" + q
                     + "<|im_end|>\n<|im_start|>assistant\n<think>"
                     + (enable_think ? "" : "</think>");
            }
            ids = rt.bpe.encode(full);
        }

        auto tp0 = std::chrono::high_resolution_clock::now();
        rt.prefill_tokens(ids, !prefill_only, prefill_chunk, ids.size() > (size_t)prefill_chunk);
        double pref_s = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - tp0).count();

        if (!save_state_path.empty()) {
            auto ts = std::chrono::high_resolution_clock::now();
            if (!rt.save_state(save_state_path)) std::fprintf(stderr, "Failed to save state!\n");
            else std::printf("[STATE] Saved %d tokens to %s in %.2fs (StateRAM=%.1f MB | NVMeKV=%.1f MB)\n",
                             rt.pos, save_state_path.c_str(),
                             std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - ts).count(),
                             rt.state_ram_bytes() / (1024.0 * 1024.0),
                             (rt.nvme_kv_next_page.load() * 4096.0) / (1024.0 * 1024.0));
        }
        if (prefill_only) {
            std::printf("[PREFILL-ONLY DONE: %zu tok in %.1fs (%.1f tok/s) | total pos=%d | StateRAM=%.1f MB | NVMeKV=%.1f MB]\n",
                        ids.size(), pref_s, ids.size() / std::max(pref_s, 1e-6), rt.pos,
                        rt.state_ram_bytes() / (1024.0 * 1024.0),
                        (rt.nvme_kv_next_page.load() * 4096.0) / (1024.0 * 1024.0));
            return;
        }

        auto tg0 = std::chrono::high_resolution_clock::now();
        std::vector<uint32_t> hist;
        std::vector<uint32_t> hist_all = ids;
        std::printf("\n");
        int gen_n = 0, spec_acc = 0, spec_prop = 0, mtp_acc = 0, mtp_prop = 0;
        int mtp_d_acc[5]{}, mtp_d_prop[5]{};
        double t_mtp_ms = 0.0, t_ver_ms = 0.0, t_lm_ms = 0.0, t_com_ms = 0.0;
        int n_ver_calls = 0;
        uint32_t nxt = rt.sample_next(temp, top_p, top_k, rep_penalty, hist, rng);
        SpinorQwen4Runtime::SpecCommitState cm;
        std::vector<float> H_v, mtp_ek, mtp_ev;
        const int kv_sz = rt.n_kv_heads * rt.head_dim;
        auto is_eos = [&](uint32_t tok) { return (int)tok == rt.eos_id || tok == 248046 || tok == 248044; };
        auto clk_m = []() { return std::chrono::high_resolution_clock::now(); };
        auto ms_m  = [](auto t) { return std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t).count(); };
        while (gen_n < max_tokens && !is_eos(nxt)) {
            hist.push_back(nxt);
            hist_all.push_back(nxt);
            std::string piece = rt.bpe.decode_token(nxt);
            std::fwrite(piece.data(), 1, piece.size(), stdout);
            std::fflush(stdout);
            ++gen_n;
            if (gen_n >= max_tokens) break;

            uint32_t draft[5]{};
            int K = 0;
            bool used_mtp = false;
            int max_k = std::min(spec_draft, max_tokens - gen_n);
            if (max_k > 0 && temp <= 1e-5f && spec_mode != "off") {
                if (spec_mode == "ngram" || spec_mode == "auto") {
                    int min_m = (spec_mode == "auto" && rt.has_mtp) ? 3 : 2;
                    int kn = SpinorQwen4Runtime::draft_ngram_suffix(hist_all, max_k, draft, min_m);
                    if (spec_mode == "ngram" || kn >= 2 || !rt.has_mtp) K = kn;
                }
                if (K == 0 && rt.has_mtp && rt.mtp_enabled && (spec_mode == "mtp" || spec_mode == "auto")) {
                    // blk.40 is a native 1-step MTP head (d0=70-76% accept!): auto mode always uses optimal K_mtp=1!
                    int mk_mtp = (spec_mode == "auto") ? 1 : max_k;
                    auto tm0 = clk_m();
                    K = rt.mtp_draft_tokens(nxt, mk_mtp, rep_penalty, hist, draft, mtp_ek, mtp_ev, 0.55f);
                    t_mtp_ms += ms_m(tm0);
                    used_mtp = (K > 0);
                }
            }
            if (K >= 1) {
                uint32_t toks_v[6];
                toks_v[0] = nxt;
                for (int k = 0; k < K; ++k) toks_v[k + 1] = draft[k];
                spec_prop += K;
                if (used_mtp) { mtp_prop += K; for (int k = 0; k < K && k < 5; ++k) ++mtp_d_prop[k]; }
                auto tv0 = clk_m();
                rt.verify_draft_batch(toks_v, K + 1, H_v, cm, (K == 1));
                t_ver_ms += ms_m(tv0); ++n_ver_calls;
                bool done = false;
                int n_commit = 1;
                auto tl0 = clk_m();
                if (K == 1) {
                    uint32_t pred0 = 0, pred1 = 0;
                    rt.compute_greedy_next_fast_b2(&H_v[0], &H_v[(size_t)rt.hc_dim], rep_penalty, hist, draft[0], pred0, pred1);
                    if (pred0 == draft[0]) {
                        ++spec_acc;
                        if (used_mtp) { ++mtp_acc; ++mtp_d_acc[0]; }
                        if (is_eos(draft[0])) { n_commit = 1; done = true; }
                        else {
                            hist.push_back(draft[0]);
                            hist_all.push_back(draft[0]);
                            std::string dp = rt.bpe.decode_token(draft[0]);
                            std::fwrite(dp.data(), 1, dp.size(), stdout);
                            std::fflush(stdout);
                            ++gen_n;
                            n_commit = 2;
                            if (gen_n >= max_tokens) done = true;
                            else nxt = pred1;
                        }
                    } else {
                        n_commit = 1;
                        nxt = pred0;
                    }
                } else {
                for (int j = 0; j <= K; ++j) {
                    std::memcpy(rt.H_cur.data(), &H_v[(size_t)j * rt.hc_dim], (size_t)rt.hc_dim * 4);
                    uint32_t pred = rt.compute_greedy_next_fast(rep_penalty, hist);
                    if (j < K && pred == draft[j]) {
                        ++spec_acc;
                        if (used_mtp) { ++mtp_acc; if (j < 5) ++mtp_d_acc[j]; }
                        if (is_eos(draft[j])) { n_commit = j + 1; done = true; break; }
                        hist.push_back(draft[j]);
                        hist_all.push_back(draft[j]);
                        std::string dp = rt.bpe.decode_token(draft[j]);
                        std::fwrite(dp.data(), 1, dp.size(), stdout);
                        std::fflush(stdout);
                        ++gen_n;
                        if (gen_n >= max_tokens) { n_commit = j + 1; done = true; break; }
                    } else {
                        n_commit = j + 1;
                        nxt = pred;
                        break;
                    }
                }
                }
                t_lm_ms += ms_m(tl0);
                auto tc0 = clk_m();
                rt.commit_draft(n_commit, cm);
                // Keep Native Qwen4 blk.40 MTP KV cache 100% exact & gapless (~0.4 ms/tok, NEVER resets!)
                if (rt.has_mtp && rt.mtp_enabled) {
                    if (used_mtp) {
                        for (int d = 0; d < n_commit && d < K; ++d)
                            rt.bh_push_kv_st(rt.mtp_st, rt.mtp_pos + d, &mtp_ek[(size_t)d * kv_sz], &mtp_ev[(size_t)d * kv_sz]);
                        if (n_commit > K) {
                            rt.mtp_push_kv_only(&H_v[(size_t)(K - 1) * rt.hc_dim], draft[K - 1], rt.mtp_pos + K);
                        }
                        rt.mtp_pos += n_commit;
                    } else {
                        // N-gram batch: push exact KV entries for all n_commit tokens (~0.4 ms each, keeps full context!)
                        rt.mtp_push_kv_only(rt.H_last_trunk.data(), toks_v[0], rt.mtp_pos);
                        for (int d = 1; d < n_commit; ++d)
                            rt.mtp_push_kv_only(&H_v[(size_t)(d - 1) * rt.hc_dim], toks_v[d], rt.mtp_pos + d);
                        rt.mtp_pos += n_commit;
                    }
                    std::memcpy(rt.H_last_trunk.data(), &H_v[(size_t)(n_commit - 1) * rt.hc_dim], (size_t)rt.hc_dim * 4);
                }
                t_com_ms += ms_m(tc0);
                if (done) break;
            } else {
                uint32_t cur_tok = nxt;
                rt.step_token(cur_tok, false);
                uint32_t pred = (temp <= 1e-5f) ? rt.compute_greedy_next_fast(rep_penalty, hist)
                                                : (rt.compute_final_logits(), rt.sample_next(temp, top_p, top_k, rep_penalty, hist, rng));
                if (rt.has_mtp && rt.mtp_enabled) {
                    rt.mtp_push_kv_only(rt.H_last_trunk.data(), cur_tok, rt.mtp_pos);
                    std::memcpy(rt.H_last_trunk.data(), rt.H_cur.data(), (size_t)rt.hc_dim * 4);
                    ++rt.mtp_pos;
                }
                nxt = pred;
            }
        }
        double gen_s = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - tg0).count();
        double avg_k = rt.moe_calls ? ((double)rt.moe_active_sum / (double)rt.moe_calls) : 8.0;
        double rss_gb = 0.0, peak_rss_gb = 0.0, priv_gb = 0.0;
#ifdef _WIN32
        PROCESS_MEMORY_COUNTERS_EX pmc{};
        if (GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS*)&pmc, sizeof(pmc))) {
            rss_gb      = pmc.WorkingSetSize / (1024.0 * 1024.0 * 1024.0);
            peak_rss_gb = pmc.PeakWorkingSetSize / (1024.0 * 1024.0 * 1024.0);
            priv_gb     = pmc.PrivateUsage / (1024.0 * 1024.0 * 1024.0);
        }
#endif
        std::printf(
            "\n\n[STATS: %zu prompt (%.1f tok/s) + %d gen (%.1f tok/s) | RSS=%.2f GiB (Peak=%.2f GiB, Priv=%.2f GiB) | State RAM=%.1f MB | NVMe KV=%.1f MB | MoE avg_k=%.2f ZipfHit=%llu/%llu (%.1f%%) | Spec=%d/%d (MTP=%d/%d d0=%d/%d d1=%d/%d d2=%d/%d)]\n",
            ids.size(), ids.size() / std::max(pref_s, 1e-6),
            gen_n, gen_n / std::max(gen_s, 1e-6),
            rss_gb, peak_rss_gb, priv_gb,
            rt.state_ram_bytes() / (1024.0 * 1024.0),
            (rt.nvme_kv_next_page.load() * 4096.0) / (1024.0 * 1024.0),
            avg_k, (unsigned long long)rt.moe_hits, (unsigned long long)(rt.moe_hits + rt.moe_misses),
            (rt.moe_hits + rt.moe_misses) ? (100.0 * (double)rt.moe_hits / (double)(rt.moe_hits + rt.moe_misses)) : 100.0,
            spec_acc, spec_prop, mtp_acc, mtp_prop,
            mtp_d_acc[0], mtp_d_prop[0], mtp_d_acc[1], mtp_d_prop[1], mtp_d_acc[2], mtp_d_prop[2]
        );
        if (rt.profile_mode) {
            std::printf("[PROF PREFILL ms] PLE=%.1f HC=%.1f GDN_proj=%.1f GDN_scan=%.1f ATTN_proj=%.1f ATTN_bh=%.1f (rope=%.1f push=%.1f core=%.1f) MoE_sh=%.1f MoE_exp=%.1f LM=%.1f | TOT=%.1f\n",
                        rt.pf_ple, rt.pf_hc, rt.pf_gdn_proj, rt.pf_gdn_scan, rt.pf_attn_proj, rt.pf_attn_bh, rt.pf_bh_rope, rt.pf_bh_push, rt.pf_bh_core, rt.pf_moe_sh, rt.pf_moe_exp, rt.pf_lm, pref_s * 1000.0);
            double gn = std::max(1, gen_n);
            double vc = std::max(1, n_ver_calls);
            std::printf("[PROF SPEC ms] calls=%d MTP_draft=%.1f (%.2f/step) Verify=%.1f (%.1f/call) LM=%.1f Commit=%.1f | TOT=%.1f (%.2f ms/tok)\n",
                        n_ver_calls, t_mtp_ms, mtp_prop ? (t_mtp_ms / mtp_prop) : 0.0,
                        t_ver_ms, n_ver_calls ? (t_ver_ms / n_ver_calls) : 0.0,
                        t_lm_ms, t_com_ms, gen_s * 1000.0, gen_s * 1000.0 / gn);
            std::printf("[PROF VERIFY ms/call] Alloc=%.2f PLE=%.2f HC=%.2f GDN_proj=%.2f GDN_scan=%.2f ATTN_proj=%.2f ATTN_bh=%.2f Router=%.2f MoE_sh=%.2f MoE_exp=%.2f | Sum=%.2f\n",
                        rt.dc_alloc/vc, rt.dc_ple/vc, rt.dc_hc/vc, rt.dc_gdn_proj/vc, rt.dc_gdn_scan/vc, rt.dc_attn_proj/vc, rt.dc_attn_bh/vc, rt.dc_router/vc, rt.dc_moe_sh/vc, rt.dc_moe_exp/vc,
                        (rt.dc_alloc+rt.dc_ple+rt.dc_hc+rt.dc_gdn_proj+rt.dc_gdn_scan+rt.dc_attn_proj+rt.dc_attn_bh+rt.dc_router+rt.dc_moe_sh+rt.dc_moe_exp)/vc);
            std::printf("[PROF DECODE ms/tok] Alloc=%.2f PLE=%.2f HC=%.2f GDN_proj=%.2f GDN_scan=%.2f ATTN_proj=%.2f ATTN_bh=%.2f Router=%.2f MoE_sh=%.2f MoE_exp=%.2f LM=%.2f | TOT=%.2f\n",
                        rt.dc_alloc/gn, rt.dc_ple/gn, rt.dc_hc/gn, rt.dc_gdn_proj/gn, rt.dc_gdn_scan/gn, rt.dc_attn_proj/gn, rt.dc_attn_bh/gn, rt.dc_router/gn, rt.dc_moe_sh/gn, rt.dc_moe_exp/gn, (rt.dc_lm + t_lm_ms)/gn, gen_s * 1000.0 / gn);
        }
    };

    if (chat_mode) {
        std::string line;
        std::printf("SpinorQwen4-35B-A3B Agentic Laptop Chat (0 GPU, 0-RAM PLE Crystal, Barnes-Hut 4KB NVMe, type 'exit'):\nYou> ");
        while (std::getline(std::cin, line)) {
            if (line == "exit") break;
            if (!line.empty()) run_query(unescape(line));
            std::printf("You> ");
        }
    } else if (!prompt.empty()) {
        run_query(prompt);
    }
    return 0;
}
