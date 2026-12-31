/*
 * GGUF block decoders for the CPU expert kernels (csrc/cpu/cpu_experts.cpp): AVX-512 (F, BW, VL, DQ) when the
 * compiler targets it, else AVX2 (with FMA, F16C and BMI2). V16 holds 16 FP32 lanes: one 512-bit register, or two
 * 256-bit ones in the same lane order.
 *
 * Each decoder turns one run of 32 values of a block into 32 signed integers q (int8) and the FP32 scale s and min m
 * of each half of 16 values, so that the value is s q - m. These are the integers and scales of the exact GPU kernel
 * (csrc/gguf_gemv.cu: its GQ, GIQ and GMXFP4 traits), so that s q - m is the dequantized FP32 weight of ggml's
 * dequantize_row functions. The block formats and the grid tables are ggml's (ggml/src/ggml-common.h and
 * ggml/src/ggml-quants.c of llama.cpp, MIT License, Copyright (c) 2023-2026 The ggml authors), through
 * csrc/gguf_tables.cuh.
 */
#pragma once

#include <immintrin.h>

#include <cmath>
#include <cstdint>
#include <cstring>

#define __device__
#define __align__(n) alignas(n)
#include "../gguf_tables.cuh"
#undef __align__
#undef __device__

namespace seventy_cpu {

using seventy::gguf::kIq1sGrid;
using seventy::gguf::kIq2sGrid;
using seventy::gguf::kIq2xsGrid;
using seventy::gguf::kIq2xxsGrid;
using seventy::gguf::kIq3sGrid;
using seventy::gguf::kIq3xxsGrid;
using seventy::gguf::kKsignsIq2xs;
using seventy::gguf::kValuesIq4nl;
using seventy::gguf::kValuesMxfp4;

struct Run {
    __m256i q;
    float s[2];
    float m[2];
};

inline float f16(const uint8_t *p) {
    uint16_t h;
    memcpy(&h, p, 2);
    return _cvtsh_ss(h);
}

inline uint16_t u16(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, 2);
    return v;
}

inline uint32_t u32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

inline void set_scales(Run &out, float s0, float s1) {
    out.s[0] = s0;
    out.s[1] = s1;
    out.m[0] = out.m[1] = 0.0f;
}

/* Bytes 0xFF where bit j of mask is set (byte j), else 0. */
inline __m256i byte_mask(uint32_t mask) {
    const __m256i spread = _mm256_shuffle_epi8(
        _mm256_set1_epi32(static_cast<int>(mask)),
        _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3,
                         3));
    const __m256i bits = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ull));
    return _mm256_cmpeq_epi8(_mm256_and_si256(spread, bits), bits);
}

inline __m256i negate_where(__m256i q, uint32_t mask) {
#if defined(__AVX512BW__) && defined(__AVX512VL__)
    return _mm256_mask_sub_epi8(q, static_cast<__mmask32>(mask), _mm256_setzero_si256(), q);
#else
    const __m256i m = byte_mask(mask);
    return _mm256_sub_epi8(_mm256_xor_si256(q, m), m);
#endif
}

/* Bytes 0xFF where v has bit `bit` set, else 0. */
inline __m256i bit_set(__m256i v, int bit) {
    const __m256i b = _mm256_set1_epi8(static_cast<char>(1 << bit));
    return _mm256_cmpeq_epi8(_mm256_and_si256(v, b), b);
}

#if defined(__AVX512F__)
struct V16 {
    __m512 v;
};
inline V16 v16_zero() { return {_mm512_setzero_ps()}; }
inline V16 v16_set1(float a) { return {_mm512_set1_ps(a)}; }
inline V16 v16_load(const float *p) { return {_mm512_loadu_ps(p)}; }
inline V16 v16_from_i8(__m128i q) { return {_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q))}; }
inline V16 v16_mul(V16 a, V16 b) { return {_mm512_mul_ps(a.v, b.v)}; }
inline V16 v16_fmadd(V16 a, V16 b, V16 c) { return {_mm512_fmadd_ps(a.v, b.v, c.v)}; }
inline V16 v16_fmsub(V16 a, V16 b, V16 c) { return {_mm512_fmsub_ps(a.v, b.v, c.v)}; }
inline float v16_sum(V16 a) { return _mm512_reduce_add_ps(a.v); }
inline V16 v16_half(const uint16_t *p) {
    return {_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(p)))};
}
inline void v16_store(float *p, V16 a) { _mm512_storeu_ps(p, a.v); }
#else
struct V16 {
    __m256 lo, hi;
};
inline V16 v16_zero() { return {_mm256_setzero_ps(), _mm256_setzero_ps()}; }
inline V16 v16_set1(float a) { return {_mm256_set1_ps(a), _mm256_set1_ps(a)}; }
inline V16 v16_load(const float *p) { return {_mm256_loadu_ps(p), _mm256_loadu_ps(p + 8)}; }
inline V16 v16_from_i8(__m128i q) {
    return {_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q)),
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q, 8)))};
}
inline V16 v16_mul(V16 a, V16 b) { return {_mm256_mul_ps(a.lo, b.lo), _mm256_mul_ps(a.hi, b.hi)}; }
inline V16 v16_fmadd(V16 a, V16 b, V16 c) {
    return {_mm256_fmadd_ps(a.lo, b.lo, c.lo), _mm256_fmadd_ps(a.hi, b.hi, c.hi)};
}
inline V16 v16_fmsub(V16 a, V16 b, V16 c) {
    return {_mm256_fmsub_ps(a.lo, b.lo, c.lo), _mm256_fmsub_ps(a.hi, b.hi, c.hi)};
}
inline float v16_sum(V16 a) {
    const __m256 s = _mm256_add_ps(a.lo, a.hi);
    __m128 x = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
    x = _mm_add_ps(x, _mm_movehl_ps(x, x));
    x = _mm_add_ss(x, _mm_movehdup_ps(x));
    return _mm_cvtss_f32(x);
}
inline V16 v16_half(const uint16_t *p) {
    return {_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p))),
            _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p + 8)))};
}
inline void v16_store(float *p, V16 a) {
    _mm256_storeu_ps(p, a.lo);
    _mm256_storeu_ps(p + 8, a.hi);
}
#endif

inline uint32_t ksigns(uint32_t v) { return kKsignsIq2xs[v & 127]; }

/* The 32 sign bits of four 7-bit sign indices packed in bits 0 .. 27 of v (ggml's ksigns: bit 7 of each byte makes
   the byte's parity even). */
inline uint32_t ksigns4(uint32_t v) {
    const uint32_t b = _pdep_u32(v, 0x7f7f7f7fu);
    uint32_t p = b ^ (b >> 4);
    p ^= p >> 2;
    p ^= p >> 1;
    return b | (p & 0x01010101u) << 7;
}

inline __m256i grid64(const uint64_t *grid, uint32_t i0, uint32_t i1, uint32_t i2, uint32_t i3) {
    return _mm256_set_epi64x(static_cast<long long>(grid[i3]), static_cast<long long>(grid[i2]),
                             static_cast<long long>(grid[i1]), static_cast<long long>(grid[i0]));
}

inline __m256i grid32x8(const uint32_t *grid, const uint32_t (&i)[8]) {
    return _mm256_setr_epi32(static_cast<int>(grid[i[0]]), static_cast<int>(grid[i[1]]), static_cast<int>(grid[i[2]]),
                             static_cast<int>(grid[i[3]]), static_cast<int>(grid[i[4]]), static_cast<int>(grid[i[5]]),
                             static_cast<int>(grid[i[6]]), static_cast<int>(grid[i[7]]));
}

inline __m256i nibbles_table(const uint8_t *qs16, const int8_t *table) {
    const __m128i tab = _mm_loadu_si128(reinterpret_cast<const __m128i *>(table));
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(qs16));
    const __m128i lo = _mm_and_si128(raw, _mm_set1_epi8(0x0f));
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), _mm_set1_epi8(0x0f));
    return _mm256_set_m128i(_mm_shuffle_epi8(tab, hi), _mm_shuffle_epi8(tab, lo));
}

/* Q8_0: 32 values in 34 bytes (d, 32 int8). */
struct Q8_0 {
    static constexpr bool kOneScale = true;
    static constexpr int kValues = 32, kBytes = 34;
    static inline void decode(const uint8_t *b, int, Run &out) {
        out.q = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + 2));
        const float d = f16(b);
        set_scales(out, d, d);
    }
};

/* Q5_0: 32 values in 22 bytes (d, 32 fifth bits, 16 bytes of 4-bit q: value j low nibble, j + 16 high). q is the
   5-bit value minus 16. */
struct Q5_0 {
    static constexpr bool kOneScale = true;
    static constexpr int kValues = 32, kBytes = 22;
    static inline void decode(const uint8_t *b, int, Run &out) {
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(b + 6));
        const __m128i lo = _mm_and_si128(raw, _mm_set1_epi8(0x0f));
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), _mm_set1_epi8(0x0f));
        const __m256i fifth = _mm256_and_si256(byte_mask(u32(b + 2)), _mm256_set1_epi8(16));
        out.q = _mm256_sub_epi8(_mm256_or_si256(_mm256_set_m128i(hi, lo), fifth), _mm256_set1_epi8(16));
        const float d = f16(b);
        set_scales(out, d, d);
    }
};

/* Q4_0: 32 values in 18 bytes (d, 16 bytes of 4-bit q: value j low nibble, j + 16 high). q is the 4-bit value minus
   8. */
struct Q4_0 {
    static constexpr bool kOneScale = true;
    static constexpr int kValues = 32, kBytes = 18;
    static inline void decode(const uint8_t *b, int, Run &out) {
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(b + 2));
        const __m128i lo = _mm_and_si128(raw, _mm_set1_epi8(0x0f));
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), _mm_set1_epi8(0x0f));
        out.q = _mm256_sub_epi8(_mm256_set_m128i(hi, lo), _mm256_set1_epi8(8));
        const float d = f16(b);
        set_scales(out, d, d);
    }
};

/* Q4_1: 32 values in 20 bytes (d, m, 16 bytes of 4-bit q: value j low nibble, j + 16 high). The weight is q d + m:
   s = d and the run's min is -m. */
struct Q4_1 {
    static constexpr bool kOneScale = false;
    static constexpr int kValues = 32, kBytes = 20;
    static inline void decode(const uint8_t *b, int, Run &out) {
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(b + 4));
        const __m128i lo = _mm_and_si128(raw, _mm_set1_epi8(0x0f));
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), _mm_set1_epi8(0x0f));
        out.q = _mm256_set_m128i(hi, lo);
        const float d = f16(b), m = -f16(b + 2);
        out.s[0] = out.s[1] = d;
        out.m[0] = out.m[1] = m;
    }
};

/* Q5_1: 32 values in 24 bytes (d, m, 32 fifth bits, 16 bytes of 4-bit q as Q4_1). The weight is q d + m. */
struct Q5_1 {
    static constexpr bool kOneScale = false;
    static constexpr int kValues = 32, kBytes = 24;
    static inline void decode(const uint8_t *b, int, Run &out) {
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(b + 8));
        const __m128i lo = _mm_and_si128(raw, _mm_set1_epi8(0x0f));
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), _mm_set1_epi8(0x0f));
        const __m256i fifth = _mm256_and_si256(byte_mask(u32(b + 4)), _mm256_set1_epi8(16));
        out.q = _mm256_or_si256(_mm256_set_m128i(hi, lo), fifth);
        const float d = f16(b), m = -f16(b + 2);
        out.s[0] = out.s[1] = d;
        out.m[0] = out.m[1] = m;
    }
};

/* Q2_0: 64 values in 18 bytes (d, 16 bytes of 2-bit codes: value 4 i + j in bits 2 j of byte i). q is the code
   minus 1. */
struct Q2_0 {
    static constexpr bool kOneScale = true;
    static constexpr int kValues = 64, kBytes = 18;
    static inline void decode(const uint8_t *b, int r, Run &out) {
        uint64_t word;
        memcpy(&word, b + 2 + 8 * r, 8);
        const __m256i rep = _mm256_shuffle_epi8(
            _mm256_set1_epi64x(static_cast<long long>(word)),
            _mm256_setr_epi8(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7,
                             7, 7));
        const __m256i low = _mm256_set1_epi8(0x0f);
        const __m256i j23 = _mm256_set1_epi32(static_cast<int>(0xFFFF0000u));
        const __m256i odd = _mm256_set1_epi16(static_cast<short>(0xFF00));
        const __m256i nib = _mm256_blendv_epi8(_mm256_and_si256(rep, low),
                                               _mm256_and_si256(_mm256_srli_epi16(rep, 4), low), j23);
        const __m256i t_lo = _mm256_setr_epi8(0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0,
                                              1, 2, 3, 0, 1, 2, 3);
        const __m256i t_hi = _mm256_setr_epi8(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 0, 0, 0, 0, 1, 1, 1, 1, 2,
                                              2, 2, 2, 3, 3, 3, 3);
        const __m256i code = _mm256_blendv_epi8(_mm256_shuffle_epi8(t_lo, nib), _mm256_shuffle_epi8(t_hi, nib), odd);
        out.q = _mm256_sub_epi8(code, _mm256_set1_epi8(1));
        const float d = f16(b);
        set_scales(out, d, d);
    }
};

/* MXFP4: 32 values in 17 bytes (E8M0 e, 16 bytes of E2M1 codes: value j low nibble, j + 16 high). q is ggml's
   doubled E2M1 value and s = 2^(e - 128), with the GPU kernel's bit pattern for e < 2 (GMXFP4). */
struct MXFP4 {
    static constexpr bool kOneScale = true;
    static constexpr int kValues = 32, kBytes = 17;
    static inline void decode(const uint8_t *b, int, Run &out) {
        out.q = nibbles_table(b + 1, kValuesMxfp4);
        const uint32_t e = b[0];
        uint32_t bits = e < 2 ? 0x00200000u << e : (e - 1) << 23;
        float s;
        memcpy(&s, &bits, 4);
        set_scales(out, s, s);
    }
};

/* IQ4_NL: 32 values in 18 bytes (d, 16 bytes of 4-bit table indices). */
struct IQ4_NL {
    static constexpr bool kOneScale = true;
    static constexpr int kValues = 32, kBytes = 18;
    static inline void decode(const uint8_t *b, int, Run &out) {
        out.q = nibbles_table(b + 2, kValuesIq4nl);
        const float d = f16(b);
        set_scales(out, d, d);
    }
};

/* IQ4_XS: 256 values in 136 bytes (d, 2 bytes of high scale bits, 4 bytes of low scale bits, 128 bytes of indices,
   16 per sub-block of 32 as IQ4_NL). s = d (ls - 32). */
struct IQ4_XS {
    static constexpr bool kOneScale = true;
    static constexpr int kValues = 256, kBytes = 136;
    static inline void decode(const uint8_t *b, int r, Run &out) {
        out.q = nibbles_table(b + 8 + 16 * r, kValuesIq4nl);
        const uint32_t ls = ((b[4 + r / 2] >> (4 * (r & 1))) & 15) | (((u16(b + 2) >> (2 * r)) & 3) << 4);
        const float s = f16(b) * static_cast<float>(static_cast<int>(ls) - 32);
        set_scales(out, s, s);
    }
};

/* IQ2_XXS: 256 values in 66 bytes (d; per sub-block of 32: 4 grid index bytes and a word of 4 sign indices of 7 bits
   and a 4-bit scale). s = d / 8 (2 ls + 1). */
struct IQ2_XXS {
    static constexpr bool kOneScale = true;
    static constexpr int kValues = 256, kBytes = 66;
    static inline void decode(const uint8_t *b, int r, Run &out) {
        const uint8_t *p = b + 2 + 8 * r;
        const uint32_t aux = u32(p + 4);
        out.q = negate_where(grid64(kIq2xxsGrid, p[0], p[1], p[2], p[3]), ksigns4(aux));
        const float s = f16(b) * 0.125f * static_cast<float>(2 * (aux >> 28) + 1);
        set_scales(out, s, s);
    }
};

/* IQ2_XS: 256 values in 74 bytes (d; 32 16-bit entries of a 9-bit grid index and a 7-bit sign index; 8 bytes of 4-bit
   scales, one per 16 values). s = d / 8 (2 sc + 1). */
struct IQ2_XS {
    static constexpr bool kOneScale = false;
    static constexpr int kValues = 256, kBytes = 74;
    static inline void decode(const uint8_t *b, int r, Run &out) {
        uint64_t w;
        memcpy(&w, b + 2 + 8 * r, 8);
        const uint32_t signs = static_cast<uint32_t>(_pext_u64(w, 0xfe00fe00fe00fe00ull));
        const __m256i g = grid64(kIq2xsGrid, w & 511, (w >> 16) & 511, (w >> 32) & 511, (w >> 48) & 511);
        out.q = negate_where(g, ksigns4(signs));
        const uint32_t sc = b[66 + r];
        const float d = f16(b) * 0.125f;
        set_scales(out, d * static_cast<float>(2 * (sc & 15) + 1), d * static_cast<float>(2 * (sc >> 4) + 1));
    }
};

/* IQ2_S: 256 values in 82 bytes (d; 32 grid index bytes; 32 sign bytes; 8 bytes of 2 high index bits per group of
   8; 8 bytes of 4-bit scales, one per 16 values). s = d / 8 (2 sc + 1). */
struct IQ2_S {
    static constexpr bool kOneScale = false;
    static constexpr int kValues = 256, kBytes = 82;
    static inline void decode(const uint8_t *b, int r, Run &out) {
        const uint8_t *idx = b + 2 + 4 * r;
        const uint32_t qh = b[66 + r];
        const __m256i g = grid64(kIq2sGrid, idx[0] | (qh & 3) << 8, idx[1] | ((qh >> 2) & 3) << 8,
                                 idx[2] | ((qh >> 4) & 3) << 8, idx[3] | ((qh >> 6) & 3) << 8);
        out.q = negate_where(g, u32(b + 34 + 4 * r));
        const uint32_t sc = b[74 + r];
        const float d = f16(b) * 0.125f;
        set_scales(out, d * static_cast<float>(2 * (sc & 15) + 1), d * static_cast<float>(2 * (sc >> 4) + 1));
    }
};

/* IQ3_XXS: 256 values in 98 bytes (d; 64 grid index bytes, 4 values each; per sub-block a word of 4 sign indices of
   7 bits and a 4-bit scale). s = d / 4 (2 ls + 1). */
struct IQ3_XXS {
    static constexpr bool kOneScale = true;
    static constexpr int kValues = 256, kBytes = 98;
    static inline void decode(const uint8_t *b, int r, Run &out) {
        const uint32_t aux = u32(b + 66 + 4 * r);
        const uint8_t *p = b + 2 + 8 * r;
        const uint32_t idx[8] = {p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]};
        out.q = negate_where(grid32x8(kIq3xxsGrid, idx), ksigns4(aux));
        const float s = f16(b) * 0.25f * static_cast<float>(2 * (aux >> 28) + 1);
        set_scales(out, s, s);
    }
};

/* IQ3_S: 256 values in 110 bytes (d; 64 grid index bytes; 8 bytes of ninth index bits; 32 sign bytes; 4 bytes of
   4-bit scales, one per sub-block). s = d (2 sc + 1). */
struct IQ3_S {
    static constexpr bool kOneScale = true;
    static constexpr int kValues = 256, kBytes = 110;
    static inline void decode(const uint8_t *b, int r, Run &out) {
        const uint8_t *p = b + 2 + 8 * r;
        const uint32_t qh = b[66 + r];
        uint32_t idx[8];
        for (int i = 0; i < 8; ++i) idx[i] = p[i] | ((qh >> i) & 1) << 8;
        out.q = negate_where(grid32x8(kIq3sGrid, idx), u32(b + 74 + 4 * r));
        const float s = f16(b) * static_cast<float>(2 * ((b[106 + r / 2] >> (4 * (r & 1))) & 15) + 1);
        set_scales(out, s, s);
    }
};

inline __m256i iq1_groups(__m128i gw) {
    const __m128i lo = _mm_and_si128(gw, _mm_set1_epi8(0x0f));
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(gw, 4), _mm_set1_epi8(0x0f));
    const __m256i n = _mm256_set_m128i(_mm_unpackhi_epi32(lo, hi), _mm_unpacklo_epi32(lo, hi));
    return _mm256_slli_epi16(n, 3);
}

/* IQ1_S: 256 values in 50 bytes (d; 32 grid index bytes; per sub-block a 16-bit word: 3 high index bits per group,
   a 3-bit scale, the delta sign). q = 8 grid + delta (delta -1 or 1, grid -1, 0, 1), s = d / 8 (2 sc + 1). */
struct IQ1_S {
    static constexpr bool kOneScale = true;
    static constexpr int kValues = 256, kBytes = 50;
    static inline void decode(const uint8_t *b, int r, Run &out) {
        const uint32_t qh = u16(b + 34 + 2 * r);
        const uint8_t *p = b + 2 + 4 * r;
        const __m128i gw = _mm_setr_epi32(static_cast<int>(kIq1sGrid[p[0] | (qh & 7) << 8]),
                                          static_cast<int>(kIq1sGrid[p[1] | ((qh >> 3) & 7) << 8]),
                                          static_cast<int>(kIq1sGrid[p[2] | ((qh >> 6) & 7) << 8]),
                                          static_cast<int>(kIq1sGrid[p[3] | ((qh >> 9) & 7) << 8]));
        const int add = (qh & 0x8000) ? -9 : -7;
        out.q = _mm256_add_epi8(iq1_groups(gw), _mm256_set1_epi8(static_cast<char>(add)));
        const float s = f16(b) * 0.125f * static_cast<float>(2 * ((qh >> 12) & 7) + 1);
        set_scales(out, s, s);
    }
};

/* IQ1_M: 256 values in 56 bytes (32 grid index bytes; 16 bytes of 3 high index bits and a delta sign per group of 8;
   8 bytes of 3-bit scales, one per 16 values, whose top 4 bits of each 16-bit word make d). s = d / 8 (2 sc + 1). */
struct IQ1_M {
    static constexpr bool kOneScale = false;
    static constexpr int kValues = 256, kBytes = 56;
    static inline void decode(const uint8_t *b, int r, Run &out) {
        const uint8_t *p = b + 4 * r;
        const uint8_t *h = b + 32 + 2 * r;
        int gw[4];
        int8_t add[4];
        for (int g = 0; g < 4; ++g) {
            const uint32_t qh = h[g >> 1];
            const uint32_t idx = p[g] | (((g & 1) ? qh << 4 : qh << 8) & 0x700);
            gw[g] = static_cast<int>(kIq1sGrid[idx]);
            add[g] = (qh & ((g & 1) ? 0x80 : 0x08)) ? -9 : -7;
        }
        uint64_t lanes[4];
        for (int g = 0; g < 4; ++g) lanes[g] = 0x0101010101010101ULL * static_cast<uint8_t>(add[g]);
        const __m256i adds = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(lanes));
        out.q = _mm256_add_epi8(iq1_groups(_mm_setr_epi32(gw[0], gw[1], gw[2], gw[3])), adds);
        const uint16_t sc0 = u16(b + 48), sc1 = u16(b + 50), sc2 = u16(b + 52), sc3 = u16(b + 54);
        const uint16_t packed = static_cast<uint16_t>((sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) |
                                                      (sc3 & 0xf000));
        const float d = _cvtsh_ss(packed) * 0.125f;
        const uint32_t word = u16(b + 48 + 2 * (r / 2)) >> (6 * (r & 1));
        set_scales(out, d * static_cast<float>(2 * (word & 7) + 1), d * static_cast<float>(2 * ((word >> 3) & 7) + 1));
    }
};

inline __m256i two_bits(const uint8_t *q32, int shift) {
    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q32));
    return _mm256_and_si256(_mm256_srli_epi16(raw, shift), _mm256_set1_epi8(3));
}

/* Q2_K: 256 values in 84 bytes (16 bytes of 4-bit scale and 4-bit min per 16 values; 64 bytes of 2-bit q; d, dmin).
   Run 4 n + j: bits 2 j of qs[32 n .. 32 n + 31], scale bytes 8 n + 2 j and 8 n + 2 j + 1. */
struct Q2_K {
    static constexpr bool kOneScale = false;
    static constexpr int kValues = 256, kBytes = 84;
    static inline void decode(const uint8_t *b, int r, Run &out) {
        const int n = r >> 2, j = r & 3;
        out.q = two_bits(b + 16 + 32 * n, 2 * j);
        const float d = f16(b + 80), dmin = f16(b + 82);
        for (int h = 0; h < 2; ++h) {
            const uint32_t sc = b[8 * n + 2 * j + h];
            out.s[h] = d * static_cast<float>(sc & 15);
            out.m[h] = dmin * static_cast<float>(sc >> 4);
        }
    }
};

/* Q3_K: 256 values in 110 bytes (32 bytes of high bits, 64 bytes of 2-bit q, 12 bytes of 6-bit scales, d). Run
   4 n + j: q = (bits 2 j of qs[32 n + l]) - 4 (high bit 4 n + j of hmask[l] clear), scales 8 n + 2 j (+ 1) less 32. */
struct Q3_K {
    static constexpr bool kOneScale = false;
    static constexpr int kValues = 256, kBytes = 110;
    static inline void decode(const uint8_t *b, int r, Run &out) {
        const int n = r >> 2, j = r & 3;
        const __m256i lo = two_bits(b + 32 + 32 * n, 2 * j);
        const __m256i hm = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b));
        out.q = _mm256_sub_epi8(lo, _mm256_andnot_si256(bit_set(hm, r), _mm256_set1_epi8(4)));
        uint32_t aux[4];
        memcpy(aux, b + 96, 12);
        const uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & 0x0f0f0f0fu) | (((tmp >> 4) & 0x03030303u) << 4);
        aux[3] = ((aux[1] >> 4) & 0x0f0f0f0fu) | (((tmp >> 6) & 0x03030303u) << 4);
        aux[0] = (aux[0] & 0x0f0f0f0fu) | (((tmp >> 0) & 0x03030303u) << 4);
        aux[1] = (aux[1] & 0x0f0f0f0fu) | (((tmp >> 2) & 0x03030303u) << 4);
        const int8_t *scales = reinterpret_cast<const int8_t *>(aux);
        const float d = f16(b + 108);
        set_scales(out, d * static_cast<float>(scales[8 * n + 2 * j] - 32),
                   d * static_cast<float>(scales[8 * n + 2 * j + 1] - 32));
    }
};

inline void scale_min_k4(int j, const uint8_t *q, uint32_t &sc, uint32_t &m) {
    if (j < 4) {
        sc = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

inline __m256i nibble_half(const uint8_t *q32, int high) {
    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q32));
    return _mm256_and_si256(high ? _mm256_srli_epi16(raw, 4) : raw, _mm256_set1_epi8(0x0f));
}

/* Q4_K: 256 values in 144 bytes (d, dmin, 12 bytes of 6-bit scales and mins, 128 bytes of 4-bit q). Run r: the low
   (r even) or high halves of qs[32 (r / 2) ..]; one scale and min per run. */
struct Q4_K {
    static constexpr bool kOneScale = false;
    static constexpr int kValues = 256, kBytes = 144;
    static inline void decode(const uint8_t *b, int r, Run &out) {
        out.q = nibble_half(b + 16 + 32 * (r >> 1), r & 1);
        uint32_t sc, m;
        scale_min_k4(r, b + 4, sc, m);
        const float s = f16(b) * static_cast<float>(sc), mn = f16(b + 2) * static_cast<float>(m);
        out.s[0] = out.s[1] = s;
        out.m[0] = out.m[1] = mn;
    }
};

/* Q5_K: 256 values in 176 bytes (d, dmin, 12 bytes of scales and mins, 32 bytes of fifth bits, 128 bytes of 4-bit
   q). Run r: Q4_K's nibbles plus 16 where bit r of qh[l] is set. */
struct Q5_K {
    static constexpr bool kOneScale = false;
    static constexpr int kValues = 256, kBytes = 176;
    static inline void decode(const uint8_t *b, int r, Run &out) {
        const __m256i lo = nibble_half(b + 48 + 32 * (r >> 1), r & 1);
        const __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + 16));
        out.q = _mm256_add_epi8(lo, _mm256_and_si256(bit_set(qh, r), _mm256_set1_epi8(16)));
        uint32_t sc, m;
        scale_min_k4(r, b + 4, sc, m);
        const float s = f16(b) * static_cast<float>(sc), mn = f16(b + 2) * static_cast<float>(m);
        out.s[0] = out.s[1] = s;
        out.m[0] = out.m[1] = mn;
    }
};

/* Q6_K: 256 values in 210 bytes (128 bytes of low 4 bits, 64 bytes of high 2 bits, 16 int8 scales, d). Run 4 n + c:
   low nibbles (c < 2) or high nibbles of ql[64 n + 32 (c & 1) ..], bits 2 c of qh[32 n + l], q - 32, scales
   8 n + 2 c (+ 1). */
struct Q6_K {
    static constexpr bool kOneScale = false;
    static constexpr int kValues = 256, kBytes = 210;
    static inline void decode(const uint8_t *b, int r, Run &out) {
        const int n = r >> 2, c = r & 3;
        const __m256i lo = nibble_half(b + 64 * n + 32 * (c & 1), c >> 1);
        const __m256i hi = two_bits(b + 128 + 32 * n, 2 * c);
        out.q = _mm256_sub_epi8(_mm256_or_si256(lo, _mm256_slli_epi16(hi, 4)), _mm256_set1_epi8(32));
        const int8_t *sc = reinterpret_cast<const int8_t *>(b + 192);
        const float d = f16(b + 208);
        set_scales(out, d * static_cast<float>(sc[8 * n + 2 * c]), d * static_cast<float>(sc[8 * n + 2 * c + 1]));
    }
};

/* The FP32 weights s q - m of run r of a block: values 0 .. 15 in w0, 16 .. 31 in w1. */
template <class T>
struct Weights {
    static inline void get(const uint8_t *b, int r, V16 &w0, V16 &w1) {
        Run run;
        T::decode(b, r, run);
        const V16 q0 = v16_from_i8(_mm256_castsi256_si128(run.q));
        const V16 q1 = v16_from_i8(_mm256_extracti128_si256(run.q, 1));
        w0 = v16_fmsub(q0, v16_set1(run.s[0]), v16_set1(run.m[0]));
        w1 = v16_fmsub(q1, v16_set1(run.s[1]), v16_set1(run.m[1]));
    }
};

/*
 * The GPU's repacked forms of GGUF rows (seventy/ops/kernels.py: gguf_planar and gguf_tile_k), back to GGUF rows.
 * The CPU store holds the experts in the form of the GPU kernels, so that both read one host copy; a work item first
 * writes its rows as GGUF rows to a buffer of its thread.
 *
 * Planar rows (Q8_0P, IQ4_NLP, Q6_KP): the byte ranges (planes) of all blocks of a row one after the other, the row
 * padded to a multiple of 16 bytes. Tiles (Q4_KT, Q5_KT, Q6_KT): per 32 rows and block, the 16-byte chunks of the
 * block one after the other, each as the chunks of the 32 rows in lane order (row 8 qp + 4 h + j at lane
 * 16 h + 4 qp + j); the bytes of each 4-byte word of the quant chunks in the order 0, 2, 1, 3. Q6_KT: the scales,
 * then per unit u = 2 n + j its two ql chunks and one chunk of the high bit pairs, then the 2 bytes of d of the 32
 * rows.
 */

/* The row in its tile of the lane that holds it. */
inline int tile_row(int lane) { return 8 * ((lane >> 2) & 3) + 4 * (lane >> 4) + (lane & 3); }

/* The bytes of each 4-byte word of v in the order 0, 2, 1, 3. */
inline __m128i word_swap(__m128i v) {
    return _mm_shuffle_epi8(v, _mm_setr_epi8(0, 2, 1, 3, 4, 6, 5, 7, 8, 10, 9, 11, 12, 14, 13, 15));
}

/* Planar rows of blocks [head 2 bytes | Q bytes] (Q8_0P: Q 32; IQ4_NLP: Q 16): the Q plane, then the head plane. */
template <int Q>
inline void unplanar_head2(const uint8_t *src, int nb, uint8_t *dst) {
    const uint8_t *qs = src, *d = src + static_cast<size_t>(nb) * Q;
    for (int b = 0; b < nb; ++b) {
        memcpy(dst + b * (Q + 2), d + 2 * b, 2);
        memcpy(dst + b * (Q + 2) + 2, qs + b * Q, Q);
    }
}

/* Planar Q6_K rows (Q6_KP): the planes ql (128 bytes per block), qh (64), scales (16), d (2). */
inline void unplanar_q6_k(const uint8_t *src, int nb, uint8_t *dst) {
    const size_t n = static_cast<size_t>(nb);
    for (int b = 0; b < nb; ++b) {
        uint8_t *out = dst + 210 * b;
        memcpy(out, src + 128 * b, 128);
        memcpy(out + 128, src + 128 * n + 64 * b, 64);
        memcpy(out + 192, src + 192 * n + 16 * b, 16);
        memcpy(out + 208, src + 208 * n + 2 * b, 2);
    }
}

/* One tile (32 rows) of Q4_KT (C = 9) or Q5_KT (C = 11) as GGUF rows of row_bytes. */
template <int C>
inline void untile_k(const uint8_t *tile, int nb, size_t row_bytes, uint8_t *dst) {
    for (int b = 0; b < nb; ++b)
        for (int ch = 0; ch < C; ++ch)
            for (int lane = 0; lane < 32; ++lane) {
                const uint8_t *src = tile + ((static_cast<size_t>(b) * C + ch) * 32 + lane) * 16;
                __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src));
                if (ch) v = word_swap(v);
                _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + tile_row(lane) * row_bytes + 16 * (C * b + ch)), v);
            }
}

/* The 64 qh bytes of a Q6_K block from the high bit pair chunks of its units: chunk p[n][j] of unit 2 n + j holds,
   at byte 4 w + 2 A + B, bits 2 (2 s + g) of qh[32 n + 8 w + 4 B + 2 s + A] in its bits 4 s + 2 g (g = 0: bits 0,
   1 of qh, from j = 0, and bits 2, 3 from j = 1; g = 1: bits 4, 5 and 6, 7). */
inline void q6_high_bits(const uint8_t *p00, const uint8_t *p01, const uint8_t *p10, const uint8_t *p11,
                         uint8_t *qh) {
    const __m256i gather = _mm256_setr_epi8(0, 2, 0, 2, 1, 3, 1, 3, 4, 6, 4, 6, 5, 7, 5, 7, 8, 10, 8, 10, 9, 11, 9, 11,
                                            12, 14, 12, 14, 13, 15, 13, 15);
    const __m256i high = _mm256_setr_epi8(0, 0, -1, -1, 0, 0, -1, -1, 0, 0, -1, -1, 0, 0, -1, -1, 0, 0, -1, -1, 0, 0,
                                          -1, -1, 0, 0, -1, -1, 0, 0, -1, -1);
    const __m256i three = _mm256_set1_epi8(3);
    const uint8_t *chunks[2][2] = {{p00, p01}, {p10, p11}};
    for (int n = 0; n < 2; ++n) {
        __m256i x[2];
        for (int j = 0; j < 2; ++j) {
            const __m128i c = _mm_loadu_si128(reinterpret_cast<const __m128i *>(chunks[n][j]));
            const __m256i g = _mm256_shuffle_epi8(_mm256_set_m128i(c, c), gather);
            x[j] = _mm256_blendv_epi8(g, _mm256_srli_epi16(g, 4), high);
        }
        const __m256i lo0 = _mm256_and_si256(x[0], three), lo1 = _mm256_and_si256(x[1], three);
        const __m256i hi0 = _mm256_and_si256(_mm256_srli_epi16(x[0], 2), three);
        const __m256i hi1 = _mm256_and_si256(_mm256_srli_epi16(x[1], 2), three);
        const __m256i v = _mm256_or_si256(_mm256_or_si256(lo0, _mm256_slli_epi16(lo1, 2)),
                                          _mm256_or_si256(_mm256_slli_epi16(hi0, 4), _mm256_slli_epi16(hi1, 6)));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(qh + 32 * n), v);
    }
}

/* Block b of 32 planar rows (stride stored_row) as 32 GGUF blocks dst [32][Q + 2] (heads of 2 bytes). */
template <int Q>
inline void gather_planar_head2(const uint8_t *rows, size_t stored_row, const uint8_t *, size_t, int nb, int b,
                                uint8_t *dst) {
    for (int r = 0; r < 32; ++r) {
        const uint8_t *row = rows + r * stored_row;
        memcpy(dst + r * (Q + 2), row + static_cast<size_t>(nb) * Q + 2 * b, 2);
        memcpy(dst + r * (Q + 2) + 2, row + static_cast<size_t>(Q) * b, Q);
    }
}

/* Block b of 32 planar Q6_K rows as 32 GGUF blocks dst [32][210]. */
inline void gather_planar_q6_k(const uint8_t *rows, size_t stored_row, const uint8_t *, size_t, int nb, int b,
                               uint8_t *dst) {
    const size_t n = static_cast<size_t>(nb);
    for (int r = 0; r < 32; ++r) {
        const uint8_t *row = rows + r * stored_row;
        uint8_t *out = dst + 210 * r;
        memcpy(out, row + 128 * b, 128);
        memcpy(out + 128, row + 128 * n + 64 * b, 64);
        memcpy(out + 192, row + 192 * n + 16 * b, 16);
        memcpy(out + 208, row + 208 * n + 2 * b, 2);
    }
}

/* Block b of one tile of Q4_KT (C = 9) or Q5_KT (C = 11) as 32 GGUF blocks dst [32][16 C] in row order. */
template <int C>
inline void gather_tile_k(const uint8_t *tile, size_t, const uint8_t *, size_t, int, int b, uint8_t *dst) {
    for (int ch = 0; ch < C; ++ch)
        for (int lane = 0; lane < 32; ++lane) {
            const uint8_t *src = tile + ((static_cast<size_t>(b) * C + ch) * 32 + lane) * 16;
            __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src));
            if (ch) v = word_swap(v);
            _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + tile_row(lane) * 16 * C + 16 * ch), v);
        }
}

/* Block b of one tile of Q6_KT as 32 GGUF Q6_K blocks at dst + row * stride (row order). */
inline void q6_tile_block(const uint8_t *tile, int b, size_t stride, uint8_t *dst) {
    const uint8_t *base = tile + static_cast<size_t>(b) * 6720;
    for (int lane = 0; lane < 32; ++lane) {
        uint8_t *out = dst + tile_row(lane) * stride;
        auto chunk = [&](int ch) { return base + (ch * 32 + lane) * 16; };
        memcpy(out + 192, chunk(0), 16);
        memcpy(out + 208, base + 13 * 512 + 2 * lane, 2);
        for (int u = 0; u < 4; ++u)
            for (int h = 0; h < 2; ++h) {
                const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i *>(chunk(1 + 3 * u + h)));
                _mm_storeu_si128(reinterpret_cast<__m128i *>(out + 32 * u + 16 * h), word_swap(v));
            }
        q6_high_bits(chunk(3), chunk(6), chunk(9), chunk(12), out + 128);
    }
}

/* Block b of one tile of Q6_KT as 32 GGUF blocks dst [32][210]. */
inline void gather_tile_q6_k(const uint8_t *tile, size_t, const uint8_t *, size_t, int, int b, uint8_t *dst) {
    q6_tile_block(tile, b, 210, dst);
}

/* Half of each E4M3 value (the NVFP4 group scales; byte 0x7F, NaN, is refused when the weights load). */
inline const float *e4m3_half() {
    static const struct Table {
        float v[256];
        Table() {
            for (int b = 0; b < 256; ++b) {
                const int e = (b >> 3) & 15, m = b & 7;
                const float mag = e ? ldexpf(1.0f + m / 8.0f, e - 7) : ldexpf(static_cast<float>(m), -9);
                v[b] = (b & 0x80 ? -0.5f : 0.5f) * mag;
            }
        }
    } table;
    return table.v;
}

/* NVFP4 as gather_nvfp4g writes it from the GPU's GEMM tiles: 64 values in 68 bytes (the E4M3 scales of the 4 groups
   of 16 values, then one E2M1 code per byte). q is ggml's doubled E2M1 value and s half the E4M3 scale, so that s q
   is the weight e2m1 e4m3 exactly (the GPU kernel's weight times 2^7; csrc/nvfp4_gemm.cu). */
struct NVFP4X {
    static constexpr bool kOneScale = false;
    static constexpr int kValues = 64, kBytes = 68;
    static inline void decode(const uint8_t *b, int r, Run &out) {
        const __m128i tab = _mm_loadu_si128(reinterpret_cast<const __m128i *>(kValuesMxfp4));
        out.q = _mm256_shuffle_epi8(_mm256_set_m128i(tab, tab),
                                    _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + 4 + 32 * r)));
        const float *e = e4m3_half();
        set_scales(out, e[b[2 * r]], e[b[2 * r + 1]]);
    }
};

/* Block b (64 values) of one 32-row tile of an NVFP4 weight in the GPU's GEMM form (seventy/nvfp4.py pack_for_gemm:
   codes [k / 32][32 lanes][16 bytes], 4-byte words of 8 codes at nibbles 3, 7, 2, 6, 1, 5, 0, 4; scales [k / 64][32
   lanes][4 bytes]; lane l holds row 8 ((l >> 2) & 3) + (l & 3) + 4 (l >= 16)) as 32 NVFP4X blocks dst [32][68]:
   nvfp4g_block with the block's scales lane_scales [32 lanes][4 bytes]. */
inline void nvfp4g_block(const uint8_t *codes, const uint8_t *lane_scales, int b, uint8_t *dst) {
    const __m256i from_hi = _mm256_setr_epi8(1, 3, -128, -128, 0, 2, -128, -128, 5, 7, -128, -128, 4, 6, -128, -128,
                                             9, 11, -128, -128, 8, 10, -128, -128, 13, 15, -128, -128, 12, 14, -128,
                                             -128);
    const __m256i from_lo = _mm256_setr_epi8(-128, -128, 1, 3, -128, -128, 0, 2, -128, -128, 5, 7, -128, -128, 4, 6,
                                             -128, -128, 9, 11, -128, -128, 8, 10, -128, -128, 13, 15, -128, -128, 12,
                                             14);
    const __m128i low = _mm_set1_epi8(0x0f);
    for (int lane = 0; lane < 32; ++lane) {
        uint8_t *out = dst + (8 * ((lane >> 2) & 3) + (lane & 3) + 4 * (lane >> 4)) * 68;
        memcpy(out, lane_scales + lane * 4, 4);
        for (int c = 0; c < 2; ++c) {
            const __m128i raw = _mm_loadu_si128(
                reinterpret_cast<const __m128i *>(codes + ((static_cast<size_t>(2 * b + c)) * 32 + lane) * 16));
            const __m128i lo = _mm_and_si128(raw, low), hi = _mm_and_si128(_mm_srli_epi16(raw, 4), low);
            const __m256i v = _mm256_or_si256(_mm256_shuffle_epi8(_mm256_set_m128i(hi, hi), from_hi),
                                              _mm256_shuffle_epi8(_mm256_set_m128i(lo, lo), from_lo));
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(out + 4 + 32 * c), v);
        }
    }
}

inline void gather_nvfp4g(const uint8_t *codes, size_t, const uint8_t *scales, size_t, int, int b, uint8_t *dst) {
    nvfp4g_block(codes, scales + static_cast<size_t>(b) * 32 * 4, b, dst);
}

/* gather_nvfp4g of GEMM tiles with one scale per 32 values (repacked MXFP4, seventy/model/latent_moe.py SCALE_GROUP:
   scales [k / 64][32 lanes][2 bytes], those of values 0 .. 31 and 32 .. 63 of each block): each scale goes to both
   of its groups of 16. */
inline void gather_nvfp4g32(const uint8_t *codes, size_t, const uint8_t *scales, size_t, int, int b, uint8_t *dst) {
    uint8_t wide[32 * 4];
    const uint8_t *s = scales + static_cast<size_t>(b) * 32 * 2;
    for (int lane = 0; lane < 32; ++lane) {
        wide[4 * lane] = wide[4 * lane + 1] = s[2 * lane];
        wide[4 * lane + 2] = wide[4 * lane + 3] = s[2 * lane + 1];
    }
    nvfp4g_block(codes, wide, b, dst);
}

/* One tile (32 rows) of Q6_KT as GGUF Q6_K rows of row_bytes. */
inline void untile_q6_k(const uint8_t *tile, int nb, size_t row_bytes, uint8_t *dst) {
    for (int b = 0; b < nb; ++b) q6_tile_block(tile, b, row_bytes, dst + 210 * b);
}

}  // namespace seventy_cpu
