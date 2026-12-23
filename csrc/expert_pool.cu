#include "common.cuh"
#include "gguf_tables.cuh"

#include <time.h>

#include <type_traits>

#include <atomic>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

/*
 * The GPU expert pool of --expert-compute cpu ("cache mode"): an LRU pool of GPU slots per MoE layer that holds
 * copies of experts from the CPU expert store (csrc/cpu/cpu_experts.cpp), refilled in the background, while the CPU
 * computes the picks of the experts that are not in a slot (the misses) at once.
 *
 * Exactness: the pool kernels compute an expert with the numerics of the CPU kernels (csrc/cpu/cpu_quants.h and
 * cpu_experts.cpp), bit for bit: each run of 32 weights is decoded to the same integers q, scales s and mins m; the
 * products add up per lane l (0 .. 15: values l and l + 16 of each run) in the CPU's order with the same fused
 * multiply-adds; the 16 lanes add up as the CPU's horizontal sum (lanes i and i + 8, then i + 4, i + 2, i + 1); the
 * hidden values go through the CPU's own table of the clamped squared ReLU (seventy_cpu_experts_hidden_table); the
 * output of a pick is its sum times the pick's weight, as the CPU's per-pick rows. pool_merge puts the CPU's rows
 * among the GPU's, and the GPU path's own sum (moe_latent_norm) adds all picks of a token in pick order. So at one
 * pool setting the output of a step does not depend on which picks the pool computes: not on the history or the time
 * a fill takes. (Another setting can give other bits: resident experts compute with the GPU's own kernels, and a
 * layer without a pool adds the GPU's and the CPU's sums in another order.)
 *
 * Fills: pool_classify (one block, in the decode step) takes up to max_fills misses of the call, gives each the least
 * recently used slot that is not in use by the step and not being filled, marks the slot "filling" and writes a
 * request (layer, expert, slot) into a ring in mapped host memory. A host thread (the filler) copies the expert's rows
 * from the CPU store into the slot with cudaMemcpyAsync on its own stream (the copy engine, no SM), then sets the
 * slot's valid flag with a 4-byte copy on the same stream (after the data). Later steps compute the expert's picks
 * in the slot. A slot that is filling is never read and never taken again until it is valid.
 *
 * The block formats and the grid tables are ggml's (ggml-common.h and ggml-quants.c of llama.cpp, MIT License,
 * Copyright (c) 2023-2026 The ggml authors), through csrc/gguf_tables.cuh.
 */

namespace seventy {
namespace {

using namespace gguf;

__device__ __forceinline__ uint32_t pu16(const uint8_t *p) { return p[0] | (static_cast<uint32_t>(p[1]) << 8); }

/* 32 bits from any byte address (two aligned loads and a funnel shift; one when aligned). */
__device__ __forceinline__ uint32_t ldu32(const uint8_t *p) {
  const uintptr_t a = reinterpret_cast<uintptr_t>(p);
  const uint32_t *w = reinterpret_cast<const uint32_t *>(a & ~static_cast<uintptr_t>(3));
  const uint32_t sh = static_cast<uint32_t>(a & 3) * 8;
  return sh ? __funnelshift_r(w[0], w[1], sh) : w[0];
}

__device__ __forceinline__ float pf16(const uint8_t *p) {
  return __half2float(__ushort_as_half(static_cast<unsigned short>(pu16(p))));
}

/* ggml's ksigns of a 7-bit sign index: the index with bit 7 making the byte's parity even (kKsignsIq2xs). */
__device__ __forceinline__ uint32_t ksign(uint32_t v) { return (v & 127u) | ((__popc(v & 127u) & 1u) << 7); }

/* The shared-memory copies of a type's tables (pool_rows_kernel copies them in at its start): 64-bit grids (IQ2, as
   32-bit halves), 32-bit grids (IQ3, IQ1); the 16 values of MXFP4 and IQ4 go to registers (lut). */
struct Tab {
  const uint32_t *g;
  uint32_t lut[4];
};

template <class E>
__device__ __forceinline__ void copy_table(E *dst, const E *src, int n) {
  for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}

/* A type without tables. */
struct NoTab {
  static constexpr int kTabBytes = 16;
  __device__ static Tab setup(uint8_t *) { return {nullptr, {0, 0, 0, 0}}; }
};

/* The table members of a decoder: kTabBytes of shared memory and setup, which copies the grid in (one call by the
   whole block), or the 16 values into registers. */
#define SEVENTY_POOL_GRID(N, SRC)                                                               \
  static constexpr int kTabBytes = static_cast<int>(sizeof(SRC[0])) * (N);                     \
  __device__ static Tab setup(uint8_t *sm) {                                                    \
    using E = std::remove_const_t<std::remove_reference_t<decltype(SRC[0])>>;                  \
    copy_table(reinterpret_cast<E *>(sm), SRC, N);                                              \
    return {reinterpret_cast<const uint32_t *>(sm), {0, 0, 0, 0}};                              \
  }
#define SEVENTY_POOL_VALUES(SRC)                                                                \
  static constexpr int kTabBytes = 16;                                                          \
  __device__ static Tab setup(uint8_t *) {                                                      \
    Tab t = {nullptr, {0, 0, 0, 0}};                                                            \
    for (int i = 0; i < 4; ++i) t.lut[i] = *reinterpret_cast<const uint32_t *>(SRC + 4 * i);    \
    return t;                                                                                   \
  }

/* Entry n (0 .. 15) of the 16 signed byte values in lut. */
__device__ __forceinline__ int lut16(const Tab &t, uint32_t n) {
  const uint32_t lo = __byte_perm(t.lut[0], t.lut[1], n & 7u), hi = __byte_perm(t.lut[2], t.lut[3], n & 7u);
  return static_cast<int8_t>((n & 8u) ? hi : lo);
}

/* Byte j (0 .. 3) of w as an unsigned value. */
__device__ __forceinline__ int byte_of(uint32_t w, int j) { return static_cast<int>((w >> (8 * j)) & 255u); }

/* The 4 bytes of a grid word, negated where bits 0 .. 3 of signs are set. */
__device__ __forceinline__ void grid_values(uint32_t w, uint32_t signs, int *v) {
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] = (signs >> j) & 1u ? -byte_of(w, j) : byte_of(w, j);
}

/* The 4 values pos 4 h .. 4 h + 3 of an IQ1 group (gw: the grid word; low nibbles for h = 0, high for h = 1), as
   8 n + add. */
__device__ __forceinline__ void iq1_values(uint32_t gw, int h, int add, int *v) {
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] = 8 * static_cast<int>((gw >> (8 * j + 4 * h)) & 15u) + add;
}

__device__ __forceinline__ float fmul(float a, float b) { return __fmul_rn(a, b); }

/*
 * The decoders: for run r of a block and the lane quad qd (0 .. 3: the CPU's lanes 4 qd .. 4 qd + 3), the values
 * v[j] = value 4 qd + j and v[4 + j] = value 16 + 4 qd + j of the run (j = 0 .. 3), with the scale and min of each
 * half (s0, m0 for values 0 .. 15, s1, m1 for 16 .. 31). One-scale types have s0 = s1 and no min (kOneScale: the CPU
 * multiplies the run's sum by s once). Each gives the integers and scales of the struct of the same name in
 * csrc/cpu/cpu_quants.h.
 */
struct CQ8_0 : NoTab {
  static constexpr int kValues = 32, kBytes = 34;
  static constexpr bool kOneScale = true;
  __device__ static void get8(const uint8_t *b, int, int qd, const Tab &, int (&v)[8], float &s0, float &s1,
                              float &m0, float &m1) {
    const uint32_t w0 = ldu32(b + 2 + 4 * qd), w1 = ldu32(b + 18 + 4 * qd);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      v[j] = static_cast<int8_t>(w0 >> (8 * j));
      v[4 + j] = static_cast<int8_t>(w1 >> (8 * j));
    }
    s0 = s1 = pf16(b);
    m0 = m1 = 0.0f;
  }
};

/* MXFP4 and IQ4_NL bodies: byte i of the 16 holds value i (low nibble) and value i + 16 (high nibble). */
__device__ __forceinline__ void nibble_table(uint32_t w, const Tab &t, int (&v)[8]) {
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    v[j] = lut16(t, (w >> (8 * j)) & 15u);
    v[4 + j] = lut16(t, (w >> (8 * j + 4)) & 15u);
  }
}

struct CMXFP4 {
  SEVENTY_POOL_VALUES(kValuesMxfp4)
  static constexpr int kValues = 32, kBytes = 17;
  static constexpr bool kOneScale = true;
  __device__ static void get8(const uint8_t *b, int, int qd, const Tab &t, int (&v)[8], float &s0, float &s1,
                              float &m0, float &m1) {
    nibble_table(ldu32(b + 1 + 4 * qd), t, v);
    const uint32_t e = b[0];
    s0 = s1 = __uint_as_float(e < 2 ? 0x00200000u << e : (e - 1) << 23);
    m0 = m1 = 0.0f;
  }
};

struct CIQ4_NL {
  SEVENTY_POOL_VALUES(kValuesIq4nl)
  static constexpr int kValues = 32, kBytes = 18;
  static constexpr bool kOneScale = true;
  __device__ static void get8(const uint8_t *b, int, int qd, const Tab &t, int (&v)[8], float &s0, float &s1,
                              float &m0, float &m1) {
    nibble_table(ldu32(b + 2 + 4 * qd), t, v);
    s0 = s1 = pf16(b);
    m0 = m1 = 0.0f;
  }
};

struct CIQ4_XS {
  SEVENTY_POOL_VALUES(kValuesIq4nl)
  static constexpr int kValues = 256, kBytes = 136;
  static constexpr bool kOneScale = true;
  __device__ static void get8(const uint8_t *b, int r, int qd, const Tab &t, int (&v)[8], float &s0, float &s1,
                              float &m0, float &m1) {
    nibble_table(ldu32(b + 8 + 16 * r + 4 * qd), t, v);
    const uint32_t ls = ((b[4 + r / 2] >> (4 * (r & 1))) & 15u) | (((pu16(b + 2) >> (2 * r)) & 3u) << 4);
    s0 = s1 = fmul(pf16(b), static_cast<float>(static_cast<int>(ls) - 32));
    m0 = m1 = 0.0f;
  }
};

struct CIQ2_XXS {
  SEVENTY_POOL_GRID(256, kIq2xxsGrid)
  static constexpr int kValues = 256, kBytes = 66;
  static constexpr bool kOneScale = true;
  __device__ static void get8(const uint8_t *b, int r, int qd, const Tab &t, int (&v)[8], float &s0, float &s1,
                              float &m0, float &m1) {
    const uint8_t *p = b + 2 + 8 * r;
    const uint32_t aux = ldu32(p + 4);
    const int h = qd & 1;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int g = 2 * u + (qd >> 1);
      grid_values(t.g[2 * p[g] + h], (ksign(aux >> (7 * g)) >> (4 * h)) & 15u, v + 4 * u);
    }
    s0 = s1 = fmul(fmul(pf16(b), 0.125f), static_cast<float>(2 * (aux >> 28) + 1));
    m0 = m1 = 0.0f;
  }
};

struct CIQ2_XS {
  SEVENTY_POOL_GRID(512, kIq2xsGrid)
  static constexpr int kValues = 256, kBytes = 74;
  static constexpr bool kOneScale = false;
  __device__ static void get8(const uint8_t *b, int r, int qd, const Tab &t, int (&v)[8], float &s0, float &s1,
                              float &m0, float &m1) {
    const uint8_t *p = b + 2 + 8 * r;
    const int h = qd & 1;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const uint32_t entry = pu16(p + 2 * (2 * u + (qd >> 1)));
      grid_values(t.g[2 * (entry & 511u) + h], (ksign(entry >> 9) >> (4 * h)) & 15u, v + 4 * u);
    }
    const uint32_t sc = b[66 + r];
    const float d = fmul(pf16(b), 0.125f);
    s0 = fmul(d, static_cast<float>(2 * (sc & 15u) + 1));
    s1 = fmul(d, static_cast<float>(2 * (sc >> 4) + 1));
    m0 = m1 = 0.0f;
  }
};

struct CIQ2_S {
  SEVENTY_POOL_GRID(1024, kIq2sGrid)
  static constexpr int kValues = 256, kBytes = 82;
  static constexpr bool kOneScale = false;
  __device__ static void get8(const uint8_t *b, int r, int qd, const Tab &t, int (&v)[8], float &s0, float &s1,
                              float &m0, float &m1) {
    const uint32_t qh = b[66 + r];
    const int h = qd & 1;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int g = 2 * u + (qd >> 1);
      const uint32_t idx = b[2 + 4 * r + g] | (((qh >> (2 * g)) & 3u) << 8);
      grid_values(t.g[2 * idx + h], (static_cast<uint32_t>(b[34 + 4 * r + g]) >> (4 * h)) & 15u, v + 4 * u);
    }
    const uint32_t sc = b[74 + r];
    const float d = fmul(pf16(b), 0.125f);
    s0 = fmul(d, static_cast<float>(2 * (sc & 15u) + 1));
    s1 = fmul(d, static_cast<float>(2 * (sc >> 4) + 1));
    m0 = m1 = 0.0f;
  }
};

struct CIQ3_XXS {
  SEVENTY_POOL_GRID(256, kIq3xxsGrid)
  static constexpr int kValues = 256, kBytes = 98;
  static constexpr bool kOneScale = true;
  __device__ static void get8(const uint8_t *b, int r, int qd, const Tab &t, int (&v)[8], float &s0, float &s1,
                              float &m0, float &m1) {
    const uint32_t aux = ldu32(b + 66 + 4 * r);
    const uint8_t *p = b + 2 + 8 * r;
    const int h = qd & 1;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int g = 2 * u + (qd >> 1);
      grid_values(t.g[p[4 * u + qd]], (ksign(aux >> (7 * g)) >> (4 * h)) & 15u, v + 4 * u);
    }
    s0 = s1 = fmul(fmul(pf16(b), 0.25f), static_cast<float>(2 * (aux >> 28) + 1));
    m0 = m1 = 0.0f;
  }
};

struct CIQ3_S {
  SEVENTY_POOL_GRID(512, kIq3sGrid)
  static constexpr int kValues = 256, kBytes = 110;
  static constexpr bool kOneScale = true;
  __device__ static void get8(const uint8_t *b, int r, int qd, const Tab &t, int (&v)[8], float &s0, float &s1,
                              float &m0, float &m1) {
    const uint32_t qh = b[66 + r];
    const int h = qd & 1;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int jj = 4 * u + qd;
      const uint32_t idx = b[2 + 8 * r + jj] | (((qh >> jj) & 1u) << 8);
      const int g = 2 * u + (qd >> 1);
      grid_values(t.g[idx], (static_cast<uint32_t>(b[74 + 4 * r + g]) >> (4 * h)) & 15u, v + 4 * u);
    }
    s0 = s1 = fmul(pf16(b), static_cast<float>(2 * ((b[106 + r / 2] >> (4 * (r & 1))) & 15u) + 1));
    m0 = m1 = 0.0f;
  }
};

struct CIQ1_S {
  SEVENTY_POOL_GRID(2048, kIq1sGrid)
  static constexpr int kValues = 256, kBytes = 50;
  static constexpr bool kOneScale = true;
  __device__ static void get8(const uint8_t *b, int r, int qd, const Tab &t, int (&v)[8], float &s0, float &s1,
                              float &m0, float &m1) {
    const uint32_t qh = pu16(b + 34 + 2 * r);
    const uint8_t *p = b + 2 + 4 * r;
    const int add = (qh & 0x8000u) ? -9 : -7;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int g = 2 * u + (qd >> 1);
      iq1_values(t.g[p[g] | (((qh >> (3 * g)) & 7u) << 8)], qd & 1, add, v + 4 * u);
    }
    s0 = s1 = fmul(fmul(pf16(b), 0.125f), static_cast<float>(2 * ((qh >> 12) & 7u) + 1));
    m0 = m1 = 0.0f;
  }
};

struct CIQ1_M {
  SEVENTY_POOL_GRID(2048, kIq1sGrid)
  static constexpr int kValues = 256, kBytes = 56;
  static constexpr bool kOneScale = false;
  __device__ static void get8(const uint8_t *b, int r, int qd, const Tab &t, int (&v)[8], float &s0, float &s1,
                              float &m0, float &m1) {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int g = 2 * u + (qd >> 1);
      const uint32_t qh = b[32 + 2 * r + (g >> 1)];
      const uint32_t idx = b[4 * r + g] | (((g & 1) ? qh << 4 : qh << 8) & 0x700u);
      iq1_values(t.g[idx], qd & 1, (qh & ((g & 1) ? 0x80u : 0x08u)) ? -9 : -7, v + 4 * u);
    }
    const uint32_t sc0 = pu16(b + 48), sc1 = pu16(b + 50), sc2 = pu16(b + 52), sc3 = pu16(b + 54);
    const uint32_t packed = (sc0 >> 12) | ((sc1 >> 8) & 0x00f0u) | ((sc2 >> 4) & 0x0f00u) | (sc3 & 0xf000u);
    const float d = fmul(__half2float(__ushort_as_half(static_cast<unsigned short>(packed))), 0.125f);
    const uint32_t word = pu16(b + 48 + 2 * (r / 2)) >> (6 * (r & 1));
    s0 = fmul(d, static_cast<float>(2 * (word & 7u) + 1));
    s1 = fmul(d, static_cast<float>(2 * ((word >> 3) & 7u) + 1));
    m0 = m1 = 0.0f;
  }
};

/* Bits shift, shift + 1 of each byte of w0 (v[0 .. 3]) and w1 (v[4 .. 7]). */
__device__ __forceinline__ void two_bits(uint32_t w0, uint32_t w1, int shift, int (&v)[8]) {
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    v[j] = (w0 >> (8 * j + shift)) & 3;
    v[4 + j] = (w1 >> (8 * j + shift)) & 3;
  }
}

struct CQ2_K : NoTab {
  static constexpr int kValues = 256, kBytes = 84;
  static constexpr bool kOneScale = false;
  __device__ static void get8(const uint8_t *b, int r, int qd, const Tab &, int (&v)[8], float &s0, float &s1,
                              float &m0, float &m1) {
    const int n = r >> 2, j = r & 3;
    const uint8_t *q = b + 16 + 32 * n + 4 * qd;
    two_bits(ldu32(q), ldu32(q + 16), 2 * j, v);
    const float d = pf16(b + 80), dmin = pf16(b + 82);
    const uint32_t a = b[8 * n + 2 * j], c = b[8 * n + 2 * j + 1];
    s0 = fmul(d, static_cast<float>(a & 15u));
    m0 = fmul(dmin, static_cast<float>(a >> 4));
    s1 = fmul(d, static_cast<float>(c & 15u));
    m1 = fmul(dmin, static_cast<float>(c >> 4));
  }
};

struct CQ3_K : NoTab {
  static constexpr int kValues = 256, kBytes = 110;
  static constexpr bool kOneScale = false;
  __device__ static int scale(const uint8_t *b, int idx) {
    const uint32_t a0 = ldu32(b + 96), a1 = ldu32(b + 100), tmp = ldu32(b + 104);
    uint32_t w;
    switch (idx >> 2) {
      case 0: w = (a0 & 0x0f0f0f0fu) | (((tmp >> 0) & 0x03030303u) << 4); break;
      case 1: w = (a1 & 0x0f0f0f0fu) | (((tmp >> 2) & 0x03030303u) << 4); break;
      case 2: w = ((a0 >> 4) & 0x0f0f0f0fu) | (((tmp >> 4) & 0x03030303u) << 4); break;
      default: w = ((a1 >> 4) & 0x0f0f0f0fu) | (((tmp >> 6) & 0x03030303u) << 4); break;
    }
    return static_cast<int8_t>((w >> (8 * (idx & 3))) & 255u);
  }
  __device__ static void get8(const uint8_t *b, int r, int qd, const Tab &, int (&v)[8], float &s0, float &s1,
                              float &m0, float &m1) {
    const int n = r >> 2, j = r & 3;
    const uint8_t *q = b + 32 + 32 * n + 4 * qd;
    two_bits(ldu32(q), ldu32(q + 16), 2 * j, v);
    const uint32_t h0 = ldu32(b + 4 * qd), h1 = ldu32(b + 16 + 4 * qd);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[i] -= ((h0 >> (8 * i + r)) & 1u) ? 0 : 4;
      v[4 + i] -= ((h1 >> (8 * i + r)) & 1u) ? 0 : 4;
    }
    const float d = pf16(b + 108);
    s0 = fmul(d, static_cast<float>(scale(b, 8 * n + 2 * j) - 32));
    s1 = fmul(d, static_cast<float>(scale(b, 8 * n + 2 * j + 1) - 32));
    m0 = m1 = 0.0f;
  }
};

__device__ __forceinline__ void scale_min_k4(int j, const uint8_t *q, uint32_t &sc, uint32_t &m) {
  if (j < 4) {
    sc = q[j] & 63u;
    m = q[j + 4] & 63u;
  } else {
    sc = (q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4);
    m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
  }
}

/* Nibbles (low, or high with shift 4) of each byte of w0 (v[0 .. 3]) and w1 (v[4 .. 7]). */
__device__ __forceinline__ void nibbles(uint32_t w0, uint32_t w1, int shift, int (&v)[8]) {
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    v[j] = (w0 >> (8 * j + shift)) & 15;
    v[4 + j] = (w1 >> (8 * j + shift)) & 15;
  }
}

struct CQ4_K : NoTab {
  static constexpr int kValues = 256, kBytes = 144;
  static constexpr bool kOneScale = false;
  __device__ static void get8(const uint8_t *b, int r, int qd, const Tab &, int (&v)[8], float &s0, float &s1,
                              float &m0, float &m1) {
    const uint8_t *q = b + 16 + 32 * (r >> 1) + 4 * qd;
    nibbles(ldu32(q), ldu32(q + 16), (r & 1) ? 4 : 0, v);
    uint32_t sc, m;
    scale_min_k4(r, b + 4, sc, m);
    s0 = s1 = fmul(pf16(b), static_cast<float>(sc));
    m0 = m1 = fmul(pf16(b + 2), static_cast<float>(m));
  }
};

struct CQ5_K : NoTab {
  static constexpr int kValues = 256, kBytes = 176;
  static constexpr bool kOneScale = false;
  __device__ static void get8(const uint8_t *b, int r, int qd, const Tab &, int (&v)[8], float &s0, float &s1,
                              float &m0, float &m1) {
    const uint8_t *q = b + 48 + 32 * (r >> 1) + 4 * qd;
    nibbles(ldu32(q), ldu32(q + 16), (r & 1) ? 4 : 0, v);
    const uint32_t h0 = ldu32(b + 16 + 4 * qd), h1 = ldu32(b + 32 + 4 * qd);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[i] += ((h0 >> (8 * i + r)) & 1u) ? 16 : 0;
      v[4 + i] += ((h1 >> (8 * i + r)) & 1u) ? 16 : 0;
    }
    uint32_t sc, m;
    scale_min_k4(r, b + 4, sc, m);
    s0 = s1 = fmul(pf16(b), static_cast<float>(sc));
    m0 = m1 = fmul(pf16(b + 2), static_cast<float>(m));
  }
};

struct CQ6_K : NoTab {
  static constexpr int kValues = 256, kBytes = 210;
  static constexpr bool kOneScale = false;
  __device__ static void get8(const uint8_t *b, int r, int qd, const Tab &, int (&v)[8], float &s0, float &s1,
                              float &m0, float &m1) {
    const int n = r >> 2, c = r & 3;
    const uint8_t *lo = b + 64 * n + 32 * (c & 1) + 4 * qd;
    const uint8_t *hi = b + 128 + 32 * n + 4 * qd;
    nibbles(ldu32(lo), ldu32(lo + 16), (c >> 1) ? 4 : 0, v);
    int hb[8];
    two_bits(ldu32(hi), ldu32(hi + 16), 2 * c, hb);
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = (v[i] | (hb[i] << 4)) - 32;
    const float d = pf16(b + 208);
    s0 = fmul(d, static_cast<float>(static_cast<int8_t>(b[192 + 8 * n + 2 * c])));
    s1 = fmul(d, static_cast<float>(static_cast<int8_t>(b[192 + 8 * n + 2 * c + 1])));
    m0 = m1 = 0.0f;
  }
};

/*
 * The GPU's 32-row tiles of Q4_K and Q5_K (Q4_KT, Q5_KT: kernels.gguf_tile_k; the CPU store of these types holds them
 * so): per tile and block, the C 16-byte chunks of the block one after the other, each as the chunks of the 32 rows
 * in lane order (row 8 qp + 4 h + j of the tile at lane 16 h + 4 qp + j), the bytes of each 4-byte word of chunks
 * 1 .. C - 1 in the order 0, 2, 1, 3. The pool kernels stage a row's block in GGUF order in shared memory and decode
 * it as the GGUF type.
 */
template <class Base, int C>
struct CTiled : Base {
  static constexpr int kChunks = C;
};

using CQ4_KT = CTiled<CQ4_K, 9>;
using CQ5_KT = CTiled<CQ5_K, 11>;

template <class T>
struct TileChunks {
  static constexpr int value = 0;
};
template <class Base, int C>
struct TileChunks<CTiled<Base, C>> {
  static constexpr int value = C;
};

constexpr int kPoolTokens = 8;
constexpr int kClassifyThreads = 256;
constexpr int kPoolThreads = 256;
constexpr int kPoolRows = kPoolThreads / 4;
constexpr int kChunkRuns = 32;

/* A small integer as FP32 without I2F (exact for |q| < 2^22): the bits of 1.5 * 2^23 plus q, less 1.5 * 2^23. */
__device__ __forceinline__ float int_float(int q) { return __int_as_float(0x4B400000 + q) - 12582912.0f; }

/*
 * One block of the CPU kernel's sums for one row: the thread of lane quad qd keeps the CPU's lanes 4 qd + j
 * (j = 0 .. 3) in acc[j][c] and adds, for each run of the block and each activation row c, the products of values
 * 4 qd + j and 16 + 4 qd + j in the CPU's order (dot_n in csrc/cpu/cpu_experts.cpp). xs: the activations of the
 * chunk in FP32, x[c][v] at xs[c * kChunkRuns * 32 + v], v counted from the chunk's first value; r0: the block's first
 * run in the chunk.
 */
template <class T, int kTok>
__device__ __forceinline__ void cpu_block(const uint8_t *__restrict__ blk, int r0, int qd, const Tab &t,
                                          const float *xs, int count, float (&acc)[4][kTok]) {
#pragma unroll
  for (int r = 0; r < T::kValues / 32; ++r) {
    int v[8];
    float s0, s1, m0, m1;
    T::get8(blk, r, qd, t, v, s0, s1, m0, m1);
    float f[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) f[i] = int_float(v[i]);
    const int base = 32 * (r0 + r) + 4 * qd;
    if constexpr (T::kOneScale) {
#pragma unroll
      for (int c = 0; c < kTok; ++c) {
        if (c < count) {
          const float4 xa = *reinterpret_cast<const float4 *>(xs + c * kChunkRuns * 32 + base);
          const float4 xb = *reinterpret_cast<const float4 *>(xs + c * kChunkRuns * 32 + base + 16);
          acc[0][c] = __fmaf_rn(s0, __fmaf_rn(f[4], xb.x, __fmul_rn(f[0], xa.x)), acc[0][c]);
          acc[1][c] = __fmaf_rn(s0, __fmaf_rn(f[5], xb.y, __fmul_rn(f[1], xa.y)), acc[1][c]);
          acc[2][c] = __fmaf_rn(s0, __fmaf_rn(f[6], xb.z, __fmul_rn(f[2], xa.z)), acc[2][c]);
          acc[3][c] = __fmaf_rn(s0, __fmaf_rn(f[7], xb.w, __fmul_rn(f[3], xa.w)), acc[3][c]);
        }
      }
    } else {
      float w[8];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        w[i] = __fmaf_rn(f[i], s0, -m0);
        w[4 + i] = __fmaf_rn(f[4 + i], s1, -m1);
      }
#pragma unroll
      for (int c = 0; c < kTok; ++c) {
        if (c < count) {
          const float4 xa = *reinterpret_cast<const float4 *>(xs + c * kChunkRuns * 32 + base);
          const float4 xb = *reinterpret_cast<const float4 *>(xs + c * kChunkRuns * 32 + base + 16);
          acc[0][c] = __fmaf_rn(w[4], xb.x, __fmaf_rn(w[0], xa.x, acc[0][c]));
          acc[1][c] = __fmaf_rn(w[5], xb.y, __fmaf_rn(w[1], xa.y, acc[1][c]));
          acc[2][c] = __fmaf_rn(w[6], xb.z, __fmaf_rn(w[2], xa.z, acc[2][c]));
          acc[3][c] = __fmaf_rn(w[7], xb.w, __fmaf_rn(w[3], xa.w, acc[3][c]));
        }
      }
    }
  }
}

/*
 * pool_rows_kernel: for every slot of a plan (up to kPoolTokens pairs of one expert per slot), the rows [0, n) of the
 * expert's weights at ptrs[expert] (GGUF rows of row_bytes, or the GPU's tiles of TileChunks<T> chunks) times the
 * activation rows x[pair / row_div] (FP16, ld k), with the CPU kernel's numerics: 4 threads per row, thread qd keeps
 * the CPU's lanes 4 qd .. 4 qd + 3 (cpu_block), then the CPU's horizontal sum (lanes i + 8: threads qd and qd ^ 2;
 * i + 4: qd and qd ^ 1; i + 2 and i + 1 inside the thread). kUp: out is FP16 [pairs, n], the hidden value
 * table[FP16 bits of the sum] (the clamped squared ReLU of the CPU); else out is FP32 [pairs, n], the sum times
 * pair_weight[pair] (or the sum without pair_weight). The type's grid and the activations of kChunkRuns runs at a time
 * (FP32, dynamic shared memory: max_count * kChunkRuns * 32 * 4 bytes) are in shared memory. blockIdx.y is the slot.
 * kTok: the most pairs of a slot that the kernel handles (max_count <= kTok; fewer registers for one token).
 */
template <class T, bool kUp, int kTok>
__global__ void __launch_bounds__(kPoolThreads) pool_rows_kernel(
    void *out, const half *__restrict__ x, int row_div, int k, int n, size_t row_bytes, const int64_t *ptrs,
    const int32_t *order, const int32_t *slot_expert, const int32_t *slot_start, const int32_t *slot_count,
    const int32_t *num_slots, const uint16_t *table, const float *pair_weight, int max_count) {
  constexpr int C = TileChunks<T>::value;
  __shared__ __align__(16) uint8_t tab_mem[T::kTabBytes];
  __shared__ __align__(16) uint8_t stage[C > 0 ? kPoolRows : 1][C > 0 ? 16 * C : 16];
  extern __shared__ __align__(16) float xs[];
  const int slot = blockIdx.y;
  if (slot >= *num_slots) return;
  const Tab t = T::setup(tab_mem);
  const int count = min(slot_count[slot], max_count);
  const int start = slot_start[slot];
  const uint8_t *base = reinterpret_cast<const uint8_t *>(ptrs[slot_expert[slot]]);
  const int qd = threadIdx.x & 3, lr = threadIdx.x >> 2;
  const int row = min(blockIdx.x * kPoolRows + lr, n - 1);
  const bool live = blockIdx.x * kPoolRows + lr < n;
  int pair[kTok];
#pragma unroll
  for (int c = 0; c < kTok; ++c) pair[c] = c < count ? order[start + c] : 0;
  float acc[4][kTok];
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int c = 0; c < kTok; ++c) acc[j][c] = 0.0f;
  const uint8_t *row_ptr = base + static_cast<size_t>(row) * row_bytes;
  const uint8_t *tile = base + static_cast<size_t>(row >> 5) * 32 * row_bytes;
  const int r32 = row & 31;
  const int lane32 = 16 * ((r32 >> 2) & 1) + 4 * (r32 >> 3) + (r32 & 3);
  const int runs = k / 32;
  for (int r0 = 0; r0 < runs; r0 += kChunkRuns) {
    const int nv = 32 * min(kChunkRuns, runs - r0);
    __syncthreads();
    for (int i = threadIdx.x; i < count * nv; i += blockDim.x) {
      const int c = i / nv, v = i % nv;
      int p = pair[0];
#pragma unroll
      for (int cc = 1; cc < kTok; ++cc)
        if (cc == c) p = pair[cc];
      xs[c * kChunkRuns * 32 + v] = __half2float(x[static_cast<size_t>(p / row_div) * k + 32 * r0 + v]);
    }
    __syncthreads();
    for (int bi = r0 * 32 / T::kValues; bi < (32 * r0 + nv) / T::kValues; ++bi) {
      const uint8_t *blk = row_ptr + static_cast<size_t>(bi) * T::kBytes;
      if constexpr (C > 0) {
        __syncwarp();
        for (int ch = qd; ch < C; ch += 4) {
          uint4 w = *reinterpret_cast<const uint4 *>(tile + ((static_cast<size_t>(bi) * C + ch) * 32 + lane32) * 16);
          if (ch > 0) {
            w.x = __byte_perm(w.x, 0, 0x3120);
            w.y = __byte_perm(w.y, 0, 0x3120);
            w.z = __byte_perm(w.z, 0, 0x3120);
            w.w = __byte_perm(w.w, 0, 0x3120);
          }
          *reinterpret_cast<uint4 *>(stage[lr] + 16 * ch) = w;
        }
        __syncwarp();
        blk = stage[lr];
      }
      cpu_block<T, kTok>(blk, bi * (T::kValues / 32) - r0, qd, t, xs, count, acc);
    }
  }
#pragma unroll
  for (int c = 0; c < kTok; ++c) {
    float a[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      a[j] = __fadd_rn(acc[j][c], __shfl_xor_sync(0xffffffffu, acc[j][c], 2));
      a[j] = __fadd_rn(a[j], __shfl_xor_sync(0xffffffffu, a[j], 1));
    }
    acc[0][c] = __fadd_rn(__fadd_rn(a[0], a[2]), __fadd_rn(a[1], a[3]));
  }
  if (!live) return;
#pragma unroll
  for (int c = 0; c < kTok; ++c) {
    if (c < count && (c & 3) == qd) {
      if constexpr (kUp) {
        const uint16_t bits = __half_as_ushort(__float2half_rn(acc[0][c]));
        reinterpret_cast<uint16_t *>(out)[static_cast<size_t>(pair[c]) * n + row] = table[bits];
      } else {
        reinterpret_cast<float *>(out)[static_cast<size_t>(pair[c]) * n + row] =
            pair_weight != nullptr ? __fmul_rn(acc[0][c], pair_weight[pair[c]]) : acc[0][c];
      }
    }
  }
}

template <class T>
int launch_rows(bool up, void *out, const half *x, int row_div, int k, int n, size_t row_bytes, const int64_t *ptrs,
                const int32_t *order, const int32_t *slot_expert, const int32_t *slot_start,
                const int32_t *slot_count, const int32_t *num_slots, int max_slots, const uint16_t *table,
                const float *pair_weight, int max_count, cudaStream_t stream) {
  if (k % T::kValues || k % 32 || row_bytes != static_cast<size_t>(k / T::kValues) * T::kBytes ||
      (TileChunks<T>::value > 0 && n % 32) || max_count < 1 || max_count > kPoolTokens ||
      (T::kValues > 32 && kChunkRuns % (T::kValues / 32)))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  const dim3 grid((n + kPoolRows - 1) / kPoolRows, max_slots);
  const size_t smem = static_cast<size_t>(max_count) * kChunkRuns * 32 * sizeof(float);
  auto go = [&](auto tok) {
    constexpr int kTok = decltype(tok)::value;
    if (up)
      pool_rows_kernel<T, true, kTok><<<grid, kPoolThreads, smem, stream>>>(
          out, x, row_div, k, n, row_bytes, ptrs, order, slot_expert, slot_start, slot_count, num_slots, table,
          nullptr, max_count);
    else
      pool_rows_kernel<T, false, kTok><<<grid, kPoolThreads, smem, stream>>>(
          out, x, row_div, k, n, row_bytes, ptrs, order, slot_expert, slot_start, slot_count, num_slots, table,
          pair_weight, max_count);
  };
  if (max_count == 1)
    go(std::integral_constant<int, 1>());
  else
    go(std::integral_constant<int, kPoolTokens>());
  return launch_status();
}

/*
 * pool_merge_kernel: block p copies the CPU's row p (cpu_out in host memory, FP32 [pairs, dim]) into y when the CPU
 * computed pick p (cpu_ids[p] >= 0, in host memory).
 */
__global__ void __launch_bounds__(256) pool_merge_kernel(float *y, const float *cpu_out, const int32_t *cpu_ids,
                                                         int dim) {
  const int p = blockIdx.x;
  if (__ldcv(cpu_ids + p) < 0) return;
  for (int i = threadIdx.x; i < dim; i += blockDim.x)
    y[static_cast<size_t>(p) * dim + i] = __ldcv(cpu_out + static_cast<size_t>(p) * dim + i);
}

}  // namespace

/*
 * The device state of one layer's pool (pool_classify), passed by value. slot_of [experts]: the expert's slot or -1;
 * owner [slots]: the slot's expert or -1; stamp [slots]: the clock of the call that last used the slot; valid
 * [slots]: 1 when the slot holds its owner's rows (written by the filler), 0 while it fills; clock [1]; ptr_up and
 * ptr_down [experts]: the pointer tables of the pool kernels (set for the experts of the call's hits). The ring
 * (mapped host memory): entries of 4 int32 (layer, expert, slot, 0), ring_size of them; head (device, int64): requests
 * written; pub (mapped): head, published after the entries; tail (mapped): requests the filler has taken. stats
 * (mapped, int64 [4], may be null): picks of host experts, pool hits, fills, fills skipped (no free slot or a full
 * ring); the filler prints their sums over the layers every 10 s.
 */
struct PoolDev {
  int32_t *slot_of;
  int32_t *owner;
  uint32_t *stamp;
  int32_t *valid;
  uint32_t *clock;
  int64_t *ptr_up;
  int64_t *ptr_down;
  int64_t up_base;
  int64_t down_base;
  int64_t up_bytes;
  int64_t down_bytes;
  int32_t *ring;
  int64_t *head;
  int64_t *pub;
  int64_t *tail;
  int64_t *stats;
  int32_t slots;
  int32_t ring_size;
  int32_t layer;
  int32_t pad;
};

namespace {

/*
 * pool_classify_kernel (one block): each pair p of ids (global expert ids; this rank's are e0 .. e1 - 1) goes to
 * exactly one of gids (a local expert outside the host store: the GPU's resident experts), pool_ids (a host expert
 * with a valid slot; both global ids) and cpu_ids (a host expert without one: its local id e - e0, the id of the CPU
 * store); the others get -1. The plan of the pool picks (order, slot_expert,
 * slot_start, slot_count, num_slots: the pool picks of each expert in pick order, in slots of up to kPoolTokens, the
 * experts in the order of their first pool pick) goes to the pool kernels. Then, in every `every`-th call, up to
 * max_fills misses of the call (in pick order, one per expert) take the least recently used slot that the call does
 * not use and that is not filling.
 */
__global__ void __launch_bounds__(kClassifyThreads) pool_classify_kernel(const int32_t *ids, int pairs, int e0,
                                                                         int e1, const int8_t *host_mask, PoolDev pd,
                                                                         int32_t *gids, int32_t *pool_ids,
                                                                         int32_t *cpu_ids, int max_fills, int every,
                                                                         int32_t *order, int32_t *slot_expert,
                                                                         int32_t *slot_start, int32_t *slot_count,
                                                                         int32_t *num_slots) {
  __shared__ int misses[1024];
  __shared__ int sorted[1024];
  __shared__ int pool_e[1024];
  __shared__ int first[1024];
  __shared__ int base[1024];
  __shared__ unsigned long long best;
  __shared__ int n_miss, n_fill, n_skip, n_host, n_hit;
  const int tid = threadIdx.x;
  const uint32_t now = *pd.clock + 1;
  if (tid == 0) n_miss = n_fill = n_skip = n_host = n_hit = 0;
  __syncthreads();
  for (int p = tid; p < pairs; p += blockDim.x) {
    const int id = ids[p];
    int g = -1, h = -1, c = -1;
    if (id >= e0 && id < e1) {
      const int e = id - e0;
      if (!host_mask[e]) {
        g = id;
      } else {
        atomicAdd(&n_host, 1);
        const int s = pd.slot_of[e];
        if (s >= 0 && *reinterpret_cast<volatile int32_t *>(pd.valid + s) == 1) {
          h = id;
          pd.stamp[s] = now;
          pd.ptr_up[e] = pd.up_base + static_cast<int64_t>(s) * pd.up_bytes;
          pd.ptr_down[e] = pd.down_base + static_cast<int64_t>(s) * pd.down_bytes;
          atomicAdd(&n_hit, 1);
        } else {
          c = e;
          if (s < 0) misses[atomicAdd(&n_miss, 1)] = p;
        }
      }
    }
    gids[p] = g;
    pool_ids[p] = h;
    cpu_ids[p] = c;
    pool_e[p] = h >= 0 ? h - e0 : -1;
  }
  __syncthreads();
  for (int p = tid; p < pairs; p += blockDim.x) {
    const int e = pool_e[p];
    int f = -1;
    if (e >= 0)
      for (int q = 0; q <= p; ++q)
        if (pool_e[q] == e) {
          f = q;
          break;
        }
    first[p] = f;
  }
  __syncthreads();
  if (tid == 0) {
    int off = 0, ns = 0;
    for (int p = 0; p < pairs; ++p) {
      if (first[p] != p) continue;
      int cnt = 0;
      for (int q = p; q < pairs; ++q) cnt += pool_e[q] == pool_e[p];
      base[p] = off;
      for (int j = 0; j * kPoolTokens < cnt; ++j) {
        slot_expert[ns] = pool_e[p];
        slot_start[ns] = off + j * kPoolTokens;
        slot_count[ns] = min(kPoolTokens, cnt - j * kPoolTokens);
        ++ns;
      }
      off += cnt;
    }
    *num_slots = ns;
  }
  __syncthreads();
  for (int p = tid; p < pairs; p += blockDim.x) {
    const int f = first[p];
    if (f < 0) continue;
    int rank = 0;
    for (int q = f; q < p; ++q) rank += pool_e[q] == pool_e[p];
    order[base[f] + rank] = p;
  }
  const int nm = n_miss;
  for (int i = tid; i < nm; i += blockDim.x) {
    const int v = misses[i];
    int rank = 0;
    for (int j = 0; j < nm; ++j) rank += misses[j] < v;
    sorted[rank] = v;
  }
  __syncthreads();
  int filled = 0;
  if (now % static_cast<uint32_t>(every) != 0 || pd.slots == 0) max_fills = 0;
  for (int i = 0; i < nm && filled < max_fills; ++i) {
    const int e = ids[sorted[i]] - e0;
    bool dup = false;
    for (int j = 0; j < i; ++j) dup |= ids[sorted[j]] - e0 == e;
    if (dup) continue;
    if (tid == 0) best = ~0ull;
    __syncthreads();
    for (int s = tid; s < pd.slots; s += blockDim.x) {
      const int own = pd.owner[s];
      const bool free = own < 0 || *reinterpret_cast<volatile int32_t *>(pd.valid + s) == 1;
      const uint32_t st = pd.stamp[s];
      if (free && st != now) atomicMin(&best, (static_cast<unsigned long long>(st) << 32) | static_cast<uint32_t>(s));
    }
    __syncthreads();
    const unsigned long long b = best;
    if (b == ~0ull) {
      if (tid == 0) ++n_skip;
      break;
    }
    if (tid == 0) {
      const int64_t head = *pd.head;
      const int64_t tail = *reinterpret_cast<volatile int64_t *>(pd.tail);
      if (head - tail >= pd.ring_size) {
        ++n_skip;
      } else {
        const int s = static_cast<int>(b & 0xffffffffu);
        const int old = pd.owner[s];
        if (old >= 0) pd.slot_of[old] = -1;
        pd.owner[s] = e;
        pd.slot_of[e] = s;
        pd.valid[s] = 0;
        pd.stamp[s] = now;
        int32_t *entry = pd.ring + 4 * (head % pd.ring_size);
        entry[0] = pd.layer;
        entry[1] = e;
        entry[2] = s;
        entry[3] = 0;
        *pd.head = head + 1;
        ++n_fill;
      }
    }
    __syncthreads();
    if (n_skip) break;
    ++filled;
  }
  if (tid == 0) {
    *pd.clock = now;
    if (n_fill) {
      __threadfence_system();
      *reinterpret_cast<volatile int64_t *>(pd.pub) = *pd.head;
    }
    if (pd.stats != nullptr) {
      pd.stats[0] += n_host;
      pd.stats[1] += n_hit;
      pd.stats[2] += n_fill;
      pd.stats[3] += n_skip;
    }
  }
}

/* The filler (host thread): copies requested experts from the CPU store into their slots. */
struct HostPool {
  int64_t up_base = 0, down_base = 0, up_bytes = 0, down_bytes = 0;
  int32_t *valid = nullptr;
  const int64_t *stats = nullptr;
  std::vector<int64_t> host_up, host_down;
};

struct Filler {
  std::mutex mu;
  std::vector<HostPool> pools;
  int32_t *ring = nullptr;
  int64_t *pub = nullptr;
  int64_t *tail = nullptr;
  int ring_size = 0;
  int device = 0;
  int max_inflight = 4;
  bool started = false;
  std::atomic<bool> stop{false};
  std::atomic<long> copies{0};
};

Filler g_filler;

void filler_main() {
  Filler &f = g_filler;
  cudaSetDevice(f.device);
  cudaStream_t stream;
  cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
  int32_t *one = nullptr;
  cudaHostAlloc(reinterpret_cast<void **>(&one), sizeof(int32_t), cudaHostAllocDefault);
  *one = 1;
  std::vector<cudaEvent_t> events(f.max_inflight);
  for (auto &e : events) cudaEventCreateWithFlags(&e, cudaEventDisableTiming);
  long issued = 0;
  int idle = 0;
  long sleep_ns = 20000;
  struct timespec last;
  clock_gettime(CLOCK_MONOTONIC, &last);
  int64_t shown[4] = {0, 0, 0, 0};
  while (!f.stop.load(std::memory_order_relaxed)) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    if (now.tv_sec - last.tv_sec >= 10) {
      last = now;
      int64_t sum[4] = {0, 0, 0, 0};
      {
        std::lock_guard<std::mutex> lock(f.mu);
        for (const HostPool &hp : f.pools)
          if (hp.stats != nullptr)
            for (int i = 0; i < 4; ++i) sum[i] += reinterpret_cast<const volatile int64_t *>(hp.stats)[i];
      }
      if (sum[0] != shown[0]) {
        const double picks = static_cast<double>(sum[0] - shown[0]);
        fprintf(stderr, "seventy expert pool: %lld host picks, %.1f %% in the pool, %lld fills, %lld skipped\n",
                static_cast<long long>(sum[0] - shown[0]), 100.0 * (sum[1] - shown[1]) / picks,
                static_cast<long long>(sum[2] - shown[2]), static_cast<long long>(sum[3] - shown[3]));
        for (int i = 0; i < 4; ++i) shown[i] = sum[i];
      }
    }
    const int64_t pub = *reinterpret_cast<volatile int64_t *>(f.pub);
    int64_t tail = *reinterpret_cast<volatile int64_t *>(f.tail);
    if (tail >= pub) {
      if (++idle > 2000) sleep_ns = sleep_ns < 1000000 ? 2 * sleep_ns : 1000000;
      struct timespec ts = {0, sleep_ns};
      nanosleep(&ts, nullptr);
      continue;
    }
    idle = 0;
    sleep_ns = 20000;
    std::atomic_thread_fence(std::memory_order_acquire);
    while (tail < pub) {
      const int32_t *entry = f.ring + 4 * (tail % f.ring_size);
      const int layer = entry[0], expert = entry[1], slot = entry[2];
      bool ok = false;
      int64_t up_dst = 0, down_dst = 0, up_src = 0, down_src = 0, up_bytes = 0, down_bytes = 0;
      int32_t *valid = nullptr;
      {
        std::lock_guard<std::mutex> lock(f.mu);
        if (layer >= 0 && layer < static_cast<int>(f.pools.size())) {
          const HostPool &hp = f.pools[layer];
          if (expert >= 0 && expert < static_cast<int>(hp.host_up.size()) && hp.host_up[expert] != 0) {
            up_bytes = hp.up_bytes;
            down_bytes = hp.down_bytes;
            up_dst = hp.up_base + slot * up_bytes;
            down_dst = hp.down_base + slot * down_bytes;
            up_src = hp.host_up[expert];
            down_src = hp.host_down[expert];
            valid = hp.valid + slot;
            ok = true;
          }
        }
      }
      if (ok) {
        cudaEvent_t &ev = events[issued % f.max_inflight];
        if (issued >= f.max_inflight) cudaEventSynchronize(ev);
        cudaMemcpyAsync(reinterpret_cast<void *>(up_dst), reinterpret_cast<const void *>(up_src), up_bytes,
                        cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(reinterpret_cast<void *>(down_dst), reinterpret_cast<const void *>(down_src), down_bytes,
                        cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(valid, one, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        cudaEventRecord(ev, stream);
        ++issued;
        f.copies.fetch_add(1, std::memory_order_relaxed);
      }
      ++tail;
      *reinterpret_cast<volatile int64_t *>(f.tail) = tail;
    }
  }
}

}  // namespace
}  // namespace seventy

SEVENTY_API int64_t seventy_expert_pool_bytes() { return sizeof(seventy::PoolDev); }

/* pool_classify on stream (see the kernel): fills in every `every`-th call; the pool plan has room for `pairs` slots.
   pool: a host pointer to a PoolDev. */
SEVENTY_API int seventy_expert_pool_classify(const int32_t *ids, int pairs, int e0, int e1, const int8_t *host_mask,
                                             const void *pool, int32_t *gids, int32_t *pool_ids, int32_t *cpu_ids,
                                             int max_fills, int every, int32_t *order, int32_t *slot_expert,
                                             int32_t *slot_start, int32_t *slot_count, int32_t *num_slots,
                                             cudaStream_t stream) {
  using namespace seventy;
  if (ids == nullptr || host_mask == nullptr || pool == nullptr || gids == nullptr || pool_ids == nullptr ||
      cpu_ids == nullptr || order == nullptr || slot_expert == nullptr || slot_start == nullptr ||
      slot_count == nullptr || num_slots == nullptr || pairs < 0 || pairs > 1024 || e1 < e0 || max_fills < 0 ||
      every < 1)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  PoolDev pd;
  std::memcpy(&pd, pool, sizeof(pd));
  if (pd.slots < 0 || pd.slots > 4096 || pd.ring_size < 1) return SEVENTY_ERR_INVALID_ARGUMENT;
  pool_classify_kernel<<<1, kClassifyThreads, 0, stream>>>(ids, pairs, e0, e1, host_mask, pd, gids, pool_ids, cpu_ids,
                                                           max_fills, every, order, slot_expert, slot_start,
                                                           slot_count, num_slots);
  return launch_status();
}

/*
 * The expert products of a plan with the CPU kernels' numerics (pool_rows_kernel): up (1) writes the FP16 hidden
 * values table[sum] [pairs, n] of x rows pair / row_div, down (0) the FP32 sums [pairs, n] times pair_weight (if
 * given). type_id: the GGUF type of the rows (ggml's numbers; 212, 213: Q4_K and Q5_K tiles), row_bytes: bytes per
 * row of k values, max_count: the most pairs in a slot of the plan (1 .. 8; the shared memory of the activations).
 */
SEVENTY_API int seventy_expert_pool_rows(int up, void *out, const void *x, int row_div, int k, int n,
                                         int64_t row_bytes, int type_id, const int64_t *ptrs, const int32_t *order,
                                         const int32_t *slot_expert, const int32_t *slot_start,
                                         const int32_t *slot_count, const int32_t *num_slots, int max_slots,
                                         const uint16_t *table, const float *pair_weight, int max_count,
                                         cudaStream_t stream) {
  using namespace seventy;
  if (out == nullptr || x == nullptr || ptrs == nullptr || order == nullptr || slot_expert == nullptr ||
      slot_start == nullptr || slot_count == nullptr || num_slots == nullptr || max_slots < 1 || k < 32 || n < 1 ||
      row_div < 1 || (up && table == nullptr))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  const half *xh = static_cast<const half *>(x);
  const size_t rb = static_cast<size_t>(row_bytes);
#define SEVENTY_POOL_TYPE(ID, T)                                                                                   \
  case ID:                                                                                                         \
    return launch_rows<T>(up != 0, out, xh, row_div, k, n, rb, ptrs, order, slot_expert, slot_start, slot_count, \
                          num_slots, max_slots, table, pair_weight, max_count, stream);
  switch (type_id) {
    SEVENTY_POOL_TYPE(8, CQ8_0)
    SEVENTY_POOL_TYPE(10, CQ2_K)
    SEVENTY_POOL_TYPE(11, CQ3_K)
    SEVENTY_POOL_TYPE(12, CQ4_K)
    SEVENTY_POOL_TYPE(13, CQ5_K)
    SEVENTY_POOL_TYPE(14, CQ6_K)
    SEVENTY_POOL_TYPE(16, CIQ2_XXS)
    SEVENTY_POOL_TYPE(17, CIQ2_XS)
    SEVENTY_POOL_TYPE(18, CIQ3_XXS)
    SEVENTY_POOL_TYPE(19, CIQ1_S)
    SEVENTY_POOL_TYPE(20, CIQ4_NL)
    SEVENTY_POOL_TYPE(21, CIQ3_S)
    SEVENTY_POOL_TYPE(22, CIQ2_S)
    SEVENTY_POOL_TYPE(23, CIQ4_XS)
    SEVENTY_POOL_TYPE(29, CIQ1_M)
    SEVENTY_POOL_TYPE(39, CMXFP4)
    SEVENTY_POOL_TYPE(212, CQ4_KT)
    SEVENTY_POOL_TYPE(213, CQ5_KT)
    default:
      return SEVENTY_ERR_INVALID_ARGUMENT;
  }
#undef SEVENTY_POOL_TYPE
}

/* pool_merge_kernel on stream: the CPU's rows of the picks with cpu_ids >= 0 into y FP32 [pairs, dim]. */
SEVENTY_API int seventy_expert_pool_merge(float *y, const float *cpu_out, const int32_t *cpu_ids, int pairs, int dim,
                                          cudaStream_t stream) {
  using namespace seventy;
  if (y == nullptr || cpu_out == nullptr || cpu_ids == nullptr || pairs < 0 || dim < 1)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (pairs == 0) return 0;
  pool_merge_kernel<<<pairs, 256, 0, stream>>>(y, cpu_out, cpu_ids, dim);
  return launch_status();
}

/*
 * Start the filler (once) on device, with the request ring (mapped host memory: ring_size entries of 4 int32), pub
 * and tail (mapped int64), and at most max_inflight fills in flight. Returns 0.
 */
SEVENTY_API int seventy_expert_pool_start(int device, int32_t *ring, int ring_size, int64_t *pub, int64_t *tail,
                                          int max_inflight) {
  using namespace seventy;
  if (g_filler.started) return 0;
  if (ring == nullptr || pub == nullptr || tail == nullptr || ring_size < 1) return SEVENTY_ERR_INVALID_ARGUMENT;
  g_filler.device = device;
  g_filler.ring = ring;
  g_filler.ring_size = ring_size;
  g_filler.pub = pub;
  g_filler.tail = tail;
  g_filler.max_inflight = max_inflight < 1 ? 1 : max_inflight;
  g_filler.started = true;
  std::thread(filler_main).detach();
  return 0;
}

/*
 * Register layer `layer` with the filler: the slot banks (device addresses of slot 0 and the bytes per slot of up and
 * down), the valid flags (device int32 [slots]), the host addresses of each expert's up and down rows in the CPU
 * store (int64 [experts] each; 0 for an expert outside the store) and its statistics (mapped int64 [4], or null).
 * Layers are numbered from 0 in any order.
 */
SEVENTY_API int seventy_expert_pool_add_layer(int layer, int64_t up_base, int64_t up_bytes, int64_t down_base,
                                              int64_t down_bytes, int32_t *valid, const int64_t *host_up,
                                              const int64_t *host_down, int experts, const int64_t *stats) {
  using namespace seventy;
  if (layer < 0 || valid == nullptr || host_up == nullptr || host_down == nullptr || experts < 1)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  std::lock_guard<std::mutex> lock(g_filler.mu);
  if (static_cast<int>(g_filler.pools.size()) <= layer) g_filler.pools.resize(layer + 1);
  HostPool &hp = g_filler.pools[layer];
  hp.up_base = up_base;
  hp.up_bytes = up_bytes;
  hp.down_base = down_base;
  hp.down_bytes = down_bytes;
  hp.valid = valid;
  hp.stats = stats;
  hp.host_up.assign(host_up, host_up + experts);
  hp.host_down.assign(host_down, host_down + experts);
  return 0;
}

/* Fills the filler has issued so far. */
SEVENTY_API int64_t seventy_expert_pool_fills() { return seventy::g_filler.copies.load(); }
