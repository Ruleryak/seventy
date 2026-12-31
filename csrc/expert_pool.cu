#include "common.cuh"
#include "cpu/act_math.h"
#include "gguf_tables.cuh"

#include <time.h>

#include <type_traits>

#include <atomic>
#include <cstdlib>
#include <deque>
#include <memory>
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
 * hidden values go through the CPU's own table of the clamped squared ReLU (seventy_cpu_experts_hidden_table), or,
 * for the gated forms (SwiGLU, SiTU-GLU), through the CPU's gated_value with the exp and tanh of csrc/cpu/act_math.h,
 * which both sides compile; the output of a pick is its sum times the NVFP4 row factor (if any) and the pick's
 * weight, as the CPU's per-pick rows. The repacked forms of the CPU store (tiles, planar rows, NVFP4 GEMM tiles) are
 * read as the CPU reads them: the block of each row in GGUF order first. pool_merge puts the CPU's rows
 * among the GPU's, and the GPU path's own sum (moe_latent_norm) adds all picks of a token in pick order. So at one
 * pool setting the output of a step does not depend on which picks the pool computes: not on the history or the time
 * a fill takes. (Another setting can give other bits: resident experts compute with the GPU's own kernels, and a
 * layer without a pool adds the GPU's and the CPU's sums in another order.)
 *
 * Fills: pool_classify (one block, in the decode step) counts the picks of each host expert (the counts halve every
 * kUseHalfLife calls of the layer) and takes up to max_fills misses of the call, the most used first. A miss takes the
 * slot of the least used expert among the slots that the step does not use and that are not being filled (empty
 * slots first, then the least recently used), and only when the miss has more uses than that expert: so the pool
 * keeps the experts that the recent steps use most, and a pick of an expert that comes up rarely does not push them
 * out. The miss marks the slot "filling" and writes a request (layer, expert, slot, the expert that left the slot or
 * -1) into a ring in mapped host memory. A host thread (the filler) copies the expert's rows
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

/* Q4_0: 32 values in 18 bytes (d, 16 bytes of 4-bit q: value j low nibble, j + 16 high); q - 8. */
struct CQ4_0 : NoTab {
  static constexpr int kValues = 32, kBytes = 18;
  static constexpr bool kOneScale = true;
  __device__ static void get8(const uint8_t *b, int, int qd, const Tab &, int (&v)[8], float &s0, float &s1,
                              float &m0, float &m1) {
    const uint32_t w = ldu32(b + 2 + 4 * qd);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      v[j] = static_cast<int>((w >> (8 * j)) & 15u) - 8;
      v[4 + j] = static_cast<int>((w >> (8 * j + 4)) & 15u) - 8;
    }
    s0 = s1 = pf16(b);
    m0 = m1 = 0.0f;
  }
};

/* Q4_1: 32 values in 20 bytes (d, m, 16 bytes of 4-bit q); the weight q d + m (the run's min is -m). */
struct CQ4_1 : NoTab {
  static constexpr int kValues = 32, kBytes = 20;
  static constexpr bool kOneScale = false;
  __device__ static void get8(const uint8_t *b, int, int qd, const Tab &, int (&v)[8], float &s0, float &s1,
                              float &m0, float &m1) {
    const uint32_t w = ldu32(b + 4 + 4 * qd);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      v[j] = (w >> (8 * j)) & 15u;
      v[4 + j] = (w >> (8 * j + 4)) & 15u;
    }
    s0 = s1 = pf16(b);
    m0 = m1 = -pf16(b + 2);
  }
};

/* Q5_0: 32 values in 22 bytes (d, 32 fifth bits, 16 bytes of 4-bit q); the 5-bit value - 16. */
struct CQ5_0 : NoTab {
  static constexpr int kValues = 32, kBytes = 22;
  static constexpr bool kOneScale = true;
  __device__ static void get8(const uint8_t *b, int, int qd, const Tab &, int (&v)[8], float &s0, float &s1,
                              float &m0, float &m1) {
    const uint32_t h = ldu32(b + 2), w = ldu32(b + 6 + 4 * qd);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      v[j] = static_cast<int>(((w >> (8 * j)) & 15u) | (((h >> (4 * qd + j)) & 1u) << 4)) - 16;
      v[4 + j] = static_cast<int>(((w >> (8 * j + 4)) & 15u) | (((h >> (16 + 4 * qd + j)) & 1u) << 4)) - 16;
    }
    s0 = s1 = pf16(b);
    m0 = m1 = 0.0f;
  }
};

/* Q5_1: 32 values in 24 bytes (d, m, 32 fifth bits, 16 bytes of 4-bit q); the weight q d + m. */
struct CQ5_1 : NoTab {
  static constexpr int kValues = 32, kBytes = 24;
  static constexpr bool kOneScale = false;
  __device__ static void get8(const uint8_t *b, int, int qd, const Tab &, int (&v)[8], float &s0, float &s1,
                              float &m0, float &m1) {
    const uint32_t h = ldu32(b + 4), w = ldu32(b + 8 + 4 * qd);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      v[j] = static_cast<int>(((w >> (8 * j)) & 15u) | (((h >> (4 * qd + j)) & 1u) << 4));
      v[4 + j] = static_cast<int>(((w >> (8 * j + 4)) & 15u) | (((h >> (16 + 4 * qd + j)) & 1u) << 4));
    }
    s0 = s1 = pf16(b);
    m0 = m1 = -pf16(b + 2);
  }
};

/* Q2_0: 64 values in 18 bytes (d, 16 bytes of 2-bit codes: value 4 i + j in bits 2 j of byte i); the code - 1. */
struct CQ2_0 : NoTab {
  static constexpr int kValues = 64, kBytes = 18;
  static constexpr bool kOneScale = true;
  __device__ static void get8(const uint8_t *b, int r, int qd, const Tab &, int (&v)[8], float &s0, float &s1,
                              float &m0, float &m1) {
    const uint32_t c0 = b[2 + 8 * r + qd], c1 = b[6 + 8 * r + qd];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      v[j] = static_cast<int>((c0 >> (2 * j)) & 3u) - 1;
      v[4 + j] = static_cast<int>((c1 >> (2 * j)) & 3u) - 1;
    }
    s0 = s1 = pf16(b);
    m0 = m1 = 0.0f;
  }
};

/* Half of the E4M3 value of byte b (the CPU's e4m3_half table; exact). */
__device__ __forceinline__ float e4m3_half(uint32_t b) {
  const uint32_t e = (b >> 3) & 15u, m = b & 7u;
  const float mag = e ? __uint_as_float(((e + 119u) << 23) | (m << 20)) : __fmul_rn(static_cast<float>(m), 0x1p-10f);
  return (b & 0x80u) ? -mag : mag;
}

/* NVFP4X (the CPU's block of the NVFP4 GEMM tiles): 64 values in 68 bytes (the E4M3 scales of the 4 groups of 16
   values, then one E2M1 code per byte); ggml's doubled E2M1 value times half the E4M3 scale. */
struct CNVFP4X {
  SEVENTY_POOL_VALUES(kValuesMxfp4)
  static constexpr int kValues = 64, kBytes = 68;
  static constexpr bool kOneScale = false;
  __device__ static void get8(const uint8_t *b, int r, int qd, const Tab &t, int (&v)[8], float &s0, float &s1,
                              float &m0, float &m1) {
    const uint32_t w0 = ldu32(b + 4 + 32 * r + 4 * qd), w1 = ldu32(b + 20 + 32 * r + 4 * qd);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      v[j] = lut16(t, (w0 >> (8 * j)) & 15u);
      v[4 + j] = lut16(t, (w1 >> (8 * j)) & 15u);
    }
    s0 = e4m3_half(b[2 * r]);
    s1 = e4m3_half(b[2 * r + 1]);
    m0 = m1 = 0.0f;
  }
};

/*
 * The stored forms of an expert's rows, as the CPU store holds them (csrc/cpu/cpu_quants.h): GGUF rows (FRows: the
 * kernel reads the blocks in place) and the GPU's repacked forms, whose block of a row the row's 4 threads first
 * write to shared memory in GGUF order (stage), as the CPU's gather functions do. FTileK<C>: the 32-row tiles of
 * Q4_K (C = 9) and Q5_K (C = 11): per tile and block, the C 16-byte chunks of the block one after the other, each
 * as the chunks of the 32 rows in lane order (row 8 qp + 4 h + j of the tile at lane 16 h + 4 qp + j), the bytes of
 * each 4-byte word of chunks 1 .. C - 1 in the order 0, 2, 1, 3. FTileQ6: the tiles of Q6_K (the scales, per unit
 * two chunks of low bits and one of high bit pairs, then the 2 bytes of d of the 32 rows). FPlanarHead2<Q>: planar
 * rows of [d | Q bytes] blocks (Q8_0, IQ4_NL, Q2_0: the Q plane, then the d plane). FPlanarQ6: planar Q6_K rows.
 * FNvfp4<G>: the NVFP4 GEMM tiles (codes [k / 32][32 lanes][16 bytes]; scales [k / 64][32 lanes][64 / G bytes] in
 * their own place) as NVFP4X blocks.
 */
struct RowCtx {
  const uint8_t *row;
  const uint8_t *tile;
  const uint8_t *scales;
  int lane;
  int nb;
};

struct FRows {
  static constexpr int kStage = 0;
  __device__ static void stage(const RowCtx &, int, int, uint8_t *) {}
};

__device__ __forceinline__ uint4 word_swap4(uint4 w) {
  w.x = __byte_perm(w.x, 0, 0x3120);
  w.y = __byte_perm(w.y, 0, 0x3120);
  w.z = __byte_perm(w.z, 0, 0x3120);
  w.w = __byte_perm(w.w, 0, 0x3120);
  return w;
}

template <int C>
struct FTileK {
  static constexpr int kStage = 16 * C;
  static constexpr int kChunks = C;
  __device__ static void stage(const RowCtx &c, int bi, int qd, uint8_t *dst) {
    for (int ch = qd; ch < C; ch += 4) {
      const uint4 w =
          *reinterpret_cast<const uint4 *>(c.tile + ((static_cast<size_t>(bi) * C + ch) * 32 + c.lane) * 16);
      *reinterpret_cast<uint4 *>(dst + 16 * ch) = ch > 0 ? word_swap4(w) : w;
    }
  }
};

struct FTileQ6 {
  static constexpr int kStage = 224;
  __device__ static void stage(const RowCtx &c, int bi, int qd, uint8_t *dst) {
    const uint8_t *base = c.tile + static_cast<size_t>(bi) * 6720;
#pragma unroll
    for (int h = 0; h < 2; ++h)
      *reinterpret_cast<uint4 *>(dst + 32 * qd + 16 * h) =
          word_swap4(*reinterpret_cast<const uint4 *>(base + ((1 + 3 * qd + h) * 32 + c.lane) * 16));
    const int n = qd >> 1;
    const uint8_t *p0 = base + ((3 + 6 * n) * 32 + c.lane) * 16, *p1 = base + ((6 + 6 * n) * 32 + c.lane) * 16;
    for (int o = 16 * (qd & 1); o < 16 * (qd & 1) + 16; ++o) {
      const int src = 4 * (o >> 3) + ((o >> 2) & 1) + 2 * (o & 1), sh = (o & 2) ? 4 : 0;
      const uint32_t a = (p0[src] >> sh) & 15u, b = (p1[src] >> sh) & 15u;
      dst[128 + 32 * n + o] = static_cast<uint8_t>((a & 3u) | ((b & 3u) << 2) | ((a >> 2) << 4) | ((b >> 2) << 6));
    }
    if (qd == 0) *reinterpret_cast<uint4 *>(dst + 192) = *reinterpret_cast<const uint4 *>(base + c.lane * 16);
    if (qd == 1) {
      dst[208] = base[13 * 512 + 2 * c.lane];
      dst[209] = base[13 * 512 + 2 * c.lane + 1];
    }
  }
};

template <int Q>
struct FPlanarHead2 {
  static constexpr int kStage = (Q + 2 + 15) / 16 * 16;
  __device__ static void stage(const RowCtx &c, int bi, int qd, uint8_t *dst) {
    const uint8_t *q = c.row + static_cast<size_t>(Q) * bi, *d = c.row + static_cast<size_t>(c.nb) * Q + 2 * bi;
    for (int i = qd; i < Q + 2; i += 4) dst[i] = i < 2 ? d[i] : q[i - 2];
  }
};

struct FPlanarQ6 {
  static constexpr int kStage = 224;
  __device__ static void stage(const RowCtx &c, int bi, int qd, uint8_t *dst) {
    const size_t n = static_cast<size_t>(c.nb), b = static_cast<size_t>(bi);
    for (int i = qd; i < 210; i += 4) {
      const uint8_t *src = i < 128   ? c.row + 128 * b + i
                           : i < 192 ? c.row + 128 * n + 64 * b + (i - 128)
                           : i < 208 ? c.row + 192 * n + 16 * b + (i - 192)
                                     : c.row + 208 * n + 2 * b + (i - 208);
      dst[i] = *src;
    }
  }
};

template <int G>
struct FNvfp4 {
  static constexpr int kStage = 80;
  static constexpr int kGroup = G;
  __device__ static void stage(const RowCtx &c, int bi, int qd, uint8_t *dst) {
    if (qd == 0) {
      if constexpr (G == 16) {
        const uint8_t *s = c.scales + (static_cast<size_t>(bi) * 32 + c.lane) * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) dst[i] = s[i];
      } else {
        const uint8_t *s = c.scales + (static_cast<size_t>(bi) * 32 + c.lane) * 2;
        dst[0] = dst[1] = s[0];
        dst[2] = dst[3] = s[1];
      }
    }
    const int ch = qd >> 1;
    const uint8_t *raw = c.tile + ((static_cast<size_t>(2 * bi + ch)) * 32 + c.lane) * 16;
    for (int o = 16 * (qd & 1); o < 16 * (qd & 1) + 16; ++o) {
      const int q = o >> 2, i = o & 3;
      const uint32_t byte = raw[4 * (q >> 1) + (1 - (q & 1)) + 2 * (i & 1)];
      dst[4 + 32 * ch + o] = static_cast<uint8_t>(i < 2 ? byte >> 4 : byte & 15u);
    }
  }
};

constexpr int kPoolTokens = 8;
constexpr int kPoolParts = 5;
constexpr int kClassifyThreads = 256;
/* Calls of a layer after which the pool halves every expert's use count (pool_classify). */
constexpr uint32_t kUseHalfLife = 1024;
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
 * expert's weights (form F of type T at ptrs[expert] + offset: rows of row_bytes; NVFP4 tiles with their scales at
 * ptrs[expert] + scale_offset, scale_row bytes per row) times the activation rows x[pair / row_div] (FP16, ld k), with
 * the CPU kernel's numerics: 4 threads per row, thread qd keeps the CPU's lanes 4 qd .. 4 qd + 3 (cpu_block), then
 * the CPU's horizontal sum (lanes i + 8: threads qd and qd ^ 2; i + 4: qd and qd ^ 1; i + 2 and i + 1 inside the
 * thread). kUp: out is FP16 [pairs, n], the hidden value table[FP16 bits of the sum] (the clamped squared ReLU of the
 * CPU); else out is FP32 [pairs, n], the sum times alpha[expert * n + row] (the NVFP4 row factor, when given), times
 * pair_weight[pair] (when given), in this order as the CPU. The type's grid and the activations of kChunkRuns runs
 * at a time (FP32, dynamic shared memory: max_count * kChunkRuns * 32 * 4 bytes) are in shared memory; a repacked
 * form's block of each row too (F::stage). blockIdx.y is the slot. kTok: the most pairs of a slot that the kernel
 * handles (max_count <= kTok; fewer registers for one token).
 */
template <class F>
struct IsNvfp4 : std::false_type {};
template <int G>
struct IsNvfp4<FNvfp4<G>> : std::true_type {};

/* PTX prmt in its generic mode: a selector nibble with bit 3 set gives the sign of the selected byte in all 8 bits
   (__byte_perm reads only bits 0 .. 2 of each nibble). */
__device__ __forceinline__ uint32_t prmt_sign(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}

/* The E2M1 codes in the 4 low nibbles of sel as 4 bytes: 16 plus the doubled value of each (kValuesMxfp4), from the
   positive or the negative half of the table by bit 3 of the code. */
__device__ __forceinline__ uint32_t e2m1_biased(uint32_t sel) {
  const uint32_t idx = sel & 0x7777u, sign = sel & 0x8888u;
  const uint32_t pos = __byte_perm(0x13121110u, 0x1C181614u, idx);
  const uint32_t neg = __byte_perm(0x0D0E0F10u, 0x04080A0Cu, idx);
  const uint32_t mask = prmt_sign(0u, 0x80u, sign | (sign >> 1));
  return (pos & ~mask) | (neg & mask);
}

/* Byte j of e2m1_biased's result as the FP32 doubled value (exact: 1.5 * 2^23 + 16 + q, less 1.5 * 2^23 + 16). */
__device__ __forceinline__ float e2m1_value(uint32_t b4, int j) {
  return __fsub_rn(__int_as_float(__byte_perm(b4, 0x4B400000u, 0x7640u | static_cast<uint32_t>(j))), 12582928.0f);
}

/*
 * The two runs of an NVFP4X block of one row, read in place from the NVFP4 GEMM tiles (no staging; the loop loads
 * the next block's words before it computes this one): the thread of lane quad qd reads 4-byte words qd / 2 and
 * 2 + qd / 2 of the row's 16 bytes of each run (values 4 qd .. 4 qd + 3 and 16 + 4 qd .. 16 + 4 qd + 3; the 8 codes
 * of a word at nibbles 3, 7, 2, 6, 1, 5, 0, 4: bytes gsel of the word, high nibbles first), and the row's scale bytes
 * of the block (G = 16: one per 16 values; G = 32: one per run). The products add up as cpu_block does for NVFP4X:
 * e4 is the CPU's e4m3_half table (shared memory), rr the block's first run in the chunk of xs.
 */
struct Nvfp4Words {
  uint32_t w0[2], w1[2], sw;
};

/* The words of NVFP4X block bi that the thread of lane quad qd reads (nvfp4_block): codes of each run, scale bytes
   (G = 32: each run's byte twice, as 4 bytes in the order of G = 16). */
template <int G>
__device__ __forceinline__ Nvfp4Words nvfp4_load(const RowCtx &c, int bi, int qd) {
  const uint32_t *codes =
      reinterpret_cast<const uint32_t *>(c.tile) + (static_cast<size_t>(2 * bi) * 32 + c.lane) * 4 + (qd >> 1);
  Nvfp4Words w;
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    w.w0[r] = codes[r * 128];
    w.w1[r] = codes[r * 128 + 2];
  }
  if constexpr (G == 16) {
    w.sw = *reinterpret_cast<const uint32_t *>(c.scales + (static_cast<size_t>(bi) * 32 + c.lane) * 4);
  } else {
    const uint32_t h = *reinterpret_cast<const uint16_t *>(c.scales + (static_cast<size_t>(bi) * 32 + c.lane) * 2);
    w.sw = (h & 255u) * 0x0101u | (h >> 8) * 0x01010000u;
  }
  return w;
}

template <int kTok>
__device__ __forceinline__ void nvfp4_block(const Nvfp4Words &wd, int rr, int qd, uint32_t gsel, const float *e4,
                                            const float *xs, int count, float (&acc)[4][kTok]) {
  const uint32_t sw = wd.sw;
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const uint32_t a = e2m1_biased(__byte_perm(wd.w0[r], 0u, gsel));
    const uint32_t b = e2m1_biased(__byte_perm(wd.w1[r], 0u, gsel));
    const float s0 = e4[(sw >> (16 * r)) & 255u], s1 = e4[(sw >> (16 * r + 8)) & 255u];
    float w[8];
    w[0] = __fmaf_rn(e2m1_value(a, 1), s0, -0.0f);
    w[1] = __fmaf_rn(e2m1_value(a, 3), s0, -0.0f);
    w[2] = __fmaf_rn(e2m1_value(a, 0), s0, -0.0f);
    w[3] = __fmaf_rn(e2m1_value(a, 2), s0, -0.0f);
    w[4] = __fmaf_rn(e2m1_value(b, 1), s1, -0.0f);
    w[5] = __fmaf_rn(e2m1_value(b, 3), s1, -0.0f);
    w[6] = __fmaf_rn(e2m1_value(b, 0), s1, -0.0f);
    w[7] = __fmaf_rn(e2m1_value(b, 2), s1, -0.0f);
    const int base = 32 * (rr + r) + 4 * qd;
#pragma unroll
    for (int cc = 0; cc < kTok; ++cc) {
      if (cc < count) {
        const float4 xa = *reinterpret_cast<const float4 *>(xs + cc * kChunkRuns * 32 + base);
        const float4 xb = *reinterpret_cast<const float4 *>(xs + cc * kChunkRuns * 32 + base + 16);
        acc[0][cc] = __fmaf_rn(w[4], xb.x, __fmaf_rn(w[0], xa.x, acc[0][cc]));
        acc[1][cc] = __fmaf_rn(w[5], xb.y, __fmaf_rn(w[1], xa.y, acc[1][cc]));
        acc[2][cc] = __fmaf_rn(w[6], xb.z, __fmaf_rn(w[2], xa.z, acc[2][cc]));
        acc[3][cc] = __fmaf_rn(w[7], xb.w, __fmaf_rn(w[3], xa.w, acc[3][cc]));
      }
    }
  }
}

template <class F>
struct IsKTile : std::false_type {};
template <int C>
struct IsKTile<FTileK<C>> : std::true_type {};

/* Byte j of b4 as FP32, less bias: exact for bytes 0 .. 255 (2^23 + the byte, less 2^23 + bias). */
__device__ __forceinline__ float byte_value(uint32_t b4, int j, float bias) {
  return __fsub_rn(__int_as_float(__byte_perm(b4, 0x4B000000u, 0x7540u | static_cast<uint32_t>(j))),
                   __fadd_rn(8388608.0f, bias));
}

/* The products of one run with the activations of xs, added as cpu_block adds a run of a form with mins: w[j] is
   the weight of value 4 qd + j, w[4 + j] that of value 16 + 4 qd + j. */
template <int kTok>
__device__ __forceinline__ void run_products(const float (&w)[8], int run, int qd, const float *xs, int count,
                                             float (&acc)[4][kTok]) {
  const int base = 32 * run + 4 * qd;
#pragma unroll
  for (int cc = 0; cc < kTok; ++cc) {
    if (cc < count) {
      const float4 xa = *reinterpret_cast<const float4 *>(xs + cc * kChunkRuns * 32 + base);
      const float4 xb = *reinterpret_cast<const float4 *>(xs + cc * kChunkRuns * 32 + base + 16);
      acc[0][cc] = __fmaf_rn(w[4], xb.x, __fmaf_rn(w[0], xa.x, acc[0][cc]));
      acc[1][cc] = __fmaf_rn(w[5], xb.y, __fmaf_rn(w[1], xa.y, acc[1][cc]));
      acc[2][cc] = __fmaf_rn(w[6], xb.z, __fmaf_rn(w[2], xa.z, acc[2][cc]));
      acc[3][cc] = __fmaf_rn(w[7], xb.w, __fmaf_rn(w[3], xa.w, acc[3][cc]));
    }
  }
}

/*
 * The 8 runs of Q4_K (C = 9) or Q5_K (C = 11) block bi of one row, read in place from the 32-row tiles (FTileK, no
 * staging): chunk 0 (d, dmin and the 12 scale bytes) as 16 bytes, and word qd of the other chunks (their bytes back
 * in GGUF order), which hold the bytes 4 qd .. 4 qd + 3 and 16 + 4 qd .. of each 32-byte group of qs (and qh). The
 * weights and sums are those of CQ4_K / CQ5_K and cpu_block; rr is the block's first run in the chunk of xs.
 */
template <int C, int kTok>
__device__ __forceinline__ void ktile_block(const RowCtx &c, int bi, int rr, int qd, const float *xs, int count,
                                            float (&acc)[4][kTok]) {
  const uint8_t *base = c.tile + static_cast<size_t>(bi) * C * 512 + c.lane * 16;
  const uint32_t *word = reinterpret_cast<const uint32_t *>(base) + qd;
  constexpr int kQs = C == 9 ? 1 : 3;
  uint32_t w0[4], w1[4], qh0 = 0, qh1 = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    w0[j] = word[(kQs + 2 * j) * 128];
    w1[j] = word[(kQs + 2 * j + 1) * 128];
  }
  if constexpr (C == 11) {
    qh0 = __byte_perm(word[128], 0u, 0x3120u);
    qh1 = __byte_perm(word[256], 0u, 0x3120u);
  }
  const uint4 head = *reinterpret_cast<const uint4 *>(base);
  const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(head.x & 0xffffu)));
  const float dmin = __half2float(__ushort_as_half(static_cast<unsigned short>(head.x >> 16)));
  const uint32_t sw[3] = {head.y, head.z, head.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t a = __byte_perm(w0[j], 0u, 0x3120u), b = __byte_perm(w1[j], 0u, 0x3120u);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int r = 2 * j + h;
      uint32_t n0 = (a >> (4 * h)) & 0x0F0F0F0Fu, n1 = (b >> (4 * h)) & 0x0F0F0F0Fu;
      if constexpr (C == 11) {
        n0 |= ((qh0 >> r) & 0x01010101u) << 4;
        n1 |= ((qh1 >> r) & 0x01010101u) << 4;
      }
      uint32_t sc, m;
      if (r < 4) {
        sc = (sw[0] >> (8 * r)) & 63u;
        m = (sw[1] >> (8 * r)) & 63u;
      } else {
        sc = ((sw[2] >> (8 * (r - 4))) & 0xFu) | (((sw[0] >> (8 * (r - 4) + 6)) & 3u) << 4);
        m = ((sw[2] >> (8 * (r - 4) + 4)) & 0xFu) | (((sw[1] >> (8 * (r - 4) + 6)) & 3u) << 4);
      }
      const float s = fmul(d, static_cast<float>(sc)), mm = fmul(dmin, static_cast<float>(m));
      float w[8];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        w[i] = __fmaf_rn(byte_value(n0, i, 0.0f), s, -mm);
        w[4 + i] = __fmaf_rn(byte_value(n1, i, 0.0f), s, -mm);
      }
      run_products<kTok>(w, rr + r, qd, xs, count, acc);
    }
  }
}

/*
 * The 8 runs of Q6_K block bi of one row, read in place from the 32-row tiles (FTileQ6, no staging): word qd of the
 * low-bit chunks 1 + 3 g and 2 + 3 g (bytes back in GGUF order) for group g of ql, words qd / 2 and 2 + qd / 2 of the
 * high-bit chunks 3 + 6 n and 6 + 6 n (bytes qd % 2 and qd % 2 + 2 of a word hold the 2-bit pairs of the thread's
 * values: nibble 0 for values 0 and 1, nibble 1 for 2 and 3), the 16 scale bytes (chunk 0) and d. The weights and
 * sums are those of CQ6_K and cpu_block; rr is the block's first run in the chunk of xs.
 */
template <int kTok>
__device__ __forceinline__ void q6tile_block(const RowCtx &c, int bi, int rr, int qd, const float *xs, int count,
                                             float (&acc)[4][kTok]) {
  const uint8_t *base = c.tile + static_cast<size_t>(bi) * 6720;
  const uint32_t *word = reinterpret_cast<const uint32_t *>(base + c.lane * 16);
  uint32_t lo[8], hi[2][2][2];
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    lo[2 * g] = word[(1 + 3 * g) * 128 + qd];
    lo[2 * g + 1] = word[(2 + 3 * g) * 128 + qd];
  }
#pragma unroll
  for (int n = 0; n < 2; ++n)
#pragma unroll
    for (int odd = 0; odd < 2; ++odd)
#pragma unroll
      for (int half = 0; half < 2; ++half) hi[n][odd][half] = word[(3 + 6 * n + 3 * odd) * 128 + 2 * half + (qd >> 1)];
  const uint4 scales = *reinterpret_cast<const uint4 *>(base + c.lane * 16);
  const uint32_t sw[4] = {scales.x, scales.y, scales.z, scales.w};
  const float d = __half2float(*reinterpret_cast<const half *>(base + 13 * 512 + 2 * c.lane));
  const uint32_t b0 = qd & 1;
  const uint32_t sel = b0 | ((b0 + 2) << 4) | (b0 << 8) | ((b0 + 2) << 12);
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const int n = r >> 2, cq = r & 3, g = 2 * n + (cq & 1);
    const int shift = (cq >> 1) * 4, pair = 2 * (cq >> 1);
    const uint32_t a = __byte_perm(lo[2 * g], 0u, 0x3120u), b = __byte_perm(lo[2 * g + 1], 0u, 0x3120u);
    float w[8];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const uint32_t y = __byte_perm(hi[n][cq & 1][half], 0u, sel);
      const uint32_t z = ((y >> pair) & 0x00000303u) | ((y >> (4 + pair)) & 0x03030000u);
      const uint32_t q6 = (((half ? b : a) >> shift) & 0x0F0F0F0Fu) | (z << 4);
      const int sb = 8 * n + 2 * cq + half;
      const float s = fmul(d, static_cast<float>(static_cast<int8_t>((sw[sb >> 2] >> (8 * (sb & 3))) & 255u)));
#pragma unroll
      for (int i = 0; i < 4; ++i) w[4 * half + i] = __fmaf_rn(byte_value(q6, i, 32.0f), s, -0.0f);
    }
    run_products<kTok>(w, rr + r, qd, xs, count, acc);
  }
}

/*
 * The part of pool_rows_kernel for one slot of up to kTok pairs (count of them): see the kernel.
 */
template <class T, class F, bool kUp, int kTok>
__device__ __forceinline__ void pool_rows_slot(void *out, const half *__restrict__ x, int row_div, int k, int n,
                                               const RowCtx &rc, int row, bool live, int expert, int start, int count,
                                               const int32_t *order, const Tab &t, uint8_t *stage, const float *e4,
                                               float *xs, const uint16_t *table, const float *alpha,
                                               const float *pair_weight) {
  const int qd = threadIdx.x & 3;
  const uint32_t gsel = (qd & 1) ? 0x20u : 0x31u;
  int pair[kTok];
#pragma unroll
  for (int c = 0; c < kTok; ++c) pair[c] = c < count ? order[start + c] : 0;
  float acc[4][kTok];
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int c = 0; c < kTok; ++c) acc[j][c] = 0.0f;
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
    if constexpr (IsNvfp4<F>::value) {
      const int b1 = (r0 * 32 + nv) / 64;
      Nvfp4Words next = nvfp4_load<F::kGroup>(rc, r0 / 2, qd);
      for (int bi = r0 / 2; bi < b1; ++bi) {
        const Nvfp4Words now = next;
        if (bi + 1 < b1) next = nvfp4_load<F::kGroup>(rc, bi + 1, qd);
        nvfp4_block<kTok>(now, 2 * bi - r0, qd, gsel, e4, xs, count, acc);
      }
    } else if constexpr (IsKTile<F>::value) {
      for (int bi = r0 / 8; bi < (r0 * 32 + nv) / 256; ++bi)
        ktile_block<F::kChunks, kTok>(rc, bi, 8 * bi - r0, qd, xs, count, acc);
    } else if constexpr (std::is_same<F, FTileQ6>::value) {
      for (int bi = r0 / 8; bi < (r0 * 32 + nv) / 256; ++bi)
        q6tile_block<kTok>(rc, bi, 8 * bi - r0, qd, xs, count, acc);
    } else {
      for (int bi = r0 * 32 / T::kValues; bi < (32 * r0 + nv) / T::kValues; ++bi) {
        const uint8_t *blk = rc.row + static_cast<size_t>(bi) * T::kBytes;
        if constexpr (F::kStage > 0) {
          __syncwarp();
          F::stage(rc, bi, qd, stage);
          __syncwarp();
          blk = stage;
        }
        cpu_block<T, kTok>(blk, bi * (T::kValues / 32) - r0, qd, t, xs, count, acc);
      }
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
  const float factor = alpha != nullptr ? alpha[static_cast<size_t>(expert) * n + row] : 1.0f;
#pragma unroll
  for (int c = 0; c < kTok; ++c) {
    if (c < count && (c & 3) == qd) {
      if constexpr (kUp) {
        const uint16_t bits = __half_as_ushort(__float2half_rn(acc[0][c]));
        reinterpret_cast<uint16_t *>(out)[static_cast<size_t>(pair[c]) * n + row] = table[bits];
      } else {
        float v = alpha != nullptr ? __fmul_rn(acc[0][c], factor) : acc[0][c];
        if (pair_weight != nullptr) v = __fmul_rn(v, pair_weight[pair[c]]);
        reinterpret_cast<float *>(out)[static_cast<size_t>(pair[c]) * n + row] = v;
      }
    }
  }
}

/*
 * pool_rows_kernel: for every slot of a plan (up to kPoolTokens pairs of one expert per slot), the rows [0, n) of the
 * expert's weights (form F of type T at ptrs[expert] + offset: rows of row_bytes; NVFP4 tiles with their scales at
 * ptrs[expert] + scale_offset, scale_row bytes per row) times the activation rows x[pair / row_div] (FP16, ld k), with
 * the CPU kernel's numerics: 4 threads per row, thread qd keeps the CPU's lanes 4 qd .. 4 qd + 3 (cpu_block), then
 * the CPU's horizontal sum (lanes i + 8: threads qd and qd ^ 2; i + 4: qd and qd ^ 1; i + 2 and i + 1 inside the
 * thread). kUp: out is FP16 [pairs, n], the hidden value table[FP16 bits of the sum] (the clamped squared ReLU of the
 * CPU); else out is FP32 [pairs, n], the sum times alpha[expert * n + row] (the NVFP4 row factor, when given), times
 * pair_weight[pair] (when given), in this order as the CPU. The type's grid and the activations of kChunkRuns runs
 * at a time (FP32, dynamic shared memory: max_count * kChunkRuns * 32 * 4 bytes) are in shared memory; a repacked
 * form's block of each row too (F::stage), except the NVFP4 tiles and the Q4_K, Q5_K and Q6_K tiles, which each
 * thread reads in place and decodes in registers (nvfp4_block, ktile_block, q6tile_block). blockIdx.y is the slot.
 * kMaxTok: the most pairs of a slot (1, or kPoolTokens); each slot runs with the smallest of 1, 2, 4, 8 pairs that
 * holds its count (fewer registers and products for the usual single pick).
 */
template <class T, class F, bool kUp, int kMaxTok>
__global__ void __launch_bounds__(kPoolThreads) pool_rows_kernel(
    void *out, const half *__restrict__ x, int row_div, int k, int n, size_t row_bytes, const int64_t *ptrs,
    int64_t offset, int64_t scale_offset, int scale_row, const int32_t *order, const int32_t *slot_expert,
    const int32_t *slot_start, const int32_t *slot_count, const int32_t *num_slots, const uint16_t *table,
    const float *alpha, const float *pair_weight, int max_count) {
  __shared__ __align__(16) uint8_t tab_mem[T::kTabBytes];
  constexpr bool kStaged = F::kStage > 0 && !IsNvfp4<F>::value && !IsKTile<F>::value &&
                           !std::is_same<F, FTileQ6>::value;
  __shared__ __align__(16) uint8_t stage[kStaged ? kPoolRows : 1][kStaged ? F::kStage : 16];
  __shared__ float e4[IsNvfp4<F>::value ? 256 : 1];
  extern __shared__ __align__(16) float xs[];
  const int slot = blockIdx.y;
  if (slot >= *num_slots) return;
  const Tab t = T::setup(tab_mem);
  if constexpr (IsNvfp4<F>::value) e4[threadIdx.x & 255] = e4m3_half(threadIdx.x & 255);
  const int count = min(slot_count[slot], max_count);
  const int start = slot_start[slot];
  const int expert = slot_expert[slot];
  const uint8_t *base = reinterpret_cast<const uint8_t *>(ptrs[expert]);
  const int lr = threadIdx.x >> 2;
  const int row = min(blockIdx.x * kPoolRows + lr, n - 1);
  const bool live = blockIdx.x * kPoolRows + lr < n;
  RowCtx rc;
  rc.row = base + offset + static_cast<size_t>(row) * row_bytes;
  rc.tile = base + offset + static_cast<size_t>(row >> 5) * 32 * row_bytes;
  rc.scales = scale_offset >= 0 ? base + scale_offset + static_cast<size_t>(row >> 5) * 32 * scale_row : nullptr;
  const int r32 = row & 31;
  rc.lane = 16 * ((r32 >> 2) & 1) + 4 * (r32 >> 3) + (r32 & 3);
  rc.nb = k / T::kValues;
  uint8_t *st = &stage[kStaged ? lr : 0][0];
#define SEVENTY_POOL_SLOT(N)                                                                                       \
  pool_rows_slot<T, F, kUp, N>(out, x, row_div, k, n, rc, row, live, expert, start, count, order, t, st, e4, xs, \
                               table, alpha, pair_weight)
  if constexpr (kMaxTok == 1) {
    SEVENTY_POOL_SLOT(1);
  } else {
    if (count <= 1)
      SEVENTY_POOL_SLOT(1);
    else if (count <= 2)
      SEVENTY_POOL_SLOT(2);
    else if (count <= 4)
      SEVENTY_POOL_SLOT(4);
    else
      SEVENTY_POOL_SLOT(kPoolTokens);
  }
#undef SEVENTY_POOL_SLOT
}

/* The arguments of the pool kernels' launch for one projection (seventy_expert_pool_rows). */
struct RowsArgs {
  void *out;
  const half *x;
  int row_div, k, n;
  size_t row_bytes;
  const int64_t *ptrs;
  int64_t offset, scale_offset;
  int scale_row;
  const int32_t *order, *slot_expert, *slot_start, *slot_count, *num_slots;
  int max_slots;
  const uint16_t *table;
  const float *alpha, *pair_weight;
  int max_count;
};

template <class T, class F>
int launch_rows(bool up, const RowsArgs &a, cudaStream_t stream) {
  const size_t gguf_row = static_cast<size_t>(a.k / T::kValues) * T::kBytes;
  const bool tiled = F::kStage > 0 && !std::is_same<F, FPlanarQ6>::value &&
                     !std::is_same<F, FPlanarHead2<32>>::value && !std::is_same<F, FPlanarHead2<16>>::value;
  const bool nvfp4 = std::is_same<F, FNvfp4<16>>::value || std::is_same<F, FNvfp4<32>>::value;
  const size_t want = nvfp4 ? static_cast<size_t>(a.k / 2) : F::kStage > 0 && !tiled ? (gguf_row + 15) / 16 * 16
                                                                                     : gguf_row;
  if (a.k % T::kValues || a.k % 32 || a.row_bytes != want || (tiled && a.n % 32) || a.max_count < 1 ||
      a.max_count > kPoolTokens || (T::kValues > 32 && kChunkRuns % (T::kValues / 32)) ||
      (nvfp4 && (a.scale_offset < 0 || a.scale_row != a.k / (std::is_same<F, FNvfp4<16>>::value ? 16 : 32))) ||
      (up && a.alpha != nullptr))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  const dim3 grid((a.n + kPoolRows - 1) / kPoolRows, a.max_slots);
  const size_t smem = static_cast<size_t>(a.max_count) * kChunkRuns * 32 * sizeof(float);
  auto go = [&](auto tok) {
    constexpr int kTok = decltype(tok)::value;
    if (up)
      pool_rows_kernel<T, F, true, kTok><<<grid, kPoolThreads, smem, stream>>>(
          a.out, a.x, a.row_div, a.k, a.n, a.row_bytes, a.ptrs, a.offset, a.scale_offset, a.scale_row, a.order,
          a.slot_expert, a.slot_start, a.slot_count, a.num_slots, a.table, nullptr, nullptr, a.max_count);
    else
      pool_rows_kernel<T, F, false, kTok><<<grid, kPoolThreads, smem, stream>>>(
          a.out, a.x, a.row_div, a.k, a.n, a.row_bytes, a.ptrs, a.offset, a.scale_offset, a.scale_row, a.order,
          a.slot_expert, a.slot_start, a.slot_count, a.num_slots, a.table, a.alpha, a.pair_weight, a.max_count);
  };
  if (a.max_count == 1)
    go(std::integral_constant<int, 1>());
  else
    go(std::integral_constant<int, kPoolTokens>());
  return launch_status();
}

/*
 * pool_gated_kernel: the hidden values h (FP16 [pairs, width]) of the pool's picks (pool_ids[pair] >= 0) from the FP32
 * sums of their gate and up rows (gate[pair * ld + j], up[pair * ld + j]; j = i, or 2 i for interleaved rows, gate
 * and up rows alternating), as the CPU's gated_value: the sums times
 * the pick's scale factor (scale[pair], or 1), rounded to FP16 in mode 0, the activation of csrc/cpu/act_math.h
 * (act 1: SwiGLU; 2: SiTU-GLU with gate_cap, up_cap), rounded to FP16 (NaN as 0x7E00, the host's FP16 of the
 * canonical NaN). blockIdx.y is the pair. terms: the LoRA terms of the gate and up products (FP32 [pairs, 2 width]:
 * gate i at i, up i at width + i; -0.0: none; csrc/lora_pool.cu), added as the CPU's gated_value_lora does (mode 0:
 * to the FP16 product, rounded to FP16 again; mode 1: to the FP32 product), or null.
 */
__device__ __forceinline__ float pool_term(float v, const float *terms, size_t at, int mode) {
  if (terms == nullptr) return v;
  const float d = terms[at];
  if (__float_as_uint(d) == 0x80000000u) return v;
  const float r = seventy_act::add(v, d);
  return mode == 0 ? __half2float(__float2half_rn(r)) : r;
}

__global__ void __launch_bounds__(256) pool_gated_kernel(half *h, const float *gate, const float *up, int ld,
                                                         int width, int interleaved, const float *scale,
                                                         const int32_t *pool_ids, int act, int mode, float gate_cap,
                                                         float up_cap, const float *terms) {
  const int p = blockIdx.y;
  if (pool_ids[p] < 0) return;
  const float s = scale != nullptr ? scale[p] : 1.0f;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < width; i += gridDim.x * blockDim.x) {
    const int j = interleaved ? 2 * i : i;
    float g = seventy_act::mul(gate[static_cast<size_t>(p) * ld + j], s);
    float u = seventy_act::mul(up[static_cast<size_t>(p) * ld + j], s);
    if (mode == 0) {
      g = __half2float(__float2half_rn(g));
      u = __half2float(__float2half_rn(u));
    }
    g = pool_term(g, terms, static_cast<size_t>(p) * 2 * width + i, mode);
    u = pool_term(u, terms, static_cast<size_t>(p) * 2 * width + width + i, mode);
    const float v = act == 1 ? seventy_act::swiglu(g, u) : seventy_act::situ(g, u, gate_cap, up_cap);
    h[static_cast<size_t>(p) * width + i] = v != v ? __ushort_as_half(0x7e00) : __float2half_rn(v);
  }
}

/*
 * pool_relu2_kernel: the hidden values h (FP16 [pairs, width]) of the pool's picks (pool_ids[pair] >= 0) of the latent
 * MoE from the FP32 up sums (s[pair * ld + i]; times the NVFP4 row factor already), as the CPU's hidden_value: mode 0
 * rounds the sum to FP16 first; relu2_clamp of csrc/cpu/act_math.h (clamp, the host's inv_clamp); rounded to FP16.
 * blockIdx.y is the pair. terms: the LoRA terms of the up products (FP32 [pairs, width], -0.0: none), as in
 * pool_gated_kernel, or null.
 */
__global__ void __launch_bounds__(256) pool_relu2_kernel(half *h, const float *s, int ld, int width,
                                                         const int32_t *pool_ids, float clamp, float inv_clamp,
                                                         int mode, const float *terms) {
  const int p = blockIdx.y;
  if (pool_ids[p] < 0) return;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < width; i += gridDim.x * blockDim.x) {
    float v = s[static_cast<size_t>(p) * ld + i];
    if (mode == 0) v = __half2float(__float2half_rn(v));
    v = pool_term(v, terms, static_cast<size_t>(p) * width + i, mode);
    h[static_cast<size_t>(p) * width + i] = __float2half_rn(seventy_act::relu2_clamp(v, clamp, inv_clamp));
  }
}

/*
 * pool_merge_kernel: block p copies the CPU's row p (cpu_out in host memory, FP32 [pairs, dim]) into y when the CPU
 * computed pick p (cpu_ids[p] >= 0, in host memory). One thread reads the id: every volatile read of host memory is
 * its own transfer over PCIe (256 threads reading one id took 45 us for 8 picks on a V100), the row in 16-byte reads.
 */
__global__ void __launch_bounds__(256) pool_merge_kernel(float *y, const float *cpu_out, const int32_t *cpu_ids,
                                                         int dim) {
  __shared__ int id;
  const int p = blockIdx.x;
  if (threadIdx.x == 0) id = __ldcv(cpu_ids + p);
  __syncthreads();
  if (id < 0) return;
  const size_t row = static_cast<size_t>(p) * dim;
  if ((dim & 3) == 0) {
    const float4 *src = reinterpret_cast<const float4 *>(cpu_out + row);
    float4 *dst = reinterpret_cast<float4 *>(y + row);
    const int n4 = dim / 4;
    for (int i0 = threadIdx.x; i0 < n4; i0 += 4 * blockDim.x) {
      float4 v[4];
#pragma unroll
      for (int j = 0; j < 4; ++j)
        if (i0 + j * blockDim.x < n4) v[j] = __ldcv(src + i0 + j * blockDim.x);
#pragma unroll
      for (int j = 0; j < 4; ++j)
        if (i0 + j * blockDim.x < n4) dst[i0 + j * blockDim.x] = v[j];
    }
    return;
  }
  for (int i = threadIdx.x; i < dim; i += blockDim.x) y[row + i] = __ldcv(cpu_out + row + i);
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
 * ring); the filler prints their sums over the layers every 10 s. uses [experts]: the use count of each host expert.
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
  uint32_t *uses;
  int32_t slots;
  int32_t ring_size;
  int32_t layer;
  int32_t swap;
  int64_t *taken;
  const int64_t *freed;
  int32_t *clock_host;
  int64_t spares;
  int32_t *incoming;
};

namespace {

/*
 * pool_classify_kernel (one block): each pair p of ids (global expert ids; this rank's are e0 .. e1 - 1) goes to
 * exactly one of gids (a local expert outside the host store: the GPU's resident experts), pool_ids (a host expert
 * with a valid slot; both global ids) and cpu_ids (a host expert without one: its local id e - e0, the id of the CPU
 * store); the others get -1. The plan of the pool picks (order, slot_expert,
 * slot_start, slot_count, num_slots: the pool picks of each expert in pick order, in slots of up to kPoolTokens, the
 * experts in the order of their first pool pick) goes to the pool kernels. Every pick of a host expert adds 1 to its
 * use count (uses; halved every kUseHalfLife calls). Then, in every `every`-th call, up to max_fills misses of the
 * call (one per expert, the most used first) take the slot of the least used expert (empty slots first; equal
 * counts: the least recently used) that the call does not use and that is not filling, when the miss has more uses.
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
  __shared__ int count_of[1024];
  __shared__ unsigned long long best;
  __shared__ int n_miss, n_fill, n_skip, n_host, n_hit, n_slots, n_next, n_retire;
  __shared__ int retire[64];
  const int tid = threadIdx.x;
  const uint32_t now = *pd.clock + 1;
  if (tid == 0) n_miss = n_fill = n_skip = n_host = n_hit = n_slots = n_next = n_retire = 0;
  __syncthreads();
  if (pd.swap) {
    for (int s = tid; s < pd.slots; s += blockDim.x)
      if (*reinterpret_cast<volatile int32_t *>(pd.valid + s) == 3) {
        const int i = atomicAdd(&n_retire, 1);
        if (i < 64) retire[i] = s;
      }
    __syncthreads();
    if (tid == 0)
      for (int i = 0; i < min(n_retire, 64); ++i) {
        const int64_t head = *pd.head;
        if (head - *reinterpret_cast<volatile int64_t *>(pd.tail) >= pd.ring_size) break;
        const int s = retire[i];
        pd.valid[s] = 0;
        pd.owner[s] = pd.incoming[s];
        int32_t *entry = pd.ring + 4 * (head % pd.ring_size);
        entry[0] = pd.layer;
        entry[1] = pd.incoming[s];
        entry[2] = s;
        entry[3] = -2;
        *pd.head = head + 1;
        ++n_next;
      }
    __syncthreads();
  }
  for (int p = tid; p < pairs; p += blockDim.x) {
    const int id = ids[p];
    int g = -1, h = -1, c = -1;
    if (id >= e0 && id < e1) {
      const int e = id - e0;
      if (!host_mask[e]) {
        g = id;
      } else {
        atomicAdd(&n_host, 1);
        atomicAdd(pd.uses + e, 1u);
        const int s = pd.slot_of[e];
        const int v = s >= 0 ? *reinterpret_cast<volatile int32_t *>(pd.valid + s) : 0;
        if (v == 1 || v == 2) {
          h = id;
          pd.stamp[s] = now;
          pd.ptr_up[e] = pd.up_base + static_cast<int64_t>(s) * pd.up_bytes;
          pd.ptr_down[e] = pd.down_base + static_cast<int64_t>(s) * pd.down_bytes;
          atomicAdd(&n_hit, 1);
        } else {
          c = e;
          if (s == -1) misses[atomicAdd(&n_miss, 1)] = p;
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
  for (int p = tid; p < pairs; p += blockDim.x) {
    int cnt = 0;
    if (first[p] == p)
      for (int q = p; q < pairs; ++q) cnt += pool_e[q] == pool_e[p];
    count_of[p] = cnt;
  }
  __syncthreads();
  for (int p = tid; p < pairs; p += blockDim.x) {
    const int cnt = count_of[p];
    if (cnt == 0) continue;
    int off = 0, ns = 0;
    for (int q = 0; q < p; ++q) {
      off += count_of[q];
      ns += (count_of[q] + kPoolTokens - 1) / kPoolTokens;
    }
    base[p] = off;
    for (int j = 0; j * kPoolTokens < cnt; ++j) {
      slot_expert[ns + j] = pool_e[p];
      slot_start[ns + j] = off + j * kPoolTokens;
      slot_count[ns + j] = min(kPoolTokens, cnt - j * kPoolTokens);
    }
    atomicAdd(&n_slots, (cnt + kPoolTokens - 1) / kPoolTokens);
  }
  __syncthreads();
  if (tid == 0) *num_slots = n_slots;
  for (int p = tid; p < pairs; p += blockDim.x) {
    const int f = first[p];
    if (f < 0) continue;
    int rank = 0;
    for (int q = f; q < p; ++q) rank += pool_e[q] == pool_e[p];
    order[base[f] + rank] = p;
  }
  const int nm = n_miss;
  __syncthreads();
  for (int i = tid; i < nm; i += blockDim.x) {
    const int v = misses[i];
    const uint32_t uv = pd.uses[ids[v] - e0];
    int rank = 0;
    for (int j = 0; j < nm; ++j) {
      const uint32_t uj = pd.uses[ids[misses[j]] - e0];
      rank += uj > uv || (uj == uv && misses[j] < v);
    }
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
      const uint32_t u = own < 0 ? 0u : pd.uses[own];
      const uint32_t low = ((st & 0xfffffu) << 12) | static_cast<uint32_t>(s);
      if (free && st != now) atomicMin(&best, (static_cast<unsigned long long>(u) << 32) | low);
    }
    __syncthreads();
    const unsigned long long b = best;
    if (b == ~0ull) {
      if (tid == 0) ++n_skip;
      break;
    }
    if (pd.owner[b & 0xfffu] >= 0 && pd.uses[e] <= static_cast<uint32_t>(b >> 32)) break;
    if (tid == 0) {
      const int64_t head = *pd.head;
      const int64_t tail = *reinterpret_cast<volatile int64_t *>(pd.tail);
      if (head - tail >= pd.ring_size) {
        ++n_skip;
      } else {
        const int s = static_cast<int>(b & 0xfffu);
        const int old = pd.owner[s];
        bool take = true;
        if (pd.swap) {
          if (old >= 0) {
            take = pd.spares + *reinterpret_cast<const volatile int64_t *>(pd.freed) - *pd.taken > 0;
            if (take) {
              ++*pd.taken;
              pd.valid[s] = 2;
              pd.incoming[s] = e;
            }
          } else {
            pd.owner[s] = e;
            pd.valid[s] = 0;
          }
          if (take) pd.slot_of[e] = -2;
        } else {
          if (old >= 0) pd.slot_of[old] = -1;
          pd.owner[s] = e;
          pd.slot_of[e] = s;
          pd.valid[s] = 0;
        }
        if (!take) {
          ++n_skip;
        } else {
          pd.stamp[s] = now;
          int32_t *entry = pd.ring + 4 * (head % pd.ring_size);
          entry[0] = pd.layer;
          entry[1] = e;
          entry[2] = s;
          entry[3] = old;
          *pd.head = head + 1;
          ++n_fill;
        }
      }
    }
    __syncthreads();
    if (n_skip) break;
    ++filled;
  }
  __syncthreads();
  if (now % kUseHalfLife == 0)
    for (int e = tid; e < e1 - e0; e += blockDim.x) pd.uses[e] >>= 1;
  if (tid == 0) {
    *pd.clock = now;
    if (pd.clock_host != nullptr) *reinterpret_cast<volatile int32_t *>(pd.clock_host) = static_cast<int32_t>(now);
    if (n_fill || n_next) {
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

/*
 * The plan of a prefill stage bank that holds a copy of one pool layer's experts for the next prompt step (moe.
 * PrefillStage, registered with seventy_expert_pool_plan): pos, the bank position of each expert (-1: in a valid slot,
 * -2: read from host memory, -3: not in the CPU store), and the bank's pointer tables. The filler keeps it current
 * while the decode steps move experts of the layer: an expert that gets a slot gives its bank position free, and an
 * expert that leaves its slot takes a free position, copied from its slot on the GPU before the fill writes the slot
 * (else from the CPU store). So the prompt step after decode steps finds the bank current and copies nothing at its
 * start. In a layer with one host copy (SwapState) the store slots of the experts move, so the plan's store positions
 * and base entries hold only until an expert moves: an expert that leaves its slot takes the bank position of the
 * incoming expert when no position is free (the incoming expert is then read from its store slot until its fill), and
 * else stale is set: the stage writes the pointer tables again (from the store's slot table) before a prompt step
 * reads them (seventy_expert_pool_plan_get).
 */
struct BankPlan {
  bool active = false;
  bool waited = false;
  bool stale = false;
  cudaEvent_t ready[2] = {nullptr, nullptr};
  int experts = 0, arrays = 0;
  std::vector<int32_t> pos, where, copied;
  std::vector<int> spare;
  std::vector<int64_t> bank, per, store, slot_addr, slot_step, table, base;
  int64_t *tables = nullptr;
  size_t tables_size = 0;
};

/*
 * A pool layer that keeps a single host copy of each expert (seventy_expert_pool_swap): the CPU store holds the experts
 * that are not in a GPU slot, in store slots that move (store: the CPU store's slot of each expert, -1: none; the
 * layer calls read it once per expert). A request (E into slot s, F out of it) first queues F's copy from the slot
 * into a free store slot (device to host; F stays a GPU hit meanwhile, valid 2) and goes on to the next request; when
 * that copy is done (swap_publish, in the filler's loop or in seventy_expert_pool_sync) F's store slot is published
 * and the filler's stream sets slot_of[F] = -1 and valid[s] = 3 (the CPU computes F from then on). The next classify
 * of the layer publishes the second phase; the filler then copies E in and sets slot_of[E] = s, owner[s] = E,
 * valid[s] = 1. E's store slot is freed when a layer call that started after that can
 * no longer be preceded by one that read E as pending: when the classify clock has gone 2 past its value after the
 * fill (the CPU's call of a classify ends before the next classify of the layer starts). Each freed slot adds 1 to
 * freed (mapped), which classify reads with its own count of taken spares.
 */
struct SwapState {
  int *store = nullptr;
  int experts = 0;
  int64_t up_base = 0, down_base = 0, up_bytes = 0, down_bytes = 0;
  int32_t *valid = nullptr;
  std::vector<int32_t> part_bank;
  std::vector<int64_t> part_offset, part_bytes;
  std::vector<int64_t> base, per;
  int32_t *slot_dev = nullptr, *owner_dev = nullptr;
  int64_t *freed = nullptr;
  const int32_t *clock = nullptr;
  int32_t *consts = nullptr;
  std::mutex mu;
  std::vector<int> free;
  struct Out {
    int expert, slot;
    cudaEvent_t done;
    int64_t after;
  };
  std::deque<Out> out;
  struct Leave {
    int expert, slot, store;
    cudaEvent_t done;
  };
  std::deque<Leave> leaving;
  std::vector<cudaEvent_t> events;

  cudaEvent_t event() {
    cudaEvent_t ev = nullptr;
    if (!events.empty()) {
      ev = events.back();
      events.pop_back();
    } else {
      cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
    }
    return ev;
  }
};

/* The filler (host thread): copies requested experts from the CPU store into their slots. */
struct HostPool {
  int64_t up_base = 0, down_base = 0, up_bytes = 0, down_bytes = 0;
  int32_t *valid = nullptr;
  const int64_t *stats = nullptr;
  int experts = 0;
  std::vector<int32_t> part_bank;
  std::vector<int64_t> part_offset, part_bytes, host;
  std::vector<int32_t> held;
  BankPlan plan;
  SwapState *swap = nullptr;  // owned by Filler::swaps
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
  // Every swap state, never freed: the filler thread may still read them while the process exits.
  std::vector<SwapState *> swaps;
  bool started = false;
  std::atomic<bool> stop{false};
  std::atomic<cudaStream_t> stream{nullptr};
  cudaEvent_t barrier[2] = {nullptr, nullptr};
  long barrier_set = 0, barrier_waited = 0;
};

Filler g_filler;

/*
 * Keep the bank plan of hp current for the request (expert e into slot s, old out of it; ok: the filler copies e) on
 * stream, before the fill's copies (the slot still holds old): see BankPlan. The first patch after the plan's
 * registration waits for its bank copy (ready). The pointer tables go to the GPU whole after each change. A layer with
 * one host copy copies old into the bank only from its slot; without a free position, old takes the position of e
 * (still in its store slot), else the plan is stale.
 */
void patch_plan(HostPool &hp, int e, int s, int old, bool ok, cudaStream_t stream) {
  BankPlan &p = hp.plan;
  const int n = p.experts;
  bool dirty = false;
  auto wait = [&] {
    if (!p.waited)
      for (cudaEvent_t ev : p.ready) cudaStreamWaitEvent(stream, ev, 0);
    p.waited = true;
  };
  if (ok && e >= 0 && e < n && p.where[e] != -1) {
    if (p.pos[e] >= 0) p.spare.push_back(p.pos[e]);
    p.pos[e] = -1;
    for (int a = 0; a < p.arrays; ++a)
      p.tables[static_cast<size_t>(a) * n + e] =
          p.slot_step[a] ? p.slot_addr[a] + s * p.slot_step[a] : p.base[static_cast<size_t>(a) * n + e];
    dirty = true;
  }
  if (old >= 0 && old < n && old != e && p.where[old] != -1 && p.pos[old] == -1) {
    const bool slotted = old < static_cast<int>(hp.held.size()) && hp.held[old] == s;
    bool can = p.where[old] >= 0 && hp.swap == nullptr;
    if (!can) {
      can = slotted;
      for (int a = 0; a < p.arrays; ++a) can = can && (!p.copied[a] || p.slot_step[a] != 0);
    }
    if (p.spare.empty() && can && hp.swap != nullptr && e >= 0 && e < n && p.pos[e] >= 0) {
      const int h = __atomic_load_n(hp.swap->store + e, __ATOMIC_ACQUIRE);
      if (h >= 0) {
        for (int a = 0; a < p.arrays; ++a) p.tables[static_cast<size_t>(a) * n + e] = p.store[a] + h * p.per[a];
        p.spare.push_back(p.pos[e]);
        p.pos[e] = -2;
      }
    }
    if (!p.spare.empty() && can) {
      const int q = p.spare.back();
      p.spare.pop_back();
      wait();
      for (int a = 0; a < p.arrays; ++a) {
        if (p.copied[a]) {
          const int64_t src = slotted && p.slot_step[a] ? p.slot_addr[a] + s * p.slot_step[a]
                                                        : p.store[a] + p.where[old] * p.per[a];
          cudaMemcpyAsync(reinterpret_cast<void *>(p.bank[a] + q * p.per[a]), reinterpret_cast<const void *>(src),
                          static_cast<size_t>(p.per[a]), cudaMemcpyDefault, stream);
        }
        p.tables[static_cast<size_t>(a) * n + old] = p.bank[a] + q * p.per[a];
      }
      p.pos[old] = q;
    } else {
      const bool swap = hp.swap != nullptr;
      for (int a = 0; a < p.arrays; ++a)
        p.tables[static_cast<size_t>(a) * n + old] = swap && slotted && p.slot_step[a]
                                                          ? p.slot_addr[a] + s * p.slot_step[a]
                                                          : p.base[static_cast<size_t>(a) * n + old];
      p.pos[old] = -2;
      p.stale = p.stale || swap;
    }
    dirty = true;
  }
  if (!dirty) return;
  wait();
  for (int a = 0; a < p.arrays; ++a)
    cudaMemcpyAsync(reinterpret_cast<void *>(p.table[a]), p.tables + static_cast<size_t>(a) * n, n * sizeof(int64_t),
                    cudaMemcpyHostToDevice, stream);
}

/*
 * The request (E into slot s, F out of it or -1) of a swap layer (SwapState) on stream: F to a free store slot and its
 * publication, then E's copy and the slot's flags (values from scratch: pinned int32 [4], free when the fill's event
 * is done). Returns whether E had a store slot (else nothing of E is copied and E stays pending).
 */
void swap_free(SwapState &w);

/*
 * The request (E into slot s, F out of it or -1) of a swap layer (SwapState) on stream, without a wait for the GPU.
 * Phase 1 (F >= 0): F's copy from its slot into a free store slot; F stays a GPU hit (valid 2) until swap_publish
 * finds the copy done. Else E's copy into the slot and the slot's flags (values from scratch: pinned int32 [4], free
 * when the fill's event is done). Returns whether E had a store slot (else nothing of E is copied and E stays
 * pending).
 */
bool swap_request(SwapState &w, int e, int s, int old, cudaStream_t stream, int32_t *scratch, const int32_t *one) {
  Filler &f = g_filler;
  const size_t parts = w.part_bytes.size();
  auto slot_part = [&](size_t i) {
    return (w.part_bank[i] ? w.down_base + s * w.down_bytes : w.up_base + s * w.up_bytes) + w.part_offset[i];
  };
  if (old >= 0) {
    if (old >= w.experts) return false;
    int h = -1;
    while (h < 0) {
      {
        std::lock_guard<std::mutex> lock(w.mu);
        if (!w.free.empty()) {
          h = w.free.back();
          w.free.pop_back();
        }
      }
      if (h < 0) {
        swap_free(w);
        struct timespec ts = {0, 50000};
        nanosleep(&ts, nullptr);
      }
    }
    {
      std::lock_guard<std::mutex> lock(f.mu);
      if (f.barrier_waited != f.barrier_set) {
        for (cudaEvent_t ev : f.barrier) cudaStreamWaitEvent(stream, ev, 0);
        f.barrier_waited = f.barrier_set;
      }
    }
    for (size_t i = 0; i < parts; ++i)
      cudaMemcpyAsync(reinterpret_cast<void *>(w.base[i] + h * w.per[i]), reinterpret_cast<const void *>(slot_part(i)),
                      w.part_bytes[i], cudaMemcpyDeviceToHost, stream);
    std::lock_guard<std::mutex> lock(w.mu);
    cudaEvent_t done = w.event();
    cudaEventRecord(done, stream);
    w.leaving.push_back({old, s, h, done});
    return true;
  }
  scratch[2] = s;
  scratch[3] = e;
  const int h = e >= 0 && e < w.experts ? __atomic_load_n(w.store + e, __ATOMIC_ACQUIRE) : -1;
  if (h < 0) return false;
  for (size_t i = 0; i < parts; ++i)
    cudaMemcpyAsync(reinterpret_cast<void *>(slot_part(i)), reinterpret_cast<const void *>(w.base[i] + h * w.per[i]),
                    w.part_bytes[i], cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(w.slot_dev + e, scratch + 2, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(w.owner_dev + s, scratch + 3, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(w.valid + s, one, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
  std::lock_guard<std::mutex> lock(w.mu);
  cudaEvent_t done = w.event();
  cudaEventRecord(done, stream);
  w.out.push_back({e, h, done, -1});
  return true;
}

/*
 * Phase 1 ends (in order): for each leaving expert F whose copy into its store slot is done, publish that store slot,
 * then on stream slot_of[F] = -1 and valid 3 (RETIRING: no hit, no victim; the next classify publishes phase 2).
 * The filler thread and seventy_expert_pool_sync call it. Returns how many it published.
 */
int swap_publish(SwapState &w, cudaStream_t stream) {
  std::lock_guard<std::mutex> lock(w.mu);
  int n = 0;
  while (!w.leaving.empty()) {
    const SwapState::Leave &l = w.leaving.front();
    if (cudaEventQuery(l.done) != cudaSuccess) break;
    __atomic_store_n(w.store + l.expert, l.store, __ATOMIC_RELEASE);
    cudaMemcpyAsync(w.slot_dev + l.expert, w.consts + 1, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(w.valid + l.slot, w.consts, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    w.events.push_back(l.done);
    w.leaving.pop_front();
    ++n;
  }
  return n;
}

/* Free the store slots of the experts that went to the GPU (SwapState::out) whose fill is done and whose epoch has
   passed, in order. An expert that left its GPU slot again meanwhile has another store slot by then: its entry of the
   store table stays. */
void swap_free(SwapState &w) {
  std::lock_guard<std::mutex> lock(w.mu);
  while (!w.out.empty()) {
    SwapState::Out &o = w.out.front();
    if (o.after < 0) {
      if (cudaEventQuery(o.done) != cudaSuccess) return;
      o.after = static_cast<int64_t>(*reinterpret_cast<const volatile int32_t *>(w.clock)) + 2;
    }
    if (*reinterpret_cast<const volatile int32_t *>(w.clock) < o.after) return;
    int still = o.slot;
    __atomic_compare_exchange_n(w.store + o.expert, &still, -1, false, __ATOMIC_RELEASE, __ATOMIC_RELAXED);
    w.free.push_back(o.slot);
    w.events.push_back(o.done);
    w.out.pop_front();
    __atomic_add_fetch(w.freed, 1, __ATOMIC_RELEASE);
  }
}

void filler_main() {
  Filler &f = g_filler;
  cudaSetDevice(f.device);
  cudaStream_t stream;
  cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
  f.stream.store(stream);
  int32_t *one = nullptr;
  cudaHostAlloc(reinterpret_cast<void **>(&one), sizeof(int32_t), cudaHostAllocDefault);
  *one = 1;
  int32_t *scratch = nullptr;
  cudaHostAlloc(reinterpret_cast<void **>(&scratch), 4 * sizeof(int32_t) * f.max_inflight, cudaHostAllocDefault);
  std::vector<SwapState *> swaps;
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
      {
        std::lock_guard<std::mutex> lock(f.mu);
        if (swaps.size() != f.swaps.size()) swaps = f.swaps;
      }
      for (const auto &w : swaps) {
        swap_publish(*w, stream);
        swap_free(*w);
      }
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
      const int layer = entry[0], expert = entry[1], slot = entry[2], old = entry[3];
      bool ok = false;
      struct Copy {
        int64_t dst, src, bytes;
      } copies[kPoolParts];
      int n_copies = 0;
      int32_t *valid = nullptr;
      SwapState *w = nullptr;
      {
        std::lock_guard<std::mutex> lock(f.mu);
        if (layer >= 0 && layer < static_cast<int>(f.pools.size())) {
          HostPool &hp = f.pools[layer];
          if (hp.swap) {
            w = hp.swap;
            ok = old < 0 && expert >= 0 && expert < hp.experts &&
                 __atomic_load_n(w->store + expert, __ATOMIC_ACQUIRE) >= 0;
          } else if (expert >= 0 && expert < hp.experts && hp.host[expert] != 0) {
            for (size_t i = 0; i < hp.part_bytes.size(); ++i) {
              const bool down = hp.part_bank[i] != 0;
              copies[n_copies++] = {(down ? hp.down_base + slot * hp.down_bytes : hp.up_base + slot * hp.up_bytes) +
                                        hp.part_offset[i],
                                    hp.host[i * hp.experts + expert], hp.part_bytes[i]};
            }
            valid = hp.valid + slot;
            ok = true;
          }
          if (hp.plan.active) patch_plan(hp, expert, slot, old, ok, stream);
          if (old >= 0 && old < static_cast<int>(hp.held.size()) && hp.held[old] == slot) hp.held[old] = -1;
          if (expert >= 0 && expert < static_cast<int>(hp.held.size()) && (!hp.swap || old < 0))
            hp.held[expert] = ok ? slot : -1;
        }
      }
      if (w) {
        cudaEvent_t &ev = events[issued % f.max_inflight];
        if (issued >= f.max_inflight) cudaEventSynchronize(ev);
        swap_request(*w, expert, slot, old, stream, scratch + 4 * (issued % f.max_inflight), one);
        cudaEventRecord(ev, stream);
        ++issued;
        swap_publish(*w, stream);
        swap_free(*w);
      } else if (ok) {
        cudaEvent_t &ev = events[issued % f.max_inflight];
        if (issued >= f.max_inflight) cudaEventSynchronize(ev);
        for (int i = 0; i < n_copies; ++i)
          cudaMemcpyAsync(reinterpret_cast<void *>(copies[i].dst), reinterpret_cast<const void *>(copies[i].src),
                          copies[i].bytes, cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(valid, one, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        cudaEventRecord(ev, stream);
        ++issued;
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
 * values table[sum] [pairs, n] of x rows pair / row_div, else (0) the FP32 sums [pairs, n] times alpha (the NVFP4 row
 * factors [experts, n], if given) and pair_weight (if given). type_id: the stored form of the rows (the CPU store's
 * numbers: ggml's GGUF types; 108, 114, 120, 142: planar Q8_0, Q6_K, IQ4_NL, Q2_0; 212, 213, 214: Q4_K, Q5_K, Q6_K
 * tiles; 250, 251: NVFP4 GEMM tiles with a scale per 16 or 32 values), row_bytes: bytes per stored row of k values;
 * the rows of an expert start at ptrs[expert] + offset, its NVFP4 scales (scale_row bytes per row) at ptrs[expert] +
 * scale_offset; max_count: the most pairs in a slot of the plan (1 .. 8; the shared memory of the activations).
 */
SEVENTY_API int seventy_expert_pool_rows(int up, void *out, const void *x, int row_div, int k, int n,
                                         int64_t row_bytes, int type_id, const int64_t *ptrs, int64_t offset,
                                         int64_t scale_offset, int scale_row, const int32_t *order,
                                         const int32_t *slot_expert, const int32_t *slot_start,
                                         const int32_t *slot_count, const int32_t *num_slots, int max_slots,
                                         const uint16_t *table, const float *alpha, const float *pair_weight,
                                         int max_count, cudaStream_t stream) {
  using namespace seventy;
  if (out == nullptr || x == nullptr || ptrs == nullptr || order == nullptr || slot_expert == nullptr ||
      slot_start == nullptr || slot_count == nullptr || num_slots == nullptr || max_slots < 1 || k < 32 || n < 1 ||
      row_div < 1 || offset < 0 || (up && table == nullptr))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  const RowsArgs a = {out, static_cast<const half *>(x), row_div, k, n, static_cast<size_t>(row_bytes), ptrs, offset,
                      scale_offset, scale_row, order, slot_expert, slot_start, slot_count, num_slots, max_slots, table,
                      alpha, pair_weight, max_count};
#define SEVENTY_POOL_FORM(ID, T, F) \
  case ID:                          \
    return launch_rows<T, F>(up != 0, a, stream);
  switch (type_id) {
    SEVENTY_POOL_FORM(2, CQ4_0, FRows)
    SEVENTY_POOL_FORM(3, CQ4_1, FRows)
    SEVENTY_POOL_FORM(6, CQ5_0, FRows)
    SEVENTY_POOL_FORM(7, CQ5_1, FRows)
    SEVENTY_POOL_FORM(8, CQ8_0, FRows)
    SEVENTY_POOL_FORM(10, CQ2_K, FRows)
    SEVENTY_POOL_FORM(11, CQ3_K, FRows)
    SEVENTY_POOL_FORM(12, CQ4_K, FRows)
    SEVENTY_POOL_FORM(13, CQ5_K, FRows)
    SEVENTY_POOL_FORM(14, CQ6_K, FRows)
    SEVENTY_POOL_FORM(16, CIQ2_XXS, FRows)
    SEVENTY_POOL_FORM(17, CIQ2_XS, FRows)
    SEVENTY_POOL_FORM(18, CIQ3_XXS, FRows)
    SEVENTY_POOL_FORM(19, CIQ1_S, FRows)
    SEVENTY_POOL_FORM(20, CIQ4_NL, FRows)
    SEVENTY_POOL_FORM(21, CIQ3_S, FRows)
    SEVENTY_POOL_FORM(22, CIQ2_S, FRows)
    SEVENTY_POOL_FORM(23, CIQ4_XS, FRows)
    SEVENTY_POOL_FORM(29, CIQ1_M, FRows)
    SEVENTY_POOL_FORM(39, CMXFP4, FRows)
    SEVENTY_POOL_FORM(42, CQ2_0, FRows)
    SEVENTY_POOL_FORM(108, CQ8_0, FPlanarHead2<32>)
    SEVENTY_POOL_FORM(114, CQ6_K, FPlanarQ6)
    SEVENTY_POOL_FORM(120, CIQ4_NL, FPlanarHead2<16>)
    SEVENTY_POOL_FORM(142, CQ2_0, FPlanarHead2<16>)
    SEVENTY_POOL_FORM(212, CQ4_K, FTileK<9>)
    SEVENTY_POOL_FORM(213, CQ5_K, FTileK<11>)
    SEVENTY_POOL_FORM(214, CQ6_K, FTileQ6)
    SEVENTY_POOL_FORM(250, CNVFP4X, FNvfp4<16>)
    SEVENTY_POOL_FORM(251, CNVFP4X, FNvfp4<32>)
    default:
      return SEVENTY_ERR_INVALID_ARGUMENT;
  }
#undef SEVENTY_POOL_FORM
}

/*
 * pool_gated_kernel on stream: the FP16 hidden values h [pairs, width] of the pool picks (pool_ids >= 0) from the FP32
 * gate and up sums (gate, up; ld values per pair; interleaved: value 2 i of each, gate and up rows alternating), with
 * the pick's scale factors (scale FP32 [pairs], or null), act (1 SwiGLU, 2 SiTU-GLU), mode (0: the scaled sums rounded
 * to FP16 first), the SiTU caps and the LoRA terms of the gate and up products (terms FP32 [pairs, 2 width], -0.0
 * where none; or null).
 */
SEVENTY_API int seventy_expert_pool_gated(void *h, const float *gate, const float *up, int ld, int width,
                                          int interleaved, const float *scale, const int32_t *pool_ids, int pairs,
                                          int act, int mode, float gate_cap, float up_cap, const float *terms,
                                          cudaStream_t stream) {
  using namespace seventy;
  if (h == nullptr || gate == nullptr || up == nullptr || pool_ids == nullptr || width < 1 || ld < width ||
      pairs < 0 || (act != 1 && act != 2))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (pairs == 0) return 0;
  const dim3 grid((width + 255) / 256, pairs);
  pool_gated_kernel<<<grid, 256, 0, stream>>>(static_cast<half *>(h), gate, up, ld, width, interleaved, scale,
                                              pool_ids, act, mode, gate_cap, up_cap, terms);
  return launch_status();
}

/*
 * pool_relu2_kernel on stream: the FP16 hidden values h [pairs, width] of the latent MoE's pool picks (pool_ids >= 0)
 * from the FP32 up sums s (ld values per pair), with clamp, the host's inv_clamp, mode (0: the sum rounded to FP16
 * first) and the LoRA terms of the up products (terms FP32 [pairs, width], -0.0 where none; or null).
 */
SEVENTY_API int seventy_expert_pool_relu2(void *h, const float *s, int ld, int width, const int32_t *pool_ids,
                                          int pairs, float clamp, float inv_clamp, int mode, const float *terms,
                                          cudaStream_t stream) {
  using namespace seventy;
  if (h == nullptr || s == nullptr || pool_ids == nullptr || width < 1 || ld < width || pairs < 0)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (pairs == 0) return 0;
  const dim3 grid((width + 255) / 256, pairs);
  pool_relu2_kernel<<<grid, 256, 0, stream>>>(static_cast<half *>(h), s, ld, width, pool_ids, clamp, inv_clamp, mode,
                                              terms);
  return launch_status();
}

namespace seventy {
namespace {

/* cuMemcpyBatchAsync of the CUDA driver (CUDA 12.8 and later; the signature of its cuda.h). */
using BatchCopy = int (*)(unsigned long long *, unsigned long long *, size_t *, size_t, void *, size_t *, size_t,
                          size_t *, cudaStream_t);

/* CUmemcpyAttributes of cuda.h 12.8: source access order (1: in stream order), source and destination location hints
 * (type, id; the driver ignores them for page-locked and device memory) and flags. */
struct BatchAttributes {
  int src_order, src_type, src_id, dst_type, dst_id;
  unsigned flags;
};

/* The driver's cuMemcpyBatchAsync through the CUDA runtime (found where the runtime and the driver are of CUDA 12.8 or
 * later), else null; SEVENTY_BATCH_COPY=0: null. */
BatchCopy batch_copy() {
  static const BatchCopy fn = [] {
    if (const char *off = getenv("SEVENTY_BATCH_COPY"); off != nullptr && strcmp(off, "0") == 0) return BatchCopy{};
    void *found = nullptr;
    cudaDriverEntryPointQueryResult status = cudaDriverEntryPointSymbolNotFound;
    if (cudaGetDriverEntryPoint("cuMemcpyBatchAsync", &found, cudaEnableDefault, &status) != cudaSuccess ||
        status != cudaDriverEntryPointSuccess) {
      cudaGetLastError();
      return BatchCopy{};
    }
    return reinterpret_cast<BatchCopy>(found);
  }();
  return fn;
}

}  // namespace
}  // namespace seventy

/*
 * Copies of runs of experts into a prefill stage bank on stream: for each run r (src_first[r], dst_first[r] and
 * count[r] experts) and each of the `arrays` arrays a, count[r] * per[a] bytes from src[a] + src_first[r] * per[a]
 * to dst[a] + dst_first[r] * per[a]. One cuMemcpyBatchAsync call of all of them where the driver has it (and the
 * stream is not the legacy default stream, which it does not take; SEVENTY_BATCH_COPY=0: never), which costs about
 * one copy of all the bytes; else one cudaMemcpyAsync each, in run order (about 3 us more per copy on a V100).
 */
SEVENTY_API int seventy_copy_runs(int arrays, void *const *dst, const void *const *src, const int64_t *per, int runs,
                                  const int64_t *src_first, const int64_t *dst_first, const int64_t *count,
                                  cudaStream_t stream) {
  if (arrays < 0 || runs < 0 || (arrays && (dst == nullptr || src == nullptr || per == nullptr)) ||
      (runs && (src_first == nullptr || dst_first == nullptr || count == nullptr)))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  const size_t n = static_cast<size_t>(runs) * static_cast<size_t>(arrays);
  if (const seventy::BatchCopy batch = seventy::batch_copy(); batch != nullptr && n > 1 && stream != nullptr &&
                                                               stream != cudaStreamLegacy &&
                                                               stream != cudaStreamPerThread) {
    std::vector<unsigned long long> to(n), from(n);
    std::vector<size_t> bytes(n);
    size_t i = 0;
    for (int r = 0; r < runs; ++r)
      for (int a = 0; a < arrays; ++a, ++i) {
        to[i] = reinterpret_cast<uintptr_t>(static_cast<uint8_t *>(dst[a]) + dst_first[r] * per[a]);
        from[i] = reinterpret_cast<uintptr_t>(static_cast<const uint8_t *>(src[a]) + src_first[r] * per[a]);
        bytes[i] = static_cast<size_t>(count[r] * per[a]);
      }
    seventy::BatchAttributes attributes{1, 2, 0, 1, 0, 0};
    size_t first = 0, failed = 0;
    if (batch(to.data(), from.data(), bytes.data(), n, &attributes, &first, 1, &failed, stream) == 0) return 0;
  }
  for (int r = 0; r < runs; ++r)
    for (int a = 0; a < arrays; ++a) {
      const cudaError_t err = cudaMemcpyAsync(static_cast<uint8_t *>(dst[a]) + dst_first[r] * per[a],
                                              static_cast<const uint8_t *>(src[a]) + src_first[r] * per[a],
                                              static_cast<size_t>(count[r] * per[a]), cudaMemcpyDefault, stream);
      if (err != cudaSuccess) return static_cast<int>(err);
    }
  return 0;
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
 * Wait until the fills that the filler has issued are done: their copies and valid flags on the filler's stream
 * (fills that it takes later are not waited for), and with one host copy the first phase of every eviction that it
 * has issued published (swap_publish: the store slot, slot_of -1, valid 3). Returns 0, also before the filler has made
 * its stream; else the CUDA error of the wait.
 */
SEVENTY_API int seventy_expert_pool_sync() {
  using namespace seventy;
  const cudaStream_t stream = g_filler.stream.load();
  if (stream == nullptr) return SEVENTY_OK;
  cudaError_t err = cudaStreamSynchronize(stream);
  if (err != cudaSuccess) return static_cast<int>(err);
  std::vector<SwapState *> swaps;
  {
    std::lock_guard<std::mutex> lock(g_filler.mu);
    swaps = g_filler.swaps;
  }
  int published = 0;
  for (const auto &w : swaps) published += swap_publish(*w, stream);
  if (published) err = cudaStreamSynchronize(stream);
  return static_cast<int>(err);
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
 * down), the valid flags (device int32 [slots]), and the parts of a slot (1 .. kPoolParts): part i goes to bank
 * part_bank[i] (0 up, 1 down) at part_offset[i] in the slot, part_bytes[i] bytes from host[i * experts + expert]
 * (the CPU store's address of the expert's rows of that part; the first part's 0 for an expert outside the store);
 * its statistics (mapped int64 [4], or null). Layers are numbered from 0 in any order.
 */
SEVENTY_API int seventy_expert_pool_add_layer(int layer, int64_t up_base, int64_t up_bytes, int64_t down_base,
                                              int64_t down_bytes, int32_t *valid, int parts, const int32_t *part_bank,
                                              const int64_t *part_offset, const int64_t *part_bytes,
                                              const int64_t *host, int experts, const int64_t *stats) {
  using namespace seventy;
  if (layer < 0 || valid == nullptr || part_bank == nullptr || part_offset == nullptr || part_bytes == nullptr ||
      host == nullptr || experts < 1 || parts < 1 || parts > kPoolParts)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  for (int i = 0; i < parts; ++i)
    if ((part_bank[i] != 0 && part_bank[i] != 1) || part_offset[i] < 0 || part_bytes[i] < 0 ||
        part_offset[i] + part_bytes[i] > (part_bank[i] ? down_bytes : up_bytes))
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
  hp.experts = experts;
  hp.part_bank.assign(part_bank, part_bank + parts);
  hp.part_offset.assign(part_offset, part_offset + parts);
  hp.part_bytes.assign(part_bytes, part_bytes + parts);
  hp.host.assign(host, host + static_cast<size_t>(parts) * experts);
  hp.held.assign(experts, -1);
  hp.plan.active = false;
  return 0;
}

/*
 * The valid slot of each expert of layer `layer` (held: int32 [experts], -1: none) when the layer's slots are filled
 * at the start (before any fill request). The filler then keeps it (seventy_expert_pool_held). Returns 0.
 */
SEVENTY_API int seventy_expert_pool_set_held(int layer, const int32_t *held, int experts) {
  using namespace seventy;
  std::lock_guard<std::mutex> lock(g_filler.mu);
  if (layer < 0 || layer >= static_cast<int>(g_filler.pools.size()) || held == nullptr ||
      experts != g_filler.pools[layer].experts)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  g_filler.pools[layer].held.assign(held, held + experts);
  return 0;
}

/*
 * The valid slot of each expert (-1: none) of the n layers `layers` into out, one layer after the other (each its
 * experts): the slots after every fill request that the filler has taken, once those fills are done (a wait for the
 * filler's stream, seventy_expert_pool_sync); requests that it has not taken yet are not in it. Returns 0.
 */
SEVENTY_API int seventy_expert_pool_held(const int32_t *layers, int n, int32_t *out) {
  using namespace seventy;
  if (n < 0 || (n && (layers == nullptr || out == nullptr))) return SEVENTY_ERR_INVALID_ARGUMENT;
  std::lock_guard<std::mutex> lock(g_filler.mu);
  for (int i = 0; i < n; ++i)
    if (layers[i] < 0 || layers[i] >= static_cast<int>(g_filler.pools.size())) return SEVENTY_ERR_INVALID_ARGUMENT;
  for (int i = 0; i < n; ++i) {
    const std::vector<int32_t> &held = g_filler.pools[layers[i]].held;
    std::memcpy(out, held.data(), held.size() * sizeof(int32_t));
    out += held.size();
  }
  return 0;
}

/*
 * Register the plan of a prefill stage bank with a copy of layer `layer` (BankPlan; arrays 0: drop the layer's plan):
 * pos (int32 [experts], the bank position of each expert, -1 in a valid slot, -2 in host memory, -3 not in the store),
 * where (int32 [experts], each expert's position in the CPU store; -2: an expert of the pool that only a slot holds,
 * a layer with one host copy; -1: not an expert of the pool), held (the valid slots that pos was made
 * with), capacity (bank positions), and per array a (0 .. arrays - 1): bank[a] (the bank's device address), per[a]
 * (bytes per expert), store[a] (the CPU store's host address, at its position 0), slot_addr[a] and slot_step[a]
 * (the array's rows in slot 0 and the bytes per slot; step 0: the slots do not hold it), table[a] (the device
 * address of the bank's pointer table, int64 [experts]), base[a * experts + e] (the table entry of an expert in
 * neither the bank nor a slot) and copied[a] (whether the bank holds the array). The first patch waits for the work
 * queued now on copy (the bank's copy) and on compute (the products that read the bank). Returns 0.
 */
SEVENTY_API int seventy_expert_pool_plan(int layer, int experts, const int32_t *pos, const int32_t *where,
                                         const int32_t *held, int capacity, int arrays, const int64_t *bank,
                                         const int64_t *per, const int64_t *store, const int64_t *slot_addr,
                                         const int64_t *slot_step, const int64_t *table, const int64_t *base,
                                         const int32_t *copied, cudaStream_t copy, cudaStream_t compute) {
  using namespace seventy;
  std::lock_guard<std::mutex> lock(g_filler.mu);
  if (layer < 0 || layer >= static_cast<int>(g_filler.pools.size()) || arrays < 0) return SEVENTY_ERR_INVALID_ARGUMENT;
  BankPlan &p = g_filler.pools[layer].plan;
  p.active = false;
  if (arrays == 0) return 0;
  if (experts != g_filler.pools[layer].experts || pos == nullptr || where == nullptr || held == nullptr ||
      capacity < 0 || bank == nullptr || per == nullptr || store == nullptr || slot_addr == nullptr ||
      slot_step == nullptr || table == nullptr || base == nullptr || copied == nullptr)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  const size_t cells = static_cast<size_t>(arrays) * experts;
  if (p.tables_size < cells) {
    if (p.tables != nullptr) cudaFreeHost(p.tables);
    p.tables = nullptr;
    p.tables_size = 0;
    if (cudaHostAlloc(reinterpret_cast<void **>(&p.tables), cells * sizeof(int64_t), cudaHostAllocDefault) !=
        cudaSuccess) {
      p.tables = nullptr;
      return static_cast<int>(cudaGetLastError());
    }
    p.tables_size = cells;
  }
  p.experts = experts;
  p.arrays = arrays;
  p.pos.assign(pos, pos + experts);
  p.where.assign(where, where + experts);
  p.copied.assign(copied, copied + arrays);
  p.bank.assign(bank, bank + arrays);
  p.per.assign(per, per + arrays);
  p.store.assign(store, store + arrays);
  p.slot_addr.assign(slot_addr, slot_addr + arrays);
  p.slot_step.assign(slot_step, slot_step + arrays);
  p.table.assign(table, table + arrays);
  p.base.assign(base, base + cells);
  std::vector<char> used(capacity > 0 ? capacity : 0, 0);
  for (int e = 0; e < experts; ++e)
    if (pos[e] >= 0 && pos[e] < capacity) used[pos[e]] = 1;
  p.spare.clear();
  for (int q = capacity - 1; q >= 0; --q)
    if (!used[q]) p.spare.push_back(q);
  for (int a = 0; a < arrays; ++a)
    for (int e = 0; e < experts; ++e) {
      const size_t i = static_cast<size_t>(a) * experts + e;
      int64_t v = p.base[i];
      if (pos[e] >= 0)
        v = bank[a] + pos[e] * per[a];
      else if (pos[e] == -1 && held[e] >= 0 && slot_step[a])
        v = slot_addr[a] + held[e] * slot_step[a];
      p.tables[i] = v;
    }
  const cudaStream_t streams[2] = {copy, compute};
  for (int k = 0; k < 2; ++k) {
    if (p.ready[k] == nullptr && cudaEventCreateWithFlags(&p.ready[k], cudaEventDisableTiming) != cudaSuccess) {
      p.ready[k] = nullptr;
      return static_cast<int>(cudaGetLastError());
    }
    const cudaError_t err = cudaEventRecord(p.ready[k], streams[k]);
    if (err != cudaSuccess) return static_cast<int>(err);
  }
  p.waited = false;
  p.stale = false;
  p.active = true;
  return 0;
}

/*
 * Make layer `layer` (registered, before its first fill request) keep a single host copy of each expert (SwapState):
 * store (int [experts], the CPU store's slot table, seventy_cpu_experts_slot_table), the store slots without an expert
 * (free, n_free), per part of a slot (as seventy_expert_pool_add_layer) the store's host address of its slot 0 and
 * the bytes per store slot (base, per), the pool's device arrays slot_of and owner, freed (mapped int64, starts at 0)
 * and clock (mapped int32: classify's clock of the layer). Returns 0.
 */
SEVENTY_API int seventy_expert_pool_swap(int layer, int *store, const int32_t *free, int n_free, const int64_t *base,
                                         const int64_t *per, int32_t *slot_of, int32_t *owner, int64_t *freed,
                                         const int32_t *clock) {
  using namespace seventy;
  std::lock_guard<std::mutex> lock(g_filler.mu);
  if (layer < 0 || layer >= static_cast<int>(g_filler.pools.size()) || store == nullptr || n_free < 0 ||
      (n_free && free == nullptr) || base == nullptr || per == nullptr || slot_of == nullptr || owner == nullptr ||
      freed == nullptr || clock == nullptr)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  HostPool &hp = g_filler.pools[layer];
  SwapState *w = new SwapState();
  w->store = store;
  w->experts = hp.experts;
  w->up_base = hp.up_base;
  w->down_base = hp.down_base;
  w->up_bytes = hp.up_bytes;
  w->down_bytes = hp.down_bytes;
  w->valid = hp.valid;
  w->part_bank = hp.part_bank;
  w->part_offset = hp.part_offset;
  w->part_bytes = hp.part_bytes;
  w->base.assign(base, base + hp.part_bytes.size());
  w->per.assign(per, per + hp.part_bytes.size());
  w->slot_dev = slot_of;
  w->owner_dev = owner;
  w->freed = freed;
  w->clock = clock;
  w->free.assign(free, free + n_free);
  if (cudaHostAlloc(reinterpret_cast<void **>(&w->consts), 2 * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
    delete w;
    return static_cast<int>(cudaGetLastError());
  }
  w->consts[0] = 3;
  w->consts[1] = -1;
  hp.swap = w;
  g_filler.swaps.push_back(w);
  return 0;
}

/*
 * After the work queued now on copy and compute (a prompt step's bank copies and products, which read the CPU store):
 * the filler's next copy into a store slot waits for it (a swap layer's store slot can be free again by then).
 * Returns 0.
 */
SEVENTY_API int seventy_expert_pool_barrier(cudaStream_t copy, cudaStream_t compute) {
  using namespace seventy;
  std::lock_guard<std::mutex> lock(g_filler.mu);
  const cudaStream_t streams[2] = {copy, compute};
  for (int k = 0; k < 2; ++k) {
    if (g_filler.barrier[k] == nullptr &&
        cudaEventCreateWithFlags(&g_filler.barrier[k], cudaEventDisableTiming) != cudaSuccess) {
      g_filler.barrier[k] = nullptr;
      return static_cast<int>(cudaGetLastError());
    }
    const cudaError_t err = cudaEventRecord(g_filler.barrier[k], streams[k]);
    if (err != cudaSuccess) return static_cast<int>(err);
  }
  ++g_filler.barrier_set;
  return 0;
}

/*
 * The bank plan of layer `layer` as the filler keeps it (pos: int32 [experts], see seventy_expert_pool_plan): returns
 * 0 with pos written, 2 with pos written when its pointer tables are stale (BankPlan: write them again before a prompt
 * step reads the bank), 1 when the layer has no plan (pos untouched).
 */
SEVENTY_API int seventy_expert_pool_plan_get(int layer, int32_t *pos) {
  using namespace seventy;
  std::lock_guard<std::mutex> lock(g_filler.mu);
  if (layer < 0 || layer >= static_cast<int>(g_filler.pools.size()) || pos == nullptr)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  const BankPlan &p = g_filler.pools[layer].plan;
  if (!p.active) return 1;
  std::memcpy(pos, p.pos.data(), p.pos.size() * sizeof(int32_t));
  return p.stale ? 2 : 0;
}

