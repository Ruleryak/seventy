#include "common.cuh"
#include "gguf_tables.cuh"

#include <type_traits>


/*
 * Exact products of GGUF weights with up to 32 FP16 activation rows on the tensor cores: the dense projections and
 * the routed experts of a decode or verify step. csrc/gguf_mmvq.cu has the int8 products of llama.cpp (an option,
 * with quantized activations).
 *
 * Numerics: every block format stores integers q times scales. The kernel turns the integers of each run of 32 values
 * into FP16 (exact: they have at most 11 significant bits), multiplies them with the FP16 activations on the tensor
 * cores (mma.m8n8k4, exact products, FP32 sums) and applies the scales of the run in FP32:
 * sum_run (s q - m) x = s sum_run q x - m sum_run x. That is the product of the dequantized FP32 weight with x up to
 * the order of the FP32 sums. sum_run x (formats with a min) comes from the tensor cores too (A = ones).
 *
 * Work split: a warp takes R tiles of 8 weight rows (the rows of A; lane (p, i), p = (lane >> 2) & 3,
 * i = (lane & 3) + 4 (lane >> 4), holds row i of each tile). k is cut into steps of 256 values; in each step the
 * quad-pair p takes the 64 values of unit p (two runs of 32), and the quad-pairs add their sums at the end. A block
 * of W warps (a template parameter) takes 8 R rows and splits the steps (warp w: steps w, w + W, ...); the warps add
 * their sums in shared memory. The activations are B (column i: activation row 8 t + i of n-tile t), read from global
 * memory (L1 cached); activation rows past the product's rows read row 0 and their columns are not written. Thread
 * (p, i) holds the sums of weight rows r = (i & 1) + 4 (i >> 2) and r + 2 of each tile for activation rows
 * (j & 1) + 2 ((i >> 1) & 1) + 4 (j >> 2), j = 0 .. 7; the scales of those rows come from the lanes that decoded them
 * (shuffles). The block shape (warps on the steps, groups of rows) follows the format and k only, never the number of
 * activation rows up to 8, so each row's sums come out the same in any step (staging the activations in shared
 * memory keeps the shape). With a plan, the planar types load each warp's next step while it adds the current one
 * (kPre; the same sums): short rows (the MoE down projection, k = 512) and the SwiGLU gate and up products.
 *
 * The block formats are ggml's (ggml-common.h and ggml-quants.c of llama.cpp, MIT License, Copyright (c) 2023-2026
 * The ggml authors).
 *
 * gguf_gemv_kernel computes out[c][j] = W[j] . x[c] for the activation rows c of one product: without a plan, x rows
 * 0 .. cols - 1 and the weight rows of wbase; with a plan (seventy_moe_plan, slots of up to 8 pairs), one product per
 * slot (expert slot_expert[slot] at wptrs[e], or wbase + e * w_stride, and the slot's pairs), as seventy_gguf_mmvq.
 *
 * Routed experts and dense weights in Q4_K, Q5_K and Q6_K load as 32-row tiles (Q4_KT, Q5_KT, Q6_KT: gguf_tile_k in
 * seventy/ops/kernels.py), and their products run on gguf_kt_kernel (with a plan, or 8 activation rows per slot
 * without one): each lane holds one weight row and the 4 quad pairs of a warp share the activations. The other
 * kernels read the tiles through the traits GQ4_KT, GQ5_KT and GQ6_KT, with the values and sums of the GGUF types.
 *
 * Routed experts in the i-quant types (IQ1_S .. IQ4_XS) load as 8-row tiles (IQ2_XXST .. IQ4_XST: one coalesced load
 * per plane and warp), and the products of their decode steps (a plan, slots of up to 8 pairs), also the fused gate,
 * up and SwiGLU, run on gguf_iq_kernel (iq_decode): the sums of gguf_gemv_kernel, with the next weight step in flight
 * during the products of the current one and the activations staged in shared memory or read before that prefetch.
 *
 * Dense Q2_0P products of up to 32 activation rows (k a multiple of 1024) run on gguf_q2p_kernel (q2p_dense): the
 * sums of gguf_gemv_kernel bit for bit, with the 4 quad-pairs of a warp on 4 weight tiles that share the activations.
 * Products of 1 to 3 rows run on gguf_q2r_kernel (q2r_dense) when it applies: the same bits, a warp group per 8 weight
 * rows and all 16 chains, the activations staged once per block (the step size of a plain decode). Products of 33 to
 * 64 rows run in one launch of gguf_q2w_kernel (q2w_dense) where it is faster than 2 launches: the same bits.
 */

namespace seventy {
namespace {

constexpr uint32_t kOnes = 0x3C003C00u;
constexpr uint32_t kMagic = 0x64006400u;

__device__ __forceinline__ float h2f(uint32_t u) { return __half2float(__ushort_as_half(static_cast<uint16_t>(u))); }

/*
 * The LoRA terms of one output of the fused gate, up and SwiGLU epilogues (seventy_gguf_gemv_swiglu_lora): add holds
 * the terms of the output row (FP32, gate columns 0 .. n - 1, then up columns n .. 2 n - 1). A term that is not zero
 * goes into the FP16 product before the activation with one rounding, as seventy_lora_moe_expand adds it to the FP16
 * rows of the separate products; a zero term leaves the product as it is.
 */
__device__ __forceinline__ void lora_gate_up(float &g16, float &u16, const float *add, int c, int n) {
  const float dg = add[c], du = add[n + c];
  if (dg != 0.0f) g16 = __half2float(__float2half_rn(g16 + dg));
  if (du != 0.0f) u16 = __half2float(__float2half_rn(u16 + du));
}

__device__ __forceinline__ uint32_t hsub2_bits(uint32_t a, uint32_t b) {
  __half2 r = __hsub2(*reinterpret_cast<__half2 *>(&a), *reinterpret_cast<__half2 *>(&b));
  return *reinterpret_cast<uint32_t *>(&r);
}

/* An unsigned byte value as FP32 (exact, without I2F). */
__device__ __forceinline__ float ubyte_f(uint32_t v) { return __uint_as_float(0x4B000000u | v) - 8388608.0f; }

/* N 32-bit words from a 2-byte aligned address (aligned loads joined with funnel shifts). */
template <int N>
__device__ __forceinline__ void load_words(const uint8_t *p, uint32_t (&w)[N]) {
  const uintptr_t a = reinterpret_cast<uintptr_t>(p);
  const uint32_t *q = reinterpret_cast<const uint32_t *>(a & ~static_cast<uintptr_t>(3));
  const uint32_t sh = static_cast<uint32_t>(a & 3) * 8;
  uint32_t prev = __ldg(q);
#pragma unroll
  for (int i = 0; i < N; ++i) {
    const uint32_t next = (i + 1 < N || sh) ? __ldg(q + i + 1) : 0u;
    w[i] = __funnelshift_r(prev, next, sh);
    prev = next;
  }
}

/* Four signed bytes as two FP16 pairs (exact): bytes 0, 1 and bytes 2, 3. */
__device__ __forceinline__ void i8x4_h2(uint32_t w, uint32_t &a, uint32_t &b) {
  a = hsub2_bits(__byte_perm(w, 0, 0x4140) ^ 0x64806480u, 0x64806480u);
  b = hsub2_bits(__byte_perm(w, 0, 0x4342) ^ 0x64806480u, 0x64806480u);
}

/* Four unsigned grid bytes g as two exact FP16 pairs (g0, g1), (g2, g3), negated where bits 0 .. 3 of s are set (the
   bytes as 1024 + g less 1024; s * 0x40008000 puts bits 0 and 1 at bits 15 and 31, s * 0x10002000 bits 2 and 3, the
   two products without overlap). */
__device__ __forceinline__ void grid_h2(uint32_t g, uint32_t s, uint32_t &a, uint32_t &b) {
  a = hsub2_bits(__byte_perm(g, 0x64646464u, 0x5140), 0x64006400u) ^ ((s * 0x40008000u) & 0x80008000u);
  b = hsub2_bits(__byte_perm(g, 0x64646464u, 0x5342), 0x64006400u) ^ ((s * 0x10002000u) & 0x80008000u);
}

/* grid_h2 with the sign bits 4 .. 7 of a sign byte s (s < 256): s * 0x04000800 puts bits 4 and 5 at bits 15 and 31,
   s * 0x01000200 bits 6 and 7 (the two shifted copies of s do not overlap: no carries), as grid_h2 of s >> 4. */
__device__ __forceinline__ void grid_h2_hi(uint32_t g, uint32_t s, uint32_t &a, uint32_t &b) {
  a = hsub2_bits(__byte_perm(g, 0x64646464u, 0x5140), 0x64006400u) ^ ((s * 0x04000800u) & 0x80008000u);
  b = hsub2_bits(__byte_perm(g, 0x64646464u, 0x5342), 0x64006400u) ^ ((s * 0x01000200u) & 0x80008000u);
}

/* The codebook word at byte offset off of a codebook in shared memory. */
template <class T>
__device__ __forceinline__ T grid_at(const uint32_t *grid, uint32_t off) {
  return *reinterpret_cast<const T *>(reinterpret_cast<const uint8_t *>(grid) + off);
}

/* The 8 sign bits of IQ3_XXS sign index v (7 bits; bit 7 makes the parity even), as ggml's ksigns table. */
__device__ __forceinline__ uint32_t ksigns(uint32_t v) { return v | ((__popc(v) & 1u) << 7); }

/* PTX prmt.b32: bytes of a (0 .. 3) and b (4 .. 7) by the 4 selectors of s[15:0]; a selector with bit 3 set copies
   the sign of its byte (unlike __byte_perm, which masks bit 3 off). */
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}

/*
 * The table values of the 8 4-bit indices of q4 (bytes j .. j + 3 of an IQ4_NL body: values j .. j + 3 in the low
 * halves, j + 16 .. j + 19 in the high halves) as exact FP16 pairs: lo = (j, j + 1), (j + 2, j + 3), hi = (j + 16,
 * j + 17), (j + 18, j + 19). t: the table as unsigned bytes value + 128 (iq4_table). The lookup is llama.cpp's
 * get_int_from_table_16 (ggml/src/ggml-cuda/vecdotq.cuh, MIT License; csrc/ggml/vecdotq.cuh) with the table in
 * registers and PTX prmt; the bytes go to FP16 as 1024 + byte (high byte 0x64) less 1152, without the int8 step.
 */
__device__ __forceinline__ void table16_h2(uint32_t q4, const uint32_t (&t)[4], uint32_t (&lo)[2], uint32_t (&hi)[2]) {
  const uint32_t qm = q4 & 0x77777777u;
  const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
  uint32_t tmp[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const uint32_t q = qm >> (16 * i);
    tmp[i] = prmt(prmt(t[0], t[1], q), prmt(t[2], t[3], q), sel >> (16 * i));
  }
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    lo[i] = hsub2_bits(prmt(tmp[i], 0x64646464u, 0x5240u), 0x64806480u);
    hi[i] = hsub2_bits(prmt(tmp[i], 0x64646464u, 0x5341u), 0x64806480u);
  }
}

/* The IQ4_NL table (kvalues_iq4nl) as unsigned bytes value + 128, for table16_h2. */
__device__ __forceinline__ void iq4_table(uint32_t (&t)[4]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) t[i] = __ldg(reinterpret_cast<const uint32_t *>(gguf::kValuesIq4nl) + i) ^ 0x80808080u;
}


/*
 * Q4_K: 256 values in 144 bytes (d, dmin, 12 bytes of 6-bit scales and mins, 128 bytes of 4-bit values). Unit p:
 * qs bytes 32 p .. 32 p + 31; run 0 = their low halves (sub-block 2 p), run 1 = their high halves (2 p + 1, taken as
 * 16 q and the scale divided by 16).
 */
struct GQ4_K {
  static constexpr int kValues = 256, kBytes = 144, kSubs = 1;
  static constexpr bool kMin = true;
  static constexpr int kGrid = 0;
  static constexpr bool kMid = false;
  static constexpr bool kPlanar = false;
  struct Lane {
    int p;
  };
  struct Raw {
    uint4 hdr, q0, q1;
  };
  static __device__ __forceinline__ Lane lane(int p) { return {p}; }
  static __device__ __forceinline__ int koff(int b, int r, const Lane &l) { return 256 * b + 64 * l.p + 32 * r; }
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l) {
    const uint8_t *blk = row + b * kBytes;
    return {__ldg(reinterpret_cast<const uint4 *>(blk)), __ldg(reinterpret_cast<const uint4 *>(blk + 16 + 32 * l.p)),
            __ldg(reinterpret_cast<const uint4 *>(blk + 32 + 32 * l.p))};
  }
  /* The scales and mins of sub-blocks 2 p and 2 p + 1 as 16-bit pairs (as llama.cpp's vec_dot_q4_K_q8_1). */
  static __device__ __forceinline__ void scales(const Raw &raw, const Lane &l, float (&s)[2][1], float (&mn)[2][1]) {
    const uint32_t y = raw.hdr.y, z = raw.hdr.z, w = raw.hdr.w;
    const int sh = 16 * (l.p & 1);
    const uint32_t lo_s = (y >> sh) & 0x3f3fu, lo_m = (z >> sh) & 0x3f3fu;
    const uint32_t hi_s = ((w >> sh) & 0x0f0fu) | (((y >> sh) & 0xc0c0u) >> 2);
    const uint32_t hi_m = (((w >> sh) >> 4) & 0x0f0fu) | (((z >> sh) & 0xc0c0u) >> 2);
    const uint32_t sc = l.p < 2 ? lo_s : hi_s, m = l.p < 2 ? lo_m : hi_m;
    const float d = h2f(raw.hdr.x), dm = h2f(raw.hdr.x >> 16);
    s[0][0] = d * ubyte_f(sc & 0xff);
    s[1][0] = d * 0.0625f * ubyte_f(sc >> 8);
    mn[0][0] = dm * ubyte_f(m & 0xff);
    mn[1][0] = dm * ubyte_f(m >> 8);
  }
  static __device__ __forceinline__ void decode(const Raw &raw, const Lane &, int r, uint32_t (&a)[16],
                                                const uint32_t *grid) {
    decode_bytes<0x4140, 0x4342>(raw, r, a);
  }
  /* decode with the byte selectors S0 (values 0, 1 of a word) and S1 (values 2, 3). */
  template <uint32_t S0, uint32_t S1>
  static __device__ __forceinline__ void decode_bytes(const Raw &raw, int r, uint32_t (&a)[16]) {
    const uint32_t q[8] = {raw.q0.x, raw.q0.y, raw.q0.z, raw.q0.w, raw.q1.x, raw.q1.y, raw.q1.z, raw.q1.w};
    const uint32_t mask = r ? 0x00F000F0u : 0x000F000Fu;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      a[2 * w] = hsub2_bits((__byte_perm(q[w], 0, S0) & mask) | kMagic, kMagic);
      a[2 * w + 1] = hsub2_bits((__byte_perm(q[w], 0, S1) & mask) | kMagic, kMagic);
    }
  }
};

/*
 * Q6_K: 256 values in 210 bytes (128 bytes of the low 4 bits, 64 of the high 2 bits, 16 int8 scales of 16 values, d).
 * Unit p: ql bytes 32 p .. 32 p + 31 and qh bytes 32 (p >> 1) .. + 31; run 0 = values 128 (p >> 1) + 32 (p & 1) + l
 * (low halves, qh bits 2 (p & 1)), run 1 = the same + 64 (high halves, qh bits 2 (p & 1) + 4). The block is 2-byte
 * aligned. A word of ql and qh gives 4 values at once: the 4 bits and the 2 high bits of each byte (masks keep each
 * byte's own bits) as 4 six-bit bytes, then FP16 as 1024 + byte less 1056.
 */
struct GQ6_K {
  static constexpr int kValues = 256, kBytes = 210, kSubs = 2;
  static constexpr bool kMin = false;
  static constexpr int kGrid = 0;
  static constexpr bool kMid = true;
  static constexpr bool kPlanar = false;
  struct Lane {
    int p, sh, base, idx;
  };
  struct Raw {
    uint32_t ql[8], qh[8];
    uint32_t d, sc0, sc1;
  };
  static __device__ __forceinline__ Lane lane(int p) {
    return {p, 2 * (p & 1), 128 * (p >> 1) + 32 * (p & 1), 8 * (p >> 1) + 2 * (p & 1)};
  }
  static __device__ __forceinline__ int koff(int b, int r, const Lane &l) { return 256 * b + l.base + 64 * r; }
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l) {
    const uint8_t *blk = row + b * kBytes;
    Raw raw;
    load_words<8>(blk + 32 * l.p, raw.ql);
    load_words<8>(blk + 128 + 32 * (l.p >> 1), raw.qh);
    raw.d = __ldg(reinterpret_cast<const uint16_t *>(blk + 208));
    raw.sc0 = __ldg(reinterpret_cast<const uint16_t *>(blk + 192 + l.idx));
    raw.sc1 = __ldg(reinterpret_cast<const uint16_t *>(blk + 196 + l.idx));
    return raw;
  }
  static __device__ __forceinline__ void scales(const Raw &raw, const Lane &, float (&s)[2][2], float (&mn)[2][2]) {
    const float d = h2f(raw.d);
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const uint32_t sc = r ? raw.sc1 : raw.sc0;
      s[r][0] = d * static_cast<float>(static_cast<int8_t>(sc & 0xff));
      s[r][1] = d * static_cast<float>(static_cast<int8_t>(sc >> 8));
      mn[r][0] = mn[r][1] = 0.0f;
    }
  }
  static __device__ __forceinline__ void decode(const Raw &raw, const Lane &l, int r, uint32_t (&a)[16],
                                                const uint32_t *grid) {
    const uint32_t bias = 0x64206420u;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const uint32_t lo = r == 0 ? raw.ql[w] : raw.ql[w] >> 4;
      const uint32_t hi = r == 0 ? raw.qh[w] << (4 - l.sh) : raw.qh[w] >> l.sh;
      const uint32_t v = (lo & 0x0F0F0F0Fu) | (hi & 0x30303030u);
      a[2 * w] = hsub2_bits(__byte_perm(v, 0x64646464u, 0x5140), bias);
      a[2 * w + 1] = hsub2_bits(__byte_perm(v, 0x64646464u, 0x5342), bias);
    }
  }
};

/*
 * Q6_KP: Q6_K rows repacked at load into planes (kernels.gguf_planar): the ql bytes of the row's blocks (128 each),
 * then their qh bytes (64 each), their scales (16 each) and their d (2 each), the row padded to 16 bytes. Same values;
 * unit p of a block reads its 32 ql and 32 qh bytes with 16-byte loads. Decoded as Q6_K.
 */
struct GQ6_KP {
  static constexpr int kValues = 256, kBytes = 210, kSubs = 2;
  static constexpr bool kMin = false;
  static constexpr int kGrid = 0;
  static constexpr bool kMid = true;
  static constexpr bool kPlanar = true;
  using Lane = GQ6_K::Lane;
  using Raw = GQ6_K::Raw;
  static __host__ __device__ __forceinline__ int64_t row_bytes(int k) { return (k / 256 * 210 + 15) / 16 * 16; }
  static __device__ __forceinline__ Lane lane(int p) { return GQ6_K::lane(p); }
  static __device__ __forceinline__ int koff(int b, int r, const Lane &l) { return GQ6_K::koff(b, r, l); }
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l, int k) {
    const int nb = k / 256;
    Raw raw;
    const uint4 *ql = reinterpret_cast<const uint4 *>(row + b * 128 + 32 * l.p);
    const uint4 *qh = reinterpret_cast<const uint4 *>(row + nb * 128 + b * 64 + 32 * (l.p >> 1));
    const uint4 a0 = __ldg(ql), a1 = __ldg(ql + 1), h0 = __ldg(qh), h1 = __ldg(qh + 1);
    const uint32_t lw[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
    const uint32_t hw[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      raw.ql[w] = lw[w];
      raw.qh[w] = hw[w];
    }
    const uint8_t *sc = row + nb * 192 + b * 16;
    raw.sc0 = __ldg(reinterpret_cast<const uint16_t *>(sc + l.idx));
    raw.sc1 = __ldg(reinterpret_cast<const uint16_t *>(sc + l.idx + 4));
    raw.d = __ldg(reinterpret_cast<const uint16_t *>(row + nb * 208 + 2 * b));
    return raw;
  }
  static __device__ __forceinline__ void scales(const Raw &raw, const Lane &l, float (&s)[2][2], float (&mn)[2][2]) {
    GQ6_K::scales(raw, l, s, mn);
  }
  static __device__ __forceinline__ void decode(const Raw &raw, const Lane &l, int r, uint32_t (&a)[16],
                                                const uint32_t *grid) {
    GQ6_K::decode(raw, l, r, a, grid);
  }
};

/*
 * Q5_K: 256 values in 176 bytes (d, dmin, 12 bytes of scales and mins as Q4_K, 32 bytes of the fifth bits qh, 128 of
 * 4-bit values). Unit p: qs bytes 32 p .. 32 p + 31 and all of qh; run 0 = low halves + qh bit 2 p, run 1 = high
 * halves + qh bit 2 p + 1. A word of qs and qh gives 4 five-bit values at once, then FP16 as 1024 + byte less 1024.
 */
struct GQ5_K {
  static constexpr int kValues = 256, kBytes = 176, kSubs = 1;
  static constexpr bool kMin = true;
  static constexpr int kGrid = 0;
  static constexpr bool kMid = true;
  static constexpr bool kPlanar = false;
  struct Lane {
    int p;
  };
  struct Raw {
    uint4 hdr, h0, h1, q0, q1;
  };
  static __device__ __forceinline__ Lane lane(int p) { return {p}; }
  static __device__ __forceinline__ int koff(int b, int r, const Lane &l) { return 256 * b + 64 * l.p + 32 * r; }
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l) {
    const uint4 *v = reinterpret_cast<const uint4 *>(row + b * kBytes);
    return {__ldg(v), __ldg(v + 1), __ldg(v + 2), __ldg(v + 3 + 2 * l.p), __ldg(v + 4 + 2 * l.p)};
  }
  static __device__ __forceinline__ void scales(const Raw &raw, const Lane &l, float (&s)[2][1], float (&mn)[2][1]) {
    const GQ4_K::Raw r4{raw.hdr, raw.q0, raw.q1};
    GQ4_K::scales(r4, GQ4_K::Lane{l.p}, s, mn);
    s[1][0] *= 16.0f;
  }
  static __device__ __forceinline__ void decode(const Raw &raw, const Lane &l, int r, uint32_t (&a)[16],
                                                const uint32_t *grid) {
    decode_bytes<0x5140, 0x5342>(raw, l, r, a);
  }
  template <uint32_t S0, uint32_t S1>
  static __device__ __forceinline__ void decode_bytes(const Raw &raw, const Lane &l, int r, uint32_t (&a)[16]) {
    const uint32_t q[8] = {raw.q0.x, raw.q0.y, raw.q0.z, raw.q0.w, raw.q1.x, raw.q1.y, raw.q1.z, raw.q1.w};
    const uint32_t h[8] = {raw.h0.x, raw.h0.y, raw.h0.z, raw.h0.w, raw.h1.x, raw.h1.y, raw.h1.z, raw.h1.w};
    const int sh = 2 * l.p + r;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const uint32_t lo = r == 0 ? q[w] : q[w] >> 4;
      const uint32_t v = (lo & 0x0F0F0F0Fu) | (((h[w] >> sh) & 0x01010101u) << 4);
      a[2 * w] = hsub2_bits(__byte_perm(v, 0x64646464u, S0), kMagic);
      a[2 * w + 1] = hsub2_bits(__byte_perm(v, 0x64646464u, S1), kMagic);
    }
  }
};

/*
 * Q4_KT and Q5_KT: Q4_K and Q5_K matrices of n rows (a multiple of 32) in tiles of 32 rows (gguf_tile_k): the 16-byte
 * chunk c of block b of row 32 t + 8 qp + 4 h + j is at ((t nb + b) C + c) 512 + 16 (16 h + 4 qp + j) (nb blocks per
 * row, C = 9 or 11 chunks per block), so the 32 rows of a tile give each chunk as 512 bytes in a row, in the order of
 * the lanes that hold them as rows of A (gguf_kt_kernel). The bytes of each 4-byte word of qh and qs are stored in the
 * order 0, 2, 1, 3. These traits read the tiles for the other kernels; the values are those of Q4_K and Q5_K.
 */
__host__ __device__ __forceinline__ int kt_lane(int r) { return 16 * ((r >> 2) & 1) + 4 * (r >> 3) + (r & 3); }

template <int C>
struct GKTiled {
  static __host__ __device__ __forceinline__ int64_t row_bytes(int k) { return static_cast<int64_t>(k / 256) * 16 * C; }
  static __device__ __forceinline__ const uint8_t *row(const uint8_t *w, int r, int k) {
    return w + static_cast<int64_t>(r >> 5) * 32 * row_bytes(k) + 16 * kt_lane(r & 31);
  }
  static __device__ __forceinline__ uint4 chunk(const uint8_t *row, int b, int c) {
    return __ldg(reinterpret_cast<const uint4 *>(row + (b * C + c) * 512));
  }
};

struct GQ4_KT : GQ4_K, GKTiled<9> {
  static constexpr bool kPlanar = true;
  using GKTiled<9>::row_bytes;
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l, int k) {
    return {chunk(row, b, 0), chunk(row, b, 1 + 2 * l.p), chunk(row, b, 2 + 2 * l.p)};
  }
  static __device__ __forceinline__ void decode(const Raw &raw, const Lane &, int r, uint32_t (&a)[16],
                                                const uint32_t *grid) {
    decode_bytes<0x4240, 0x4341>(raw, r, a);
  }
};

struct GQ5_KT : GQ5_K, GKTiled<11> {
  static constexpr bool kPlanar = true;
  using GKTiled<11>::row_bytes;
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l, int k) {
    return {chunk(row, b, 0), chunk(row, b, 1), chunk(row, b, 2), chunk(row, b, 3 + 2 * l.p),
            chunk(row, b, 4 + 2 * l.p)};
  }
  static __device__ __forceinline__ void decode(const Raw &raw, const Lane &l, int r, uint32_t (&a)[16],
                                                const uint32_t *grid) {
    decode_bytes<0x5240, 0x5341>(raw, l, r, a);
  }
};

/* (a & b) | c in one LOP3 (b an immediate, c a register). */
template <uint32_t B>
__device__ __forceinline__ uint32_t and_or(uint32_t a, uint32_t c) {
  uint32_t r;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(a), "n"(B), "r"(c));
  return r;
}

/* (a & b) | c | (d & e) in two LOP3s. */
template <uint32_t B, uint32_t E>
__device__ __forceinline__ uint32_t and_or_and(uint32_t a, uint32_t c, uint32_t d) {
  uint32_t r;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(d), "n"(E), "r"(and_or<B>(a, c)));
  return r;
}

/*
 * Q6_KT: Q6_K matrices of n rows (a multiple of 32) in tiles of 32 rows (gguf_tile_k): per tile and block of 256
 * values 6720 bytes, 13 chunks of 512 bytes (chunk c of the 32 rows in the order of the lanes, as Q4_KT) and then the d
 * of the 32 rows (2 bytes each, in the same order). Chunk 0 holds the 16 scales. Unit u = 2 n + j (runs h = 0, 1: the
 * values 128 n + 64 h + 32 j + l, l < 32): chunks 1 + 3 u and 2 + 3 u hold its ql bytes 64 n + 32 j .. + 31 (each
 * 4-byte word in the byte order 0, 2, 1, 3), chunk 3 + 3 u the high bit pairs of its 64 values: bits 16 o + 2 (2 g + h)
 * of word w hold the pair of value l = 8 w + 2 g + o of run h (g < 4, o < 2). Run 0 decodes to 1024 + q, run 1 to
 * 1024 + 16 q (its scales over 16). The row of the general kernels carries its lane: tile row + 16 lane + lane / 4
 * (the tiles start at multiples of 64 bytes).
 */
template <int Hi>
__device__ __forceinline__ void kt6_decode(const uint4 &q0, const uint4 &q1, const uint4 &qh, uint32_t magic,
                                           uint32_t (&a)[16]) {
  constexpr uint32_t kMask = Hi ? 0x00F000F0u : 0x000F000Fu, kBits = Hi ? 0x03000300u : 0x00300030u;
  constexpr uint32_t kBias = Hi ? 0x66006600u : 0x64206420u;
  const uint32_t q[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
  const uint32_t h[4] = {qh.x, qh.y, qh.z, qh.w};
#pragma unroll
  for (int w = 0; w < 8; ++w) {
#pragma unroll
    for (int o = 0; o < 2; ++o) {
      const int sh = 4 + 2 * Hi - 4 * (2 * (w & 1) + o);
      const uint32_t hs = sh >= 0 ? h[w >> 1] << sh : h[w >> 1] >> -sh;
      a[2 * w + o] = hsub2_bits(and_or_and<kMask, kBits>(o ? q[w] >> 8 : q[w], magic, hs), kBias);
    }
  }
}

/* A signed byte (the low 8 bits of v) as FP32 (exact, without I2F). */
__device__ __forceinline__ float sbyte_f(uint32_t v) {
  return __uint_as_float(0x4B000000u | ((v & 0xffu) ^ 0x80u)) - 8388736.0f;
}

struct GQ6_KT : GQ6_K {
  static constexpr bool kPlanar = true;
  static constexpr int kBlock = 6720;
  struct Raw {
    uint4 q0, q1, h;
    uint2 sc;
    uint32_t d;
  };
  static __host__ __device__ __forceinline__ int64_t row_bytes(int k) { return static_cast<int64_t>(k / 256) * 210; }
  static __device__ __forceinline__ const uint8_t *row(const uint8_t *w, int r, int k) {
    const int ln = kt_lane(r & 31);
    return w + static_cast<int64_t>(r >> 5) * 32 * row_bytes(k) + 16 * ln + (ln >> 2);
  }
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l, int k) {
    const uintptr_t u = reinterpret_cast<uintptr_t>(row);
    const int ln = static_cast<int>(((u >> 4) & 3) | ((u & 7) << 2));
    const uint8_t *blk = row - (u & 7) + b * kBlock;
    const uint4 *c = reinterpret_cast<const uint4 *>(blk);
    Raw raw;
    raw.q0 = __ldg(c + 32 * (1 + 3 * l.p));
    raw.q1 = __ldg(c + 32 * (2 + 3 * l.p));
    raw.h = __ldg(c + 32 * (3 + 3 * l.p));
    raw.sc = __ldg(reinterpret_cast<const uint2 *>(blk) + (l.p >> 1));
    raw.d = __ldg(reinterpret_cast<const uint16_t *>(blk - 16 * ln + 13 * 512) + ln);
    return raw;
  }
  static __device__ __forceinline__ void scales(const Raw &raw, const Lane &l, float (&s)[2][2], float (&mn)[2][2]) {
    const float d = h2f(raw.d);
    const int sh = 16 * (l.p & 1);
    s[0][0] = d * sbyte_f(raw.sc.x >> sh);
    s[0][1] = d * sbyte_f(raw.sc.x >> (sh + 8));
    s[1][0] = d * 0.0625f * sbyte_f(raw.sc.y >> sh);
    s[1][1] = d * 0.0625f * sbyte_f(raw.sc.y >> (sh + 8));
    mn[0][0] = mn[0][1] = mn[1][0] = mn[1][1] = 0.0f;
  }
  static __device__ __forceinline__ void decode(const Raw &raw, const Lane &, int r, uint32_t (&a)[16],
                                                const uint32_t *grid) {
    if (r == 0)
      kt6_decode<0>(raw.q0, raw.q1, raw.h, kMagic, a);
    else
      kt6_decode<1>(raw.q0, raw.q1, raw.h, kMagic, a);
  }
};

/* Q8_0: 32 values in 34 bytes (d, 32 int8). Unit p: blocks 8 b + 2 p + r (run r); 2-byte aligned. */
struct GQ8_0 {
  static constexpr int kValues = 32, kBytes = 34, kSubs = 1;
  static constexpr bool kMin = false;
  static constexpr int kGrid = 0;
  static constexpr bool kMid = false;
  static constexpr bool kPlanar = false;
  struct Lane {
    int p;
  };
  struct Raw {
    uint32_t q[2][8];
    uint32_t d[2];
  };
  static __device__ __forceinline__ Lane lane(int p) { return {p}; }
  static __device__ __forceinline__ int koff(int b, int r, const Lane &l) { return 256 * b + 64 * l.p + 32 * r; }
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l) {
    Raw raw;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const uint8_t *blk = row + (8 * b + 2 * l.p + r) * kBytes;
      raw.d[r] = __ldg(reinterpret_cast<const uint16_t *>(blk));
      load_words<8>(blk + 2, raw.q[r]);
    }
    return raw;
  }
  static __device__ __forceinline__ void scales(const Raw &raw, const Lane &, float (&s)[2][1], float (&mn)[2][1]) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      s[r][0] = h2f(raw.d[r]);
      mn[r][0] = 0.0f;
    }
  }
  static __device__ __forceinline__ void decode(const Raw &raw, const Lane &, int r, uint32_t (&a)[16],
                                                const uint32_t *grid) {
#pragma unroll
    for (int w = 0; w < 8; ++w) i8x4_h2(raw.q[r][w], a[2 * w], a[2 * w + 1]);
  }
};

/* Q5_0: 32 values in 22 bytes (d, 4 bytes qh of the fifth bits, 16 bytes of 4-bit qs: values 0 .. 15 the low
   halves, 16 .. 31 the high halves). Value j = d (((qs[j % 16] >> 4 (j / 16)) & 15) + 16 ((qh >> j) & 1) - 16), as
   ggml's dequantize_row_q5_0. Unit p: blocks 8 b + 2 p + r (run r); 2-byte aligned. */
struct GQ5_0 {
  static constexpr int kValues = 32, kBytes = 22, kSubs = 1;
  static constexpr bool kMin = false;
  static constexpr int kGrid = 0;
  static constexpr bool kMid = false;
  static constexpr bool kPlanar = false;
  struct Lane {
    int p;
  };
  struct Raw {
    uint32_t q[2][4];
    uint32_t qh[2], d[2];
  };
  static __device__ __forceinline__ Lane lane(int p) { return {p}; }
  static __device__ __forceinline__ int koff(int b, int r, const Lane &l) { return 256 * b + 64 * l.p + 32 * r; }
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l) {
    Raw raw;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const uint8_t *blk = row + (8 * b + 2 * l.p + r) * kBytes;
      const uint16_t *h = reinterpret_cast<const uint16_t *>(blk);
      raw.d[r] = __ldg(h);
      raw.qh[r] = static_cast<uint32_t>(__ldg(h + 1)) | (static_cast<uint32_t>(__ldg(h + 2)) << 16);
      load_words<4>(blk + 6, raw.q[r]);
    }
    return raw;
  }
  static __device__ __forceinline__ void scales(const Raw &raw, const Lane &, float (&s)[2][1], float (&mn)[2][1]) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      s[r][0] = h2f(raw.d[r]);
      mn[r][0] = 0.0f;
    }
  }
  /* Bits 0 .. 3 of x at bit 4 of bytes 0 .. 3. */
  static __device__ __forceinline__ uint32_t spread4(uint32_t x) {
    return ((x & 1u) << 4) | ((x & 2u) << 11) | ((x & 4u) << 18) | ((x & 8u) << 25);
  }
  /* Four unsigned 5-bit values u (one per byte) as two exact FP16 pairs u - 16. */
  static __device__ __forceinline__ void u5_h2(uint32_t u, uint32_t &a, uint32_t &b) {
    a = hsub2_bits(__byte_perm(u, 0x64646464u, 0x5140), 0x64106410u);
    b = hsub2_bits(__byte_perm(u, 0x64646464u, 0x5342), 0x64106410u);
  }
  static __device__ __forceinline__ void decode(const Raw &raw, const Lane &, int r, uint32_t (&a)[16],
                                                const uint32_t *grid) {
    const uint32_t qh = raw.qh[r];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const uint32_t q = raw.q[r][w];
      u5_h2((q & 0x0F0F0F0Fu) | spread4((qh >> (4 * w)) & 15u), a[2 * w], a[2 * w + 1]);
      u5_h2(((q >> 4) & 0x0F0F0F0Fu) | spread4((qh >> (16 + 4 * w)) & 15u), a[8 + 2 * w], a[8 + 2 * w + 1]);
    }
  }
};

/* Four unsigned bytes u as two FP16 pairs u - bias (exact for bytes and bias up to 255): bytes 0, 1 and bytes 2, 3.
   b2 is the FP16 pair 1024 + bias. */
__device__ __forceinline__ void ubytes_h2(uint32_t u, uint32_t b2, uint32_t &a, uint32_t &b) {
  a = hsub2_bits(__byte_perm(u, 0x64646464u, 0x5140), b2);
  b = hsub2_bits(__byte_perm(u, 0x64646464u, 0x5342), b2);
}

/* Q4_0: 32 values in 18 bytes (d, 16 bytes of 4-bit qs: values 0 .. 15 the low halves, 16 .. 31 the high halves).
   Value j = d (((qs[j % 16] >> 4 (j / 16)) & 15) - 8), as ggml's dequantize_row_q4_0. Unit p: blocks 8 b + 2 p + r
   (run r); 2-byte aligned. */
struct GQ4_0 {
  static constexpr int kValues = 32, kBytes = 18, kSubs = 1;
  static constexpr bool kMin = false;
  static constexpr int kGrid = 0;
  static constexpr bool kMid = false;
  static constexpr bool kPlanar = false;
  struct Lane {
    int p;
  };
  struct Raw {
    uint32_t q[2][4];
    uint32_t d[2];
  };
  static __device__ __forceinline__ Lane lane(int p) { return {p}; }
  static __device__ __forceinline__ int koff(int b, int r, const Lane &l) { return 256 * b + 64 * l.p + 32 * r; }
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l) {
    Raw raw;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const uint8_t *blk = row + (8 * b + 2 * l.p + r) * kBytes;
      raw.d[r] = __ldg(reinterpret_cast<const uint16_t *>(blk));
      load_words<4>(blk + 2, raw.q[r]);
    }
    return raw;
  }
  static __device__ __forceinline__ void scales(const Raw &raw, const Lane &, float (&s)[2][1], float (&mn)[2][1]) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      s[r][0] = h2f(raw.d[r]);
      mn[r][0] = 0.0f;
    }
  }
  static __device__ __forceinline__ void decode(const Raw &raw, const Lane &, int r, uint32_t (&a)[16],
                                                const uint32_t *grid) {
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const uint32_t q = raw.q[r][w];
      ubytes_h2(q & 0x0F0F0F0Fu, 0x64086408u, a[2 * w], a[2 * w + 1]);
      ubytes_h2((q >> 4) & 0x0F0F0F0Fu, 0x64086408u, a[8 + 2 * w], a[8 + 2 * w + 1]);
    }
  }
};

/* Q4_1: 32 values in 20 bytes (d, m, 16 bytes of 4-bit qs as in Q4_0). Value j = d q_j + m, as ggml's
   dequantize_row_q4_1: the kernel adds d (sum of q x) - (-m) (sum of x) (kMin). Unit p: blocks 8 b + 2 p + r (run
   r); 2-byte aligned. */
struct GQ4_1 {
  static constexpr int kValues = 32, kBytes = 20, kSubs = 1;
  static constexpr bool kMin = true;
  static constexpr int kGrid = 0;
  static constexpr bool kMid = false;
  static constexpr bool kPlanar = false;
  struct Lane {
    int p;
  };
  struct Raw {
    uint32_t q[2][4];
    uint32_t d[2], m[2];
  };
  static __device__ __forceinline__ Lane lane(int p) { return {p}; }
  static __device__ __forceinline__ int koff(int b, int r, const Lane &l) { return 256 * b + 64 * l.p + 32 * r; }
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l) {
    Raw raw;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const uint8_t *blk = row + (8 * b + 2 * l.p + r) * kBytes;
      const uint16_t *h = reinterpret_cast<const uint16_t *>(blk);
      raw.d[r] = __ldg(h);
      raw.m[r] = __ldg(h + 1);
      load_words<4>(blk + 4, raw.q[r]);
    }
    return raw;
  }
  static __device__ __forceinline__ void scales(const Raw &raw, const Lane &, float (&s)[2][1], float (&mn)[2][1]) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      s[r][0] = h2f(raw.d[r]);
      mn[r][0] = -h2f(raw.m[r]);
    }
  }
  static __device__ __forceinline__ void decode(const Raw &raw, const Lane &, int r, uint32_t (&a)[16],
                                                const uint32_t *grid) {
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const uint32_t q = raw.q[r][w];
      ubytes_h2(q & 0x0F0F0F0Fu, kMagic, a[2 * w], a[2 * w + 1]);
      ubytes_h2((q >> 4) & 0x0F0F0F0Fu, kMagic, a[8 + 2 * w], a[8 + 2 * w + 1]);
    }
  }
};

/* Q5_1: 32 values in 24 bytes (d, m, 4 bytes qh of the fifth bits, 16 bytes of 4-bit qs as in Q5_0). Value j =
   d (((qs[j % 16] >> 4 (j / 16)) & 15) + 16 ((qh >> j) & 1)) + m, as ggml's dequantize_row_q5_1 (kMin as in Q4_1).
   Unit p: blocks 8 b + 2 p + r (run r); 2-byte aligned. */
struct GQ5_1 {
  static constexpr int kValues = 32, kBytes = 24, kSubs = 1;
  static constexpr bool kMin = true;
  static constexpr int kGrid = 0;
  static constexpr bool kMid = false;
  static constexpr bool kPlanar = false;
  struct Lane {
    int p;
  };
  struct Raw {
    uint32_t q[2][4];
    uint32_t qh[2], d[2], m[2];
  };
  static __device__ __forceinline__ Lane lane(int p) { return {p}; }
  static __device__ __forceinline__ int koff(int b, int r, const Lane &l) { return 256 * b + 64 * l.p + 32 * r; }
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l) {
    Raw raw;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const uint8_t *blk = row + (8 * b + 2 * l.p + r) * kBytes;
      const uint16_t *h = reinterpret_cast<const uint16_t *>(blk);
      raw.d[r] = __ldg(h);
      raw.m[r] = __ldg(h + 1);
      raw.qh[r] = static_cast<uint32_t>(__ldg(h + 2)) | (static_cast<uint32_t>(__ldg(h + 3)) << 16);
      load_words<4>(blk + 8, raw.q[r]);
    }
    return raw;
  }
  static __device__ __forceinline__ void scales(const Raw &raw, const Lane &, float (&s)[2][1], float (&mn)[2][1]) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      s[r][0] = h2f(raw.d[r]);
      mn[r][0] = -h2f(raw.m[r]);
    }
  }
  static __device__ __forceinline__ void decode(const Raw &raw, const Lane &, int r, uint32_t (&a)[16],
                                                const uint32_t *grid) {
    const uint32_t qh = raw.qh[r];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const uint32_t q = raw.q[r][w];
      ubytes_h2((q & 0x0F0F0F0Fu) | GQ5_0::spread4((qh >> (4 * w)) & 15u), kMagic, a[2 * w], a[2 * w + 1]);
      ubytes_h2(((q >> 4) & 0x0F0F0F0Fu) | GQ5_0::spread4((qh >> (16 + 4 * w)) & 15u), kMagic, a[8 + 2 * w],
                a[8 + 2 * w + 1]);
    }
  }
};

/* IQ4_NL: 32 values in 18 bytes (d, 16 bytes of 4-bit indices into the 16 values of IQ4_NL: values 0 .. 15 the low
   halves, 16 .. 31 the high halves). Unit p: blocks 8 b + 2 p + r (run r); 2-byte aligned. */
struct GIQ4_NL {
  static constexpr int kValues = 32, kBytes = 18, kSubs = 1;
  static constexpr bool kMin = false;
  static constexpr int kGrid = 0;
  static constexpr bool kMid = false;
  static constexpr bool kPlanar = false;
  struct Lane {
    int p;
    uint32_t t[4];
  };
  struct Raw {
    uint32_t q[2][4];
    uint32_t d[2];
  };
  static __device__ __forceinline__ Lane lane(int p) {
    Lane l{p, {}};
    iq4_table(l.t);
    return l;
  }
  static __device__ __forceinline__ int koff(int b, int r, const Lane &l) { return 256 * b + 64 * l.p + 32 * r; }
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l) {
    Raw raw;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const uint8_t *blk = row + (8 * b + 2 * l.p + r) * kBytes;
      raw.d[r] = __ldg(reinterpret_cast<const uint16_t *>(blk));
      load_words<4>(blk + 2, raw.q[r]);
    }
    return raw;
  }
  static __device__ __forceinline__ void scales(const Raw &raw, const Lane &, float (&s)[2][1], float (&mn)[2][1]) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      s[r][0] = h2f(raw.d[r]);
      mn[r][0] = 0.0f;
    }
  }
  static __device__ __forceinline__ void decode(const Raw &raw, const Lane &l, int r, uint32_t (&a)[16],
                                                const uint32_t *grid) {
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      uint32_t lo[2], hi[2];
      table16_h2(raw.q[r][w], l.t, lo, hi);
      a[2 * w] = lo[0];
      a[2 * w + 1] = lo[1];
      a[8 + 2 * w] = hi[0];
      a[8 + 2 * w + 1] = hi[1];
    }
  }
};

/* MXFP4: 32 values in 17 bytes (an E8M0 scale e, then 4-bit E2M1 codes laid out as IQ4_NL's indices); the table is
   ggml's doubled E2M1 values, the scale 2^(e - 128). Unit p: blocks 8 b + 2 p + r (run r); 1-byte aligned. */
struct GMXFP4 : GIQ4_NL {
  static constexpr int kBytes = 17;
  static __device__ __forceinline__ Lane lane(int p) {
    Lane l{p, {}};
#pragma unroll
    for (int i = 0; i < 4; ++i)
      l.t[i] = __ldg(reinterpret_cast<const uint32_t *>(gguf::kValuesMxfp4) + i) ^ 0x80808080u;
    return l;
  }
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l) {
    Raw raw;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const uint8_t *blk = row + (8 * b + 2 * l.p + r) * kBytes;
      raw.d[r] = __ldg(blk);
      load_words<4>(blk + 1, raw.q[r]);
    }
    return raw;
  }
  static __device__ __forceinline__ void scales(const Raw &raw, const Lane &, float (&s)[2][1], float (&mn)[2][1]) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const uint32_t e = raw.d[r];
      s[r][0] = __uint_as_float(e < 2 ? 0x00200000u << e : (e - 1) << 23);
      mn[r][0] = 0.0f;
    }
  }
};

/* IQ4_XS: 256 values in 136 bytes (d, 2 bytes of the high scale bits, 4 of the low, 128 bytes of 4-bit indices as
   IQ4_NL per sub-block of 32). Unit p: sub-blocks 2 p + r (run r). 8-byte aligned. */
struct GIQ4_XS {
  static constexpr int kValues = 256, kBytes = 136, kSubs = 1;
  static constexpr bool kMin = false;
  static constexpr int kGrid = 0;
  static constexpr bool kMid = false;
  static constexpr bool kPlanar = false;
  struct Lane {
    int p;
    uint32_t t[4];
  };
  struct Raw {
    uint2 hdr;
    uint2 q[4];
  };
  static __device__ __forceinline__ Lane lane(int p) {
    Lane l{p, {}};
    iq4_table(l.t);
    return l;
  }
  static __device__ __forceinline__ int koff(int b, int r, const Lane &l) { return 256 * b + 64 * l.p + 32 * r; }
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l) {
    const uint2 *blk = reinterpret_cast<const uint2 *>(row + b * kBytes);
    Raw raw;
    raw.hdr = __ldg(blk);
#pragma unroll
    for (int i = 0; i < 4; ++i) raw.q[i] = __ldg(blk + 1 + 4 * l.p + i);
    return raw;
  }
  static __device__ __forceinline__ void scales(const Raw &raw, const Lane &l, float (&s)[2][1], float (&mn)[2][1]) {
    const float d = h2f(raw.hdr.x);
    const uint32_t sh = raw.hdr.x >> 16, sl = (raw.hdr.y >> (8 * l.p)) & 0xff;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int ib = 2 * l.p + r;
      const int ls = static_cast<int>(((sl >> (4 * r)) & 15) | (((sh >> (2 * ib)) & 3) << 4));
      s[r][0] = d * static_cast<float>(ls - 32);
      mn[r][0] = 0.0f;
    }
  }
  static __device__ __forceinline__ void decode(const Raw &raw, const Lane &l, int r, uint32_t (&a)[16],
                                                const uint32_t *grid) {
    const uint32_t q[4] = {raw.q[2 * r].x, raw.q[2 * r].y, raw.q[2 * r + 1].x, raw.q[2 * r + 1].y};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      uint32_t lo[2], hi[2];
      table16_h2(q[w], l.t, lo, hi);
      a[2 * w] = lo[0];
      a[2 * w + 1] = lo[1];
      a[8 + 2 * w] = hi[0];
      a[8 + 2 * w + 1] = hi[1];
    }
  }
};

/* IQ2_S: 256 values in 82 bytes (d; 32 grid index bytes, 32 sign bytes; 8 bytes of the 2 high index bits; 8 bytes of
   4-bit scales, one per 16 values). Group l (8 values) of sub-block ib: grid kIq2sGrid[qs[4 ib + l] | high bits],
   signs qs[32 + 4 ib + l]; value = d (2 sc + 1) / 8 * grid * sign. Unit p: sub-blocks 2 p + r. 2-byte aligned.
   decode spreads the 4 2-bit high parts to the 4 bytes of a word (two multiplications of the alternate fields, copies
   without overlap) and joins two index bytes with their high parts in one byte permute. */
struct GIQ2_S {
  static constexpr int kValues = 256, kBytes = 82, kSubs = 2;
  static constexpr bool kMin = false;
  static constexpr int kGrid = 2048;
  static constexpr bool kMid = true;
  static constexpr bool kPlanar = false;
  static __device__ __forceinline__ const uint32_t *grid_src() {
    return reinterpret_cast<const uint32_t *>(gguf::kIq2sGrid);
  }
  struct Lane {
    int p;
  };
  struct Raw {
    uint32_t idx[2], sg[2];
    uint32_t d, qh, sc;
  };
  static __device__ __forceinline__ Lane lane(int p) { return {p}; }
  static __device__ __forceinline__ int koff(int b, int r, const Lane &l) { return 256 * b + 64 * l.p + 32 * r; }
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l) {
    const uint8_t *blk = row + b * kBytes;
    Raw raw;
    load_words<2>(blk + 2 + 8 * l.p, raw.idx);
    load_words<2>(blk + 34 + 8 * l.p, raw.sg);
    raw.d = __ldg(reinterpret_cast<const uint16_t *>(blk));
    raw.qh = __ldg(reinterpret_cast<const uint16_t *>(blk + 66 + 2 * l.p));
    raw.sc = __ldg(reinterpret_cast<const uint16_t *>(blk + 74 + 2 * l.p));
    return raw;
  }
  static __device__ __forceinline__ void scales(const Raw &raw, const Lane &, float (&s)[2][2], float (&mn)[2][2]) {
    const float d = h2f(raw.d) * 0.125f;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const uint32_t sc = (raw.sc >> (8 * r)) & 0xff;
      s[r][0] = d * static_cast<float>(2 * (sc & 15) + 1);
      s[r][1] = d * static_cast<float>(2 * (sc >> 4) + 1);
      mn[r][0] = mn[r][1] = 0.0f;
    }
  }
  static __device__ __forceinline__ void decode(const Raw &raw, const Lane &, int r, uint32_t (&a)[16],
                                                const uint32_t *grid) {
    const uint32_t qh = raw.qh >> (8 * r);
    const uint32_t h = (((qh & 0x33u) * 0x00001001u) & 0x00030003u) | (((qh & 0xccu) * 0x00040040u) & 0x03000300u);
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const uint32_t off = __byte_perm(raw.idx[r], h, (g & 2) ? 0x7362 : 0x5140) << 3;
      const uint2 gv = grid_at<uint2>(grid, (g & 1) ? off >> 16 : off & 0xffff);
      const uint32_t sg = (raw.sg[r] >> (8 * g)) & 0xff;
      grid_h2(gv.x, sg, a[4 * g], a[4 * g + 1]);
      grid_h2_hi(gv.y, sg, a[4 * g + 2], a[4 * g + 3]);
    }
  }
};

/* IQ3_XXS: 256 values in 98 bytes (d; 64 grid index bytes, 4 values each; 8 words: 4 sign indices of 7 bits and a
   4-bit scale per sub-block). value = d (2 sc + 1) / 4 * grid * sign. Unit p: sub-blocks 2 p + r. 2-byte aligned. */
struct GIQ3_XXS {
  static constexpr int kValues = 256, kBytes = 98, kSubs = 1;
  static constexpr bool kMin = false;
  static constexpr int kGrid = 256;
  static constexpr bool kMid = true;
  static constexpr bool kPlanar = false;
  static __device__ __forceinline__ const uint32_t *grid_src() {
    return reinterpret_cast<const uint32_t *>(gguf::kIq3xxsGrid);
  }
  struct Lane {
    int p;
  };
  struct Raw {
    uint32_t q[4], aux[2];
    uint32_t d;
  };
  static __device__ __forceinline__ Lane lane(int p) { return {p}; }
  static __device__ __forceinline__ int koff(int b, int r, const Lane &l) { return 256 * b + 64 * l.p + 32 * r; }
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l) {
    const uint8_t *blk = row + b * kBytes;
    Raw raw;
    load_words<4>(blk + 2 + 16 * l.p, raw.q);
    load_words<2>(blk + 66 + 8 * l.p, raw.aux);
    raw.d = __ldg(reinterpret_cast<const uint16_t *>(blk));
    return raw;
  }
  static __device__ __forceinline__ void scales(const Raw &raw, const Lane &, float (&s)[2][1], float (&mn)[2][1]) {
    const float d = h2f(raw.d) * 0.25f;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      s[r][0] = d * static_cast<float>(2 * (raw.aux[r] >> 28) + 1);
      mn[r][0] = 0.0f;
    }
  }
  static __device__ __forceinline__ void decode(const Raw &raw, const Lane &, int r, uint32_t (&a)[16],
                                                const uint32_t *grid) {
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const uint32_t sg = ksigns((raw.aux[r] >> (7 * g)) & 127);
      const uint32_t word = raw.q[2 * r + (g >> 1)] >> (16 * (g & 1));
      const uint32_t i0 = word & 0xff, i1 = (word >> 8) & 0xff;
      grid_h2(grid[i0], sg, a[4 * g], a[4 * g + 1]);
      grid_h2_hi(grid[i1], sg, a[4 * g + 2], a[4 * g + 3]);
    }
  }
};

/* IQ3_S: 256 values in 110 bytes (d; 64 grid index bytes; 8 bytes of the ninth index bits; 32 sign bytes; 4 bytes of
   4-bit scales, one per sub-block). value = d (2 sc + 1) * grid * sign. Unit p: sub-blocks 2 p + r. 2-byte aligned.
   decode spreads 4 ninth bits to the 4 bytes of a word ((bits * 0x00204081) & 0x01010101: copies 7 bits apart, no
   carries) and joins each index byte with its ninth bit in one byte permute: two 9-bit indices per word. */
struct GIQ3_S {
  static constexpr int kValues = 256, kBytes = 110, kSubs = 1;
  static constexpr bool kMin = false;
  static constexpr int kGrid = 512;
  static constexpr bool kMid = true;
  static constexpr bool kPlanar = false;
  static __device__ __forceinline__ const uint32_t *grid_src() {
    return reinterpret_cast<const uint32_t *>(gguf::kIq3sGrid);
  }
  struct Lane {
    int p;
  };
  struct Raw {
    uint32_t q[4], sg[2];
    uint32_t d, qh, sc;
  };
  static __device__ __forceinline__ Lane lane(int p) { return {p}; }
  static __device__ __forceinline__ int koff(int b, int r, const Lane &l) { return 256 * b + 64 * l.p + 32 * r; }
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l) {
    const uint8_t *blk = row + b * kBytes;
    Raw raw;
    load_words<4>(blk + 2 + 16 * l.p, raw.q);
    load_words<2>(blk + 74 + 8 * l.p, raw.sg);
    raw.d = __ldg(reinterpret_cast<const uint16_t *>(blk));
    raw.qh = __ldg(reinterpret_cast<const uint16_t *>(blk + 66 + 2 * l.p));
    raw.sc = __ldg(blk + 106 + l.p);
    return raw;
  }
  static __device__ __forceinline__ void scales(const Raw &raw, const Lane &, float (&s)[2][1], float (&mn)[2][1]) {
    const float d = h2f(raw.d);
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      s[r][0] = d * static_cast<float>(2 * ((raw.sc >> (4 * r)) & 15) + 1);
      mn[r][0] = 0.0f;
    }
  }
  static __device__ __forceinline__ void decode(const Raw &raw, const Lane &, int r, uint32_t (&a)[16],
                                                const uint32_t *grid) {
    const uint32_t qh = raw.qh >> (8 * r);
    const uint32_t h[2] = {((qh & 15u) * 0x00204081u) & 0x01010101u, (((qh >> 4) & 15u) * 0x00204081u) & 0x01010101u};
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const uint32_t off = __byte_perm(raw.q[2 * r + (g >> 1)], h[g >> 1], (g & 1) ? 0x7362 : 0x5140) << 2;
      const uint32_t sg = (raw.sg[r] >> (8 * g)) & 0xff;
      grid_h2(grid_at<uint32_t>(grid, off & 0xffff), sg, a[4 * g], a[4 * g + 1]);
      grid_h2_hi(grid_at<uint32_t>(grid, off >> 16), sg, a[4 * g + 2], a[4 * g + 3]);
    }
  }
};

/* Q2_K: 256 values in 84 bytes (16 scale bytes, each a 4-bit scale and a 4-bit min of 16 values; 64 bytes of 2-bit q;
   d, dmin). Value 128 n + 32 j + l = d (sc & 15) ((qs[32 n + l] >> 2 j) & 3) - dmin (sc >> 4), sc = scales[8 n + 2 j +
   l / 16]. Unit p: n = p / 2; run r: j = 2 (p & 1) + r. The scale bytes of unit p are bytes 4 p .. 4 p + 3 (run r,
   half h: byte 2 r + h). 4-byte aligned. */
struct GQ2_K {
  static constexpr int kValues = 256, kBytes = 84, kSubs = 2;
  static constexpr bool kMin = true;
  static constexpr int kGrid = 0;
  static constexpr bool kMid = false;
  static constexpr bool kPlanar = false;
  struct Lane {
    int p;
  };
  struct Raw {
    uint32_t q[8];
    uint32_t sc, dm;
  };
  static __device__ __forceinline__ Lane lane(int p) { return {p}; }
  static __device__ __forceinline__ int koff(int b, int r, const Lane &l) { return 256 * b + 64 * l.p + 32 * r; }
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l) {
    const uint32_t *blk = reinterpret_cast<const uint32_t *>(row + b * kBytes);
    Raw raw;
#pragma unroll
    for (int i = 0; i < 8; ++i) raw.q[i] = __ldg(blk + 4 + 8 * (l.p >> 1) + i);
    raw.sc = __ldg(blk + l.p);
    raw.dm = __ldg(blk + 20);
    return raw;
  }
  static __device__ __forceinline__ void scales(const Raw &raw, const Lane &, float (&s)[2][2], float (&mn)[2][2]) {
    const float d = h2f(raw.dm), dm = h2f(raw.dm >> 16);
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint32_t sc = (raw.sc >> (8 * (2 * r + h))) & 0xff;
        s[r][h] = d * ubyte_f(sc & 15);
        mn[r][h] = dm * ubyte_f(sc >> 4);
      }
  }
  static __device__ __forceinline__ void decode(const Raw &raw, const Lane &l, int r, uint32_t (&a)[16],
                                                const uint32_t *grid) {
    const int sh = 2 * (2 * (l.p & 1) + r);
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      a[2 * w] = hsub2_bits(((__byte_perm(raw.q[w], 0, 0x4140) >> sh) & 0x00030003u) | kMagic, kMagic);
      a[2 * w + 1] = hsub2_bits(((__byte_perm(raw.q[w], 0, 0x4342) >> sh) & 0x00030003u) | kMagic, kMagic);
    }
  }
};

/* Q3_K: 256 values in 110 bytes (32 bytes of high bits hmask, 64 bytes of 2-bit q, 12 bytes of 6-bit scales, d).
   Value 128 n + 32 j + l = d (sc - 32) (((qs[32 n + l] >> 2 j) & 3) + 4 ((hmask[l] >> (4 n + j)) & 1) - 4), sc = scale
   8 n + 2 j + l / 16. Unit p: n = p / 2; run r: j = 2 (p & 1) + r. Scale 4 p + i (i = 2 r + h) has its low 4 bits in
   byte 4 (p & 1) + i of the scale bytes (low halves for p < 2, high halves else) and its high 2 bits at bit 2 p of
   byte 8 + i. The values go to FP16 as 1024 + (q + 4 high bit) less 1028. 2-byte aligned. */
struct GQ3_K {
  static constexpr int kValues = 256, kBytes = 110, kSubs = 2;
  static constexpr bool kMin = false;
  static constexpr int kGrid = 0;
  static constexpr bool kMid = false;
  static constexpr bool kPlanar = false;
  struct Lane {
    int p;
  };
  struct Raw {
    uint32_t q[8], hm[8], sl[1], sh[1];
    uint32_t d;
  };
  static __device__ __forceinline__ Lane lane(int p) { return {p}; }
  static __device__ __forceinline__ int koff(int b, int r, const Lane &l) { return 256 * b + 64 * l.p + 32 * r; }
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l) {
    const uint8_t *blk = row + b * kBytes;
    Raw raw;
    load_words<8>(blk + 32 + 32 * (l.p >> 1), raw.q);
    load_words<8>(blk, raw.hm);
    load_words<1>(blk + 96 + 4 * (l.p & 1), raw.sl);
    load_words<1>(blk + 104, raw.sh);
    raw.d = __ldg(reinterpret_cast<const uint16_t *>(blk + 108));
    return raw;
  }
  static __device__ __forceinline__ void scales(const Raw &raw, const Lane &l, float (&s)[2][2], float (&mn)[2][2]) {
    const float d = h2f(raw.d);
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int i = 2 * r + h;
        const uint32_t lo = (raw.sl[0] >> (8 * i + 4 * (l.p >> 1))) & 15;
        const uint32_t hi = (raw.sh[0] >> (8 * i + 2 * l.p)) & 3;
        s[r][h] = d * static_cast<float>(static_cast<int>(lo | (hi << 4)) - 32);
        mn[r][h] = 0.0f;
      }
  }
  static __device__ __forceinline__ void decode(const Raw &raw, const Lane &l, int r, uint32_t (&a)[16],
                                                const uint32_t *grid) {
    const int sh = 2 * (2 * (l.p & 1) + r), hb = 4 * (l.p >> 1) + 2 * (l.p & 1) + r;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const uint32_t q0 = (__byte_perm(raw.q[w], 0, 0x4140) >> sh) & 0x00030003u;
      const uint32_t q1 = (__byte_perm(raw.q[w], 0, 0x4342) >> sh) & 0x00030003u;
      const uint32_t h0 = ((__byte_perm(raw.hm[w], 0, 0x4140) >> hb) & 0x00010001u) << 2;
      const uint32_t h1 = ((__byte_perm(raw.hm[w], 0, 0x4342) >> hb) & 0x00010001u) << 2;
      a[2 * w] = hsub2_bits(q0 | h0 | kMagic, 0x64046404u);
      a[2 * w + 1] = hsub2_bits(q1 | h1 | kMagic, 0x64046404u);
    }
  }
};

/* IQ2_XXS: 256 values in 66 bytes (d; per 32 values two words: 4 grid index bytes, then 4 sign indices of 7 bits and
   a 4-bit scale). value = d (2 sc + 1) / 8 * grid * sign. Unit p: sub-blocks 2 p + r. 2-byte aligned. */
struct GIQ2_XXS {
  static constexpr int kValues = 256, kBytes = 66, kSubs = 1;
  static constexpr bool kMin = false;
  static constexpr int kGrid = 512;
  static constexpr bool kMid = true;
  static constexpr bool kPlanar = false;
  static __device__ __forceinline__ const uint32_t *grid_src() {
    return reinterpret_cast<const uint32_t *>(gguf::kIq2xxsGrid);
  }
  struct Lane {
    int p;
  };
  struct Raw {
    uint32_t q[4];
    uint32_t d;
  };
  static __device__ __forceinline__ Lane lane(int p) { return {p}; }
  static __device__ __forceinline__ int koff(int b, int r, const Lane &l) { return 256 * b + 64 * l.p + 32 * r; }
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l) {
    const uint8_t *blk = row + b * kBytes;
    Raw raw;
    load_words<4>(blk + 2 + 16 * l.p, raw.q);
    raw.d = __ldg(reinterpret_cast<const uint16_t *>(blk));
    return raw;
  }
  static __device__ __forceinline__ void scales(const Raw &raw, const Lane &, float (&s)[2][1], float (&mn)[2][1]) {
    const float d = h2f(raw.d) * 0.125f;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      s[r][0] = d * static_cast<float>(2 * (raw.q[2 * r + 1] >> 28) + 1);
      mn[r][0] = 0.0f;
    }
  }
  static __device__ __forceinline__ void decode(const Raw &raw, const Lane &, int r, uint32_t (&a)[16],
                                                const uint32_t *grid) {
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const uint32_t idx = (raw.q[2 * r] >> (8 * g)) & 0xff;
      const uint2 gv = *reinterpret_cast<const uint2 *>(grid + 2 * idx);
      const uint32_t sg = ksigns((raw.q[2 * r + 1] >> (7 * g)) & 127);
      grid_h2(gv.x, sg, a[4 * g], a[4 * g + 1]);
      grid_h2_hi(gv.y, sg, a[4 * g + 2], a[4 * g + 3]);
    }
  }
};

/* IQ2_XS: 256 values in 74 bytes (d; 32 16-bit entries, each a 9-bit grid index and a 7-bit sign index; 8 bytes of
   4-bit scales, one per 16 values). value = d (2 sc + 1) / 8 * grid * sign. Unit p: sub-blocks 2 p + r. 2-byte
   aligned. */
struct GIQ2_XS {
  static constexpr int kValues = 256, kBytes = 74, kSubs = 2;
  static constexpr bool kMin = false;
  static constexpr int kGrid = 1024;
  static constexpr bool kMid = true;
  static constexpr bool kPlanar = false;
  static __device__ __forceinline__ const uint32_t *grid_src() {
    return reinterpret_cast<const uint32_t *>(gguf::kIq2xsGrid);
  }
  struct Lane {
    int p;
  };
  struct Raw {
    uint32_t q[4];
    uint32_t d, sc;
  };
  static __device__ __forceinline__ Lane lane(int p) { return {p}; }
  static __device__ __forceinline__ int koff(int b, int r, const Lane &l) { return 256 * b + 64 * l.p + 32 * r; }
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l) {
    const uint8_t *blk = row + b * kBytes;
    Raw raw;
    load_words<4>(blk + 2 + 16 * l.p, raw.q);
    raw.d = __ldg(reinterpret_cast<const uint16_t *>(blk));
    raw.sc = __ldg(reinterpret_cast<const uint16_t *>(blk + 66 + 2 * l.p));
    return raw;
  }
  static __device__ __forceinline__ void scales(const Raw &raw, const Lane &, float (&s)[2][2], float (&mn)[2][2]) {
    const float d = h2f(raw.d) * 0.125f;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const uint32_t sc = (raw.sc >> (8 * r)) & 0xff;
      s[r][0] = d * static_cast<float>(2 * (sc & 15) + 1);
      s[r][1] = d * static_cast<float>(2 * (sc >> 4) + 1);
      mn[r][0] = mn[r][1] = 0.0f;
    }
  }
  static __device__ __forceinline__ void decode(const Raw &raw, const Lane &, int r, uint32_t (&a)[16],
                                                const uint32_t *grid) {
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const uint32_t v = (raw.q[2 * r + (g >> 1)] >> (16 * (g & 1))) & 0xffff;
      const uint2 gv = *reinterpret_cast<const uint2 *>(grid + 2 * (v & 511));
      const uint32_t sg = ksigns(v >> 9);
      grid_h2(gv.x, sg, a[4 * g], a[4 * g + 1]);
      grid_h2_hi(gv.y, sg, a[4 * g + 2], a[4 * g + 3]);
    }
  }
};

/* Eight IQ1 grid values (kIq1sGrid entry gw: byte j holds value j + 1 low and value j + 5 high) plus the delta of
   their group as exact FP16 integers 8 v + delta (delta +1 or -1: off = 1024 + 8 - delta, both halves). */
__device__ __forceinline__ void iq1_h2(uint32_t gw, uint32_t off, uint32_t *a) {
  const uint32_t lo = __byte_perm(gw, 0, 0x4140), hi = __byte_perm(gw, 0, 0x4342);
  a[0] = hsub2_bits(((lo & 0x000F000Fu) << 3) | kMagic, off);
  a[1] = hsub2_bits(((hi & 0x000F000Fu) << 3) | kMagic, off);
  a[2] = hsub2_bits(((lo & 0x00F000F0u) >> 1) | kMagic, off);
  a[3] = hsub2_bits(((hi & 0x00F000F0u) >> 1) | kMagic, off);
}

/* IQ1_S: 256 values in 50 bytes (d; 32 grid index bytes; per 32 values a 16-bit word: the 3 high index bits of its 4
   groups, a 3-bit scale and the sign of the delta). value = d (2 sc + 1) (grid + delta), delta = +-1/8, taken as
   d (2 sc + 1) / 8 times the exact integer 8 grid +- 1. Unit p: sub-blocks 2 p + r. 2-byte aligned. decode spreads
   the 4 3-bit high parts to the 4 bytes of a word (two multiplications of the alternate fields, copies without
   overlap) and joins two index bytes with their high parts in one byte permute. */
struct GIQ1_S {
  static constexpr int kValues = 256, kBytes = 50, kSubs = 1;
  static constexpr bool kMin = false;
  static constexpr int kGrid = 2048;
  static constexpr bool kMid = true;
  static constexpr bool kPlanar = false;
  static __device__ __forceinline__ const uint32_t *grid_src() { return gguf::kIq1sGrid; }
  struct Lane {
    int p;
  };
  struct Raw {
    uint32_t q[2], h[1];
    uint32_t d;
  };
  static __device__ __forceinline__ Lane lane(int p) { return {p}; }
  static __device__ __forceinline__ int koff(int b, int r, const Lane &l) { return 256 * b + 64 * l.p + 32 * r; }
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l) {
    const uint8_t *blk = row + b * kBytes;
    Raw raw;
    load_words<2>(blk + 2 + 8 * l.p, raw.q);
    load_words<1>(blk + 34 + 4 * l.p, raw.h);
    raw.d = __ldg(reinterpret_cast<const uint16_t *>(blk));
    return raw;
  }
  static __device__ __forceinline__ void scales(const Raw &raw, const Lane &, float (&s)[2][1], float (&mn)[2][1]) {
    const float d = h2f(raw.d) * 0.125f;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      s[r][0] = d * static_cast<float>(2 * ((raw.h[0] >> (16 * r + 12)) & 7) + 1);
      mn[r][0] = 0.0f;
    }
  }
  static __device__ __forceinline__ void decode(const Raw &raw, const Lane &, int r, uint32_t (&a)[16],
                                                const uint32_t *grid) {
    const uint32_t qh = raw.h[0] >> (16 * r);
    const uint32_t off = (qh & 0x8000) ? 0x64096409u : 0x64076407u;
    const uint32_t h = (((qh & 0x1c7u) * 0x00000401u) & 0x00070007u) | (((qh & 0xe38u) * 0x00008020u) & 0x07000700u);
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const uint32_t at = __byte_perm(raw.q[r], h, (g & 2) ? 0x7362 : 0x5140) << 2;
      iq1_h2(grid_at<uint32_t>(grid, (g & 1) ? at >> 16 : at & 0xffff), off, a + 4 * g);
    }
  }
};

/* IQ1_M: 256 values in 56 bytes (32 grid index bytes; 16 bytes, per group of 8 values 3 high index bits and the sign
   of its delta; 8 bytes of 3-bit scales, one per 16 values, whose top 4 bits of each 16-bit word make d). value =
   d (2 sc + 1) (grid + delta), taken as d (2 sc + 1) / 8 times 8 grid +- 1. Unit p: sub-blocks 2 p + r. 8-byte
   aligned. decode moves the 4 3-bit high parts to the 4 bytes of a word (a byte permute, a shift and two masks) and
   joins two index bytes with their high parts in one byte permute. */
struct GIQ1_M {
  static constexpr int kValues = 256, kBytes = 56, kSubs = 2;
  static constexpr bool kMin = false;
  static constexpr int kGrid = 2048;
  static constexpr bool kMid = true;
  static constexpr bool kPlanar = false;
  static __device__ __forceinline__ const uint32_t *grid_src() { return gguf::kIq1sGrid; }
  struct Lane {
    int p;
  };
  struct Raw {
    uint2 q, sc;
    uint32_t qh;
  };
  static __device__ __forceinline__ Lane lane(int p) { return {p}; }
  static __device__ __forceinline__ int koff(int b, int r, const Lane &l) { return 256 * b + 64 * l.p + 32 * r; }
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l) {
    const uint8_t *blk = row + b * kBytes;
    Raw raw;
    raw.q = __ldg(reinterpret_cast<const uint2 *>(blk + 8 * l.p));
    raw.qh = __ldg(reinterpret_cast<const uint32_t *>(blk + 32 + 4 * l.p));
    raw.sc = __ldg(reinterpret_cast<const uint2 *>(blk + 48));
    return raw;
  }
  static __device__ __forceinline__ void scales(const Raw &raw, const Lane &l, float (&s)[2][2], float (&mn)[2][2]) {
    const uint32_t packed = (raw.sc.x >> 12 & 0x000fu) | (raw.sc.x >> 24 & 0x00f0u) | (raw.sc.y >> 4 & 0x0f00u) |
                            (raw.sc.y >> 16 & 0xf000u);
    const float d = h2f(packed) * 0.125f;
    const uint32_t word = ((l.p < 2 ? raw.sc.x : raw.sc.y) >> (16 * (l.p & 1))) & 0xffff;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const uint32_t sc = word >> (6 * r);
      s[r][0] = d * static_cast<float>(2 * (sc & 7) + 1);
      s[r][1] = d * static_cast<float>(2 * ((sc >> 3) & 7) + 1);
      mn[r][0] = mn[r][1] = 0.0f;
    }
  }
  static __device__ __forceinline__ void decode(const Raw &raw, const Lane &, int r, uint32_t (&a)[16],
                                                const uint32_t *grid) {
    const uint32_t qs = r ? raw.q.y : raw.q.x, qh2 = raw.qh >> (16 * r);
    const uint32_t hp = __byte_perm(qh2, 0, 0x4140);
    const uint32_t h = (hp & 0x00070007u) | ((hp << 4) & 0x07000700u);
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const uint32_t at = __byte_perm(qs, h, (g & 2) ? 0x7362 : 0x5140) << 2;
      const uint32_t off = (qh2 & (0x8u << (4 * g))) ? 0x64096409u : 0x64076407u;
      iq1_h2(grid_at<uint32_t>(grid, (g & 1) ? at >> 16 : at & 0xffff), off, a + 4 * g);
    }
  }
};

/* Q2_0: 64 values in 18 bytes (d, 16 bytes of 2-bit q; value v at byte v / 4, bits 2 (v % 4); value = d (q - 1)).
   Unit p: block 4 b + p; run r = its values 32 r .. 32 r + 31. 2-byte aligned. */
struct GQ2_0 {
  static constexpr int kValues = 64, kBytes = 18, kSubs = 1;
  static constexpr bool kMin = false;
  static constexpr int kGrid = 0;
  static constexpr bool kMid = false;
  static constexpr bool kPlanar = false;
  struct Lane {
    int p;
  };
  struct Raw {
    uint32_t q[4];
    uint32_t d;
  };
  static __device__ __forceinline__ Lane lane(int p) { return {p}; }
  static __device__ __forceinline__ int koff(int b, int r, const Lane &l) { return 256 * b + 64 * l.p + 32 * r; }
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l) {
    const uint8_t *blk = row + (4 * b + l.p) * kBytes;
    Raw raw;
    raw.d = __ldg(reinterpret_cast<const uint16_t *>(blk));
    load_words<4>(blk + 2, raw.q);
    return raw;
  }
  static __device__ __forceinline__ void scales(const Raw &raw, const Lane &, float (&s)[2][1], float (&mn)[2][1]) {
    s[0][0] = s[1][0] = h2f(raw.d);
    mn[0][0] = mn[1][0] = 0.0f;
  }
  static __device__ __forceinline__ void decode(const Raw &raw, const Lane &, int r, uint32_t (&a)[16],
                                                const uint32_t *grid) {
    const uint32_t bias = 0x64016401u;
#pragma unroll
    for (int w = 0; w < 2; ++w)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t v = __byte_perm(raw.q[2 * r + w], 0, 0x4440 + i) * 0x4001u;
        a[8 * w + 2 * i] = hsub2_bits((v & 0x00030003u) | kMagic, bias);
        a[8 * w + 2 * i + 1] = hsub2_bits(((v >> 4) & 0x00030003u) | kMagic, bias);
      }
  }
};


/*
 * Q8_0P, IQ4_NLP, Q2_0P: Q8_0, IQ4_NL and Q2_0 rows repacked at load (seventy.ops.kernels.gguf_planar): the bodies of
 * the row's blocks (the bytes after d) first, then the d of each block, the row padded to 16 bytes. Same values; a
 * unit's bodies come in 16-byte loads. Decoded as the original type.
 */
template <class B, int kBody>
struct GPlanarHeadD {
  static constexpr int kValues = B::kValues, kBytes = B::kBytes, kSubs = B::kSubs;
  static constexpr bool kMin = false;
  static constexpr int kGrid = 0;
  static constexpr bool kMid = B::kMid;
  static constexpr bool kPlanar = true;
  using Lane = typename B::Lane;
  using Raw = typename B::Raw;
  static __host__ __device__ __forceinline__ int64_t row_bytes(int k) {
    return (static_cast<int64_t>(k / kValues) * (kBody + 2) + 15) / 16 * 16;
  }
  static __device__ __forceinline__ Lane lane(int p) { return B::lane(p); }
  static __device__ __forceinline__ int koff(int b, int r, const Lane &l) { return B::koff(b, r, l); }
  static __device__ __forceinline__ const uint16_t *dptr(const uint8_t *row, int k, int bi) {
    return reinterpret_cast<const uint16_t *>(row + static_cast<int64_t>(k / kValues) * kBody) + bi;
  }
  static __device__ __forceinline__ void scales(const Raw &raw, const Lane &l, float (&s)[2][kSubs],
                                                float (&mn)[2][kSubs]) {
    B::scales(raw, l, s, mn);
  }
  static __device__ __forceinline__ void decode(const Raw &raw, const Lane &l, int r, uint32_t (&a)[16],
                                                const uint32_t *grid) {
    B::decode(raw, l, r, a, grid);
  }
};

struct GQ8_0P : GPlanarHeadD<GQ8_0, 32> {
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l, int k) {
    Raw raw;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int bi = 8 * b + 2 * l.p + r;
      const uint4 *body = reinterpret_cast<const uint4 *>(row + bi * 32);
      const uint4 q0 = __ldg(body), q1 = __ldg(body + 1);
      const uint32_t w[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
      for (int i = 0; i < 8; ++i) raw.q[r][i] = w[i];
      raw.d[r] = __ldg(dptr(row, k, bi));
    }
    return raw;
  }
};

struct GIQ4_NLP : GPlanarHeadD<GIQ4_NL, 16> {
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l, int k) {
    Raw raw;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int bi = 8 * b + 2 * l.p + r;
      const uint4 q = __ldg(reinterpret_cast<const uint4 *>(row + bi * 16));
      raw.q[r][0] = q.x;
      raw.q[r][1] = q.y;
      raw.q[r][2] = q.z;
      raw.q[r][3] = q.w;
      raw.d[r] = __ldg(dptr(row, k, bi));
    }
    return raw;
  }
};

struct GQ2_0P : GPlanarHeadD<GQ2_0, 16> {
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l, int k) {
    Raw raw;
    const int bi = 4 * b + l.p;
    const uint4 q = __ldg(reinterpret_cast<const uint4 *>(row + bi * 16));
    raw.q[0] = q.x;
    raw.q[1] = q.y;
    raw.q[2] = q.z;
    raw.q[3] = q.w;
    raw.d = __ldg(dptr(row, k, bi));
    return raw;
  }
};

/*
 * IQ2_XXST, IQ2_XST, IQ2_ST, IQ3_XXST, IQ3_ST, IQ1_ST, IQ1_MT, IQ4_XST: i-quant matrices of n rows (a multiple of 32)
 * in tiles of 8 rows (gguf_tile_k, seventy.ops.kernels.GGUF_IQ_PLANES): per tile and 256-value step one record of the
 * 8 rows' blocks (8 * kBytes bytes, a multiple of 16), in planes. A lane plane holds the bytes of unit p of row i for
 * each lane (p, i) of gguf_gemv_body, in lane order (lane 4 p + (i & 3) + 16 (i >> 2)), so that a warp reads its 8
 * rows in one load per plane; a row plane holds a field of each of the 8 rows. The same bytes as the GGUF rows: these
 * traits fill the Raw of their GGUF type, which decodes them. The row pointer of the general kernels carries row i of
 * its tile in its low 3 bits (the records start at multiples of 16 bytes).
 */
__device__ __forceinline__ int t8_lane(int p, int i) { return (i & 3) + 4 * p + 16 * (i >> 2); }

template <int kRec>
struct GT8 {
  static constexpr bool kPlanar = true;
  static __host__ __device__ __forceinline__ int64_t row_bytes(int k) {
    return static_cast<int64_t>(k / 256) * kRec / 8;
  }
  static __device__ __forceinline__ const uint8_t *row(const uint8_t *w, int r, int k) {
    return w + static_cast<int64_t>(r >> 3) * (k / 256) * kRec + (r & 7);
  }
  /* The record of step b of the row's tile, and the row's place i in the tile. */
  static __device__ __forceinline__ const uint8_t *record(const uint8_t *row, int b, int &i) {
    i = static_cast<int>(reinterpret_cast<uintptr_t>(row) & 7);
    return row - i + static_cast<int64_t>(b) * kRec;
  }
  template <class T>
  static __device__ __forceinline__ T at(const uint8_t *rec, int off) {
    return __ldg(reinterpret_cast<const T *>(rec + off));
  }
};

/* IQ2_XXST: 528-byte records: qs of unit p (16 bytes) per lane, then d per row. */
struct GIQ2_XXST : GIQ2_XXS, GT8<528> {
  using GT8<528>::kPlanar;
  using GT8<528>::row_bytes;
  using GT8<528>::row;
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l, int k) {
    int i;
    const uint8_t *r = record(row, b, i);
    const uint4 q = at<uint4>(r, 16 * t8_lane(l.p, i));
    Raw raw;
    raw.q[0] = q.x;
    raw.q[1] = q.y;
    raw.q[2] = q.z;
    raw.q[3] = q.w;
    raw.d = at<uint16_t>(r, 512 + 2 * i);
    return raw;
  }
};

/* IQ2_XST: 592-byte records: qs of unit p (16 bytes) per lane, its 2 scale bytes per lane, then d per row. */
struct GIQ2_XST : GIQ2_XS, GT8<592> {
  using GT8<592>::kPlanar;
  using GT8<592>::row_bytes;
  using GT8<592>::row;
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l, int k) {
    int i;
    const uint8_t *r = record(row, b, i);
    const int ln = t8_lane(l.p, i);
    const uint4 q = at<uint4>(r, 16 * ln);
    Raw raw;
    raw.q[0] = q.x;
    raw.q[1] = q.y;
    raw.q[2] = q.z;
    raw.q[3] = q.w;
    raw.sc = at<uint16_t>(r, 512 + 2 * ln);
    raw.d = at<uint16_t>(r, 576 + 2 * i);
    return raw;
  }
};

/* IQ2_ST: 656-byte records: the 8 grid index bytes and 8 sign bytes of unit p per lane, its 2 bytes of high index
   bits and 2 scale bytes per lane, then d per row. */
struct GIQ2_ST : GIQ2_S, GT8<656> {
  using GT8<656>::kPlanar;
  using GT8<656>::row_bytes;
  using GT8<656>::row;
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l, int k) {
    int i;
    const uint8_t *r = record(row, b, i);
    const int ln = t8_lane(l.p, i);
    const uint4 q = at<uint4>(r, 16 * ln);
    const uint32_t h = at<uint32_t>(r, 512 + 4 * ln);
    Raw raw;
    raw.idx[0] = q.x;
    raw.idx[1] = q.y;
    raw.sg[0] = q.z;
    raw.sg[1] = q.w;
    raw.qh = h & 0xffffu;
    raw.sc = h >> 16;
    raw.d = at<uint16_t>(r, 640 + 2 * i);
    return raw;
  }
};

/* IQ3_XXST: 784-byte records: qs of unit p (16 bytes) per lane, its 2 sign and scale words per lane, then d per row. */
struct GIQ3_XXST : GIQ3_XXS, GT8<784> {
  using GT8<784>::kPlanar;
  using GT8<784>::row_bytes;
  using GT8<784>::row;
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l, int k) {
    int i;
    const uint8_t *r = record(row, b, i);
    const int ln = t8_lane(l.p, i);
    const uint4 q = at<uint4>(r, 16 * ln);
    const uint2 a = at<uint2>(r, 512 + 8 * ln);
    Raw raw;
    raw.q[0] = q.x;
    raw.q[1] = q.y;
    raw.q[2] = q.z;
    raw.q[3] = q.w;
    raw.aux[0] = a.x;
    raw.aux[1] = a.y;
    raw.d = at<uint16_t>(r, 768 + 2 * i);
    return raw;
  }
};

/* IQ3_ST: 880-byte records: qs of unit p (16 bytes) per lane, its 8 sign bytes per lane, its 2 bytes of ninth index
   bits per lane, its scale byte per lane, then d per row. */
struct GIQ3_ST : GIQ3_S, GT8<880> {
  using GT8<880>::kPlanar;
  using GT8<880>::row_bytes;
  using GT8<880>::row;
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l, int k) {
    int i;
    const uint8_t *r = record(row, b, i);
    const int ln = t8_lane(l.p, i);
    const uint4 q = at<uint4>(r, 16 * ln);
    const uint2 g = at<uint2>(r, 512 + 8 * ln);
    Raw raw;
    raw.q[0] = q.x;
    raw.q[1] = q.y;
    raw.q[2] = q.z;
    raw.q[3] = q.w;
    raw.sg[0] = g.x;
    raw.sg[1] = g.y;
    raw.qh = at<uint16_t>(r, 768 + 2 * ln);
    raw.sc = at<uint8_t>(r, 832 + ln);
    raw.d = at<uint16_t>(r, 864 + 2 * i);
    return raw;
  }
};

/* IQ1_ST: 400-byte records: the 8 grid index bytes of unit p per lane, its high-bit word per lane, then d per row. */
struct GIQ1_ST : GIQ1_S, GT8<400> {
  using GT8<400>::kPlanar;
  using GT8<400>::row_bytes;
  using GT8<400>::row;
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l, int k) {
    int i;
    const uint8_t *r = record(row, b, i);
    const int ln = t8_lane(l.p, i);
    const uint2 q = at<uint2>(r, 8 * ln);
    Raw raw;
    raw.q[0] = q.x;
    raw.q[1] = q.y;
    raw.h[0] = at<uint32_t>(r, 256 + 4 * ln);
    raw.d = at<uint16_t>(r, 384 + 2 * i);
    return raw;
  }
};

/* IQ1_MT: 448-byte records: the 8 grid index bytes of unit p per lane, its 4 bytes of high bits per lane, then the 8
   scale bytes (with d) per row. */
struct GIQ1_MT : GIQ1_M, GT8<448> {
  using GT8<448>::kPlanar;
  using GT8<448>::row_bytes;
  using GT8<448>::row;
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l, int k) {
    int i;
    const uint8_t *r = record(row, b, i);
    const int ln = t8_lane(l.p, i);
    Raw raw;
    raw.q = at<uint2>(r, 8 * ln);
    raw.qh = at<uint32_t>(r, 256 + 4 * ln);
    raw.sc = at<uint2>(r, 384 + 8 * i);
    return raw;
  }
};

/* IQ4_XST: 1088-byte records: the first and the second 16 bytes of the 32 index bytes of unit p per lane, then the
   8 header bytes (d and the scales) per row. */
struct GIQ4_XST : GIQ4_XS, GT8<1088> {
  using GT8<1088>::kPlanar;
  using GT8<1088>::row_bytes;
  using GT8<1088>::row;
  static __device__ __forceinline__ Raw load(const uint8_t *row, int b, const Lane &l, int k) {
    int i;
    const uint8_t *r = record(row, b, i);
    const int ln = t8_lane(l.p, i);
    const uint4 a = at<uint4>(r, 16 * ln), c = at<uint4>(r, 512 + 16 * ln);
    Raw raw;
    raw.q[0] = make_uint2(a.x, a.y);
    raw.q[1] = make_uint2(a.z, a.w);
    raw.q[2] = make_uint2(c.x, c.y);
    raw.q[3] = make_uint2(c.z, c.w);
    raw.hdr = at<uint2>(r, 1024 + 8 * i);
    return raw;
  }
};

template <class F>
__host__ __device__ __forceinline__ int64_t format_row_bytes(int k) {
  if constexpr (F::kPlanar) {
    return F::row_bytes(k);
  } else {
    return static_cast<int64_t>(k / F::kValues) * F::kBytes;
  }
}

template <class F, class = void>
struct is_tiled : std::false_type {};
template <class F>
struct is_tiled<F, std::void_t<decltype(&F::row)>> : std::true_type {};

/* Row r of a matrix of rows of k values at w. */
template <class F>
__device__ __forceinline__ const uint8_t *format_row(const uint8_t *w, int r, int k) {
  if constexpr (is_tiled<F>::value) {
    return F::row(w, r, k);
  } else {
    return w + static_cast<int64_t>(r) * format_row_bytes<F>(k);
  }
}

template <class F>
__device__ __forceinline__ typename F::Raw format_load(const uint8_t *row, int b, const typename F::Lane &l, int k) {
  if constexpr (F::kPlanar) {
    return F::load(row, b, l, k);
  } else {
    return F::load(row, b, l);
  }
}

__device__ __forceinline__ void mma_zero(float (&c)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  const float z = 0.0f;
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%12,%12,%12,%12,%12,%12,%12,%12};\n"
      : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3]), "=f"(c[4]), "=f"(c[5]), "=f"(c[6]), "=f"(c[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1), "f"(z));
}


/*
 * Copies an IQ codebook of n words (a multiple of 4, 16-byte aligned) to shared memory with all of a thread's 16-byte
 * loads issued before its stores (THREADS threads).
 */
template <int THREADS, int N>
__device__ __forceinline__ void stage_grid(uint32_t *dst, const uint32_t *src, int tid) {
  constexpr int kV = N / 4, kPer = (kV + THREADS - 1) / THREADS;
  uint4 v[kPer];
#pragma unroll
  for (int i = 0; i < kPer; ++i)
    if (tid + THREADS * i < kV) v[i] = __ldg(reinterpret_cast<const uint4 *>(src) + tid + THREADS * i);
#pragma unroll
  for (int i = 0; i < kPer; ++i)
    if (tid + THREADS * i < kV) reinterpret_cast<uint4 *>(dst)[tid + THREADS * i] = v[i];
}

template <int Q>
__device__ __forceinline__ void mma_run(float (&c)[8], const uint32_t *a, const uint32_t *b) {
  mma_zero(c, a[0], a[1], b[0], b[1]);
#pragma unroll
  for (int q = 1; q < Q; ++q) mma_m8n8k4(c, a[2 * q], a[2 * q + 1], b[2 * q], b[2 * q + 1]);
}

/* The body of gguf_gemv_kernel and gguf_gemv_short_kernel. */
template <class F, int NT, int R, bool kStage, bool kTail, int W, bool kPre, int G = 1, int kDual = 0>
__device__ __forceinline__ void gguf_gemv_body(
    void *out, int out_ld, const half *x, int row_div, int k, int n, int cols, const uint8_t *const *wptrs,
    const uint8_t *wbase, int64_t w_stride, const int32_t *order, const int32_t *slot_expert,
    const int32_t *slot_start, const int32_t *slot_count, const int32_t *num_slots, const float *pair_weight,
    int compact, const uint8_t *const *wptrs2, const uint8_t *wbase2) {
  constexpr int S = F::kSubs, kQ = 8 / S;
  __shared__ float part[G][W > 1 ? W - 1 : 1][8][R * NT * 8];
  const int live = order != nullptr ? *num_slots : 1;
  if (blockIdx.y >= live) return;
  const int lane = threadIdx.x & 31, warp = (threadIdx.x >> 5) % W, gi = (threadIdx.x >> 5) / W;
  const int p = (lane >> 2) & 3, i = (lane & 3) + 4 * (lane >> 4);
  const int ra = (i & 1) + 4 * (i >> 2);
  const int src0 = (ra & 3) + 4 * p + 16 * (ra >> 2), src1 = ((ra + 2) & 3) + 4 * p + 16 * ((ra + 2) >> 2);
  __shared__ __align__(16) uint32_t grid_s[F::kGrid > 0 ? F::kGrid : 1];
  if constexpr (F::kGrid > 0) {
    const uint32_t *src = F::grid_src();
    stage_grid<W * G * 32, (F::kGrid > 0 ? F::kGrid : 4)>(grid_s, src, threadIdx.x);
    __syncthreads();
  }
  const typename F::Lane L = F::lane(p);
  extern __shared__ uint4 staged[];
  for (int slot = blockIdx.y; slot < live; slot += gridDim.y) {
  int e = 0, start = 0, m = cols;
  if (order != nullptr) {
    e = slot_expert[slot];
    start = slot_start[slot];
    m = min(slot_count[slot], 8 * NT);
  }
  const half *xr[NT];
  if (kStage) {
    const int words = k / 8;
    for (int c = threadIdx.x >> 5; c < m; c += W * G) {
      const int xrow = order == nullptr ? c : (compact & 1) ? start + c : order[start + c] / row_div;
      const uint4 *src = reinterpret_cast<const uint4 *>(x + static_cast<int64_t>(xrow) * k);
      for (int v = lane; v < words; v += 32) staged[c * (words + 1) + v] = __ldg(src + v);
    }
    __syncthreads();
#pragma unroll
    for (int t = 0; t < NT; ++t) xr[t] = reinterpret_cast<const half *>(staged) + ((8 * t + i) % m) * (k + 8);
  } else {
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int c = (8 * t + i) % m;
      const int xrow = order == nullptr ? c : (compact & 1) ? start + c : order[start + c] / row_div;
      xr[t] = x + static_cast<int64_t>(xrow) * k;
    }
  }
  const int steps = (k + 255) / 256;
  const uint8_t *w = order == nullptr      ? wbase
                     : wptrs != nullptr ? wptrs[e]
                                        : wbase + static_cast<int64_t>(e) * w_stride;
  const int row0 = (blockIdx.x * G + gi) * 8 * (kDual ? 1 : R);
  const uint8_t *rows[R];
  if constexpr (kDual) {
    const uint8_t *w2 = order == nullptr      ? wbase2
                        : wptrs2 != nullptr ? wptrs2[e]
                                            : wbase2 + static_cast<int64_t>(e) * w_stride;
    rows[0] = format_row<F>(w, min(row0 + i, n - 1), k);
    rows[R - 1] = format_row<F>(w2, min(row0 + i, n - 1), k);
  } else {
#pragma unroll
    for (int g = 0; g < R; ++g) rows[g] = format_row<F>(w, min(row0 + 8 * g + i, n - 1), k);
  }
  float tot[R][NT][8];
#pragma unroll
  for (int g = 0; g < R; ++g)
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
      for (int j = 0; j < 8; ++j) tot[g][t][j] = 0.0f;
  typename F::Raw ahead[R];
  if (kPre && warp < steps) {
    const int b = !kTail || 256 * warp + 64 * p < k ? warp : 0;
#pragma unroll
    for (int g = 0; g < R; ++g) ahead[g] = format_load<F>(rows[g], b, L, k);
  }
  for (int bs = warp; bs < steps; bs += W) {
    const bool ok = !kTail || 256 * bs + 64 * p < k;
    const int b = ok ? bs : 0;
    const typename F::Lane LL = kTail && !ok ? F::lane(0) : L;
    typename F::Raw raw[R];
    if (kPre) {
#pragma unroll
      for (int g = 0; g < R; ++g) raw[g] = ahead[g];
      if (bs + W < steps) {
        const int bn = !kTail || 256 * (bs + W) + 64 * p < k ? bs + W : 0;
#pragma unroll
        for (int g = 0; g < R; ++g) ahead[g] = format_load<F>(rows[g], bn, L, k);
      }
    } else {
#pragma unroll
      for (int g = 0; g < R; ++g) raw[g] = format_load<F>(rows[g], b, LL, k);
    }
    float s[R][2][S], mn[R][2][S];
#pragma unroll
    for (int g = 0; g < R; ++g) {
      F::scales(raw[g], LL, s[g], mn[g]);
      if (kTail && !ok) {
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
          for (int h = 0; h < S; ++h) s[g][r][h] = mn[g][r][h] = 0.0f;
      }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      uint32_t bx[NT][16];
#pragma unroll
      for (int t = 0; t < NT; ++t) {
        const uint4 *xp = reinterpret_cast<const uint4 *>(xr[t] + F::koff(b, r, LL));
#pragma unroll
        for (int v = 0; v < 4; ++v) {
          const uint4 q = kStage ? xp[v] : __ldg(xp + v);
          bx[t][4 * v] = q.x;
          bx[t][4 * v + 1] = q.y;
          bx[t][4 * v + 2] = q.z;
          bx[t][4 * v + 3] = q.w;
        }
      }
      float s0[R][S], s1[R][S], m0[R][S], m1[R][S];
#pragma unroll
      for (int g = 0; g < R; ++g)
#pragma unroll
        for (int h = 0; h < S; ++h) {
          s0[g][h] = __shfl_sync(0xffffffffu, s[g][r][h], src0);
          s1[g][h] = __shfl_sync(0xffffffffu, s[g][r][h], src1);
          if (F::kMin) {
            m0[g][h] = __shfl_sync(0xffffffffu, mn[g][r][h], src0);
            m1[g][h] = __shfl_sync(0xffffffffu, mn[g][r][h], src1);
          }
        }
      float sx[NT][S][8];
      if (F::kMin) {
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
          for (int h = 0; h < S; ++h) {
            mma_zero(sx[t][h], kOnes, kOnes, bx[t][2 * kQ * h], bx[t][2 * kQ * h + 1]);
#pragma unroll
            for (int q = 1; q < kQ; ++q)
              mma_m8n8k4(sx[t][h], kOnes, kOnes, bx[t][2 * kQ * h + 2 * q], bx[t][2 * kQ * h + 2 * q + 1]);
          }
      }
#pragma unroll
      for (int g = 0; g < R; ++g) {
        uint32_t a[16];
        F::decode(raw[g], LL, r, a, grid_s);
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
          for (int h = 0; h < S; ++h) {
            float c[8];
            mma_run<kQ>(c, a + 2 * kQ * h, bx[t] + 2 * kQ * h);
            if (F::kMin) {
#pragma unroll
              for (int j = 0; j < 8; ++j)
                tot[g][t][j] = fmaf(-((j & 2) ? m1[g][h] : m0[g][h]), sx[t][h][j],
                                    fmaf((j & 2) ? s1[g][h] : s0[g][h], c[j], tot[g][t][j]));
            } else {
#pragma unroll
              for (int j = 0; j < 8; ++j) tot[g][t][j] = fmaf((j & 2) ? s1[g][h] : s0[g][h], c[j], tot[g][t][j]);
            }
          }
      }
    }
  }
#pragma unroll
  for (int g = 0; g < R; ++g)
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        tot[g][t][j] += __shfl_xor_sync(0xffffffffu, tot[g][t][j], 4);
        tot[g][t][j] += __shfl_xor_sync(0xffffffffu, tot[g][t][j], 8);
      }
  if (W > 1 && warp > 0 && p == 0) {
#pragma unroll
    for (int g = 0; g < R; ++g)
#pragma unroll
      for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int j = 0; j < 8; ++j) part[gi][warp - 1][i][(g * NT + t) * 8 + j] = tot[g][t][j];
  }
  if (W > 1) __syncthreads();
  if (kDual && warp == 0 && p == 0) {
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float gv = tot[0][t][j], uv = tot[R - 1][t][j];
        for (int q = 0; q < W - 1; ++q) {
          gv += part[gi][q][i][(0 * NT + t) * 8 + j];
          uv += part[gi][q][i][((R - 1) * NT + t) * 8 + j];
        }
        const int wr = row0 + ra + 2 * ((j >> 1) & 1);
        const int c = 8 * t + (j & 1) + 2 * ((i >> 1) & 1) + 4 * (j >> 2);
        if (wr >= n || c >= m) continue;
        const int pr = order == nullptr ? c : order[start + c];
        const int64_t orow = order == nullptr ? c : (compact & 2) ? start + c : pr;
        float g16 = __half2float(__float2half_rn(gv)), u16 = __half2float(__float2half_rn(uv));
        if constexpr (kDual == 2) lora_gate_up(g16, u16, pair_weight + orow * 2 * n, wr, n);
        static_cast<half *>(out)[orow * out_ld + wr] = __float2half_rn(g16 / (1.0f + expf(-g16)) * u16);
      }
  }
  if (!kDual && warp == 0 && p == 0) {
#pragma unroll
  for (int g = 0; g < R; ++g)
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float v = tot[g][t][j];
#pragma unroll
        for (int q = 0; q < W - 1; ++q) v += part[gi][q][i][(g * NT + t) * 8 + j];
        const int wr = row0 + 8 * g + ra + 2 * ((j >> 1) & 1);
        const int c = 8 * t + (j & 1) + 2 * ((i >> 1) & 1) + 4 * (j >> 2);
        if (wr >= n || c >= m) continue;
        const int pr = order == nullptr ? c : order[start + c];
        const int64_t orow = order == nullptr ? c : (compact & 2) ? start + c : pr;
        if (pair_weight != nullptr)
          static_cast<float *>(out)[orow * n + wr] = v * pair_weight[pr];
        else if (compact & 4)
          static_cast<float *>(out)[orow * out_ld + wr] = v;
        else
          static_cast<half *>(out)[orow * out_ld + wr] = __float2half_rn(v);
      }
  }
  __syncthreads();
  }
}

template <class F, int NT, int R, bool kStage, bool kTail, int W, bool kPre, int G = 1, int kDual = 0>
__global__ void __launch_bounds__(W * G * 32) gguf_gemv_kernel(
    void *out, int out_ld, const half *x, int row_div, int k, int n, int cols, const uint8_t *const *wptrs,
    const uint8_t *wbase, int64_t w_stride, const int32_t *order, const int32_t *slot_expert,
    const int32_t *slot_start, const int32_t *slot_count, const int32_t *num_slots, const float *pair_weight,
    int compact, const uint8_t *const *wptrs2 = nullptr, const uint8_t *wbase2 = nullptr) {
  gguf_gemv_body<F, NT, R, kStage, kTail, W, kPre, G, kDual>(out, out_ld, x, row_div, k, n, cols, wptrs, wbase,
      w_stride, order, slot_expert, slot_start, slot_count, num_slots, pair_weight, compact, wptrs2, wbase2);
}

/* Short rows of 32-value blocks with a partial last step (the expert down of k 640), at most 8 activation rows:
   gguf_gemv_kernel<F, 1, 1, false, true, 1, true, 4> held to 128 registers (16 warps per SM), so the prefetch of
   the next step does not cost occupancy. */
template <class F>
__global__ void __launch_bounds__(128, 4) gguf_gemv_short_kernel(
    void *out, int out_ld, const half *x, int row_div, int k, int n, int cols, const uint8_t *const *wptrs,
    const uint8_t *wbase, int64_t w_stride, const int32_t *order, const int32_t *slot_expert,
    const int32_t *slot_start, const int32_t *slot_count, const int32_t *num_slots, const float *pair_weight,
    int compact, const uint8_t *const *wptrs2 = nullptr, const uint8_t *wbase2 = nullptr) {
  gguf_gemv_body<F, 1, 1, false, true, 1, true, 4>(out, out_ld, x, row_div, k, n, cols, wptrs, wbase, w_stride,
      order, slot_expert, slot_start, slot_count, num_slots, pair_weight, compact, wptrs2, wbase2);
}


/* Pitch in 16-byte units of a row of staged activations of ch steps (gguf_iq_kernel): per step 4 units of 9 (8 used),
   and the pitch 2 mod 8, so that the 8 lanes of a quarter warp (2 units of 4 rows) read 8 different bank groups. */
__host__ __device__ __forceinline__ int iq_pitch(int ch) { return 36 * ch + ((2 - 4 * ch) % 8 + 8) % 8; }

/* How gguf_iq_kernel reads the activation rows of a slot: kXDirect, each step reads its rows from global memory
   before it loads the next weight step; kXChunks, staged in shared memory in chunks of W steps (double buffered, the
   next chunk loading while the current one computes); kXWhole, all steps staged at once. */
enum IqX { kXDirect = 0, kXChunks = 1, kXWhole = 2 };

/*
 * gguf_iq_kernel: gguf_gemv_body<F, 1, 1, false, false, W, false, G> with a plan (slots of up to 8 pairs), the same
 * products and sums bit for bit, for the i-quant decode steps; with kDual the fused gate, up and SwiGLU of
 * gguf_gemv_body<F, 1, 2, .., W, .., kDual> (rows of wbase / wptrs and wbase2 / wptrs2). Each warp loads its next
 * weight step while it computes the current one; the loads stay in their own branch, so the compiler does not move
 * them to their use. A global load completes after the loads issued before it, so the products must not wait for a
 * global load issued after that prefetch: the activations come from shared memory (X kXChunks, kXWhole) or are read
 * before the prefetch (kXDirect). The x row of each staged row is lane c's of each warp; kEarly: the first weight step
 * of a slot loads at the end of the previous slot (before the staging; the first slot's before the slot loop), else
 * after the staging (with kEarly the fused gate and up of IQ3_S do not spill in the step loop: a spill store of a
 * loaded word waits for its load). MINB blocks per SM bound the registers (__launch_bounds__).
 */
template <class F, int W, int G, int MINB, int X, bool kEarly, int kDual>
__global__ void __launch_bounds__(W * G * 32, MINB) gguf_iq_kernel(
    void *out, int out_ld, const half *x, int row_div, int k, int n, const uint8_t *const *wptrs,
    const uint8_t *wbase, const uint8_t *const *wptrs2, const uint8_t *wbase2, int64_t w_stride,
    const int32_t *order, const int32_t *slot_expert, const int32_t *slot_start, const int32_t *slot_count,
    const int32_t *num_slots, const float *pair_weight, int compact, int ch) {
  constexpr int S = F::kSubs, kQ = 8 / S, kThreads = W * G * 32, D = kDual ? 2 : 1;
  constexpr bool kStaged = X != kXDirect;
  constexpr int kPer = X == kXChunks ? (8 * W * 32 + kThreads - 1) / kThreads : 1;
  struct Raws {
    typename F::Raw v[D];
  };
  __shared__ float part[G][W > 1 ? W - 1 : 1][8][8 * D];
  __shared__ __align__(16) uint32_t grid_s[F::kGrid > 0 ? F::kGrid : 1];
  extern __shared__ uint4 iq_xs[];
  const int live = *num_slots;
  if (blockIdx.y >= live) return;
  const int tid = threadIdx.x, lane = tid & 31, warp = (tid >> 5) % W, gi = (tid >> 5) / W;
  const int p = (lane >> 2) & 3, i = (lane & 3) + 4 * (lane >> 4);
  const int ra = (i & 1) + 4 * (i >> 2);
  const int src0 = (ra & 3) + 4 * p + 16 * (ra >> 2), src1 = ((ra + 2) & 3) + 4 * p + 16 * ((ra + 2) >> 2);
  if constexpr (F::kGrid > 0) {
    stage_grid<kThreads, (F::kGrid > 0 ? F::kGrid : 4)>(grid_s, F::grid_src(), tid);
    if constexpr (!kStaged) __syncthreads();
  }
  const typename F::Lane L = F::lane(p);
  const int steps = k / 256, nsw = steps / W, pitch = iq_pitch(ch), buf = 8 * pitch, cw = ch * 32;
  const int row0 = (blockIdx.x * G + gi) * 8;
  const uint4 *xg = reinterpret_cast<const uint4 *>(x);
  const uint8_t *row[D];
  auto rows_of = [&](int slot) {
    const int e = slot_expert[slot];
    row[0] = format_row<F>(wptrs != nullptr ? wptrs[e] : wbase + static_cast<int64_t>(e) * w_stride,
                           min(row0 + i, n - 1), k);
    if constexpr (kDual)
      row[D - 1] = format_row<F>(wptrs2 != nullptr ? wptrs2[e] : wbase2 + static_cast<int64_t>(e) * w_stride,
                                 min(row0 + i, n - 1), k);
  };
  Raws raw0, raw1;
  auto load = [&](int b, Raws &raw) {
#pragma unroll
    for (int d = 0; d < D; ++d) raw.v[d] = format_load<F>(row[d], b, L, k);
  };
  if constexpr (kEarly) {
    rows_of(blockIdx.y);
    load(warp, raw0);
  }
  for (int slot = blockIdx.y; slot < live; slot += gridDim.y) {
    const int start = slot_start[slot], m = min(slot_count[slot], 8);
    if constexpr (!kEarly) rows_of(slot);
    const int xl = lane < m ? ((compact & 1) ? start + lane : order[start + lane] / row_div) : 0;
    const int units = m * cw;
    if constexpr (kStaged) {
      for (int q0 = tid - lane; q0 < units; q0 += kThreads) {
        const int q = q0 + lane;
        const int xrow = __shfl_sync(0xffffffffu, xl, min(q / cw, 7));
        if (q < units) {
          const int cr = q / cw, j = q % cw;
          iq_xs[cr * pitch + (j >> 5) * 36 + ((j & 31) >> 3) * 9 + (j & 7)] =
              __ldg(xg + static_cast<int64_t>(xrow) * (k / 8) + j);
        }
      }
    }
    int xoff[kPer];
    bool xok[kPer];
    if constexpr (X == kXChunks) {
#pragma unroll
      for (int l = 0; l < kPer; ++l) {
        const int q = tid + l * kThreads;
        xok[l] = q < units;
        const int xrow = __shfl_sync(0xffffffffu, xl, min(q / cw, 7));
        xoff[l] = (xok[l] ? xrow : 0) * (k / 8) + q % cw;
      }
    }
    const uint4 *xd = xg;
    if constexpr (!kStaged) xd += static_cast<int64_t>(__shfl_sync(0xffffffffu, xl, i % m)) * (k / 8) + 8 * p;
    if constexpr (!kEarly) load(warp, raw0);
    if constexpr (kStaged) __syncthreads();
    float tot[D][8];
#pragma unroll
    for (int d = 0; d < D; ++d)
#pragma unroll
      for (int j = 0; j < 8; ++j) tot[d][j] = 0.0f;
    const int xrow_s = (i % m) * pitch + p * 9;
    uint4 xr[kPer];
    auto step = [&](const Raws &raw, Raws &next, int js) {
      const int b = js * W + warp, c = X == kXChunks ? js : 0;
      const bool more = js + 1 < nsw;
      uint32_t bxd[kStaged ? 1 : 2][16];
      if constexpr (!kStaged) {
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
          for (int v = 0; v < 4; ++v) {
            const uint4 q = __ldg(xd + 32 * b + 4 * r + v);
            bxd[r][4 * v] = q.x;
            bxd[r][4 * v + 1] = q.y;
            bxd[r][4 * v + 2] = q.z;
            bxd[r][4 * v + 3] = q.w;
          }
      }
      if (more) {
        if constexpr (X == kXChunks) {
#pragma unroll
          for (int l = 0; l < kPer; ++l)
            if (xok[l]) xr[l] = __ldg(xg + xoff[l] + (c + 1) * cw);
        }
        load(b + W, next);
      }
      float s[D][2][S], mn[D][2][S];
#pragma unroll
      for (int d = 0; d < D; ++d) F::scales(raw.v[d], L, s[d], mn[d]);
      const uint4 *xb = iq_xs + (c & 1) * buf + xrow_s + (X == kXWhole ? b : warp) * 36;
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        uint32_t bxs[16];
        if constexpr (kStaged) {
#pragma unroll
          for (int v = 0; v < 4; ++v) {
            const uint4 q = xb[4 * r + v];
            bxs[4 * v] = q.x;
            bxs[4 * v + 1] = q.y;
            bxs[4 * v + 2] = q.z;
            bxs[4 * v + 3] = q.w;
          }
        }
        const uint32_t *bx = kStaged ? bxs : bxd[kStaged ? 0 : r];
#pragma unroll
        for (int d = 0; d < D; ++d) {
          float s0[S], s1[S];
#pragma unroll
          for (int h = 0; h < S; ++h) {
            s0[h] = __shfl_sync(0xffffffffu, s[d][r][h], src0);
            s1[h] = __shfl_sync(0xffffffffu, s[d][r][h], src1);
          }
          uint32_t a[16];
          F::decode(raw.v[d], L, r, a, grid_s);
#pragma unroll
          for (int h = 0; h < S; ++h) {
            float c8[8];
            mma_run<kQ>(c8, a + 2 * kQ * h, bx + 2 * kQ * h);
#pragma unroll
            for (int j = 0; j < 8; ++j) tot[d][j] = fmaf((j & 2) ? s1[h] : s0[h], c8[j], tot[d][j]);
          }
        }
      }
      if constexpr (X == kXChunks) {
        if (more) {
#pragma unroll
          for (int l = 0; l < kPer; ++l) {
            const int q = tid + l * kThreads, cr = q / cw, j = q % cw;
            if (xok[l])
              iq_xs[((c + 1) & 1) * buf + cr * pitch + (j >> 5) * 36 + ((j & 31) >> 3) * 9 + (j & 7)] = xr[l];
          }
          __syncthreads();
        }
      }
    };
    for (int js = 0; js < nsw; js += 2) {
      step(raw0, raw1, js);
      if (js + 1 < nsw) step(raw1, raw0, js + 1);
    }
#pragma unroll
    for (int d = 0; d < D; ++d)
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        tot[d][j] += __shfl_xor_sync(0xffffffffu, tot[d][j], 4);
        tot[d][j] += __shfl_xor_sync(0xffffffffu, tot[d][j], 8);
      }
    if (W > 1 && warp > 0 && p == 0) {
#pragma unroll
      for (int d = 0; d < D; ++d)
#pragma unroll
        for (int j = 0; j < 8; ++j) part[gi][warp - 1][i][8 * d + j] = tot[d][j];
    }
    if (W > 1) __syncthreads();
    if (warp == 0 && p == 0) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float v[D];
#pragma unroll
        for (int d = 0; d < D; ++d) {
          v[d] = tot[d][j];
#pragma unroll
          for (int q = 0; q < W - 1; ++q) v[d] += part[gi][q][i][8 * d + j];
        }
        const int wr = row0 + ra + 2 * ((j >> 1) & 1);
        const int c = (j & 1) + 2 * ((i >> 1) & 1) + 4 * (j >> 2);
        if (wr >= n || c >= m) continue;
        const int pr = order[start + c];
        const int64_t orow = (compact & 2) ? start + c : pr;
        if constexpr (kDual) {
          float g16 = __half2float(__float2half_rn(v[0])), u16 = __half2float(__float2half_rn(v[D - 1]));
          if constexpr (kDual == 2) lora_gate_up(g16, u16, pair_weight + orow * 2 * n, wr, n);
          static_cast<half *>(out)[orow * out_ld + wr] = __float2half_rn(g16 / (1.0f + expf(-g16)) * u16);
        } else if (pair_weight != nullptr) {
          static_cast<float *>(out)[orow * n + wr] = v[0] * pair_weight[pr];
        } else if (compact & 4) {
          static_cast<float *>(out)[orow * out_ld + wr] = v[0];
        } else {
          static_cast<half *>(out)[orow * out_ld + wr] = __float2half_rn(v[0]);
        }
      }
    }
    if (kStaged || W > 1) __syncthreads();
    if constexpr (kEarly) {
      if (slot + gridDim.y < live) {
        rows_of(slot + gridDim.y);
        load(warp, raw0);
      }
    }
  }
}

/*
 * gguf_moe_gemm_kernel (prefill): the plan's slots of up to 64 pairs (moe_plan_large) times their expert's rows. A
 * block of 4 warps takes 128 weight rows and one slot, k in units of 64 values. Each thread decodes its own row's unit
 * to exact FP16 integers (8 rows per quad pair, as gguf_gemv_kernel), the slot's activations of the unit wait in shared
 * memory (two buffers: the next unit's loads are in flight during the products), and each run of 32 (or 16) values
 * goes through mma.m8n8k4 with FP32 sums and the FP32 scale epilogue of gguf_gemv_kernel (for min formats less the
 * min times the run's activation sum). The output tile goes out through shared memory in coalesced rows.
 */
constexpr int kGemmBlocks = 2;
constexpr int kGemmWarps = 4, kGemmRows = 32 * kGemmWarps, kGemmPairs = 64, kGemmLd = 72, kGemmCld = kGemmRows + 1;
constexpr int kGemmXBytes = 2 * kGemmPairs * kGemmLd * 2, kGemmCBytes = kGemmPairs / 2 * kGemmCld * 4;
constexpr int kGemmSmem = kGemmXBytes > kGemmCBytes ? kGemmXBytes : kGemmCBytes;

template <class F>
__global__ void __launch_bounds__(32 * kGemmWarps, kGemmBlocks) gguf_moe_gemm_kernel(
    void *out, int out_ld, const half *x, int row_div, int k, int n, const uint8_t *const *wptrs,
    const uint8_t *wbase, int64_t w_stride, const int32_t *order, const int32_t *slot_expert,
    const int32_t *slot_start, const int32_t *slot_count, const int32_t *num_slots, const float *pair_weight,
    int compact) {
  constexpr int S = F::kSubs, kQ = 8 / S;
  __shared__ __align__(16) uint8_t smem[kGemmSmem];
  __shared__ __align__(16) uint32_t grid_s[F::kGrid > 0 ? F::kGrid : 1];
  __shared__ float sxs[2][kGemmPairs][2 * S];
  __shared__ int64_t xrow_s[kGemmPairs], orow_s[kGemmPairs];
  __shared__ float pw_s[kGemmPairs];
  half(*xs)[kGemmPairs][kGemmLd] = reinterpret_cast<half(*)[kGemmPairs][kGemmLd]>(smem);
  const int slot = blockIdx.y;
  if (slot >= *num_slots) return;
  const int e = slot_expert[slot], start = slot_start[slot];
  const int m = min(slot_count[slot], kGemmPairs);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int p = (lane >> 2) & 3, i = (lane & 3) + 4 * (lane >> 4);
  const int ra = (i & 1) + 4 * (i >> 2);
  const int src0 = (ra & 3) + 4 * p + 16 * (ra >> 2), src1 = ((ra + 2) & 3) + 4 * p + 16 * ((ra + 2) >> 2);
  if constexpr (F::kGrid > 0) {
    const uint32_t *src = F::grid_src();
    stage_grid<32 * kGemmWarps, (F::kGrid > 0 ? F::kGrid : 4)>(grid_s, src, tid);
  }
  if (tid < kGemmPairs) {
    const int c = min(tid, m - 1);
    const int pr = order[start + c];
    xrow_s[tid] = static_cast<int64_t>((compact & 1) ? start + c : pr / row_div) * k;
    orow_s[tid] = (compact & 2) ? start + c : pr;
    pw_s[tid] = pair_weight != nullptr ? pair_weight[pr] : 1.0f;
  }
  __syncthreads();
  const uint8_t *w = wptrs != nullptr ? wptrs[e] : wbase + static_cast<int64_t>(e) * w_stride;
  const int row0 = blockIdx.x * kGemmRows;
  const uint8_t *rowp = format_row<F>(w, min(row0 + 32 * warp + 8 * p + i, n - 1), k);
  const int units = k / 64;
  const int xc = tid >> 3, xr = (tid >> 2) & 1, xo = 8 * (tid & 3);
  uint4 xn[4];
  auto xload = [&](int u) {
    const int kb = F::koff(u >> 2, xr, F::lane(u & 3)) + xo;
#pragma unroll
    for (int v = 0; v < 4; ++v) xn[v] = __ldg(reinterpret_cast<const uint4 *>(x + xrow_s[xc + 16 * v] + kb));
  };
  auto xstore = [&](int buf) {
#pragma unroll
    for (int v = 0; v < 4; ++v) {
      *reinterpret_cast<uint4 *>(&xs[buf][xc + 16 * v][32 * xr + xo]) = xn[v];
      if constexpr (F::kMin) {
        const uint32_t wv[4] = {xn[v].x, xn[v].y, xn[v].z, xn[v].w};
        float sum = 0.0f;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float2 f = __half22float2(*reinterpret_cast<const __half2 *>(&wv[q]));
          sum += f.x + f.y;
        }
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        if (S == 1) sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        if ((tid & (S == 1 ? 3 : 1)) == 0) sxs[buf][xc + 16 * v][S * xr + (S == 1 ? 0 : (tid >> 1) & 1)] = sum;
      }
    }
  };
  float acc[8][8];
#pragma unroll
  for (int cg = 0; cg < 8; ++cg)
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[cg][j] = 0.0f;
  xload(0);
  xstore(0);
  typename F::Raw raw = format_load<F>(rowp, 0, F::lane(0), k);
  __syncthreads();
  for (int u = 0; u < units; ++u) {
    const int buf = u & 1;
    const typename F::Lane L = F::lane(u & 3);
    const bool more = u + 1 < units;
    typename F::Raw nraw = raw;
    if (more) {
      xload(u + 1);
      nraw = format_load<F>(rowp, (u + 1) >> 2, F::lane((u + 1) & 3), k);
    }
    float s[2][S], mn[2][S];
    F::scales(raw, L, s, mn);
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      uint32_t a[16];
      F::decode(raw, L, r, a, grid_s);
      float s0[S], s1[S], m0[S], m1[S];
#pragma unroll
      for (int h = 0; h < S; ++h) {
        s0[h] = __shfl_sync(0xffffffffu, s[r][h], src0);
        s1[h] = __shfl_sync(0xffffffffu, s[r][h], src1);
        if constexpr (F::kMin) {
          m0[h] = __shfl_sync(0xffffffffu, mn[r][h], src0);
          m1[h] = __shfl_sync(0xffffffffu, mn[r][h], src1);
        }
      }
#pragma unroll
      for (int g4 = 0; g4 < 2; ++g4) {
        if (32 * g4 >= m) break;
#pragma unroll
        for (int h = 0; h < S; ++h) {
          float c[4][8];
#pragma unroll
          for (int qq = 0; qq < kQ / 2; ++qq) {
            uint4 bq[4];
#pragma unroll
            for (int t = 0; t < 4; ++t)
              bq[t] = *reinterpret_cast<const uint4 *>(&xs[buf][32 * g4 + 8 * t + i][32 * r + (32 / S) * h + 8 * qq]);
#pragma unroll
            for (int q2 = 0; q2 < 2; ++q2) {
              const uint32_t a0 = a[2 * kQ * h + 4 * qq + 2 * q2], a1 = a[2 * kQ * h + 4 * qq + 2 * q2 + 1];
#pragma unroll
              for (int t = 0; t < 4; ++t) {
                const uint32_t b0 = q2 ? bq[t].z : bq[t].x, b1 = q2 ? bq[t].w : bq[t].y;
                if (qq == 0 && q2 == 0)
                  mma_zero(c[t], a0, a1, b0, b1);
                else
                  mma_m8n8k4(c[t], a0, a1, b0, b1);
              }
            }
          }
#pragma unroll
          for (int t = 0; t < 4; ++t)
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              const int cg = 4 * g4 + t;
              const float sc = (j & 2) ? s1[h] : s0[h];
              if constexpr (F::kMin) {
                const float sx = sxs[buf][8 * cg + (j & 1) + (lane & 2) + (j & 4)][S * r + h];
                acc[cg][j] = fmaf(-((j & 2) ? m1[h] : m0[h]), sx, fmaf(sc, c[t][j], acc[cg][j]));
              } else {
                acc[cg][j] = fmaf(sc, c[t][j], acc[cg][j]);
              }
            }
        }
      }
    }
    if (more) {
      xstore(buf ^ 1);
      raw = nraw;
    }
    __syncthreads();
  }
  float *cs = reinterpret_cast<float *>(smem);
#pragma unroll
  for (int hp = 0; hp < 2; ++hp) {
    if (32 * hp >= m) break;
#pragma unroll
    for (int t = 0; t < 4; ++t)
#pragma unroll
      for (int j = 0; j < 8; ++j)
        cs[(8 * t + (j & 1) + (lane & 2) + (j & 4)) * kGemmCld + 32 * warp + 8 * p + ra + (j & 2)] =
            acc[4 * hp + t][j];
    __syncthreads();
    const int mh = min(m - 32 * hp, 32);
    for (int idx = tid; idx < kGemmRows * mh; idx += 32 * kGemmWarps) {
      const int cl = idx / kGemmRows, r = idx % kGemmRows, c = 32 * hp + cl;
      const int wr = row0 + r;
      if (wr >= n) continue;
      const float v = cs[cl * kGemmCld + r];
      const int64_t orow = orow_s[c];
      if (pair_weight != nullptr)
        static_cast<float *>(out)[orow * n + wr] = v * pw_s[c];
      else if (compact & 4)
        static_cast<float *>(out)[orow * out_ld + wr] = v;
      else
        static_cast<half *>(out)[orow * out_ld + wr] = __float2half_rn(v);
    }
    __syncthreads();
  }
}


/*
 * Q8_0T (gguf_tile in seventy/ops/kernels.py): dense Q8_0 weights in tiles of 32 rows. The k values of a tile are cut
 * into steps of 64 values (two Q8_0 blocks) of 2176 bytes: first the int8 values in 4 groups of 32 lanes x 16 bytes
 * (group v: values 16 v .. 16 v + 15 of the step for the lane's row), then 4 bytes per lane (the d of the two
 * blocks). Lane l holds row 8 qp + i of the tile, qp = (l >> 2) & 3, i = (l & 3) + 4 (l >> 4): the row of A that the
 * lane holds in the m8n8k4 product of quad pair qp. A warp loads 512 contiguous bytes at a time, and its 4 quad pairs
 * use the same activations (the same k).
 *
 * gguf_q8t_kernel and gguf_q8t_staged_kernel: out[c][j] = W[j] . x[c] for up to 32 activation rows. A block of
 * kQ8tWarps warps takes kQ8tWarps / splits tiles; a warp takes one tile and the steps split, split + splits, ...
 * (splits follows n and k only, q8t_splits). For each block of 32 values the 8 products of a quad pair add in FP32
 * (mma.m8n8k4, exact products), and the block's d scales the sum in FP32 (first block of the step first). The
 * splits of a tile add in shared memory in order (split 0 first). The sums of an activation row do not depend on the
 * other rows, their number or the kernel (the staged kernel only reads x from shared memory).
 */
constexpr int kQ8tStep = 2176;
constexpr int kQ8tWarps = 8;
constexpr int kQ8tTarget = 2048;
constexpr int kQ8tStagedMax = 96 * 1024;

/* Splits of a tile's steps for n rows of k values: the least power of 2 (at most kQ8tWarps and the steps) that gives
   kQ8tTarget warps. */
int q8t_splits(int n, int k) {
  const int tiles = n / 32, steps = k / 64;
  int s = 1;
  while (s < kQ8tWarps && 2 * s <= steps && tiles * s < kQ8tTarget) s *= 2;
  return s;
}

/* The lane's values and the d of its row of step st of tile tl. */
__device__ __forceinline__ void q8t_load(const uint8_t *w, int steps, int tl, int st, int lane, uint4 (&q)[4],
                                         uint32_t &d) {
  const uint8_t *p = w + (static_cast<int64_t>(tl) * steps + st) * kQ8tStep;
#pragma unroll
  for (int v = 0; v < 4; ++v) q[v] = __ldcg(reinterpret_cast<const uint4 *>(p) + lane + 32 * v);
  d = __ldcg(reinterpret_cast<const uint32_t *>(p + 2048) + lane);
}

/* The lane's values of a step as exact FP16 pairs, A of the 8 products of each block. */
__device__ __forceinline__ void q8t_decode(const uint4 (&q)[4], uint32_t (&a)[2][16]) {
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const uint32_t wv[8] = {q[2 * r].x, q[2 * r].y, q[2 * r].z, q[2 * r].w,
                            q[2 * r + 1].x, q[2 * r + 1].y, q[2 * r + 1].z, q[2 * r + 1].w};
#pragma unroll
    for (int u = 0; u < 8; ++u) i8x4_h2(wv[u], a[r][2 * u], a[r][2 * u + 1]);
  }
}

/* tot += the two blocks of a step: the 8 products of each block (two independent chains, side by side) times the d
   of rows ra (e0) and ra + 2 (e1), block 0 first. b: B of the two blocks. */
__device__ __forceinline__ void q8t_mma(float (&tot)[8], const uint32_t (&a)[2][16], const uint32_t (&b)[2][16],
                                        uint32_t e0, uint32_t e1) {
  float c[2][8];
  mma_zero(c[0], a[0][0], a[0][1], b[0][0], b[0][1]);
  mma_zero(c[1], a[1][0], a[1][1], b[1][0], b[1][1]);
#pragma unroll
  for (int u = 1; u < 8; ++u) {
    mma_m8n8k4(c[0], a[0][2 * u], a[0][2 * u + 1], b[0][2 * u], b[0][2 * u + 1]);
    mma_m8n8k4(c[1], a[1][2 * u], a[1][2 * u + 1], b[1][2 * u], b[1][2 * u + 1]);
  }
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const float s0 = h2f(e0 >> (16 * r)), s1 = h2f(e1 >> (16 * r));
#pragma unroll
    for (int j = 0; j < 8; ++j) tot[j] = fmaf((j & 2) ? s1 : s0, c[r][j], tot[j]);
  }
}

/* Element j of lane ln's sums in n-tile t of tile otile: out[c][row]. */
__device__ __forceinline__ void q8t_put(void *out, int out_ld, int fp32, int tiles, int cols, int otile, int ln, int j,
                                        int t, float v) {
  const int oq = (ln >> 2) & 3, oi = (ln & 3) + 4 * (ln >> 4);
  const int row = 32 * otile + 8 * oq + (oi & 1) + 4 * (oi >> 2) + 2 * ((j >> 1) & 1);
  const int c = 8 * t + (j & 1) + 2 * ((oi >> 1) & 1) + 4 * (j >> 2);
  if (otile >= tiles || c >= cols) return;
  if (fp32)
    static_cast<float *>(out)[static_cast<int64_t>(c) * out_ld + row] = v;
  else
    static_cast<half *>(out)[static_cast<int64_t>(c) * out_ld + row] = __float2half_rn(v);
}

/* The sums of the block's tiles (first tile tile0) for n-tile t: with one split each warp writes its own, else the
   splits add in part (kQ8tWarps x 256 floats) in order. Every thread of the block calls it. */
__device__ __forceinline__ void q8t_finish(void *out, int out_ld, int fp32, int tiles, int cols, int tile0,
                                           int splits, int t, const float (&tot)[8], float *part) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (splits == 1) {
#pragma unroll
    for (int j = 0; j < 8; ++j) q8t_put(out, out_ld, fp32, tiles, cols, tile0 + warp, lane, j, t, tot[j]);
    return;
  }
  float *mine = part + warp * 256;
#pragma unroll
  for (int j = 0; j < 8; ++j) mine[32 * j + lane] = tot[j];
  __syncthreads();
  for (int o = threadIdx.x; o < kQ8tWarps / splits * 256; o += 32 * kQ8tWarps) {
    const float *pp = part + (o >> 8) * splits * 256 + (o & 255);
    float v = pp[0];
    for (int sp = 1; sp < splits; ++sp) v += pp[256 * sp];
    q8t_put(out, out_ld, fp32, tiles, cols, tile0 + (o >> 8), o & 31, (o >> 5) & 7, t, v);
  }
  __syncthreads();
}

/* tot[t] += the two blocks of a step for RG groups of activation rows, one block at a time: decode block r, then its
   8 products and the add of its d for each group. Per group the same chains and the same order of adds as q8t_mma
   (block 0 first), with half of the decoded values live. */
template <int RG>
__device__ __forceinline__ void q8t_half_steps(float (&tot)[RG][8], const uint4 (&q)[4], const half *x,
                                               const int (&xo)[RG], int s, uint32_t e0, uint32_t e1) {
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    uint32_t a[16];
    const uint32_t wv[8] = {q[2 * r].x, q[2 * r].y, q[2 * r].z, q[2 * r].w,
                            q[2 * r + 1].x, q[2 * r + 1].y, q[2 * r + 1].z, q[2 * r + 1].w};
#pragma unroll
    for (int u = 0; u < 8; ++u) i8x4_h2(wv[u], a[2 * u], a[2 * u + 1]);
    const float s0 = h2f(e0 >> (16 * r)), s1 = h2f(e1 >> (16 * r));
#pragma unroll
    for (int t = 0; t < RG; ++t) {
      uint32_t b[16];
      const uint4 *xp = reinterpret_cast<const uint4 *>(x + (xo[t] + 64 * s + 32 * r));
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const uint4 v = __ldg(xp + u);
        b[4 * u] = v.x;
        b[4 * u + 1] = v.y;
        b[4 * u + 2] = v.z;
        b[4 * u + 3] = v.w;
      }
      float c[8];
      mma_zero(c, a[0], a[1], b[0], b[1]);
#pragma unroll
      for (int u = 1; u < 8; ++u) mma_m8n8k4(c, a[2 * u], a[2 * u + 1], b[2 * u], b[2 * u + 1]);
#pragma unroll
      for (int j = 0; j < 8; ++j) tot[t][j] = fmaf((j & 2) ? s1 : s0, c[j], tot[t][j]);
    }
  }
}

/* Up to 8 NT activation rows, read from global memory (L1 cached). Dynamic shared memory: kQ8tWarps x 256 floats
   when splits > 1. */
template <int NT>
__global__ void __launch_bounds__(32 * kQ8tWarps) gguf_q8t_kernel(void *out, int out_ld, const half *x, int k, int n,
                                                                    int cols, const uint8_t *w, int splits,
                                                                    int fp32) {
  extern __shared__ float q8t_part[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, per_block = kQ8tWarps / splits;
  const int split = warp % splits, tiles = n / 32, steps = k / 64;
  const int tile = blockIdx.x * per_block + warp / splits;
  const int qp = (lane >> 2) & 3, i = (lane & 3) + 4 * (lane >> 4);
  const int ra = (i & 1) + 4 * (i >> 2);
  const int src0 = (ra & 3) + 4 * qp + 16 * (ra >> 2), src1 = ((ra + 2) & 3) + 4 * qp + 16 * ((ra + 2) >> 2);
  float tot[NT][8];
#pragma unroll
  for (int t = 0; t < NT; ++t)
#pragma unroll
    for (int j = 0; j < 8; ++j) tot[t][j] = 0.0f;
  if (tile < tiles) {
    const half *xr[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) xr[t] = x + static_cast<int64_t>((8 * t + i) % cols) * k;
    const uint8_t *tw = w + static_cast<int64_t>(tile) * steps * kQ8tStep;
    const uint4 *qs = reinterpret_cast<const uint4 *>(tw) + lane;
    const uint32_t *ds = reinterpret_cast<const uint32_t *>(tw + 2048) + lane;
    uint4 q[4];
    uint32_t d;
#pragma unroll
    for (int v = 0; v < 4; ++v) q[v] = __ldcg(qs + split * (kQ8tStep / 16) + 32 * v);
    d = __ldcg(ds + split * (kQ8tStep / 4));
    for (int s = split; s < steps; s += splits) {
      uint4 nq[4];
      uint32_t nd = 0;
      if (s + splits < steps) {
#pragma unroll
        for (int v = 0; v < 4; ++v) nq[v] = __ldcg(qs + (s + splits) * (kQ8tStep / 16) + 32 * v);
        nd = __ldcg(ds + (s + splits) * (kQ8tStep / 4));
      }
      const uint32_t e0 = __shfl_sync(0xffffffffu, d, src0), e1 = __shfl_sync(0xffffffffu, d, src1);
#pragma unroll
      for (int t = 0; t < NT; ++t) {
        uint32_t b[2][16], a[2][16];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const uint4 *xp = reinterpret_cast<const uint4 *>(xr[t] + 64 * s + 32 * r);
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            const uint4 v = __ldg(xp + u);
            b[r][4 * u] = v.x;
            b[r][4 * u + 1] = v.y;
            b[r][4 * u + 2] = v.z;
            b[r][4 * u + 3] = v.w;
          }
        }
        q8t_decode(q, a);
        q8t_mma(tot[t], a, b, e0, e1);
      }
#pragma unroll
      for (int v = 0; v < 4; ++v) q[v] = nq[v];
      d = nd;
    }
  }
#pragma unroll
  for (int t = 0; t < NT; ++t)
    q8t_finish(out, out_ld, fp32, tiles, cols, blockIdx.x * per_block, splits, t, tot[t], q8t_part);
}

/* gguf_q8t_kernel with half steps (q8t_half_steps: the same chains and sums, so the same bits) and persistent blocks:
   block b takes the tile groups b, b + gridDim.x, ... (the grid is the resident blocks at most), and the last step of
   a group loads the first step of the next. q8t_narrow picks it for weights of few tiles. */
template <int NT>
__global__ void __launch_bounds__(32 * kQ8tWarps, 1) gguf_q8t_w_kernel(void *out, int out_ld, const half *x, int k,
                                                                         int n, int cols, const uint8_t *w, int splits,
                                                                         int fp32) {
  extern __shared__ float q8t_part[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, per_block = kQ8tWarps / splits;
  const int split = warp % splits, tb = warp / splits, tiles = n / 32, steps = k / 64;
  const int groups = (tiles + per_block - 1) / per_block;
  const int qp = (lane >> 2) & 3, i = (lane & 3) + 4 * (lane >> 4);
  const int ra = (i & 1) + 4 * (i >> 2);
  const int src0 = (ra & 3) + 4 * qp + 16 * (ra >> 2), src1 = ((ra + 2) & 3) + 4 * qp + 16 * ((ra + 2) >> 2);
  int xo[NT];
#pragma unroll
  for (int t = 0; t < NT; ++t) xo[t] = ((8 * t + i) % cols) * k;
  int g = blockIdx.x;
  uint4 q[4];
  uint32_t d = 0;
  {
    const int tile = g * per_block + tb;
    if (tile < tiles) {
      const uint8_t *p = w + (static_cast<int64_t>(tile) * steps + split) * kQ8tStep;
#pragma unroll
      for (int v = 0; v < 4; ++v) q[v] = __ldcg(reinterpret_cast<const uint4 *>(p) + lane + 32 * v);
      d = __ldcg(reinterpret_cast<const uint32_t *>(p + 2048) + lane);
    }
  }
  for (; g < groups; g += gridDim.x) {
    const int tile = g * per_block + tb;
    float tot[NT][8];
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
      for (int j = 0; j < 8; ++j) tot[t][j] = 0.0f;
    if (tile < tiles) {
      for (int s = split; s < steps; s += splits) {
        const bool more = s + splits < steps;
        const int next = more ? tile : tile + static_cast<int>(gridDim.x) * per_block;
        uint4 nq[4];
        uint32_t nd = 0;
        if (next < tiles) {
          const uint8_t *p = w + (static_cast<int64_t>(next) * steps + (more ? s + splits : split)) * kQ8tStep;
#pragma unroll
          for (int v = 0; v < 4; ++v) nq[v] = __ldcg(reinterpret_cast<const uint4 *>(p) + lane + 32 * v);
          nd = __ldcg(reinterpret_cast<const uint32_t *>(p + 2048) + lane);
        }
        const uint32_t e0 = __shfl_sync(0xffffffffu, d, src0), e1 = __shfl_sync(0xffffffffu, d, src1);
        q8t_half_steps<NT>(tot, q, x, xo, s, e0, e1);
#pragma unroll
        for (int v = 0; v < 4; ++v) q[v] = nq[v];
        d = nd;
      }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
      q8t_finish(out, out_ld, fp32, tiles, cols, g * per_block, splits, t, tot[t], q8t_part);
  }
}

/* Bytes of shared memory of gguf_q8t_staged_kernel: x (each split's steps, kQ8tStagedRows rows of 8 chunks of 8
   values) and the sums of the splits. */
__host__ __device__ __forceinline__ size_t q8t_staged_bytes(int k, int cols, int splits) {
  return static_cast<size_t>(splits) * ((k / 64 + splits - 1) / splits) * 8 * cols * 16 + kQ8tWarps * 1024;
}

/*
 * 2 to kQ8tStagedRows activation rows (faster there than gguf_q8t_kernel; the same sums): the block puts x in shared
 * memory once (per split its steps, per step 8 chunks of 8 values with the rows of a chunk side by side, so that a
 * warp's 16-byte loads are free of bank conflicts) and then takes tile groups blockIdx.x, blockIdx.x + gridDim.x, ...
 * The next tile's first step loads during the last step of a tile.
 */
constexpr int kQ8tStagedRows = 6;

__global__ void __launch_bounds__(32 * kQ8tWarps) gguf_q8t_staged_kernel(void *out, int out_ld, const half *x, int k,
                                                                           int n, int cols, const uint8_t *w,
                                                                           int splits, int fp32) {
  extern __shared__ uint4 q8t_smem[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, per_block = kQ8tWarps / splits;
  const int tb = warp / splits, split = warp % splits;
  const int tiles = n / 32, steps = k / 64, groups = (tiles + per_block - 1) / per_block;
  const int J = (steps + splits - 1) / splits, kc8 = k / 8;
  float *part = reinterpret_cast<float *>(q8t_smem + splits * J * 8 * cols);
  const int qp = (lane >> 2) & 3, i = (lane & 3) + 4 * (lane >> 4);
  const int ra = (i & 1) + 4 * (i >> 2);
  const int src0 = (ra & 3) + 4 * qp + 16 * (ra >> 2), src1 = ((ra + 2) & 3) + 4 * qp + 16 * ((ra + 2) >> 2);
  uint4 q[4];
  uint32_t d = 0;
  int g = blockIdx.x;
  if (g * per_block + tb < tiles) q8t_load(w, steps, g * per_block + tb, split, lane, q, d);
  const uint4 *x4 = reinterpret_cast<const uint4 *>(x);
  for (int e = threadIdx.x; e < cols * kc8; e += 32 * kQ8tWarps) {
    const int kc = e / cols, c = e - kc * cols, st = kc >> 3;
    q8t_smem[((st % splits) * J * 8 + (st / splits) * 8 + (kc & 7)) * cols + c] =
        __ldg(x4 + static_cast<int64_t>(c) * kc8 + kc);
  }
  __syncthreads();
  const uint4 *xl = q8t_smem + split * J * 8 * cols + i % cols;
  for (; g < groups; g += gridDim.x) {
    const int tile = g * per_block + tb;
    float tot[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) tot[j] = 0.0f;
    if (tile < tiles) {
      for (int s = split; s < steps; s += splits) {
        uint4 nq[4];
        uint32_t nd = 0;
        const bool more = s + splits < steps;
        const int next = more ? tile : tile + static_cast<int>(gridDim.x) * per_block;
        if (next < tiles) q8t_load(w, steps, next, more ? s + splits : split, lane, nq, nd);
        const uint32_t e0 = __shfl_sync(0xffffffffu, d, src0), e1 = __shfl_sync(0xffffffffu, d, src1);
        uint32_t a[2][16], b[2][16];
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            const uint4 v = xl[((s / splits) * 8 + 4 * r + u) * cols];
            b[r][4 * u] = v.x;
            b[r][4 * u + 1] = v.y;
            b[r][4 * u + 2] = v.z;
            b[r][4 * u + 3] = v.w;
          }
        q8t_decode(q, a);
        q8t_mma(tot, a, b, e0, e1);
#pragma unroll
        for (int v = 0; v < 4; ++v) q[v] = nq[v];
        d = nd;
      }
    }
    q8t_finish(out, out_ld, fp32, tiles, cols, g * per_block, splits, 0, tot, part);
  }
}

/* gguf_q8t_staged_kernel with one block group per resident block (blocks per SM from the occupancy of its shared
   memory). False when x does not fit in shared memory. */
bool q8t_staged(void *out, int out_ld, const half *x, int k, int n, int cols, const uint8_t *w, int splits, int fp32,
                cudaStream_t stream) {
  const size_t smem = q8t_staged_bytes(k, cols, splits);
  if (smem > kQ8tStagedMax) return false;
  constexpr int kDevices = 64;
  static int sms[kDevices] = {0};
  static int resident[kDevices][kQ8tStagedMax / 1024 + 1] = {{0}};
  int dev = 0;
  cudaGetDevice(&dev);
  if (dev < 0 || dev >= kDevices) return false;
  if (!sms[dev]) {
    cudaDeviceGetAttribute(&sms[dev], cudaDevAttrMultiProcessorCount, dev);
    cudaFuncSetAttribute(gguf_q8t_staged_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kQ8tStagedMax);
  }
  const int kb = static_cast<int>((smem + 1023) / 1024);
  if (!resident[dev][kb]) {
    int nb = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, gguf_q8t_staged_kernel, 32 * kQ8tWarps, 1024 * kb);
    resident[dev][kb] = nb > 0 ? nb : 1;
  }
  const int groups = (n / 32 + kQ8tWarps / splits - 1) / (kQ8tWarps / splits);
  gguf_q8t_staged_kernel<<<min(groups, sms[dev] * resident[dev][kb]), 32 * kQ8tWarps, smem, stream>>>(
      out, out_ld, x, k, n, cols, w, splits, fp32);
  return true;
}


/* Most activation rows of one Q8_0T launch (gguf_q8t_rows_kernel); gguf_q8t_kernel and the staged kernel take up to
   32. */
constexpr int kQ8tMaxRows = 64;
/* Threads of the largest gguf_q8t_rows_kernel block (one warp per 8 activation rows of kQ8tMaxRows): its launch
   bound. A block of more threads than the bound does not launch. */
constexpr int kQ8tRowsThreads = 32 * ((kQ8tMaxRows + 7) / 8);
/* Launch bound of the half-step gguf_q8t_rows_kernel: 20 warps, so that the compiler keeps a thread at 96 registers
   with no spills (21 warps of 96 registers fit in the 64 K registers of an SM, 5 blocks of 4 warps; without the
   bound it takes 98 registers: 19 warps, 4 blocks; a bound of 21 warps gives 80 registers and spills). Larger than
   kQ8tRowsThreads, so it also holds the largest block. */
constexpr int kQ8tHalfThreads = 20 * 32;

/*
 * gguf_q8t_rows_kernel (9 to 64 activation rows on weights of many tiles): one block per tile, one warp per RG groups
 * of 8 activation rows. A warp runs all splits of the tile in order (split sp: steps sp, sp + splits, ...) with the
 * chains of q8t_mma, and adds the split sums in registers in the order of q8t_finish (the first split's sum, then
 * each next one added to it): the same sums as gguf_q8t_kernel, bit for bit, for each activation row. The warps of a
 * block read the same weight steps (one tile, through L1) and different activation rows; with every warp busy for
 * the whole k range and no block-wide barrier, many more warps stay resident than in gguf_q8t_kernel (178
 * registers at 32 rows, one 8-warp block per SM, each warp 1/splits of k). kHalf: each block of a step is decoded
 * and multiplied in turn (q8t_half_steps: fewer live registers, more warps per SM; the same products, chains and
 * sums, so the same bits); q8t_rows picks the variant that takes fewer waves. Its launch bound is kQ8tHalfThreads.
 * RG = 2 (half steps): a warp takes two groups of 8 rows (the weight steps read once for both; 126 registers, a
 * bound of the largest block of half as many warps).
 */
template <int RG, bool kHalf>
__global__ void __launch_bounds__(RG > 1 ? kQ8tRowsThreads / RG : kHalf ? kQ8tHalfThreads : kQ8tRowsThreads)
    gguf_q8t_rows_kernel(void *out, int out_ld, const half *x, int k, int n, int cols, const uint8_t *w, int splits,
                         int fp32) {
  const int lane = threadIdx.x & 31, t0 = (threadIdx.x >> 5) * RG;
  const int tiles = n / 32, steps = k / 64, tile = blockIdx.x;
  const int qp = (lane >> 2) & 3, i = (lane & 3) + 4 * (lane >> 4);
  const int ra = (i & 1) + 4 * (i >> 2);
  const int src0 = (ra & 3) + 4 * qp + 16 * (ra >> 2), src1 = ((ra + 2) & 3) + 4 * qp + 16 * ((ra + 2) >> 2);
  int xo[RG];
#pragma unroll
  for (int t = 0; t < RG; ++t) xo[t] = ((8 * (t0 + t) + i) % cols) * k;
  const uint8_t *tw = w + static_cast<int64_t>(tile) * steps * kQ8tStep;
  auto load = [&](int st, uint4 (&q)[4], uint32_t &d) {
    const uint8_t *p = tw + static_cast<int64_t>(st) * kQ8tStep;
#pragma unroll
    for (int v = 0; v < 4; ++v) q[v] = __ldg(reinterpret_cast<const uint4 *>(p) + lane + 32 * v);
    d = __ldg(reinterpret_cast<const uint32_t *>(p + 2048) + lane);
  };
  uint4 q[4];
  uint32_t d;
  load(0, q, d);
  float run[RG][8];
  for (int sp = 0; sp < splits; ++sp) {
    float tot[RG][8];
#pragma unroll
    for (int t = 0; t < RG; ++t)
#pragma unroll
      for (int j = 0; j < 8; ++j) tot[t][j] = 0.0f;
    for (int s = sp; s < steps; s += splits) {
      const bool last = s + splits >= steps && sp + 1 >= splits;
      uint4 nq[4];
      uint32_t nd = 0;
      if (!last) load(s + splits < steps ? s + splits : sp + 1, nq, nd);
      const uint32_t e0 = __shfl_sync(0xffffffffu, d, src0), e1 = __shfl_sync(0xffffffffu, d, src1);
      if constexpr (kHalf) {
        q8t_half_steps<RG>(tot, q, x, xo, s, e0, e1);
      } else {
        uint32_t a[2][16];
        q8t_decode(q, a);
#pragma unroll
        for (int t = 0; t < RG; ++t) {
          uint32_t b[2][16];
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            const uint4 *xp = reinterpret_cast<const uint4 *>(x + (xo[t] + 64 * s + 32 * r));
#pragma unroll
            for (int u = 0; u < 4; ++u) {
              const uint4 v = __ldg(xp + u);
              b[r][4 * u] = v.x;
              b[r][4 * u + 1] = v.y;
              b[r][4 * u + 2] = v.z;
              b[r][4 * u + 3] = v.w;
            }
          }
          q8t_mma(tot[t], a, b, e0, e1);
        }
      }
#pragma unroll
      for (int v = 0; v < 4; ++v) q[v] = nq[v];
      d = nd;
    }
#pragma unroll
    for (int t = 0; t < RG; ++t)
#pragma unroll
      for (int j = 0; j < 8; ++j) run[t][j] = sp == 0 ? tot[t][j] : run[t][j] + tot[t][j];
  }
#pragma unroll
  for (int t = 0; t < RG; ++t)
#pragma unroll
    for (int j = 0; j < 8; ++j) q8t_put(out, out_ld, fp32, tiles, cols, tile, lane, j, t0 + t, run[t][j]);
}

/* Fewest weight tiles for gguf_q8t_rows_kernel at 9 to 32 rows (one block per tile): below, gguf_q8t_kernel is
   faster (measured on V100 for 32 and 64 tiles at k 512 to 4096). Above 32 rows the rows kernel is faster at any
   tile count (one launch in place of two). */
constexpr int kQ8tRowsTiles = 160;

/* Devices that q8t_rows keeps an occupancy table for. */
constexpr int kQ8tRowsDevices = 64;

/* gguf_q8t_rows_kernel for 9 to 64 rows when the weight has at least kQ8tRowsTiles tiles or there are more than 32
   rows; false otherwise. The half-step variant when it takes fewer waves of resident blocks than the full-step one
   (fewer registers per warp: more blocks per SM); the full-step one otherwise (faster per step). 41 to 48 rows (6
   groups of 8) on weights of at least kQ8tRowsTiles tiles: two groups per warp (RG = 2) when that takes fewer waves
   (measured on V100 at k 2048: n 12288 111.3 -> 102.8 us, n 9216 85.6 -> 81.4 us; at 33 to 40 and 49 to 64 rows it
   was slower on one of the two shapes). */
bool q8t_rows(void *out, int out_ld, const half *x, int k, int n, int cols, const uint8_t *w, int splits, int fp32,
              cudaStream_t stream) {
  if (cols <= 8 || cols > kQ8tMaxRows || (n / 32 < kQ8tRowsTiles && cols <= 32)) return false;
  constexpr int kGroups = kQ8tMaxRows / 8;
  static int sms[kQ8tRowsDevices] = {0};
  static int resident[kQ8tRowsDevices][3][kGroups + 1] = {{{0}}};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kQ8tRowsDevices) return false;
  const int groups = (cols + 7) / 8, tiles = n / 32;
  if (!sms[dev]) cudaDeviceGetAttribute(&sms[dev], cudaDevAttrMultiProcessorCount, dev);
  if (!resident[dev][0][groups]) {
    int full = 0, half_steps = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&full, gguf_q8t_rows_kernel<1, false>, 32 * groups, 0);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&half_steps, gguf_q8t_rows_kernel<1, true>, 32 * groups, 0);
    int pairs = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&pairs, gguf_q8t_rows_kernel<2, true>, 32 * ((groups + 1) / 2), 0);
    resident[dev][2][groups] = pairs > 0 ? pairs : 1;
    resident[dev][1][groups] = half_steps > 0 ? half_steps : 1;
    resident[dev][0][groups] = full > 0 ? full : 1;
  }
  const int sm = sms[dev] > 0 ? sms[dev] : 1;
  const int full_waves = (tiles + sm * resident[dev][0][groups] - 1) / (sm * resident[dev][0][groups]);
  const int half_waves = (tiles + sm * resident[dev][1][groups] - 1) / (sm * resident[dev][1][groups]);
  const int pair_waves = (tiles + sm * resident[dev][2][groups] - 1) / (sm * resident[dev][2][groups]);
  if (groups == 6 && tiles >= kQ8tRowsTiles && pair_waves < min(half_waves, full_waves))
    gguf_q8t_rows_kernel<2, true><<<tiles, 32 * ((groups + 1) / 2), 0, stream>>>(out, out_ld, x, k, n, cols, w, splits,
                                                                               fp32);
  else if (half_waves < full_waves)
    gguf_q8t_rows_kernel<1, true><<<tiles, 32 * groups, 0, stream>>>(out, out_ld, x, k, n, cols, w, splits, fp32);
  else
    gguf_q8t_rows_kernel<1, false><<<tiles, 32 * groups, 0, stream>>>(out, out_ld, x, k, n, cols, w, splits, fp32);
  return true;
}

/* gguf_q8t_w_kernel for weights of fewer than kQ8tRowsTiles tiles and at least 32 steps of 64
   values, at the row counts where it was faster (V100, Qwen4-35B-A3B Q8_0 shapes, us before -> after): 9 to 16 rows
   (n 2048 k 4096 23.1 -> 19.7, n 1024 k 2048 12.3 -> 11.5, n 2048 k 2048 13.4 -> 12.5), 17 to 24 rows at 64 or more
   steps (n 2048 k 4096 31.2 -> 26.1) and 33 to 40 rows in one launch in place of gguf_q8t_rows_kernel (47.7 -> 37.6,
   23.0 -> 21.3, 23.6 -> 22.2); at 512 values (8 steps), 17 to 24 rows at 32 steps and 25 to 32 rows it was slower or
   the same. False otherwise. */
bool q8t_narrow(void *out, int out_ld, const half *x, int k, int n, int cols, const uint8_t *w, int splits, int fp32,
                cudaStream_t stream) {
  const int tiles = n / 32, steps = k / 64, groups = (cols + 7) / 8;
  const bool measured = groups == 2 || groups == 5 || (groups == 3 && steps >= 64);
  if (tiles >= kQ8tRowsTiles || steps < 32 || cols <= 8 || !measured) return false;
  const int tile_groups = (tiles + kQ8tWarps / splits - 1) / (kQ8tWarps / splits);
  const int smem = splits > 1 ? kQ8tWarps * 1024 : 0;
  auto launch = [&](auto kernel) {
    static int sms[kQ8tRowsDevices] = {0}, resident[kQ8tRowsDevices] = {0};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kQ8tRowsDevices) dev = 0;
    if (!sms[dev]) {
      cudaDeviceGetAttribute(&sms[dev], cudaDevAttrMultiProcessorCount, dev);
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident[dev], kernel, 32 * kQ8tWarps, kQ8tWarps * 1024);
    }
    const int cap = max(1, sms[dev] * max(1, resident[dev]));
    kernel<<<min(tile_groups, cap), 32 * kQ8tWarps, smem, stream>>>(out, out_ld, x, k, n, cols, w, splits, fp32);
  };
  if (groups == 2)
    launch(gguf_q8t_w_kernel<2>);
  else if (groups == 3)
    launch(gguf_q8t_w_kernel<3>);
  else
    launch(gguf_q8t_w_kernel<5>);
  return true;
}

/* Warps of a gguf_kt_kernel block. */
constexpr int kKtWarps = 8;

/* d scale and dmin min of sub-blocks 2 p (lo) and 2 p + 1 (hi) of a Q4_K or Q5_K block header (llama.cpp's
   get_scale_min_k4), the hi scale over 16 (gguf_kt_kernel decodes the high halves as 16 q). */
__device__ __forceinline__ void kt_scales(const uint4 &hdr, int p, float &s0, float &m0, float &s1, float &m1) {
  const int sh = 16 * (p & 1);
  const uint32_t y = hdr.y >> sh, z = hdr.z >> sh, w = hdr.w >> sh;
  uint32_t sc, mn;
  if (p < 2) {
    sc = y & 0x3f3fu;
    mn = z & 0x3f3fu;
  } else {
    sc = (w & 0x0f0fu) | ((y >> 2) & 0x3030u);
    mn = ((w >> 4) & 0x0f0fu) | ((z >> 2) & 0x3030u);
  }
  const float d = h2f(hdr.x), dm = h2f(hdr.x >> 16);
  s0 = d * ubyte_f(sc & 0xffu);
  s1 = d * 0.0625f * ubyte_f((sc >> 8) & 0xffu);
  m0 = dm * ubyte_f(mn & 0xffu);
  m1 = dm * ubyte_f((mn >> 8) & 0xffu);
}

/* Q4_KT in gguf_kt_kernel: head chunk 0 (d, dmin, scales); qs chunks 1 .. 8, chunks 2 p + 1, 2 p + 2 holding
   sub-blocks 2 p (low halves) and 2 p + 1 (high halves, decoded as 16 q). */
struct KtQ4 {
  static constexpr int kChunks = 9, kHead = 1, kUnit = 2, kBlock = kChunks * 512;
  static constexpr bool kSix = false, kMin = true;
  template <int Hi>
  static __device__ __forceinline__ void decode(const uint4 (&qs)[2], const uint4 (&head)[kHead], int p,
                                                uint32_t magic, uint32_t (&a)[16]) {
    constexpr uint32_t kMask = Hi ? 0x00F000F0u : 0x000F000Fu;
    const uint32_t q[8] = {qs[0].x, qs[0].y, qs[0].z, qs[0].w, qs[1].x, qs[1].y, qs[1].z, qs[1].w};
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      a[2 * w] = hsub2_bits(and_or<kMask>(q[w], magic), kMagic);
      a[2 * w + 1] = hsub2_bits(and_or<kMask>(q[w] >> 8, magic), kMagic);
    }
  }
};

/* Q5_KT: head chunks 0 (d, dmin, scales), 1 and 2 (qh); qs chunks 3 .. 10; as KtQ4 with the fifth bits (bit 2 p + Hi
   of each qh byte) at bit 4 (low halves) or 8 (high halves). */
struct KtQ5 {
  static constexpr int kChunks = 11, kHead = 3, kUnit = 2, kBlock = kChunks * 512;
  static constexpr bool kSix = false, kMin = true;
  template <int Hi>
  static __device__ __forceinline__ void decode(const uint4 (&qs)[2], const uint4 (&head)[kHead], int p,
                                                uint32_t magic, uint32_t (&a)[16]) {
    constexpr uint32_t kMask = Hi ? 0x00F000F0u : 0x000F000Fu, kBit = Hi ? 0x01000100u : 0x00100010u;
    const uint32_t q[8] = {qs[0].x, qs[0].y, qs[0].z, qs[0].w, qs[1].x, qs[1].y, qs[1].z, qs[1].w};
    const uint32_t h[8] = {head[1].x, head[1].y, head[1].z, head[1].w, head[2].x, head[2].y, head[2].z, head[2].w};
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const uint32_t hq = h[w] >> (2 * p);
      a[2 * w] = hsub2_bits(and_or_and<kMask, kBit>(q[w], magic, Hi ? hq << 7 : hq << 4), kMagic);
      a[2 * w + 1] = hsub2_bits(and_or_and<kMask, kBit>(q[w] >> 8, magic, Hi ? hq >> 1 : hq >> 4), kMagic);
    }
  }
};

/* Q6_KT in gguf_kt_kernel (GQ6_KT): head chunk 0 (the scales) and the d of the rows after the 13 chunks; unit u:
   chunks 1 + 3 u, 2 + 3 u (ql) and 3 + 3 u (the high bit pairs). */
struct KtQ6 {
  static constexpr int kHead = 1, kUnit = 3, kBlock = GQ6_KT::kBlock;
  static constexpr bool kSix = true, kMin = false;
};

/* tot += run Hi of unit u of the lane's Q6_KT block (qs: its three chunks) times x (xs: the run's 32 activations of
   the lane's column), the values 0 .. 15 of the run with scale sa and 16 .. 31 with scale sb of the lane's row. */
template <int Hi>
__device__ __forceinline__ void kt6_run(float (&tot)[8], const uint4 (&qs)[3], const uint4 *xs, float sa, float sb,
                                        uint32_t magic, int src0, int src1) {
  uint32_t b[16];
#pragma unroll
  for (int v = 0; v < 4; ++v) {
    const uint4 q = __ldg(xs + v);
    b[4 * v] = q.x;
    b[4 * v + 1] = q.y;
    b[4 * v + 2] = q.z;
    b[4 * v + 3] = q.w;
  }
  uint32_t a[16];
  kt6_decode<Hi>(qs[0], qs[1], qs[2], magic, a);
  float c0[8], c1[8];
  mma_run<4>(c0, a, b);
  mma_run<4>(c1, a + 8, b + 8);
  const float a0 = __shfl_sync(0xffffffffu, sa, src0), a1 = __shfl_sync(0xffffffffu, sa, src1);
  const float b0 = __shfl_sync(0xffffffffu, sb, src0), b1 = __shfl_sync(0xffffffffu, sb, src1);
#pragma unroll
  for (int j = 0; j < 8; ++j) tot[j] = fmaf((j & 2) ? b1 : b0, c1[j], fmaf((j & 2) ? a1 : a0, c0[j], tot[j]));
}

/* tot += sub-block 2 p + Hi of the lane's block (qs: chunks 2 p + 1, 2 p + 2 of the qs; hd: the head chunks) times x
   (xs: the run's 32 activations of the lane's column) with scale s and min m of the lane's row. sx: sum_run x of the
   run for the lane's columns. */
template <class K, int Hi>
__device__ __forceinline__ void kt_run(float (&tot)[8], const uint4 (&qs)[2], const uint4 (&hd)[K::kHead], int p,
                                       const uint4 *xs, const float *sx, float s, float m, uint32_t magic, int src0,
                                       int src1) {
  uint32_t b[16];
#pragma unroll
  for (int v = 0; v < 4; ++v) {
    const uint4 q = __ldg(xs + v);
    b[4 * v] = q.x;
    b[4 * v + 1] = q.y;
    b[4 * v + 2] = q.z;
    b[4 * v + 3] = q.w;
  }
  uint32_t a[16];
  K::template decode<Hi>(qs, hd, p, magic, a);
  float c[8];
  mma_run<8>(c, a, b);
  const float s0 = __shfl_sync(0xffffffffu, s, src0), s1 = __shfl_sync(0xffffffffu, s, src1);
  const float m0 = __shfl_sync(0xffffffffu, m, src0), m1 = __shfl_sync(0xffffffffu, m, src1);
  const float2 sa = *reinterpret_cast<const float2 *>(sx), sb = *reinterpret_cast<const float2 *>(sx + 4);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float v = (j & 4) ? ((j & 1) ? sb.y : sb.x) : ((j & 1) ? sa.y : sa.x);
    tot[j] = fmaf(-((j & 2) ? m1 : m0), v, fmaf((j & 2) ? s1 : s0, c[j], tot[j]));
  }
}

/* Splits of the steps of a row of k values: half the steps (each warp takes 2 steps), at most 4 per matrix with kDual
   (2 matrices of 4 warps) or kKtWarps. */
int kt_splits(int k, bool dual) {
  const int half = max(1, k / 512), cap = dual ? kKtWarps / 2 : kKtWarps;
  int s = 1;
  while (2 * s <= half && 2 * s <= cap) s *= 2;
  return s;
}

/* The splits of a dense product (gguf_kt_kernel without a plan) of n rows of k values of K: kKtWarps (one tile per
   block, one warp per split) for at most 16 tiles, and for at most 32 tiles of Q6_K, when the steps are at least
   kKtWarps; else kt_splits. They follow K, n and k only (the weight of one layer), so each row of x gets the same sums
   in any number of rows. Measured on one V100 against kt_splits, 1 to 32 rows of x: 512 x 2048 Q4_K -26 to -32 %,
   Q6_K -38 to -41 %; 1024 x 3072 Q6_K -19 to -33 %; larger Q4_K and Q5_K matrices were faster at 1 to 8 rows but
   up to 14 % slower at 16 to 32 rows, so they keep kt_splits. */
template <class K>
int kt_dense_splits(int n, int k) {
  const int tiles = n / 32;
  if (k / 256 >= kKtWarps && (tiles <= 16 || (K::kSix && tiles <= 32))) return kKtWarps;
  return kt_splits(k, false);
}

/*
 * gguf_kt_kernel: the routed experts of a decode step (a plan of slots of up to 8 pairs) on tiled K-quants (Q4_KT,
 * Q5_KT, Q6_KT: three chunks per unit, two scales per run and no mins, so no sums of x). A warp takes the 32 rows of a
 * tile of one matrix (lane l holds row 8 qp + i of the tile as a row of A, qp = (l >> 2) & 3, i = (l & 3) + 4 (l >> 4))
 * over 256-value steps s, s + splits, ...; the 4 quad pairs take different rows at the same k, so the lanes of a column
 * share its activations, and each lane decodes the blocks of its row, two qs chunks (512 bytes per warp load, two
 * sub-blocks) at a time while the next two load. A block of kKtWarps warps takes kKtWarps / splits tiles, or with kDual
 * tile t of gate and of up (out = silu(gate) up as seventy_gguf_gemv_swiglu), and adds the sums of the splits in shared
 * memory, split 0 first. sum_run x of each activation row comes from FP32 sums in the block (as in
 * gguf_moe_gemm_kernel). splits follows k only (dense products: kt_dense_splits), so each pair's sums come out the
 * same in any step.
 */
template <class K, int kDual>
__global__ void __launch_bounds__(32 * kKtWarps) gguf_kt_kernel(
    void *out, int out_ld, const half *x, int row_div, int k, int n, const uint8_t *const *wptrs,
    const uint8_t *wbase, const uint8_t *const *wptrs2, const uint8_t *wbase2, int64_t w_stride,
    const int32_t *order, const int32_t *slot_expert, const int32_t *slot_start, const int32_t *slot_count,
    const int32_t *num_slots, const float *pair_weight, int compact, int splits, int cols) {
  constexpr int H = K::kHead, U = K::kUnit, B16 = K::kBlock / 16, kThreads = 32 * kKtWarps;
  extern __shared__ float kt_smem[];
  const bool dense = order == nullptr;
  const int nsl = dense ? (cols + 7) / 8 : 1;
  const int slot = dense ? static_cast<int>(blockIdx.x) % nsl : static_cast<int>(blockIdx.y);
  const int bx = dense ? static_cast<int>(blockIdx.x) / nsl : static_cast<int>(blockIdx.x);
  if (!dense && slot >= *num_slots) return;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = kDual ? warp / (kKtWarps / 2) : 0, wg = kDual ? warp % (kKtWarps / 2) : warp;
  const int e = dense ? 0 : slot_expert[slot], start = dense ? 8 * slot : slot_start[slot];
  const int m = dense ? min(8, cols - start) : min(slot_count[slot], 8);
  const int steps = k / 256, runs = k / 32, per = (kDual ? kKtWarps / 2 : kKtWarps) / splits;
  const int tile = bx * per + wg / splits, split = wg % splits;
  const int64_t tile_bytes = static_cast<int64_t>(steps) * K::kBlock;
  const int64_t toff = static_cast<int64_t>(min(tile, n / 32 - 1)) * tile_bytes;
  const uint8_t *wm = (kDual && g) ? (wptrs2 != nullptr ? wptrs2[e] : wbase2 + static_cast<int64_t>(e) * w_stride)
                                   : (wptrs != nullptr ? wptrs[e] : wbase + static_cast<int64_t>(e) * w_stride);
  const uint4 *wt = reinterpret_cast<const uint4 *>(wm + toff) + lane;
  const int units = 4 * ((steps - split + splits - 1) / splits);
  uint4 hd[H], hn[H], q[U], qn[U];
  uint32_t dd = 0, dn = 0;
  const uint16_t *wd = reinterpret_cast<const uint16_t *>(wm + toff + 13 * 512) + lane;
#pragma unroll
  for (int c = 0; c < H; ++c) hd[c] = __ldcg(wt + split * B16 + c * 32);
  if constexpr (K::kSix) dd = __ldcg(wd + split * (K::kBlock / 2));
#pragma unroll
  for (int c = 0; c < U; ++c) qn[c] = __ldcg(wt + split * B16 + (H + c) * 32);
  float *sxs = kt_smem, *part = kt_smem + runs * 8;
  for (int u = K::kMin ? threadIdx.x : runs * 8; u < runs * 8; u += kThreads) {
    const int c = (u & 7) % m;
    const int64_t xrow = (dense || (compact & 1)) ? start + c : order[start + c] / row_div;
    const uint4 *src = reinterpret_cast<const uint4 *>(x + xrow * k + 32 * (u >> 3));
    float sum = 0.0f;
#pragma unroll
    for (int v = 0; v < 4; ++v) {
      const uint4 qv = __ldg(src + v);
      const uint32_t wv[4] = {qv.x, qv.y, qv.z, qv.w};
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2 *>(&wv[h]));
        sum += f.x + f.y;
      }
    }
    sxs[u] = sum;
  }
  __syncthreads();
  const int i = (lane & 3) + 4 * (lane >> 4), ci = i % m;
  const uint4 *xi = reinterpret_cast<const uint4 *>(
      x + static_cast<int64_t>((dense || (compact & 1)) ? start + ci : order[start + ci] / row_div) * k);
  const int src0 = lane & ~2, src1 = lane | 2, c0 = lane & 2;
  uint32_t magic;
  asm("mov.b32 %0, %1;" : "=r"(magic) : "n"(kMagic));
  float tot[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) tot[j] = 0.0f;
#pragma unroll 1
  for (int u = 0; u < units; ++u) {
    const int st = split + (u >> 2) * splits, p = u & 3;
#pragma unroll
    for (int c = 0; c < U; ++c) q[c] = qn[c];
    if (u + 1 < units) {
      const int un = u + 1, sn = split + (un >> 2) * splits, pn = un & 3;
      if (pn == 0) {
#pragma unroll
        for (int c = 0; c < H; ++c) hn[c] = __ldcg(wt + sn * B16 + c * 32);
        if constexpr (K::kSix) dn = __ldcg(wd + sn * (K::kBlock / 2));
      }
#pragma unroll
      for (int c = 0; c < U; ++c) qn[c] = __ldcg(wt + sn * B16 + (H + U * pn + c) * 32);
    }
    if constexpr (K::kSix) {
      const float d = h2f(dd);
      const int sh = 16 * (p & 1);
      const uint32_t w0 = (p >> 1) ? hd[0].z : hd[0].x, w1 = (p >> 1) ? hd[0].w : hd[0].y;
      const float a0 = d * sbyte_f(w0 >> sh), b0 = d * sbyte_f(w0 >> (sh + 8));
      const float a1 = d * 0.0625f * sbyte_f(w1 >> sh), b1 = d * 0.0625f * sbyte_f(w1 >> (sh + 8));
      const uint4 *xs = xi + 32 * st + 16 * (p >> 1) + 4 * (p & 1);
      kt6_run<0>(tot, q, xs, a0, b0, magic, src0, src1);
      kt6_run<1>(tot, q, xs + 8, a1, b1, magic, src0, src1);
    } else {
      float s0, m0, s1, m1;
      kt_scales(hd[0], p, s0, m0, s1, m1);
      const uint4 *xs = xi + 32 * st + 8 * p;
      const float *sx = sxs + (8 * st + 2 * p) * 8 + c0;
      kt_run<K, 0>(tot, q, hd, p, xs, sx, s0, m0, magic, src0, src1);
      kt_run<K, 1>(tot, q, hd, p, xs + 4, sx + 8, s1, m1, magic, src0, src1);
    }
    if (p == 3) {
#pragma unroll
      for (int c = 0; c < H; ++c) hd[c] = hn[c];
      dd = dn;
    }
  }
  auto put = [&](int t, int ln, int j, float gv, float uv) {
    const int qp = (ln >> 2) & 3, ii = (ln & 3) + 4 * (ln >> 4);
    const int row = 32 * t + 8 * qp + (ii & 1) + 4 * (ii >> 2) + 2 * ((j >> 1) & 1);
    const int c = (j & 1) + (ln & 2) + 4 * (j >> 2);
    if (t >= n / 32 || c >= m) return;
    const int pr = dense ? 0 : order[start + c];
    const int64_t orow = (dense || (compact & 2)) ? start + c : pr;
    if constexpr (kDual) {
      float g16 = __half2float(__float2half_rn(gv)), u16 = __half2float(__float2half_rn(uv));
      if constexpr (kDual == 2) lora_gate_up(g16, u16, pair_weight + orow * 2 * n, row, n);
      static_cast<half *>(out)[orow * out_ld + row] = __float2half_rn(g16 / (1.0f + expf(-g16)) * u16);
    } else if (pair_weight != nullptr) {
      static_cast<float *>(out)[orow * n + row] = gv * pair_weight[pr];
    } else if (compact & 4) {
      static_cast<float *>(out)[orow * out_ld + row] = gv;
    } else {
      static_cast<half *>(out)[orow * out_ld + row] = __float2half_rn(gv);
    }
  };
  if (!kDual && splits == 1) {
#pragma unroll
    for (int j = 0; j < 8; ++j) put(tile, lane, j, tot[j], 0.0f);
    return;
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) part[(warp * 8 + j) * 32 + lane] = tot[j];
  __syncthreads();
  for (int u = threadIdx.x; u < per * 256; u += kThreads) {
    const int tb = u >> 8, j = (u >> 5) & 7, ln = u & 31;
    float v[2] = {0.0f, 0.0f};
#pragma unroll
    for (int gg = 0; gg < (kDual ? 2 : 1); ++gg)
      for (int sp = 0; sp < splits; ++sp)
        v[gg] += part[((gg * (kKtWarps / 2) + tb * splits + sp) * 8 + j) * 32 + ln];
    put(bx * per + tb, ln, j, v[0], v[1]);
  }
}

template <class K, int kDual>
void kt_launch(void *out, int out_ld, const half *x, int row_div, int k, int n, const uint8_t *const *wptrs,
               const uint8_t *wbase, const uint8_t *const *wptrs2, const uint8_t *wbase2, int64_t w_stride,
               const int32_t *order, const int32_t *slot_expert, const int32_t *slot_start, const int32_t *slot_count,
               const int32_t *num_slots, int max_slots, const float *pair_weight, int compact, cudaStream_t stream,
               int cols = 0) {
  const int splits = order == nullptr && !kDual ? kt_dense_splits<K>(n, k) : kt_splits(k, kDual);
  const int per = (kDual ? kKtWarps / 2 : kKtWarps) / splits;
  const size_t smem = (static_cast<size_t>(k / 32) * 8 + kKtWarps * 256) * 4;
  const int groups = (n / 32 + per - 1) / per;
  const dim3 grid = order != nullptr ? dim3(groups, max_slots) : dim3(groups * ((cols + 7) / 8));
  gguf_kt_kernel<K, kDual><<<grid, 32 * kKtWarps, smem, stream>>>(
      out, out_ld, x, row_div, k, n, wptrs, wbase, wptrs2, wbase2, w_stride, order, slot_expert, slot_start,
      slot_count, num_slots, pair_weight, compact, splits, cols);
}

/*
 * gguf_untile_kernel: the GGUF rows of Q4_KT or Q5_KT tiles (C chunks per block), one thread per 16-byte chunk of a
 * row: the chunks of a tile are read in the tile's order; the bytes of the qs and qh words go back to the order
 * 0, 1, 2, 3.
 */
template <int C>
__global__ void gguf_untile_kernel(uint8_t *out, const uint8_t *tiles, int64_t n, int nb) {
  const int64_t id = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (id >= n * nb * C) return;
  const int ln = static_cast<int>(id & 31);
  const int64_t chunk = id >> 5;
  const int c = static_cast<int>(chunk % C), b = static_cast<int>((chunk / C) % nb);
  const int64_t tile = chunk / C / nb;
  const int i = ln & 15, r = 8 * ((i >> 2) & 3) + 4 * (ln >> 4) + (i & 3);
  uint4 v = __ldg(reinterpret_cast<const uint4 *>(tiles) + id);
  if (c > 0) {
    v.x = __byte_perm(v.x, 0, 0x3120);
    v.y = __byte_perm(v.y, 0, 0x3120);
    v.z = __byte_perm(v.z, 0, 0x3120);
    v.w = __byte_perm(v.w, 0, 0x3120);
  }
  const int64_t row = 32 * tile + r;
  reinterpret_cast<uint4 *>(out + (row * nb + b) * 16 * C)[c] = v;
}

/*
 * gguf_untile_q6_kernel: the GGUF rows of Q6_KT tiles, one thread per row and block (kUntileQ6 consecutive blocks of
 * the output per thread block, put together in shared memory and written with 16-byte stores). Q6_KT's high bit pairs
 * go back to qh (bits 2 j + 4 h of byte 32 n + l for value l of run h of unit 2 n + j).
 */
constexpr int kUntileQ6 = 128;

__global__ void __launch_bounds__(kUntileQ6) gguf_untile_q6_kernel(uint8_t *out, const uint8_t *tiles, int64_t n,
                                                                    int nb) {
  __shared__ __align__(16) uint16_t staged[kUntileQ6 * 105];
  const int64_t id0 = static_cast<int64_t>(blockIdx.x) * kUntileQ6, id = id0 + threadIdx.x;
  const int64_t blocks = min(static_cast<int64_t>(kUntileQ6), n * nb - id0);
  if (id < n * nb) {
    const int64_t r = id / nb;
    const int b = static_cast<int>(id % nb), ln = kt_lane(static_cast<int>(r & 31));
    const uint8_t *base = tiles + (r >> 5) * 32 * static_cast<int64_t>(nb) * 210 + static_cast<int64_t>(b) * 6720;
    uint16_t *dst = staged + threadIdx.x * 105;
    auto chunk = [&](int c) { return __ldg(reinterpret_cast<const uint4 *>(base + c * 512 + 16 * ln)); };
    auto put = [&](int at, uint32_t w) {
      dst[at / 2] = static_cast<uint16_t>(w);
      dst[at / 2 + 1] = static_cast<uint16_t>(w >> 16);
    };
    const uint4 sc = chunk(0);
    put(192, sc.x);
    put(196, sc.y);
    put(200, sc.z);
    put(204, sc.w);
    uint32_t qh[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) qh[i] = 0;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int nn = u >> 1, j = u & 1;
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const uint4 q = chunk(1 + 3 * u + c);
        const uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) put(64 * nn + 32 * j + 16 * c + 4 * k, __byte_perm(w[k], 0, 0x3120));
      }
      const uint4 h = chunk(3 + 3 * u);
      const uint32_t hw[4] = {h.x, h.y, h.z, h.w};
#pragma unroll
      for (int l = 0; l < 32; ++l) {
        const int w = l >> 3, g = (l >> 2) & 1, g1 = (l >> 1) & 1, o = l & 1;
        const uint32_t byte = (hw[w] >> (8 * (2 * o + g))) & 0xffu;
        const uint32_t p0 = (byte >> (4 * g1)) & 3u, p1 = (byte >> (4 * g1 + 2)) & 3u;
        qh[(32 * nn + l) >> 2] |= ((p0 << (2 * j)) | (p1 << (2 * j + 4))) << (8 * (l & 3));
      }
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) put(128 + 4 * i, qh[i]);
    dst[104] = __ldg(reinterpret_cast<const uint16_t *>(base + 13 * 512) + ln);
  }
  __syncthreads();
  const int64_t bytes = blocks * 210;
  uint8_t *o = out + id0 * 210;
  const uint8_t *src = reinterpret_cast<const uint8_t *>(staged);
  for (int64_t i = threadIdx.x; i < bytes / 16; i += kUntileQ6)
    reinterpret_cast<uint4 *>(o)[i] = reinterpret_cast<const uint4 *>(src)[i];
  for (int64_t i = bytes / 16 * 16 + 2 * threadIdx.x; i < bytes; i += 2 * kUntileQ6)
    *reinterpret_cast<uint16_t *>(o + i) = *reinterpret_cast<const uint16_t *>(src + i);
}

/* Launches with a plan: at most about kPlannedBlocks blocks over the slots. The blocks of a column loop over the
   live slots (gguf_gemv_body), so the plan's unused slots (max_slots counts one per local expert) cost no empty
   blocks. The result does not depend on the grid. */
constexpr int kPlannedBlocks = 4096;
int planned_rows(int max_slots, int columns) {
  const int rows = kPlannedBlocks / (columns > 0 ? columns : 1);
  return rows < 1 ? 1 : rows < max_slots ? rows : max_slots;
}

/* The i-quant 8-row tiles (GGUF_IQ_TILED) whose planned decode products run on gguf_iq_kernel (the GGUF rows stay on
   gguf_gemv_kernel). */
template <class F>
constexpr bool iq_kernel_type() {
  return is_tiled<F>::value &&
         (std::is_base_of<GIQ2_XXS, F>::value || std::is_base_of<GIQ2_XS, F>::value ||
          std::is_base_of<GIQ2_S, F>::value || std::is_base_of<GIQ3_XXS, F>::value ||
          std::is_base_of<GIQ3_S, F>::value || std::is_base_of<GIQ1_S, F>::value ||
          std::is_base_of<GIQ1_M, F>::value || std::is_base_of<GIQ4_XS, F>::value);
}

/* The i-quant tiles whose fused gate, up and SwiGLU run on gguf_iq_kernel (all steps staged): the types measured
   faster there than the GGUF rows on the general kernel at every token count (IQ1_M and IQ4_XS are not). */
template <class F>
constexpr bool iq_dual_type() {
  return std::is_base_of<GIQ2_XXS, F>::value || std::is_base_of<GIQ2_XS, F>::value ||
         std::is_base_of<GIQ2_S, F>::value || std::is_base_of<GIQ3_XXS, F>::value ||
         std::is_base_of<GIQ3_S, F>::value || std::is_base_of<GIQ1_S, F>::value;
}

/* The most shared memory of a block that stages the activation rows of all steps of a slot (with its codebook and
   partial sums; the limit without an opt-in). */
constexpr int kIqWholeBytes = 48 * 1024;

/* Launches gguf_iq_kernel<F, W, G, MINB, X, kEarly, kDual> for a plan (ch: all steps with kXWhole, else W). */
template <class F, int W, int G, int MINB, int X, bool kEarly, int kDual>
void iq_launch(void *out, int out_ld, const half *x, int row_div, int k, int n, const uint8_t *const *wptrs,
               const uint8_t *wbase, const uint8_t *const *wptrs2, const uint8_t *wbase2, int64_t w_stride,
               const int32_t *order, const int32_t *slot_expert, const int32_t *slot_start, const int32_t *slot_count,
               const int32_t *num_slots, int max_slots, const float *pair_weight, int compact, cudaStream_t stream) {
  const int ch = X == kXWhole ? k / 256 : W;
  const size_t smem =
      X == kXDirect ? 0 : static_cast<size_t>(X == kXWhole ? 1 : 2) * 8 * iq_pitch(ch) * sizeof(uint4);
  const int columns = ((n + 7) / 8 + G - 1) / G;
  const dim3 grid(columns, planned_rows(max_slots, columns));
  gguf_iq_kernel<F, W, G, MINB, X, kEarly, kDual><<<grid, W * G * 32, smem, stream>>>(
      out, out_ld, x, row_div, k, n, wptrs, wbase, wptrs2, wbase2, w_stride, order, slot_expert, slot_start,
      slot_count, num_slots, pair_weight, compact, ch);
}

/*
 * The planned decode products of an i-quant type F on gguf_iq_kernel (slots of up to 8 pairs), with the W of the
 * general kernels so that the sums are the same, in the layout measured fastest for each case: 1 to 4 steps on one
 * warp per row group, 8 row groups per block, all steps staged (IQ4_XS: 4 row groups, x read directly); more steps
 * on 2 warps in chunks (the kMid types) or on 4 warps with x read directly (IQ4_XS), when W divides the steps. dual:
 * the fused gate, up and SwiGLU (wptrs2 / wbase2: up) of the grid types, more than 4 steps (an even count) on 2 warps,
 * by the variant in compact >> 16 (seventy_gguf_gemv_swiglu): 0 all steps staged for the types of iq_dual_type when
 * the block fits kIqWholeBytes, else the general kernel; 1 the general kernel; 2 all steps staged when the block
 * fits; 3 staged in chunks of 2 steps, the first weight step of a slot loading early. All of them add the same sums.
 * Returns false when the general kernel takes the products.
 */
template <class F, int kMode = 1>
bool iq_decode(bool dual, void *out, int out_ld, const half *x, int row_div, int k, int n,
               const uint8_t *const *wptrs, const uint8_t *wbase, const uint8_t *const *wptrs2, const uint8_t *wbase2,
               int64_t w_stride, const int32_t *order, const int32_t *slot_expert, const int32_t *slot_start,
               const int32_t *slot_count, const int32_t *num_slots, int max_slots, const float *pair_weight,
               int compact, cudaStream_t stream) {
  const int steps = k / 256;
  if (k % 256) return false;
#define SEVENTY_IQ(WW, GG, MB, XX, EA, DU)                                                                           \
  iq_launch<F, WW, GG, MB, XX, EA, DU>(out, out_ld, x, row_div, k, n, wptrs, wbase, wptrs2, wbase2, w_stride, order, \
                                       slot_expert, slot_start, slot_count, num_slots, max_slots, pair_weight,      \
                                       compact, stream)
  constexpr bool kTable = F::kGrid == 0;
  if (dual) {
    if constexpr (!kTable) {
      const int variant = (compact >> 16) & 3;
      const bool even = steps > 4 && steps % 2 == 0;
      const bool whole = even && 8 * iq_pitch(steps) * 16 + 4 * F::kGrid + 4 * 8 * 16 * 4 <= kIqWholeBytes;
      if (variant == 3 && even)
        SEVENTY_IQ(2, 4, 2, kXChunks, true, kMode);
      else if (whole && (variant == 2 || (variant == 0 && iq_dual_type<F>())))
        SEVENTY_IQ(2, 4, 2, kXWhole, true, kMode);
      else
        return false;
    } else {
      return false;
    }
  } else if (steps <= 4) {
    if constexpr (kTable)
      SEVENTY_IQ(1, 4, 4, kXDirect, false, false);
    else
      SEVENTY_IQ(1, 8, 3, kXWhole, true, false);
  } else if constexpr (kTable) {
    if (steps % 4) return false;
    SEVENTY_IQ(4, 1, 4, kXDirect, false, false);
  } else {
    if (!F::kMid || steps % 2) return false;
    SEVENTY_IQ(2, 4, 2, kXChunks, false, false);
  }
#undef SEVENTY_IQ
  return true;
}

/*
 * Int8 products of the decode steps (seventy_gguf_gemv with an int8 config in compact >> 16): the planned products
 * (slots of up to 8 pairs) on the exact kernels' layouts (the same weight bytes and loads), each run of 32 activations
 * rounded to Q8_1 as llama.cpp's quantize_q8_1 (d = max |x| / 127, q = round(x / d), d as FP16), each weight value
 * decoded once to int8 and multiplied with all pairs of its slot on the 4-way int8 dot product (dp4a). The I8 traits
 * hold the int8 decode of each layout (the bytes as the traits of the exact kernels read them); i-quant signs become
 * byte masks (no table), the grids stay in shared memory as for gguf_iq_kernel.
 */

__device__ __forceinline__ int dp4a_ss(uint32_t a, uint32_t b, int c) {
  return __dp4a(static_cast<int>(a), static_cast<int>(b), c);
}
__device__ __forceinline__ int dp4a_us(uint32_t a, uint32_t b, int c) {
  int d;
  asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}

/* Byte j of g negated where byte j of m is 0xff (g bytes 1 .. 127): ~(g - 1) = -g, one LOP3 after the IADD. */
__device__ __forceinline__ uint32_t sign_bytes(uint32_t g, uint32_t m) {
  const uint32_t gm1 = g - 0x01010101u;
  return (m & ~gm1) | (~m & g);
}

/* Byte masks of 8 sign bits s: word 0 byte j = 0xff where bit j is set, word 1 for bits 4 + j. */
__device__ __forceinline__ uint2 sign_mask8(uint32_t s) {
  return make_uint2(prmt((s & 15u) * 0x10204080u, 0u, 0xBA98u), prmt((s & 0xF0u) * 0x01020408u, 0u, 0xBA98u));
}

/* Four IQ1 grid nibbles n (0 .. 2, at bits 3 .. 6 of each byte after the shift) as signed bytes 8 (n - 1) + delta:
   (128 + 8 n - c) ^ 128 with c = 8 - delta (7 or 9): no borrow between bytes. */
__device__ __forceinline__ uint32_t iq1_bytes(uint32_t n8, uint32_t c) {
  return (((n8 & 0x78787878u) | 0x80808080u) - c) ^ 0x80808080u;
}

struct NoAux {};

/* Defaults of the int8 traits: one scale per run of 32, natural value order, no tables. */
struct I8Base {
  static constexpr int kS = 1;
  static constexpr bool kQ6 = false, kUnsigned = false, kMin = false;
  static constexpr uint32_t kXPerm = 0x3210;
  static constexpr int kTab = 0;
  using Aux = NoAux;
  static __device__ __forceinline__ Aux aux(int) { return {}; }
  template <int THREADS>
  static __device__ __forceinline__ void tables(uint32_t *, int) {}
};

template <class F, class = void>
struct I8;

/* IQ2_XXS: grid (shared memory, 512 words), then the byte masks of the 128 sign indices (ksigns). */
template <class F>
struct I8<F, std::enable_if_t<std::is_base_of<GIQ2_XXS, F>::value>> : I8Base {
  static constexpr int kTab = 512;
  template <int THREADS>
  static __device__ __forceinline__ void tables(uint32_t *t, int tid) {
    stage_grid<THREADS, 512>(t, F::grid_src(), tid);
  }
  static __device__ __forceinline__ void scales(const typename F::Raw &raw, int, float (&s)[2][1], float (&mn)[2][1]) {
    const float d = h2f(raw.d) * 0.125f;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      s[r][0] = d * static_cast<float>(2 * (raw.q[2 * r + 1] >> 28) + 1);
      mn[r][0] = 0.0f;
    }
  }
  static __device__ __forceinline__ void decode(const typename F::Raw &raw, int r, uint32_t (&q)[8], const uint32_t *t,
                                                const Aux &, int) {
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const uint32_t idx = (raw.q[2 * r] >> (8 * g)) & 0xff;
      const uint2 gv = reinterpret_cast<const uint2 *>(t)[idx];
      const uint2 m = sign_mask8(ksigns((raw.q[2 * r + 1] >> (7 * g)) & 127));
      q[2 * g] = sign_bytes(gv.x, m.x);
      q[2 * g + 1] = sign_bytes(gv.y, m.y);
    }
  }
};

/* IQ3_S: grid (512 words, 4 values each), then the byte masks of the 256 sign bytes. */
template <class F>
struct I8<F, std::enable_if_t<std::is_base_of<GIQ3_S, F>::value>> : I8Base {
  static constexpr int kTab = 512;
  template <int THREADS>
  static __device__ __forceinline__ void tables(uint32_t *t, int tid) {
    stage_grid<THREADS, 512>(t, F::grid_src(), tid);
  }
  static __device__ __forceinline__ void scales(const typename F::Raw &raw, int, float (&s)[2][1], float (&mn)[2][1]) {
    const float d = h2f(raw.d);
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      s[r][0] = d * static_cast<float>(2 * ((raw.sc >> (4 * r)) & 15) + 1);
      mn[r][0] = 0.0f;
    }
  }
  static __device__ __forceinline__ void decode(const typename F::Raw &raw, int r, uint32_t (&q)[8], const uint32_t *t,
                                                const Aux &, int) {
    const uint32_t qh = raw.qh >> (8 * r);
    const uint32_t h[2] = {((qh & 15u) * 0x00204081u) & 0x01010101u, (((qh >> 4) & 15u) * 0x00204081u) & 0x01010101u};
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const uint32_t off = __byte_perm(raw.q[2 * r + (g >> 1)], h[g >> 1], (g & 1) ? 0x7362 : 0x5140) << 2;
      const uint2 m = sign_mask8((raw.sg[r] >> (8 * g)) & 0xff);
      q[2 * g] = sign_bytes(grid_at<uint32_t>(t, off & 0xffff), m.x);
      q[2 * g + 1] = sign_bytes(grid_at<uint32_t>(t, off >> 16), m.y);
    }
  }
};

/* IQ4_XS: the 16 int8 values of IQ4_NL in registers (llama.cpp's get_int_from_table_16). */
template <class F>
struct I8<F, std::enable_if_t<std::is_base_of<GIQ4_XS, F>::value>> : I8Base {
  struct Aux {
    uint32_t t[4];
  };
  static __device__ __forceinline__ Aux aux(int) {
    Aux a;
#pragma unroll
    for (int i = 0; i < 4; ++i) a.t[i] = __ldg(reinterpret_cast<const uint32_t *>(gguf::kValuesIq4nl) + i);
    return a;
  }
  template <int THREADS>
  static __device__ __forceinline__ void tables(uint32_t *, int) {}
  static __device__ __forceinline__ void scales(const typename F::Raw &raw, int p, float (&s)[2][1],
                                                float (&mn)[2][1]) {
    const float d = h2f(raw.hdr.x);
    const uint32_t sh = raw.hdr.x >> 16, sl = (raw.hdr.y >> (8 * p)) & 0xff;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int ib = 2 * p + r;
      const int ls = static_cast<int>(((sl >> (4 * r)) & 15) | (((sh >> (2 * ib)) & 3) << 4));
      s[r][0] = d * static_cast<float>(ls - 32);
      mn[r][0] = 0.0f;
    }
  }
  static __device__ __forceinline__ void decode(const typename F::Raw &raw, int r, uint32_t (&q)[8], const uint32_t *,
                                                const Aux &a, int p) {
    const uint32_t w[4] = {raw.q[2 * r].x, raw.q[2 * r].y, raw.q[2 * r + 1].x, raw.q[2 * r + 1].y};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t qm = w[j] & 0x77777777u;
      const uint32_t sel = 0x32103210u | ((w[j] & 0x88888888u) >> 1);
      const uint32_t t0 = prmt(prmt(a.t[0], a.t[1], qm), prmt(a.t[2], a.t[3], qm), sel);
      const uint32_t t1 = prmt(prmt(a.t[0], a.t[1], qm >> 16), prmt(a.t[2], a.t[3], qm >> 16), sel >> 16);
      q[j] = prmt(t0, t1, 0x6420u);
      q[4 + j] = prmt(t0, t1, 0x7531u);
    }
  }
};

/* Q4_K tiles (Q4_KT): the bytes of each word in the order 0, 2, 1, 3 (the activations are staged in that order). */
template <class F>
struct I8<F, std::enable_if_t<std::is_base_of<GQ4_K, F>::value>> : I8Base {
  static constexpr bool kUnsigned = true, kMin = true;
  static constexpr uint32_t kXPerm = is_tiled<F>::value ? 0x3120 : 0x3210;
  static __device__ __forceinline__ void scales(const typename F::Raw &raw, int p, float (&s)[2][1],
                                                float (&mn)[2][1]) {
    const uint32_t y = raw.hdr.y, z = raw.hdr.z, w = raw.hdr.w;
    const int sh = 16 * (p & 1);
    const uint32_t lo_s = (y >> sh) & 0x3f3fu, lo_m = (z >> sh) & 0x3f3fu;
    const uint32_t hi_s = ((w >> sh) & 0x0f0fu) | (((y >> sh) & 0xc0c0u) >> 2);
    const uint32_t hi_m = (((w >> sh) >> 4) & 0x0f0fu) | (((z >> sh) & 0xc0c0u) >> 2);
    const uint32_t sc = p < 2 ? lo_s : hi_s, m = p < 2 ? lo_m : hi_m;
    const float d = h2f(raw.hdr.x), dm = h2f(raw.hdr.x >> 16);
    s[0][0] = d * ubyte_f(sc & 0xff);
    s[1][0] = d * ubyte_f(sc >> 8);
    mn[0][0] = dm * ubyte_f(m & 0xff);
    mn[1][0] = dm * ubyte_f(m >> 8);
  }
  static __device__ __forceinline__ void decode(const typename F::Raw &raw, int r, uint32_t (&q)[8], const uint32_t *,
                                                const Aux &, int) {
    const uint32_t w[8] = {raw.q0.x, raw.q0.y, raw.q0.z, raw.q0.w, raw.q1.x, raw.q1.y, raw.q1.z, raw.q1.w};
#pragma unroll
    for (int j = 0; j < 8; ++j) q[j] = (w[j] >> (4 * r)) & 0x0F0F0F0Fu;
  }
};

/* Q8_0 (rows or planes). */
template <class F>
struct I8<F, std::enable_if_t<std::is_same<GQ8_0P, F>::value>> : I8Base {
  static __device__ __forceinline__ void scales(const typename F::Raw &raw, int, float (&s)[2][1], float (&mn)[2][1]) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      s[r][0] = h2f(raw.d[r]);
      mn[r][0] = 0.0f;
    }
  }
  static __device__ __forceinline__ void decode(const typename F::Raw &raw, int r, uint32_t (&q)[8], const uint32_t *,
                                                const Aux &, int) {
#pragma unroll
    for (int j = 0; j < 8; ++j) q[j] = raw.q[r][j];
  }
};

/* Q6_K tiles (Q6_KT): unit p = 2 n + j holds the values 128 n + 64 h + 32 j + l of run h (the activations are staged
   in that order); ql words in the byte order 0, 2, 1, 3; the 2 high bits of value l = 8 w + 2 g + o of run h at bit
   16 o + 2 (2 g + h) of word w of the high chunk; q - 32 as a signed byte. Scales per 16 values. */
template <class F>
struct I8<F, std::enable_if_t<std::is_same<GQ6_KT, F>::value>> : I8Base {
  static constexpr int kS = 2;
  static constexpr bool kQ6 = true;
  static constexpr uint32_t kXPerm = 0x3120;
  static __device__ __forceinline__ void scales(const typename F::Raw &raw, int p, float (&s)[2][2],
                                                float (&mn)[2][2]) {
    const float d = h2f(raw.d);
    const int sh = 16 * (p & 1);
    s[0][0] = d * sbyte_f(raw.sc.x >> sh);
    s[0][1] = d * sbyte_f(raw.sc.x >> (sh + 8));
    s[1][0] = d * sbyte_f(raw.sc.y >> sh);
    s[1][1] = d * sbyte_f(raw.sc.y >> (sh + 8));
    mn[0][0] = mn[0][1] = mn[1][0] = mn[1][1] = 0.0f;
  }
  template <int H>
  static __device__ __forceinline__ void decode_run(const typename F::Raw &raw, uint32_t (&q)[8]) {
    const uint32_t w[8] = {raw.q0.x, raw.q0.y, raw.q0.z, raw.q0.w, raw.q1.x, raw.q1.y, raw.q1.z, raw.q1.w};
    const uint32_t hw[4] = {raw.h.x, raw.h.y, raw.h.z, raw.h.w};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int base = 8 * (j & 1) + 2 * H;
      const uint32_t hv = hw[j >> 1];
      const uint32_t a = 4 - base >= 0 ? hv << (4 - base) : hv >> (base - 4);
      const uint32_t b = 8 - base >= 0 ? hv << (8 - base) : hv >> (base - 8);
      const uint32_t v = ((w[j] >> (4 * H)) & 0x0F0F0F0Fu) | (a & 0x00300030u) | (b & 0x30003000u);
      q[j] = (v ^ 0x20202020u) | ((~v & 0x20202020u) * 6u);
    }
  }
  static __device__ __forceinline__ void decode(const typename F::Raw &raw, int r, uint32_t (&q)[8], const uint32_t *,
                                                const Aux &, int) {
    if (r == 0)
      decode_run<0>(raw, q);
    else
      decode_run<1>(raw, q);
  }
};

/* Q5_0 rows: 32-value blocks; byte j of a word = value j, low 4 bits from qs (values 16 .. 31: the high halves),
   the fifth from qh; q - 16 as a signed byte. */
template <class F>
struct I8<F, std::enable_if_t<std::is_same<GQ5_0, F>::value>> : I8Base {
  static __device__ __forceinline__ void scales(const typename F::Raw &raw, int, float (&s)[2][1], float (&mn)[2][1]) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      s[r][0] = h2f(raw.d[r]);
      mn[r][0] = 0.0f;
    }
  }
  static __device__ __forceinline__ void decode(const typename F::Raw &raw, int r, uint32_t (&q)[8], const uint32_t *,
                                                const Aux &, int) {
    const uint32_t qh = raw.qh[r];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const uint32_t lo = (raw.q[r][w] & 0x0F0F0F0Fu) | ((((qh >> (4 * w)) & 15u) * 0x00204081u & 0x01010101u) << 4);
      const uint32_t hi =
          ((raw.q[r][w] >> 4) & 0x0F0F0F0Fu) | ((((qh >> (16 + 4 * w)) & 15u) * 0x00204081u & 0x01010101u) << 4);
      q[w] = (lo ^ 0x10101010u) | ((~lo & 0x10101010u) * 14u);
      q[4 + w] = (hi ^ 0x10101010u) | ((~hi & 0x10101010u) * 14u);
    }
  }
};

/* IQ2_XS: grid (1024 words), then the ksigns masks; 9-bit index and 7-bit sign index per 8 values; 16-value
   scales. */
template <class F>
struct I8<F, std::enable_if_t<std::is_base_of<GIQ2_XS, F>::value>> : I8Base {
  static constexpr int kS = 2, kTab = 1024;
  template <int THREADS>
  static __device__ __forceinline__ void tables(uint32_t *t, int tid) {
    stage_grid<THREADS, 1024>(t, F::grid_src(), tid);
  }
  static __device__ __forceinline__ void scales(const typename F::Raw &raw, int, float (&s)[2][2], float (&mn)[2][2]) {
    F::scales(raw, typename F::Lane{0}, s, mn);
  }
  static __device__ __forceinline__ void decode(const typename F::Raw &raw, int r, uint32_t (&q)[8], const uint32_t *t,
                                                const Aux &, int) {
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const uint32_t v = (raw.q[2 * r + (g >> 1)] >> (16 * (g & 1))) & 0xffff;
      const uint2 gv = reinterpret_cast<const uint2 *>(t)[v & 511];
      const uint2 m = sign_mask8(ksigns(v >> 9));
      q[2 * g] = sign_bytes(gv.x, m.x);
      q[2 * g + 1] = sign_bytes(gv.y, m.y);
    }
  }
};

/* IQ2_S: grid (2048 words), then the masks of the 256 sign bytes; 16-value scales. */
template <class F>
struct I8<F, std::enable_if_t<std::is_base_of<GIQ2_S, F>::value>> : I8Base {
  static constexpr int kS = 2, kTab = 2048;
  template <int THREADS>
  static __device__ __forceinline__ void tables(uint32_t *t, int tid) {
    stage_grid<THREADS, 2048>(t, F::grid_src(), tid);
  }
  static __device__ __forceinline__ void scales(const typename F::Raw &raw, int, float (&s)[2][2], float (&mn)[2][2]) {
    F::scales(raw, typename F::Lane{0}, s, mn);
  }
  static __device__ __forceinline__ void decode(const typename F::Raw &raw, int r, uint32_t (&q)[8], const uint32_t *t,
                                                const Aux &, int) {
    const uint32_t qh = raw.qh >> (8 * r);
    const uint32_t h = (((qh & 0x33u) * 0x00001001u) & 0x00030003u) | (((qh & 0xccu) * 0x00040040u) & 0x03000300u);
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const uint32_t off = __byte_perm(raw.idx[r], h, (g & 2) ? 0x7362 : 0x5140) << 3;
      const uint2 gv = grid_at<uint2>(t, (g & 1) ? off >> 16 : off & 0xffff);
      const uint2 m = sign_mask8((raw.sg[r] >> (8 * g)) & 0xff);
      q[2 * g] = sign_bytes(gv.x, m.x);
      q[2 * g + 1] = sign_bytes(gv.y, m.y);
    }
  }
};

/* IQ3_XXS: grid (256 words, 4 values each), then the ksigns masks. */
template <class F>
struct I8<F, std::enable_if_t<std::is_base_of<GIQ3_XXS, F>::value>> : I8Base {
  static constexpr int kTab = 256;
  template <int THREADS>
  static __device__ __forceinline__ void tables(uint32_t *t, int tid) {
    stage_grid<THREADS, 256>(t, F::grid_src(), tid);
  }
  static __device__ __forceinline__ void scales(const typename F::Raw &raw, int, float (&s)[2][1], float (&mn)[2][1]) {
    F::scales(raw, typename F::Lane{0}, s, mn);
  }
  static __device__ __forceinline__ void decode(const typename F::Raw &raw, int r, uint32_t (&q)[8], const uint32_t *t,
                                                const Aux &, int) {
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const uint2 m = sign_mask8(ksigns((raw.aux[r] >> (7 * g)) & 127));
      const uint32_t word = raw.q[2 * r + (g >> 1)] >> (16 * (g & 1));
      q[2 * g] = sign_bytes(t[word & 0xff], m.x);
      q[2 * g + 1] = sign_bytes(t[(word >> 8) & 0xff], m.y);
    }
  }
};

/* IQ1_S: grid (2048 words of 8 nibbles); the delta per run. */
template <class F>
struct I8<F, std::enable_if_t<std::is_base_of<GIQ1_S, F>::value>> : I8Base {
  static constexpr int kTab = 2048;
  template <int THREADS>
  static __device__ __forceinline__ void tables(uint32_t *t, int tid) {
    stage_grid<THREADS, 2048>(t, F::grid_src(), tid);
  }
  static __device__ __forceinline__ void scales(const typename F::Raw &raw, int, float (&s)[2][1], float (&mn)[2][1]) {
    F::scales(raw, typename F::Lane{0}, s, mn);
  }
  static __device__ __forceinline__ void decode(const typename F::Raw &raw, int r, uint32_t (&q)[8], const uint32_t *t,
                                                const Aux &, int) {
    const uint32_t qh = raw.h[0] >> (16 * r);
    const uint32_t c = (qh & 0x8000) ? 0x09090909u : 0x07070707u;
    const uint32_t h = (((qh & 0x1c7u) * 0x00000401u) & 0x00070007u) | (((qh & 0xe38u) * 0x00008020u) & 0x07000700u);
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const uint32_t at = __byte_perm(raw.q[r], h, (g & 2) ? 0x7362 : 0x5140) << 2;
      const uint32_t gw = grid_at<uint32_t>(t, (g & 1) ? at >> 16 : at & 0xffff);
      q[2 * g] = iq1_bytes(gw << 3, c);
      q[2 * g + 1] = iq1_bytes(gw >> 1, c);
    }
  }
};

/* IQ1_M: as IQ1_S with the delta per 8 values and 16-value scales. */
template <class F>
struct I8<F, std::enable_if_t<std::is_base_of<GIQ1_M, F>::value>> : I8Base {
  static constexpr int kS = 2, kTab = 2048;
  template <int THREADS>
  static __device__ __forceinline__ void tables(uint32_t *t, int tid) {
    stage_grid<THREADS, 2048>(t, F::grid_src(), tid);
  }
  static __device__ __forceinline__ void scales(const typename F::Raw &raw, int p, float (&s)[2][2],
                                                float (&mn)[2][2]) {
    F::scales(raw, typename F::Lane{p}, s, mn);
  }
  static __device__ __forceinline__ void decode(const typename F::Raw &raw, int r, uint32_t (&q)[8], const uint32_t *t,
                                                const Aux &, int) {
    const uint32_t qs = r ? raw.q.y : raw.q.x, qh2 = raw.qh >> (16 * r);
    const uint32_t hp = __byte_perm(qh2, 0, 0x4140);
    const uint32_t h = (hp & 0x00070007u) | ((hp << 4) & 0x07000700u);
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const uint32_t at = __byte_perm(qs, h, (g & 2) ? 0x7362 : 0x5140) << 2;
      const uint32_t c = (qh2 & (0x8u << (4 * g))) ? 0x09090909u : 0x07070707u;
      const uint32_t gw = grid_at<uint32_t>(t, (g & 1) ? at >> 16 : at & 0xffff);
      q[2 * g] = iq1_bytes(gw << 3, c);
      q[2 * g + 1] = iq1_bytes(gw >> 1, c);
    }
  }
};

/* Q5_K tiles (Q5_KT): as Q4_KT with the fifth bit of each value from qh (bit 2 p + r of each byte). */
template <class F>
struct I8<F, std::enable_if_t<std::is_base_of<GQ5_K, F>::value>> : I8Base {
  static constexpr bool kUnsigned = true, kMin = true;
  static constexpr uint32_t kXPerm = is_tiled<F>::value ? 0x3120 : 0x3210;

  static __device__ __forceinline__ void scales(const typename F::Raw &raw, int p, float (&s)[2][1],
                                                float (&mn)[2][1]) {
    I8<GQ4_KT>::scales(GQ4_K::Raw{raw.hdr, raw.q0, raw.q1}, p, s, mn);
  }
  static __device__ __forceinline__ void decode(const typename F::Raw &raw, int r, uint32_t (&q)[8], const uint32_t *,
                                                const Aux &a, int p) {
    const uint32_t w[8] = {raw.q0.x, raw.q0.y, raw.q0.z, raw.q0.w, raw.q1.x, raw.q1.y, raw.q1.z, raw.q1.w};
    const uint32_t hb[8] = {raw.h0.x, raw.h0.y, raw.h0.z, raw.h0.w, raw.h1.x, raw.h1.y, raw.h1.z, raw.h1.w};
    const int sh = 2 * p + r;
    (void)a;
#pragma unroll
    for (int j = 0; j < 8; ++j) q[j] = ((w[j] >> (4 * r)) & 0x0F0F0F0Fu) | (((hb[j] >> sh) & 0x01010101u) << 4);
  }
};

/* Bytes per staged step of an activation row: 4 units of 80 bytes (unit p: its 64 int8 values, then d of runs 0
   and 1, with a min d * sum after each d). 80-byte units: the 4 quad pairs read 4 different bank groups. */
constexpr int kI8Step = 320;

/* Rounds the 8 FP16 values v of a uint4 to Q8_1 (the 4 lanes xor 1, 2 hold the run of 32): d = amax / 127,
   q = round(v * (1 / d)) (as seventy_gguf_q8_1); returns the two words of int8 (bytes in the order kXPerm), d and the
   run's sum. */
template <uint32_t kXPerm>
__device__ __forceinline__ uint2 q8_words(const uint4 v, float &d, int &sum) {
  const uint32_t hv[4] = {v.x, v.y, v.z, v.w};
  float f[8];
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const float2 t = __half22float2(*reinterpret_cast<const __half2 *>(&hv[e]));
    f[2 * e] = t.x;
    f[2 * e + 1] = t.y;
  }
  float amax = 0.0f;
#pragma unroll
  for (int e = 0; e < 8; ++e) amax = fmaxf(amax, fabsf(f[e]));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  d = amax / 127.0f;
  const float id = amax == 0.0f ? 0.0f : 1.0f / d;
  int qv[8];
  sum = 0;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    qv[e] = static_cast<int>(roundf(f[e] * id));
    sum += qv[e];
  }
  sum += __shfl_xor_sync(0xffffffffu, sum, 1);
  sum += __shfl_xor_sync(0xffffffffu, sum, 2);
  const uint32_t w0 = __byte_perm(__byte_perm(qv[0], qv[1], 0x0040), __byte_perm(qv[2], qv[3], 0x0040), 0x5410);
  const uint32_t w1 = __byte_perm(__byte_perm(qv[4], qv[5], 0x0040), __byte_perm(qv[6], qv[7], 0x0040), 0x5410);
  return make_uint2(__byte_perm(w0, 0, kXPerm), __byte_perm(w1, 0, kXPerm));
}

/* Writes the int8 words, d and (with a min) d * sum of the 8 values j of a row (8 j .. 8 j + 7) into the row's staged
   steps at base (kI8Step bytes per step; unit u: 64 values, then d and d * sum per run). */
template <class I>
__device__ __forceinline__ void q8_store(uint8_t *base, int j, uint2 w, float d, int sum) {
  const int b = j >> 5, vs = 8 * (j & 31);
  const int u = I::kQ6 ? 2 * (vs >> 7) + ((vs >> 5) & 1) : vs >> 6;
  const int rr = I::kQ6 ? (vs >> 6) & 1 : (vs >> 5) & 1;
  uint8_t *ub = base + b * 320 + 80 * u;
  *reinterpret_cast<uint2 *>(ub + 32 * rr + (vs & 31)) = w;
  if ((j & 3) == 0) {
    const float dh = __half2float(__float2half_rn(d));
    float *sc = reinterpret_cast<float *>(ub + 64);
    if constexpr (I::kMin) {
      sc[2 * rr] = dh;
      sc[2 * rr + 1] = __half2float(__float2half_rn(d * static_cast<float>(sum)));
    } else {
      sc[rr] = dh;
    }
  }
}

/* Stages the activation rows of a slot (x rows xl of lanes 0 .. m - 1) in shared memory as int8: m rows of pitch
   bytes, kI8Step per step, each run of 32 values rounded to Q8_1 (q8_words). */
template <class I, int kThreads>
__device__ __forceinline__ void i8_stage(uint8_t *xs, const uint4 *xg, int kx, int pitch, int m, int xl, int tid,
                                         int lane) {
  const int units = m * kx;
  for (int q0 = tid - lane; q0 < units; q0 += kThreads) {
    const int q = q0 + lane, cr = min(q / kx, 7), j = q - cr * kx;
    const int xrow = __shfl_sync(0xffffffffu, xl, cr);
    float d;
    int sum;
    const uint2 w = q8_words<I::kXPerm>(
        q < units ? __ldg(xg + static_cast<int64_t>(xrow) * kx + j) : make_uint4(0, 0, 0, 0), d, sum);
    if (q < units) q8_store<I>(xs + cr * pitch, j, w, d, sum);
  }
}

/* tot[c] += the products of unit p (64 values, two runs) of a weight row (raw) with the staged rows c < M (xb: the
   unit in row 0, pitch bytes per row): each value decoded once to int8, 4-way int8 dot products per pair, the run
   scales in FP32 (the d of x as FP16, as Q8_1). on: false for a unit past the end of the row. */
template <class F, int M>
__device__ __forceinline__ void i8_unit(const typename F::Raw &raw, int p, const uint8_t *xb, int pitch,
                                        const uint32_t *tab, const typename I8<F>::Aux &aux, bool on,
                                        float (&tot)[M]) {
  using I = I8<F>;
  constexpr int S = I::kS;
  float s[2][S], mn[2][S];
  I::scales(raw, p, s, mn);
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    uint32_t qw[8];
    I::decode(raw, r, qw, tab, aux, p);
    int si[M];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (S == 2 || h == 0) {
#pragma unroll
        for (int c = 0; c < M; ++c) si[c] = 0;
      }
#pragma unroll
      for (int c = 0; c < M; ++c) {
        const uint4 xv = *reinterpret_cast<const uint4 *>(xb + c * pitch + 32 * r + 16 * h);
        const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          if constexpr (I::kUnsigned)
            si[c] = dp4a_us(qw[4 * h + w], xw[w], si[c]);
          else
            si[c] = dp4a_ss(qw[4 * h + w], xw[w], si[c]);
        }
      }
      if (S == 2 || h == 1) {
#pragma unroll
        for (int c = 0; c < M; ++c) {
          if constexpr (I::kMin) {
            const float2 sv = *reinterpret_cast<const float2 *>(xb + c * pitch + 64 + 8 * r);
            if (on)
              tot[c] = fmaf(-mn[r][0], sv.y, fmaf(static_cast<float>(si[c]), s[r][S == 2 ? h : 0] * sv.x, tot[c]));
          } else {
            const float sv = *reinterpret_cast<const float *>(xb + c * pitch + 64 + 4 * r);
            if (on) tot[c] = fmaf(static_cast<float>(si[c]), s[r][S == 2 ? h : 0] * sv, tot[c]);
          }
        }
      }
    }
  }
}

/* Stores the sum v of pair c of a slot (pair order[start + c]) for weight row wr, as gguf_gemv_kernel. */
__device__ __forceinline__ void i8_out(void *out, int out_ld, int n, const int32_t *order, int start, int c, int wr,
                                       float v, const float *pair_weight, int compact) {
  const int pr = order[start + c];
  const int64_t orow = (compact & 2) ? start + c : pr;
  if (pair_weight != nullptr)
    static_cast<float *>(out)[orow * n + wr] = v * pair_weight[pr];
  else if (compact & 4)
    static_cast<float *>(out)[orow * out_ld + wr] = v;
  else
    static_cast<half *>(out)[orow * out_ld + wr] = __float2half_rn(v);
}

/* Calls f with std::integral_constant<int, m> for the m = 1 .. 8 pairs of a slot. */
template <class Fn>
__device__ __forceinline__ void i8_pairs(int m, Fn &&f) {
  switch (m) {
    case 1: f(std::integral_constant<int, 1>{}); break;
    case 2: f(std::integral_constant<int, 2>{}); break;
    case 3: f(std::integral_constant<int, 3>{}); break;
    case 4: f(std::integral_constant<int, 4>{}); break;
    case 5: f(std::integral_constant<int, 5>{}); break;
    case 6: f(std::integral_constant<int, 6>{}); break;
    case 7: f(std::integral_constant<int, 7>{}); break;
    default: f(std::integral_constant<int, 8>{}); break;
  }
}

/*
 * gguf_i8_tiles_kernel<F>: the int8 products of a plan (slots of up to 8 pairs) with the work split of
 * gguf_iq_kernel: warp g of the 8 warps of a block takes tiles of 8 rows (rows bx * 64 * tiles + 64 t + 8 g + i,
 * t < tiles, in turn), all steps of each, lane (p, i) row i and unit p of each step. The next weight step loads
 * during the current one (also across tiles, and the first step of the next slot at the end of a slot).
 */
template <class F>
__global__ void __launch_bounds__(256, 2) gguf_i8_tiles_kernel(
    void *out, int out_ld, const half *x, int row_div, int k, int n, const uint8_t *const *wptrs,
    const uint8_t *wbase, int64_t w_stride, const int32_t *order, const int32_t *slot_expert,
    const int32_t *slot_start, const int32_t *slot_count, const int32_t *num_slots, const float *pair_weight,
    int compact, int tiles) {
  using I = I8<F>;
  __shared__ __align__(16) uint32_t tab[I::kTab > 0 ? I::kTab : 4];
  extern __shared__ uint4 i8_xs[];
  uint8_t *xs = reinterpret_cast<uint8_t *>(i8_xs);
  const int live = *num_slots;
  if (blockIdx.y >= live) return;
  const int tid = threadIdx.x, lane = tid & 31, gi = tid >> 5;
  const int p = (lane >> 2) & 3, i = (lane & 3) + 4 * (lane >> 4);
  I::template tables<256>(tab, tid);
  const typename F::Lane L = F::lane(p);
  const typename I::Aux aux = I::aux(p);
  const int steps = (k + 255) / 256, pitch = steps * kI8Step, kx = k / 8, total = tiles * steps;
  const bool tail_on = p < ((k & 255) ? (k & 255) / 64 : 4);
  const int rbase = blockIdx.x * 64 * tiles + 8 * gi;
  const uint8_t *wexp;
  auto set_slot = [&](int slot) {
    const int e = slot_expert[slot];
    wexp = wptrs != nullptr ? wptrs[e] : wbase + static_cast<int64_t>(e) * w_stride;
  };
  auto tile_row = [&](int t) { return format_row<F>(wexp, min(rbase + 64 * t + i, n - 1), k); };
  auto load = [&](const uint8_t *rw, int b, typename F::Raw &raw) {
    if (b < steps - 1 || tail_on) raw = format_load<F>(rw, b, L, k);
  };
  typename F::Raw raw0, raw1;
  set_slot(blockIdx.y);
  load(tile_row(0), 0, raw0);
  for (int slot = blockIdx.y; slot < live; slot += gridDim.y) {
    const int start = slot_start[slot], m = min(slot_count[slot], 8);
    const int xl = lane < m ? ((compact & 1) ? start + lane : order[start + lane] / row_div) : 0;
    i8_stage<I, 256>(xs, reinterpret_cast<const uint4 *>(x), kx, pitch, m, xl, tid, lane);
    __syncthreads();
    i8_pairs(m, [&](auto mc) {
      constexpr int M = decltype(mc)::value;
      float tot[M];
#pragma unroll
      for (int c = 0; c < M; ++c) tot[c] = 0.0f;
      int t = 0, b = 0;
      const uint8_t *rw = tile_row(0);
      auto step = [&](const typename F::Raw &raw, typename F::Raw &next) {
        int bn = b + 1;
        const uint8_t *rn = rw;
        if (bn == steps) {
          bn = 0;
          if (t + 1 < tiles) rn = tile_row(t + 1);
        }
        if (bn > 0 || t + 1 < tiles) load(rn, bn, next);
        i8_unit<F, M>(raw, p, xs + b * kI8Step + 80 * p, pitch, tab, aux,
                      F::kValues != 32 || b < steps - 1 || tail_on, tot);
        if (bn == 0) {
          const int wr = rbase + 64 * t + i;
#pragma unroll
          for (int c = 0; c < M; ++c) {
            float v = tot[c];
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            tot[c] = 0.0f;
            if (p == 0 && wr < n) i8_out(out, out_ld, n, order, start, c, wr, v, pair_weight, compact);
          }
          ++t;
        }
        b = bn;
        rw = rn;
      };
      for (int v = 0; v < total; v += 2) {
        step(raw0, raw1);
        if (v + 1 < total) step(raw1, raw0);
      }
    });
    if (slot + gridDim.y < live) {
      set_slot(slot + gridDim.y);
      load(tile_row(0), 0, raw0);
    }
    __syncthreads();
  }
}

/*
 * gguf_i8_rows_kernel<F, W, PF>: the int8 products of a plan with one weight row per lane: lane l of a warp takes
 * row 32 g + l of row group g (8 / W groups of 32 rows per block), warp w of a group the units v = 4 b + p = w,
 * w + W, ... of the row, so all lanes of a warp read the same staged activations. PF units load ahead of the
 * current one. The W warps of a group add their sums in shared memory.
 */
template <class F, int W, int PF>
__global__ void __launch_bounds__(256, 2) gguf_i8_rows_kernel(
    void *out, int out_ld, const half *x, int row_div, int k, int n, const uint8_t *const *wptrs,
    const uint8_t *wbase, int64_t w_stride, const int32_t *order, const int32_t *slot_expert,
    const int32_t *slot_start, const int32_t *slot_count, const int32_t *num_slots, const float *pair_weight,
    int compact) {
  using I = I8<F>;
  constexpr int kGroups = 8 / W;
  __shared__ __align__(16) uint32_t tab[I::kTab > 0 ? I::kTab : 4];
  __shared__ float part[W > 1 ? W - 1 : 1][W > 1 ? kGroups : 1][8][32];
  extern __shared__ uint4 i8_xs[];
  uint8_t *xs = reinterpret_cast<uint8_t *>(i8_xs);
  const int live = *num_slots;
  if (blockIdx.y >= live) return;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, g = wid / W, wk = wid % W;
  I::template tables<256>(tab, tid);
  const typename I::Aux aux = I::aux(0);
  const int steps = (k + 255) / 256, pitch = steps * kI8Step, kx = k / 8;
  const int units = 4 * (steps - 1) + ((k & 255) ? (k & 255) / 64 : 4);
  const int r = (blockIdx.x * kGroups + g) * 32 + lane;
  const uint8_t *row;
  auto set_slot = [&](int slot) {
    const int e = slot_expert[slot];
    row = format_row<F>(wptrs != nullptr ? wptrs[e] : wbase + static_cast<int64_t>(e) * w_stride, min(r, n - 1), k);
  };
  auto load = [&](int v, typename F::Raw &raw) { raw = format_load<F>(row, v >> 2, F::lane(v & 3), k); };
  typename F::Raw raw0, raw1, raw2;
  auto first = [&]() {
    if (wk < units) load(wk, raw0);
    if (PF == 2 && wk + W < units) load(wk + W, raw1);
  };
  set_slot(blockIdx.y);
  first();
  for (int slot = blockIdx.y; slot < live; slot += gridDim.y) {
    const int start = slot_start[slot], m = min(slot_count[slot], 8);
    const int xl = lane < m ? ((compact & 1) ? start + lane : order[start + lane] / row_div) : 0;
    i8_stage<I, 256>(xs, reinterpret_cast<const uint4 *>(x), kx, pitch, m, xl, tid, lane);
    __syncthreads();
    i8_pairs(m, [&](auto mc) {
      constexpr int M = decltype(mc)::value;
      float tot[M];
#pragma unroll
      for (int c = 0; c < M; ++c) tot[c] = 0.0f;
      auto unit = [&](const typename F::Raw &raw, typename F::Raw &next, int v) {
        if (v + PF * W < units) load(v + PF * W, next);
        i8_unit<F, M>(raw, v & 3, xs + (v >> 2) * kI8Step + 80 * (v & 3), pitch, tab, aux, true, tot);
      };
      if constexpr (PF == 1) {
        for (int v = wk; v < units; v += 2 * W) {
          unit(raw0, raw1, v);
          if (v + W < units) unit(raw1, raw0, v + W);
        }
      } else {
        for (int v = wk; v < units; v += 3 * W) {
          unit(raw0, raw2, v);
          if (v + W < units) unit(raw1, raw0, v + W);
          if (v + 2 * W < units) unit(raw2, raw1, v + 2 * W);
        }
      }
      if (W > 1 && wk > 0) {
#pragma unroll
        for (int c = 0; c < M; ++c) part[wk - 1][g][c][lane] = tot[c];
      }
      if (W > 1) __syncthreads();
      if (wk == 0 && r < n) {
#pragma unroll
        for (int c = 0; c < M; ++c) {
          float v = tot[c];
#pragma unroll
          for (int q = 0; q < W - 1; ++q) v += part[q][g][c][lane];
          i8_out(out, out_ld, n, order, start, c, r, v, pair_weight, compact);
        }
      }
    });
    __syncthreads();
    if (slot + gridDim.y < live) {
      set_slot(slot + gridDim.y);
      first();
    }
  }
}

/* Launches gguf_i8_rows_kernel<F, W, PF> (the shared memory carveout at its maximum once). */
template <class F, int W, int PF>
void i8_rows_launch(dim3 grid, size_t smem, void *out, int out_ld, const half *x, int row_div, int k, int n,
                    const uint8_t *const *wptrs, const uint8_t *wbase, int64_t w_stride, const int32_t *order,
                    const int32_t *slot_expert, const int32_t *slot_start, const int32_t *slot_count,
                    const int32_t *num_slots, const float *pair_weight, int compact, cudaStream_t stream) {
  static const cudaError_t attr =
      cudaFuncSetAttribute(gguf_i8_rows_kernel<F, W, PF>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)attr;
  gguf_i8_rows_kernel<F, W, PF><<<grid, 256, smem, stream>>>(out, out_ld, x, row_div, k, n, wptrs, wbase, w_stride,
                                                             order, slot_expert, slot_start, slot_count, num_slots,
                                                             pair_weight, compact);
}

/*
 * The int8 products of a plan for layout F with config cfg (seventy_gguf_gemv: compact >> 16): bit 1 the kernel (0:
 * gguf_i8_rows_kernel, 1: gguf_i8_tiles_kernel), bits 2 .. 3 log2 of its W or tiles (1 .. 8), bit 4 two units in
 * flight (rows kernel). Returns false when the kernel does not take k or the staged rows do not fit 48 KB of shared
 * memory (the exact products run instead).
 */
template <class F>
bool i8_products(int cfg, void *out, int out_ld, const half *x, int row_div, int k, int n,
                 const uint8_t *const *wptrs, const uint8_t *wbase, int64_t w_stride, const int32_t *order,
                 const int32_t *slot_expert, const int32_t *slot_start, const int32_t *slot_count,
                 const int32_t *num_slots, int max_slots, const float *pair_weight, int compact, cudaStream_t stream) {
  using I = I8<F>;
  if (k % 64 || (k % 256 && F::kValues != 32)) return false;
  const int lg = (cfg >> 2) & 3, wt = 1 << lg;
  const bool tiles = cfg & 2, pf = cfg & 16;
  const size_t smem = static_cast<size_t>(8) * ((k + 255) / 256) * kI8Step;
  const size_t fixed = sizeof(uint32_t) * I::kTab + (tiles ? 0 : 1024 * (wt > 1 ? (wt - 1) * (8 / wt) : 1));
  if (smem + fixed > 48 * 1024) return false;
  const int rows = tiles ? 64 * wt : 256 / wt;
  const int columns = (n + rows - 1) / rows;
  const dim3 grid(columns, planned_rows(max_slots, columns));
  if (tiles) {
    static const cudaError_t attr =
        cudaFuncSetAttribute(gguf_i8_tiles_kernel<F>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)attr;
    gguf_i8_tiles_kernel<F><<<grid, 256, smem, stream>>>(out, out_ld, x, row_div, k, n, wptrs, wbase, w_stride, order,
                                                         slot_expert, slot_start, slot_count, num_slots, pair_weight,
                                                         compact, wt);
    return true;
  }
#define SEVENTY_I8_ROWS(WW, PP)                                                                                 \
  i8_rows_launch<F, WW, PP>(grid, smem, out, out_ld, x, row_div, k, n, wptrs, wbase, w_stride, order, slot_expert, \
                            slot_start, slot_count, num_slots, pair_weight, compact, stream)
  if (pf) {
    if (lg == 0)
      SEVENTY_I8_ROWS(1, 2);
    else if (lg == 1)
      SEVENTY_I8_ROWS(2, 2);
    else if (lg == 2)
      SEVENTY_I8_ROWS(4, 2);
    else
      SEVENTY_I8_ROWS(8, 2);
  } else {
    if (lg == 0)
      SEVENTY_I8_ROWS(1, 1);
    else if (lg == 1)
      SEVENTY_I8_ROWS(2, 1);
    else if (lg == 2)
      SEVENTY_I8_ROWS(4, 1);
    else
      SEVENTY_I8_ROWS(8, 1);
  }
#undef SEVENTY_I8_ROWS
  return true;
}

/* 16 bytes from global memory, not reordered by the compiler (a plain load can move to its first use). */
__device__ __forceinline__ uint4 q2p_ld16(const uint8_t *p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint32_t q2p_ld2(const uint8_t *p) {
  uint16_t v;
  asm volatile("ld.global.nc.u16 %0, [%1];\n" : "=h"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ uint2 q2p_ld8(const uint8_t *p) {
  uint2 v;
  asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}
__device__ __forceinline__ uint32_t q2p_ld4(const uint8_t *p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ uint4 q2p_lds16(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
__device__ __forceinline__ void q2p_sts16(uint32_t a, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

/* Values 4 q .. 4 q + 3 of a Q2_0 run (32 values in the words w0 = values 0 .. 15, w1 = 16 .. 31) as the A fragment
   of GQ2_0::decode (exact FP16 q - 1): the byte at positions 0 and 2, each field ORed into an FP16 whose unit is the
   field's lowest bit, less that FP16 + 1. */
__device__ __forceinline__ void q2p_decode(uint32_t word, int b, uint32_t &a0, uint32_t &a1) {
  const uint32_t x = __byte_perm(word, 0, 0x4040 | (b * 0x0101));
  a0 = hsub2_bits((x & 0x000C0003u) | 0x5C006400u, 0x5C046401u);
  a1 = hsub2_bits((x & 0x00C00030u) | 0x4C005400u, 0x4C405410u);
}


/*
 * Q2_0P dense product: the sums of gguf_gemv_kernel<GQ2_0P, NT, 1, .., 4, ..> bit for bit (16 FP32 chains per output:
 * chain c adds the 64-value blocks j = c mod 16 in order, each run of 32 values as 8 chained mma.m8n8k4 from zero
 * times d with fmaf; the chains of one warp of that kernel added in quad-pair order, the 4 warps in order), in a
 * shape for many activation rows: 16 / CW warps, warp v holds chains CW v .. CW v + CW - 1, quad-pair p weight rows
 * 8 p .. 8 p + 7 of the block's 32, so the 4 quad-pairs of a warp share the activations (shared-memory broadcast).
 * The activation rows are staged in chunks of CR runs (u = 2 s + r: run r of step s, the 16 blocks 16 s .. 16 s + 15),
 * double buffered; the weights of the next chunk load at the top of each chunk. At the end the chains go to shared
 * memory ([chain][activation row][weight row], pitch 33) and add in the order of gguf_gemv_kernel: per warp of that
 * kernel (t0 + t1) + (t2 + t3), its 4 warps in order. k: a multiple of 1024; m: 1 .. MR rows (MR <= 8 NT).
 */
template <int NT, int CR, int MR, int CW, int MINB>
__global__ void __launch_bounds__(512 / CW, MINB) gguf_q2p_kernel(void *out, int out_ld, const half *x, int k, int n,
                                                               int m, const uint8_t *w, int fp32) {
  extern __shared__ __align__(16) uint4 q2p_sm[];
  constexpr int kThreads = 512 / CW;
  constexpr int kSteps = CR >= 2 ? CR / 2 : 1;
  constexpr int kPitch = CR * 1024 + 16;
  constexpr int kPieces = 64 * CR;
  constexpr int kStage = (MR * kPieces + kThreads - 1) / kThreads;
  const int lane = threadIdx.x & 31, v = threadIdx.x >> 5;
  const int p = (lane >> 2) & 3, i = (lane & 3) + 4 * (lane >> 4);
  const int ra = (i & 1) + 4 * (i >> 2);
  const int src0 = (ra & 3) + 4 * p + 16 * (ra >> 2), src1 = ((ra + 2) & 3) + 4 * p + 16 * ((ra + 2) >> 2);
  const int nb = k / 64, steps = k / 1024, runs = 2 * steps;
  const int chunks = (runs + CR - 1) / CR;
  const int row0 = blockIdx.x * 32;
  const uint8_t *wrow = w + static_cast<int64_t>(min(row0 + 8 * p + i, n - 1)) * GQ2_0P::row_bytes(k) + 16 * CW * v;
  const uint8_t *drow = w + static_cast<int64_t>(min(row0 + 8 * p + i, n - 1)) * GQ2_0P::row_bytes(k) + nb * 16 +
                        2 * CW * v;
  const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(q2p_sm));
  const uint32_t buf_bytes = m * kPitch;
  uint32_t xrow[NT];
#pragma unroll
  for (int t = 0; t < NT; ++t) xrow[t] = sbase + ((8 * t + i) % m) * kPitch;

  static_assert(kThreads % kPieces == 0 || kPieces % kThreads == 0, "staging split");
  constexpr int kRowStep = kThreads % kPieces == 0 ? kThreads / kPieces : 0;
  constexpr int kPerRow = kPieces % kThreads == 0 ? kPieces / kThreads : 1;
  const int srow = kRowStep ? static_cast<int>(threadIdx.x) / kPieces : 0;
  const int spc = kRowStep ? static_cast<int>(threadIdx.x) % kPieces : static_cast<int>(threadIdx.x);
  const half *sg0 = x + static_cast<int64_t>(srow) * k;
  const uint32_t ss0 = srow * kPitch;
  auto piece_row = [&](int e) { return kRowStep ? srow + kRowStep * e : e / kPerRow; };
  auto piece_pc = [&](int e) { return kRowStep ? spc : spc + kThreads * (e % kPerRow); };
  auto piece_vo = [&](int pc) { return CR >= 2 ? 8 * pc : 64 * (pc >> 2) + 8 * (pc & 3); };
  uint4 stage[kStage];
  auto stage_load = [&](int g) {
    const int delta = CR >= 2 ? 512 * CR * g : 1024 * (g >> 1) + 32 * (g & 1);
    const int lim = k - delta;
#pragma unroll
    for (int e = 0; e < kStage; ++e) {
      const int row = piece_row(e), vo = piece_vo(piece_pc(e));
      if (row < m && (CR < 2 || vo < lim))
        stage[e] = q2p_ld16(reinterpret_cast<const uint8_t *>(
            (kRowStep ? sg0 + static_cast<int64_t>(kRowStep * e) * k : x + static_cast<int64_t>(row) * k) + vo +
            delta));
    }
  };
  auto stage_store = [&](uint32_t off) {
#pragma unroll
    for (int e = 0; e < kStage; ++e) {
      const int row = piece_row(e);
      if (row < m) q2p_sts16(sbase + off + (kRowStep ? ss0 + kRowStep * e * kPitch : row * kPitch) + 16 * piece_pc(e),
                             stage[e]);
    }
  };

  uint4 wq[kSteps][CW], wqn[kSteps][CW];
  uint32_t wd[kSteps][CW], wdn[kSteps][CW];
  auto weights_load = [&](int g, uint4 (&q)[kSteps][CW], uint32_t (&d)[kSteps][CW]) {
#pragma unroll
    for (int e = 0; e < kSteps; ++e) {
      const int s = CR >= 2 ? kSteps * g + e : g >> 1;
      if (s < steps) {
#pragma unroll
        for (int h = 0; h < CW; ++h) q[e][h] = q2p_ld16(wrow + 256 * s + 16 * h);
        if (CW == 4) {
          const uint2 dd = q2p_ld8(drow + 32 * s);
          d[e][0] = dd.x;
          d[e][CW / 2] = dd.y;
        } else if (CW == 2) {
          d[e][0] = q2p_ld4(drow + 32 * s);
        } else {
          d[e][0] = q2p_ld2(drow + 32 * s);
        }
      }
    }
  };

  float tot[CW][NT][8];
#pragma unroll
  for (int h = 0; h < CW; ++h)
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
      for (int j = 0; j < 8; ++j) tot[h][t][j] = 0.0f;

  weights_load(0, wq, wd);
  stage_load(0);
  stage_store(0);
  __syncthreads();
  for (int g = 0; g < chunks; ++g) {
    const uint32_t boff = (g & 1) * buf_bytes;
    const bool more = g + 1 < chunks;
    const bool new_w = CR >= 2 || (g & 1);
    if (more) {
      stage_load(g + 1);
      if (new_w) weights_load(g + 1, wqn, wdn);
    }
#pragma unroll
    for (int uu = 0; uu < CR; ++uu) {
      const int u = CR * g + uu;
      if (u < runs) {
        const int r = u & 1, e = CR >= 2 ? uu >> 1 : 0;
#pragma unroll
        for (int h = 0; h < CW; ++h) {
          const int c = CW * v + h;
          const float sc = h2f(CW == 1 ? wd[e][0] : (wd[e][h & ~1] >> (16 * (h & 1))));
          const float s0 = __shfl_sync(0xffffffffu, sc, src0), s1 = __shfl_sync(0xffffffffu, sc, src1);
          const uint32_t off = boff + (CR >= 2 ? 2048 * (uu >> 1) + 128 * c + 64 * r : 64 * c);
          const uint32_t wlo = r ? wq[e][h].z : wq[e][h].x, whi = r ? wq[e][h].w : wq[e][h].y;
          float cc[NT][8];
#pragma unroll
          for (int q2 = 0; q2 < 4; ++q2) {
            uint32_t a0, a1, a2, a3;
            q2p_decode(q2 < 2 ? wlo : whi, (2 * q2) & 3, a0, a1);
            q2p_decode(q2 < 2 ? wlo : whi, (2 * q2 + 1) & 3, a2, a3);
            uint4 b[NT];
#pragma unroll
            for (int t = 0; t < NT; ++t) b[t] = q2p_lds16(off + xrow[t] + 16 * q2);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
              if (q2 == 0)
                mma_zero(cc[t], a0, a1, b[t].x, b[t].y);
              else
                mma_m8n8k4(cc[t], a0, a1, b[t].x, b[t].y);
            }
#pragma unroll
            for (int t = 0; t < NT; ++t) mma_m8n8k4(cc[t], a2, a3, b[t].z, b[t].w);
          }
#pragma unroll
          for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int j = 0; j < 8; ++j) tot[h][t][j] = fmaf((j & 2) ? s1 : s0, cc[t][j], tot[h][t][j]);
        }
      }
    }
    if (more) {
      stage_store((g & 1) ? 0u : buf_bytes);
      if (new_w) {
#pragma unroll
        for (int e = 0; e < kSteps; ++e)
#pragma unroll
          for (int h = 0; h < CW; ++h) {
            wq[e][h] = wqn[e][h];
            if (h % 2 == 0) wd[e][h] = wdn[e][h];
          }
      }
    }
    __syncthreads();
  }

  float *red = reinterpret_cast<float *>(q2p_sm);
  constexpr int kCols = 8 * NT;
#pragma unroll
  for (int h = 0; h < CW; ++h)
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int wr = 8 * p + ra + 2 * ((j >> 1) & 1);
        const int col = 8 * t + (j & 1) + 2 * ((i >> 1) & 1) + 4 * (j >> 2);
        red[((CW * v + h) * kCols + col) * 33 + wr] = tot[h][t][j];
      }
  __syncthreads();
  for (int o = threadIdx.x; o < 32 * kCols; o += kThreads) {
    const int wr = o / kCols, col = o % kCols;
    if (row0 + wr >= n || col >= m) continue;
    float acc = 0.0f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float *t4 = red + (4 * q * kCols + col) * 33 + wr;
      const float tw = (t4[0] + t4[33 * kCols]) + (t4[66 * kCols] + t4[99 * kCols]);
      acc = q == 0 ? tw : acc + tw;
    }
    if (fp32)
      static_cast<float *>(out)[static_cast<int64_t>(col) * out_ld + row0 + wr] = acc;
    else
      static_cast<half *>(out)[static_cast<int64_t>(col) * out_ld + row0 + wr] = __float2half_rn(acc);
  }
}

/* (x & m) | c in one LOP3, with both constants in registers. */
__device__ __forceinline__ uint32_t q2r_andor(uint32_t x, uint32_t m, uint32_t c) {
  uint32_t r;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;\n" : "=r"(r) : "r"(x), "r"(m), "r"(c));
  return r;
}

/* q2p_decode with its masks and FP16 bases in registers kc = {0x000C0003, 0x00C00030, 0x5C006400, 0x4C005400}: the
   same halves with one LOP3 per half pair. */
__device__ __forceinline__ void q2r_decode(uint32_t word, int b, const uint32_t (&kc)[4], uint32_t &a0, uint32_t &a1) {
  const uint32_t x = __byte_perm(word, 0, 0x4040 | (b * 0x0101));
  a0 = hsub2_bits(q2r_andor(x, kc[0], kc[2]), 0x5C046401u);
  a1 = hsub2_bits(q2r_andor(x, kc[1], kc[3]), 0x4C405410u);
}

/*
 * Q2_0P dense product of 1 to MR <= 4 activation rows: the sums of gguf_gemv_kernel<GQ2_0P, 1, ..> bit for bit (16
 * FP32 chains per output, as gguf_q2p_kernel), in a shape for the bandwidth of few rows. A group of G = 4 / CPQ warps
 * takes 8 weight rows (row i of the block in lane (p, i): the A rows of mma.m8n8k4) and all 16 chains: quad-pair p of
 * warp u of the group holds chains 4 p + CPQ u .. 4 p + CPQ u + CPQ - 1. Per 1024-value step a lane loads 16 CPQ
 * contiguous bytes of its row and the CPQ d of its 2 accumulator rows. The m activation rows are staged once per block
 * in shared memory (144 bytes per 64-value block and a row pitch of 16 mod 128: no bank conflicts between the
 * quad-pairs); a row of zeros follows when it fits (xrows = m + 1), and the B columns past m read it. Persistent blocks
 * of 16 warps: group g of block b takes the row blocks b + gridDim.x (g + 16 t / G), and each warp loads its next step
 * (or the first step of its next row block) while it computes the current one; the 2 runs of a block go through the
 * tensor cores interleaved. End of a row block: (t_4p + t_4p+1) + (t_4p+2 + t_4p+3) per quad-pair (the warps of a
 * group meet in shared memory), then ((T0 + T1) + T2) + T3 over the quad-pairs (shuffles). k: a multiple of 1024.
 */
template <int MR, int CPQ>
__global__ void __launch_bounds__(512, 1) gguf_q2r_kernel(void *out, int out_ld, const half *x, int k, int n, int m,
                                                       const uint8_t *w, int fp32, int xpitch, int xrows) {
  extern __shared__ __align__(16) uint4 q2r_sm[];
  constexpr int G = 4 / CPQ, kGroups = 16 / G, kD = (CPQ + 1) / 2;
  constexpr int kJ = MR == 1 ? 2 : 4;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int grp = warp / G, sub = warp % G;
  const int p = (lane >> 2) & 3, i = (lane & 3) + 4 * (lane >> 4);
  const int ra = (i & 1) + 4 * (i >> 2);
  const int nb = k / 64, steps = k / 1024;
  const int64_t rbytes = GQ2_0P::row_bytes(k);
  const int nrb = (n + 7) / 8;
  const int rstride = gridDim.x * kGroups;
  int rb = blockIdx.x + gridDim.x * grp;
  const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(q2r_sm));
  const int c0 = 4 * p + CPQ * sub;

  uint4 wc[CPQ], wn[CPQ];
  uint32_t dc[2][kD], dn[2][kD];
  auto load = [&](int rbl, int s, uint4 (&q)[CPQ], uint32_t (&d)[2][kD]) {
    const uint8_t *pw = w + static_cast<int64_t>(min(8 * rbl + i, n - 1)) * rbytes + 16 * c0 + 256 * s;
#pragma unroll
    for (int h = 0; h < CPQ; ++h) q[h] = q2p_ld16(pw + 16 * h);
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const uint8_t *pd =
          w + static_cast<int64_t>(min(8 * rbl + ra + 2 * e, n - 1)) * rbytes + nb * 16 + 2 * c0 + 32 * s;
      if (CPQ == 4) {
        const uint2 v = q2p_ld8(pd);
        d[e][0] = v.x;
        d[e][1] = v.y;
      } else if (CPQ == 2) {
        d[e][0] = q2p_ld4(pd);
      } else {
        d[e][0] = q2p_ld2(pd);
      }
    }
  };

  {
    const int kp = k / 8, pieces = m * kp;
    const int stagers = min(16, (pieces + 255) / 256) * 32;
    const bool stager = static_cast<int>(threadIdx.x) < stagers;
    if (!stager && rb < nrb) load(rb, 0, wc, dc);
    for (int e0 = threadIdx.x; stager && e0 < pieces; e0 += stagers * 8) {
      uint4 v[8];
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const int e = e0 + stagers * u;
        if (e < pieces) v[u] = q2p_ld16(reinterpret_cast<const uint8_t *>(x) + 16 * static_cast<int64_t>(e));
      }
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const int e = e0 + stagers * u;
        if (e < pieces) {
          const int row = e / kp, pc = e - row * kp;
          q2p_sts16(sbase + row * xpitch + 144 * (pc >> 3) + 16 * (pc & 7), v[u]);
        }
      }
    }
    if (xrows > m)
      for (int e = threadIdx.x; e < xpitch / 16; e += 512)
        q2p_sts16(sbase + m * xpitch + 16 * e, make_uint4(0, 0, 0, 0));
    if (stager && rb < nrb) load(rb, 0, wc, dc);
  }
  __syncthreads();
  if (rb >= nrb) return;

  uint32_t kc[4];
  asm volatile("mov.b32 %0, 0x000C0003;\n" : "=r"(kc[0]));
  asm volatile("mov.b32 %0, 0x00C00030;\n" : "=r"(kc[1]));
  asm volatile("mov.b32 %0, 0x5C006400;\n" : "=r"(kc[2]));
  asm volatile("mov.b32 %0, 0x4C005400;\n" : "=r"(kc[3]));
  const uint32_t xb = sbase + (xrows > m ? min(i, m) : i % m) * xpitch + 144 * c0;
  float *red = reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(q2r_sm) + xrows * xpitch) +
               grp * 2 * (G - 1) * 32 * kJ;
  auto jof = [](int jj) { return kJ == 2 ? 2 * jj : jj; };
  float tot[CPQ][kJ];
#pragma unroll
  for (int h = 0; h < CPQ; ++h)
#pragma unroll
    for (int jj = 0; jj < kJ; ++jj) tot[h][jj] = 0.0f;

  int s = 0, par = 0;
#pragma unroll 1
  while (true) {
    int s1 = s + 1, rb1 = rb;
    if (s1 == steps) {
      s1 = 0;
      rb1 = rb + rstride;
    }
    const bool more = rb1 < nrb;
    if (more) load(rb1, s1, wn, dn);
    const uint32_t xs = xb + 2304 * s;
#pragma unroll
    for (int h = 0; h < CPQ; ++h) {
      const float d0 = h2f(dc[0][h >> 1] >> (16 * (h & 1))), d1 = h2f(dc[1][h >> 1] >> (16 * (h & 1)));
      float cc[2][8];
#pragma unroll
      for (int q2 = 0; q2 < 4; ++q2) {
        uint32_t a[2][4];
        uint4 b[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const uint32_t word = q2 < 2 ? (r ? wc[h].z : wc[h].x) : (r ? wc[h].w : wc[h].y);
          q2r_decode(word, (2 * q2) & 3, kc, a[r][0], a[r][1]);
          q2r_decode(word, (2 * q2 + 1) & 3, kc, a[r][2], a[r][3]);
          b[r] = q2p_lds16(xs + 144 * h + 64 * r + 16 * q2);
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          if (q2 == 0)
            mma_zero(cc[r], a[r][0], a[r][1], b[r].x, b[r].y);
          else
            mma_m8n8k4(cc[r], a[r][0], a[r][1], b[r].x, b[r].y);
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) mma_m8n8k4(cc[r], a[r][2], a[r][3], b[r].z, b[r].w);
      }
#pragma unroll
      for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int jj = 0; jj < kJ; ++jj) {
          const int j = jof(jj);
          tot[h][jj] = fmaf((j & 2) ? d1 : d0, cc[r][j], tot[h][jj]);
        }
    }
    if (s == steps - 1) {
      float t[kJ];
#pragma unroll
      for (int jj = 0; jj < kJ; ++jj) {
        t[jj] = CPQ == 4 ? (tot[0][jj] + tot[1][jj]) + (tot[2][jj] + tot[3][jj])
                         : CPQ == 2 ? tot[0][jj] + tot[CPQ - 1][jj] : tot[0][jj];
#pragma unroll
        for (int h = 0; h < CPQ; ++h) tot[h][jj] = 0.0f;
      }
      if (G > 1) {
        float *rp = red + par * (G - 1) * 32 * kJ;
        if (sub)
#pragma unroll
          for (int jj = 0; jj < kJ; ++jj) rp[((sub - 1) * kJ + jj) * 32 + lane] = t[jj];
        asm volatile("bar.sync %0, %1;\n" ::"r"(1 + grp), "n"(32 * G) : "memory");
        if (sub == 0) {
#pragma unroll
          for (int jj = 0; jj < kJ; ++jj) {
            if (G == 2)
              t[jj] = t[jj] + rp[jj * 32 + lane];
            else
              t[jj] = (t[jj] + rp[jj * 32 + lane]) + (rp[(kJ + jj) * 32 + lane] + rp[(2 * kJ + jj) * 32 + lane]);
          }
        }
        par ^= 1;
      }
      if (sub == 0) {
#pragma unroll
        for (int jj = 0; jj < kJ; ++jj) {
          const int j = jof(jj);
          const float t1 = __shfl_down_sync(0xffffffffu, t[jj], 4), t2 = __shfl_down_sync(0xffffffffu, t[jj], 8),
                      t3 = __shfl_down_sync(0xffffffffu, t[jj], 12);
          const float acc = ((t[jj] + t1) + t2) + t3;
          const int row = 8 * rb + ra + 2 * ((j >> 1) & 1), col = (j & 1) + 2 * ((i >> 1) & 1) + 4 * (j >> 2);
          if (p == 0 && row < n && col < m) {
            if (fp32)
              static_cast<float *>(out)[static_cast<int64_t>(col) * out_ld + row] = acc;
            else
              static_cast<half *>(out)[static_cast<int64_t>(col) * out_ld + row] = __float2half_rn(acc);
          }
        }
      }
    }
    if (!more) break;
#pragma unroll
    for (int h = 0; h < CPQ; ++h) wc[h] = wn[h];
#pragma unroll
    for (int e = 0; e < 2; ++e)
#pragma unroll
      for (int h = 0; h < kD; ++h) dc[e][h] = dn[e][h];
    s = s1;
    rb = rb1;
  }
}

/* Launches gguf_q2r_kernel<MR, CPQ> on one block per multiprocessor; false when the activations do not fit. */
template <int MR, int CPQ>
bool q2r_launch(void *out, int out_ld, const half *x, int k, int n, int m, const uint8_t *w, int fp32,
                cudaStream_t stream) {
  constexpr int G = 4 / CPQ, kJ = MR == 1 ? 2 : 4;
  constexpr size_t kMax = 96 * 1024;
  const int pitch = (k / 64 * 144 - 16 + 127) / 128 * 128 + 16;
  const size_t red = G > 1 ? static_cast<size_t>(16 / G) * 2 * (G - 1) * 32 * kJ * 4 : 0;
  const int xrows = static_cast<size_t>(m + 1) * pitch + red <= kMax ? m + 1 : m;
  const size_t smem = static_cast<size_t>(xrows) * pitch + red;
  if (smem > kMax) return false;
  constexpr int kDevices = 64;
  static int sms[kDevices] = {0};
  int dev = 0;
  cudaGetDevice(&dev);
  if (dev < 0 || dev >= kDevices) return false;
  if (!sms[dev]) {
    cudaDeviceGetAttribute(&sms[dev], cudaDevAttrMultiProcessorCount, dev);
    cudaFuncSetAttribute(gguf_q2r_kernel<MR, CPQ>, cudaFuncAttributeMaxDynamicSharedMemorySize, kMax);
  }
  gguf_q2r_kernel<MR, CPQ><<<sms[dev], 512, smem, stream>>>(out, out_ld, x, k, n, m, w, fp32, pitch, xrows);
  return true;
}

/*
 * The dense Q2_0P products of 1 to 3 activation rows on gguf_q2r_kernel where it was measured faster than
 * gguf_q2p_kernel and the general kernel (V100, the shapes of a 27B model): at least 1024 weight rows, k at least
 * 4096, the activations in shared memory. 2 chains per quad-pair from 2048 weight rows, 1 below. 4 rows stay on
 * gguf_q2p_kernel: the kernel is faster there too, but a faster 4-row plain step moves the 4-stream mode choice of
 * a 27B model with MTP from verify steps to plain steps at no gain. Returns false otherwise.
 */
bool q2r_dense(void *out, int out_ld, const half *x, int k, int n, int m, const uint8_t *w, int fp32,
               cudaStream_t stream) {
  if (m < 1 || m > 3 || n < 1024 || k < 4096 || k % 1024) return false;
  if (n < 2048) {
    if (m == 1) return q2r_launch<1, 1>(out, out_ld, x, k, n, m, w, fp32, stream);
    if (m == 2) return q2r_launch<2, 1>(out, out_ld, x, k, n, m, w, fp32, stream);
    return q2r_launch<4, 1>(out, out_ld, x, k, n, m, w, fp32, stream);
  }
  if (m == 1) return q2r_launch<1, 2>(out, out_ld, x, k, n, m, w, fp32, stream);
  if (m == 2) return q2r_launch<2, 2>(out, out_ld, x, k, n, m, w, fp32, stream);
  return q2r_launch<4, 2>(out, out_ld, x, k, n, m, w, fp32, stream);
}

/*
 * Q2_0P dense product of 33 to 8 NT activation rows (NT 5 .. 8) in one launch: the sums of gguf_q2p_kernel bit for bit
 * (16 FP32 chains per output, each run of 32 values as 8 chained mma.m8n8k4 from zero times d with fmaf, the chains
 * added in the order of gguf_gemv_kernel). 16 / CW warps, warp v holds chains CW v .. CW v + CW - 1, quad-pair p weight
 * rows 8 p .. 8 p + 7 of the block's 32. Per run a warp decodes its weights once and then takes the activation tiles
 * one by one (8 chained mma into one accumulator, then fmaf into the tile's sums), so few registers hold the
 * products of up to 64 rows. The activations of a run are staged in 3 shared-memory regions of 32 rows (1024 bytes
 * per row, the 16-byte pieces of row r at piece index ^ (r & 7): no bank conflicts): tiles 0 .. 3 read region A,
 * tiles 4 .. NT - 1 region B; the next run's rows 0 .. 31 go to the free region while tiles 0 .. 3 run, its rows from
 * 32 to region A after a barrier, in groups of 4 pieces per thread. The B columns of rows from m read stale values;
 * those columns are not stored. The sums go through shared memory in 2 parts (tiles 0 .. 3, then the rest).
 * k: a multiple of 1024.
 */
template <int NT, int CW>
__global__ void __launch_bounds__(512 / CW, 1) gguf_q2w_kernel(void *out, int out_ld, const half *x, int k, int n,
                                                               int m, const uint8_t *w, int fp32) {
  extern __shared__ __align__(16) uint4 q2w_sm[];
  constexpr int kThreads = 512 / CW;
  constexpr int kH2 = NT - 4;
  constexpr int kRowsPer = kThreads / 64;
  constexpr int kP1 = 32 / kRowsPer, kP2 = 8 * kH2 / kRowsPer;
  constexpr uint32_t kRegion = 32 * 1024;
  const int lane = threadIdx.x & 31, v = threadIdx.x >> 5;
  const int p = (lane >> 2) & 3, i = (lane & 3) + 4 * (lane >> 4);
  const int ra = (i & 1) + 4 * (i >> 2);
  const int src0 = (ra & 3) + 4 * p + 16 * (ra >> 2), src1 = ((ra + 2) & 3) + 4 * p + 16 * ((ra + 2) >> 2);
  const int nb = k / 64, steps = k / 1024, runs = 2 * steps;
  const int row0 = blockIdx.x * 32;
  const int64_t rb = GQ2_0P::row_bytes(k);
  const uint8_t *wrow = w + static_cast<int64_t>(min(row0 + 8 * p + i, n - 1)) * rb + 16 * CW * v;
  const uint8_t *drow = w + static_cast<int64_t>(min(row0 + 8 * p + i, n - 1)) * rb + nb * 16 + 2 * CW * v;
  const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(q2w_sm));

  const int srow = threadIdx.x >> 6, spc = threadIdx.x & 63;
  const half *sg = x + static_cast<int64_t>(srow) * k + 64 * (spc >> 2) + 8 * (spc & 3);
  uint4 st[4];
  auto prow = [&](int e) { return srow + kRowsPer * e; };
  auto load = [&](int g, int e0, int e1) {
    const half *src = sg + 1024 * (g >> 1) + 32 * (g & 1);
#pragma unroll
    for (int e = e0; e < e1; ++e)
      if (prow(e) < m)
        st[e - e0] = q2p_ld16(reinterpret_cast<const uint8_t *>(src + static_cast<int64_t>(kRowsPer * e) * k));
  };
  auto store = [&](uint32_t region, int e0, int e1) {
#pragma unroll
    for (int e = e0; e < e1; ++e) {
      const int row = prow(e);
      if (row < m)
        q2p_sts16(sbase + region * kRegion + 1024 * (row & 31) + 16 * (spc ^ (row & 7)), st[e - e0]);
    }
  };

  float tot[CW][NT][8];
#pragma unroll
  for (int h = 0; h < CW; ++h)
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
      for (int j = 0; j < 8; ++j) tot[h][t][j] = 0.0f;

  uint4 wq[CW];
  uint32_t wd;
#pragma unroll
  for (int h = 0; h < CW; ++h) wq[h] = q2p_ld16(wrow + 16 * h);
  wd = CW == 2 ? q2p_ld4(drow) : q2p_ld2(drow);
  for (int e0 = 0; e0 < kP1 + kP2; e0 += 4) {
    load(0, e0, min(e0 + 4, kP1 + kP2));
    store(e0 < kP1 ? 0 : 1, e0, min(e0 + 4, kP1 + kP2));
  }
  __syncthreads();
  uint32_t rA = 0, rB = 1, rN = 2;
  for (int g = 0; g < runs; ++g) {
    const bool more = g + 1 < runs;
    const int r = g & 1;
    float s0[CW], s1[CW];
    uint32_t a[CW][4][4];
#pragma unroll
    for (int h = 0; h < CW; ++h) {
      const float sc = h2f(wd >> (16 * h));
      s0[h] = __shfl_sync(0xffffffffu, sc, src0);
      s1[h] = __shfl_sync(0xffffffffu, sc, src1);
      const uint32_t wlo = r ? wq[h].z : wq[h].x, whi = r ? wq[h].w : wq[h].y;
#pragma unroll
      for (int q2 = 0; q2 < 4; ++q2) {
        q2p_decode(q2 < 2 ? wlo : whi, (2 * q2) & 3, a[h][q2][0], a[h][q2][1]);
        q2p_decode(q2 < 2 ? wlo : whi, (2 * q2 + 1) & 3, a[h][q2][2], a[h][q2][3]);
      }
    }
    if (more && r) {
#pragma unroll
      for (int h = 0; h < CW; ++h) wq[h] = q2p_ld16(wrow + 256 * ((g + 1) >> 1) + 16 * h);
      wd = CW == 2 ? q2p_ld4(drow + 32 * ((g + 1) >> 1)) : q2p_ld2(drow + 32 * ((g + 1) >> 1));
    }
    auto tile = [&](int t, uint32_t base) {
#pragma unroll
      for (int h = 0; h < CW; ++h) {
        const int c = CW * v + h;
        float cc[8];
#pragma unroll
        for (int q2 = 0; q2 < 4; ++q2) {
          const uint4 b = q2p_lds16(base + 1024 * i + 16 * ((4 * c + q2) ^ i) + 8192 * (t & 3));
          if (q2 == 0)
            mma_zero(cc, a[h][q2][0], a[h][q2][1], b.x, b.y);
          else
            mma_m8n8k4(cc, a[h][q2][0], a[h][q2][1], b.x, b.y);
          mma_m8n8k4(cc, a[h][q2][2], a[h][q2][3], b.z, b.w);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) tot[h][t][j] = fmaf((j & 2) ? s1[h] : s0[h], cc[j], tot[h][t][j]);
      }
    };
    const uint32_t baseA = sbase + rA * kRegion, baseB = sbase + rB * kRegion;
    constexpr int kG1 = (kP1 + 3) / 4;
#pragma unroll
    for (int q = 0; q < 4; q += 4 / kG1) {
      const int e0 = 4 * (q / (4 / kG1));
      if (more) load(g + 1, e0, min(e0 + 4, kP1));
#pragma unroll
      for (int t = q; t < q + 4 / kG1; ++t) tile(t, baseA);
      if (more) store(rN, e0, min(e0 + 4, kP1));
    }
    constexpr int kG2 = (kP2 + 3) / 4;
    if (more) load(g + 1, kP1, min(kP1 + 4, kP1 + kP2));
    __syncthreads();
    if (kG2 <= 1) {
#pragma unroll
      for (int t = 4; t < NT; ++t) tile(t, baseB);
      if (more) store(rA, kP1, kP1 + kP2);
    } else {
      constexpr int kHalf = 4 + (kH2 + 1) / 2;
#pragma unroll
      for (int t = 4; t < kHalf; ++t) tile(t, baseB);
      if (more) {
        store(rA, kP1, kP1 + 4);
        load(g + 1, kP1 + 4, kP1 + kP2);
      }
#pragma unroll
      for (int t = kHalf; t < NT; ++t) tile(t, baseB);
      if (more) store(rA, kP1 + 4, kP1 + kP2);
    }
    __syncthreads();
    const uint32_t f = rB;
    rB = rA;
    rA = rN;
    rN = f;
  }

  float *red = reinterpret_cast<float *>(q2w_sm);
#pragma unroll
  for (int ph = 0; ph < 2; ++ph) {
    const int pc = ph == 0 ? 32 : 8 * kH2;
    if (ph) __syncthreads();
#pragma unroll
    for (int h = 0; h < CW; ++h)
#pragma unroll
      for (int t = 0; t < NT; ++t) {
        if ((t < 4) != (ph == 0)) continue;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int wr = 8 * p + ra + 2 * ((j >> 1) & 1);
          const int col = 8 * (t & 3) + (j & 1) + 2 * ((i >> 1) & 1) + 4 * (j >> 2);
          red[((CW * v + h) * pc + col) * 33 + wr] = tot[h][t][j];
        }
      }
    __syncthreads();
    for (int o = threadIdx.x; o < 32 * pc; o += kThreads) {
      const int wr = o / pc, cl = o % pc, col = 32 * ph + cl;
      if (row0 + wr >= n || col >= m) continue;
      float acc = 0.0f;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float *t4 = red + (4 * q * pc + cl) * 33 + wr;
        const float tw = (t4[0] + t4[33 * pc]) + (t4[66 * pc] + t4[99 * pc]);
        acc = q == 0 ? tw : acc + tw;
      }
      if (fp32)
        static_cast<float *>(out)[static_cast<int64_t>(col) * out_ld + row0 + wr] = acc;
      else
        static_cast<half *>(out)[static_cast<int64_t>(col) * out_ld + row0 + wr] = __float2half_rn(acc);
    }
  }
}

/* Launches gguf_q2w_kernel<NT, CW> on the rows of w (32 per block, 96 KiB of shared memory). */
template <int NT, int CW>
void q2w_launch(void *out, int out_ld, const half *x, int k, int n, int m, const uint8_t *w, int fp32,
                cudaStream_t stream) {
  static const cudaError_t attr = cudaFuncSetAttribute(gguf_q2w_kernel<NT, CW>,
                                                       cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
  (void)attr;
  gguf_q2w_kernel<NT, CW><<<(n + 31) / 32, 512 / CW, 96 * 1024, stream>>>(out, out_ld, x, k, n, m, w, fp32);
}


/*
 * The dense Q2_0P products of 33 to 64 activation rows that one launch of gguf_q2w_kernel takes faster than launches of
 * 32 rows (V100, the shapes of a 27B model): 33 to 40 rows with 1 chain per warp, 41 to 48 and 57 to 64 rows with 2.
 * Returns false otherwise (49 to 56 rows).
 */
bool q2w_dense(void *out, int out_ld, const half *x, int k, int n, int m, const uint8_t *w, int fp32,
               cudaStream_t stream) {
  const int nt = (m + 7) / 8;
  if (nt == 5)
    q2w_launch<5, 1>(out, out_ld, x, k, n, m, w, fp32, stream);
  else if (nt == 6)
    q2w_launch<6, 2>(out, out_ld, x, k, n, m, w, fp32, stream);
  else if (nt == 8)
    q2w_launch<8, 2>(out, out_ld, x, k, n, m, w, fp32, stream);
  else
    return false;
  return true;
}

/* Launches gguf_q2p_kernel<NT, CR, MR, CW> on the rows of w (32 per block). */
template <int NT, int CR, int MR, int CW>
void q2p_launch(void *out, int out_ld, const half *x, int k, int n, int m, const uint8_t *w, int fp32,
                cudaStream_t stream) {
  const size_t stage = 2 * static_cast<size_t>(m) * (CR * 1024 + 16);
  const size_t red = static_cast<size_t>(16) * 33 * 8 * NT * 4;
  static const cudaError_t attr = cudaFuncSetAttribute(gguf_q2p_kernel<NT, CR, MR, CW, 1>,
                                                       cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
  (void)attr;
  gguf_q2p_kernel<NT, CR, MR, CW, 1><<<(n + 31) / 32, 512 / CW, stage > red ? stage : red, stream>>>(
      out, out_ld, x, k, n, m, w, fp32);
}

/*
 * The dense Q2_0P products of 1 to 64 activation rows with k a multiple of 1024 (and at least 2048): the bits of the
 * general kernel's launch, in the shape measured fastest for the step size on the shapes of a 27B model (n 1024 to
 * 248320, k 5120 to 17408; V100): fewer than 2048 weight rows (fewer than 64 blocks of the new kernel) keep the general
 * kernel up to 2 rows and take it with 2 row tiles per warp up to 8 rows. Products of 1 to 3 rows go to q2r_dense
 * first, of 33 to 64 rows to q2w_dense, else to a launch of 32 rows and one of the rest. Returns false when the
 * general kernel takes the product.
 */
bool q2p_dense(void *out, int out_ld, const half *x, int k, int n, int m, const uint8_t *w, int fp32,
               cudaStream_t stream) {
  if (k % 1024 || k < 2048 || m < 1 || m > 64) return false;
  if (m > 32) {
    if (q2w_dense(out, out_ld, x, k, n, m, w, fp32, stream)) return true;
    void *rest = fp32 ? static_cast<void *>(static_cast<float *>(out) + static_cast<int64_t>(32) * out_ld)
                      : static_cast<void *>(static_cast<half *>(out) + static_cast<int64_t>(32) * out_ld);
    return q2p_dense(out, out_ld, x, k, n, 32, w, fp32, stream) &&
           q2p_dense(rest, out_ld, x + static_cast<int64_t>(32) * k, k, n, m - 32, w, fp32, stream);
  }
  if (q2r_dense(out, out_ld, x, k, n, m, w, fp32, stream)) return true;
  if (n < 2048 && m <= 2) return false;
  if (n < 2048 && m <= 8) {
    gguf_gemv_kernel<GQ2_0P, 1, 2, false, false, 4, false><<<(n + 15) / 16, 128, 0, stream>>>(
        out, out_ld, x, 1, k, n, m, nullptr, w, 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, fp32 ? 4 : 0);
    return true;
  }
  if (m <= 1)
    q2p_launch<1, 2, 1, 2>(out, out_ld, x, k, n, m, w, fp32, stream);
  else if (m <= 2)
    q2p_launch<1, 2, 2, 2>(out, out_ld, x, k, n, m, w, fp32, stream);
  else if (m <= 4)
    q2p_launch<1, 2, 4, 2>(out, out_ld, x, k, n, m, w, fp32, stream);
  else if (m <= 8)
    q2p_launch<1, 2, 8, 2>(out, out_ld, x, k, n, m, w, fp32, stream);
  else if (m <= 16)
    q2p_launch<2, 1, 16, 1>(out, out_ld, x, k, n, m, w, fp32, stream);
  else if (m <= 24)
    q2p_launch<3, 1, 24, 2>(out, out_ld, x, k, n, m, w, fp32, stream);
  else
    q2p_launch<4, 1, 32, 2>(out, out_ld, x, k, n, m, w, fp32, stream);
  return true;
}

/* The layouts of the int8 products: Q5_0 rows, Q8_0P, the K-quant tiles, the i-quant tiles. */
template <class Fn>
bool i8_dispatch(int type, Fn &&f) {
  switch (type) {
    case 6: return f(GQ5_0{});
    case 108: return f(GQ8_0P{});
    case 212: return f(GQ4_KT{});
    case 213: return f(GQ5_KT{});
    case 214: return f(GQ6_KT{});
    case 216: return f(GIQ2_XXST{});
    case 217: return f(GIQ2_XST{});
    case 222: return f(GIQ2_ST{});
    case 218: return f(GIQ3_XXST{});
    case 221: return f(GIQ3_ST{});
    case 219: return f(GIQ1_ST{});
    case 229: return f(GIQ1_MT{});
    case 223: return f(GIQ4_XST{});
    default: return false;
  }
}

/* The tiled types of gguf_kt_kernel: Q4_KT 212, Q5_KT 213, Q6_KT 214. */
bool kt_type(int type) { return type >= 212 && type <= 214; }

template <class F>
bool fits(int k) {
  return k % F::kValues == 0 && k % 64 == 0;
}

template <class Fn>
int gemv_dispatch(int type, Fn &&f) {
  switch (type) {
    case 8: f(GQ8_0{}); return SEVENTY_OK;
    case 12: f(GQ4_K{}); return SEVENTY_OK;
    case 13: f(GQ5_K{}); return SEVENTY_OK;
    case 212: f(GQ4_KT{}); return SEVENTY_OK;
    case 213: f(GQ5_KT{}); return SEVENTY_OK;
    case 214: f(GQ6_KT{}); return SEVENTY_OK;
    case 216: f(GIQ2_XXST{}); return SEVENTY_OK;
    case 217: f(GIQ2_XST{}); return SEVENTY_OK;
    case 222: f(GIQ2_ST{}); return SEVENTY_OK;
    case 218: f(GIQ3_XXST{}); return SEVENTY_OK;
    case 221: f(GIQ3_ST{}); return SEVENTY_OK;
    case 219: f(GIQ1_ST{}); return SEVENTY_OK;
    case 229: f(GIQ1_MT{}); return SEVENTY_OK;
    case 223: f(GIQ4_XST{}); return SEVENTY_OK;
    case 14: f(GQ6_K{}); return SEVENTY_OK;
    case 114: f(GQ6_KP{}); return SEVENTY_OK;
    case 108: f(GQ8_0P{}); return SEVENTY_OK;
    case 120: f(GIQ4_NLP{}); return SEVENTY_OK;
    case 142: f(GQ2_0P{}); return SEVENTY_OK;
    case 18: f(GIQ3_XXS{}); return SEVENTY_OK;
    case 20: f(GIQ4_NL{}); return SEVENTY_OK;
    case 39: f(GMXFP4{}); return SEVENTY_OK;
    case 21: f(GIQ3_S{}); return SEVENTY_OK;
    case 22: f(GIQ2_S{}); return SEVENTY_OK;
    case 23: f(GIQ4_XS{}); return SEVENTY_OK;
    case 42: f(GQ2_0{}); return SEVENTY_OK;
    case 10: f(GQ2_K{}); return SEVENTY_OK;
    case 11: f(GQ3_K{}); return SEVENTY_OK;
    case 16: f(GIQ2_XXS{}); return SEVENTY_OK;
    case 17: f(GIQ2_XS{}); return SEVENTY_OK;
    case 19: f(GIQ1_S{}); return SEVENTY_OK;
    case 29: f(GIQ1_M{}); return SEVENTY_OK;
    case 6: f(GQ5_0{}); return SEVENTY_OK;
    case 2: f(GQ4_0{}); return SEVENTY_OK;
    case 3: f(GQ4_1{}); return SEVENTY_OK;
    case 7: f(GQ5_1{}); return SEVENTY_OK;
    default: return SEVENTY_ERR_INVALID_ARGUMENT;
  }
}

}  // namespace
}  // namespace seventy

/* The GGUF rows (Q4_K, Q5_K or Q6_K) of n rows (a multiple of 32) of k values in tiles of type 212, 213 or 214
   (gguf_tile_k) into out. */
SEVENTY_API int seventy_gguf_untile_k(void *out, const void *tiles, int64_t n, int k, int type, cudaStream_t stream) {
  using namespace seventy;
  if (out == nullptr || tiles == nullptr || n < 0 || n % 32 || k <= 0 || k % 256 || !kt_type(type))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (!aligned(tiles, 16) || !aligned(out, 16)) return SEVENTY_ERR_MISALIGNED;
  const int nb = k / 256;
  if (n == 0) return SEVENTY_OK;
  auto *o = static_cast<uint8_t *>(out);
  const auto *t = static_cast<const uint8_t *>(tiles);
  if (type == 212)
    gguf_untile_kernel<9><<<static_cast<unsigned>((n * nb * 9 + 255) / 256), 256, 0, stream>>>(o, t, n, nb);
  else if (type == 213)
    gguf_untile_kernel<11><<<static_cast<unsigned>((n * nb * 11 + 255) / 256), 256, 0, stream>>>(o, t, n, nb);
  else
    gguf_untile_q6_kernel<<<static_cast<unsigned>((n * nb + kUntileQ6 - 1) / kUntileQ6), kUntileQ6, 0, stream>>>(
        o, t, n, nb);
  return launch_status();
}

SEVENTY_API int seventy_gguf_gemv_type(int type, int k) {
  using namespace seventy;
  if (type == 208) return k > 0 && k % 64 == 0;
  int ok = 0;
  if (gemv_dispatch(type, [&](auto f) { ok = fits<decltype(f)>(k); }) != SEVENTY_OK) return 0;
  return ok;
}

namespace seventy {
namespace {
/* The most activation rows of an unplanned seventy_gguf_gemv call: kQ8tMaxRows for Q8_0T, 64 for Q2_0P with k a
   multiple of 1024 from 2048 (q2p_dense), else 32. */
int dense_max_cols(int type, int k) {
  if (type == 208) return kQ8tMaxRows;
  return type == 142 && k % 1024 == 0 && k >= 2048 ? 64 : 32;
}
}  // namespace
}  // namespace seventy

SEVENTY_API int seventy_gguf_gemv(void *out, int out_ld, const void *x, int row_div, int k, int n, int cols, int type,
                                  const void *wptrs, const void *wbase, int64_t w_stride, const int32_t *order,
                                  const int32_t *slot_expert, const int32_t *slot_start, const int32_t *slot_count,
                                  const int32_t *num_slots, int max_slots, const float *pair_weight, int compact,
                                  cudaStream_t stream) {
  using namespace seventy;
  const bool planned = order != nullptr;
  if (out == nullptr || x == nullptr || (wptrs == nullptr && wbase == nullptr) || k <= 0 || n <= 0 || row_div < 1 ||
      (pair_weight == nullptr && out_ld < n) || (planned && max_slots < 1) ||
      (!planned && (cols < 1 || cols > dense_max_cols(type, k) || wbase == nullptr ||
                    pair_weight != nullptr)))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (!aligned(x, 16) || (k % 8)) return SEVENTY_ERR_MISALIGNED;
  if ((compact >> 16) && planned && !(compact & 8) && (wbase == nullptr || aligned(wbase, 16))) {
    const auto *wp = static_cast<const uint8_t *const *>(wptrs);
    const auto *wb = static_cast<const uint8_t *>(wbase);
    const auto *xh = static_cast<const half *>(x);
    if (i8_dispatch(type, [&](auto f) {
          return i8_products<decltype(f)>(compact >> 16, out, out_ld, xh, row_div, k, n, wp, wb, w_stride, order,
                                          slot_expert, slot_start, slot_count, num_slots, max_slots, pair_weight,
                                          compact, stream);
        }))
      return launch_status();
  }
  if (type == 208) {
    if (planned || n % 32 || k % 64) return SEVENTY_ERR_INVALID_ARGUMENT;
    if (!aligned(wbase, 16)) return SEVENTY_ERR_MISALIGNED;
    const auto *xh = static_cast<const half *>(x);
    const auto *wb = static_cast<const uint8_t *>(wbase);
    const int splits = q8t_splits(n, k), fp32 = (compact & 4) ? 1 : 0;
    if (cols >= 2 && cols <= kQ8tStagedRows && q8t_staged(out, out_ld, xh, k, n, cols, wb, splits, fp32, stream))
      return launch_status();
    if (q8t_narrow(out, out_ld, xh, k, n, cols, wb, splits, fp32, stream)) return launch_status();
    if (q8t_rows(out, out_ld, xh, k, n, cols, wb, splits, fp32, stream)) return launch_status();
    const dim3 grid((n / 32 + kQ8tWarps / splits - 1) / (kQ8tWarps / splits));
    for (int c0 = 0; c0 < cols; c0 += 32) {
      const int c = min(32, cols - c0);
      const auto kernel = c <= 8    ? gguf_q8t_kernel<1>
                          : c <= 16 ? gguf_q8t_kernel<2>
                          : c <= 24 ? gguf_q8t_kernel<3>
                                    : gguf_q8t_kernel<4>;
      void *o = fp32 ? static_cast<void *>(static_cast<float *>(out) + static_cast<int64_t>(c0) * out_ld)
                     : static_cast<void *>(static_cast<half *>(out) + static_cast<int64_t>(c0) * out_ld);
      kernel<<<grid, 32 * kQ8tWarps, splits > 1 ? kQ8tWarps * 1024 : 0, stream>>>(
          o, out_ld, xh + static_cast<int64_t>(c0) * k, k, n, c, wb, splits, fp32);
    }
    return launch_status();
  }
  if (kt_type(type) && !planned) {
    if (n % 32 || k % 256) return SEVENTY_ERR_INVALID_ARGUMENT;
    if (!aligned(wbase, 64)) return SEVENTY_ERR_MISALIGNED;
    const auto *wb = static_cast<const uint8_t *>(wbase);
    const auto *xh = static_cast<const half *>(x);
    const int fp32 = compact & 4;
    if (type == 212)
      kt_launch<KtQ4, false>(out, out_ld, xh, 1, k, n, nullptr, wb, nullptr, nullptr, 0, nullptr, nullptr, nullptr,
                             nullptr, nullptr, 1, nullptr, fp32, stream, cols);
    else if (type == 213)
      kt_launch<KtQ5, false>(out, out_ld, xh, 1, k, n, nullptr, wb, nullptr, nullptr, 0, nullptr, nullptr, nullptr,
                             nullptr, nullptr, 1, nullptr, fp32, stream, cols);
    else
      kt_launch<KtQ6, false>(out, out_ld, xh, 1, k, n, nullptr, wb, nullptr, nullptr, 0, nullptr, nullptr, nullptr,
                             nullptr, nullptr, 1, nullptr, fp32, stream, cols);

    return launch_status();
  }
  if (kt_type(type) && planned && !(compact & 8)) {
    if (n % 32 || k % 256) return SEVENTY_ERR_INVALID_ARGUMENT;
    if (wbase != nullptr && !aligned(wbase, 64)) return SEVENTY_ERR_MISALIGNED;
    const auto *wp = static_cast<const uint8_t *const *>(wptrs);
    const auto *wb = static_cast<const uint8_t *>(wbase);
    const auto *xh = static_cast<const half *>(x);
    if (type == 212)
      kt_launch<KtQ4, false>(out, out_ld, xh, row_div, k, n, wp, wb, nullptr, nullptr, w_stride, order, slot_expert,
                             slot_start, slot_count, num_slots, max_slots, pair_weight, compact, stream);
    else if (type == 213)
      kt_launch<KtQ5, false>(out, out_ld, xh, row_div, k, n, wp, wb, nullptr, nullptr, w_stride, order, slot_expert,
                             slot_start, slot_count, num_slots, max_slots, pair_weight, compact, stream);
    else
      kt_launch<KtQ6, false>(out, out_ld, xh, row_div, k, n, wp, wb, nullptr, nullptr, w_stride, order, slot_expert,
                             slot_start, slot_count, num_slots, max_slots, pair_weight, compact, stream);

    return launch_status();
  }
  int bad = 0;
  const int code = gemv_dispatch(type, [&](auto f) {
    using F = decltype(f);
    if (!fits<F>(k) || (F::kBytes % 16 == 0 && wbase != nullptr && !aligned(wbase, 16)) ||
        (is_tiled<F>::value && wbase != nullptr && !aligned(wbase, 64))) {
      bad = 1;
      return;
    }
    const auto *wp = static_cast<const uint8_t *const *>(wptrs);
    const auto *wb = static_cast<const uint8_t *>(wbase);
    const auto *xh = static_cast<const half *>(x);
    if constexpr (iq_kernel_type<F>()) {
      if (planned && !(compact & 8) &&
          iq_decode<F>(false, out, out_ld, xh, row_div, k, n, wp, wb, nullptr, nullptr, w_stride, order, slot_expert,
                       slot_start, slot_count, num_slots, max_slots, pair_weight, compact, stream))
        return;
    }
    if constexpr (std::is_same<F, GQ2_0P>::value) {
      if (!planned && q2p_dense(out, out_ld, xh, k, n, cols, wb, compact & 4, stream)) return;
    }
    const int c = planned ? ((compact & 8) ? 32 : 8) : cols;
    const size_t stage_bytes = static_cast<size_t>(cols) * (k + 8) * 2;
    const bool tail = F::kValues < 256 && k % 256;
    const bool short_rows = (k + 255) / 256 <= 4;
    const bool mid_rows = !short_rows && !tail && F::kMid;
    const bool stage = !short_rows && !mid_rows && !planned && cols >= 2 && cols <= 4 && stage_bytes <= 24 * 1024;
    const int groups = short_rows ? 4 : mid_rows ? 2 : 1;
    const int columns = ((n + 7) / 8 + groups - 1) / groups;
    const dim3 grid(columns, planned ? planned_rows(max_slots, columns) : 1);
#define SEVENTY_LAUNCH(NT, ST)                                                                                 \
  do {                                                                                                              \
    if (short_rows && F::kValues < 256 && k % 256 && NT == 1)                                                       \
      gguf_gemv_short_kernel<F><<<grid, 128, 0, stream>>>(                                                          \
          out, out_ld, xh, row_div, k, n, cols, wp, wb, w_stride, order, slot_expert, slot_start, slot_count,        \
          num_slots, pair_weight, compact);                                                                          \
    else if (short_rows && F::kValues < 256 && k % 256)                                                             \
      gguf_gemv_kernel<F, NT, 1, false, F::kValues < 256, 1, false, 4><<<grid, 128, 0, stream>>>(                     \
          out, out_ld, xh, row_div, k, n, cols, wp, wb, w_stride, order, slot_expert, slot_start, slot_count,        \
          num_slots, pair_weight, compact);                                                                          \
    else if (short_rows && planned && F::kPlanar)                                                                   \
      gguf_gemv_kernel<F, NT, 1, false, false, 1, true, 4><<<grid, 128, 0, stream>>>(                                 \
          out, out_ld, xh, row_div, k, n, cols, wp, wb, w_stride, order, slot_expert, slot_start, slot_count,        \
          num_slots, pair_weight, compact);                                                                          \
    else if (short_rows)                                                                                            \
      gguf_gemv_kernel<F, NT, 1, false, false, 1, false, 4><<<grid, 128, 0, stream>>>(                                \
          out, out_ld, xh, row_div, k, n, cols, wp, wb, w_stride, order, slot_expert, slot_start, slot_count,        \
          num_slots, pair_weight, compact);                                                                          \
    else if (mid_rows)                                                                                              \
      gguf_gemv_kernel<F, NT, 1, false, false, 2, false, 2><<<grid, 128, 0, stream>>>(                                \
          out, out_ld, xh, row_div, k, n, cols, wp, wb, w_stride, order, slot_expert, slot_start, slot_count,        \
          num_slots, pair_weight, compact);                                                                          \
    else if (F::kValues < 256 && k % 256)                                                                           \
      gguf_gemv_kernel<F, NT, 1, ST, F::kValues < 256, 4, false><<<grid, 128, ST ? stage_bytes : 0, stream>>>(        \
          out, out_ld, xh, row_div, k, n, cols, wp, wb, w_stride, order, slot_expert, slot_start, slot_count,        \
          num_slots, pair_weight, compact);                                                                          \
    else                                                                                                            \
      gguf_gemv_kernel<F, NT, 1, ST, false, 4, false><<<grid, 128, ST ? stage_bytes : 0, stream>>>(                   \
          out, out_ld, xh, row_div, k, n, cols, wp, wb, w_stride, order, slot_expert, slot_start, slot_count,        \
          num_slots, pair_weight, compact);                                                                          \
  } while (0)
    if (c <= 8) {
      if (stage)
        SEVENTY_LAUNCH(1, true);
      else
        SEVENTY_LAUNCH(1, false);
    } else if (c <= 16) {
      SEVENTY_LAUNCH(2, false);
    } else if (c <= 24) {
      SEVENTY_LAUNCH(3, false);
    } else {
      SEVENTY_LAUNCH(4, false);
    }
#undef SEVENTY_LAUNCH
  });
  if (code != SEVENTY_OK || bad) return SEVENTY_ERR_INVALID_ARGUMENT;
  return launch_status();
}

namespace seventy {
namespace {
/* The body of seventy_gguf_gemv_swiglu_lora: the dual launches in mode D (1: SwiGLU; 2: with the LoRA terms of add). */
template <int D>
int gemv_swiglu(void *out, int out_ld, const void *x, int row_div, int k, int n, int cols, int type,
                const void *gptrs, const void *gbase, const void *uptrs, const void *ubase, int64_t w_stride,
                const int32_t *order, const int32_t *slot_expert, const int32_t *slot_start,
                const int32_t *slot_count, const int32_t *num_slots, int max_slots, int compact, const float *add,
                cudaStream_t stream) {
  const bool planned = order != nullptr;
  if (out == nullptr || x == nullptr || (gptrs == nullptr && gbase == nullptr) ||
      (uptrs == nullptr && ubase == nullptr) || k <= 0 || n <= 0 || row_div < 1 || out_ld < n ||
      (planned && max_slots < 1) || (!planned && (cols < 1 || cols > 8 || gbase == nullptr || ubase == nullptr)))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (!aligned(x, 16) || (k % 8)) return SEVENTY_ERR_MISALIGNED;
  if (kt_type(type) && planned) {
    if (n % 32 || k % 256) return SEVENTY_ERR_INVALID_ARGUMENT;
    if ((gbase != nullptr && !aligned(gbase, 64)) || (ubase != nullptr && !aligned(ubase, 64)))
      return SEVENTY_ERR_MISALIGNED;
    const auto *gp = static_cast<const uint8_t *const *>(gptrs);
    const auto *gb = static_cast<const uint8_t *>(gbase);
    const auto *up = static_cast<const uint8_t *const *>(uptrs);
    const auto *ub = static_cast<const uint8_t *>(ubase);
    const auto *xh = static_cast<const half *>(x);
    if (type == 212)
      kt_launch<KtQ4, D>(out, out_ld, xh, row_div, k, n, gp, gb, up, ub, w_stride, order, slot_expert, slot_start,
                         slot_count, num_slots, max_slots, add, compact, stream);
    else if (type == 213)
      kt_launch<KtQ5, D>(out, out_ld, xh, row_div, k, n, gp, gb, up, ub, w_stride, order, slot_expert, slot_start,
                         slot_count, num_slots, max_slots, add, compact, stream);
    else
      kt_launch<KtQ6, D>(out, out_ld, xh, row_div, k, n, gp, gb, up, ub, w_stride, order, slot_expert, slot_start,
                         slot_count, num_slots, max_slots, add, compact, stream);

    return launch_status();
  }
  int bad = 0;
  const int code = gemv_dispatch(type, [&](auto f) {
    using F = decltype(f);
    if (!fits<F>(k) || (F::kBytes % 16 == 0 && ((gbase != nullptr && !aligned(gbase, 16)) ||
                                                (ubase != nullptr && !aligned(ubase, 16)))) ||
        (is_tiled<F>::value &&
         ((gbase != nullptr && !aligned(gbase, 64)) || (ubase != nullptr && !aligned(ubase, 64))))) {
      bad = 1;
      return;
    }
    const auto *gp = static_cast<const uint8_t *const *>(gptrs);
    const auto *gb = static_cast<const uint8_t *>(gbase);
    const auto *up = static_cast<const uint8_t *const *>(uptrs);
    const auto *ub = static_cast<const uint8_t *>(ubase);
    const auto *xh = static_cast<const half *>(x);
    if constexpr (iq_kernel_type<F>()) {
      if (planned && !(compact & 8) &&
          iq_decode<F, D>(true, out, out_ld, xh, row_div, k, n, gp, gb, up, ub, w_stride, order, slot_expert,
                          slot_start, slot_count, num_slots, max_slots, add, compact, stream))
        return;
    }
    const bool tail = F::kValues < 256 && k % 256;
    const bool short_rows = (k + 255) / 256 <= 4;
    const int groups = short_rows ? 4 : 2;
    const int columns = ((n + 7) / 8 + groups - 1) / groups;
    const dim3 grid(columns, planned ? planned_rows(max_slots, columns) : 1);
    if (short_rows && tail)
      gguf_gemv_kernel<F, 1, 2, false, F::kValues < 256, 1, false, 4, D><<<grid, 128, 0, stream>>>(
          out, out_ld, xh, row_div, k, n, cols, gp, gb, w_stride, order, slot_expert, slot_start, slot_count,
          num_slots, add, compact, up, ub);
    else if (short_rows)
      gguf_gemv_kernel<F, 1, 2, false, false, 1, false, 4, D><<<grid, 128, 0, stream>>>(
          out, out_ld, xh, row_div, k, n, cols, gp, gb, w_stride, order, slot_expert, slot_start, slot_count,
          num_slots, add, compact, up, ub);
    else if (tail)
      gguf_gemv_kernel<F, 1, 2, false, F::kValues < 256, 2, false, 2, D><<<grid, 128, 0, stream>>>(
          out, out_ld, xh, row_div, k, n, cols, gp, gb, w_stride, order, slot_expert, slot_start, slot_count,
          num_slots, add, compact, up, ub);
    else if (planned && F::kPlanar && !iq_kernel_type<F>())
      gguf_gemv_kernel<F, 1, 2, false, false, 2, true, 2, D><<<grid, 128, 0, stream>>>(
          out, out_ld, xh, row_div, k, n, cols, gp, gb, w_stride, order, slot_expert, slot_start, slot_count,
          num_slots, add, compact, up, ub);
    else
      gguf_gemv_kernel<F, 1, 2, false, false, 2, false, 2, D><<<grid, 128, 0, stream>>>(
          out, out_ld, xh, row_div, k, n, cols, gp, gb, w_stride, order, slot_expert, slot_start, slot_count,
          num_slots, add, compact, up, ub);
  });
  if (code != SEVENTY_OK || bad) return SEVENTY_ERR_INVALID_ARGUMENT;
  return launch_status();
}
}  // namespace
}  // namespace seventy

SEVENTY_API int seventy_gguf_gemv_swiglu_lora(void *out, int out_ld, const void *x, int row_div, int k, int n,
                                              int cols, int type, const void *gptrs, const void *gbase,
                                              const void *uptrs, const void *ubase, int64_t w_stride,
                                              const int32_t *order, const int32_t *slot_expert,
                                              const int32_t *slot_start, const int32_t *slot_count,
                                              const int32_t *num_slots, int max_slots, int compact, const float *add,
                                              cudaStream_t stream) {
  auto run = add != nullptr ? seventy::gemv_swiglu<2> : seventy::gemv_swiglu<1>;
  return run(out, out_ld, x, row_div, k, n, cols, type, gptrs, gbase, uptrs, ubase, w_stride, order, slot_expert,
             slot_start, slot_count, num_slots, max_slots, compact, add, stream);
}

SEVENTY_API int seventy_gguf_gemv_swiglu(void *out, int out_ld, const void *x, int row_div, int k, int n, int cols,
                                         int type, const void *gptrs, const void *gbase, const void *uptrs,
                                         const void *ubase, int64_t w_stride, const int32_t *order,
                                         const int32_t *slot_expert, const int32_t *slot_start,
                                         const int32_t *slot_count, const int32_t *num_slots, int max_slots,
                                         int compact, cudaStream_t stream) {
  return seventy_gguf_gemv_swiglu_lora(out, out_ld, x, row_div, k, n, cols, type, gptrs, gbase, uptrs, ubase, w_stride,
                                       order, slot_expert, slot_start, slot_count, num_slots, max_slots, compact,
                                       nullptr, stream);
}

SEVENTY_API int seventy_gguf_moe_gemm(void *out, int out_ld, const void *x, int row_div, int k, int n, int type,
                                      const void *wptrs, const void *wbase, int64_t w_stride, const int32_t *order,
                                      const int32_t *slot_expert, const int32_t *slot_start,
                                      const int32_t *slot_count, const int32_t *num_slots, int max_slots,
                                      const float *pair_weight, int compact, cudaStream_t stream) {
  using namespace seventy;
  if (out == nullptr || x == nullptr || (wptrs == nullptr && wbase == nullptr) || order == nullptr || k <= 0 ||
      k % 64 || n <= 0 || row_div < 1 || max_slots < 1 || (pair_weight == nullptr && out_ld < n))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (!aligned(x, 16)) return SEVENTY_ERR_MISALIGNED;
  int bad = 0;
  const int code = gemv_dispatch(type, [&](auto f) {
    using F = decltype(f);
    if (!fits<F>(k) || (is_tiled<F>::value && wbase != nullptr && !aligned(wbase, 64))) {
      bad = 1;
      return;
    }
    gguf_moe_gemm_kernel<F><<<dim3((n + kGemmRows - 1) / kGemmRows, max_slots), 128, 0, stream>>>(
        out, out_ld, static_cast<const half *>(x), row_div, k, n, static_cast<const uint8_t *const *>(wptrs),
        static_cast<const uint8_t *>(wbase), w_stride, order, slot_expert, slot_start, slot_count, num_slots,
        pair_weight, compact);
  });
  if (code != SEVENTY_OK || bad) return SEVENTY_ERR_INVALID_ARGUMENT;
  return launch_status();
}
