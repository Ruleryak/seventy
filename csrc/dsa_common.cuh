#pragma once

#include "common.cuh"

/*
 * Device helpers of the DSA kernels (csrc/dsa.cu and csrc/dsa_prefill.cu): sizes, the E4M3 key bytes as FP16 for
 * the tensor cores, the order key of a score, the rows and groups of a step, and the bin search of a histogram.
 * index_score is the one place where a key score is formed, so that every selector gets the same FP32 values.
 */

namespace seventy {
namespace {

constexpr int kIdxDim = 128;
constexpr int kIdxHeads = 4;
constexpr int kHeadDim = 256;
constexpr int kBins = 2048;
constexpr int kBinShift = 21;
constexpr int kTile = 128;
constexpr int kMaxTop = 2048;
constexpr int kMaxGroups = 512;
constexpr int kAttnTile = 64;
constexpr int kAttnHeads = 16;
constexpr int kAttnQStride = kHeadDim + 8;
constexpr int kAttnKStride = kHeadDim + 4;
constexpr int kAttnVStride = kHeadDim + 32;
constexpr int kAttnPStride = kAttnTile + 8;
constexpr int kAttnOStride = kHeadDim + 4;

__device__ __forceinline__ uint32_t e4m3x2_to_half2(uint32_t u) {
  return (u & 0x80008000u) | ((u >> 1) & 0x3f803f80u);
}

__device__ __forceinline__ uint32_t order_key(float v) {
  uint32_t u = __float_as_uint(v);
  if ((u << 1) == 0) u = 0;
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

/*
 * The part of a key score that one lane holds after the products: w0 relu(a0) + w2 relu(a2) for two heads of a
 * row, with the rounding steps fixed (a product, then a fused multiply-add), so that all selectors agree bitwise.
 */
__device__ __forceinline__ float index_score(float w0, float a0, float w2, float a2) {
  return __fmaf_rn(w0, fmaxf(a0, 0.0f), __fmul_rn(w2, fmaxf(a2, 0.0f)));
}

__device__ __forceinline__ int seq_of_row(const int *query_start, int num_seqs, int t) {
  int b = 0;
  while (b + 1 < num_seqs && query_start[b + 1] <= t) ++b;
  return b;
}

struct Group {
  int seq, first, rows, last_visible, tiles;
};

__device__ __forceinline__ Group group_info(int g, const int *query_start, const int *context_lens, int groups_per_seq,
                                            int rows_per, int row0, int rows, int top) {
  Group out{g / groups_per_seq, 0, 0, 0, 0};
  const int lo = max(query_start[out.seq], row0), hi = min(query_start[out.seq + 1], row0 + rows);
  out.first = lo + (g % groups_per_seq) * rows_per;
  out.rows = max(0, min(hi, out.first + rows_per) - out.first);
  if (out.rows == 0) return out;
  out.last_visible = context_lens[out.seq] + (out.first + out.rows - 1 - query_start[out.seq]) + 1;
  out.tiles = out.last_visible > top ? (out.last_visible + kTile - 1) / kTile : 0;
  return out;
}

template <typename T, int kU = 8>
__device__ __forceinline__ void copy_batched(T *dst, const T *src, int n) {
  for (int i0 = threadIdx.x; i0 < n; i0 += kU * blockDim.x) {
    T v[kU];
#pragma unroll
    for (int u = 0; u < kU; ++u) {
      const int i = i0 + u * blockDim.x;
      if (i < n) v[u] = src[i];
    }
#pragma unroll
    for (int u = 0; u < kU; ++u) {
      const int i = i0 + u * blockDim.x;
      if (i < n) dst[i] = v[u];
    }
  }
}

/*
 * The bin T of a 2048-bin histogram (h, in shared memory) that holds the need-th largest value (counting from the
 * highest bin), and the count of the bins above it. Every thread gets both. blockDim.x: a multiple of 32 that
 * divides 2048. scratch: kScratch ints of shared memory.
 */
constexpr int kScratch = 68;

__device__ __forceinline__ int2 threshold_bin(const int *h, int need, int *scratch) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, warps = blockDim.x >> 5;
  const int per = kBins / blockDim.x;
  int local = 0;
  for (int i = 0; i < per; ++i) local += h[tid * per + i];
  int incl = local;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += v;
  }
  if (tid == 0) {
    scratch[64] = 0;
    scratch[65] = 0;
  }
  if (lane == 31) scratch[warp] = incl;
  __syncthreads();
  if (warp == 0) {
    int v = lane < warps ? scratch[lane] : 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int u = __shfl_up_sync(0xffffffffu, v, o);
      if (lane >= o) v += u;
    }
    scratch[32 + lane] = v;
  }
  __syncthreads();
  const int before = warp > 0 ? scratch[32 + warp - 1] : 0, total = scratch[32 + warps - 1];
  const int above_me = total - (before + incl);
  if (above_me < need && above_me + local >= need) {
    int cum = above_me;
    for (int i = per - 1; i >= 0; --i) {
      const int c = h[tid * per + i];
      if (cum + c >= need) {
        scratch[64] = tid * per + i;
        scratch[65] = cum;
        break;
      }
      cum += c;
    }
  }
  __syncthreads();
  const int2 out = make_int2(scratch[64], scratch[65]);
  __syncthreads();
  return out;
}

__device__ __forceinline__ uint2 int8x4_to_half4(uint32_t w) {
  const uint32_t u = w ^ 0x80808080u;
  uint32_t lo = __byte_perm(u, 0x64646464u, 0x5140);
  uint32_t hi = __byte_perm(u, 0x64646464u, 0x7362);
  const __half2 bias = __float2half2_rn(1152.0f);
  const __half2 a = __hsub2(*reinterpret_cast<const __half2 *>(&lo), bias);
  const __half2 b = __hsub2(*reinterpret_cast<const __half2 *>(&hi), bias);
  return make_uint2(*reinterpret_cast<const uint32_t *>(&a), *reinterpret_cast<const uint32_t *>(&b));
}

__device__ __forceinline__ void mma_rr(float (&c)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

}  // namespace
}  // namespace seventy
