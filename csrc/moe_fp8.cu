#include "common.cuh"

/*
 * FP8 E4M3 routed experts (seventy/model/moe.py Fp8Experts: Hugging Face block FP8, and FP8 with one scale per row)
 * without an FP16 copy. Volta has no FP8 arithmetic: the kernels decode the E4M3 bytes to FP16.
 *
 * Weights: each expert as seventy_dense_gemm_fp8 packs a weight, [n_padded / 32, k / 64, 32 lanes, 64 bytes]: lane l
 * of a 32-column tile holds column 8 ((l >> 2) & 3) + (l & 3) + 4 (l >= 16) (the B fragment column of mma.m8n8k4),
 * 64 values of k in order. An E4M3 byte becomes the FP16 value e4m3 * 2^-8 without rounding (sign to bit 15, the 7
 * other bits to bits 13..7; subnormals included), so the tensor cores multiply exact values and add in FP32.
 * Scales, per expert (at e * s_stride floats, or through the pointer table sptrs):
 *   SCALE 1, block FP8: one FP32 scale per (tile, 64-k step), the block scale times 2^8; the 16 products of a step go
 *     to fresh FP32 accumulators, which add to the sums times the step's scale (fmaf).
 *   SCALE 0, FP8 with a scale per row: one FP32 factor per column (the row scale times 2^8), times the sum.
 *
 * seventy_moe_fp8: the grouped expert product of csrc/moe.cu (seventy_moe_plan's slots of up to 8 pairs of one expert
 * in decode steps, 16 in prompt steps, compact rows) with the structure of moe_mma_wk_kernel (csrc/nvfp4_gemm.cu): one
 * block of 8 warps per (32-column tile, slot); the warps split the 64-k steps into contiguous ranges (fixed by k), each
 * warp stages its own activation rows (gathered through the slot's rows) one step ahead, and warp 0 adds the partial
 * tiles in warp order. A block reads its slot with one round of loads, then issues the loads of its pair rows and of
 * its first weight step together (no block barrier before the main loop): a small decode launch waits fewer memory
 * round trips before the weight bytes arrive. A row's sums do not depend on the other rows of its slot or of the step.
 * Weights are read at e * w_stride bytes or through the pointer table wptrs (int64 [experts]), which may point into
 * mapped host memory for experts kept off the GPU (expert offload): the same values in the same order, so the same
 * bits. Output: FP16 out[row, n], or with pair_weight FP32 out[row, n] times pair_weight[pair].
 *
 * seventy_moe_fp8_dequant: one expert's FP16 weight [n, k] (row-major) for cuBLAS in prompt steps: each value is the
 * FP32 product (e4m3 * 2^-8) * scale, rounded once to FP16: the bits of FP16(FP32(e4m3) * block or row scale).
 */

namespace seventy {
namespace {

constexpr int kF8StepK = 64;
constexpr int kF8RowStride = 9;
constexpr int kF8Warps = 8;

__device__ __forceinline__ uint32_t f8_pair(uint32_t word, uint32_t sel) {
  uint32_t v;
  asm("prmt.b32 %0, %1, 0, %2;" : "=r"(v) : "r"(word), "r"(sel));
  return (v << 7) & 0xBF80BF80u;
}

/* Volatile loads: ptxas keeps them in program order and does not sink them toward their first use, so the prologue of
 * moe_fp8_kernel issues the first weight step and the pair rows before it waits for either. */
__device__ __forceinline__ uint4 f8_first(const uint4 *p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ float f8_first(const float *p) {
  float v;
  asm volatile("ld.volatile.global.f32 %0, [%1];" : "=f"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ int f8_first(const int32_t *p) {
  int v;
  asm volatile("ld.volatile.global.s32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

/* One 64-k step of MT m-tiles: the lane's 64 E4M3 values (w[0..3], k ascending) times the staged activations. */
template <int MT>
__device__ __forceinline__ void f8_step(float (&acc)[MT][8], const uint4 *stage, const uint4 (&w)[4], int idx) {
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t lo = (i & 1) ? w[i >> 1].z : w[i >> 1].x;
    const uint32_t hi = (i & 1) ? w[i >> 1].w : w[i >> 1].y;
    const uint32_t b0 = f8_pair(lo, 0x9180u);
    const uint32_t b1 = f8_pair(lo, 0xB3A2u);
    const uint32_t b2 = f8_pair(hi, 0x9180u);
    const uint32_t b3 = f8_pair(hi, 0xB3A2u);
#pragma unroll
    for (int t = 0; t < MT; ++t) {
      const uint4 a = stage[(t * 8 + idx) * kF8RowStride + i];
      mma_m8n8k4(acc[t], a.x, a.y, b0, b1);
      mma_m8n8k4(acc[t], a.z, a.w, b2, b3);
    }
  }
}

template <int MT, int SCALE>
__global__ void __launch_bounds__(kF8Warps * 32, MT == 1 ? 3 : 2) moe_fp8_kernel(
    void *out, const half *x, int row_div, const uint8_t *w_all, const float *s_all, const int64_t *wptrs,
    const int64_t *sptrs, int64_t w_stride, int64_t s_stride, int n, int n_tiles, int k, const int32_t *order,
    const int32_t *slot_expert, const int32_t *slot_start, const int32_t *slot_count, const int32_t *num_slots,
    const float *pair_weight, int compact) {
  constexpr int kRows = MT * 8;
  constexpr int kLoads = kRows * 8 / 32;
  extern __shared__ uint4 f8_smem[];
  __shared__ int pair_of[kRows];
  auto stage = reinterpret_cast<uint4 (*)[kRows * kF8RowStride]>(f8_smem);
  float *red = reinterpret_cast<float *>(f8_smem);
  const int slot = blockIdx.y;
  const int num = __ldg(num_slots);
  const int e = __ldg(slot_expert + slot);
  const int start = __ldg(slot_start + slot);
  const int count = __ldg(slot_count + slot);
  if (slot >= num || (e | start | count) < 0) return;
  const int m = min(count, kRows);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int tile = blockIdx.x;
  const int ksteps = k / kF8StepK;
  const int s0 = warp * ksteps / kF8Warps;
  const int s1 = (warp + 1) * ksteps / kF8Warps;
  const int steps = s1 - s0;
  const int quad = (lane >> 2) & 3;
  const int idx = (lane & 3) + ((lane >> 4) << 2);
  const uint8_t *wbase = wptrs != nullptr ? reinterpret_cast<const uint8_t *>(__ldg(wptrs + e)) : w_all + e * w_stride;
  const float *sbase = sptrs != nullptr ? reinterpret_cast<const float *>(__ldg(sptrs + e)) : s_all + e * s_stride;
  const uint4 *wp = reinterpret_cast<const uint4 *>(wbase) + (static_cast<int64_t>(tile) * ksteps + s0) * 128 +
                    lane * 4;
  const float *sp = sbase + static_cast<int64_t>(tile) * ksteps + s0;
  uint4 wb[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) wb[i] = f8_first(wp + i);
  const float sc0 = SCALE == 1 ? f8_first(sp) : 0.0f;
  float sc = sc0;
  const int32_t *pairs = order + start;
  const int pair_mine = f8_first(pairs + min(static_cast<int>(threadIdx.x), m - 1));
  const uint4 *xbase = reinterpret_cast<const uint4 *>(x) + s0 * 8 + (lane & 7);
  int64_t xrow[kLoads];
#pragma unroll
  for (int l = 0; l < kLoads; ++l) {
    const int r = min((lane >> 3) + 4 * l, m - 1);
    const int pair = f8_first(pairs + r);
    xrow[l] = static_cast<int64_t>((compact & 1) ? start + r : pair / row_div) * (k / 8);
  }
  const int dst0 = (lane >> 3) * kF8RowStride + (lane & 7);

  float acc[MT][8];
#pragma unroll
  for (int t = 0; t < MT; ++t)
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[t][j] = 0.0f;

  uint4 *mine = stage[warp];
  uint4 ar[kLoads];
  if (steps > 0) {
#pragma unroll
    for (int l = 0; l < kLoads; ++l) mine[dst0 + 4 * kF8RowStride * l] = __ldg(xbase + xrow[l]);
  }
  if (threadIdx.x < kRows) pair_of[threadIdx.x] = pair_mine;
  __syncwarp();
  for (int s = 0; s < steps; ++s) {
    const bool more = s + 1 < steps;
    uint4 cur[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) cur[i] = wb[i];
    const float cs = sc;
    if (more) {
#pragma unroll
      for (int l = 0; l < kLoads; ++l) ar[l] = __ldg(xbase + xrow[l] + (s + 1) * 8);
#pragma unroll
      for (int i = 0; i < 4; ++i) wb[i] = __ldg(wp + static_cast<int64_t>(s + 1) * 128 + i);
      if constexpr (SCALE == 1) sc = __ldg(sp + s + 1);
    }
    if constexpr (SCALE == 1) {
      float part[MT][8];
#pragma unroll
      for (int t = 0; t < MT; ++t)
#pragma unroll
        for (int j = 0; j < 8; ++j) part[t][j] = 0.0f;
      f8_step<MT>(part, mine, cur, idx);
#pragma unroll
      for (int t = 0; t < MT; ++t)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[t][j] = fmaf(part[t][j], cs, acc[t][j]);
    } else {
      f8_step<MT>(acc, mine, cur, idx);
    }
    __syncwarp();
    if (more) {
#pragma unroll
      for (int l = 0; l < kLoads; ++l) mine[dst0 + 4 * kF8RowStride * l] = ar[l];
    }
    __syncwarp();
  }

  __syncthreads();
  if (warp > 0) {
#pragma unroll
    for (int t = 0; t < MT; ++t)
#pragma unroll
      for (int j = 0; j < 8; ++j) red[((warp - 1) * kRows * 8 + t * 64 + j * 8) * 4 + lane] = acc[t][j];
  }
  __syncthreads();
  if (warp > 0) return;
#pragma unroll
  for (int t = 0; t < MT; ++t)
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float v = acc[t][j];
#pragma unroll
      for (int w = 0; w < kF8Warps - 1; ++w) v += red[(w * kRows * 8 + t * 64 + j * 8) * 4 + lane];
      const int row = t * 8 + (idx & 1) + 2 * ((j >> 1) & 1) + 4 * (idx >> 2);
      const int col = tile * 32 + quad * 8 + (j & 1) + 2 * ((idx >> 1) & 1) + 4 * (j >> 2);
      if (row >= m || col >= n) continue;
      const int p = pair_of[row];
      const int64_t orow = (compact & 2) ? start + row : p;
      const float y = SCALE == 1 ? v : v * __ldg(sbase + col);
      if (pair_weight != nullptr)
        static_cast<float *>(out)[orow * n + col] = y * pair_weight[p];
      else
        static_cast<half *>(out)[orow * n + col] = __float2half_rn(y);
    }
}

/* One warp per (tile, 64-k step): lane l decodes its column's 64 values and writes them to row col of out. */
template <int SCALE>
__global__ void __launch_bounds__(256) moe_fp8_dequant_kernel(half *out, const uint8_t *wpk, const float *scales,
                                                              int n, int n_tiles, int k) {
  const int ksteps = k / kF8StepK;
  const int item = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (item >= n_tiles * ksteps) return;
  const int tile = item / ksteps, step = item % ksteps;
  const int lane = threadIdx.x & 31;
  const int col = tile * 32 + 8 * ((lane >> 2) & 3) + (lane & 3) + 4 * (lane >> 4);
  if (col >= n) return;
  const uint4 *src = reinterpret_cast<const uint4 *>(wpk) + static_cast<int64_t>(item) * 128 + lane * 4;
  const float s = SCALE == 1 ? __ldg(scales + item) : __ldg(scales + col);
  uint4 *dst = reinterpret_cast<uint4 *>(out + static_cast<int64_t>(col) * k + step * kF8StepK);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint4 w = __ldg(src + i);
    const uint32_t words[4] = {w.x, w.y, w.z, w.w};
    uint32_t h[8];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const uint32_t bits = f8_pair(words[q], hh ? 0xB3A2u : 0x9180u);
        const float2 f = __half22float2(*reinterpret_cast<const __half2 *>(&bits));
        const __half2 r = __halves2half2(__float2half_rn(f.x * s), __float2half_rn(f.y * s));
        h[2 * q + hh] = *reinterpret_cast<const uint32_t *>(&r);
      }
    }
    dst[2 * i] = make_uint4(h[0], h[1], h[2], h[3]);
    dst[2 * i + 1] = make_uint4(h[4], h[5], h[6], h[7]);
  }
}

}  // namespace
}  // namespace seventy

SEVENTY_API int seventy_moe_fp8(void *out, const void *x, int row_div, const void *w_all, const float *s_all,
                                const void *wptrs, const void *sptrs, int64_t w_stride, int64_t s_stride, int n,
                                int n_padded, int k, int scale_kind, const int32_t *order,
                                const int32_t *slot_expert, const int32_t *slot_start, const int32_t *slot_count,
                                const int32_t *num_slots, int max_slots, int rows, const float *pair_weight,
                                int compact, cudaStream_t stream) {
  using namespace seventy;
  if (out == nullptr || x == nullptr || order == nullptr || slot_expert == nullptr || slot_start == nullptr ||
      slot_count == nullptr || num_slots == nullptr || ((w_all == nullptr || s_all == nullptr) &&
                                                        (wptrs == nullptr || sptrs == nullptr)) ||
      n <= 0 || n_padded < n || n_padded % 32 || k <= 0 || k % kF8StepK || max_slots < 1 || row_div < 1 ||
      (rows != 8 && rows != 16) || (scale_kind != 0 && scale_kind != 1) || w_stride < 0 ||
      s_stride < 0)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (!aligned(x, 16) || !aligned(w_all, 16) || !aligned(s_all, 4) || !aligned(out, 4))
    return SEVENTY_ERR_MISALIGNED;
  const int n_tiles = n_padded / 32;
  const auto *xh = static_cast<const half *>(x);
  const auto *wa = static_cast<const uint8_t *>(w_all);
  const auto *wp = static_cast<const int64_t *>(wptrs);
  const auto *sp = static_cast<const int64_t *>(sptrs);
  const dim3 grid(n_tiles, max_slots);
#define SEVENTY_MOE_FP8(MT, S)                                                                                     \
  moe_fp8_kernel<MT, S><<<grid, kF8Warps * 32, kF8Warps * MT * 8 * kF8RowStride * sizeof(uint4), stream>>>(      \
      out, xh, row_div, wa, s_all, wp, sp, w_stride, s_stride, n, n_tiles, k, order, slot_expert, slot_start,      \
      slot_count, num_slots, pair_weight, compact)
  if (rows == 8) {
    if (scale_kind == 1) SEVENTY_MOE_FP8(1, 1);
    else SEVENTY_MOE_FP8(1, 0);
  } else {
    if (scale_kind == 1) SEVENTY_MOE_FP8(2, 1);
    else SEVENTY_MOE_FP8(2, 0);
  }
#undef SEVENTY_MOE_FP8
  return launch_status();
}

SEVENTY_API int seventy_moe_fp8_dequant(void *out, const void *wpk, const float *scales, int n, int n_padded, int k,
                                        int scale_kind, cudaStream_t stream) {
  using namespace seventy;
  if (out == nullptr || wpk == nullptr || scales == nullptr || n <= 0 || n_padded < n || n_padded % 32 || k <= 0 ||
      k % kF8StepK || (scale_kind != 0 && scale_kind != 1))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (!aligned(out, 16) || !aligned(wpk, 16) || !aligned(scales, 4)) return SEVENTY_ERR_MISALIGNED;
  const int items = n_padded / 32 * (k / kF8StepK);
  const unsigned blocks = static_cast<unsigned>((items + 7) / 8);
  if (scale_kind == 1)
    moe_fp8_dequant_kernel<1><<<blocks, 256, 0, stream>>>(static_cast<half *>(out), static_cast<const uint8_t *>(wpk),
                                                          scales, n, n_padded / 32, k);
  else
    moe_fp8_dequant_kernel<0><<<blocks, 256, 0, stream>>>(static_cast<half *>(out), static_cast<const uint8_t *>(wpk),
                                                          scales, n, n_padded / 32, k);
  return launch_status();
}
