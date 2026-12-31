#include "common.cuh"

/*
 * moe_mma_wide_kernel: the grouped NVFP4 expert product of csrc/nvfp4_gemm.cu (moe_mma_kernel) for prefill slots of
 * up to 64 rows, with two 32-column tiles per warp. The structure is that of moe_mma_kernel with MT = 8: the slot's
 * activation rows (gathered through the plan's order) go to shared memory once per 64-k step (double buffered), and
 * each lane decodes the 64 codes of its column per tile. Each fragment of A that a warp reads from shared memory
 * feeds the products of both tiles, so a warp issues half the shared-memory loads per product. The weights and
 * the activations of the next step load during the current step (one step ahead), and the k loop is not unrolled,
 * so that the loop body fits the instruction cache.
 *
 * Every accumulator sees the products of moe_mma_kernel in the same order (64-k steps in order; inside a step k-groups
 * 0..7, each as the products of its k 0..3 then k 4..7), and the epilogue is the same: alpha, the activation, the pair
 * weight, one rounding. The outputs are therefore bitwise equal to moe_mma_kernel's. A slot without pairs ends at
 * once.
 */

namespace seventy {
namespace {

constexpr int kWideStepK = 64;
constexpr int kWideRowStride = 9;
constexpr int kWideRows = 64;
constexpr int kWideOutStride = 33;

__device__ __forceinline__ uint32_t wide_code_pair(uint32_t x) {
  return (x & 0x80008000u) | ((x >> 3) & 0x0E000E00u);
}

__device__ __forceinline__ uint32_t wide_hmul2(uint32_t a, __half2 s) {
  __half2 h = *reinterpret_cast<__half2 *>(&a);
  h = __hmul2(h, s);
  return *reinterpret_cast<uint32_t *>(&h);
}

template <int SG>
__device__ __forceinline__ uint32_t wide_scale_word(const uint32_t *base, int64_t i) {
  if constexpr (SG == 32) {
    const uint32_t v = __ldg(reinterpret_cast<const uint16_t *>(base) + i);
    return __byte_perm(v, 0, 0x1100);
  } else {
    return __ldg(base + i);
  }
}

template <int W>
struct WideStage {
  static constexpr int kUint4 = kWideRows * kWideRowStride;
  static constexpr int kLoads = (kWideRows * 8 + W * 32 - 1) / (W * 32);
};

template <int W>
__device__ __forceinline__ void wide_load_rows(uint4 (&r)[WideStage<W>::kLoads], const half *x, const int *xrow,
                                               int m, int k, int kbase) {
#pragma unroll
  for (int l = 0; l < WideStage<W>::kLoads; ++l) {
    const int idx = threadIdx.x + l * W * 32;
    const int row = idx >> 3;
    const int part = idx & 7;
    r[l] = make_uint4(0, 0, 0, 0);
    if (row < m && idx < kWideRows * 8)
      r[l] = __ldg(reinterpret_cast<const uint4 *>(x + static_cast<int64_t>(xrow[row]) * k + kbase + part * 8));
  }
}

template <int W>
__device__ __forceinline__ void wide_store_rows(uint4 *stage, const uint4 (&r)[WideStage<W>::kLoads]) {
#pragma unroll
  for (int l = 0; l < WideStage<W>::kLoads; ++l) {
    const int idx = threadIdx.x + l * W * 32;
    if (idx < kWideRows * 8) stage[(idx >> 3) * kWideRowStride + (idx & 7)] = r[l];
  }
}

/*
 * One 64-k step of NT tiles: two passes of 4 k-groups (the loop over the passes is not unrolled); in each k-group the
 * lane decodes the codes of its column of every tile, then multiplies them with the 8 m-tiles of staged rows.
 */
template <int NT>
__device__ __forceinline__ void wide_step(float (&acc)[8][NT][8], const uint4 *stage, const uint4 (&w)[NT][2],
                                          const uint32_t (&sw)[NT], int idx) {
  const __half2 two15 = __float2half2_rn(32768.0f);
  __half2 s01[NT], s23[NT];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    uint32_t sbits = ((sw[nt] & 0xffu) << 7) | (((sw[nt] >> 8) & 0xffu) << 23);
    s01[nt] = __hmul2(*reinterpret_cast<__half2 *>(&sbits), two15);
    sbits = (((sw[nt] >> 16) & 0xffu) << 7) | ((sw[nt] >> 24) << 23);
    s23[nt] = __hmul2(*reinterpret_cast<__half2 *>(&sbits), two15);
  }
#pragma unroll 1
  for (int h = 0; h < 2; ++h) {
    uint32_t words[NT][4];
    __half2 s_lo[NT], s_hi[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const uint4 v = h ? w[nt][1] : w[nt][0];
      words[nt][0] = v.x;
      words[nt][1] = v.y;
      words[nt][2] = v.z;
      words[nt][3] = v.w;
      s_lo[nt] = h ? __low2half2(s23[nt]) : __low2half2(s01[nt]);
      s_hi[nt] = h ? __high2half2(s23[nt]) : __high2half2(s01[nt]);
    }
    const uint4 *st = stage + 4 * h;
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) {
      uint32_t b[NT][4];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const __half2 s = jj < 2 ? s_lo[nt] : s_hi[nt];
        const uint32_t v = words[nt][jj];
        b[nt][0] = wide_hmul2(wide_code_pair(v), s);
        b[nt][1] = wide_hmul2(wide_code_pair(v << 4), s);
        b[nt][2] = wide_hmul2(wide_code_pair(v << 8), s);
        b[nt][3] = wide_hmul2(wide_code_pair(v << 12), s);
      }
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        const uint4 a = st[(t * 8 + idx) * kWideRowStride + jj];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          mma_m8n8k4(acc[t][nt], a.x, a.y, b[nt][0], b[nt][1]);
          mma_m8n8k4(acc[t][nt], a.z, a.w, b[nt][2], b[nt][3]);
        }
      }
    }
  }
}

template <int NT, int W, int ACT, int SG>
__global__ void __launch_bounds__(W * 32) moe_mma_wide_kernel(void *out, const half *x, int row_div,
                                                              const uint4 *wpk_all, const uint32_t *wsc_all,
                                                              const float *alpha_all, const uint4 *const *wpk_ptrs,
                                                              const uint32_t *const *wsc_ptrs, int64_t w_stride,
                                                              int64_t s_stride, int n, int n_tiles, int k,
                                                              const int32_t *order, const int32_t *slot_expert,
                                                              const int32_t *slot_start, const int32_t *slot_count,
                                                              const int32_t *num_slots, const float *pair_weight,
                                                              int compact, float clamp) {
  const float inv_clamp = clamp > 0.0f ? 1.0f / clamp : 0.0f;
  constexpr int kStageBytes = 2 * WideStage<W>::kUint4 * 16;
  constexpr int kOutBytes = W * kWideRows * kWideOutStride * 4;
  __shared__ uint4 raw[(kStageBytes > kOutBytes ? kStageBytes : kOutBytes) / 16];
  auto smem = reinterpret_cast<uint4 (*)[WideStage<W>::kUint4]>(raw);
  __shared__ int xrow[kWideRows];
  __shared__ int pair_of[kWideRows];
  const int slot = blockIdx.y;
  if (slot >= *num_slots) return;
  const int e = slot_expert[slot], start = slot_start[slot], m = min(slot_count[slot], kWideRows);
  if (m <= 0) return;
  for (int r = threadIdx.x; r < kWideRows; r += blockDim.x) {
    const int p = r < m ? order[start + r] : 0;
    pair_of[r] = p;
    xrow[r] = r < m ? ((compact & 1) ? start + r : p / row_div) : 0;
  }
  __syncthreads();
  const int lane = threadIdx.x & 31;
  const int tile0 = (blockIdx.x * W + (threadIdx.x >> 5)) * NT;
  const int steps = k / kWideStepK;
  const int quad = (lane >> 2) & 3;
  const int idx = (lane & 3) + ((lane >> 4) << 2);
  const uint4 *wbase = wpk_ptrs != nullptr ? wpk_ptrs[e] : wpk_all + e * w_stride;
  const uint32_t *sbase = wsc_ptrs != nullptr ? wsc_ptrs[e] : wsc_all + e * s_stride;
  const float *alpha = alpha_all + static_cast<int64_t>(e) * n_tiles * 32;
  const uint4 *wp[NT];
  int64_t sp[NT];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    const int tile = min(tile0 + nt, n_tiles - 1);
    wp[nt] = wbase + static_cast<int64_t>(tile) * (k / 32) * 32 + lane;
    sp[nt] = static_cast<int64_t>(tile) * steps * 32 + lane;
  }

  float acc[8][NT][8];
#pragma unroll
  for (int t = 0; t < 8; ++t)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
      for (int j = 0; j < 8; ++j) acc[t][nt][j] = 0.0f;

  uint4 wb[NT][2];
  uint32_t sb[NT];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    wb[nt][0] = __ldg(wp[nt]);
    wb[nt][1] = __ldg(wp[nt] + 32);
    sb[nt] = wide_scale_word<SG>(sbase, sp[nt]);
  }
  uint4 ar[WideStage<W>::kLoads];
  wide_load_rows<W>(ar, x, xrow, m, k, 0);
  wide_store_rows<W>(smem[0], ar);
  __syncthreads();

  for (int s = 0; s < steps; ++s) {
    const bool more = s + 1 < steps;
    uint4 nb[NT][2];
    uint32_t ns[NT];
    if (more) {
      wide_load_rows<W>(ar, x, xrow, m, k, (s + 1) * kWideStepK);
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        nb[nt][0] = __ldg(wp[nt] + static_cast<int64_t>(2 * (s + 1)) * 32);
        nb[nt][1] = __ldg(wp[nt] + static_cast<int64_t>(2 * (s + 1) + 1) * 32);
        ns[nt] = wide_scale_word<SG>(sbase, sp[nt] + static_cast<int64_t>(s + 1) * 32);
      }
    }
    wide_step<NT>(acc, smem[s & 1], wb, sb, idx);
    if (more) {
      wide_store_rows<W>(smem[(s + 1) & 1], ar);
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        wb[nt][0] = nb[nt][0];
        wb[nt][1] = nb[nt][1];
        sb[nt] = ns[nt];
      }
    }
    __syncthreads();
  }

  float *tile_out = reinterpret_cast<float *>(raw) + (threadIdx.x >> 5) * kWideRows * kWideOutStride;
  const int rbase = (idx & 1) + 4 * (idx >> 2);
  const int cbase = quad * 8 + 2 * ((idx >> 1) & 1);
  const int pc = 2 * (lane & 15);
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
    for (int t = 0; t < 8; ++t)
#pragma unroll
      for (int j = 0; j < 8; ++j)
        tile_out[(t * 8 + rbase + 2 * ((j >> 1) & 1)) * kWideOutStride + cbase + (j & 1) + 4 * (j >> 2)] =
            acc[t][nt][j];
    __syncwarp();
    const int col = (tile0 + nt) * 32 + pc;
    if (tile0 + nt < n_tiles && col < n) {
      const bool pair = col + 1 < n && (n & 1) == 0;
      const float al0 = __ldg(alpha + col);
      const float al1 = col + 1 < n ? __ldg(alpha + col + 1) : 0.0f;
#pragma unroll 1
      for (int row = lane >> 4; row < m; row += 2) {
        float v0 = tile_out[row * kWideOutStride + pc] * al0;
        float v1 = tile_out[row * kWideOutStride + pc + 1] * al1;
        if constexpr (ACT == 3) {
          const int64_t at = ((compact & 2) ? start + row : pair_of[row]) * static_cast<int64_t>(n) + col;
          const float *add = pair_weight + at;
          if (add[0] != 0.0f) v0 += add[0];
          if (col + 1 < n && add[1] != 0.0f) v1 += add[1];
        }
        if constexpr (ACT == 1 || ACT == 3) {
          v0 = relu2_tanh_clamp(v0, clamp, inv_clamp);
          v1 = relu2_tanh_clamp(v1, clamp, inv_clamp);
        }
        const int p = pair_of[row];
        if (ACT != 3 && pair_weight != nullptr) {
          const float wgt = __ldg(pair_weight + p);
          v0 *= wgt;
          v1 *= wgt;
        }
        const int64_t o = (compact & 2) ? start + row : p;
        if (ACT != 3 && pair_weight != nullptr) {
          float *dst = static_cast<float *>(out) + o * n + col;
          if (pair) {
            *reinterpret_cast<float2 *>(dst) = make_float2(v0, v1);
          } else {
            dst[0] = v0;
            if (col + 1 < n) dst[1] = v1;
          }
        } else {
          half *dst = static_cast<half *>(out) + o * n + col;
          if (pair) {
            *reinterpret_cast<__half2 *>(dst) = __halves2half2(__float2half_rn(v0), __float2half_rn(v1));
          } else {
            dst[0] = __float2half_rn(v0);
            if (col + 1 < n) dst[1] = __float2half_rn(v1);
          }
        }
      }
    }
    __syncwarp();
  }
}

template <int ACT, int SG>
void moe_mma_wide_launch(void *out, const half *xh, int row_div, const uint4 *wp, const uint32_t *sp,
                         const float *alpha, const uint4 *const *wptrs, const uint32_t *const *sptrs,
                         int64_t w_stride, int64_t s_stride, int n, int n_tiles, int k, const int32_t *order,
                         const int32_t *slot_expert, const int32_t *slot_start, const int32_t *slot_count,
                         const int32_t *num_slots, int max_slots, const float *pair_weight, int compact, float clamp,
                         cudaStream_t stream) {
  constexpr int NT = 2, W = 4;
  const dim3 grid((n_tiles + W * NT - 1) / (W * NT), max_slots);
  static const bool carveout = [] {
    cudaFuncSetAttribute(moe_mma_wide_kernel<NT, W, ACT, SG>, cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    return true;
  }();
  (void)carveout;
  moe_mma_wide_kernel<NT, W, ACT, SG><<<grid, W * 32, 0, stream>>>(
      out, xh, row_div, wp, sp, alpha, wptrs, sptrs, w_stride, s_stride, n, n_tiles, k, order, slot_expert,
      slot_start, slot_count, num_slots, pair_weight, compact, clamp);
}

}  // namespace
}  // namespace seventy

SEVENTY_API int seventy_moe_mma_wide(void *out, const void *x, int row_div, const void *wpk, const void *wsc,
                                     const float *alpha, const void *wpk_ptrs, const void *wsc_ptrs,
                                     int64_t w_stride, int64_t s_stride, int n, int n_padded, int k,
                                     const int32_t *order, const int32_t *slot_expert, const int32_t *slot_start,
                                     const int32_t *slot_count, const int32_t *num_slots, int max_slots,
                                     const float *pair_weight, int compact, int act, float clamp, int scale_group,
                                     cudaStream_t stream) {
  using namespace seventy;
  if (act < 0 || act == 2 || act > 3 || (scale_group != 16 && scale_group != 32) ||
      (act == 3 && pair_weight == nullptr))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (out == nullptr || x == nullptr || alpha == nullptr || order == nullptr ||
      ((wpk == nullptr || wsc == nullptr) && (wpk_ptrs == nullptr || wsc_ptrs == nullptr)) || n <= 0 ||
      n_padded < n || n_padded % 32 || k <= 0 || k % kWideStepK || max_slots < 1 || row_div < 1)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (!aligned(x, 16) || !aligned(wpk, 16) || !aligned(wsc, 4) || !aligned(out, 8)) return SEVENTY_ERR_MISALIGNED;
  const int n_tiles = n_padded / 32;
  const auto *xh = static_cast<const half *>(x);
  const auto *wp = static_cast<const uint4 *>(wpk);
  const auto *sp = static_cast<const uint32_t *>(wsc);
  const auto *wptrs = static_cast<const uint4 *const *>(wpk_ptrs);
  const auto *sptrs = static_cast<const uint32_t *const *>(wsc_ptrs);
  auto go = [&](auto launch) {
    launch(out, xh, row_div, wp, sp, alpha, wptrs, sptrs, w_stride, s_stride, n, n_tiles, k, order, slot_expert,
           slot_start, slot_count, num_slots, max_slots, pair_weight, compact, clamp, stream);
  };
  if (act == 3 && scale_group == 32)
    go(moe_mma_wide_launch<3, 32>);
  else if (act == 3)
    go(moe_mma_wide_launch<3, 16>);
  else if (act == 1 && scale_group == 32)
    go(moe_mma_wide_launch<1, 32>);
  else if (act == 1)
    go(moe_mma_wide_launch<1, 16>);
  else if (scale_group == 32)
    go(moe_mma_wide_launch<0, 32>);
  else
    go(moe_mma_wide_launch<0, 16>);
  return launch_status();
}
