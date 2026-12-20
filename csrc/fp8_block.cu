#include "common.cuh"

#include <type_traits>

/*
 * FP8 E4M3 weights with one power-of-two scale per block of 32 input columns (MXFP8, and the FP8 linears of Mistral
 * 5 Nano), for 1 to 64 rows: out[m, n] = col_scale[n] * sum_k x[m, k] * e4m3[n, k] * 2^-8 * 2^d[n, k / 32], FP32
 * accumulation on the tensor cores (mma.m8n8k4), FP32 or FP16 output, optionally times row_scale[m] and through the
 * clamped squared ReLU (act 1: relu(c tanh(v / c))^2, c = clamp; c <= 0: relu(v)^2).
 *
 * The structure is that of dense_gemm_fp8_wk_kernel (csrc/dense_gemm.cu): one block of W warps per 32-column tile,
 * the warps split the block's range of 64-k steps, gridDim.y blocks split k for narrow weights (the last block of a
 * tile adds the partials in split order: the sums do not depend on timing). The weight layout is that of
 * seventy_dense_gemm_fp8: [n_padded / 32, k / 64, 32 lanes, 64 bytes]. The block exponents are one byte per block,
 * [n_padded / 32, k / 64, 32 lanes, 2 bytes] (the lane's column, k blocks 0..31 and 32..63 of the step): the byte
 * b = d + 15 is the exponent field of the FP16 number 2^d. The E4M3 value becomes FP16 times 2^-8 without rounding
 * (e4m3x2_to_half2, as dense_gemm.cu), and the product with 2^d is exact in FP16 for -7 <= d <= 7: the loader puts
 * the largest block of each row at d = 7 and keeps the rest of the row in col_scale (2^(e_max - 7 + 8)), so a row
 * whose block exponents span at most 14 is exact.
 *
 * staged = 1 runs fp8_block_bs_kernel (below), whose blocks share the staged activations: faster from about 32 rows.
 *
 * seventy_fp8_block_dequantize: the FP16 values e4m3 * 2^-8 * 2^d [n, k] (row-major) of such a weight, for cuBLAS in
 * prefill (the caller multiplies its output by col_scale).
 *
 * fmt 1 (both functions): int8 values with an FP16 scale per block of 32 (Q8_0's blocks, the option --dense-q8 of
 * Nano's dense projections): wex holds the lane's two FP16 block scales per 64-k step (uint32), relative to
 * col_scale; the products int8 * scale are FP16 (one rounding of 2^-11 relative).
 */

namespace seventy {
namespace {

constexpr int kFbStepK = 64;
constexpr int kFbRowStride = 9;

__device__ __forceinline__ uint32_t fb_e4m3x2_to_half2(uint32_t word, uint32_t sel) {
  uint32_t v;
  asm("prmt.b32 %0, %1, 0, %2;" : "=r"(v) : "r"(word), "r"(sel));
  return (v << 7) & 0xBF80BF80u;
}

__device__ __forceinline__ uint32_t fb_hmul2(uint32_t a, __half2 s) {
  __half2 h = *reinterpret_cast<__half2 *>(&a);
  h = __hmul2(h, s);
  return *reinterpret_cast<uint32_t *>(&h);
}

__device__ __forceinline__ __half2 fb_exponents(uint32_t e) {
  const uint32_t bits = ((e & 0xffu) << 10) | (((e >> 8) & 0xffu) << 26);
  return *reinterpret_cast<const __half2 *>(&bits);
}

/*
 * The block formats: FMT 0, E4M3 values with the exponent byte pair of a lane's step (uint16); FMT 1, int8 values
 * with two FP16 block scales per lane's step (uint32). An int8 pair becomes FP16 without rounding as
 * (0x64 << 8 | (x + 128)) - 1152 = x, then times the block scale.
 */
template <int FMT>
__device__ __forceinline__ uint32_t fb_scale_load(const void *base, int64_t i) {
  if constexpr (FMT == 1) return __ldg(static_cast<const uint32_t *>(base) + i);
  else return __ldg(static_cast<const uint16_t *>(base) + i);
}

template <int FMT>
__device__ __forceinline__ __half2 fb_scales(uint32_t e) {
  if constexpr (FMT == 1) return *reinterpret_cast<const __half2 *>(&e);
  else return fb_exponents(e);
}

template <int FMT>
__device__ __forceinline__ uint32_t fb_decode(uint32_t word, bool high, __half2 s) {
  if constexpr (FMT == 1) {
    uint32_t v;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(v) : "r"(word ^ 0x80808080u), "r"(0x64646464u),
        "r"(high ? 0x4342u : 0x4140u));
    __half2 h = *reinterpret_cast<__half2 *>(&v);
    h = __hmul2(__hsub2(h, __float2half2_rn(1152.0f)), s);
    return *reinterpret_cast<uint32_t *>(&h);
  } else {
    return fb_hmul2(fb_e4m3x2_to_half2(word, high ? 0xB3A2u : 0x9180u), s);
  }
}

__device__ __forceinline__ float fb_act(float v, int act, float clamp) {
  if (act == 0) return v;
  return relu2_tanh_clamp(v, clamp, clamp > 0.0f ? 1.0f / clamp : 0.0f);
}

template <int MT, int W, int FMT>
__global__ void __launch_bounds__(W * 32) fp8_block_wk_kernel(void *out, int out_fp32, const half *x,
                                                              const uint4 *wpk, const void *wex,
                                                              const float *col_scale, int m, int n, int k,
                                                              const float *row_scale, float *ws, int *counters,
                                                              int act, float clamp) {
  constexpr int kRows = MT * 8;
  constexpr int kLoads = kRows * 8 / 32;
  extern __shared__ uint4 fb_smem[];
  auto stage = reinterpret_cast<uint4 (*)[kRows * kFbRowStride]>(fb_smem);
  float *red = reinterpret_cast<float *>(fb_smem);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int tile = blockIdx.x;
  const int ksteps = k / kFbStepK;
  const int splits = gridDim.y;
  const int q0 = blockIdx.y * ksteps / splits;
  const int q1 = (blockIdx.y + 1) * ksteps / splits;
  const int s0 = q0 + warp * (q1 - q0) / W;
  const int s1 = q0 + (warp + 1) * (q1 - q0) / W;
  const int steps = s1 - s0;
  const int quad = (lane >> 2) & 3;
  const int idx = (lane & 3) + ((lane >> 4) << 2);
  const uint4 *wp = wpk + (static_cast<int64_t>(tile) * ksteps + s0) * 32 * 4 + lane * 4;
  const int64_t ep = (static_cast<int64_t>(tile) * ksteps + s0) * 32 + lane;
  const uint4 *xbase = reinterpret_cast<const uint4 *>(x) + s0 * 8 + (lane & 7);
  int xrow[kLoads];
#pragma unroll
  for (int l = 0; l < kLoads; ++l) xrow[l] = min((lane >> 3) + 4 * l, m - 1) * (k / 8);
  const int dst0 = (lane >> 3) * kFbRowStride + (lane & 7);

  float acc[MT][8];
#pragma unroll
  for (int t = 0; t < MT; ++t)
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[t][j] = 0.0f;

  uint4 *mine = stage[warp];
  uint4 ar[kLoads];
  uint4 wb[4];
  uint32_t eb = 0;
  if (steps > 0) {
#pragma unroll
    for (int l = 0; l < kLoads; ++l) mine[dst0 + 4 * kFbRowStride * l] = __ldg(xbase + xrow[l]);
#pragma unroll
    for (int i = 0; i < 4; ++i) wb[i] = __ldg(wp + i);
    eb = fb_scale_load<FMT>(wex, ep);
  }
  __syncwarp();
  for (int s = 0; s < steps; ++s) {
    const bool more = s + 1 < steps;
    uint4 cur[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) cur[i] = wb[i];
    const __half2 sc = fb_scales<FMT>(eb);
    if (more) {
#pragma unroll
      for (int l = 0; l < kLoads; ++l) ar[l] = __ldg(xbase + xrow[l] + (s + 1) * 8);
#pragma unroll
      for (int i = 0; i < 4; ++i) wb[i] = __ldg(wp + static_cast<int64_t>(s + 1) * 32 * 4 + i);
      eb = fb_scale_load<FMT>(wex, ep + static_cast<int64_t>(s + 1) * 32);
    }
    const __half2 s_lo = __low2half2(sc), s_hi = __high2half2(sc);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const __half2 sb = i < 4 ? s_lo : s_hi;
      const uint32_t lo = (i & 1) ? cur[i >> 1].z : cur[i >> 1].x;
      const uint32_t hi = (i & 1) ? cur[i >> 1].w : cur[i >> 1].y;
      const uint32_t b0 = fb_decode<FMT>(lo, false, sb);
      const uint32_t b1 = fb_decode<FMT>(lo, true, sb);
      const uint32_t b2 = fb_decode<FMT>(hi, false, sb);
      const uint32_t b3 = fb_decode<FMT>(hi, true, sb);
#pragma unroll
      for (int t = 0; t < MT; ++t) {
        const uint4 a = mine[(t * 8 + idx) * kFbRowStride + i];
        mma_m8n8k4(acc[t], a.x, a.y, b0, b1);
        mma_m8n8k4(acc[t], a.z, a.w, b2, b3);
      }
    }
    __syncwarp();
    if (more) {
#pragma unroll
      for (int l = 0; l < kLoads; ++l) mine[dst0 + 4 * kFbRowStride * l] = ar[l];
    }
    __syncwarp();
  }

  __syncthreads();
  if (warp > 0) {
#pragma unroll
    for (int t = 0; t < MT; ++t)
#pragma unroll
      for (int j = 0; j < 8; ++j) red[(warp - 1) * kRows * 32 + t * 256 + j * 32 + lane] = acc[t][j];
  }
  __syncthreads();
  if (warp > 0) return;
#pragma unroll
  for (int t = 0; t < MT; ++t)
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
      for (int w = 0; w < W - 1; ++w) acc[t][j] += red[w * kRows * 32 + t * 256 + j * 32 + lane];
  if (splits > 1) {
    float *part = ws + (static_cast<int64_t>(blockIdx.y) * gridDim.x + tile) * (kRows * 32);
#pragma unroll
    for (int t = 0; t < MT; ++t)
#pragma unroll
      for (int j = 0; j < 8; ++j) part[t * 256 + j * 32 + lane] = acc[t][j];
    __threadfence();
    __syncwarp();
    int last = 0;
    if (lane == 0) last = atomicAdd(counters + tile, 1) == splits - 1;
    if (!__shfl_sync(0xffffffffu, last, 0)) return;
    __threadfence();
#pragma unroll
    for (int t = 0; t < MT; ++t)
#pragma unroll
      for (int j = 0; j < 8; ++j) acc[t][j] = 0.0f;
    for (int p = 0; p < splits; ++p) {
      const float *src = ws + (static_cast<int64_t>(p) * gridDim.x + tile) * (kRows * 32);
#pragma unroll
      for (int t = 0; t < MT; ++t)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[t][j] += __ldcg(src + t * 256 + j * 32 + lane);
    }
    if (lane == 0) counters[tile] = 0;
  }
#pragma unroll
  for (int t = 0; t < MT; ++t)
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int row = t * 8 + (idx & 1) + 2 * ((j >> 1) & 1) + 4 * (idx >> 2);
      const int col = tile * 32 + quad * 8 + (j & 1) + 2 * ((idx >> 1) & 1) + 4 * (j >> 2);
      if (row >= m || col >= n) continue;
      float v = acc[t][j] * col_scale[col];
      if (row_scale != nullptr) v *= row_scale[row];
      v = fb_act(v, act, clamp);
      if (out_fp32) static_cast<float *>(out)[static_cast<int64_t>(row) * n + col] = v;
      else static_cast<half *>(out)[static_cast<int64_t>(row) * n + col] = __float2half_rn(v);
    }
}

template <int MT, int W, int FMT>
void launch_fb(void *out, int out_fp32, const half *x, const uint4 *wpk, const void *wex, const float *cs, int m,
               int n, int n_tiles, int k, int splits, const float *row_scale, float *ws, int *counters, int act,
               float clamp, cudaStream_t stream) {
  constexpr int kBytes = W * MT * 8 * kFbRowStride * static_cast<int>(sizeof(uint4));
  static_assert(kBytes >= (W - 1) * MT * 8 * 32 * static_cast<int>(sizeof(float)),
                "reduction must fit the staging area");
  if constexpr (kBytes > 48 * 1024) {
    static bool configured = false;
    if (!configured) {
      cudaFuncSetAttribute(fp8_block_wk_kernel<MT, W, FMT>, cudaFuncAttributeMaxDynamicSharedMemorySize, kBytes);
      configured = true;
    }
  }
  fp8_block_wk_kernel<MT, W, FMT><<<dim3(n_tiles, splits), W * 32, kBytes, stream>>>(
      out, out_fp32, x, wpk, wex, cs, m, n, k, row_scale, ws, counters, act, clamp);
}

template <int MT, int FMT>
void launch_fb_warps(int warps, void *out, int out_fp32, const half *x, const uint4 *wpk, const void *wex,
                     const float *cs, int m, int n, int n_tiles, int k, int splits, const float *row_scale, float *ws,
                     int *counters, int act, float clamp, cudaStream_t stream) {
  if (warps >= 8)
    launch_fb<MT, 8, FMT>(out, out_fp32, x, wpk, wex, cs, m, n, n_tiles, k, splits, row_scale, ws, counters, act, clamp,
                     stream);
  else if (warps >= 4)
    launch_fb<MT, 4, FMT>(out, out_fp32, x, wpk, wex, cs, m, n, n_tiles, k, splits, row_scale, ws, counters, act, clamp,
                     stream);
  else
    launch_fb<MT, 2, FMT>(out, out_fp32, x, wpk, wex, cs, m, n, n_tiles, k, splits, row_scale, ws, counters, act, clamp,
                     stream);
}

/*
 * fp8_block_bs_kernel: the same product for 17 to 64 rows, with the activations staged once per block: a block of W
 * warps takes W adjacent 32-column tiles (one per warp) and the k range of its gridDim.y split; each 64-k step of all
 * rows goes to shared memory once (double buffered) and every warp reads it there, so the activations are read
 * n_tiles / W times instead of n_tiles times. Splits add their partial tiles as in fp8_block_wk_kernel (the last
 * block of a tile group adds them in split order).
 */
template <int MT, int W, int FMT>
__global__ void __launch_bounds__(W * 32) fp8_block_bs_kernel(void *out, int out_fp32, const half *x,
                                                              const uint4 *wpk, const void *wex,
                                                              const float *col_scale, int m, int n, int n_tiles,
                                                              int k, const float *row_scale, float *ws,
                                                              int *counters, int act, float clamp) {
  constexpr int kRows = MT * 8;
  constexpr int kLoads = (kRows * 8 + W * 32 - 1) / (W * 32);
  __shared__ uint4 smem[2][kRows * kFbRowStride];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int tile = blockIdx.x * W + warp;
  const bool active = tile < n_tiles;
  const int ksteps = k / kFbStepK;
  const int splits = gridDim.y;
  const int s0 = blockIdx.y * ksteps / splits;
  const int s1 = (blockIdx.y + 1) * ksteps / splits;
  const int steps = s1 - s0;
  const int quad = (lane >> 2) & 3;
  const int idx = (lane & 3) + ((lane >> 4) << 2);
  const int safe = active ? tile : 0;
  const uint4 *wp = wpk + (static_cast<int64_t>(safe) * ksteps + s0) * 32 * 4 + lane * 4;
  const int64_t ep = (static_cast<int64_t>(safe) * ksteps + s0) * 32 + lane;

  float acc[MT][8];
#pragma unroll
  for (int t = 0; t < MT; ++t)
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[t][j] = 0.0f;

  auto load_a = [&](uint4 (&r)[kLoads], int kbase) {
#pragma unroll
    for (int l = 0; l < kLoads; ++l) {
      const int e = threadIdx.x + l * W * 32;
      const int row = e >> 3;
      r[l] = make_uint4(0, 0, 0, 0);
      if (row < m && e < kRows * 8)
        r[l] = __ldg(reinterpret_cast<const uint4 *>(x + static_cast<int64_t>(row) * k + kbase + (e & 7) * 8));
    }
  };
  auto store_a = [&](uint4 *stage, const uint4 (&r)[kLoads]) {
#pragma unroll
    for (int l = 0; l < kLoads; ++l) {
      const int e = threadIdx.x + l * W * 32;
      if (e < kRows * 8) stage[(e >> 3) * kFbRowStride + (e & 7)] = r[l];
    }
  };

  uint4 ar[kLoads];
  if (steps > 0) {
    load_a(ar, s0 * kFbStepK);
    store_a(smem[0], ar);
  }
  __syncthreads();
  uint4 wb[4];
  uint32_t eb = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) wb[i] = active && steps > 0 ? __ldg(wp + i) : make_uint4(0, 0, 0, 0);
  if (active && steps > 0) eb = fb_scale_load<FMT>(wex, ep);

  for (int s = 0; s < steps; ++s) {
    const bool more = s + 1 < steps;
    if (more) load_a(ar, (s0 + s + 1) * kFbStepK);
    uint4 cur[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) cur[i] = wb[i];
    const __half2 sc = fb_scales<FMT>(eb);
    if (active && more) {
#pragma unroll
      for (int i = 0; i < 4; ++i) wb[i] = __ldg(wp + static_cast<int64_t>(s + 1) * 32 * 4 + i);
      eb = fb_scale_load<FMT>(wex, ep + static_cast<int64_t>(s + 1) * 32);
    }
    if (active) {
      const uint4 *stage = smem[s & 1];
      const __half2 s_lo = __low2half2(sc), s_hi = __high2half2(sc);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const __half2 sb = i < 4 ? s_lo : s_hi;
        const uint32_t lo = (i & 1) ? cur[i >> 1].z : cur[i >> 1].x;
        const uint32_t hi = (i & 1) ? cur[i >> 1].w : cur[i >> 1].y;
        const uint32_t b0 = fb_decode<FMT>(lo, false, sb);
        const uint32_t b1 = fb_decode<FMT>(lo, true, sb);
        const uint32_t b2 = fb_decode<FMT>(hi, false, sb);
        const uint32_t b3 = fb_decode<FMT>(hi, true, sb);
#pragma unroll
        for (int t = 0; t < MT; ++t) {
          const uint4 a = stage[(t * 8 + idx) * kFbRowStride + i];
          mma_m8n8k4(acc[t], a.x, a.y, b0, b1);
          mma_m8n8k4(acc[t], a.z, a.w, b2, b3);
        }
      }
    }
    if (more) store_a(smem[(s + 1) & 1], ar);
    __syncthreads();
  }
  if (splits > 1) {
    if (active) {
      float *part = ws + (static_cast<int64_t>(blockIdx.y) * n_tiles + tile) * (kRows * 32);
#pragma unroll
      for (int t = 0; t < MT; ++t)
#pragma unroll
        for (int j = 0; j < 8; ++j) part[t * 256 + j * 32 + lane] = acc[t][j];
    }
    __threadfence();
    __syncthreads();
    __shared__ int last;
    if (threadIdx.x == 0) last = atomicAdd(counters + blockIdx.x, 1) == splits - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (!active) return;
#pragma unroll
    for (int t = 0; t < MT; ++t)
#pragma unroll
      for (int j = 0; j < 8; ++j) acc[t][j] = 0.0f;
    for (int p = 0; p < splits; ++p) {
      const float *src = ws + (static_cast<int64_t>(p) * n_tiles + tile) * (kRows * 32);
#pragma unroll
      for (int t = 0; t < MT; ++t)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[t][j] += __ldcg(src + t * 256 + j * 32 + lane);
    }
    if (warp == 0 && lane == 0) counters[blockIdx.x] = 0;
  }
  if (!active) return;
#pragma unroll
  for (int t = 0; t < MT; ++t)
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int row = t * 8 + (idx & 1) + 2 * ((j >> 1) & 1) + 4 * (idx >> 2);
      const int col = tile * 32 + quad * 8 + (j & 1) + 2 * ((idx >> 1) & 1) + 4 * (j >> 2);
      if (row >= m || col >= n) continue;
      float v = acc[t][j] * col_scale[col];
      if (row_scale != nullptr) v *= row_scale[row];
      v = fb_act(v, act, clamp);
      if (out_fp32) static_cast<float *>(out)[static_cast<int64_t>(row) * n + col] = v;
      else static_cast<half *>(out)[static_cast<int64_t>(row) * n + col] = __float2half_rn(v);
    }
}

template <int MT, int FMT>
void launch_fb_bs(int warps, void *out, int out_fp32, const half *x, const uint4 *wpk, const void *wex,
                  const float *cs, int m, int n, int n_tiles, int k, int splits, const float *row_scale, float *ws,
                  int *counters, int act, float clamp, cudaStream_t stream) {
  if (warps >= 8)
    fp8_block_bs_kernel<MT, 8, FMT><<<dim3((n_tiles + 7) / 8, splits), 256, 0, stream>>>(
        out, out_fp32, x, wpk, wex, cs, m, n, n_tiles, k, row_scale, ws, counters, act, clamp);
  else if (warps >= 4)
    fp8_block_bs_kernel<MT, 4, FMT><<<dim3((n_tiles + 3) / 4, splits), 128, 0, stream>>>(
        out, out_fp32, x, wpk, wex, cs, m, n, n_tiles, k, row_scale, ws, counters, act, clamp);
  else
    fp8_block_bs_kernel<MT, 2, FMT><<<dim3((n_tiles + 1) / 2, splits), 64, 0, stream>>>(
        out, out_fp32, x, wpk, wex, cs, m, n, n_tiles, k, row_scale, ws, counters, act, clamp);
}

template <int FMT>
__global__ void fp8_block_dequantize_kernel(half *out, const uint32_t *wpk, const void *wex, int n, int k) {
  const int tile = blockIdx.x;
  const int step = blockIdx.y;
  const int lane = threadIdx.x >> 4;
  const int word = threadIdx.x & 15;
  const int ksteps = k / kFbStepK;
  const int col = tile * 32 + 8 * ((lane >> 2) & 3) + (lane & 3) + 4 * (lane >= 16);
  if (col >= n) return;
  const int64_t base = (static_cast<int64_t>(tile) * ksteps + step) * 32 + lane;
  const uint32_t w = wpk[base * 16 + word];
  const __half2 sc = fb_scales<FMT>(fb_scale_load<FMT>(wex, base));
  const __half2 sb = (word * 4) < 32 ? __low2half2(sc) : __high2half2(sc);
  const uint32_t lo = fb_decode<FMT>(w, false, sb);
  const uint32_t hi = fb_decode<FMT>(w, true, sb);
  uint2 v = make_uint2(lo, hi);
  *reinterpret_cast<uint2 *>(out + static_cast<int64_t>(col) * k + step * kFbStepK + word * 4) = v;
}

}  // namespace
}  // namespace seventy

SEVENTY_API int64_t seventy_fp8_block_gemm_workspace(int m, int n_padded, int splits) {
  return splits > 1 ? static_cast<int64_t>(splits) * (n_padded / 32) * ((m + 7) / 8) * 256 *
                          static_cast<int64_t>(sizeof(float))
                    : 0;
}

SEVENTY_API int seventy_fp8_block_gemm(void *out, int out_fp32, const void *x, const void *wpk, const void *wex,
                                       const float *col_scale, int m, int n, int n_padded, int k, int splits,
                                       int warps, int staged, void *workspace, int64_t workspace_bytes,
                                       int *counters, const float *row_scale, int act, float clamp, int fmt,
                                       cudaStream_t stream) {
  using namespace seventy;
  if (out == nullptr || x == nullptr || wpk == nullptr || wex == nullptr || col_scale == nullptr || m <= 0 ||
      m > 64 || n <= 0 || n_padded < n || n_padded % 32 || k <= 0 || k % kFbStepK || splits < 1 || splits > 65535 ||
      warps < 1 || act < 0 || act > 1 || fmt < 0 || fmt > 1)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (splits > 1 && (workspace == nullptr || counters == nullptr ||
                     workspace_bytes < seventy_fp8_block_gemm_workspace(m, n_padded, splits)))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (!aligned(x, 16) || !aligned(wpk, 16) || !aligned(wex, fmt ? 4 : 2)) return SEVENTY_ERR_MISALIGNED;
  const int n_tiles = n_padded / 32;
  auto *ws = static_cast<float *>(workspace);
  const auto *xh = static_cast<const half *>(x);
  const auto *wp = static_cast<const uint4 *>(wpk);
  auto go = [&](auto mt) {
    constexpr int MT = decltype(mt)::value;
    if (staged && fmt)
      launch_fb_bs<MT, 1>(warps, out, out_fp32, xh, wp, wex, col_scale, m, n, n_tiles, k, splits, row_scale, ws,
                          counters, act, clamp, stream);
    else if (staged)
      launch_fb_bs<MT, 0>(warps, out, out_fp32, xh, wp, wex, col_scale, m, n, n_tiles, k, splits, row_scale, ws,
                          counters, act, clamp, stream);
    else if (fmt)
      launch_fb_warps<MT, 1>(warps, out, out_fp32, xh, wp, wex, col_scale, m, n, n_tiles, k, splits, row_scale, ws,
                             counters, act, clamp, stream);
    else
      launch_fb_warps<MT, 0>(warps, out, out_fp32, xh, wp, wex, col_scale, m, n, n_tiles, k, splits, row_scale, ws,
                             counters, act, clamp, stream);
  };
  switch ((m + 7) / 8) {
    case 1: go(std::integral_constant<int, 1>{}); break;
    case 2: go(std::integral_constant<int, 2>{}); break;
    case 3: go(std::integral_constant<int, 3>{}); break;
    case 4: go(std::integral_constant<int, 4>{}); break;
    case 5: go(std::integral_constant<int, 5>{}); break;
    case 6: go(std::integral_constant<int, 6>{}); break;
    case 7: go(std::integral_constant<int, 7>{}); break;
    default: go(std::integral_constant<int, 8>{}); break;
  }
  return launch_status();
}

SEVENTY_API int seventy_fp8_block_dequantize(void *out, const void *wpk, const void *wex, int n, int n_padded, int k,
                                             int fmt, cudaStream_t stream) {
  using namespace seventy;
  if (out == nullptr || wpk == nullptr || wex == nullptr || n <= 0 || n_padded < n || n_padded % 32 || k <= 0 ||
      k % kFbStepK)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (fmt < 0 || fmt > 1) return SEVENTY_ERR_INVALID_ARGUMENT;
  if (!aligned(out, 8) || !aligned(wpk, 16) || !aligned(wex, fmt ? 4 : 2)) return SEVENTY_ERR_MISALIGNED;
  const dim3 grid(n_padded / 32, k / kFbStepK);
  if (fmt)
    fp8_block_dequantize_kernel<1><<<grid, 512, 0, stream>>>(static_cast<half *>(out),
                                                             static_cast<const uint32_t *>(wpk), wex, n, k);
  else
    fp8_block_dequantize_kernel<0><<<grid, 512, 0, stream>>>(static_cast<half *>(out),
                                                             static_cast<const uint32_t *>(wpk), wex, n, k);
  return launch_status();
}
