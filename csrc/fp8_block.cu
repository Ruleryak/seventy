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

/* The FP16 output: v rounded, plus addend[at] when given, rounded again (the FP16 sum of two FP16 tensors). */
__device__ __forceinline__ half fb_round_add(float v, const half *addend, int64_t at) {
  const half h = __float2half_rn(v);
  if (addend == nullptr) return h;
  return __float2half_rn(__half2float(h) + __half2float(addend[at]));
}

template <int MT, int FMT>
__device__ __forceinline__ void fb_step(float (&acc)[MT][8], const uint4 *mine, const uint4 (&cur)[4], uint32_t eb,
                                        int idx) {
  const __half2 sc = fb_scales<FMT>(eb);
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
}

template <int MT, int W, int FMT>
__device__ __forceinline__ void fb_wk_tile(void *out, int out_fp32, const half *x, const uint4 *wpk, const void *wex,
                                           const float *col_scale, int m, int n, int k, const float *row_scale,
                                           float *ws, int *counters, int act, float clamp, const half *addend,
                                           int tile, int split, int splits, int n_tiles, uint4 *fb_smem) {
  constexpr int kRows = MT * 8;
  constexpr int kLoads = kRows * 8 / 32;
  auto stage = reinterpret_cast<uint4 (*)[kRows * kFbRowStride]>(fb_smem);
  float *red = reinterpret_cast<float *>(fb_smem);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int ksteps = k / kFbStepK;
  const int q0 = split * ksteps / splits;
  const int q1 = (split + 1) * ksteps / splits;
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
    const uint32_t ec = eb;
    if (more) {
#pragma unroll
      for (int l = 0; l < kLoads; ++l) ar[l] = __ldg(xbase + xrow[l] + (s + 1) * 8);
#pragma unroll
      for (int i = 0; i < 4; ++i) wb[i] = __ldg(wp + static_cast<int64_t>(s + 1) * 32 * 4 + i);
      eb = fb_scale_load<FMT>(wex, ep + static_cast<int64_t>(s + 1) * 32);
    }
    fb_step<MT, FMT>(acc, mine, cur, ec, idx);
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
    float *part = ws + (static_cast<int64_t>(split) * n_tiles + tile) * (kRows * 32);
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
      const float *src = ws + (static_cast<int64_t>(p) * n_tiles + tile) * (kRows * 32);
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
      const int64_t at = static_cast<int64_t>(row) * n + col;
      if (out_fp32) static_cast<float *>(out)[at] = v;
      else static_cast<half *>(out)[at] = fb_round_add(v, addend, at);
    }
}

/* The warp-split kernel: one block per 32-column tile (blockIdx.x) and k split (blockIdx.y). */
template <int MT, int W, int FMT>
__global__ void __launch_bounds__(W * 32) fp8_block_wk_kernel(void *out, int out_fp32, const half *x,
                                                              const uint4 *wpk, const void *wex,
                                                              const float *col_scale, int m, int n, int k,
                                                              const float *row_scale, float *ws, int *counters,
                                                              int act, float clamp, const half *addend) {
  extern __shared__ uint4 fb_smem[];
  fb_wk_tile<MT, W, FMT>(out, out_fp32, x, wpk, wex, col_scale, m, n, k, row_scale, ws, counters, act, clamp, addend,
                         blockIdx.x, blockIdx.y, gridDim.y, gridDim.x, fb_smem);
}

constexpr int kFbGroupMax = 4;

/* One product of a group launch: what seventy_fp8_block_gemm computes with staged 0 and these splits. */
struct Fp8GroupPart {
  void *out;
  const half *x;
  const uint4 *wpk;
  const void *wex;
  const float *col_scale;
  const float *row_scale;
  float *ws;
  int *counters;
  float clamp;
  int out_fp32, n, k, n_tiles, splits, act, first_block;
};

struct Fp8Group {
  Fp8GroupPart part[kFbGroupMax];
  int count;
};

/*
 * Several warp-split FP8 block products (the same block format and warps) in one launch: the blocks [first_block,
 * first_block + n_tiles * splits) of a part run its tiles, tile fastest, as its own launch would; each part's sums are
 * those of its own launch.
 */
template <int MT, int W, int FMT>
__global__ void __launch_bounds__(W * 32) fp8_block_group_kernel(const Fp8Group group, int m) {
  extern __shared__ uint4 fb_smem[];
  const int block = blockIdx.x;
  int p = 0;
#pragma unroll
  for (int i = 1; i < kFbGroupMax; ++i)
    if (i < group.count && block >= group.part[i].first_block) p = i;
  const Fp8GroupPart &part = group.part[p];
  const int local = block - part.first_block;
  fb_wk_tile<MT, W, FMT>(part.out, part.out_fp32, part.x, part.wpk, part.wex, part.col_scale, m, part.n, part.k,
                            part.row_scale, part.ws, part.counters, part.act, part.clamp, nullptr,
                            local % part.n_tiles, local / part.n_tiles, part.splits, part.n_tiles, fb_smem);
}

template <int MT, int W, int FMT>
void launch_fb_group(const Fp8Group &group, int blocks, int m, cudaStream_t stream) {
  constexpr int kBytes = W * MT * 8 * kFbRowStride * static_cast<int>(sizeof(uint4));
  if constexpr (kBytes > 48 * 1024) {
    static bool configured = false;
    if (!configured) {
      cudaFuncSetAttribute(fp8_block_group_kernel<MT, W, FMT>, cudaFuncAttributeMaxDynamicSharedMemorySize, kBytes);
      configured = true;
    }
  }
  fp8_block_group_kernel<MT, W, FMT><<<blocks, W * 32, kBytes, stream>>>(group, m);
}

template <int MT, int W, int FMT>
void launch_fb(void *out, int out_fp32, const half *x, const uint4 *wpk, const void *wex, const float *cs, int m,
               int n, int n_tiles, int k, int splits, const float *row_scale, float *ws, int *counters, int act,
               float clamp, const half *addend, cudaStream_t stream) {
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
      out, out_fp32, x, wpk, wex, cs, m, n, k, row_scale, ws, counters, act, clamp, addend);
}

template <int MT, int FMT>
void launch_fb_warps(int warps, void *out, int out_fp32, const half *x, const uint4 *wpk, const void *wex,
                     const float *cs, int m, int n, int n_tiles, int k, int splits, const float *row_scale, float *ws,
                     int *counters, int act, float clamp, const half *addend, cudaStream_t stream) {
  if (warps >= 8)
    launch_fb<MT, 8, FMT>(out, out_fp32, x, wpk, wex, cs, m, n, n_tiles, k, splits, row_scale, ws, counters, act, clamp,
                          addend, stream);
  else if (warps >= 4)
    launch_fb<MT, 4, FMT>(out, out_fp32, x, wpk, wex, cs, m, n, n_tiles, k, splits, row_scale, ws, counters, act, clamp,
                          addend, stream);
  else
    launch_fb<MT, 2, FMT>(out, out_fp32, x, wpk, wex, cs, m, n, n_tiles, k, splits, row_scale, ws, counters, act, clamp,
                          addend, stream);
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

namespace seventy {
namespace {

int fp8_block_gemm_impl(void *out, int out_fp32, const void *x, const void *wpk, const void *wex,
                        const float *col_scale, int m, int n, int n_padded, int k, int splits, int warps, int staged,
                        void *workspace, int64_t workspace_bytes, int *counters, const float *row_scale, int act,
                        float clamp, int fmt, const half *addend, cudaStream_t stream) {
  if (out == nullptr || x == nullptr || wpk == nullptr || wex == nullptr || col_scale == nullptr || m <= 0 ||
      m > 64 || n <= 0 || n_padded < n || n_padded % 32 || k <= 0 || k % kFbStepK || splits < 1 || splits > 65535 ||
      warps < 1 || act < 0 || act > 1 || fmt < 0 || fmt > 1)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (splits > 1 && (workspace == nullptr || counters == nullptr ||
                     workspace_bytes < seventy_fp8_block_gemm_workspace(m, n_padded, splits)))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (!aligned(x, 16) || !aligned(wpk, 16) || !aligned(wex, fmt ? 4 : 2)) return SEVENTY_ERR_MISALIGNED;
  if (addend != nullptr && (out_fp32 || staged)) return SEVENTY_ERR_INVALID_ARGUMENT;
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
                             counters, act, clamp, addend, stream);
    else
      launch_fb_warps<MT, 0>(warps, out, out_fp32, xh, wp, wex, col_scale, m, n, n_tiles, k, splits, row_scale, ws,
                             counters, act, clamp, addend, stream);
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

}  // namespace
}  // namespace seventy

SEVENTY_API int seventy_fp8_block_gemm(void *out, int out_fp32, const void *x, const void *wpk, const void *wex,
                                       const float *col_scale, int m, int n, int n_padded, int k, int splits,
                                       int warps, int staged, void *workspace, int64_t workspace_bytes,
                                       int *counters, const float *row_scale, int act, float clamp, int fmt,
                                       cudaStream_t stream) {
  return seventy::fp8_block_gemm_impl(out, out_fp32, x, wpk, wex, col_scale, m, n, n_padded, k, splits, warps, staged,
                                      workspace, workspace_bytes, counters, row_scale, act, clamp, fmt, nullptr,
                                      stream);
}

/* seventy_fp8_block_gemm (staged 0 only) with an FP16 output that also adds addend (FP16 [m, n]): each value is the
   product rounded to FP16, plus the addend, rounded again (as the FP16 sum of the two tensors). */
SEVENTY_API int seventy_fp8_block_gemm_add(void *out, const void *addend, const void *x, const void *wpk,
                                           const void *wex, const float *col_scale, int m, int n, int n_padded, int k,
                                           int splits, int warps, int staged, void *workspace,
                                           int64_t workspace_bytes, int *counters, const float *row_scale, int act,
                                           float clamp, int fmt, cudaStream_t stream) {
  if (addend == nullptr) return SEVENTY_ERR_INVALID_ARGUMENT;
  return seventy::fp8_block_gemm_impl(out, 0, x, wpk, wex, col_scale, m, n, n_padded, k, splits, warps, staged,
                                      workspace, workspace_bytes, counters, row_scale, act, clamp, fmt,
                                      static_cast<const half *>(addend), stream);
}

/* Up to four FP8 block products of the same rows m (1 to 32), block format and warps in one launch (the group kernel):
   parts holds 13 int64 per product (out, x, wpk, wex, col_scale, row_scale, workspace, counters, out_fp32, n,
   n_padded, k, splits; workspace of seventy_fp8_block_gemm_workspace bytes when splits > 1), acts and clamps one
   value per product. Each product gives the bits of its own seventy_fp8_block_gemm call with staged 0. */
SEVENTY_API int seventy_fp8_block_gemm_group(int count, const int64_t *parts, const int *acts, const float *clamps,
                                             int m, int warps, int fmt, cudaStream_t stream) {
  using namespace seventy;
  if (count < 1 || count > kFbGroupMax || parts == nullptr || acts == nullptr || clamps == nullptr || m <= 0 ||
      m > 32 || (warps != 2 && warps != 4 && warps != 8) || fmt < 0 || fmt > 1)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  Fp8Group group{};
  group.count = count;
  int blocks = 0;
  for (int i = 0; i < count; ++i) {
    const int64_t *v = parts + 13 * i;
    Fp8GroupPart &part = group.part[i];
    part.out = reinterpret_cast<void *>(v[0]);
    part.x = reinterpret_cast<const half *>(v[1]);
    part.wpk = reinterpret_cast<const uint4 *>(v[2]);
    part.wex = reinterpret_cast<const void *>(v[3]);
    part.col_scale = reinterpret_cast<const float *>(v[4]);
    part.row_scale = reinterpret_cast<const float *>(v[5]);
    part.ws = reinterpret_cast<float *>(v[6]);
    part.counters = reinterpret_cast<int *>(v[7]);
    part.out_fp32 = static_cast<int>(v[8]);
    part.n = static_cast<int>(v[9]);
    const int n_padded = static_cast<int>(v[10]);
    part.k = static_cast<int>(v[11]);
    part.splits = static_cast<int>(v[12]);
    part.act = acts[i];
    part.clamp = clamps[i];
    part.n_tiles = n_padded / 32;
    part.first_block = blocks;
    if (part.out == nullptr || part.x == nullptr || part.wpk == nullptr || part.wex == nullptr ||
        part.col_scale == nullptr || part.n <= 0 || n_padded < part.n || n_padded % 32 || part.k <= 0 ||
        part.k % kFbStepK || part.splits < 1 || part.act < 0 || part.act > 1)
      return SEVENTY_ERR_INVALID_ARGUMENT;
    if (part.splits > 1 && (part.ws == nullptr || part.counters == nullptr)) return SEVENTY_ERR_INVALID_ARGUMENT;
    if (!aligned(part.x, 16) || !aligned(part.wpk, 16) || !aligned(part.wex, fmt ? 4 : 2))
      return SEVENTY_ERR_MISALIGNED;
    blocks += part.n_tiles * part.splits;
  }
  auto go = [&](auto mt) {
    constexpr int MT = decltype(mt)::value;
    auto by_warps = [&](auto fc) {
      constexpr int F = decltype(fc)::value;
      if (warps == 8) launch_fb_group<MT, 8, F>(group, blocks, m, stream);
      else if (warps == 4) launch_fb_group<MT, 4, F>(group, blocks, m, stream);
      else launch_fb_group<MT, 2, F>(group, blocks, m, stream);
    };
    if (fmt) by_warps(std::integral_constant<int, 1>{});
    else by_warps(std::integral_constant<int, 0>{});
  };
  switch ((m + 7) / 8) {
    case 1: go(std::integral_constant<int, 1>{}); break;
    case 2: go(std::integral_constant<int, 2>{}); break;
    case 3: go(std::integral_constant<int, 3>{}); break;
    default: go(std::integral_constant<int, 4>{}); break;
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
