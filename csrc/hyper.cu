#include "common.cuh"

#include <algorithm>
#include <type_traits>

/*
 * Hyper-connections (Qwen4-Exp): the residual is hc streams of `hidden` values per token, FP32 [rows, hc * hidden].
 * Around the two products of a hyper-connection (seventy.model.qwen4_exp.HyperConnection, through
 * seventy_dense_gemm), these kernels do the rest:
 *
 * seventy_hc_norm: n = rms_norm of each stream (group of `hidden` values) times weight (already 1 + w), FP16 out.
 * seventy_hc_act: from d = [down(n) | inject(n)] FP32 [rows, rank + hc]: s = silu(d[:rank] / hc) as FP16 [rows,
 *   rank], and the injection weights 2 sigmoid(d[rank:] / hc) as FP32 [rows, hc] (with hc_inject 0: none).
 * seventy_hc_combine: the block input x[t, j] = mean over streams i of sigmoid(u[t, i * hidden + j]) *
 *   n[t, i * hidden + j], FP16 [rows, hidden], from u = up(s) FP32 [rows, hc * hidden].
 * seventy_hc_inject: h[t, i * hidden + j] += y[t, j] * w[t, i] for a block output y FP16 [rows, hidden].
 *
 * For 1 to 8 rows seventy_hc_down and seventy_hc_up_combine do all of it in two launches, with FP32 activations
 * (the norm folds into the first product), FP16 row-major weights and FP32 sums; seventy_hc_down_split_q8 and
 * seventy_hc_up_combine_q8 do the same on GGUF Q8_0 weights (Q8_0P rows).
 */

namespace seventy {
namespace {

__global__ void __launch_bounds__(256) hc_norm_kernel(half *out, const float *h, const float *weight, int hc,
                                                     int hidden, float eps) {
  __shared__ float scratch[32];
  const int row = blockIdx.x / hc, g = blockIdx.x % hc;
  const float *src = h + (static_cast<int64_t>(row) * hc + g) * hidden;
  float ss = 0.0f;
  for (int j = threadIdx.x; j < hidden; j += blockDim.x) ss += src[j] * src[j];
  ss = block_sum(ss, scratch);
  const float inv = rsqrtf(ss / hidden + eps);
  half *dst = out + (static_cast<int64_t>(row) * hc + g) * hidden;
  const float *w = weight + static_cast<int64_t>(g) * hidden;
  for (int j = threadIdx.x; j < hidden; j += blockDim.x) dst[j] = __float2half_rn(src[j] * inv * w[j]);
}

__global__ void hc_act_kernel(half *s, float *inject, const float *d, int rows, int rank, int hc, int ld,
                              int with_inject) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int width = rank + (with_inject ? hc : 0);
  if (i >= rows * width) return;
  const int t = i / width, c = i % width;
  const float v = d[static_cast<int64_t>(t) * ld + c] / hc;
  if (c < rank) {
    s[static_cast<int64_t>(t) * rank + c] = __float2half_rn(v / (1.0f + expf(-v)));
  } else {
    inject[static_cast<int64_t>(t) * hc + (c - rank)] = 2.0f / (1.0f + expf(-v));
  }
}

__global__ void hc_combine_kernel(half *x, const float *u, const half *n, int rows, int hc, int hidden) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * hidden) return;
  const int t = i / hidden, j = i % hidden;
  float acc = 0.0f;
  for (int g = 0; g < hc; ++g) {
    const int64_t at = (static_cast<int64_t>(t) * hc + g) * hidden + j;
    acc += __half2float(n[at]) / (1.0f + expf(-u[at]));
  }
  x[i] = __float2half_rn(acc / hc);
}

__global__ void hc_inject_kernel(float *h, const half *y, const float *w, int rows, int hc, int hidden) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<int64_t>(rows) * hc * hidden) return;
  const int j = static_cast<int>(i % hidden);
  const int64_t tg = i / hidden;
  const int t = static_cast<int>(tg / hc), g = static_cast<int>(tg % hc);
  h[i] += __half2float(y[static_cast<int64_t>(t) * hidden + j]) * w[static_cast<int64_t>(t) * hc + g];
}


/*
 * The sums of 8 independent values across a warp at once: in each lane, the total of value (lane >> 2) & 7. The same
 * additions as a butterfly per value, with 4 + 2 + 1 + 1 + 1 shuffles instead of 40. From Strata's warp_sum8
 * (github.com/Niko1221/Strata, engine/src/kernels/cuda/fused_gr.cu, MIT License).
 */
__device__ __forceinline__ float warp_sum8(const float (&a)[8], int lane) {
  const bool h4 = (lane & 16) != 0, h3 = (lane & 8) != 0, h2 = (lane & 4) != 0;
  float b[4], c[2];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float send = h4 ? a[j] : a[j + 4], keep = h4 ? a[j + 4] : a[j];
    b[j] = keep + __shfl_xor_sync(0xffffffffu, send, 16);
  }
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const float send = h3 ? b[j] : b[j + 2], keep = h3 ? b[j + 2] : b[j];
    c[j] = keep + __shfl_xor_sync(0xffffffffu, send, 8);
  }
  const float send = h2 ? c[0] : c[1], keep = h2 ? c[1] : c[0];
  float d = keep + __shfl_xor_sync(0xffffffffu, send, 4);
  d += __shfl_xor_sync(0xffffffffu, d, 2);
  d += __shfl_xor_sync(0xffffffffu, d, 1);
  return d;
}

/*
 * hc_down_kernel (1 to 8 rows, R): the norm, the first product and the act step of a hyper-connection in one launch,
 * in FP32 (the activations are never rounded to FP16), after Strata's gr_down_staged_kernel (github.com/Niko1221/
 * Strata, engine/src/kernels/cuda/fused_gr.cu, MIT License): warp w of block b takes the whole weight row c = 8 b + w
 * of first (FP16, row-major [c_used, k]; the last block's rows are the injection rows), the block stages the streams h
 * FP32 [R, k] times the norm weight in tiles of T values (half a stream: T = 1280 for a hidden size of 2560, 1024
 * for 2048; hc_tile) in two shared-memory buffers (the
 * next tile's loads in flight in registers, Volta has no cp.async; float4 planes as Strata's stage_htile), and each
 * lane takes 5 runs of 8 values per tile with the next tile's weights already loaded. Since the stream scale rs =
 * rsqrt(mean square + eps) is one number per row and stream, the warp keeps one dot product per stream and the
 * block the sums of squares of the staged values; at the end d = sum over streams of rs times the dot products, and
 * lane t writes s = silu(d / hc) FP32 [R, rank] or inject = 2 sigmoid(d / hc) FP32 [R, hc] (block 0 also rs FP32
 * [R, hc]).
 */
constexpr int kHcTileWide = 1280;
constexpr int kHcTileNarrow = 1024;
constexpr int kHcMaxRows = 8;
/* Most rows of one launch of hc_down_split_kernel and hc_up_combine_kernel (9 to 16 rows: the row-invariant mode,
   whose rows add in groups of 8 as the launches of 1 to 8 rows do). The split workspace holds 16 rows per cell. */
constexpr int kHcWideRows = 16;
constexpr int kHcMaxStreams = 8;
constexpr int kHcMaxTiles = 16;

template <int R, int T>
__global__ void __launch_bounds__(256) hc_down_kernel(float *rs_out, float *s, float *inject, const float *h,
                                                      const float *norm, const half *first, int k, int hidden,
                                                      int c_used, int rank, int hc, float eps) {
  constexpr int kRuns = T / 256;
  extern __shared__ __align__(16) float4 hbuf[];
  __shared__ float ssw[kHcMaxTiles][R][8];
  __shared__ float dots[8][kHcMaxStreams][R];
  __shared__ float rs_s[R][kHcMaxStreams];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int row = blockIdx.x * 8 + warp;
  const bool active = row < c_used;
  const uint4 *w4 = reinterpret_cast<const uint4 *>(first + static_cast<int64_t>(active ? row : 0) * k);
  const int tiles = k / T, tps = hidden / T;
  constexpr int kQ4 = T / 4;
  constexpr int kPer = (kQ4 + 255) / 256;
  float4 xr[R][kPer], gr[kPer];
  auto load_tile = [&](int tile) {
#pragma unroll
    for (int m = 0; m < kPer; ++m) {
      const int s4 = tid + 256 * m;
      if (s4 < kQ4) {
        gr[m] = __ldg(reinterpret_cast<const float4 *>(norm + tile * T) + s4);
#pragma unroll
        for (int t = 0; t < R; ++t)
          xr[t][m] = __ldg(reinterpret_cast<const float4 *>(h + static_cast<int64_t>(t) * k + tile * T) + s4);
      }
    }
  };
  auto store_tile = [&](int tile, float4 *buf) {
    float sq[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) sq[t] = 0.0f;
#pragma unroll
    for (int m = 0; m < kPer; ++m) {
      const int s4 = tid + 256 * m;
      if (s4 < kQ4) {
#pragma unroll
        for (int t = 0; t < R; ++t) {
          const float4 r = xr[t][m], g = gr[m];
          sq[t] = fmaf(r.x, r.x, fmaf(r.y, r.y, fmaf(r.z, r.z, fmaf(r.w, r.w, sq[t]))));
          buf[t * kQ4 + (s4 & 1) * (kQ4 / 2) + (s4 >> 1)] = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
        }
      }
    }
    const float tot = warp_sum8(sq, lane);
    const int tt = (lane >> 2) & 7;
    if ((lane & 3) == 0 && tt < R) ssw[tile][tt][warp] = tot;
  };
  uint4 wv[kRuns], wn[kRuns];
#pragma unroll
  for (int q = 0; q < kRuns; ++q) wv[q] = active ? __ldg(w4 + lane + 32 * q) : make_uint4(0, 0, 0, 0);
  load_tile(0);
  store_tile(0, hbuf);
  if (tiles > 1) {
    load_tile(1);
    store_tile(1, hbuf + R * kQ4);
  }
  float acc[8];
#pragma unroll
  for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
#pragma unroll 1
  for (int tile = 0; tile < tiles; ++tile) {
    if (tile + 2 < tiles) load_tile(tile + 2);
    if (active && tile + 1 < tiles) {
#pragma unroll
      for (int q = 0; q < kRuns; ++q) wn[q] = __ldg(w4 + (tile + 1) * (T / 8) + lane + 32 * q);
    }
    __syncthreads();
    const float4 *cur = hbuf + (tile & 1) * R * kQ4;
#pragma unroll
    for (int q = 0; q < kRuns; ++q) {
      const int j = lane + 32 * q;
      const half2 *hw = reinterpret_cast<const half2 *>(&wv[q]);
      float w[8];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __half22float2(hw[i]);
        w[2 * i] = f.x;
        w[2 * i + 1] = f.y;
      }
#pragma unroll
      for (int t = 0; t < R; ++t) {
        const float4 x0 = cur[t * kQ4 + j], x1 = cur[t * kQ4 + kQ4 / 2 + j];
        float a = acc[t];
        a = fmaf(w[0], x0.x, a);
        a = fmaf(w[1], x0.y, a);
        a = fmaf(w[2], x0.z, a);
        a = fmaf(w[3], x0.w, a);
        a = fmaf(w[4], x1.x, a);
        a = fmaf(w[5], x1.y, a);
        a = fmaf(w[6], x1.z, a);
        a = fmaf(w[7], x1.w, a);
        acc[t] = a;
      }
    }
    if ((tile + 1) % tps == 0) {
      const float tot = warp_sum8(acc, lane);
      const int tt = (lane >> 2) & 7;
      if ((lane & 3) == 0 && tt < R) dots[warp][tile / tps][tt] = tot;
#pragma unroll
      for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
    }
    __syncthreads();
    if (tile + 2 < tiles) store_tile(tile + 2, hbuf + (tile & 1) * R * kQ4);
    if (tile + 1 < tiles) {
#pragma unroll
      for (int q = 0; q < kRuns; ++q) wv[q] = wn[q];
    }
  }
  __syncthreads();
  if (tid < R * hc) {
    const int t = tid / hc, g = tid % hc;
    float ss = 0.0f;
    for (int tile = g * tps; tile < (g + 1) * tps; ++tile)
#pragma unroll
      for (int w = 0; w < 8; ++w) ss += ssw[tile][t][w];
    const float rs = rsqrtf(ss / hidden + eps);
    rs_s[t][g] = rs;
    if (blockIdx.x == 0) rs_out[t * hc + g] = rs;
  }
  __syncthreads();
  if (!active || lane >= R) return;
  const int t = lane;
  float d = 0.0f;
  for (int g = 0; g < hc; ++g) d = fmaf(rs_s[t][g], dots[warp][g][t], d);
  const float v = d / hc;
  if (row < rank)
    s[static_cast<int64_t>(t) * rank + row] = v / (1.0f + expf(-v));
  else
    inject[static_cast<int64_t>(t) * hc + (row - rank)] = 2.0f / (1.0f + expf(-v));
}

/*
 * hc_down_split_kernel (1 to 16 rows, R): hc_down with each weight row cut into slices of T values, for more
 * blocks than rows / 8 (41 blocks of 8 rows leave half of the SMs idle): block (g, z) takes rows 8 g .. 8 g + 7 over
 * slice z, stages h times the norm weight of the slice (FP32) and the sums of squares of the slice, and writes the
 * slice's dot products and sums of squares to the workspace (dot_part [groups][slices][C][8], ss_part
 * [groups][slices][C], C = 8 up to 8 rows, else kHcWideRows; 9 to 16 rows reduce in two groups of 8, each with the
 * order of the launches of 1 to 8 rows, so a row has their bits). The last block of each row group (counters[g], back to 0 after) adds them up in slice order:
 * rs = rsqrt(sum of squares of the stream / hidden + eps), d = sum over streams of rs times the dots of its slices,
 * and writes s, inject and (group 0) rs as hc_down does.
 */
template <int R, int T>
__global__ void __launch_bounds__(128) hc_down_split_kernel(float *rs_out, float *s, float *inject, const float *h,
                                                            const float *norm, const half *first, int k, int hidden,
                                                            int c_used, int rank, int hc, float eps, float *dot_part,
                                                            float *ss_part, int *counters) {
  constexpr int kRuns = T / 256;
  constexpr int kQ4 = T / 4;
  constexpr int kCellRows = R <= 8 ? 8 : kHcWideRows;
  __shared__ float rs_s[R][kHcMaxStreams];
  __shared__ int last;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int grp = blockIdx.x, z = blockIdx.y, slices = gridDim.y;
  const int row0 = grp * 8 + 2 * warp;
  const int k0 = z * T;
  uint4 wv[2][kRuns];
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const bool on = row0 + u < c_used;
    const uint4 *w4 = reinterpret_cast<const uint4 *>(first + static_cast<int64_t>(on ? row0 + u : 0) * k + k0);
#pragma unroll
    for (int q = 0; q < kRuns; ++q) wv[u][q] = on ? __ldg(w4 + lane + 32 * q) : make_uint4(0, 0, 0, 0);
  }
  constexpr int kG = R <= 8 ? 1 : 2;
  float acc[2][8 * kG], sq[8 * kG];
#pragma unroll
  for (int t = 0; t < 8 * kG; ++t) acc[0][t] = acc[1][t] = sq[t] = 0.0f;
  const float4 *hn = reinterpret_cast<const float4 *>(norm + k0);
#pragma unroll
  for (int q = 0; q < kRuns; ++q) {
    const int j = lane + 32 * q;
    const float4 g0 = __ldg(hn + 2 * j), g1 = __ldg(hn + 2 * j + 1);
    float w[2][8];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const half2 *hw = reinterpret_cast<const half2 *>(&wv[u][q]);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __half22float2(hw[i]);
        w[u][2 * i] = f.x;
        w[u][2 * i + 1] = f.y;
      }
    }
#pragma unroll
    for (int t = 0; t < R; ++t) {
      const float4 *ht = reinterpret_cast<const float4 *>(h + static_cast<int64_t>(t) * k + k0);
      const float4 r0 = __ldg(ht + 2 * j), r1 = __ldg(ht + 2 * j + 1);
      sq[t] = fmaf(r0.x, r0.x, fmaf(r0.y, r0.y, fmaf(r0.z, r0.z, fmaf(r0.w, r0.w, sq[t]))));
      sq[t] = fmaf(r1.x, r1.x, fmaf(r1.y, r1.y, fmaf(r1.z, r1.z, fmaf(r1.w, r1.w, sq[t]))));
      const float x[8] = {r0.x * g0.x, r0.y * g0.y, r0.z * g0.z, r0.w * g0.w,
                          r1.x * g1.x, r1.y * g1.y, r1.z * g1.z, r1.w * g1.w};
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        float a = acc[u][t];
#pragma unroll
        for (int i = 0; i < 8; ++i) a = fmaf(w[u][i], x[i], a);
        acc[u][t] = a;
      }
    }
  }
  const int64_t cell = static_cast<int64_t>(grp) * slices + z;
#pragma unroll
  for (int q = 0; q < kG; ++q) {
    const int tt = 8 * q + ((lane >> 2) & 7);
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const float dot = warp_sum8(*reinterpret_cast<const float(*)[8]>(&acc[u][8 * q]), lane);
      if ((lane & 3) == 0 && tt < R) dot_part[cell * 8 * kCellRows + tt * 8 + 2 * warp + u] = dot;
    }
    const float tot = warp_sum8(*reinterpret_cast<const float(*)[8]>(&sq[8 * q]), lane);
    if (warp == 0 && (lane & 3) == 0 && tt < R) ss_part[cell * kCellRows + tt] = tot;
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) last = atomicAdd(counters + grp, 1) == slices - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  const int per = hidden / T;
  const int64_t base = static_cast<int64_t>(grp) * slices;
  if (tid < R * hc) {
    const int t = tid / hc, g = tid % hc;
    float ss = 0.0f;
    for (int zz = g * per; zz < (g + 1) * per; ++zz) ss += __ldcg(ss_part + (base + zz) * kCellRows + t);
    const float r = rsqrtf(ss / hidden + eps);
    rs_s[t][g] = r;
    if (grp == 0) rs_out[t * hc + g] = r;
  }
  __syncthreads();
  if (tid < 8 * R) {
    const int w = tid & 7, t = tid >> 3, c = grp * 8 + w;
    if (c < c_used) {
      float d = 0.0f;
      for (int g = 0; g < hc; ++g) {
        float part = 0.0f;
        for (int zz = g * per; zz < (g + 1) * per; ++zz)
          part += __ldcg(dot_part + (base + zz) * 8 * kCellRows + t * 8 + w);
        d = fmaf(rs_s[t][g], part, d);
      }
      const float v = d / hc;
      if (c < rank)
        s[static_cast<int64_t>(t) * rank + c] = v / (1.0f + expf(-v));
      else
        inject[static_cast<int64_t>(t) * hc + (c - rank)] = 2.0f / (1.0f + expf(-v));
    }
  }
  if (tid == 0) counters[grp] = 0;
}

constexpr int kUpStreams = 4;

template <int R>
__global__ void __launch_bounds__(128) hc_up_combine_kernel(half *x, const float *s, const half *up, const float *h,
                                                            const float *norm, const float *rs, int rank, int hc,
                                                            int hidden) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int j = blockIdx.x * (blockDim.x >> 5) + warp;
  if (j >= hidden) return;
  constexpr int kPairs = 5;
  float2 sv[R][kPairs];
#pragma unroll
  for (int t = 0; t < R; ++t)
#pragma unroll
    for (int i = 0; i < kPairs; ++i) {
      const int r = 2 * lane + 64 * i;
      sv[t][i] = r < rank ? *reinterpret_cast<const float2 *>(s + static_cast<int64_t>(t) * rank + r)
                          : make_float2(0.0f, 0.0f);
    }
  const int tt = (lane >> 2) & 7;
  const bool own = (lane & 3) == 0 && tt < R;
  float out = 0.0f;
  __half2 wq[kUpStreams][kPairs];
#pragma unroll
  for (int g = 0; g < kUpStreams; ++g)
#pragma unroll
    for (int i = 0; i < kPairs; ++i) {
      const int r = 2 * lane + 64 * i;
      wq[g][i] = g < hc && r < rank
                     ? __ldg(reinterpret_cast<const __half2 *>(up + static_cast<int64_t>(g * hidden + j) * rank + r))
                     : __float2half2_rn(0.0f);
    }
#pragma unroll
  for (int g = 0; g < kUpStreams; ++g) {
    if (g >= hc) break;
    const int row = g * hidden + j;
    float2 w[kPairs];
#pragma unroll
    for (int i = 0; i < kPairs; ++i) w[i] = __half22float2(wq[g][i]);
    float acc[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      acc[t] = 0.0f;
      if (t < R) {
#pragma unroll
        for (int i = 0; i < kPairs; ++i)
          acc[t] = fmaf(w[i].x, sv[t < R ? t : 0][i].x, fmaf(w[i].y, sv[t < R ? t : 0][i].y, acc[t]));
      }
    }
    const float u = warp_sum8(acc, lane);
    if (own) {
      const float n = h[(static_cast<int64_t>(tt) * hc + g) * hidden + j] * rs[tt * hc + g] * norm[row];
      out += n / (1.0f + expf(-u));
    }
  }
  if (own) x[static_cast<int64_t>(tt) * hidden + j] = __float2half_rn(out / hc);
}

/*
 * hc_up_combine_wide_kernel (9 to 16 rows, R): hc_up_combine_kernel for two groups of 8 rows in one launch: the up
 * weights are read once, each group's products and sums are those of hc_up_combine_kernel, so a row has the bits of a
 * launch of 1 to 8 rows.
 */
template <int R>
__global__ void __launch_bounds__(128) hc_up_combine_wide_kernel(half *x, const float *s, const half *up,
                                                                 const float *h, const float *norm, const float *rs,
                                                                 int rank, int hc, int hidden) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int j = blockIdx.x * (blockDim.x >> 5) + warp;
  if (j >= hidden) return;
  constexpr int kPairs = 5;
  constexpr int kG = 2;
  constexpr int kR8 = 8;
  __half2 wq[kUpStreams][kPairs];
#pragma unroll
  for (int g = 0; g < kUpStreams; ++g)
#pragma unroll
    for (int i = 0; i < kPairs; ++i) {
      const int r = 2 * lane + 64 * i;
      wq[g][i] = g < hc && r < rank
                     ? __ldg(reinterpret_cast<const __half2 *>(up + static_cast<int64_t>(g * hidden + j) * rank + r))
                     : __float2half2_rn(0.0f);
    }
#pragma unroll
  for (int q = 0; q < kG; ++q) {
    const int t0 = 8 * q;
    float2 sv[kR8][kPairs];
#pragma unroll
    for (int t = 0; t < kR8; ++t)
#pragma unroll
      for (int i = 0; i < kPairs; ++i) {
        const int r = 2 * lane + 64 * i;
        sv[t][i] = r < rank && t0 + t < R
                       ? *reinterpret_cast<const float2 *>(s + static_cast<int64_t>(t0 + t) * rank + r)
                       : make_float2(0.0f, 0.0f);
      }
    const int tt = t0 + ((lane >> 2) & 7);
    const bool own = (lane & 3) == 0 && tt < R;
    float out = 0.0f;
#pragma unroll
    for (int g = 0; g < kUpStreams; ++g) {
      if (g >= hc) break;
      const int row = g * hidden + j;
      float2 w[kPairs];
#pragma unroll
      for (int i = 0; i < kPairs; ++i) w[i] = __half22float2(wq[g][i]);
      float acc[8];
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        acc[t] = 0.0f;
        if (t < kR8 && t0 + t < R) {
#pragma unroll
          for (int i = 0; i < kPairs; ++i)
            acc[t] = fmaf(w[i].x, sv[t < kR8 ? t : 0][i].x, fmaf(w[i].y, sv[t < kR8 ? t : 0][i].y, acc[t]));
        }
      }
      const float uu = warp_sum8(acc, lane);
      if (own) {
        const float n = h[(static_cast<int64_t>(tt) * hc + g) * hidden + j] * rs[tt * hc + g] * norm[row];
        out += n / (1.0f + expf(-uu));
      }
    }
    if (own) x[static_cast<int64_t>(tt) * hidden + j] = __float2half_rn(out / hc);
  }
}

/*
 * hc_down_split_q8_kernel and hc_up_combine_q8_kernel: hc_down_split_kernel and hc_up_combine_kernel on GGUF Q8_0
 * weights in Q8_0P rows (seventy.ops.kernels.gguf_planar: per row the int8 values, then the FP16 d of each block of 32
 * values, the row padded to 16 bytes; row_bytes apart). A weight is d q in FP32, which is exact (an integer of at most
 * 7 bits times an FP16 value): the products use the values of the checkpoint, not the FP16 rounding of them. A lane
 * reads 8 int8 values (one 8-byte load) where the FP16 kernels read 8 FP16 values, so the weight bytes are half. An
 * int8 value q becomes FP32 as the bits 0x4B000000 + (q + 128) less 2^23 + 128 (exact, without I2F). At a tile of
 * kHcTileWide values the down kernel keeps 5 blocks per SM (hc_down_split_q8_wide_kernel: 410 blocks at a hidden
 * size of 2560 in 2 waves, as the FP16 kernel; 4 blocks without the bound). At kHcTileNarrow it has no block minimum
 * (a minimum of 1 or 4 blocks made it take 128 to 213 registers, and 1 to 8 rows up to 14 % slower).
 */
__device__ __forceinline__ void q8_values(uint2 q, float d, float (&w)[8]) {
  const uint32_t x = q.x ^ 0x80808080u, y = q.y ^ 0x80808080u;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    w[i] = (__uint_as_float(__byte_perm(x, 0x4B000000u, 0x7440u | i)) - 8388736.0f) * d;
    w[4 + i] = (__uint_as_float(__byte_perm(y, 0x4B000000u, 0x7440u | i)) - 8388736.0f) * d;
  }
}

__device__ __forceinline__ float q8_scale(const uint8_t *row, int k, int c) {
  return __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short *>(row + k) + c / 32)));
}

template <int R, int T>
__device__ __forceinline__ void hc_down_split_q8(float *rs_out, float *s, float *inject, const float *h,
                                                 const float *norm, const uint8_t *first, int64_t row_bytes, int k,
                                                 int hidden, int c_used, int rank, int hc, float eps, float *dot_part,
                                                 float *ss_part, int *counters) {
  constexpr int kRuns = T / 256;
  constexpr int kG = R <= 8 ? 1 : 2;
  constexpr int kCellRows = R <= 8 ? 8 : kHcWideRows;
  __shared__ float rs_s[R][kHcMaxStreams];
  __shared__ int last;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int grp = blockIdx.x, z = blockIdx.y, slices = gridDim.y;
  const int row0 = grp * 8 + 2 * warp;
  const int k0 = z * T;
  uint2 wq[2][kRuns];
  float wd[2][kRuns];
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const bool on = row0 + u < c_used;
    const uint8_t *row = first + (on ? row0 + u : 0) * row_bytes;
    const uint2 *q2 = reinterpret_cast<const uint2 *>(row + k0);
#pragma unroll
    for (int q = 0; q < kRuns; ++q) {
      wq[u][q] = on ? __ldg(q2 + lane + 32 * q) : make_uint2(0, 0);
      wd[u][q] = on ? q8_scale(row, k, k0 + 8 * (lane + 32 * q)) : 0.0f;
    }
  }
  float acc[2][8 * kG], sq[8 * kG];
#pragma unroll
  for (int t = 0; t < 8 * kG; ++t) acc[0][t] = acc[1][t] = sq[t] = 0.0f;
  const float4 *hn = reinterpret_cast<const float4 *>(norm + k0);
#pragma unroll
  for (int q = 0; q < kRuns; ++q) {
    const int j = lane + 32 * q;
    const float4 g0 = __ldg(hn + 2 * j), g1 = __ldg(hn + 2 * j + 1);
    float w[2][8];
#pragma unroll
    for (int u = 0; u < 2; ++u) q8_values(wq[u][q], wd[u][q], w[u]);
#pragma unroll
    for (int t = 0; t < R; ++t) {
      const float4 *ht = reinterpret_cast<const float4 *>(h + static_cast<int64_t>(t) * k + k0);
      const float4 r0 = __ldg(ht + 2 * j), r1 = __ldg(ht + 2 * j + 1);
      sq[t] = fmaf(r0.x, r0.x, fmaf(r0.y, r0.y, fmaf(r0.z, r0.z, fmaf(r0.w, r0.w, sq[t]))));
      sq[t] = fmaf(r1.x, r1.x, fmaf(r1.y, r1.y, fmaf(r1.z, r1.z, fmaf(r1.w, r1.w, sq[t]))));
      const float x[8] = {r0.x * g0.x, r0.y * g0.y, r0.z * g0.z, r0.w * g0.w,
                          r1.x * g1.x, r1.y * g1.y, r1.z * g1.z, r1.w * g1.w};
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        float a = acc[u][t];
#pragma unroll
        for (int i = 0; i < 8; ++i) a = fmaf(w[u][i], x[i], a);
        acc[u][t] = a;
      }
    }
  }
  const int64_t cell = static_cast<int64_t>(grp) * slices + z;
#pragma unroll
  for (int q = 0; q < kG; ++q) {
    const int tt = 8 * q + ((lane >> 2) & 7);
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const float dot = warp_sum8(*reinterpret_cast<const float(*)[8]>(&acc[u][8 * q]), lane);
      if ((lane & 3) == 0 && tt < R) dot_part[cell * 8 * kCellRows + tt * 8 + 2 * warp + u] = dot;
    }
    const float tot = warp_sum8(*reinterpret_cast<const float(*)[8]>(&sq[8 * q]), lane);
    if (warp == 0 && (lane & 3) == 0 && tt < R) ss_part[cell * kCellRows + tt] = tot;
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) last = atomicAdd(counters + grp, 1) == slices - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  const int per = hidden / T;
  const int64_t base = static_cast<int64_t>(grp) * slices;
  if (tid < R * hc) {
    const int t = tid / hc, g = tid % hc;
    float ss = 0.0f;
    for (int zz = g * per; zz < (g + 1) * per; ++zz) ss += __ldcg(ss_part + (base + zz) * kCellRows + t);
    const float r = rsqrtf(ss / hidden + eps);
    rs_s[t][g] = r;
    if (grp == 0) rs_out[t * hc + g] = r;
  }
  __syncthreads();
  if (tid < 8 * R) {
    const int w = tid & 7, t = tid >> 3, c = grp * 8 + w;
    if (c < c_used) {
      float d = 0.0f;
      for (int g = 0; g < hc; ++g) {
        float part = 0.0f;
        for (int zz = g * per; zz < (g + 1) * per; ++zz)
          part += __ldcg(dot_part + (base + zz) * 8 * kCellRows + t * 8 + w);
        d = fmaf(rs_s[t][g], part, d);
      }
      const float v = d / hc;
      if (c < rank)
        s[static_cast<int64_t>(t) * rank + c] = v / (1.0f + expf(-v));
      else
        inject[static_cast<int64_t>(t) * hc + (c - rank)] = 2.0f / (1.0f + expf(-v));
    }
  }
  if (tid == 0) counters[grp] = 0;
}

template <int R, int T>
__global__ void __launch_bounds__(128) hc_down_split_q8_kernel(float *rs_out, float *s, float *inject, const float *h,
                                                               const float *norm, const uint8_t *first,
                                                               int64_t row_bytes, int k, int hidden, int c_used,
                                                               int rank, int hc, float eps, float *dot_part,
                                                               float *ss_part, int *counters) {
  hc_down_split_q8<R, T>(rs_out, s, inject, h, norm, first, row_bytes, k, hidden, c_used, rank, hc, eps, dot_part,
                         ss_part, counters);
}

template <int R, int T>
__global__ void __launch_bounds__(128, 5) hc_down_split_q8_wide_kernel(float *rs_out, float *s, float *inject,
                                                                       const float *h, const float *norm,
                                                                       const uint8_t *first, int64_t row_bytes, int k,
                                                                       int hidden, int c_used, int rank, int hc,
                                                                       float eps, float *dot_part, float *ss_part,
                                                                       int *counters) {
  hc_down_split_q8<R, T>(rs_out, s, inject, h, norm, first, row_bytes, k, hidden, c_used, rank, hc, eps, dot_part,
                         ss_part, counters);
}

/* hc_up_combine_q8_kernel: warp j takes column j of the block input: the weight rows g hidden + j of the hc streams.
   Lane l takes the values 256 r + 8 l .. 256 r + 8 l + 7 of each row (run r < rank / 256), then the pairs at
   256 (rank / 256) + 64 p + 2 l (p < (rank % 256) / 64), and the same values of s, and adds them in that order before
   the sum across the warp (rank 320: 10 values per lane). hc_up_combine_q8_8_kernel: the same for 8 rows with at
   most 128 registers (4 blocks per SM). Without the bound the 8-row kernel took 146 registers (3 blocks per SM) and
   20 % more time than the 7-row one (hidden 2560: 18.7 and 15.6 us); a bound on the other row counts made them
   slower. */
template <int R>
__device__ __forceinline__ void hc_up_combine_q8(half *x, const float *s, const uint8_t *up, int64_t row_bytes,
                                                 const float *h, const float *norm, const float *rs, int rank, int hc,
                                                 int hidden) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int j = blockIdx.x * (blockDim.x >> 5) + warp;
  if (j >= hidden) return;
  const int runs = rank / 256, pairs = (rank % 256) / 64;
  constexpr int kG = R <= 8 ? 1 : 2;
  float acc[kUpStreams][8 * kG];
#pragma unroll
  for (int g = 0; g < kUpStreams; ++g)
#pragma unroll
    for (int t = 0; t < 8 * kG; ++t) acc[g][t] = 0.0f;
  for (int r = 0; r < runs; ++r) {
    const int c = 256 * r + 8 * lane;
    float w[kUpStreams][8];
#pragma unroll
    for (int g = 0; g < kUpStreams; ++g) {
      const bool use = g < hc;
      const uint8_t *row = up + static_cast<int64_t>(use ? g * hidden + j : 0) * row_bytes;
      const uint2 q = use ? __ldg(reinterpret_cast<const uint2 *>(row + c)) : make_uint2(0, 0);
      q8_values(q, use ? q8_scale(row, rank, c) : 0.0f, w[g]);
    }
#pragma unroll
    for (int t = 0; t < R; ++t) {
      const float4 *sp = reinterpret_cast<const float4 *>(s + static_cast<int64_t>(t) * rank + c);
      const float4 s0 = __ldg(sp), s1 = __ldg(sp + 1);
      const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
#pragma unroll
      for (int g = 0; g < kUpStreams; ++g) {
        float a = acc[g][t];
#pragma unroll
        for (int i = 0; i < 8; ++i) a = fmaf(w[g][i], sv[i], a);
        acc[g][t] = a;
      }
    }
  }
  for (int p = 0; p < pairs; ++p) {
    const int c = 256 * runs + 64 * p + 2 * lane;
    float w[kUpStreams][2];
#pragma unroll
    for (int g = 0; g < kUpStreams; ++g) {
      const bool use = g < hc;
      const uint8_t *row = up + static_cast<int64_t>(use ? g * hidden + j : 0) * row_bytes;
      const uint32_t q = use ? __ldg(reinterpret_cast<const unsigned short *>(row + c)) ^ 0x8080u : 0x8080u;
      const float d = use ? q8_scale(row, rank, c) : 0.0f;
      w[g][0] = (__uint_as_float(__byte_perm(q, 0x4B000000u, 0x7440u)) - 8388736.0f) * d;
      w[g][1] = (__uint_as_float(__byte_perm(q, 0x4B000000u, 0x7441u)) - 8388736.0f) * d;
    }
#pragma unroll
    for (int t = 0; t < R; ++t) {
      const float2 sv = __ldg(reinterpret_cast<const float2 *>(s + static_cast<int64_t>(t) * rank + c));
#pragma unroll
      for (int g = 0; g < kUpStreams; ++g) acc[g][t] = fmaf(w[g][1], sv.y, fmaf(w[g][0], sv.x, acc[g][t]));
    }
  }
#pragma unroll
  for (int q = 0; q < kG; ++q) {
    const int tt = 8 * q + ((lane >> 2) & 7);
    const bool own = (lane & 3) == 0 && tt < R;
    float out = 0.0f;
#pragma unroll
    for (int g = 0; g < kUpStreams; ++g) {
      if (g >= hc) break;
      const float u = warp_sum8(*reinterpret_cast<const float(*)[8]>(&acc[g][8 * q]), lane);
      if (own) {
        const int row = g * hidden + j;
        const float n = h[(static_cast<int64_t>(tt) * hc + g) * hidden + j] * rs[tt * hc + g] * norm[row];
        out += n / (1.0f + expf(-u));
      }
    }
    if (own) x[static_cast<int64_t>(tt) * hidden + j] = __float2half_rn(out / hc);
  }
}

template <int R>
__global__ void __launch_bounds__(128) hc_up_combine_q8_kernel(half *x, const float *s, const uint8_t *up,
                                                               int64_t row_bytes, const float *h, const float *norm,
                                                               const float *rs, int rank, int hc, int hidden) {
  hc_up_combine_q8<R>(x, s, up, row_bytes, h, norm, rs, rank, hc, hidden);
}

__global__ void __launch_bounds__(128, 4) hc_up_combine_q8_8_kernel(half *x, const float *s, const uint8_t *up,
                                                                    int64_t row_bytes, const float *h,
                                                                    const float *norm, const float *rs, int rank,
                                                                    int hc, int hidden) {
  hc_up_combine_q8<8>(x, s, up, row_bytes, h, norm, rs, rank, hc, hidden);
}

/*
 * hc_down_q8_mma_kernel and hc_up_q8_mma_kernel (more than 8 rows, in blocks of 8 NT rows: kHcMmaTiles): the two
 * products of a hyper-connection on GGUF Q8_0 weights in Q8_0P rows with tensor cores, from the FP16 normed streams
 * n (seventy_hc_norm), as the Q8_0T kernel of csrc/gguf_gemv.cu (gguf_q8t_kernel) does them: lane l of a warp holds
 * weight row 8 qp + i of a tile of 32 rows (qp = (l >> 2) & 3, i = (l & 3) + 4 (l >> 4)) and activation row 8 t + i
 * of n-tile t; for each block of 32 values the 8 products of a quad pair add in FP32 (mma.m8n8k4, exact products of
 * the int8 values as FP16), and the block's d scales the sum in FP32 (first block of a step of 64 values first).
 *
 * hc_down_q8_mma_kernel: block (tile, z, b) takes the slice z of kHcMmaSlice values for row block b: it stages the
 * slice of the block's rows of n in shared memory (rows padded by 16 bytes: no bank conflicts), warp w takes step w
 * of the slice, the block adds its warps' sums in warp order and writes them to part [tile][slice][block][NT x 256];
 * hc_down_q8_finish_kernel adds the slices in order and writes s = silu(d / hc) FP16 [rows, rank] and inject =
 * 2 sigmoid(d / hc) FP32 [rows, hc] (seventy_hc_act).
 * hc_up_q8_mma_kernel: block (j, b) takes the columns 32 j .. 32 j + 31 of the block input for row block b (16 rows
 * up to 32 rows, else 64: each decoded weight step serves 4 n-tiles); it stages s in shared memory, warp g + 4 h the
 * tile of rows g hidden + 32 j of the weight (all steps) for half h of the n-tiles, and x = mean over streams of
 * sigmoid(u) n (seventy_hc_combine), the streams added in order.
 */
constexpr int kHcMmaRows = 128;
constexpr int kHcMmaTiles = 2;
constexpr int kHcMmaWarps = 8;
constexpr int kHcMmaSlice = 64 * kHcMmaWarps;
constexpr int kHcMmaStride = kHcMmaSlice + 8;
constexpr int kHcUpStride = 320 + 8;

__device__ __forceinline__ uint32_t hc_hsub2(uint32_t a, uint32_t b) {
  __half2 r = __hsub2(*reinterpret_cast<__half2 *>(&a), *reinterpret_cast<__half2 *>(&b));
  return *reinterpret_cast<uint32_t *>(&r);
}

/* The lane's 64 int8 values of a step as exact FP16 pairs, A of the 8 products of each block of 32. */
__device__ __forceinline__ void hc_q8_decode(const uint4 (&q)[4], uint32_t (&a)[2][16]) {
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const uint32_t wv[8] = {q[2 * r].x, q[2 * r].y, q[2 * r].z, q[2 * r].w,
                            q[2 * r + 1].x, q[2 * r + 1].y, q[2 * r + 1].z, q[2 * r + 1].w};
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      a[r][2 * u] = hc_hsub2(__byte_perm(wv[u], 0, 0x4140) ^ 0x64806480u, 0x64806480u);
      a[r][2 * u + 1] = hc_hsub2(__byte_perm(wv[u], 0, 0x4342) ^ 0x64806480u, 0x64806480u);
    }
  }
}

/* tot += the two blocks of a step times their d (rows ra: e0, ra + 2: e1), as q8t_mma in csrc/gguf_gemv.cu. */
__device__ __forceinline__ void hc_q8_mma(float (&tot)[8], const uint32_t (&a)[2][16], const uint32_t (&b)[2][16],
                                          uint32_t e0, uint32_t e1) {
  float c[2][8];
#pragma unroll
  for (int r = 0; r < 2; ++r)
#pragma unroll
    for (int j = 0; j < 8; ++j) c[r][j] = 0.0f;
#pragma unroll
  for (int u = 0; u < 8; ++u) {
    mma_m8n8k4(c[0], a[0][2 * u], a[0][2 * u + 1], b[0][2 * u], b[0][2 * u + 1]);
    mma_m8n8k4(c[1], a[1][2 * u], a[1][2 * u + 1], b[1][2 * u], b[1][2 * u + 1]);
  }
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const float s0 = __half2float(__ushort_as_half(static_cast<unsigned short>(e0 >> (16 * r))));
    const float s1 = __half2float(__ushort_as_half(static_cast<unsigned short>(e1 >> (16 * r))));
#pragma unroll
    for (int j = 0; j < 8; ++j) tot[j] = fmaf((j & 2) ? s1 : s0, c[r][j], tot[j]);
  }
}

/* Weight row (in its tile) and activation row of element j of lane ln's sums in n-tile t. */
__device__ __forceinline__ void hc_q8_cell(int ln, int j, int t, int &row, int &col) {
  const int oq = (ln >> 2) & 3, oi = (ln & 3) + 4 * (ln >> 4);
  row = 8 * oq + (oi & 1) + 4 * (oi >> 2) + 2 * ((j >> 1) & 1);
  col = 8 * t + (j & 1) + 2 * ((oi >> 1) & 1) + 4 * (j >> 2);
}

template <int NT>
__global__ void __launch_bounds__(kHcMmaWarps * 32) hc_down_q8_mma_kernel(float *part, const half *x, int rows,
                                                                          const uint8_t *first, int64_t row_bytes,
                                                                          int k, int c_used) {
  constexpr int kRows = NT * 8, kCells = NT * 256;
  __shared__ __align__(16) half xs[kRows * kHcMmaStride];
  __shared__ float red[kCells];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int tile = blockIdx.x, slice = blockIdx.y, step = slice * kHcMmaWarps + warp;
  x += static_cast<int64_t>(blockIdx.z) * kRows * k;
  rows = min(rows - static_cast<int>(blockIdx.z) * kRows, kRows);
  const int qp = (lane >> 2) & 3, i = (lane & 3) + 4 * (lane >> 4);
  const int ra = (i & 1) + 4 * (i >> 2);
  const int src0 = (ra & 3) + 4 * qp + 16 * (ra >> 2), src1 = ((ra + 2) & 3) + 4 * qp + 16 * ((ra + 2) >> 2);
  const int row = tile * 32 + 8 * qp + i;
  const bool on = row < c_used;
  const uint8_t *wrow = first + static_cast<int64_t>(on ? row : 0) * row_bytes;
  uint4 q[4];
#pragma unroll
  for (int v = 0; v < 4; ++v)
    q[v] = on ? __ldg(reinterpret_cast<const uint4 *>(wrow) + 4 * step + v) : make_uint4(0, 0, 0, 0);
  const uint32_t d = on ? __ldg(reinterpret_cast<const uint32_t *>(wrow + k) + step) : 0u;
  for (int e = threadIdx.x; e < kRows * kHcMmaSlice / 8; e += kHcMmaWarps * 32) {
    const int r = e / (kHcMmaSlice / 8), c = e % (kHcMmaSlice / 8);
    const uint4 v = __ldg(reinterpret_cast<const uint4 *>(x + static_cast<int64_t>(min(r, rows - 1)) * k +
                                                          slice * kHcMmaSlice) + c);
    *reinterpret_cast<uint4 *>(xs + r * kHcMmaStride + 8 * c) = v;
  }
  __syncthreads();
  const uint32_t e0 = __shfl_sync(0xffffffffu, d, src0), e1 = __shfl_sync(0xffffffffu, d, src1);
  uint32_t a[2][16];
  hc_q8_decode(q, a);
  float tot[NT][8];
#pragma unroll
  for (int t = 0; t < NT; ++t) {
#pragma unroll
    for (int j = 0; j < 8; ++j) tot[t][j] = 0.0f;
    uint32_t b[2][16];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const uint4 v = *reinterpret_cast<const uint4 *>(xs + (8 * t + i) * kHcMmaStride + 64 * warp + 32 * r + 8 * u);
        b[r][4 * u] = v.x;
        b[r][4 * u + 1] = v.y;
        b[r][4 * u + 2] = v.z;
        b[r][4 * u + 3] = v.w;
      }
    hc_q8_mma(tot[t], a, b, e0, e1);
  }
  for (int w = 0; w < kHcMmaWarps; ++w) {
    if (warp == w) {
#pragma unroll
      for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int at = (t * 8 + j) * 32 + lane;
          red[at] = w == 0 ? tot[t][j] : red[at] + tot[t][j];
        }
    }
    __syncthreads();
  }
  float *mine = part + ((static_cast<int64_t>(tile) * gridDim.y + slice) * gridDim.z + blockIdx.z) * kCells;
  for (int e = threadIdx.x; e < kCells; e += kHcMmaWarps * 32) mine[e] = red[e];
}

/* The sums of the slices of hc_down_q8_mma_kernel in slice order and the act step: block (tile, t) takes the 256 sums
   of n-tile t of the tile. */
template <int NT>
__global__ void __launch_bounds__(256) hc_down_q8_finish_kernel(half *s, float *inject, const float *part, int slices,
                                                               int rows, int c_used, int rank, int hc) {
  constexpr int kCells = NT * 256;
  const int tile = blockIdx.x, rb = blockIdx.y / NT, t = blockIdx.y % NT, e = threadIdx.x, blocks = gridDim.y / NT;
  const float *p = part + (static_cast<int64_t>(tile) * slices * blocks + rb) * kCells + t * 256 + e;
  float v = __ldg(p);
  for (int sl = 1; sl < slices; ++sl) v += __ldg(p + static_cast<int64_t>(sl) * blocks * kCells);
  int r, c;
  hc_q8_cell(e & 31, e >> 5, t, r, c);
  c += rb * NT * 8;
  const int out = tile * 32 + r;
  if (out >= c_used || c >= rows) return;
  const float a = v / hc;
  if (out < rank)
    s[static_cast<int64_t>(c) * rank + out] = __float2half_rn(a / (1.0f + expf(-a)));
  else
    inject[static_cast<int64_t>(c) * hc + (out - rank)] = 2.0f / (1.0f + expf(-a));
}

template <int NT>
__global__ void __launch_bounds__(2 * kUpStreams * 32) hc_up_q8_mma_kernel(half *xout, const half *s, int rows,
                                                                           const uint8_t *up, int64_t row_bytes,
                                                                           int rank, const half *n, int hc,
                                                                           int hidden) {
  constexpr int kRows = NT * 8, kHalf = (NT + 1) / 2;
  constexpr int kStage = kRows * kHcUpStride * 2, kCmb = kUpStreams * kRows * 33 * 4;
  __shared__ __align__(16) unsigned char smem[kStage > kCmb ? kStage : kCmb];
  half *ss = reinterpret_cast<half *>(smem);
  float *cmb = reinterpret_cast<float *>(smem);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = warp % kUpStreams, hh = warp / kUpStreams;
  const int j0 = blockIdx.x * 32;
  const int qp = (lane >> 2) & 3, i = (lane & 3) + 4 * (lane >> 4);
  const int ra = (i & 1) + 4 * (i >> 2);
  const int src0 = (ra & 3) + 4 * qp + 16 * (ra >> 2), src1 = ((ra + 2) & 3) + 4 * qp + 16 * ((ra + 2) >> 2);
  const bool on = g < hc;
  const uint8_t *wrow = up + (static_cast<int64_t>(on ? g : 0) * hidden + j0 + 8 * qp + i) * row_bytes;
  const int steps = rank / 64;
  const int64_t r0 = static_cast<int64_t>(blockIdx.y) * kRows;
  rows = min(rows - static_cast<int>(r0), kRows);
  s += r0 * rank;
  n += r0 * hc * hidden;
  xout += r0 * hidden;
  uint4 q[4];
  uint32_t d = 0;
#pragma unroll
  for (int v = 0; v < 4; ++v) q[v] = on ? __ldg(reinterpret_cast<const uint4 *>(wrow) + v) : make_uint4(0, 0, 0, 0);
  if (on) d = __ldg(reinterpret_cast<const uint32_t *>(wrow + rank));
  for (int e = threadIdx.x; e < kRows * (rank / 8); e += blockDim.x) {
    const int r = e / (rank / 8), c = e % (rank / 8);
    const uint4 v = __ldg(reinterpret_cast<const uint4 *>(s + static_cast<int64_t>(min(r, rows - 1)) * rank) + c);
    *reinterpret_cast<uint4 *>(ss + r * kHcUpStride + 8 * c) = v;
  }
  __syncthreads();
  float tot[kHalf][8];
#pragma unroll
  for (int t = 0; t < kHalf; ++t)
#pragma unroll
    for (int j = 0; j < 8; ++j) tot[t][j] = 0.0f;
  for (int st = 0; st < steps; ++st) {
    uint4 nq[4];
    uint32_t nd = 0;
    const bool more = on && st + 1 < steps;
#pragma unroll
    for (int v = 0; v < 4; ++v)
      nq[v] = more ? __ldg(reinterpret_cast<const uint4 *>(wrow) + 4 * (st + 1) + v) : make_uint4(0, 0, 0, 0);
    if (more) nd = __ldg(reinterpret_cast<const uint32_t *>(wrow + rank) + st + 1);
    const uint32_t e0 = __shfl_sync(0xffffffffu, d, src0), e1 = __shfl_sync(0xffffffffu, d, src1);
    uint32_t a[2][16];
    hc_q8_decode(q, a);
#pragma unroll
    for (int tt = 0; tt < kHalf; ++tt) {
      const int t = hh * kHalf + tt;
      if (t >= NT) break;
      uint32_t b[2][16];
#pragma unroll
      for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const uint4 v = *reinterpret_cast<const uint4 *>(ss + (8 * t + i) * kHcUpStride + 64 * st + 32 * r + 8 * u);
          b[r][4 * u] = v.x;
          b[r][4 * u + 1] = v.y;
          b[r][4 * u + 2] = v.z;
          b[r][4 * u + 3] = v.w;
        }
      hc_q8_mma(tot[tt], a, b, e0, e1);
    }
#pragma unroll
    for (int v = 0; v < 4; ++v) q[v] = nq[v];
    d = nd;
  }
  __syncthreads();
  const int width = hc * hidden;
  if (on) {
#pragma unroll
    for (int tt = 0; tt < kHalf; ++tt) {
      const int t = hh * kHalf + tt;
      if (t >= NT) break;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int r, c;
        hc_q8_cell(lane, j, t, r, c);
        if (c < rows) {
          const float nv = __half2float(n[static_cast<int64_t>(c) * width + g * hidden + j0 + r]);
          cmb[(g * kRows + c) * 33 + r] = nv / (1.0f + expf(-tot[tt][j]));
        }
      }
    }
  }
  __syncthreads();
  for (int e = threadIdx.x; e < rows * 32; e += blockDim.x) {
    const int c = e >> 5, r = e & 31;
    float acc = 0.0f;
    for (int gg = 0; gg < hc; ++gg) acc += cmb[(gg * kRows + c) * 33 + r];
    xout[static_cast<int64_t>(c) * hidden + j0 + r] = __float2half_rn(acc / hc);
  }
}

/*
 * hc_down_q8_rows_kernel (steps of more rows than the kernels above serve well): the first product of a
 * hyper-connection on Q8_0P weights with tensor cores, in the arithmetic of hc_q8_mma (the exact int8 values as FP16,
 * the FP32 sum of each block of 32 times its d in FP32, the lane layout of hc_q8_cell), in the shape of a GEMM: a
 * block of W warps takes W weight tiles of 32 rows and NT n-tiles (8 NT activation rows) over the steps of its slice
 * (slices of nearly equal size). For each step of 64 values the block stages the step's activations in shared memory
 * once for all its warps, and each warp decodes its weight rows of the step once, half a step at a time, for all NT
 * n-tiles. The steps add in order. With one slice it ends with the act step (s, inject); else it writes its sums to
 * the workspace in the layout of hc_down_q8_mma_kernel, and hc_down_q8_finish_kernel adds the slices in order.
 */
constexpr int kHcRowsStride = 64 + 8;

/* The lane's 32 int8 values of one block of 32 as exact FP16 pairs (hc_q8_decode for half a step). */
__device__ __forceinline__ void hc_q8_decode_half(const uint4 &q0, const uint4 &q1, uint32_t (&a)[16]) {
  const uint32_t wv[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
  for (int u = 0; u < 8; ++u) {
    a[2 * u] = hc_hsub2(__byte_perm(wv[u], 0, 0x4140) ^ 0x64806480u, 0x64806480u);
    a[2 * u + 1] = hc_hsub2(__byte_perm(wv[u], 0, 0x4342) ^ 0x64806480u, 0x64806480u);
  }
}

/* The activations of step `step` (64 values) of rows 0 .. 8 NT - 1 of x (ld values apart; rows past `rows` repeat the
   last row) into xs. */
template <int NT>
__device__ __forceinline__ void hc_q8_rows_stage(half *xs, const half *x, int64_t ld, int rows, int step) {
  for (int e = threadIdx.x; e < NT * 64; e += blockDim.x) {
    const int r = e >> 3, c = e & 7;
    const uint4 v =
        __ldg(reinterpret_cast<const uint4 *>(x + static_cast<int64_t>(min(r, rows - 1)) * ld + step * 64) + c);
    *reinterpret_cast<uint4 *>(xs + r * kHcRowsStride + 8 * c) = v;
  }
}

/* tot[t] += the products of weight row wrow (the lane's row of its tile; zero when not on) and the activation rows of
   n-tile t over the steps s0 .. s1 - 1, k values per weight row. Every thread of the block calls it. */
template <int NT>
__device__ __forceinline__ void hc_q8_rows_loop(float (&tot)[NT][8], half *xs, const half *x, int64_t ld, int rows,
                                                const uint8_t *wrow, bool on, bool work, int k, int s0, int s1) {
  const int lane = threadIdx.x & 31;
  const int qp = (lane >> 2) & 3, i = (lane & 3) + 4 * (lane >> 4);
  const int ra = (i & 1) + 4 * (i >> 2);
  const int src0 = (ra & 3) + 4 * qp + 16 * (ra >> 2), src1 = ((ra + 2) & 3) + 4 * qp + 16 * ((ra + 2) >> 2);
  for (int st = s0; st < s1; ++st) {
    hc_q8_rows_stage<NT>(xs, x, ld, rows, st);
    uint4 q[4];
#pragma unroll
    for (int v = 0; v < 4; ++v)
      q[v] = on ? __ldg(reinterpret_cast<const uint4 *>(wrow) + 4 * st + v) : make_uint4(0, 0, 0, 0);
    const uint32_t d = on ? __ldg(reinterpret_cast<const uint32_t *>(wrow + k) + st) : 0u;
    __syncthreads();
    const uint32_t e0 = __shfl_sync(0xffffffffu, d, src0), e1 = __shfl_sync(0xffffffffu, d, src1);
    if (work) {
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        uint32_t a[16];
        hc_q8_decode_half(q[2 * r], q[2 * r + 1], a);
        const float sc0 = __half2float(__ushort_as_half(static_cast<unsigned short>(e0 >> (16 * r))));
        const float sc1 = __half2float(__ushort_as_half(static_cast<unsigned short>(e1 >> (16 * r))));
#pragma unroll
        for (int t = 0; t < NT; ++t) {
          uint32_t b[16];
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            const uint4 v = *reinterpret_cast<const uint4 *>(xs + (8 * t + i) * kHcRowsStride + 32 * r + 8 * u);
            b[4 * u] = v.x;
            b[4 * u + 1] = v.y;
            b[4 * u + 2] = v.z;
            b[4 * u + 3] = v.w;
          }
          float c[8];
#pragma unroll
          for (int j = 0; j < 8; ++j) c[j] = 0.0f;
#pragma unroll
          for (int u = 0; u < 8; ++u) mma_m8n8k4(c, a[2 * u], a[2 * u + 1], b[2 * u], b[2 * u + 1]);
#pragma unroll
          for (int j = 0; j < 8; ++j) tot[t][j] = fmaf((j & 2) ? sc1 : sc0, c[j], tot[t][j]);
        }
      }
    }
    __syncthreads();
  }
}

template <int NT>
__global__ void __launch_bounds__(384) hc_down_q8_rows_kernel(float *part, half *s, float *inject, const half *x,
                                                              int rows, const uint8_t *first, int64_t row_bytes,
                                                              int k, int c_used, int rank, int hc, int slices) {
  __shared__ __align__(16) half xs[NT * 8 * kHcRowsStride];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int tile = blockIdx.x * (blockDim.x >> 5) + warp, rb = blockIdx.y, slice = blockIdx.z;
  const int steps = k / 64, s0 = steps * slice / slices, s1 = steps * (slice + 1) / slices;
  x += static_cast<int64_t>(rb) * NT * 8 * k;
  const int brows = min(rows - rb * NT * 8, NT * 8);
  const int qp = (lane >> 2) & 3, i = (lane & 3) + 4 * (lane >> 4);
  const int row = tile * 32 + 8 * qp + i;
  const bool on = row < c_used, work = tile * 32 < c_used;
  const uint8_t *wrow = first + static_cast<int64_t>(on ? row : 0) * row_bytes;
  float tot[NT][8];
#pragma unroll
  for (int t = 0; t < NT; ++t)
#pragma unroll
    for (int j = 0; j < 8; ++j) tot[t][j] = 0.0f;
  hc_q8_rows_loop<NT>(tot, xs, x, k, brows, wrow, on, work, k, s0, s1);
  if (!work) return;
  if (slices > 1) {
    float *mine = part + ((static_cast<int64_t>(tile) * slices + slice) * gridDim.y + rb) * (NT * 256);
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
      for (int j = 0; j < 8; ++j) mine[(t * 8 + j) * 32 + lane] = tot[t][j];
    return;
  }
#pragma unroll
  for (int t = 0; t < NT; ++t)
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      int r, c;
      hc_q8_cell(lane, j, t, r, c);
      const int out = tile * 32 + r;
      if (out >= c_used || c >= brows) continue;
      const int64_t at = static_cast<int64_t>(rb) * NT * 8 + c;
      const float a = tot[t][j] / hc;
      if (out < rank)
        s[at * rank + out] = __float2half_rn(a / (1.0f + expf(-a)));
      else
        inject[at * hc + (out - rank)] = 2.0f / (1.0f + expf(-a));
    }
}

/*
 * hc_down_q8_rows2_kernel: hc_down_q8_rows_kernel with each warp on two weight tiles (each activation fragment that a
 * warp reads from shared memory feeds the products of both tiles), the activations of the next step loaded into
 * registers during the products of the current one (two shared-memory buffers, one block barrier per step) and the
 * weights of the next half step loaded during the products of the current half step. Same arithmetic per tile and
 * the same step order. Block (row block, slice) of W warps takes all the tiles of first (warp w: tiles 2 w and
 * 2 w + 1) over the steps of its slice; epilogue as hc_down_q8_rows_kernel. With 2 or 3 n-tiles a tile wholly past
 * c_used (the last warp's second tile for an odd tile count) is not decoded or multiplied, so that warp has the work
 * of one tile (2 blocks per SM: the 3-n-tile launch 5 to 9 % faster at hidden 2048, 97 to 161 rows); with 4 n-tiles
 * (one block per SM) the same skip made the launch slower, and the warp computes both tiles.
 */
template <int NT, int W>
__device__ __forceinline__ void hc_q8_rows2_fetch(uint4 (&v)[(NT * 64 + W * 32 - 1) / (W * 32)], const half *x,
                                                  int64_t ld, int rows, int step) {
#pragma unroll
  for (int l = 0; l < (NT * 64 + W * 32 - 1) / (W * 32); ++l) {
    const int e = threadIdx.x + l * W * 32;
    if (e < NT * 64) {
      const int r = e >> 3, c = e & 7;
      v[l] = __ldg(reinterpret_cast<const uint4 *>(x + static_cast<int64_t>(min(r, rows - 1)) * ld + step * 64) + c);
    }
  }
}

template <int NT, int W>
__device__ __forceinline__ void hc_q8_rows2_store(const uint4 (&v)[(NT * 64 + W * 32 - 1) / (W * 32)], half *xs) {
#pragma unroll
  for (int l = 0; l < (NT * 64 + W * 32 - 1) / (W * 32); ++l) {
    const int e = threadIdx.x + l * W * 32;
    if (e < NT * 64) *reinterpret_cast<uint4 *>(xs + (e >> 3) * kHcRowsStride + 8 * (e & 7)) = v[l];
  }
}

/* tot[tt][t] += the products of the lane's row of tile tt (wrow[tt]; zero when not on[tt]) and the activation rows
   of n-tile t over the steps s0 .. s1 - 1 (s0 < s1), k values per weight row; xs: two buffers of 8 NT rows. Every
   thread of the block calls it. */
template <int NT, int W>
__device__ __forceinline__ void hc_q8_rows2_loop(float (&tot)[2][NT][8], half *xs, const half *x, int64_t ld,
                                                 int rows, const uint8_t *const (&wrow)[2], const bool (&on)[2],
                                                 const bool (&live)[2], int k, int s0, int s1) {
  constexpr int kBuf = NT * 8 * kHcRowsStride;
  const int lane = threadIdx.x & 31;
  const int qp = (lane >> 2) & 3, i = (lane & 3) + 4 * (lane >> 4);
  const int ra = (i & 1) + 4 * (i >> 2);
  const int src0 = (ra & 3) + 4 * qp + 16 * (ra >> 2), src1 = ((ra + 2) & 3) + 4 * qp + 16 * ((ra + 2) >> 2);
  uint4 xa[(NT * 64 + W * 32 - 1) / (W * 32)];
  hc_q8_rows2_fetch<NT, W>(xa, x, ld, rows, s0);
  hc_q8_rows2_store<NT, W>(xa, xs);
  uint4 wq[2][2];
  uint32_t d[2];
#pragma unroll
  for (int tt = 0; tt < 2; ++tt) {
#pragma unroll
    for (int v = 0; v < 2; ++v)
      wq[tt][v] = on[tt] ? __ldg(reinterpret_cast<const uint4 *>(wrow[tt]) + 4 * s0 + v) : make_uint4(0, 0, 0, 0);
    d[tt] = on[tt] ? __ldg(reinterpret_cast<const uint32_t *>(wrow[tt] + k) + s0) : 0u;
  }
  __syncthreads();
  for (int st = s0; st < s1; ++st) {
    const half *buf = xs + ((st - s0) & 1) * kBuf;
    const bool more = st + 1 < s1;
    if (more) hc_q8_rows2_fetch<NT, W>(xa, x, ld, rows, st + 1);
    uint32_t nd[2] = {0u, 0u};
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      uint32_t a[2][16];
      float sc0[2], sc1[2];
#pragma unroll
      for (int tt = 0; tt < 2; ++tt) {
        if (NT <= 3 && !live[tt]) continue;
        hc_q8_decode_half(wq[tt][0], wq[tt][1], a[tt]);
        const uint32_t e0 = __shfl_sync(0xffffffffu, d[tt], src0), e1 = __shfl_sync(0xffffffffu, d[tt], src1);
        sc0[tt] = __half2float(__ushort_as_half(static_cast<unsigned short>(e0 >> (16 * r))));
        sc1[tt] = __half2float(__ushort_as_half(static_cast<unsigned short>(e1 >> (16 * r))));
      }
#pragma unroll
      for (int tt = 0; tt < 2; ++tt) {
        const int at = r == 0 ? 4 * st + 2 : 4 * (st + 1);
        const bool load = on[tt] && (r == 0 || more);
#pragma unroll
        for (int v = 0; v < 2; ++v)
          wq[tt][v] = load ? __ldg(reinterpret_cast<const uint4 *>(wrow[tt]) + at + v) : make_uint4(0, 0, 0, 0);
        if (r == 1 && load) nd[tt] = __ldg(reinterpret_cast<const uint32_t *>(wrow[tt] + k) + st + 1);
      }
      if (live[0]) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
          uint32_t b[16];
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            const uint4 v = *reinterpret_cast<const uint4 *>(buf + (8 * t + i) * kHcRowsStride + 32 * r + 8 * u);
            b[4 * u] = v.x;
            b[4 * u + 1] = v.y;
            b[4 * u + 2] = v.z;
            b[4 * u + 3] = v.w;
          }
#pragma unroll
          for (int tt = 0; tt < 2; ++tt) {
            if (NT <= 3 && !live[tt]) continue;
            float c[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) c[j] = 0.0f;
#pragma unroll
            for (int u = 0; u < 8; ++u) mma_m8n8k4(c, a[tt][2 * u], a[tt][2 * u + 1], b[2 * u], b[2 * u + 1]);
#pragma unroll
            for (int j = 0; j < 8; ++j) tot[tt][t][j] = fmaf((j & 2) ? sc1[tt] : sc0[tt], c[j], tot[tt][t][j]);
          }
        }
      }
    }
    if (more) {
      hc_q8_rows2_store<NT, W>(xa, xs + ((st + 1 - s0) & 1) * kBuf);
      d[0] = nd[0];
      d[1] = nd[1];
    }
    __syncthreads();
  }
}

template <int NT, int W>
__global__ void __launch_bounds__(W * 32) hc_down_q8_rows2_kernel(float *part, half *s, float *inject, const half *x,
                                                                  int rows, const uint8_t *first, int64_t row_bytes,
                                                                  int k, int c_used, int rank, int hc, int slices) {
  __shared__ __align__(16) half xs[2 * NT * 8 * kHcRowsStride];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int rb = blockIdx.x, slice = blockIdx.y;
  const int steps = k / 64, s0 = steps * slice / slices, s1 = steps * (slice + 1) / slices;
  x += static_cast<int64_t>(rb) * NT * 8 * k;
  const int brows = min(rows - rb * NT * 8, NT * 8);
  const int qp = (lane >> 2) & 3, i = (lane & 3) + 4 * (lane >> 4);
  const uint8_t *wrow[2];
  bool on[2], live[2];
#pragma unroll
  for (int tt = 0; tt < 2; ++tt) {
    const int row = (2 * warp + tt) * 32 + 8 * qp + i;
    on[tt] = row < c_used;
    live[tt] = (2 * warp + tt) * 32 < c_used;
    wrow[tt] = first + static_cast<int64_t>(on[tt] ? row : 0) * row_bytes;
  }
  float tot[2][NT][8];
#pragma unroll
  for (int tt = 0; tt < 2; ++tt)
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
      for (int j = 0; j < 8; ++j) tot[tt][t][j] = 0.0f;
  hc_q8_rows2_loop<NT, W>(tot, xs, x, k, brows, wrow, on, live, k, s0, s1);
#pragma unroll
  for (int tt = 0; tt < 2; ++tt) {
    const int tile = 2 * warp + tt;
    if (tile * 32 >= c_used) continue;
    if (slices > 1) {
      float *mine = part + ((static_cast<int64_t>(tile) * slices + slice) * gridDim.x + rb) * (NT * 256);
#pragma unroll
      for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int j = 0; j < 8; ++j) mine[(t * 8 + j) * 32 + lane] = tot[tt][t][j];
      continue;
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int r, c;
        hc_q8_cell(lane, j, t, r, c);
        const int out = tile * 32 + r;
        if (out >= c_used || c >= brows) continue;
        const int64_t at = static_cast<int64_t>(rb) * NT * 8 + c;
        const float a = tot[tt][t][j] / hc;
        if (out < rank)
          s[at * rank + out] = __float2half_rn(a / (1.0f + expf(-a)));
        else
          inject[at * hc + (out - rank)] = 2.0f / (1.0f + expf(-a));
      }
  }
}

/*
 * hc_up_q8_rows3_kernel (hc = 4, rank = 64 KS): the second product and the combine step for many rows with the
 * weights in registers. Warp g of block (j, lane) holds its lane's Q8_0P weight row of stream g (row g hidden + 32 j
 * + 8 qp + i) for all KS steps, loaded once, and the block walks the row blocks of 16 rows lane, lane + gridDim.y,
 * .. . Per row block: s (16 rows x rank) staged in shared memory (the next row block's s loads into registers during
 * the products of the current one, the n values of the lane's cells during the combine), the products in the
 * arithmetic of hc_q8_mma (the exact int8 values, the FP32 sum of each block of 32 times its d, steps in order),
 * then sigmoid(u) n per stream into shared memory and x = (((v0 + v1) + v2) + v3) / 4 (the order of
 * hc_up_q8_mma_kernel). An empty asm statement on the raw weights at each row block keeps the compiler from decoding
 * all of them once before the loop (that would need the registers of every decoded value).
 */
constexpr int kUp3Rows = 16;

template <int KS>
__global__ void __launch_bounds__(128, 2) hc_up_q8_rows3_kernel(half *xout, const half *s, int rows,
                                                                const uint8_t *up, int64_t row_bytes, const half *n,
                                                                int hidden) {
  constexpr int kRank = 64 * KS, kStride = kRank + 8, kLoads = (kUp3Rows * kRank / 8 + 127) / 128;
  __shared__ __align__(16) half ss[kUp3Rows * kStride];
  __shared__ float cmb[4][kUp3Rows][33];
  const int lane = threadIdx.x & 31, g = threadIdx.x >> 5;
  const int j0 = blockIdx.x * 32;
  const int qp = (lane >> 2) & 3, i = (lane & 3) + 4 * (lane >> 4);
  const int ra = (i & 1) + 4 * (i >> 2);
  const int src0 = (ra & 3) + 4 * qp + 16 * (ra >> 2), src1 = ((ra + 2) & 3) + 4 * qp + 16 * ((ra + 2) >> 2);
  const uint8_t *wrow = up + (static_cast<int64_t>(g) * hidden + j0 + 8 * qp + i) * row_bytes;
  uint4 wq[4 * KS];
  uint32_t wd[KS];
#pragma unroll
  for (int v = 0; v < 4 * KS; ++v) wq[v] = __ldg(reinterpret_cast<const uint4 *>(wrow) + v);
#pragma unroll
  for (int st = 0; st < KS; ++st) wd[st] = __ldg(reinterpret_cast<const uint32_t *>(wrow + kRank) + st);
  const int blocks = (rows + kUp3Rows - 1) / kUp3Rows, width = 4 * hidden;
  int rb = blockIdx.y;
  if (rb >= blocks) return;
  uint4 sp[kLoads];
  half nv[2][8];
  auto fetch_s = [&](int b) {
    const int r0 = b * kUp3Rows, br = min(rows - r0, kUp3Rows);
#pragma unroll
    for (int l = 0; l < kLoads; ++l) {
      const int e = threadIdx.x + l * 128;
      if (e < kUp3Rows * kRank / 8) {
        const int r = e / (kRank / 8), c = e % (kRank / 8);
        sp[l] = __ldg(reinterpret_cast<const uint4 *>(s + static_cast<int64_t>(r0 + min(r, br - 1)) * kRank) + c);
      }
    }
  };
  auto fetch_n = [&](int b) {
    const int r0 = b * kUp3Rows, br = min(rows - r0, kUp3Rows);
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int r, c;
        hc_q8_cell(lane, j, t, r, c);
        nv[t][j] = n[static_cast<int64_t>(r0 + min(c, br - 1)) * width + g * hidden + j0 + r];
      }
  };
  fetch_s(rb);
  fetch_n(rb);
  for (; rb < blocks; rb += gridDim.y) {
    const int r0 = rb * kUp3Rows, br = min(rows - r0, kUp3Rows);
#pragma unroll
    for (int l = 0; l < kLoads; ++l) {
      const int e = threadIdx.x + l * 128;
      if (e < kUp3Rows * kRank / 8)
        *reinterpret_cast<uint4 *>(ss + (e / (kRank / 8)) * kStride + 8 * (e % (kRank / 8))) = sp[l];
    }
    __syncthreads();
    if (rb + gridDim.y < blocks) fetch_s(rb + gridDim.y);
#pragma unroll
    for (int v = 0; v < 4 * KS; ++v)
      asm volatile("" : "+r"(wq[v].x), "+r"(wq[v].y), "+r"(wq[v].z), "+r"(wq[v].w));
    float tot[2][8];
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
      for (int j = 0; j < 8; ++j) tot[t][j] = 0.0f;
#pragma unroll
    for (int st = 0; st < KS; ++st) {
      const uint32_t e0 = __shfl_sync(0xffffffffu, wd[st], src0), e1 = __shfl_sync(0xffffffffu, wd[st], src1);
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        uint32_t a[16];
        hc_q8_decode_half(wq[4 * st + 2 * r], wq[4 * st + 2 * r + 1], a);
        const float sc0 = __half2float(__ushort_as_half(static_cast<unsigned short>(e0 >> (16 * r))));
        const float sc1 = __half2float(__ushort_as_half(static_cast<unsigned short>(e1 >> (16 * r))));
#pragma unroll
        for (int t = 0; t < 2; ++t) {
          uint32_t b[16];
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            const uint4 v = *reinterpret_cast<const uint4 *>(ss + (8 * t + i) * kStride + 64 * st + 32 * r + 8 * u);
            b[4 * u] = v.x;
            b[4 * u + 1] = v.y;
            b[4 * u + 2] = v.z;
            b[4 * u + 3] = v.w;
          }
          float c[8];
#pragma unroll
          for (int j = 0; j < 8; ++j) c[j] = 0.0f;
#pragma unroll
          for (int u = 0; u < 8; ++u) mma_m8n8k4(c, a[2 * u], a[2 * u + 1], b[2 * u], b[2 * u + 1]);
#pragma unroll
          for (int j = 0; j < 8; ++j) tot[t][j] = fmaf((j & 2) ? sc1 : sc0, c[j], tot[t][j]);
        }
      }
    }
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int r, c;
        hc_q8_cell(lane, j, t, r, c);
        cmb[g][c][r] = __half2float(nv[t][j]) / (1.0f + expf(-tot[t][j]));
      }
    if (rb + gridDim.y < blocks) fetch_n(rb + gridDim.y);
    __syncthreads();
    for (int e = threadIdx.x; e < br * 32; e += 128) {
      const int c = e >> 5, r = e & 31;
      const float acc = ((cmb[0][c][r] + cmb[1][c][r]) + cmb[2][c][r]) + cmb[3][c][r];
      xout[static_cast<int64_t>(r0 + c) * hidden + j0 + r] = __float2half_rn(acc / 4);
    }
    __syncthreads();
  }
}

/* FP16 [out_rows, k] of nrows Q8_0P rows (row_bytes apart): d q rounded to FP16, rows nrows .. out_rows - 1 zero.
   Thread e takes 8 values. */
__global__ void hc_q8_dequant_kernel(half *out, const uint8_t *rows, int64_t row_bytes, int nrows, int out_rows,
                                     int k) {
  const int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int per = k / 8;
  if (e >= static_cast<int64_t>(out_rows) * per) return;
  const int r = static_cast<int>(e / per), c = static_cast<int>(e % per) * 8;
  uint4 o = make_uint4(0, 0, 0, 0);
  if (r < nrows) {
    const uint8_t *row = rows + static_cast<int64_t>(r) * row_bytes;
    const uint2 q = *reinterpret_cast<const uint2 *>(row + c);
    float w[8];
    q8_values(q, __half2float(__ushort_as_half(reinterpret_cast<const unsigned short *>(row + k)[c / 32])), w);
    half2 *oh = reinterpret_cast<half2 *>(&o);
#pragma unroll
    for (int i = 0; i < 4; ++i) oh[i] = __floats2half2_rn(w[2 * i], w[2 * i + 1]);
  }
  reinterpret_cast<uint4 *>(out)[e] = o;
}


/* hc_rows for the kernels that take up to kHcWideRows rows (the sliced hc_down and hc_up_combine, FP16 and Q8_0). */
template <class Fn>
bool hc_rows_wide(int rows, Fn &&f) {
  switch (rows) {
    case 9: f(std::integral_constant<int, 9>{}); return true;
    case 10: f(std::integral_constant<int, 10>{}); return true;
    case 11: f(std::integral_constant<int, 11>{}); return true;
    case 12: f(std::integral_constant<int, 12>{}); return true;
    case 13: f(std::integral_constant<int, 13>{}); return true;
    case 14: f(std::integral_constant<int, 14>{}); return true;
    case 15: f(std::integral_constant<int, 15>{}); return true;
    case 16: f(std::integral_constant<int, 16>{}); return true;
    default: return false;
  }
}

template <class Fn>
bool hc_rows(int rows, Fn &&f) {
  switch (rows) {
    case 1: f(std::integral_constant<int, 1>{}); return true;
    case 2: f(std::integral_constant<int, 2>{}); return true;
    case 3: f(std::integral_constant<int, 3>{}); return true;
    case 4: f(std::integral_constant<int, 4>{}); return true;
    case 5: f(std::integral_constant<int, 5>{}); return true;
    case 6: f(std::integral_constant<int, 6>{}); return true;
    case 7: f(std::integral_constant<int, 7>{}); return true;
    case 8: f(std::integral_constant<int, 8>{}); return true;
    default: return false;
  }
}

}  // namespace
}  // namespace seventy

SEVENTY_API int seventy_hc_norm(void *out, const float *h, const float *weight, int rows, int hc, int hidden,
                                float eps, cudaStream_t stream) {
  using namespace seventy;
  if (out == nullptr || h == nullptr || weight == nullptr || rows < 0 || hc < 1 || hidden < 1)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (rows == 0) return SEVENTY_OK;
  hc_norm_kernel<<<rows * hc, 256, 0, stream>>>(static_cast<half *>(out), h, weight, hc, hidden, eps);
  return launch_status();
}

SEVENTY_API int seventy_hc_act(void *s, float *inject, const float *d, int rows, int rank, int hc, int ld,
                               cudaStream_t stream) {
  using namespace seventy;
  if (s == nullptr || d == nullptr || rows < 0 || rank < 1 || hc < 1 || ld < rank) return SEVENTY_ERR_INVALID_ARGUMENT;
  const int width = rank + (inject != nullptr ? hc : 0);
  if (rows == 0) return SEVENTY_OK;
  hc_act_kernel<<<(rows * width + 255) / 256, 256, 0, stream>>>(static_cast<half *>(s), inject, d, rows, rank, hc,
                                                                 ld, inject != nullptr);
  return launch_status();
}

SEVENTY_API int seventy_hc_combine(void *x, const float *u, const void *n, int rows, int hc, int hidden,
                                   cudaStream_t stream) {
  using namespace seventy;
  if (x == nullptr || u == nullptr || n == nullptr || rows < 0 || hc < 1 || hidden < 1)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (rows == 0) return SEVENTY_OK;
  hc_combine_kernel<<<(rows * hidden + 255) / 256, 256, 0, stream>>>(static_cast<half *>(x), u,
                                                                      static_cast<const half *>(n), rows, hc, hidden);
  return launch_status();
}

SEVENTY_API int seventy_hc_inject(float *h, const void *y, const float *w, int rows, int hc, int hidden,
                                  cudaStream_t stream) {
  using namespace seventy;
  if (h == nullptr || y == nullptr || w == nullptr || rows < 0 || hc < 1 || hidden < 1)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  const int64_t total = static_cast<int64_t>(rows) * hc * hidden;
  if (total == 0) return SEVENTY_OK;
  hc_inject_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(h, static_cast<const half *>(y), w,
                                                                                    rows, hc, hidden);
  return launch_status();
}

/* The tile of the hc_down kernels for a hidden size: 1280 values when it divides it, else 1024; 0 when neither
   does. */
static int hc_tile(int hidden) {
  using namespace seventy;
  return hidden % kHcTileWide == 0 ? kHcTileWide : hidden % kHcTileNarrow == 0 ? kHcTileNarrow : 0;
}

template <class F>
static void hc_tiles(int tile, F &&f) {
  using namespace seventy;
  if (tile == kHcTileWide)
    f(std::integral_constant<int, kHcTileWide>{});
  else
    f(std::integral_constant<int, kHcTileNarrow>{});
}

/* Devices that seventy_hc_down keeps a shared-memory attribute for. */
constexpr int kHcDevices = 64;

/* hc_down_kernel takes 2 R T FP32 values of dynamic shared memory and its static arrays (ssw, dots, rs_s) on top. The
   sum passes the 48 KB default before the dynamic part alone does (R = 6, T = 1024: 48 KB + 4.8 KB), so the launch
   sets the dynamic limit for every (R, T) once on each device (the attribute is kept per device). */
SEVENTY_API int seventy_hc_down(float *rs, float *s, float *inject, const float *h, const float *norm,
                                const void *first, int rows, int k, int hidden, int c_used, int rank, int hc, float eps,
                                cudaStream_t stream) {
  using namespace seventy;
  if (rs == nullptr || s == nullptr || h == nullptr || norm == nullptr || first == nullptr || rows < 1 ||
      rows > kHcMaxRows || hc_tile(hidden) == 0 || k != hc * hidden || hc < 1 || hc > kHcMaxStreams ||
      k / hc_tile(hidden) > kHcMaxTiles || rank < 1 || c_used < rank || (c_used > rank && inject == nullptr) ||
      !aligned(h, 16) || !aligned(first, 16) || k % 8)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kHcDevices) return SEVENTY_ERR_INVALID_ARGUMENT;
  int code = SEVENTY_OK;
  hc_tiles(hc_tile(hidden), [&](auto tile) {
    constexpr int T = decltype(tile)::value;
    hc_rows(rows, [&](auto r) {
      constexpr int R = decltype(r)::value;
      const int smem = 2 * R * T * static_cast<int>(sizeof(float));
      static bool attr[kHcDevices] = {false};
      if (!attr[dev]) {
        if (cudaFuncSetAttribute(hc_down_kernel<R, T>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) !=
            cudaSuccess) {
          code = SEVENTY_ERR_INVALID_ARGUMENT;
          return;
        }
        attr[dev] = true;
      }
      hc_down_kernel<R, T><<<(c_used + 7) / 8, 256, smem, stream>>>(rs, s, inject, h, norm,
                                                                    static_cast<const half *>(first), k, hidden,
                                                                    c_used, rank, hc, eps);
    });
  });
  if (code != SEVENTY_OK) return code;
  return launch_status();
}

SEVENTY_API int64_t seventy_hc_split_workspace(int c_used, int k) {
  using namespace seventy;
  const int64_t cells = static_cast<int64_t>((c_used + 7) / 8) * (k / kHcTileNarrow);
  return cells * (8 + 1) * kHcWideRows * static_cast<int64_t>(sizeof(float)) +
         ((c_used + 7) / 8) * static_cast<int64_t>(sizeof(int));
}

SEVENTY_API int seventy_hc_down_split(float *rs, float *s, float *inject, const float *h, const float *norm,
                                      const void *first, int rows, int k, int hidden, int c_used, int rank, int hc,
                                      float eps, void *workspace, int64_t workspace_bytes, int *counters,
                                      cudaStream_t stream) {
  using namespace seventy;
  if (rs == nullptr || s == nullptr || h == nullptr || norm == nullptr || first == nullptr || rows < 1 ||
      rows > kHcWideRows || hc_tile(hidden) == 0 || k != hc * hidden || hc < 1 || hc > kHcMaxStreams || rank < 1 ||
      c_used < rank || (c_used > rank && inject == nullptr) || !aligned(h, 16) || !aligned(first, 16) ||
      workspace == nullptr || counters == nullptr || !aligned(workspace, 16) ||
      workspace_bytes < seventy_hc_split_workspace(c_used, k) - ((c_used + 7) / 8) * static_cast<int64_t>(sizeof(int)))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  const int groups = (c_used + 7) / 8, slices = k / hc_tile(hidden);
  float *dot_part = static_cast<float *>(workspace);
  float *ss_part = dot_part + static_cast<int64_t>(groups) * slices * 8 * kHcWideRows;
  hc_tiles(hc_tile(hidden), [&](auto tile) {
    constexpr int T = decltype(tile)::value;
    auto launch = [&](auto r) {
      constexpr int R = decltype(r)::value;
      hc_down_split_kernel<R, T><<<dim3(groups, slices), 128, 0, stream>>>(
          rs, s, inject, h, norm, static_cast<const half *>(first), k, hidden, c_used, rank, hc, eps, dot_part,
          ss_part, counters);
    };
    if (!hc_rows(rows, launch)) hc_rows_wide(rows, launch);
  });
  return launch_status();
}

SEVENTY_API int seventy_hc_up_combine(void *x, const float *s, const void *up, const float *h, const float *norm,
                                      const float *rs, int rows, int rank, int hc, int hidden, cudaStream_t stream) {
  using namespace seventy;
  if (x == nullptr || s == nullptr || up == nullptr || h == nullptr || norm == nullptr || rs == nullptr || rows < 1 ||
      rows > kHcWideRows || rank % 64 || rank > 320 || hc < 1 || hc > kUpStreams || hidden < 1 || (hc * hidden) % 32)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (hc_rows(rows, [&](auto r) {
        constexpr int R = decltype(r)::value;
        hc_up_combine_kernel<R><<<(hidden + 3) / 4, 128, 0, stream>>>(static_cast<half *>(x), s,
                                                                      static_cast<const half *>(up), h, norm, rs,
                                                                      rank, hc, hidden);
      }))
    return launch_status();
  hc_rows_wide(rows, [&](auto r) {
    constexpr int R = decltype(r)::value;
    hc_up_combine_wide_kernel<R><<<(hidden + 3) / 4, 128, 0, stream>>>(static_cast<half *>(x), s,
                                                                       static_cast<const half *>(up), h, norm, rs,
                                                                       rank, hc, hidden);
  });
  return launch_status();
}

/* seventy_hc_down_split on GGUF Q8_0 weights: first holds c_used Q8_0P rows of k values, row_bytes apart
   (hc_down_split_q8_kernel). The workspace and counters of seventy_hc_split_workspace. */
SEVENTY_API int seventy_hc_down_split_q8(float *rs, float *s, float *inject, const float *h, const float *norm,
                                         const void *first, int64_t row_bytes, int rows, int k, int hidden, int c_used,
                                         int rank, int hc, float eps, void *workspace, int64_t workspace_bytes,
                                         int *counters, cudaStream_t stream) {
  using namespace seventy;
  if (rs == nullptr || s == nullptr || h == nullptr || norm == nullptr || first == nullptr || rows < 1 ||
      rows > kHcWideRows || hc_tile(hidden) == 0 || k != hc * hidden || hc < 1 || hc > kHcMaxStreams || rank < 1 ||
      c_used < rank || (c_used > rank && inject == nullptr) || !aligned(h, 16) || !aligned(first, 16) ||
      row_bytes < k + k / 16 || row_bytes % 16 || workspace == nullptr || counters == nullptr ||
      !aligned(workspace, 16) ||
      workspace_bytes < seventy_hc_split_workspace(c_used, k) - ((c_used + 7) / 8) * static_cast<int64_t>(sizeof(int)))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  const int groups = (c_used + 7) / 8, slices = k / hc_tile(hidden);
  float *dot_part = static_cast<float *>(workspace);
  float *ss_part = dot_part + static_cast<int64_t>(groups) * slices * 8 * kHcWideRows;
  hc_tiles(hc_tile(hidden), [&](auto tile) {
    constexpr int T = decltype(tile)::value;
    auto launch = [&](auto r) {
      constexpr int R = decltype(r)::value;
      if constexpr (T == kHcTileWide && R <= kHcMaxRows)
        hc_down_split_q8_wide_kernel<R, T><<<dim3(groups, slices), 128, 0, stream>>>(
            rs, s, inject, h, norm, static_cast<const uint8_t *>(first), row_bytes, k, hidden, c_used, rank, hc, eps,
            dot_part, ss_part, counters);
      else
        hc_down_split_q8_kernel<R, T><<<dim3(groups, slices), 128, 0, stream>>>(
            rs, s, inject, h, norm, static_cast<const uint8_t *>(first), row_bytes, k, hidden, c_used, rank, hc, eps,
            dot_part, ss_part, counters);
    };
    if (!hc_rows(rows, launch)) hc_rows_wide(rows, launch);
  });
  return launch_status();
}

/* seventy_hc_up_combine on GGUF Q8_0 weights: up holds hc x hidden Q8_0P rows of rank values, row_bytes apart
   (hc_up_combine_q8_kernel). */
SEVENTY_API int seventy_hc_up_combine_q8(void *x, const float *s, const void *up, int64_t row_bytes, const float *h,
                                         const float *norm, const float *rs, int rows, int rank, int hc, int hidden,
                                         cudaStream_t stream) {
  using namespace seventy;
  if (x == nullptr || s == nullptr || up == nullptr || h == nullptr || norm == nullptr || rs == nullptr || rows < 1 ||
      rows > kHcWideRows || rank % 64 || rank < 64 || hc < 1 || hc > kUpStreams || hidden < 1 ||
      row_bytes < rank + rank / 16 || row_bytes % 16 || !aligned(up, 16) || !aligned(s, 16))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  auto launch = [&](auto r) {
    constexpr int R = decltype(r)::value;
    if constexpr (R == 8)
      hc_up_combine_q8_8_kernel<<<(hidden + 3) / 4, 128, 0, stream>>>(static_cast<half *>(x), s,
                                                                      static_cast<const uint8_t *>(up), row_bytes, h,
                                                                      norm, rs, rank, hc, hidden);
    else
      hc_up_combine_q8_kernel<R><<<(hidden + 3) / 4, 128, 0, stream>>>(static_cast<half *>(x), s,
                                                                       static_cast<const uint8_t *>(up), row_bytes, h,
                                                                       norm, rs, rank, hc, hidden);
  };
  if (!hc_rows(rows, launch)) hc_rows_wide(rows, launch);
  return launch_status();
}

/* Bytes of the workspace of seventy_hc_down_q8_mma for c_used weight rows of k values (the slice sums of kHcMmaRows
   rows). */
SEVENTY_API int64_t seventy_hc_q8_mma_workspace(int c_used, int k) {
  using namespace seventy;
  return static_cast<int64_t>((c_used + 31) / 32) * (k / kHcMmaSlice) * (kHcMmaRows / 8) * 256 *
         static_cast<int64_t>(sizeof(float));
}

/* The first product and the act step of a hyper-connection for 1 to kHcMmaRows rows on GGUF Q8_0 weights
   (hc_down_q8_mma_kernel, then hc_down_q8_finish_kernel): n FP16 [rows, k] (seventy_hc_norm), first c_used Q8_0P rows
   of k values (row_bytes apart, k a multiple of kHcMmaSlice); s FP16 [rows, rank], inject FP32 [rows, hc] (when
   c_used > rank). */
SEVENTY_API int seventy_hc_down_q8_mma(void *s, float *inject, const void *n, const void *first, int64_t row_bytes,
                                       int rows, int k, int c_used, int rank, int hc, void *workspace,
                                       int64_t workspace_bytes, cudaStream_t stream) {
  using namespace seventy;
  if (s == nullptr || n == nullptr || first == nullptr || rows < 1 || rows > kHcMmaRows || k % kHcMmaSlice ||
      k < kHcMmaSlice || rank < 1 || c_used < rank || (c_used > rank && inject == nullptr) || hc < 1 ||
      row_bytes < k + k / 16 || row_bytes % 16 || !aligned(first, 16) || !aligned(n, 16) || workspace == nullptr ||
      !aligned(workspace, 16) || workspace_bytes < seventy_hc_q8_mma_workspace(c_used, k))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  constexpr int NT = kHcMmaTiles;
  const int tiles = (c_used + 31) / 32, slices = k / kHcMmaSlice, blocks = (rows + 8 * NT - 1) / (8 * NT);
  float *part = static_cast<float *>(workspace);
  hc_down_q8_mma_kernel<NT><<<dim3(tiles, slices, blocks), kHcMmaWarps * 32, 0, stream>>>(
      part, static_cast<const half *>(n), rows, static_cast<const uint8_t *>(first), row_bytes, k, c_used);
  hc_down_q8_finish_kernel<NT><<<dim3(tiles, blocks * NT), 256, 0, stream>>>(static_cast<half *>(s), inject, part,
                                                                             slices, rows, c_used, rank, hc);
  return launch_status();
}

/* The second product and the combine step of a hyper-connection on GGUF Q8_0 weights
   (hc_up_q8_mma_kernel, blocks of up to 64 rows): s FP16 [rows, rank], up hc x hidden Q8_0P rows of rank values
   (row_bytes apart), n FP16 [rows, hc x hidden] (seventy_hc_norm); x FP16 [rows, hidden]. */
SEVENTY_API int seventy_hc_up_q8_mma(void *x, const void *s, const void *up, int64_t row_bytes, const void *n,
                                     int rows, int rank, int hc, int hidden, cudaStream_t stream) {
  using namespace seventy;
  if (x == nullptr || s == nullptr || up == nullptr || n == nullptr || rows < 1 ||
      rank % 64 || rank < 64 || rank > kHcUpStride - 8 || hc < 1 || hc > kUpStreams || hidden % 32 || hidden < 32 ||
      row_bytes < rank + rank / 16 || row_bytes % 16 || !aligned(up, 16) || !aligned(s, 16))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  auto launch = [&](auto nt) {
    constexpr int NT = decltype(nt)::value;
    hc_up_q8_mma_kernel<NT><<<dim3(hidden / 32, (rows + 8 * NT - 1) / (8 * NT)), 2 * kUpStreams * 32, 0, stream>>>(
        static_cast<half *>(x), static_cast<const half *>(s), rows, static_cast<const uint8_t *>(up), row_bytes,
        rank, static_cast<const half *>(n), hc, hidden);
  };
  if (rows <= 8 * kHcMmaTiles * 2)
    launch(std::integral_constant<int, kHcMmaTiles>{});
  else
    launch(std::integral_constant<int, 8>{});
  return launch_status();
}

/* FP16 [out_rows, k] of nrows GGUF Q8_0 rows in Q8_0P (row_bytes apart): each value d q rounded to FP16 (the values of
   the FP16 copy of the weight), the rows past nrows zero (hc_q8_dequant_kernel). */
SEVENTY_API int seventy_hc_q8_dequant(void *out, const void *rows, int64_t row_bytes, int nrows, int out_rows, int k,
                                      cudaStream_t stream) {
  using namespace seventy;
  if (out == nullptr || rows == nullptr || nrows < 0 || out_rows < nrows || k % 32 || k < 32 ||
      row_bytes < k + k / 16 || row_bytes % 16 || !aligned(out, 16) || !aligned(rows, 16))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  const int64_t total = static_cast<int64_t>(out_rows) * (k / 8);
  if (total == 0) return SEVENTY_OK;
  hc_q8_dequant_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
      static_cast<half *>(out), static_cast<const uint8_t *>(rows), row_bytes, nrows, out_rows, k);
  return launch_status();
}

/* The row blocks of hc_down_q8_rows_kernel: nt n-tiles (8 nt rows) per
   block; with nt 0, nearly equal blocks of at most 64 rows. */
static int hc_rows_nt(int rows, int nt) {
  if (nt >= 1 && nt <= 8) return nt;
  const int blocks = (rows + 63) / 64;
  return ((rows + blocks - 1) / blocks + 7) / 8;
}

/* The launch of seventy_hc_down_q8_rows: kind 1 = hc_down_q8_rows_kernel (warps per block, 0: 3; n-tiles per row
   block, 0: hc_rows_nt), kind 2 = hc_down_q8_rows2_kernel (all tiles in one block of (tiles + 1) / 2 warps, 5 or 6;
   n-tiles 2, 3 or 4, 0: 4), kind 0 = 2 where it applies, else 1; slices of the k steps (0: kind 1, enough blocks for
   4 per SM on 80 SMs; kind 2, at most the blocks that fit at once, hc_rows2_resident; at most one slice per 2
   steps). */
/* Blocks of hc_down_q8_rows2_kernel<nt, warps> that one SM holds at once (CUDA occupancy). */
static int hc_rows2_resident(int nt, int warps) {
  using namespace seventy;
  int n = 1;
  auto occ = [&](auto f) { cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, f, warps * 32, 0); };
  if (warps == 5)
    nt == 2 ? occ(hc_down_q8_rows2_kernel<2, 5>) : nt == 3 ? occ(hc_down_q8_rows2_kernel<3, 5>)
                                                       : occ(hc_down_q8_rows2_kernel<4, 5>);
  else
    nt == 2 ? occ(hc_down_q8_rows2_kernel<2, 6>) : nt == 3 ? occ(hc_down_q8_rows2_kernel<3, 6>)
                                                       : occ(hc_down_q8_rows2_kernel<4, 6>);
  return std::max(1, n);
}

struct HcDownRows {
  int kind, warps, nt, blocks, groups, slices;
};

static HcDownRows hc_down_rows_plan(int rows, int k, int c_used, int kind, int warps, int slices, int nt) {
  HcDownRows p;
  const int tiles = (c_used + 31) / 32, pairs = (tiles + 1) / 2;
  p.kind = kind != 1 && (pairs == 5 || pairs == 6) ? 2 : 1;
  if (p.kind == 2) {
    p.warps = pairs;
    p.nt = nt == 2 || nt == 3 ? nt : 4;
    p.groups = 1;
  } else {
    p.warps = warps >= 1 && warps <= 12 ? warps : 3;
    p.nt = hc_rows_nt(rows, nt);
    p.groups = (tiles + p.warps - 1) / p.warps;
  }
  p.blocks = (rows + 8 * p.nt - 1) / (8 * p.nt);
  const int steps = k / 64;
  if (slices < 1 && p.kind == 2) {
    int dev = 0, sms = 80;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    slices = std::max(1, std::min(steps / 2, hc_rows2_resident(p.nt, p.warps) * sms / p.blocks));
  }
  if (slices < 1) slices = std::max(1, std::min(steps / 2, (320 + p.groups * p.blocks - 1) / (p.groups * p.blocks)));
  p.slices = std::min(slices, steps);
  return p;
}

/* Bytes of the workspace of seventy_hc_down_q8_rows for these arguments (16 when it needs none). */
SEVENTY_API int64_t seventy_hc_down_q8_rows_workspace(int rows, int k, int c_used, int kind, int warps, int slices,
                                                      int nt) {
  using namespace seventy;
  if (rows < 1 || k < 64 || c_used < 1) return 16;
  const HcDownRows p = hc_down_rows_plan(rows, k, c_used, kind, warps, slices, nt);
  if (p.slices == 1) return 16;
  return static_cast<int64_t>((c_used + 31) / 32) * p.slices * p.blocks * p.nt * 256 *
         static_cast<int64_t>(sizeof(float));
}

/* The first product and the act step of a hyper-connection on GGUF Q8_0 weights for any number of rows
   (hc_down_q8_rows_kernel or hc_down_q8_rows2_kernel; with more than one slice, then hc_down_q8_finish_kernel): n
   FP16 [rows, k] (seventy_hc_norm), first c_used Q8_0P rows of k values (row_bytes apart, k a multiple of 64); s FP16
   [rows, rank], inject FP32 [rows, hc] (when c_used > rank). kind, warps, slices and nt: the launch (0: chosen;
   hc_down_rows_plan). */
SEVENTY_API int seventy_hc_down_q8_rows(void *s, float *inject, const void *n, const void *first, int64_t row_bytes,
                                        int rows, int k, int c_used, int rank, int hc, int kind, int warps,
                                        int slices, int nt, void *workspace, int64_t workspace_bytes,
                                        cudaStream_t stream) {
  using namespace seventy;
  if (s == nullptr || n == nullptr || first == nullptr || rows < 1 || k % 64 || k < 64 || rank < 1 ||
      c_used < rank || (c_used > rank && inject == nullptr) || hc < 1 || row_bytes < k + k / 16 || row_bytes % 16 ||
      !aligned(first, 16) || !aligned(n, 16) || kind < 0 || kind > 2 || warps < 0 || warps > 12 || slices < 0 ||
      nt < 0 || nt > 8)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  const HcDownRows p = hc_down_rows_plan(rows, k, c_used, kind, warps, slices, nt);
  if (p.slices > 1 && (workspace == nullptr || !aligned(workspace, 16) ||
                       workspace_bytes < seventy_hc_down_q8_rows_workspace(rows, k, c_used, kind, warps, slices, nt)))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  float *part = static_cast<float *>(workspace);
  const int tiles = (c_used + 31) / 32;
  hc_rows(p.nt, [&](auto v) {
    constexpr int NT = decltype(v)::value;
    if (p.kind == 2) {
      auto launch = [&](auto w) {
        constexpr int W = decltype(w)::value;
        if constexpr (NT >= 2 && NT <= 4)
          hc_down_q8_rows2_kernel<NT, W><<<dim3(p.blocks, p.slices), W * 32, 0, stream>>>(
              part, static_cast<half *>(s), inject, static_cast<const half *>(n), rows,
              static_cast<const uint8_t *>(first), row_bytes, k, c_used, rank, hc, p.slices);
      };
      if (p.warps == 5)
        launch(std::integral_constant<int, 5>{});
      else
        launch(std::integral_constant<int, 6>{});
    } else {
      hc_down_q8_rows_kernel<NT><<<dim3(p.groups, p.blocks, p.slices), p.warps * 32, 0, stream>>>(
          part, static_cast<half *>(s), inject, static_cast<const half *>(n), rows,
          static_cast<const uint8_t *>(first), row_bytes, k, c_used, rank, hc, p.slices);
    }
    if (p.slices > 1)
      hc_down_q8_finish_kernel<NT><<<dim3(tiles, p.blocks * NT), 256, 0, stream>>>(static_cast<half *>(s), inject,
                                                                                    part, p.slices, rows, c_used,
                                                                                    rank, hc);
  });
  return launch_status();
}

/* Blocks per column group of hc_up_q8_rows3_kernel for `blocks` row blocks and `groups` column groups: the count
   with the least time under the model (waves of 2 blocks per SM) x (row blocks per block + 0.63), the second factor's
   constant the fixed cost of a block (the load of its weights) measured in row blocks (one V100, 2048 rows, 4 and 64
   blocks per column group); fewest blocks on equal time. */
static int hc_up3_lanes(int blocks, int groups) {
  constexpr int kDevices = 64;
  static int sms[kDevices] = {0};
  int dev = 0;
  cudaGetDevice(&dev);
  int n = 80;
  if (dev >= 0 && dev < kDevices) {
    if (!sms[dev]) cudaDeviceGetAttribute(&sms[dev], cudaDevAttrMultiProcessorCount, dev);
    n = sms[dev];
  }
  const int resident = 2 * n;
  int best = 1;
  double cost = 0.0;
  for (int lanes = 1; lanes <= blocks; ++lanes) {
    const double c = static_cast<double>((groups * lanes + resident - 1) / resident) *
                     ((blocks + lanes - 1) / lanes + 0.63);
    if (lanes == 1 || c < cost - 1e-9) {
      cost = c;
      best = lanes;
    }
  }
  return best;
}

/* The second product and the combine step of a hyper-connection on GGUF Q8_0 weights for any number of rows
   (hc_up_q8_rows3_kernel; hc 4, rank 256 or 320): s FP16 [rows, rank], up 4 x hidden Q8_0P rows of rank values
   (row_bytes apart), n FP16 [rows, 4 x hidden] (seventy_hc_norm); x FP16 [rows, hidden]. lanes: the blocks per
   column group that walk the row blocks of 16 rows (0: hc_up3_lanes). */
SEVENTY_API int seventy_hc_up_q8_rows(void *x, const void *s, const void *up, int64_t row_bytes, const void *n,
                                      int rows, int rank, int hc, int hidden, int lanes, cudaStream_t stream) {
  using namespace seventy;
  if (x == nullptr || s == nullptr || up == nullptr || n == nullptr || rows < 1 || (rank != 256 && rank != 320) ||
      hc != 4 || hidden % 32 || hidden < 32 || row_bytes < rank + rank / 16 || row_bytes % 16 || !aligned(up, 16) ||
      !aligned(s, 16) || lanes < 0)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  const int blocks = (rows + kUp3Rows - 1) / kUp3Rows, groups = hidden / 32;
  const int use = lanes > 0 ? min(lanes, blocks) : hc_up3_lanes(blocks, groups);
  if (rank == 256)
    hc_up_q8_rows3_kernel<4><<<dim3(groups, use), 128, 0, stream>>>(
        static_cast<half *>(x), static_cast<const half *>(s), rows, static_cast<const uint8_t *>(up), row_bytes,
        static_cast<const half *>(n), hidden);
  else
    hc_up_q8_rows3_kernel<5><<<dim3(groups, use), 128, 0, stream>>>(
        static_cast<half *>(x), static_cast<const half *>(s), rows, static_cast<const uint8_t *>(up), row_bytes,
        static_cast<const half *>(n), hidden);
  return launch_status();
}
