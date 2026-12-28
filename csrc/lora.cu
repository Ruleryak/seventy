#include "lora.cuh"

/*
 * The products of LoRA adapters (seventy/lora.py) for rows that each use their own adapters, deterministic and
 * batch-invariant: no atomics in any sum, a fixed order for every sum, and every row computed on its own, so that the
 * result of a row does not depend on the other rows of the step or on their count.
 *
 * One launch serves one projection (x, y) for every mix of adapters of the step. The step table (steps, int4 per
 * entry: table index, first, end) gives the rows of each mix: first .. end - 1 in the row lists src (rows of x) and dst
 * (rows of u and y). The parts of a mix on the projection are parts[index * parts_stride + p] for p < heads[index *
 * heads_stride].x (heads: int2 {parts, rank groups}); the parts add in that order. Grids are fixed (a CUDA graph
 * freezes them); each block takes the units blockIdx, blockIdx + gridDim, .. of the step, which every block finds
 * from the step table. Activations are arguments, so every graph bucket shares the tables; a step writes only the step
 * table and the row lists.
 *
 * shrink: u[dst[t], u_col + j] = sum_k x[src[t], k] a[j, k] with FP16 x, FP16 a [rank, k] and FP32 u. The sum over k
 * has one order: chunks of kChunk values, each of kShrinkWarps sub-chunks of kSub; in a sub-chunk the four quad-pairs
 * of a warp each take every fourth group of 4 values (Volta mma.m8n8k4, FP32 accumulators) and their sums add in
 * quad-pair order; the sub-chunk sums add in order into the chunk sum; the chunk sums add in chunk order from 0.0f.
 * Two launch forms give the same bits: one block per chunk and unit, the last block of each unit adding the chunk sums
 * from a workspace (few rows), or one block per unit that adds the chunk sums as it goes (many rows).
 * expand: y[dst[t], y_col_p + c] += rw[dst[t]] * sum_p scale_p sum_j u[dst[t], u_col_p + j] b_p[c, j] for the parts p
 * of each mix in their order on tensor cores (u split into two FP16 halves per row), FP32 sums, one rounding into
 * FP16 y or one add into FP32 y (the routed experts' down products, rw the pair weights).
 * gather: u[dst[t], u_col + j] = a[j, tokens[src[t]]] (the embedding's first product, then expand).
 */
namespace seventy {
namespace {

using namespace lora_dev;

constexpr int kExpandWarps = 4;
constexpr int kExpandCols = 32 * kExpandWarps;
constexpr int kExpandRows = 32;
constexpr int kPrefetch = 16;

/* The shrink products of a launch (shrink_items) on a grid of its own. */
template <bool SPLIT>
__global__ void __launch_bounds__(kShrinkWarps * 32) lora_shrink_kernel(ShrinkJob job) {
  __shared__ ShrinkShared<1> sh;
  shrink_items<SPLIT, 1>(job, sh, static_cast<int>(blockIdx.x), static_cast<int>(gridDim.x));
}

/* The embedding's first product: u[dst, u_col + j] = a[j, token]; units (entry, part). */
__global__ void lora_gather_kernel(const SeventyLoraPart *parts, int64_t parts_stride, const int2 *heads,
                                   int64_t heads_stride, const int4 *steps, int n_steps, const int *tokens,
                                   const int *src, const int *dst, int vocab, float *u, int64_t u_ld) {
  __shared__ Work w;
  load_work(w, steps, n_steps, heads, heads_stride, [](int, int2 h) { return h.x; });
  const int total = w.start[kMaxSteps];
  for (int unit = static_cast<int>(blockIdx.x); unit < total; unit += static_cast<int>(gridDim.x)) {
    const int s = entry_of(w, unit);
    const SeventyLoraPart pt = parts[static_cast<int64_t>(w.index[s]) * parts_stride + (unit - w.start[s])];
    if (pt.rank <= 0 || pt.rank > kMaxRank || pt.a == nullptr) continue;
    const half *a = static_cast<const half *>(pt.a);
    for (int f = static_cast<int>(threadIdx.x); f < w.rows[s] * pt.rank; f += static_cast<int>(blockDim.x)) {
      const int pos = w.first[s] + f / pt.rank, j = f % pt.rank;
      const int token = tokens[src[pos]];
      const float v = token >= 0 && token < vocab ? __half2float(a[static_cast<int64_t>(j) * vocab + token]) : 0.0f;
      u[static_cast<int64_t>(dst[pos]) * u_ld + pt.u_col + j] = v;
    }
  }
}

__device__ __forceinline__ void add_out(float2 *y, float a, float b, float w) {
  float2 old = *y;
  old.x += w * a;
  old.y += w * b;
  *y = old;
}

/*
 * A block takes items (unit (entry, group of ROWS rows: 8 or kExpandRows), tile of kExpandCols columns), the column
 * tile fastest; warp w takes the 32 columns 32 w .. of the tile, its quad-pair q the 8 columns 8 q .., for the tiles of
 * 8 rows that hold rows. The units come from the step table alone (an entry whose mix has no part here only finds no
 * part), so that the row list, the entry's head and, for FP16 y, the old values of y load together. The first kPrefetch
 * groups of 4 ranks of B (rank 64 in full) load before u is staged. For each part of the
 * entry that holds columns of the block (in part order) the block scales each row's u by a power of two s (its largest
 * |u| of the part to [2^14, 2^15)), splits u s into two FP16 halves hi + lo (lo = u s - hi) in shared memory, and each
 * warp adds hi b and lo b for every 4 ranks with mma.m8n8k4 (FP32 accumulators; b FP16 [n, ranks padded to 4]); then
 * it adds scale times the sum / s to the row's total. The total goes into y once. Every value depends only on its own
 * row: neither the grid nor ROWS changes the bits.
 */
template <int ROWS>
__global__ void __launch_bounds__(kExpandWarps * 32)
    lora_expand_kernel(const SeventyLoraPart *parts, int64_t parts_stride, const int2 *heads, int64_t heads_stride,
                       const int4 *steps, int n_steps, const int *dst, const float *u, int64_t u_ld, void *y,
                       int64_t y_ld, int y_fp32, const float *row_weight, int cols) {
  constexpr int kTiles = ROWS / 8;
  __shared__ __align__(16) half uhi[ROWS * kMaxRank];
  __shared__ __align__(16) half ulo[ROWS * kMaxRank];
  __shared__ float rscale[ROWS], rinv[ROWS];
  __shared__ int rows_s[ROWS];
  __shared__ int2 head_s;
  __shared__ Work w;
  load_work(w, steps, n_steps, nullptr, heads_stride, [](int rows, int2) { return (rows + ROWS - 1) / ROWS; });
  const int ctiles = (cols + kExpandCols - 1) / kExpandCols;
  const int total = w.start[kMaxSteps] * ctiles;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int quad = (lane >> 2) & 3;
  const int idx = (lane & 3) + ((lane >> 4) << 2);
  for (int item = static_cast<int>(blockIdx.x); item < total; item += static_cast<int>(gridDim.x)) {
    const int unit = item / ctiles;
    const int bcol0 = (item % ctiles) * kExpandCols;
    const int wcol0 = bcol0 + 32 * warp;
    const int col0 = wcol0 + 8 * quad;
    const int bcol = col0 + idx;
    const int s = entry_of(w, unit);
    const int pos0 = w.first[s] + (unit - w.start[s]) * ROWS;
    const int count = min(ROWS, w.first[s] + w.rows[s] - pos0);
    const int live = (count + 7) / 8;
    const SeventyLoraPart *pp = parts + static_cast<int64_t>(w.index[s]) * parts_stride;
    __syncthreads();
    if (tid < ROWS) rows_s[tid] = tid < count ? dst[pos0 + tid] : -1;
    if (tid == 0) head_s = heads[static_cast<int64_t>(w.index[s]) * heads_stride];
    __syncthreads();
    uint32_t yold[kTiles][4];
#pragma unroll
    for (int t = 0; t < kTiles; ++t)
#pragma unroll
      for (int j = 0; j < 8; j += 2) {
        const int r = 8 * t + acc_row(idx, j);
        yold[t][j / 2] = 0u;
        const int col = col0 + acc_col(idx, j);
        const int64_t at = static_cast<int64_t>(r < count ? rows_s[r] : 0) * (y_ld / 2) + col / 2;
        if (!y_fp32 && r < count && col < cols)
          yold[t][j / 2] = *reinterpret_cast<const uint32_t *>(static_cast<const half2 *>(y) + at);
      }
    const int n_parts = head_s.x;
    float total_v[kTiles][8];
#pragma unroll
    for (int t = 0; t < kTiles; ++t)
#pragma unroll
      for (int j = 0; j < 8; ++j) total_v[t][j] = 0.0f;
    unsigned covered = 0u;
    for (int p = 0; p < n_parts; ++p) {
      const SeventyLoraPart pt = pp[p];
      const int rank = pt.rank;
      if (bcol0 >= pt.y_col + pt.n || bcol0 + kExpandCols <= pt.y_col || rank <= 0 || rank > kMaxRank ||
          pt.b == nullptr)
        continue;
      const int ld = (rank + 3) & ~3;
      const half *b = static_cast<const half *>(pt.b);
      const int bc = bcol - pt.y_col;
      const bool b_live = bc >= 0 && bc < pt.n;
      uint2 bpre[kPrefetch];
#pragma unroll
      for (int q = 0; q < kPrefetch; ++q)
        bpre[q] = b_live && 4 * q < ld ? *reinterpret_cast<const uint2 *>(b + static_cast<int64_t>(bc) * ld + 4 * q)
                                       : make_uint2(0u, 0u);
      __syncthreads();
      for (int r = warp; r < count; r += kExpandWarps) {
        const float *ur = u + static_cast<int64_t>(rows_s[r]) * u_ld + pt.u_col;
        float m = 0.0f;
        for (int j = lane; j < rank; j += 32) m = fmaxf(m, fabsf(ur[j]));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (lane == 0) {
          const int ex = m > 0.0f && isfinite(m) ? max(ilogbf(m), -100) : 0;
          rscale[r] = ldexpf(1.0f, 14 - ex);
          rinv[r] = ldexpf(1.0f, ex - 14);
        }
      }
      __syncthreads();
      for (int f = tid; f < live * 8 * ld; f += kExpandWarps * 32) {
        const int r = f / ld, j = f % ld;
        float v = 0.0f;
        if (r < count && j < rank) v = u[static_cast<int64_t>(rows_s[r]) * u_ld + pt.u_col + j] * rscale[r];
        const half h = __float2half_rn(v);
        uhi[f] = h;
        ulo[f] = __float2half_rn(v - __half2float(h));
      }
      __syncthreads();
      if (wcol0 >= pt.y_col + pt.n || wcol0 + 32 <= pt.y_col) continue;
      float acc[kTiles][8];
#pragma unroll
      for (int t = 0; t < kTiles; ++t)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[t][j] = 0.0f;
#pragma unroll
      for (int q = 0; q < kPrefetch; ++q) {
        if (4 * q >= ld) break;
#pragma unroll
        for (int t = 0; t < kTiles; ++t) {
          if (t >= live) break;
          const int at = (8 * t + idx) * ld + 4 * q;
          const uint2 hv = *reinterpret_cast<const uint2 *>(uhi + at);
          const uint2 lv = *reinterpret_cast<const uint2 *>(ulo + at);
          mma_m8n8k4(acc[t], hv.x, hv.y, bpre[q].x, bpre[q].y);
          mma_m8n8k4(acc[t], lv.x, lv.y, bpre[q].x, bpre[q].y);
        }
      }
      for (int j0 = 4 * kPrefetch; j0 < ld; j0 += 4) {
        const uint2 bv = b_live ? *reinterpret_cast<const uint2 *>(b + static_cast<int64_t>(bc) * ld + j0)
                                : make_uint2(0u, 0u);
#pragma unroll
        for (int t = 0; t < kTiles; ++t) {
          if (t >= live) break;
          const int at = (8 * t + idx) * ld + j0;
          const uint2 hv = *reinterpret_cast<const uint2 *>(uhi + at);
          const uint2 lv = *reinterpret_cast<const uint2 *>(ulo + at);
          mma_m8n8k4(acc[t], hv.x, hv.y, bv.x, bv.y);
          mma_m8n8k4(acc[t], lv.x, lv.y, bv.x, bv.y);
        }
      }
#pragma unroll
      for (int t = 0; t < kTiles; ++t) {
        if (t >= live) break;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int c = col0 + acc_col(idx, j) - pt.y_col;
          if (c < 0 || c >= pt.n) continue;
          total_v[t][j] += pt.scale * (acc[t][j] * rinv[8 * t + acc_row(idx, j)]);
          covered |= 1u << (t * 8 + j);
        }
      }
    }
#pragma unroll
    for (int t = 0; t < kTiles; ++t) {
#pragma unroll
      for (int j = 0; j < 8; j += 2) {
        const int r = 8 * t + acc_row(idx, j);
        if (r >= count || !(covered & (1u << (t * 8 + j)))) continue;
        const int row = rows_s[r];
        const int col = col0 + acc_col(idx, j);
        const float wt = row_weight == nullptr ? 1.0f : row_weight[row];
        const int64_t at = static_cast<int64_t>(row) * (y_ld / 2) + col / 2;
        if (y_fp32) {
          add_out(static_cast<float2 *>(y) + at, total_v[t][j], total_v[t][j + 1], wt);
        } else {
          const float2 old = __half22float2(*reinterpret_cast<const half2 *>(&yold[t][j / 2]));
          static_cast<half2 *>(y)[at] = __floats2half2_rn(old.x + wt * total_v[t][j], old.y + wt * total_v[t][j + 1]);
        }
      }
    }
  }
}

}  // namespace
}  // namespace seventy

namespace {

/* The blocks of kernel that fit on the device at once (one wave), at most blocks when blocks > 0. */
template <typename K>
int lora_grid(K kernel, int threads, int blocks) {
  int dev = 0, sms = 0, per = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, kernel, threads, 0);
  const int wave = max(1, sms * max(per, 1));
  return blocks > 0 ? min(blocks, wave) : wave;
}

}  // namespace

SEVENTY_API int seventy_lora_shrink(const void *parts, int64_t parts_stride, const void *heads, int64_t heads_stride,
                                    const void *steps, int n_steps, const int *src, const int *dst, const void *x,
                                    int64_t x_ld, int k, void *u, int64_t u_ld, void *ws, int64_t ws_rows,
                                    int *tickets, int blocks, cudaStream_t stream) {
  using namespace seventy;
  if (parts == nullptr || heads == nullptr || steps == nullptr || src == nullptr || dst == nullptr || x == nullptr ||
      u == nullptr || n_steps < 0 || n_steps > kMaxSteps || k < 1 || x_ld < k || u_ld < 1 || blocks < 0 ||
      blocks > 65535 || (ws != nullptr && (ws_rows < 1 || tickets == nullptr)))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (n_steps == 0) return SEVENTY_OK;
  ShrinkJob job{};
  job.parts = static_cast<const SeventyLoraPart *>(parts);
  job.parts_stride = parts_stride;
  job.heads = static_cast<const int2 *>(heads);
  job.heads_stride = heads_stride;
  job.steps = static_cast<const int4 *>(steps);
  job.src = src;
  job.dst = dst;
  job.x = static_cast<const half *>(x);
  job.x_ld = x_ld;
  job.u = static_cast<float *>(u);
  job.u_ld = u_ld;
  job.ws = static_cast<float *>(ws);
  job.ws_rows = ws_rows;
  job.tickets = tickets;
  job.n_steps = n_steps;
  job.k = k;
  if (ws != nullptr) {
    lora_shrink_kernel<true>
        <<<lora_grid(lora_shrink_kernel<true>, kShrinkWarps * 32, blocks), kShrinkWarps * 32, 0, stream>>>(job);
  } else {
    lora_shrink_kernel<false>
        <<<lora_grid(lora_shrink_kernel<false>, kShrinkWarps * 32, blocks), kShrinkWarps * 32, 0, stream>>>(job);
  }
  return launch_status();
}

SEVENTY_API int seventy_lora_expand(const void *parts, int64_t parts_stride, const void *heads, int64_t heads_stride,
                                    const void *steps, int n_steps, const int *dst, const void *u, int64_t u_ld,
                                    void *y, int64_t y_ld, int y_fp32, const float *row_weight, int cols,
                                    int unit_rows, int blocks, cudaStream_t stream) {
  using namespace seventy;
  if (parts == nullptr || heads == nullptr || steps == nullptr || dst == nullptr || u == nullptr || y == nullptr ||
      n_steps < 0 || n_steps > kMaxSteps || u_ld < 1 || y_ld < 2 || (y_ld & 1) || cols < 0 || blocks < 0 ||
      blocks > 65535 || (unit_rows != 8 && unit_rows != kExpandRows))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (n_steps == 0 || cols == 0) return SEVENTY_OK;
  const auto *pt = static_cast<const SeventyLoraPart *>(parts);
  const auto *hd = static_cast<const int2 *>(heads);
  const auto *st = static_cast<const int4 *>(steps);
  const auto *uf = static_cast<const float *>(u);
  if (unit_rows == 8) {
    lora_expand_kernel<8><<<lora_grid(lora_expand_kernel<8>, kExpandWarps * 32, blocks), kExpandWarps * 32, 0,
                            stream>>>(pt, parts_stride, hd, heads_stride, st, n_steps, dst, uf, u_ld, y, y_ld, y_fp32,
                                      row_weight, cols);
  } else {
    lora_expand_kernel<kExpandRows><<<lora_grid(lora_expand_kernel<kExpandRows>, kExpandWarps * 32, blocks),
                                      kExpandWarps * 32, 0, stream>>>(pt, parts_stride, hd, heads_stride, st, n_steps,
                                                                      dst, uf, u_ld, y, y_ld, y_fp32, row_weight,
                                                                      cols);
  }
  return launch_status();
}

SEVENTY_API int seventy_lora_gather(const void *parts, int64_t parts_stride, const void *heads, int64_t heads_stride,
                                    const void *steps, int n_steps, const int *tokens, const int *src, const int *dst,
                                    int vocab, void *u, int64_t u_ld, int blocks, cudaStream_t stream) {
  using namespace seventy;
  if (parts == nullptr || heads == nullptr || steps == nullptr || tokens == nullptr || src == nullptr ||
      dst == nullptr || u == nullptr || n_steps < 0 || n_steps > kMaxSteps || vocab < 1 || u_ld < 1 || blocks < 0 ||
      blocks > 65535)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (n_steps == 0) return SEVENTY_OK;
  lora_gather_kernel<<<lora_grid(lora_gather_kernel, 256, blocks), 256, 0, stream>>>(
      static_cast<const SeventyLoraPart *>(parts), parts_stride, static_cast<const int2 *>(heads), heads_stride,
      static_cast<const int4 *>(steps), n_steps, tokens, src, dst, vocab, static_cast<float *>(u), u_ld);
  return launch_status();
}
