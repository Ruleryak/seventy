#include "common.cuh"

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

constexpr int kSub = 256;
constexpr int kShrinkWarps = 4;
constexpr int kChunk = kSub * kShrinkWarps;
constexpr int kMaxRank = 256;
constexpr int kExpandWarps = 4;
constexpr int kExpandCols = 32 * kExpandWarps;
constexpr int kExpandRows = 32;
constexpr int kPrefetch = 8;

__device__ __forceinline__ uint2 load4(const half *p, bool live) {
  return live ? *reinterpret_cast<const uint2 *>(p) : make_uint2(0u, 0u);
}

/*
 * One warp's 8 x 8 sum of sub-chunk s (k values kSub s .. kSub s + kSub - 1): rows pos0 .. pos0 + 7 of the item's
 * row list (src rows of x), ranks j0 .. j0 + 7. Lane layout of mma.m8n8k4 (csrc/nvfp4_gemm.cu): quad-pair q takes the
 * values 16 t + 4 q of the sub-chunk; out[j] of every lane is the sum of its accumulator over the four quad-pairs, in
 * quad-pair order.
 */
__device__ __forceinline__ void sub_sum(float (&out)[8], const half *x, int64_t x_ld, int k, const half *a, int rank,
                                        int j0, int sub, const int *src, int pos0, int pos_end) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int quad = (lane >> 2) & 3;
  const int idx = (lane & 3) + ((lane >> 4) << 2);
  const int pos = pos0 + idx;
  const bool row_live = pos < pos_end;
  const half *xr = x + (row_live ? static_cast<int64_t>(src[pos]) * x_ld : 0);
  const bool rank_live = j0 + idx < rank;
  const half *ar = a + (rank_live ? static_cast<int64_t>(j0 + idx) * k : 0);
  float acc[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) acc[j] = 0.0f;
  const int base = sub * kSub + 4 * quad;
  uint2 xv[16], av[16];
#pragma unroll
  for (int t = 0; t < 16; ++t) {
    const int kk = base + 16 * t;
    xv[t] = load4(xr + kk, row_live && kk < k);
    av[t] = load4(ar + kk, rank_live && kk < k);
  }
#pragma unroll
  for (int t = 0; t < 16; ++t) mma_m8n8k4(acc, xv[t].x, xv[t].y, av[t].x, av[t].y);
  const int home = (lane & 3) + (lane & 16);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float q0 = __shfl_sync(0xffffffffu, acc[j], home);
    const float q1 = __shfl_sync(0xffffffffu, acc[j], home + 4);
    const float q2 = __shfl_sync(0xffffffffu, acc[j], home + 8);
    const float q3 = __shfl_sync(0xffffffffu, acc[j], home + 12);
    out[j] = ((q0 + q1) + q2) + q3;
  }
}

/*
 * The row and rank of accumulator j of a lane of quad-pair 0 (csrc/nvfp4_gemm.cu): row (i & 1) + 2 ((j >> 1) & 1)
 * + 4 (i >> 2), column (j & 1) + 2 ((i >> 1) & 1) + 4 (j >> 2).
 */
__device__ __forceinline__ int acc_row(int i, int j) { return (i & 1) + 2 * ((j >> 1) & 1) + 4 * (i >> 2); }
__device__ __forceinline__ int acc_col(int i, int j) { return (j & 1) + 2 * ((i >> 1) & 1) + 4 * (j >> 2); }

/*
 * The work of a launch: the live entries of the step table (at most kMaxSteps), each with its rows and its units.
 * Every block computes the same exclusive prefix of the units per entry (one value per thread, then a scan over the
 * two warps) and then takes the units blockIdx + i gridDim in order. per_entry gives the units of an entry from its
 * row count and its header (parts, rank groups).
 */
constexpr int kMaxSteps = 64;
constexpr int kMaxTiles = 8;
constexpr int kMaxGroups = 256;

struct Work {
  int first[kMaxSteps];
  int rows[kMaxSteps];
  int index[kMaxSteps];
  int2 head[kMaxSteps];
  int start[kMaxSteps + 1];
};

template <typename F>
__device__ __forceinline__ void load_work(Work &w, const int4 *steps, int n_steps, const int2 *heads,
                                          int64_t heads_stride, F per_entry) {
  const int t = static_cast<int>(threadIdx.x);
  int units = 0;
  if (t < kMaxSteps) {
    int4 e = make_int4(0, 0, 0, 0);
    if (t < n_steps) e = steps[t];
    const int rows = e.z > e.y ? e.z - e.y : 0;
    const int2 h = rows > 0 ? heads[static_cast<int64_t>(e.x) * heads_stride] : make_int2(0, 0);
    units = rows > 0 && h.x > 0 ? per_entry(rows, h) : 0;
    w.first[t] = e.y;
    w.rows[t] = rows;
    w.index[t] = e.x;
    w.head[t] = h;
  }
  const int lane = t & 31;
  int sum = units;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, sum, o);
    if (lane >= o) sum += v;
  }
  if (t < kMaxSteps) w.start[t + 1] = sum;
  __syncthreads();
  if (t >= 32 && t < kMaxSteps) w.start[t + 1] += w.start[32];
  if (t == 0) w.start[0] = 0;
  __syncthreads();
}

/* The entry of unit u: the last entry whose first unit is at most u (entries without units are skipped). */
__device__ __forceinline__ int entry_of(const Work &w, int u) {
  int lo = 0, hi = kMaxSteps - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (w.start[mid] <= u) lo = mid; else hi = mid - 1;
  }
  return lo;
}

/*
 * A chunk is kShrinkWarps sub-chunks: warp w takes sub-chunk kShrinkWarps c + w, the block adds the warp sums in warp
 * order. Units: (entry, row tile of 8, rank group of 8 over the entry's parts in order). SPLIT: a block takes (unit,
 * chunk) items, the chunk fastest; thread e < 64 writes element e of the tile's chunk sum to ws [chunk][ws_rows][u_ld];
 * the block that finishes last for its unit (a ticket counter: it only counts, the order of the sums stays fixed) adds
 * the chunk sums in chunk order into u and sets the counter back to 0. Not SPLIT: a block takes units; thread e adds
 * the chunk sums of element e in chunk order and writes u.
 */
template <bool SPLIT>
__global__ void __launch_bounds__(kShrinkWarps * 32)
    lora_shrink_kernel(const SeventyLoraPart *parts, int64_t parts_stride, const int2 *heads, int64_t heads_stride,
                       const int4 *steps, int n_steps, const int *src, const int *dst, const half *x, int64_t x_ld,
                       int k, float *u, int64_t u_ld, float *ws, int64_t ws_rows, int *tickets) {
  __shared__ float part[kShrinkWarps][64];
  __shared__ int last;
  __shared__ Work w;
  load_work(w, steps, n_steps, heads, heads_stride,
            [](int rows, int2 h) { return ((rows + 7) / 8) * h.y; });
  const int chunks = (k + kChunk - 1) / kChunk;
  const int per = SPLIT ? chunks : 1;
  const int total = w.start[kMaxSteps] * per;
  const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
  const int i = (lane & 3) + ((lane >> 4) << 2);
  const bool writer = ((lane >> 2) & 3) == 0;
  const int e = static_cast<int>(threadIdx.x);
  for (int item = static_cast<int>(blockIdx.x); item < total; item += static_cast<int>(gridDim.x)) {
    const int unit = item / per;
    const int c_begin = SPLIT ? item % per : 0;
    const int c_end = SPLIT ? c_begin + 1 : chunks;
    const int s = entry_of(w, unit);
    const int r = unit - w.start[s];
    const int groups = w.head[s].y;
    const int tile = r / groups;
    int g = r % groups;
    const SeventyLoraPart *pp = parts + static_cast<int64_t>(w.index[s]) * parts_stride;
    int p = 0;
    for (; p < w.head[s].x; ++p) {
      const int pg = (pp[p].rank + 7) / 8;
      if (g < pg) break;
      g -= pg;
    }
    if (p >= w.head[s].x) continue;
    const SeventyLoraPart pt = pp[p];
    if (pt.rank <= 0 || pt.rank > kMaxRank || pt.a == nullptr) continue;
    const half *a = static_cast<const half *>(pt.a);
    const int j0 = 8 * g;
    const int row_end = w.first[s] + w.rows[s];
    const int pos0 = w.first[s] + 8 * tile;
    float running = 0.0f;
    for (int c = c_begin; c < c_end; ++c) {
      float sum[8];
      sub_sum(sum, x, x_ld, k, a, pt.rank, j0, c * kShrinkWarps + warp, src, pos0, row_end);
      if (writer) {
#pragma unroll
        for (int j = 0; j < 8; ++j) part[warp][acc_row(i, j) * 8 + acc_col(i, j)] = sum[j];
      }
      __syncthreads();
      if (e < 64) {
        const float chunk = ((part[0][e] + part[1][e]) + part[2][e]) + part[3][e];
        if constexpr (SPLIT) {
          const int pos = pos0 + e / 8, col = j0 + e % 8;
          if (pos < row_end && col < pt.rank)
            ws[(static_cast<int64_t>(c) * ws_rows + dst[pos]) * u_ld + pt.u_col + col] = chunk;
        } else {
          running += chunk;
        }
      }
      __syncthreads();
    }
    if constexpr (!SPLIT) {
      const int pos = pos0 + e / 8, col = j0 + e % 8;
      if (e < 64 && pos < row_end && col < pt.rank)
        u[static_cast<int64_t>(dst[pos]) * u_ld + pt.u_col + col] = running;
    } else {
      int *ticket = tickets + (static_cast<int64_t>(s) * kMaxTiles + tile) * kMaxGroups + (r % groups);
      __threadfence();
      __syncthreads();
      if (e == 0) last = atomicAdd(ticket, 1) == chunks - 1;
      __syncthreads();
      if (last) {
        __threadfence();
        for (int f = e; f < 64; f += kShrinkWarps * 32) {
          const int pos = pos0 + f / 8, col = j0 + f % 8;
          if (pos >= row_end || col >= pt.rank) continue;
          const int64_t at = static_cast<int64_t>(dst[pos]) * u_ld + pt.u_col + col;
          float acc = 0.0f;
          for (int cc = 0; cc < chunks; ++cc) acc += __ldcg(ws + static_cast<int64_t>(cc) * ws_rows * u_ld + at);
          u[at] = acc;
        }
        if (e == 0) *ticket = 0;
      }
      __syncthreads();
    }
  }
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

__device__ __forceinline__ void add_out(half2 *y, float a, float b, float w) {
  const float2 old = __half22float2(*y);
  *y = __floats2half2_rn(old.x + w * a, old.y + w * b);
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
 * 8 rows that hold rows. The first kPrefetch groups of 4 ranks of B load before u is staged. For each part of the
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
  __shared__ Work w;
  load_work(w, steps, n_steps, heads, heads_stride,
            [](int rows, int2) { return (rows + ROWS - 1) / ROWS; });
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
    float total_v[kTiles][8];
#pragma unroll
    for (int t = 0; t < kTiles; ++t)
#pragma unroll
      for (int j = 0; j < 8; ++j) total_v[t][j] = 0.0f;
    unsigned covered = 0u;
    for (int p = 0; p < w.head[s].x; ++p) {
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
        if (y_fp32)
          add_out(static_cast<float2 *>(y) + at, total_v[t][j], total_v[t][j + 1], wt);
        else
          add_out(static_cast<half2 *>(y) + at, total_v[t][j], total_v[t][j + 1], wt);
      }
    }
  }
}

}  // namespace
}  // namespace seventy

namespace {

/* blocks > 0, or (0) the blocks of kernel that fit on the device at once (one wave). */
template <typename K>
int lora_grid(K kernel, int threads, int blocks) {
  if (blocks > 0) return blocks;
  int dev = 0, sms = 0, per = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, kernel, threads, 0);
  return max(1, sms * max(per, 1));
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
  const auto *pt = static_cast<const SeventyLoraPart *>(parts);
  const auto *hd = static_cast<const int2 *>(heads);
  const auto *st = static_cast<const int4 *>(steps);
  const auto *xh = static_cast<const half *>(x);
  float *uf = static_cast<float *>(u);
  if (ws != nullptr) {
    lora_shrink_kernel<true><<<lora_grid(lora_shrink_kernel<true>, kShrinkWarps * 32, blocks), kShrinkWarps * 32, 0,
                                stream>>>(pt, parts_stride, hd, heads_stride, st, n_steps, src, dst, xh, x_ld, k, uf,
                                          u_ld, static_cast<float *>(ws), ws_rows, tickets);
  } else {
    lora_shrink_kernel<false><<<lora_grid(lora_shrink_kernel<false>, kShrinkWarps * 32, blocks), kShrinkWarps * 32,
                                 0, stream>>>(pt, parts_stride, hd, heads_stride, st, n_steps, src, dst, xh, x_ld, k,
                                              uf, u_ld, nullptr, 0, nullptr);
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
