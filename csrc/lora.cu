#include "common.cuh"

/*
 * The products of LoRA adapters (seventy/lora.py) for rows that each use their own adapters, deterministic and
 * batch-invariant: no atomics, a fixed order for every sum, and every row computed on its own, so that the result of
 * a row does not depend on the other rows of the step or on their count.
 *
 * shrink: u[dst[t], u_col + j] = sum_k x[src[t], k] a[j, k] for the rows t of each item (one adapter part of one mix
 * of adapters, or of one routed expert: the caller's tables) with FP16 x, FP16 a [rank, k] and FP32 u. The sum over k
 * has one order: chunks of kChunk values, each of kShrinkWarps sub-chunks of kSub; in a sub-chunk the four quad-pairs
 * of a warp each take every fourth group of 4 values (Volta mma.m8n8k4, FP32 accumulators) and their sums add in
 * quad-pair order; the sub-chunk sums add in order into the chunk sum; the chunk sums add in chunk order from 0.0f.
 * Two launch forms give the same bits: one block per chunk with the chunk sums in a workspace and a reduce launch
 * (few rows: the chunks spread the read of a over the GPU), or one block per 8-row tile that adds the chunk sums as
 * it goes (many rows).
 * expand: y[dst[t], y_col_p + c] += rw[dst[t]] * sum_p scale_p sum_j u[dst[t], u_col_p + j] b_p[j, c] for the parts p
 * of each item in their order, FP16 b_p [rank_p, n_p], the sums in FP32, one rounding into FP16 y or one add into FP32
 * y (the routed experts' down products, rw the pair weights).
 * gather: u[dst[t], u_col + j] = a[j, tokens[src[t]]] (the embedding's first product, then expand).
 *
 * The item and part tables are device memory (written when an adapter loads or a new mix starts), so a CUDA graph
 * replays them without a new capture; an item without rows does nothing.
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
 * A chunk is kShrinkWarps sub-chunks: warp w takes sub-chunk kShrinkWarps c + w, the block adds the warp sums in warp
 * order. SPLIT: block (chunk, rank group of 8, item x row tile); thread e < 64 writes element e of the tile's chunk
 * sum to ws [chunk][ws_rows][u_ld]; the block that finishes last for its (item, row tile, rank group) (a ticket
 * counter: it only counts, the order of the sums stays fixed) adds the chunk sums in chunk order into u and sets the
 * counter back to 0. Not SPLIT: block (row tile, rank group, item); thread e adds the chunk sums of
 * element e in chunk order and writes u.
 */
template <bool SPLIT>
__global__ void __launch_bounds__(kShrinkWarps * 32)
    lora_shrink_kernel(const half *x, int64_t x_ld, int k, const SeventyLoraShrinkItem *items, const int *src,
                       const int *dst, float *u, int64_t u_ld, float *ws, int64_t ws_rows, int *tickets,
                       int tgroups) {
  __shared__ float part[kShrinkWarps][64];
  __shared__ int last;
  const int tg = SPLIT ? static_cast<int>(blockIdx.z) % tgroups : 0;
  const SeventyLoraShrinkItem it = items[SPLIT ? static_cast<int>(blockIdx.z) / tgroups : blockIdx.z];
  const int j0 = static_cast<int>(blockIdx.y) * 8;
  if (it.row_end <= it.row_begin || j0 >= it.rank || it.rank > kMaxRank || it.a == nullptr) return;
  const half *a = static_cast<const half *>(it.a);
  const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
  const int i = (lane & 3) + ((lane >> 4) << 2);
  const bool writer = ((lane >> 2) & 3) == 0;
  const int e = static_cast<int>(threadIdx.x);
  const int tiles = (it.row_end - it.row_begin + 7) / 8;
  const int chunks = (k + kChunk - 1) / kChunk;
  const int first_tile = SPLIT ? tg : static_cast<int>(blockIdx.x);
  const int tile_end = min(tiles, first_tile + 1);
  if (first_tile >= tiles) return;
  const int c_begin = SPLIT ? static_cast<int>(blockIdx.x) : 0;
  const int c_end = SPLIT ? c_begin + 1 : chunks;
  for (int tile = first_tile; tile < tile_end; ++tile) {
    const int pos0 = it.row_begin + 8 * tile;
    float running = 0.0f;
    for (int c = c_begin; c < c_end; ++c) {
      float sum[8];
      sub_sum(sum, x, x_ld, k, a, it.rank, j0, c * kShrinkWarps + warp, src, pos0, it.row_end);
      if (writer) {
#pragma unroll
        for (int j = 0; j < 8; ++j) part[warp][acc_row(i, j) * 8 + acc_col(i, j)] = sum[j];
      }
      __syncthreads();
      if (e < 64) {
        const float chunk = ((part[0][e] + part[1][e]) + part[2][e]) + part[3][e];
        if constexpr (SPLIT) {
          const int pos = pos0 + e / 8, col = j0 + e % 8;
          if (pos < it.row_end && col < it.rank)
            ws[(static_cast<int64_t>(c) * ws_rows + dst[pos]) * u_ld + it.u_col + col] = chunk;
        } else {
          running += chunk;
        }
      }
      __syncthreads();
    }
    if constexpr (!SPLIT) {
      const int pos = pos0 + e / 8, col = j0 + e % 8;
      if (e < 64 && pos < it.row_end && col < it.rank)
        u[static_cast<int64_t>(dst[pos]) * u_ld + it.u_col + col] = running;
    }
  }
  if constexpr (SPLIT) {
    int *ticket = tickets + static_cast<int64_t>(blockIdx.z) * (kMaxRank / 8) + blockIdx.y;
    __threadfence();
    __syncthreads();
    if (e == 0) last = atomicAdd(ticket, 1) == chunks - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int f = e; f < 64; f += kShrinkWarps * 32) {
      const int pos = it.row_begin + 8 * tg + f / 8, col = j0 + f % 8;
      if (pos >= it.row_end || col >= it.rank) continue;
      const int64_t at = static_cast<int64_t>(dst[pos]) * u_ld + it.u_col + col;
      float total = 0.0f;
      for (int c = 0; c < chunks; ++c) total += __ldcg(ws + static_cast<int64_t>(c) * ws_rows * u_ld + at);
      u[at] = total;
    }
    if (e == 0) *ticket = 0;
  }
}

/* The embedding's first product: u[dst, u_col + j] = a[j, token] (block per item). */
__global__ void lora_gather_kernel(const SeventyLoraShrinkItem *items, int vocab, const int *tokens, const int *src,
                                   const int *dst, float *u, int64_t u_ld) {
  const SeventyLoraShrinkItem it = items[blockIdx.x];
  const int rows = it.row_end - it.row_begin;
  if (rows <= 0 || it.rank <= 0 || it.rank > kMaxRank || it.a == nullptr) return;
  const half *a = static_cast<const half *>(it.a);
  for (int e = static_cast<int>(threadIdx.x); e < rows * it.rank; e += static_cast<int>(blockDim.x)) {
    const int pos = it.row_begin + e / it.rank, j = e % it.rank;
    const int token = tokens[src[pos]];
    const float v = token >= 0 && token < vocab ? __half2float(a[static_cast<int64_t>(j) * vocab + token]) : 0.0f;
    u[static_cast<int64_t>(dst[pos]) * u_ld + it.u_col + j] = v;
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
 * Block (kExpandCols columns, item, group of kExpandRows rows); warp w takes the 32 columns 32 w .. of the block, its
 * quad-pair q the 8 columns 8 q .., for the tiles of 8 rows that hold rows. For each part that holds columns of the
 * block (in part order) the block scales each row's u by a power of two s (its largest |u| of the part to
 * [2^14, 2^15)), splits u s into two FP16 halves hi + lo (lo = u s - hi) in shared memory, and each warp adds hi b and
 * lo b for every 4 ranks with mma.m8n8k4 (FP32 accumulators; b FP16 [n, ranks padded to 4]); then it adds scale times
 * the sum / s to the row's total. The total goes into y once. Every value depends only on its own row: the grid does
 * not change the bits.
 */
template <typename Y>
__global__ void __launch_bounds__(kExpandWarps * 32)
    lora_expand_kernel(Y *y, int64_t y_ld2, const float *u, int64_t u_ld, const SeventyLoraExpandPart *parts,
                       const SeventyLoraExpandItem *items, const int *dst, const float *row_weight) {
  constexpr int kTiles = kExpandRows / 8;
  __shared__ __align__(16) half uhi[kExpandRows * kMaxRank];
  __shared__ __align__(16) half ulo[kExpandRows * kMaxRank];
  __shared__ float rscale[kExpandRows], rinv[kExpandRows];
  __shared__ int rows_s[kExpandRows];
  const SeventyLoraExpandItem it = items[blockIdx.y];
  if (it.row_end <= it.row_begin || it.part_end <= it.part_begin) return;
  const int pos0 = it.row_begin + static_cast<int>(blockIdx.z) * kExpandRows;
  if (pos0 >= it.row_end) return;
  const int count = min(kExpandRows, it.row_end - pos0);
  const int live = (count + 7) / 8;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int quad = (lane >> 2) & 3;
  const int idx = (lane & 3) + ((lane >> 4) << 2);
  const int bcol0 = static_cast<int>(blockIdx.x) * kExpandCols;
  const int wcol0 = bcol0 + 32 * warp;
  const int col0 = wcol0 + 8 * quad;
  const int bcol = col0 + idx;
  if (tid < kExpandRows) rows_s[tid] = tid < count ? dst[pos0 + tid] : -1;
  float total[kTiles][8];
#pragma unroll
  for (int t = 0; t < kTiles; ++t)
#pragma unroll
    for (int j = 0; j < 8; ++j) total[t][j] = 0.0f;
  unsigned covered = 0u;
  for (int p = it.part_begin; p < it.part_end; ++p) {
    const SeventyLoraExpandPart pt = parts[p];
    const int rank = pt.rank;
    if (bcol0 >= pt.y_col + pt.n || bcol0 + kExpandCols <= pt.y_col || rank <= 0 || rank > kMaxRank ||
        pt.b == nullptr)
      continue;
    const int ld = (rank + 3) & ~3;
    __syncthreads();
    for (int r = warp; r < count; r += kExpandWarps) {
      const float *ur = u + static_cast<int64_t>(rows_s[r]) * u_ld + pt.u_col;
      float m = 0.0f;
      for (int j = lane; j < rank; j += 32) m = fmaxf(m, fabsf(ur[j]));
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
      if (lane == 0) {
        const int e = m > 0.0f && isfinite(m) ? max(ilogbf(m), -100) : 0;
        rscale[r] = ldexpf(1.0f, 14 - e);
        rinv[r] = ldexpf(1.0f, e - 14);
      }
    }
    __syncthreads();
    for (int e = tid; e < live * 8 * ld; e += kExpandWarps * 32) {
      const int r = e / ld, j = e % ld;
      float v = 0.0f;
      if (r < count && j < rank) v = u[static_cast<int64_t>(rows_s[r]) * u_ld + pt.u_col + j] * rscale[r];
      const half h = __float2half_rn(v);
      uhi[e] = h;
      ulo[e] = __float2half_rn(v - __half2float(h));
    }
    __syncthreads();
    if (wcol0 >= pt.y_col + pt.n || wcol0 + 32 <= pt.y_col) continue;
    const half *b = static_cast<const half *>(pt.b);
    const int bc = bcol - pt.y_col;
    const bool b_live = bc >= 0 && bc < pt.n;
    float acc[kTiles][8];
#pragma unroll
    for (int t = 0; t < kTiles; ++t)
#pragma unroll
      for (int j = 0; j < 8; ++j) acc[t][j] = 0.0f;
    for (int j0 = 0; j0 < ld; j0 += 4) {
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
        total[t][j] += pt.scale * (acc[t][j] * rinv[8 * t + acc_row(idx, j)]);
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
      add_out(y + static_cast<int64_t>(row) * y_ld2 + col / 2, total[t][j], total[t][j + 1],
              row_weight == nullptr ? 1.0f : row_weight[row]);
    }
  }
}

}  // namespace
}  // namespace seventy

SEVENTY_API int seventy_lora_shrink(const void *x, int64_t x_ld, int k, const void *items, int n_items,
                                    const int *src, const int *dst, int max_rows, int max_rank, void *u, int64_t u_ld,
                                    void *ws, int64_t ws_rows, int *tickets, cudaStream_t stream) {
  using namespace seventy;
  if (x == nullptr || items == nullptr || src == nullptr || dst == nullptr || u == nullptr || k <= 0 || k % 4 ||
      x_ld < k || x_ld % 4 || n_items < 0 || n_items > 65535 || max_rows < 0 || max_rank < 1 || max_rank > kMaxRank ||
      u_ld < max_rank || (ws != nullptr && (ws_rows < 1 || tickets == nullptr)))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (!aligned(x, 8)) return SEVENTY_ERR_MISALIGNED;
  if (n_items == 0 || max_rows == 0) return SEVENTY_OK;
  const auto *t = static_cast<const SeventyLoraShrinkItem *>(items);
  const unsigned groups = static_cast<unsigned>((max_rank + 7) / 8);
  const int chunks = (k + kChunk - 1) / kChunk;
  const half *xh = static_cast<const half *>(x);
  float *uf = static_cast<float *>(u);
  const int tgroups = (max_rows + 7) / 8;
  if (ws != nullptr) {
    if (static_cast<int64_t>(n_items) * tgroups > 65535) return SEVENTY_ERR_INVALID_ARGUMENT;
    lora_shrink_kernel<true><<<dim3(chunks, groups, n_items * tgroups), kShrinkWarps * 32, 0, stream>>>(
        xh, x_ld, k, t, src, dst, uf, u_ld, static_cast<float *>(ws), ws_rows, tickets, tgroups);
  } else {
    lora_shrink_kernel<false><<<dim3(tgroups, groups, n_items), kShrinkWarps * 32, 0, stream>>>(
        xh, x_ld, k, t, src, dst, uf, u_ld, nullptr, 0, nullptr, 1);
  }
  return launch_status();
}

SEVENTY_API int seventy_lora_expand(void *y, int64_t y_ld, int y_fp32, const void *u, int64_t u_ld,
                                    const void *parts, const void *items, int n_items, int n_cols, int max_rows,
                                    const int *dst, const float *row_weight, cudaStream_t stream) {
  using namespace seventy;
  if (y == nullptr || u == nullptr || parts == nullptr || items == nullptr || dst == nullptr || n_items < 0 ||
      n_items > 65535 || n_cols < 0 || n_cols % 2 || y_ld % 2 || y_ld < n_cols || u_ld < 1 || max_rows < 0)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (!aligned(y, y_fp32 ? 8 : 4)) return SEVENTY_ERR_MISALIGNED;
  if (n_items == 0 || n_cols == 0 || max_rows == 0) return SEVENTY_OK;
  const int tiles = min((max_rows + kExpandRows - 1) / kExpandRows, 65535);
  const dim3 grid((n_cols + kExpandCols - 1) / kExpandCols, n_items, tiles);
  const auto *p = static_cast<const SeventyLoraExpandPart *>(parts);
  const auto *it = static_cast<const SeventyLoraExpandItem *>(items);
  const float *uf = static_cast<const float *>(u);
  if (y_fp32)
    lora_expand_kernel<float2><<<grid, kExpandWarps * 32, 0, stream>>>(static_cast<float2 *>(y), y_ld / 2, uf, u_ld, p,
                                                                       it, dst, row_weight);
  else
    lora_expand_kernel<half2><<<grid, kExpandWarps * 32, 0, stream>>>(static_cast<half2 *>(y), y_ld / 2, uf, u_ld, p,
                                                                      it, dst, row_weight);
  return launch_status();
}

SEVENTY_API int seventy_lora_gather(const void *items, int n_items, int vocab, const int *tokens, const int *src,
                                    const int *dst, void *u, int64_t u_ld, cudaStream_t stream) {
  using namespace seventy;
  if (items == nullptr || tokens == nullptr || src == nullptr || dst == nullptr || u == nullptr || n_items < 0 ||
      vocab < 1 || u_ld < 1)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (n_items == 0) return SEVENTY_OK;
  lora_gather_kernel<<<n_items, 256, 0, stream>>>(static_cast<const SeventyLoraShrinkItem *>(items), vocab, tokens,
                                                  src, dst, static_cast<float *>(u), u_ld);
  return launch_status();
}
