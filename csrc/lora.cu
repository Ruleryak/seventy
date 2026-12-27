#include "common.cuh"

/*
 * The products of LoRA adapters (seventy/lora.py) for rows that each use their own adapters, deterministic and
 * batch-invariant: no atomics, a fixed order for every sum, and every row computed on its own, so that the result of
 * a row does not depend on the other rows of the step or on their count.
 *
 * shrink: u[dst[t], u_col + j] = sum_k x[src[t], k] a[j, k] for the rows t of each item (one adapter part of one mix
 * of adapters, or of one routed expert: the caller's tables) with FP16 x, FP16 a [rank, k] and FP32 u. The sum over k
 * goes in chunks of kChunk values: the four quad-pairs of a warp each take every fourth group of 4 values of a chunk
 * (Volta mma.m8n8k4, FP32 accumulators), their four sums add in quad-pair order, and the chunk sums add in chunk
 * order from 0.0f. Two launch forms give the same bits: one block per chunk with the chunk sums in a workspace and a
 * reduce launch (few rows: the chunks spread the read of a over the GPU), or one block per 32 rows that adds the
 * chunk sums as it goes (many rows).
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

constexpr int kChunk = 256;
constexpr int kShrinkWarps = 4;
constexpr int kMaxRank = 256;
constexpr int kExpandThreads = 128;
constexpr int kExpandRows = 8;

__device__ __forceinline__ uint2 load4(const half *p, bool live) {
  return live ? *reinterpret_cast<const uint2 *>(p) : make_uint2(0u, 0u);
}

/*
 * One warp's 8 x 8 sum of chunk c: rows pos0 .. pos0 + 7 of the item's row list (src rows of x), ranks j0 .. j0 + 7.
 * Lane layout of mma.m8n8k4 (csrc/nvfp4_gemm.cu): quad-pair q = (lane >> 2) & 3 takes the values 16 s + 4 q of the
 * chunk; out[j] of every lane is the sum of its accumulator over the four quad-pairs, in quad-pair order.
 */
__device__ __forceinline__ void chunk_sum(float (&out)[8], const half *x, int64_t x_ld, int k, const half *a,
                                          int rank, int j0, int c, const int *src, int pos0, int pos_end) {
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
  const int base = c * kChunk + 4 * quad;
  uint2 xv[16], av[16];
#pragma unroll
  for (int s = 0; s < 16; ++s) {
    const int kk = base + 16 * s;
    xv[s] = load4(xr + kk, row_live && kk < k);
    av[s] = load4(ar + kk, rank_live && kk < k);
  }
#pragma unroll
  for (int s = 0; s < 16; ++s) mma_m8n8k4(acc, xv[s].x, xv[s].y, av[s].x, av[s].y);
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
 * SPLIT: block (chunk, rank group of 8, item); its warps take the item's row tiles of 8 in turn and write the chunk
 * sums to ws [chunk][ws_rows][u_ld]. Not SPLIT: block (32-row group, rank group, item); each warp adds the chunk
 * sums of its row tile in chunk order and writes u.
 */
template <bool SPLIT>
__global__ void __launch_bounds__(kShrinkWarps * 32)
    lora_shrink_kernel(const half *x, int64_t x_ld, int k, const SeventyLoraShrinkItem *items, const int *src,
                       const int *dst, float *out, int64_t u_ld, int64_t ws_rows) {
  const SeventyLoraShrinkItem it = items[blockIdx.z];
  const int j0 = static_cast<int>(blockIdx.y) * 8;
  if (it.row_end <= it.row_begin || j0 >= it.rank || it.rank > kMaxRank || it.a == nullptr) return;
  const half *a = static_cast<const half *>(it.a);
  const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
  const int i = (lane & 3) + ((lane >> 4) << 2);
  const bool writer = ((lane >> 2) & 3) == 0;
  const int chunks = (k + kChunk - 1) / kChunk;
  const int tiles = (it.row_end - it.row_begin + 7) / 8;
  const int first_tile = SPLIT ? warp : static_cast<int>(blockIdx.x) * kShrinkWarps + warp;
  const int tile_step = SPLIT ? kShrinkWarps : tiles;
  for (int tile = first_tile; tile < tiles; tile += tile_step) {
    const int pos0 = it.row_begin + 8 * tile;
    float sum[8];
    if constexpr (SPLIT) {
      chunk_sum(sum, x, x_ld, k, a, it.rank, j0, static_cast<int>(blockIdx.x), src, pos0, it.row_end);
    } else {
      float part[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) sum[j] = 0.0f;
      for (int c = 0; c < chunks; ++c) {
        chunk_sum(part, x, x_ld, k, a, it.rank, j0, c, src, pos0, it.row_end);
#pragma unroll
        for (int j = 0; j < 8; ++j) sum[j] += part[j];
      }
    }
    if (writer) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int pos = pos0 + acc_row(i, j), col = j0 + acc_col(i, j);
        if (pos >= it.row_end || col >= it.rank) continue;
        const int64_t at = static_cast<int64_t>(dst[pos]) * u_ld + it.u_col + col;
        out[SPLIT ? static_cast<int64_t>(blockIdx.x) * ws_rows * u_ld + at : at] = sum[j];
      }
    }
  }
}

/* u = the chunk sums of ws added in chunk order from 0.0f (the shrink's SPLIT form): block per item. */
__global__ void lora_reduce_kernel(const SeventyLoraShrinkItem *items, const int *dst, const float *ws, float *u,
                                   int64_t u_ld, int64_t ws_rows, int chunks) {
  const SeventyLoraShrinkItem it = items[blockIdx.x];
  const int rows = it.row_end - it.row_begin;
  if (rows <= 0 || it.rank <= 0 || it.rank > kMaxRank) return;
  for (int e = static_cast<int>(threadIdx.x); e < rows * it.rank; e += static_cast<int>(blockDim.x)) {
    const int64_t at = static_cast<int64_t>(dst[it.row_begin + e / it.rank]) * u_ld + it.u_col + e % it.rank;
    float s = 0.0f;
    for (int c = 0; c < chunks; ++c) s += ws[static_cast<int64_t>(c) * ws_rows * u_ld + at];
    u[at] = s;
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

__device__ __forceinline__ void add_out(half2 *y, float2 v, float w) {
  const float2 old = __half22float2(*y);
  *y = __floats2half2_rn(old.x + w * v.x, old.y + w * v.y);
}

__device__ __forceinline__ void add_out(float2 *y, float2 v, float w) {
  float2 old = *y;
  old.x += w * v.x;
  old.y += w * v.y;
  *y = old;
}

/*
 * Block (column tile of 2 * kExpandThreads columns, item); a thread takes two columns for all rows of the item,
 * kExpandRows at a time. For each part that holds its columns (in part order) it sums u times b over the ranks in
 * rank order, then adds scale times that sum to the row's total; the total goes into y once.
 */
template <typename Y>
__global__ void __launch_bounds__(kExpandThreads)
    lora_expand_kernel(Y *y, int64_t y_ld2, const float *u, int64_t u_ld, const SeventyLoraExpandPart *parts,
                       const SeventyLoraExpandItem *items, const int *dst, const float *row_weight) {
  const SeventyLoraExpandItem it = items[blockIdx.y];
  if (it.row_end <= it.row_begin || it.part_end <= it.part_begin) return;
  const int c2 = static_cast<int>(blockIdx.x) * kExpandThreads + static_cast<int>(threadIdx.x);
  for (int pos0 = it.row_begin; pos0 < it.row_end; pos0 += kExpandRows) {
    const int count = min(kExpandRows, it.row_end - pos0);
    float2 total[kExpandRows];
#pragma unroll
    for (int r = 0; r < kExpandRows; ++r) total[r] = make_float2(0.0f, 0.0f);
    bool any = false;
    for (int p = it.part_begin; p < it.part_end; ++p) {
      const SeventyLoraExpandPart pt = parts[p];
      const int local2 = c2 - pt.y_col / 2;
      if (local2 < 0 || local2 >= pt.n / 2 || pt.rank <= 0 || pt.rank > kMaxRank || pt.b == nullptr) continue;
      any = true;
      const half2 *b = static_cast<const half2 *>(pt.b) + local2;
      float2 acc[kExpandRows];
#pragma unroll
      for (int r = 0; r < kExpandRows; ++r) acc[r] = make_float2(0.0f, 0.0f);
      for (int j = 0; j < pt.rank; ++j) {
        const float2 w = __half22float2(b[static_cast<int64_t>(j) * (pt.n / 2)]);
#pragma unroll
        for (int r = 0; r < kExpandRows; ++r) {
          if (r >= count) break;
          const float uv = __ldg(u + static_cast<int64_t>(dst[pos0 + r]) * u_ld + pt.u_col + j);
          acc[r].x = fmaf(uv, w.x, acc[r].x);
          acc[r].y = fmaf(uv, w.y, acc[r].y);
        }
      }
#pragma unroll
      for (int r = 0; r < kExpandRows; ++r) {
        total[r].x += pt.scale * acc[r].x;
        total[r].y += pt.scale * acc[r].y;
      }
    }
    if (!any) return;
#pragma unroll
    for (int r = 0; r < kExpandRows; ++r) {
      if (r >= count) break;
      const int row = dst[pos0 + r];
      add_out(y + static_cast<int64_t>(row) * y_ld2 + c2, total[r], row_weight == nullptr ? 1.0f : row_weight[row]);
    }
  }
}

}  // namespace
}  // namespace seventy

SEVENTY_API int seventy_lora_shrink(const void *x, int64_t x_ld, int k, const void *items, int n_items,
                                    const int *src, const int *dst, int max_rows, int max_rank, void *u, int64_t u_ld,
                                    void *ws, int64_t ws_rows, cudaStream_t stream) {
  using namespace seventy;
  if (x == nullptr || items == nullptr || src == nullptr || dst == nullptr || u == nullptr || k <= 0 || k % 4 ||
      x_ld < k || x_ld % 4 || n_items < 0 || n_items > 65535 || max_rows < 0 || max_rank < 1 || max_rank > kMaxRank ||
      u_ld < max_rank || (ws != nullptr && ws_rows < 1))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (!aligned(x, 8)) return SEVENTY_ERR_MISALIGNED;
  if (n_items == 0 || max_rows == 0) return SEVENTY_OK;
  const auto *t = static_cast<const SeventyLoraShrinkItem *>(items);
  const unsigned groups = static_cast<unsigned>((max_rank + 7) / 8);
  const int chunks = (k + kChunk - 1) / kChunk;
  if (ws != nullptr) {
    float *w = static_cast<float *>(ws);
    lora_shrink_kernel<true><<<dim3(chunks, groups, n_items), kShrinkWarps * 32, 0, stream>>>(
        static_cast<const half *>(x), x_ld, k, t, src, dst, w, u_ld, ws_rows);
    lora_reduce_kernel<<<n_items, 256, 0, stream>>>(t, dst, w, static_cast<float *>(u), u_ld, ws_rows, chunks);
  } else {
    const unsigned blocks = static_cast<unsigned>((max_rows + 8 * kShrinkWarps - 1) / (8 * kShrinkWarps));
    lora_shrink_kernel<false><<<dim3(blocks, groups, n_items), kShrinkWarps * 32, 0, stream>>>(
        static_cast<const half *>(x), x_ld, k, t, src, dst, static_cast<float *>(u), u_ld, 0);
  }
  return launch_status();
}

SEVENTY_API int seventy_lora_expand(void *y, int64_t y_ld, int y_fp32, const void *u, int64_t u_ld,
                                    const void *parts, const void *items, int n_items, int n_cols, const int *dst,
                                    const float *row_weight, cudaStream_t stream) {
  using namespace seventy;
  if (y == nullptr || u == nullptr || parts == nullptr || items == nullptr || dst == nullptr || n_items < 0 ||
      n_items > 65535 || n_cols < 0 || n_cols % 2 || y_ld % 2 || y_ld < n_cols || u_ld < 1)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (!aligned(y, y_fp32 ? 8 : 4)) return SEVENTY_ERR_MISALIGNED;
  if (n_items == 0 || n_cols == 0) return SEVENTY_OK;
  const dim3 grid((n_cols / 2 + kExpandThreads - 1) / kExpandThreads, n_items);
  const auto *p = static_cast<const SeventyLoraExpandPart *>(parts);
  const auto *it = static_cast<const SeventyLoraExpandItem *>(items);
  const float *uf = static_cast<const float *>(u);
  if (y_fp32)
    lora_expand_kernel<float2><<<grid, kExpandThreads, 0, stream>>>(static_cast<float2 *>(y), y_ld / 2, uf, u_ld, p,
                                                                     it, dst, row_weight);
  else
    lora_expand_kernel<half2><<<grid, kExpandThreads, 0, stream>>>(static_cast<half2 *>(y), y_ld / 2, uf, u_ld, p, it,
                                                                    dst, row_weight);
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
