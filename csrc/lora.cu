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
constexpr int kExpandThreads = 64;
constexpr int kExpandRows = 16;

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
 * order. SPLIT: block (chunk, rank group of 8, item) for each row tile of the item in turn; thread e < 64 writes
 * element e of the tile's chunk sum to ws [chunk][ws_rows][u_ld]. Not SPLIT: block (row tile, rank group, item);
 * thread e adds the chunk sums of element e in chunk order and writes u.
 */
template <bool SPLIT>
__global__ void __launch_bounds__(kShrinkWarps * 32)
    lora_shrink_kernel(const half *x, int64_t x_ld, int k, const SeventyLoraShrinkItem *items, const int *src,
                       const int *dst, float *out, int64_t u_ld, int64_t ws_rows) {
  __shared__ float part[kShrinkWarps][64];
  const SeventyLoraShrinkItem it = items[blockIdx.z];
  const int j0 = static_cast<int>(blockIdx.y) * 8;
  if (it.row_end <= it.row_begin || j0 >= it.rank || it.rank > kMaxRank || it.a == nullptr) return;
  const half *a = static_cast<const half *>(it.a);
  const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
  const int i = (lane & 3) + ((lane >> 4) << 2);
  const bool writer = ((lane >> 2) & 3) == 0;
  const int e = static_cast<int>(threadIdx.x);
  const int tiles = (it.row_end - it.row_begin + 7) / 8;
  const int chunks = (k + kChunk - 1) / kChunk;
  const int first_tile = SPLIT ? 0 : static_cast<int>(blockIdx.x);
  const int tile_end = SPLIT ? tiles : min(tiles, first_tile + 1);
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
            out[(static_cast<int64_t>(c) * ws_rows + dst[pos]) * u_ld + it.u_col + col] = chunk;
        } else {
          running += chunk;
        }
      }
      __syncthreads();
    }
    if constexpr (!SPLIT) {
      const int pos = pos0 + e / 8, col = j0 + e % 8;
      if (e < 64 && pos < it.row_end && col < it.rank)
        out[static_cast<int64_t>(dst[pos]) * u_ld + it.u_col + col] = running;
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
 * Block (kExpandThreads x CP column pairs, item, row tile); a thread takes CP neighbouring column pairs for the rows
 * of its tiles (ROWS rows each; tiles blockIdx.z, blockIdx.z + gridDim.z, ...). For each part that holds columns of the
 * block (in part order), the block stages u of the tile's rows for the part's ranks in shared memory (rows padded to
 * 4 ranks); each thread sums u times b over the ranks in rank order and adds scale times that sum to the row's total;
 * the total goes into y once. The sums of an element are the same for every CP, ROWS and grid.
 */
template <typename Y, int CP, int ROWS>
__global__ void __launch_bounds__(kExpandThreads)
    lora_expand_kernel(Y *y, int64_t y_ld2, const float *u, int64_t u_ld, const SeventyLoraExpandPart *parts,
                       const SeventyLoraExpandItem *items, const int *dst, const float *row_weight) {
  __shared__ __align__(16) float us[kExpandRows * kMaxRank];
  const SeventyLoraExpandItem it = items[blockIdx.y];
  if (it.row_end <= it.row_begin || it.part_end <= it.part_begin) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int first2 = static_cast<int>(blockIdx.x) * kExpandThreads * CP;
  const int c2 = first2 + tid * CP;
  for (int pos0 = it.row_begin + static_cast<int>(blockIdx.z) * ROWS; pos0 < it.row_end;
       pos0 += ROWS * static_cast<int>(gridDim.z)) {
    const int count = min(ROWS, it.row_end - pos0);
    float2 total[ROWS][CP];
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
      for (int q = 0; q < CP; ++q) total[r][q] = make_float2(0.0f, 0.0f);
    unsigned covered = 0u;
    for (int p = it.part_begin; p < it.part_end; ++p) {
      const SeventyLoraExpandPart pt = parts[p];
      const int lo2 = pt.y_col / 2, n2 = pt.n / 2, rank = pt.rank;
      if (first2 >= lo2 + n2 || first2 + kExpandThreads * CP <= lo2 || rank <= 0 || rank > kMaxRank ||
          pt.b == nullptr)
        continue;
      const int stride = (rank + 3) & ~3;
      __syncthreads();
      for (int e = tid; e < count * stride; e += kExpandThreads) {
        const int r = e / stride, j = e % stride;
        us[e] = j < rank ? u[static_cast<int64_t>(dst[pos0 + r]) * u_ld + pt.u_col + j] : 0.0f;
      }
      __syncthreads();
      const int local2 = c2 - lo2;
      const int q_lo = max(0, -local2), q_hi = min(CP, n2 - local2);
      if (q_lo >= q_hi) continue;
      covered |= ((1u << q_hi) - 1u) & ~((1u << q_lo) - 1u);
      const half2 *b = static_cast<const half2 *>(pt.b) + local2;
      float2 acc[ROWS][CP];
#pragma unroll
      for (int r = 0; r < ROWS; ++r)
#pragma unroll
        for (int q = 0; q < CP; ++q) acc[r][q] = make_float2(0.0f, 0.0f);
      for (int j0 = 0; j0 < rank; j0 += 4) {
        float2 w[4][CP];
#pragma unroll
        for (int jj = 0; jj < 4; ++jj)
#pragma unroll
          for (int q = 0; q < CP; ++q)
            w[jj][q] = j0 + jj < rank && q >= q_lo && q < q_hi
                           ? __half22float2(b[static_cast<int64_t>(j0 + jj) * n2 + q])
                           : make_float2(0.0f, 0.0f);
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
          if (r >= count) break;
          const float4 u4 = *reinterpret_cast<const float4 *>(us + r * stride + j0);
          const float uv[4] = {u4.x, u4.y, u4.z, u4.w};
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) {
            if (j0 + jj >= rank) break;
#pragma unroll
            for (int q = 0; q < CP; ++q) {
              acc[r][q].x = fmaf(uv[jj], w[jj][q].x, acc[r][q].x);
              acc[r][q].y = fmaf(uv[jj], w[jj][q].y, acc[r][q].y);
            }
          }
        }
      }
#pragma unroll
      for (int r = 0; r < ROWS; ++r)
#pragma unroll
        for (int q = 0; q < CP; ++q) {
          if (q < q_lo || q >= q_hi) continue;
          total[r][q].x += pt.scale * acc[r][q].x;
          total[r][q].y += pt.scale * acc[r][q].y;
        }
    }
    if (covered == 0u) continue;
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      if (r >= count) break;
      const int row = dst[pos0 + r];
      const float wgt = row_weight == nullptr ? 1.0f : row_weight[row];
#pragma unroll
      for (int q = 0; q < CP; ++q)
        if (covered & (1u << q)) add_out(y + static_cast<int64_t>(row) * y_ld2 + c2 + q, total[r][q], wgt);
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
    const unsigned blocks = static_cast<unsigned>((max_rows + 7) / 8);
    lora_shrink_kernel<false><<<dim3(blocks, groups, n_items), kShrinkWarps * 32, 0, stream>>>(
        static_cast<const half *>(x), x_ld, k, t, src, dst, static_cast<float *>(u), u_ld, 0);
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
  const dim3 grid((n_cols / 2 + kExpandThreads - 1) / kExpandThreads, n_items, tiles);
  const auto *p = static_cast<const SeventyLoraExpandPart *>(parts);
  const auto *it = static_cast<const SeventyLoraExpandItem *>(items);
  const float *uf = static_cast<const float *>(u);
  if (y_fp32)
    lora_expand_kernel<float2, 1, kExpandRows><<<grid, kExpandThreads, 0, stream>>>(static_cast<float2 *>(y), y_ld / 2,
                                                                                    uf, u_ld, p, it, dst, row_weight);
  else
    lora_expand_kernel<half2, 1, kExpandRows><<<grid, kExpandThreads, 0, stream>>>(static_cast<half2 *>(y), y_ld / 2,
                                                                                   uf, u_ld, p, it, dst, row_weight);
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
