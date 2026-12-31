#include "cpu/act_math.h"
#include "lora.cuh"

/*
 * LoRA terms of the routed experts that the GPU expert pool computes (--expert-compute cpu: experts of the CPU store
 * in a GPU slot, seventy/ops/expert_pool.py) in the order of the CPU expert kernels (csrc/cpu/cpu_experts.cpp), so
 * that a pick gets the same bits from the pool and from the CPU, and a step does not depend on what the pool holds.
 * The tables are those of the GPU expert terms (csrc/lora.cu seventy_lora_moe_shrink: the parts of an expert site per
 * mix slot, the step table of the step's token rows); ids holds the pool's picks (global expert ids, -1 elsewhere).
 *
 * shrink: u[p, u_col + j] = x a_j of pair p = t top_k + i of token t (x: the token row, or the pair row): 16 lanes,
 * lane l adds x_i a_ji for i = l mod 16 in the order of i with fused multiply-adds, then the lanes as
 * seventy_act::lane_sum16 (v[l] + v[l + s] for s = 8, 4, 2, 1).
 * expand: d = fma(scale, dot, d) over the parts of the mix that hold the output, in table order, from 0, with dot =
 * fma(u_j, b_j, dot) over j in order from 0. W1 terms (down 0) go to t [pairs, cols] (the caller fills it with -0.0
 * first: an output that no part holds keeps -0.0, which a computed term never is); down terms (down 1) to y = fma(w,
 * d, y) with the routing weight w of the pair.
 *
 * dense: the whole copies of routed experts (parts of rank 0 of the CPU tables, after the LoRA parts): for each copy
 * of the pair's mix slot in stack order, d = fma(w, dot, d) with dot = x D_c (D: the copy less the layer's weight of
 * the pair's expert, the shrink's sum order) and w the adapter's weight in the mix, from the LoRA d (0 where no part
 * holds the output).
 */
namespace seventy {
namespace {

using namespace lora_dev;

struct PoolJob {
  const SeventyLoraPart *parts;
  int64_t parts_stride;
  const int2 *heads;
  int64_t heads_stride;
  const int4 *steps;
  const int *rows;
  const int *ids;
  const half *x;
  int64_t x_ld;
  float *u;
  int64_t u_ld;
  float *y;
  int64_t y_ld;
  const float *weight;
  int n_steps, top_k, e0, e1, k, x_pairs, cols, down;
};

constexpr int kPoolWarps = 4;

/* The pair of (entry s, pick r of the entry): -1 when its expert is not a pool pick of this rank; else the expert's
   local index, with the token row t and the pair p. */
__device__ __forceinline__ int pool_pair(const PoolJob &job, const Work &w, int s, int pick, int &t, int &p) {
  t = job.rows[w.first[s] + pick / job.top_k];
  p = t * job.top_k + pick % job.top_k;
  const int e = job.ids[p];
  return e >= job.e0 && e < job.e1 ? e - job.e0 : -1;
}

/* An item is (entry, pick, rank group of 8 over the entry's parts); a warp takes an item, each half-warp one rank of
   the group at a time. */
__global__ void __launch_bounds__(kPoolWarps * 32) lora_pool_shrink_kernel(PoolJob job) {
  __shared__ Work w;
  const int top_k = job.top_k;
  load_work(w, job.steps, job.n_steps, job.heads, job.heads_stride,
            [top_k](int rows, int2 h) { return rows * top_k * h.y; });
  const int total = w.start[kMaxSteps];
  const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
  const int l = lane & 15, side = lane >> 4;
  const unsigned mask = side ? 0xffff0000u : 0x0000ffffu;
  for (int item = static_cast<int>(blockIdx.x) * kPoolWarps + warp; item < total;
       item += static_cast<int>(gridDim.x) * kPoolWarps) {
    const int s = entry_of(w, item);
    const int r = item - w.start[s];
    const int groups = w.head[s].y;
    int t, p;
    const int el = pool_pair(job, w, s, r / groups, t, p);
    if (el < 0) continue;
    int g = r % groups;
    const SeventyLoraPart *pp = job.parts + static_cast<int64_t>(w.index[s]) * job.parts_stride;
    int q = 0;
    for (; q < w.head[s].x; ++q) {
      const int pg = (pp[q].rank + 7) / 8;
      if (g < pg) break;
      g -= pg;
    }
    if (q >= w.head[s].x) continue;
    const SeventyLoraPart pt = pp[q];
    if (pt.rank <= 0 || pt.rank > kMaxRank || pt.a == nullptr) continue;
    const half *x = job.x + static_cast<int64_t>(job.x_pairs ? p : t) * job.x_ld;
    const half *a = static_cast<const half *>(pt.a) + static_cast<int64_t>(el) * pt.rank * job.k;
    for (int jj = side; jj < 8 && 8 * g + jj < pt.rank; jj += 2) {
      const int j = 8 * g + jj;
      const half *aj = a + static_cast<int64_t>(j) * job.k;
      float acc = 0.0f;
      for (int i = l; i < job.k; i += 16) acc = __fmaf_rn(__half2float(aj[i]), __half2float(x[i]), acc);
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) acc = __fadd_rn(acc, __shfl_down_sync(mask, acc, o, 16));
      if (l == 0) job.u[static_cast<int64_t>(p) * job.u_ld + pt.u_col + j] = acc;
    }
  }
}

/* An item is (entry, pick, 32 outputs); a warp takes an item, lane l output 32 c + l. */
__global__ void __launch_bounds__(kPoolWarps * 32) lora_pool_expand_kernel(PoolJob job) {
  __shared__ Work w;
  const int top_k = job.top_k;
  load_work(w, job.steps, job.n_steps, job.heads, job.heads_stride,
            [top_k](int rows, int2) { return rows * top_k; });
  const int tiles = (job.cols + 31) / 32;
  const int total = w.start[kMaxSteps] * tiles;
  const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
  for (int item = static_cast<int>(blockIdx.x) * kPoolWarps + warp; item < total;
       item += static_cast<int>(gridDim.x) * kPoolWarps) {
    const int unit = item / tiles, col = (item % tiles) * 32 + lane;
    const int s = entry_of(w, unit);
    int t, p;
    const int el = pool_pair(job, w, s, unit - w.start[s], t, p);
    if (el < 0 || col >= job.cols) continue;
    const SeventyLoraPart *pp = job.parts + static_cast<int64_t>(w.index[s]) * job.parts_stride;
    const float *u = job.u + static_cast<int64_t>(p) * job.u_ld;
    float d = 0.0f;
    bool any = false;
    for (int q = 0; q < w.head[s].x; ++q) {
      const SeventyLoraPart pt = pp[q];
      const int c = col - pt.y_col;
      if (pt.b == nullptr || pt.rank <= 0 || pt.rank > kMaxRank || c < 0 || c >= pt.n) continue;
      const int ld = (pt.rank + 3) & ~3;
      const half *b = static_cast<const half *>(pt.b) + (static_cast<int64_t>(el) * pt.n + c) * ld;
      float dot = 0.0f;
      for (int j = 0; j < pt.rank; ++j) dot = __fmaf_rn(u[pt.u_col + j], __half2float(b[j]), dot);
      d = __fmaf_rn(pt.scale, dot, d);
      any = true;
    }
    if (!any) continue;
    float *y = job.y + static_cast<int64_t>(p) * job.y_ld + col;
    *y = job.down ? __fmaf_rn(job.weight[p], d, *y) : d;
  }
}

bool pool_job(PoolJob &job, const void *parts, int64_t parts_stride, const void *heads, int64_t heads_stride,
              const void *steps, int n_steps, const int *rows, const int *ids, int top_k, int e0, int e1) {
  if (parts == nullptr || heads == nullptr || steps == nullptr || rows == nullptr || ids == nullptr || n_steps < 0 ||
      n_steps > kMaxSteps || top_k < 1 || e0 < 0 || e1 <= e0)
    return false;
  job.parts = static_cast<const SeventyLoraPart *>(parts);
  job.parts_stride = parts_stride;
  job.heads = static_cast<const int2 *>(heads);
  job.heads_stride = heads_stride;
  job.steps = static_cast<const int4 *>(steps);
  job.rows = rows;
  job.ids = ids;
  job.n_steps = n_steps;
  job.top_k = top_k;
  job.e0 = e0;
  job.e1 = e1;
  return true;
}

struct DenseJob {
  const int *ids;
  const int *row_slot;
  const long long *tabs;
  const float *scales;
  const half *x;
  int64_t x_ld;
  float *d;
  int64_t d_ld;
  float *y;
  int64_t y_ld;
  const float *weight;
  int pairs, top_k, e0, e1, rows, maxd, x_pairs, k, cols;
};

/* An item is (pair, two outputs); a warp takes an item, each half-warp one output, lane l the inputs i = l mod 16.
   tabs [slot][maxd]: the address of an adapter's table of D addresses per local expert (0: none); a d of -0.0 is an
   output that no LoRA part holds. */
__global__ void __launch_bounds__(kPoolWarps * 32) lora_pool_dense_kernel(DenseJob job) {
  const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
  const int l = lane & 15, side = lane >> 4;
  const unsigned mask = side ? 0xffff0000u : 0x0000ffffu;
  const int halves = (job.cols + 1) / 2;
  const int64_t total = static_cast<int64_t>(job.pairs) * halves;
  for (int64_t item = static_cast<int64_t>(blockIdx.x) * kPoolWarps + warp; item < total;
       item += static_cast<int64_t>(gridDim.x) * kPoolWarps) {
    const int p = static_cast<int>(item / halves);
    const int col = static_cast<int>(item % halves) * 2 + side;
    const int e = job.ids[p], t = p / job.top_k;
    if (e < job.e0 || e >= job.e1 || t >= job.rows || col >= job.cols) continue;
    const int slot = job.row_slot[t];
    if (slot < 0) continue;
    const half *x = job.x + static_cast<int64_t>(job.x_pairs ? p : t) * job.x_ld;
    float *dp = job.d + static_cast<int64_t>(p) * job.d_ld + col;
    float d = *dp;
    const bool held = __float_as_uint(d) != 0x80000000u;
    if (!held) d = 0.0f;
    bool hit = false;
    for (int a = 0; a < job.maxd; ++a) {
      const long long tab = job.tabs[static_cast<int64_t>(slot) * job.maxd + a];
      if (tab == 0) continue;
      const half *D = reinterpret_cast<const half *const *>(tab)[e - job.e0];
      if (D == nullptr) continue;
      const half *row = D + static_cast<int64_t>(col) * job.k;
      float acc = 0.0f;
      for (int i = l; i < job.k; i += 16) acc = __fmaf_rn(__half2float(row[i]), __half2float(x[i]), acc);
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) acc = __fadd_rn(acc, __shfl_down_sync(mask, acc, o, 16));
      d = __fmaf_rn(job.scales[static_cast<int64_t>(slot) * job.maxd + a], acc, d);
      hit = true;
    }
    if (l != 0) continue;
    if (job.y == nullptr) {
      if (hit) *dp = d;
    } else if (hit || held) {
      float *y = job.y + static_cast<int64_t>(p) * job.y_ld + col;
      *y = __fmaf_rn(job.weight[p], d, *y);
    }
  }
}

}  // namespace
}  // namespace seventy

/*
 * The whole copies of routed experts on the pool's picks (ids: global expert ids of the pool picks, -1 elsewhere), in
 * the CPU expert kernels' order: row_slot int32 [rows], the mix slot of each token row (-1: none); tabs int64 [slots,
 * maxd] and scales FP32 [slots, maxd], the copies of each slot (the address of a table of D addresses per local
 * expert, FP16 D [cols, k]; 0: none) and their weights; x FP16 [.., x_ld] (token rows, or pair rows when x_pairs).
 * d FP32 [pairs, d_ld]: the LoRA terms of the outputs (-0.0: none). y nullptr: d gets the terms with the copies; else
 * y FP32 [pairs, y_ld] = fma(weight[p], d, y) where a part or a copy holds the output. blocks: the grid (1 to 65535).
 */
SEVENTY_API int seventy_lora_pool_dense(const int *ids, int pairs, int top_k, int e0, int e1, const int *row_slot,
                                        int rows, const void *tabs, const float *scales, int maxd, const void *x,
                                        int64_t x_ld, int x_pairs, int k, float *d, int64_t d_ld, int cols, float *y,
                                        int64_t y_ld, const float *weight, int blocks, cudaStream_t stream) {
  using namespace seventy;
  if (ids == nullptr || row_slot == nullptr || tabs == nullptr || scales == nullptr || x == nullptr ||
      d == nullptr || pairs < 0 || top_k < 1 || e1 <= e0 || rows < 0 || maxd < 1 || k < 1 || x_ld < k || cols < 1 ||
      d_ld < cols || (y != nullptr && (weight == nullptr || y_ld < cols)) || blocks < 1 || blocks > 65535)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (pairs == 0) return SEVENTY_OK;
  DenseJob job{ids, row_slot, static_cast<const long long *>(tabs), scales, static_cast<const half *>(x), x_ld, d,
               d_ld, y, y_ld, weight, pairs, top_k, e0, e1, rows, maxd, x_pairs != 0, k, cols};
  lora_pool_dense_kernel<<<blocks, kPoolWarps * 32, 0, stream>>>(job);
  return launch_status();
}

/*
 * u = x A of the pool's picks (ids: global expert ids of the pool picks, -1 elsewhere) for the parts of each step
 * entry on an expert site, in the CPU expert kernels' order: x FP16 [.., x_ld] (token rows, or pair rows when
 * x_pairs), k values; u FP32 [pairs, u_ld]. blocks: the grid (1 to 65535).
 */
SEVENTY_API int seventy_lora_pool_shrink(const void *parts, int64_t parts_stride, const void *heads,
                                         int64_t heads_stride, const void *steps, int n_steps, const int *rows,
                                         const int *ids, int top_k, int e0, int e1, const void *x, int64_t x_ld,
                                         int x_pairs, int k, void *u, int64_t u_ld, int blocks, cudaStream_t stream) {
  using namespace seventy;
  PoolJob job{};
  if (!pool_job(job, parts, parts_stride, heads, heads_stride, steps, n_steps, rows, ids, top_k, e0, e1) ||
      x == nullptr || u == nullptr || k < 1 || x_ld < k || u_ld < 1 || blocks < 1 || blocks > 65535)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (n_steps == 0) return SEVENTY_OK;
  job.x = static_cast<const half *>(x);
  job.x_ld = x_ld;
  job.x_pairs = x_pairs != 0;
  job.k = k;
  job.u = static_cast<float *>(u);
  job.u_ld = u_ld;
  lora_pool_shrink_kernel<<<blocks, kPoolWarps * 32, 0, stream>>>(job);
  return launch_status();
}

/*
 * The terms of seventy_lora_pool_shrink's u for outputs 0 .. cols - 1 of the pool's picks, in the CPU expert kernels'
 * order: down 0, t = y FP32 [pairs, y_ld] gets each W1 term (outputs that no part holds keep their value); down 1, y
 * FP32 [pairs, y_ld] = fma(weight[p], d, y) (weight: FP32 [pairs], the routing weights). blocks as the shrink.
 */
SEVENTY_API int seventy_lora_pool_expand(const void *parts, int64_t parts_stride, const void *heads,
                                         int64_t heads_stride, const void *steps, int n_steps, const int *rows,
                                         const int *ids, int top_k, int e0, int e1, const void *u, int64_t u_ld,
                                         void *y, int64_t y_ld, int cols, int down, const float *weight, int blocks,
                                         cudaStream_t stream) {
  using namespace seventy;
  PoolJob job{};
  if (!pool_job(job, parts, parts_stride, heads, heads_stride, steps, n_steps, rows, ids, top_k, e0, e1) ||
      u == nullptr || y == nullptr || cols < 1 || y_ld < cols || u_ld < 1 || (down && weight == nullptr) ||
      blocks < 1 || blocks > 65535)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (n_steps == 0) return SEVENTY_OK;
  job.u = const_cast<float *>(static_cast<const float *>(u));
  job.u_ld = u_ld;
  job.y = static_cast<float *>(y);
  job.y_ld = y_ld;
  job.cols = cols;
  job.down = down != 0;
  job.weight = weight;
  lora_pool_expand_kernel<<<blocks, kPoolWarps * 32, 0, stream>>>(job);
  return launch_status();
}
