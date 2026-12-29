#ifndef SEVENTY_LORA_CUH
#define SEVENTY_LORA_CUH

#include "common.cuh"

/*
 * Device code of the multi-adapter LoRA products that more than one kernel file uses (csrc/lora.cu, the LoRA terms of
 * the NVFP4 GEMM in csrc/nvfp4_gemm.cu): the shrink sums in their one order, the step table scan, and the front
 * blocks of a GEMM launch that run the shrink.
 */
namespace seventy {
namespace lora_dev {

constexpr int kSub = 256;
constexpr int kShrinkWarps = 4;
constexpr int kChunk = kSub * kShrinkWarps;
constexpr int kMaxRank = 256;

/*
 * A GPU-scope acquire-release add (PTX memory model; sm_70: one MEMBAR.ALL.GPU in the issuing thread, an L1
 * invalidation after it) instead of __threadfence (MEMBAR.SC.GPU in every thread) around an atomicAdd. After
 * __syncthreads, one thread's release covers the block's earlier writes, and its acquire, followed by __syncthreads,
 * covers the block's later reads (the pattern of CUTLASS's semaphore).
 */
__device__ __forceinline__ int atom_add_acq_rel(int *p, int v) {
  int old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
  return old;
}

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
 * row count and its header (parts, rank groups); heads NULL: no headers (zeros), an entry with rows has units.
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
    const int2 h = rows > 0 && heads != nullptr ? heads[static_cast<int64_t>(e.x) * heads_stride] : make_int2(0, 0);
    units = rows > 0 && (heads == nullptr || h.x > 0) ? per_entry(rows, h) : 0;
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



/* The arguments of the shrink products of one launch (see the comment of seventy_lora_shrink in seventy.h). */
struct ShrinkJob {
  const SeventyLoraPart *parts;
  int64_t parts_stride;
  const int2 *heads;
  int64_t heads_stride;
  const int4 *steps;
  const int *src;
  const int *dst;
  const half *x;
  int64_t x_ld;
  float *u;
  int64_t u_ld;
  float *ws;
  int64_t ws_rows;
  int *tickets;
  int n_steps;
  int k;
};

/* The shared memory of a block that runs shrink items in G groups of kShrinkWarps warps. */
template <int G>
struct ShrinkShared {
  float part[G * kShrinkWarps][64];
  Work w;
  int last[G];
};

/* One shrink item: its entry s, row tile, rank group, part, chunks c_begin .. c_end - 1 and rows (live: it has
   work). */
struct ShrinkItem {
  SeventyLoraPart pt;
  int s, tile, group, c_begin, c_end, pos0, row_end, j0;
  bool live;
};

/* Item `item` of the launch (total items; SPLIT: one chunk per item, else all chunks). */
template <bool SPLIT>
__device__ __forceinline__ ShrinkItem shrink_item(const ShrinkJob &job, const Work &w, int item, int total,
                                                  int chunks) {
  ShrinkItem it{};
  it.live = false;
  it.c_begin = 0;
  it.c_end = SPLIT ? 1 : chunks;
  if (item >= total) return it;
  const int per = SPLIT ? chunks : 1;
  const int unit = item / per;
  if constexpr (SPLIT) {
    it.c_begin = item % per;
    it.c_end = it.c_begin + 1;
  }
  it.s = entry_of(w, unit);
  const int r = unit - w.start[it.s];
  const int groups = w.head[it.s].y;
  it.tile = r / groups;
  it.group = r % groups;
  int g = it.group;
  const SeventyLoraPart *pp = job.parts + static_cast<int64_t>(w.index[it.s]) * job.parts_stride;
  int p = 0;
  for (; p < w.head[it.s].x; ++p) {
    const int pg = (pp[p].rank + 7) / 8;
    if (g < pg) break;
    g -= pg;
  }
  if (p >= w.head[it.s].x) return it;
  it.pt = pp[p];
  if (it.pt.rank <= 0 || it.pt.rank > kMaxRank || it.pt.a == nullptr) return it;
  it.j0 = 8 * g;
  it.row_end = w.first[it.s] + w.rows[it.s];
  it.pos0 = w.first[it.s] + 8 * it.tile;
  it.live = true;
  return it;
}

/*
 * A chunk is kShrinkWarps sub-chunks: warp w of a group takes sub-chunk kShrinkWarps c + w, the group adds the warp
 * sums in warp order. Units: (entry, row tile of 8, rank group of 8 over the entry's parts in order). Group g of the
 * block takes the items G (block + grid i) + g, i = 0, 1, ..; its first 64 threads add the element sums. SPLIT: an
 * item is (unit, chunk), the chunk fastest; element e of the tile's chunk sum goes to ws [chunk][ws_rows][u_ld]; the
 * group that finishes last for its unit (a ticket counter: it only counts, the order of the sums stays fixed) adds the
 * chunk sums in chunk order into u and sets the counter back to 0. Not SPLIT: an item is a unit; element e adds the
 * chunk sums in chunk order and writes u. Every item has the same bits for any G, block and grid. The block has at
 * least G kShrinkWarps warps (the warps above only join the barriers).
 */
template <bool SPLIT, int G>
__device__ __forceinline__ void shrink_items(const ShrinkJob &job, ShrinkShared<G> &sh, int block, int grid) {
  Work &w = sh.w;
  load_work(w, job.steps, job.n_steps, job.heads, job.heads_stride,
            [](int rows, int2 h) { return ((rows + 7) / 8) * h.y; });
  const int chunks = (job.k + kChunk - 1) / kChunk;
  const int total = w.start[kMaxSteps] * (SPLIT ? chunks : 1);
  const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
  const int grp = warp / kShrinkWarps, gw = warp % kShrinkWarps;
  const bool computes = grp < G;
  const int i = (lane & 3) + ((lane >> 4) << 2);
  const bool writer = ((lane >> 2) & 3) == 0;
  const int e = static_cast<int>(threadIdx.x) & (kShrinkWarps * 32 - 1);
  const bool adds = e < 64;
  for (int base = block * G; base < total; base += grid * G) {
    const ShrinkItem it = shrink_item<SPLIT>(job, w, computes ? base + grp : total, total, chunks);
    const bool on = computes && it.live;
    const int pos = it.pos0 + e / 8, col = it.j0 + e % 8;
    const bool elem = on && adds && pos < it.row_end && col < it.pt.rank;
    float running = 0.0f;
    for (int c = it.c_begin; c < it.c_end; ++c) {
      if (on) {
        float sum[8];
        sub_sum(sum, job.x, job.x_ld, job.k, static_cast<const half *>(it.pt.a), it.pt.rank, it.j0,
                c * kShrinkWarps + gw, job.src, it.pos0, it.row_end);
        if (writer) {
#pragma unroll
          for (int j = 0; j < 8; ++j) sh.part[warp][acc_row(i, j) * 8 + acc_col(i, j)] = sum[j];
        }
      }
      __syncthreads();
      if (on && adds) {
        const int b0 = grp * kShrinkWarps;
        const float chunk = ((sh.part[b0][e] + sh.part[b0 + 1][e]) + sh.part[b0 + 2][e]) + sh.part[b0 + 3][e];
        if constexpr (SPLIT) {
          if (elem)
            job.ws[(static_cast<int64_t>(c) * job.ws_rows + job.dst[pos]) * job.u_ld + it.pt.u_col + col] = chunk;
        } else {
          running += chunk;
        }
      }
      __syncthreads();
    }
    if constexpr (!SPLIT) {
      if (elem) job.u[static_cast<int64_t>(job.dst[pos]) * job.u_ld + it.pt.u_col + col] = running;
    } else {
      int *ticket = job.tickets + (static_cast<int64_t>(it.s) * kMaxTiles + it.tile) * kMaxGroups + it.group;
      __syncthreads();
      if (on && e == 0) sh.last[grp] = atom_add_acq_rel(ticket, 1) == chunks - 1;
      __syncthreads();
      if (on && sh.last[grp]) {
        if (elem) {
          const int64_t at = static_cast<int64_t>(job.dst[pos]) * job.u_ld + it.pt.u_col + col;
          float acc = 0.0f;
          for (int cc = 0; cc < chunks; ++cc)
            acc += __ldcg(job.ws + static_cast<int64_t>(cc) * job.ws_rows * job.u_ld + at);
          job.u[at] = acc;
        }
        if (e == 0) *ticket = 0;
      }
      __syncthreads();
    }
  }
}

/*
 * The shrink in a base GEMM launch for steps of up to 64 rows (seventy_nvfp4_gemm_lora): the first shrink_blocks blocks
 * of the grid (front blocks) run the split shrink (shrink_items, a group of kShrinkWarps warps per item: the u of
 * seventy_lora_shrink) and return; the other blocks run the GEMM unchanged. Nothing waits for the front blocks:
 * seventy_lora_expand, after the launch, reads u.
 */
struct GemmLora {
  ShrinkJob job;
  int shrink_blocks;
};

/* A front block: the shrink items of block blockIdx.x of the shrink_blocks (kW / kShrinkWarps items at a time). */
template <int kW>
__device__ __forceinline__ void gemm_lora_front(const GemmLora &lora, void *smem) {
  constexpr int G = kW / kShrinkWarps;
  shrink_items<true, G>(lora.job, *static_cast<ShrinkShared<G> *>(smem), static_cast<int>(blockIdx.x),
                        lora.shrink_blocks);
}

}  // namespace lora_dev
}  // namespace seventy

#endif
