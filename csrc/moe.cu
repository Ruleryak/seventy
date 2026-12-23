#include "common.cuh"

#include <climits>
#include <cstdlib>

/*
 * Mixture-of-experts kernels for small batches (decode and speculative verify), all inside CUDA graphs: the plan
 * and the counts stay on the GPU, and each grid has a fixed size from the largest plan.
 *
 * A step has P = tokens x k (token, expert) pairs; pair p = token * k + j is the token's j-th pick. A rank keeps
 * the experts [e0, e1) (local expert e - e0).
 *
 * seventy_moe_plan (one block): the pairs of local experts in order of (local expert, pair), and slots of at most
 * `per` pairs of one expert: slot s covers order[start[s] .. start[s] + count[s]) of expert slot_expert[s]. The
 * order is stable, so results do not depend on timing.
 *
 * seventy_moe_route: for each token, the top k of its router logits (row stride ld, so that the logits can be
 * columns of a wider product; ties: the lower expert id) and their weights: the softmax over the k picked logits
 * (renorm), or over all logits. One warp per token.
 *
 * seventy_moe_finish: the MoE output of each token in FP16: sigmoid(gate) times the shared expert's output (none
 * when shared is NULL) plus the down outputs (FP32, already times the pair weights) of the token's local picks:
 * row rows[pair] of y (rows NULL: row pair).
 *
 * compact (seventy_moe_gemm): bit 0, x row of a slot row = its position in the order (start + r) instead of
 * pair / row_div; bit 1, the output row likewise instead of the pair. A prefill plan then needs rows only for this
 * rank's pairs.
 *
 * seventy_moe_gemm: for each slot, the rows of its pairs times the weight of its expert. Row r of x for pair p is
 * x[p / row_div] (row_div k: x holds the tokens, for gate_up; row_div 1: x holds the pairs, for down). One block
 * takes 64 output columns of one slot; each warp takes 8 columns at once: each lane reads the same group of 16
 * weights (one NVFP4 group, 8 bytes, or 32 bytes of FP16) of all 8 columns per step, so 8 loads are in flight,
 * and adds them up in FP32 for every row of the slot; the warp then sums its lanes. NVFP4 weights: packed
 * [E, n, k / 2], scales [E, n, k / 16] (E4M3 bytes) and alpha [E, n] (1 / global scale of the row's module);
 * W = e2m1 * e4m3 * alpha. FP16 weights: [E, n, k], alpha ignored. Output: FP16 out[p, n], or with pair_weight FP32
 * out[p, n] * pair_weight[p].
 *
 * seventy_moe_gemm_ptrs: seventy_moe_gemm of FP16 weights with a pointer table wptrs (int64 [E], the address of each
 * expert's [n, k] weight), which may point into mapped host memory for experts kept off the GPU (expert offload). The
 * products read the same values in the same order as from the stacked weight, so the results are the same bits.
 */

namespace seventy {

int moe_finish_norm_split(half2 *out, half2 *residual_out, const half2 *residual, const float *y, const int32_t *ids,
                          const int32_t *rows, int tokens, int k, int e0, int e1, const half *shared,
                          const float *gate, int64_t gate_ld, int dim, const float2 *weight, float eps, int threads,
                          cudaStream_t stream);

namespace {

constexpr int kMoeMaxExperts = 1024;
constexpr int kMoeMaxPairs = 4096;
constexpr int kMoeMaxRows = 8;
constexpr int kMoeWarpCols = 2;
constexpr int kMoeThreads = 256;

__device__ __forceinline__ uint32_t code_pair_to_half2(uint32_t x) {
  return (x & 0x80008000u) | ((x >> 3) & 0x0E000E00u);
}

/*
 * The GPU expert cache of one MoE layer on one rank (seventy_moe_plan with a cache). The rank's experts are
 * resident (always in GPU memory), or kept in pinned host memory, and then possibly also in one of the `pool` GPU
 * slots. Four arrays per expert (gate_up wpk and wsc, down wpk and wsc); ptrs are the pointer tables that the
 * expert products read (seventy_moe_mma), host and pool the device addresses of the host banks and the slot banks,
 * bytes the size of each array per expert (multiples of 16). slot_of: the expert's slot, -1 for an expert only in
 * host memory, -2 for a resident one. A slot's stamp is the clock of the step that last used it.
 *
 * uses (optional): each expert's count of (token, expert) pairs over all plan steps, for an expert profile. With
 * pool 0 the cache only counts.
 *
 * Each plan step after the plan: the slots of the step's experts take the stamp clock + 1; each expert of the step
 * in host memory only takes, in expert order, the least recently used slot that the step does not use (its expert,
 * if any, goes back to host memory); its pointers move to the slot and the kernel copies its arrays from host
 * memory into the slot (one block of 1024 threads keeps PCIe busy). Experts that find no free slot stay in host
 * memory for this step (the products read them over PCIe). The clock then advances.
 *
 * Prefetch (stage_count S > 0): S of the slots are stage slots (stamp kStageStamp; stage_slot lists them). They are
 * never read by the products and never taken by a step. seventy_expert_prefetch (on a side stream, started a few
 * layers before this layer's step) copies the host experts that the next step most likely uses into the stage slots
 * and then publishes them in the mailbox: [0] the request (the step's clock value, written on the main stream before
 * the side stream starts: seventy_expert_prefetch_request), [1] the step whose copies are complete, [2] their number
 * n, [3] the number of adopted copies so far, [4] the number of copies so far, [5 .. 5 + n) the experts, expert j in
 * stage_slot[j]. A step whose clock value is in [1] adopts each of those
 * experts that it uses and that is still in host memory only: the stage slot joins the pool with that expert, and
 * the least recently used slot that the step does not use becomes the stage slot in its place (its expert goes back
 * to host memory). A step that finds the copies incomplete does not wait and takes no expert from the stage slots;
 * the next request then overwrites them. The products always read the same bytes (slot or host memory), so the
 * outputs do not depend on when a copy completes.
 */
struct ExpertCacheDev {
  int32_t *slot_of;
  int32_t *owner;
  uint32_t *stamp;
  uint32_t *clock;
  const int32_t *host_index;
  int32_t *uses;
  int64_t *ptrs[4];
  int64_t host[4];
  int64_t pool[4];
  int64_t bytes[4];
  int32_t pool_size;
  int32_t stage_count;
  int32_t *stage_slot;
  int32_t *mailbox;
};

constexpr int kMoeMaxPool = 1024;
constexpr int kMaxStage = 8;
constexpr int kMailExperts = 5;
constexpr uint32_t kStageStamp = 0xffffffffu;

__device__ void copy_expert(const ExpertCacheDev &c, int e, int slot) {
#pragma unroll 1
  for (int a = 0; a < 4; ++a) {
    const uint4 *src = reinterpret_cast<const uint4 *>(c.host[a] + static_cast<int64_t>(c.host_index[e]) * c.bytes[a]);
    uint4 *dst = reinterpret_cast<uint4 *>(c.pool[a] + static_cast<int64_t>(slot) * c.bytes[a]);
    const int64_t n = c.bytes[a] / 16;
    constexpr int kU = 8;
    for (int64_t i = threadIdx.x; i < n; i += static_cast<int64_t>(blockDim.x) * kU) {
      uint4 r[kU];
#pragma unroll
      for (int u = 0; u < kU; ++u) {
        const int64_t j = i + static_cast<int64_t>(u) * blockDim.x;
        if (j < n) r[u] = __ldcv(src + j);
      }
#pragma unroll
      for (int u = 0; u < kU; ++u) {
        const int64_t j = i + static_cast<int64_t>(u) * blockDim.x;
        if (j < n) dst[j] = r[u];
      }
    }
  }
}

/* The adoption of a cache step (see ExpertCacheDev): after the step's slots took the stamp now. used and snap are
   scratch arrays of the block (experts and pool entries). Every thread of the block calls it. */
__device__ void adopt_staged(const ExpertCacheDev &c, int count, int experts, uint32_t now, int *used,
                             uint32_t *snap) {
  __shared__ int adopt[kMaxStage];
  __shared__ int adopt_n;
  const int tid = threadIdx.x, pool = c.pool_size;
  __syncthreads();
  if (tid < experts) used[tid] = count;
  if (tid < pool) snap[tid] = c.stamp[tid];
  __syncthreads();
  if (tid == 0) {
    int n = 0;
    if (*reinterpret_cast<volatile int32_t *>(c.mailbox + 1) == static_cast<int32_t>(now)) {
      __threadfence();
      const int staged = min(*reinterpret_cast<volatile int32_t *>(c.mailbox + 2), c.stage_count);
      for (int j = 0; j < staged; ++j) {
        const int e = reinterpret_cast<volatile int32_t *>(c.mailbox)[kMailExperts + j];
        if (e >= 0 && e < experts && used[e] > 0 && c.slot_of[e] == -1) adopt[n++] = j;
      }
    }
    adopt_n = n;
    c.mailbox[3] += n;
  }
  __syncthreads();
  const int n = adopt_n;
  if (n > 0 && tid < pool) {
    const uint32_t mine = snap[tid];
    if (mine != now && mine != kStageStamp) {
      int rank = 0;
      for (int s = 0; s < pool; ++s) {
        const uint32_t o = snap[s];
        rank += o != now && o != kStageStamp && (o < mine || (o == mine && s < tid));
      }
      if (rank < n) {
        const int j = adopt[rank];
        const int e = c.mailbox[kMailExperts + j];
        const int slot = c.stage_slot[j];
        const int v = c.owner[tid];
        if (v >= 0) {
          c.slot_of[v] = -1;
          for (int a = 0; a < 4; ++a) c.ptrs[a][v] = c.host[a] + static_cast<int64_t>(c.host_index[v]) * c.bytes[a];
        }
        c.owner[tid] = -1;
        c.stamp[tid] = kStageStamp;
        c.stage_slot[j] = tid;
        c.owner[slot] = e;
        c.slot_of[e] = slot;
        c.stamp[slot] = now;
        for (int a = 0; a < 4; ++a) c.ptrs[a][e] = c.pool[a] + static_cast<int64_t>(slot) * c.bytes[a];
      }
    }
  }
  __syncthreads();
}

__device__ void expert_cache_step(const ExpertCacheDev &c, int count, int experts, int *miss_list, uint32_t *snap,
                                  int *warp_sums, int *n_miss) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if (c.uses != nullptr && tid < experts && count > 0) c.uses[tid] += count;
  const int pool = c.pool_size;
  if (pool == 0) return;
  const uint32_t now = *c.clock + 1;
  if (tid < experts && count > 0 && c.slot_of[tid] >= 0) c.stamp[c.slot_of[tid]] = now;
  if (c.stage_count > 0) adopt_staged(c, count, experts, now, miss_list, snap);
  const bool miss = tid < experts && count > 0 && c.slot_of[tid] == -1;
  const unsigned ballot = __ballot_sync(0xffffffffu, miss);
  if (lane == 0) warp_sums[warp] = __popc(ballot);
  __syncthreads();
  if (tid == 0) {
    int acc = 0;
    for (int w = 0; w < 32; ++w) {
      const int v = warp_sums[w];
      warp_sums[w] = acc;
      acc += v;
    }
    *n_miss = acc;
  }
  if (tid < pool) snap[tid] = c.stamp[tid];
  __syncthreads();
  if (miss) miss_list[warp_sums[warp] + __popc(ballot & ((1u << lane) - 1u))] = tid;
  __syncthreads();
  const int misses = *n_miss;
  int take = -1;
  if (tid < pool && misses > 0) {
    const uint32_t mine = snap[tid];
    if (mine != now && mine != kStageStamp) {
      int rank = 0;
      for (int s = 0; s < pool; ++s) {
        const uint32_t o = snap[s];
        rank += o != now && o != kStageStamp && (o < mine || (o == mine && s < tid));
      }
      if (rank < misses) take = miss_list[rank];
    }
  }
  if (take >= 0) {
    const int v = c.owner[tid];
    if (v >= 0) {
      c.slot_of[v] = -1;
      for (int a = 0; a < 4; ++a) c.ptrs[a][v] = c.host[a] + static_cast<int64_t>(c.host_index[v]) * c.bytes[a];
    }
    c.owner[tid] = take;
    c.slot_of[take] = tid;
    c.stamp[tid] = now;
    for (int a = 0; a < 4; ++a) c.ptrs[a][take] = c.pool[a] + static_cast<int64_t>(tid) * c.bytes[a];
  }
  __syncthreads();
  const int copies = misses < pool ? misses : pool;
  for (int j = 0; j < copies; ++j) {
    const int e = miss_list[j];
    const int slot = c.slot_of[e];
    if (slot >= 0) copy_expert(c, e, slot);
  }
  if (tid == 0) *c.clock = now;
}

constexpr int kPrefetchRows = 16;

/* The request of a cache's next step in its mailbox (ExpertCacheDev): the step's clock value. */
__global__ void expert_prefetch_request_kernel(const ExpertCacheDev *cache) {
  const ExpertCacheDev &c = *cache;
  c.mailbox[0] = static_cast<int32_t>(*c.clock + 1);
}

/*
 * expert_prefetch_kernel (one block of 1024 threads, on a side stream): logits are the layer's router logits of the
 * next step's rows, computed from the input of an earlier layer. A local expert is a candidate when it is in the top
 * `top` of a row (its rank: the logits that are larger, ties to the lower id; 8 threads per expert) and only in host
 * memory. Up to min(count, stage_count) candidates with the best rank (ties: the lower id) are copied into the stage
 * slots, then published in the mailbox under the request (ExpertCacheDev).
 */
__global__ void __launch_bounds__(1024) expert_prefetch_kernel(const float *logits, int64_t ld, int rows, int experts,
                                                               int e0, int e1, int top, int count,
                                                               const ExpertCacheDev *cache) {
  __shared__ float row[kMoeMaxExperts];
  __shared__ int best[kMoeMaxExperts];
  __shared__ int picks[kMaxStage];
  __shared__ int n_picks;
  const ExpertCacheDev &c = *cache;
  const int local = e1 - e0, tid = threadIdx.x;
  const int want = min(count, c.stage_count);
  for (int i = tid; i < local; i += blockDim.x) best[i] = INT_MAX;
  if (tid == 0) n_picks = 0;
  for (int r = 0; r < rows; ++r) {
    __syncthreads();
    for (int i = tid; i < experts; i += blockDim.x) row[i] = logits[static_cast<int64_t>(r) * ld + i];
    __syncthreads();
    for (int base = 0; base < local; base += blockDim.x >> 3) {
      const int le = base + (tid >> 3), part = tid & 7;
      const bool active = le < local;
      int cnt = 0;
      if (active) {
        const int g = e0 + le;
        const float v = row[g];
        for (int j = part; j < experts; j += 8) {
          const float o = row[j];
          cnt += o > v || (o == v && j < g);
        }
      }
      cnt += __shfl_xor_sync(0xffffffffu, cnt, 1);
      cnt += __shfl_xor_sync(0xffffffffu, cnt, 2);
      cnt += __shfl_xor_sync(0xffffffffu, cnt, 4);
      if (active && part == 0 && cnt < best[le]) best[le] = cnt;
    }
  }
  __syncthreads();
  for (int i = tid; i < local; i += blockDim.x)
    if (best[i] >= top || c.slot_of[i] != -1) best[i] = INT_MAX;
  __syncthreads();
  for (int i = tid; i < local; i += blockDim.x) {
    const int b = best[i];
    if (b == INT_MAX) continue;
    int rank = 0;
    for (int j = 0; j < local; ++j) rank += best[j] < b || (best[j] == b && j < i);
    if (rank < want) {
      picks[rank] = i;
      atomicMax(&n_picks, rank + 1);
    }
  }
  __syncthreads();
  const int n = n_picks;
  for (int j = 0; j < n; ++j) copy_expert(c, picks[j], c.stage_slot[j]);
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    for (int j = 0; j < n; ++j) c.mailbox[kMailExperts + j] = picks[j];
    c.mailbox[2] = n;
    c.mailbox[4] += n;
    __threadfence();
    *reinterpret_cast<volatile int32_t *>(c.mailbox + 1) = c.mailbox[0];
  }
}

/*
 * moe_route_kernel: one warp per token (route_token). Each lane keeps the logits of the experts lane, lane + 32, ...
 * (kPer of them) in registers and its own best one. Each of the k rounds takes the warp's best (ties: the lower id);
 * only the lane that held it looks for its next best. Lane j keeps pick j.
 */
constexpr int kRouteWarps = 4;

/* The k picks of the router logits row (experts of them) into ids[0 .. k) and weights[0 .. k), and into picks (shared
   memory) when it is given. Every lane of the warp calls it. */
template <int kPer>
__device__ __forceinline__ void route_token(const float *row, int experts, int k, int renorm, int32_t *ids,
                                            float *weights, int *picks) {
  const int lane = threadIdx.x & 31;
  float v[kPer];
  float mx = -INFINITY;
#pragma unroll
  for (int i = 0; i < kPer; ++i) {
    const int e = lane + 32 * i;
    v[i] = e < experts ? row[e] : -INFINITY;
    mx = fmaxf(mx, v[i]);
  }
  float lb = -INFINITY;
  int li = experts;
#pragma unroll
  for (int i = 0; i < kPer; ++i)
    if (v[i] > lb) {
      lb = v[i];
      li = lane + 32 * i;
    }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  float sum = 0.0f;
  if (!renorm) {
#pragma unroll
    for (int i = 0; i < kPer; ++i)
      if (lane + 32 * i < experts) sum += expf(v[i] - mx);
    sum = warp_sum(sum);
  }
  float mine_v = -INFINITY;
  int mine_i = 0;
  for (int j = 0; j < k; ++j) {
    float best = lb;
    int bi = li;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, best, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > best || (ov == best && oi < bi)) {
        best = ov;
        bi = oi;
      }
    }
    if (lane == j) {
      mine_v = best;
      mine_i = bi;
    }
    if (li == bi) {
      lb = -INFINITY;
      li = experts;
#pragma unroll
      for (int i = 0; i < kPer; ++i) {
        if (lane + 32 * i == bi) v[i] = -INFINITY;
        if (v[i] > lb) {
          lb = v[i];
          li = lane + 32 * i;
        }
      }
    }
  }
  const float w = lane < k ? expf(mine_v - mx) : 0.0f;
  const float total = warp_sum(w);
  if (lane < k) {
    ids[lane] = mine_i;
    weights[lane] = w / (renorm ? total : sum);
    if (picks != nullptr) picks[lane] = mine_i;
  }
}

template <int kPer>
__global__ void __launch_bounds__(32 * kRouteWarps) moe_route_kernel(const float *logits, int64_t ld, int tokens,
                                                                     int experts, int k, int renorm, int32_t *ids,
                                                                     float *weights) {
  const int t = blockIdx.x * kRouteWarps + (threadIdx.x >> 5);
  if (t >= tokens) return;
  route_token<kPer>(logits + static_cast<int64_t>(t) * ld, experts, k, renorm, ids + static_cast<int64_t>(t) * k,
                    weights + static_cast<int64_t>(t) * k, nullptr);
}

/*
 * plan_pairs: the plan of the expert ids pair_ids[0 .. pairs) (shared memory) by one block of 1024 threads, with the
 * shared scratch arrays counts, scan_a, scan_b (kMoeMaxExperts each); then the expert cache step when cache is given.
 * The prefix sums of the counts and slots run in registers (warp shuffles, then the 32 warp totals): two barriers.
 */
__device__ void plan_pairs(int *counts, int *scan_a, int *scan_b, int *pair_ids, int pairs, int e0, int e1, int per,
                           int max_slots, int32_t *order, int32_t *slot_expert, int32_t *slot_start,
                           int32_t *slot_count, int32_t *num_slots, const ExpertCacheDev *cache) {
  const int experts = e1 - e0;
  const int tid = threadIdx.x;
  if (tid < experts) counts[tid] = 0;
  __syncthreads();
  for (int p = tid; p < pairs; p += blockDim.x) {
    const int e = pair_ids[p];
    if (e >= e0 && e < e1) atomicAdd(&counts[e - e0], 1);
  }
  __syncthreads();
  const int c = tid < experts ? counts[tid] : 0;
  const int sl = (c + per - 1) / per;
  __shared__ int warp_a[32], warp_b[32];
  const int lane = tid & 31, warp = tid >> 5;
  int sa = c, sb = sl;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int ya = __shfl_up_sync(0xffffffffu, sa, o), yb = __shfl_up_sync(0xffffffffu, sb, o);
    if (lane >= o) {
      sa += ya;
      sb += yb;
    }
  }
  if (lane == 31) {
    warp_a[warp] = sa;
    warp_b[warp] = sb;
  }
  __syncthreads();
  if (warp == 0) {
    int wa = lane < static_cast<int>(blockDim.x >> 5) ? warp_a[lane] : 0;
    int wb = lane < static_cast<int>(blockDim.x >> 5) ? warp_b[lane] : 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int ya = __shfl_up_sync(0xffffffffu, wa, o), yb = __shfl_up_sync(0xffffffffu, wb, o);
      if (lane >= o) {
        wa += ya;
        wb += yb;
      }
    }
    warp_a[lane] = wa;
    warp_b[lane] = wb;
  }
  __syncthreads();
  if (warp > 0) {
    sa += warp_a[warp - 1];
    sb += warp_b[warp - 1];
  }
  if (tid < experts) {
    scan_a[tid] = sa;
    scan_b[tid] = sb;
  }
  if (tid < experts) {
    const int off = scan_a[tid] - c;
    const int base = scan_b[tid] - sl;
    for (int j = 0; j < sl; ++j) {
      const int s = base + j;
      if (s < max_slots) {
        slot_expert[s] = tid;
        slot_start[s] = off + j * per;
        slot_count[s] = min(per, c - j * per);
      }
    }
    counts[tid] = off;
    if (tid == experts - 1) *num_slots = min(max_slots, scan_b[tid]);
  }
  if (experts == 0 && tid == 0) *num_slots = 0;
  __syncthreads();
  for (int p = tid; p < pairs; p += blockDim.x) {
    const int e = pair_ids[p];
    if (e < e0 || e >= e1) continue;
    int rank = 0;
    for (int q = 0; q < p; ++q) rank += pair_ids[q] == e;
    order[counts[e - e0] + rank] = p;
  }
  if (cache != nullptr) {
    __syncthreads();
    expert_cache_step(*cache, c, experts, scan_a, reinterpret_cast<uint32_t *>(scan_b), counts, pair_ids);
  }
}

/*
 * moe_plan_kernel: the plan of the pairs ids[0 .. pairs) (one block of 1024 threads). With kPer > 0 it routes first
 * (seventy_moe_route_plan): warp w takes the tokens w, w + 32, ... of logits (route_token, as moe_route_kernel), and
 * the plan reads the picks from shared memory.
 */
template <int kPer>
__global__ void __launch_bounds__(1024) moe_plan_kernel(int32_t *ids, int pairs, int e0, int e1, int per,
                                                        int max_slots, int32_t *order, int32_t *slot_expert,
                                                        int32_t *slot_start, int32_t *slot_count,
                                                        int32_t *num_slots, const ExpertCacheDev *cache,
                                                        const float *logits, int64_t ld, int all_experts, int k,
                                                        int renorm, float *weights) {
  __shared__ int counts[kMoeMaxExperts];
  __shared__ int scan_a[kMoeMaxExperts];
  __shared__ int scan_b[kMoeMaxExperts];
  __shared__ int pair_ids[kMoeMaxPairs];
  const int tid = threadIdx.x;
  if constexpr (kPer > 0) {
    for (int t = tid >> 5; t * k < pairs; t += 32)
      route_token<kPer>(logits + static_cast<int64_t>(t) * ld, all_experts, k, renorm, ids + t * k, weights + t * k,
                        pair_ids + t * k);
  } else {
    for (int p = tid; p < pairs; p += blockDim.x) pair_ids[p] = ids[p];
  }
  plan_pairs(counts, scan_a, scan_b, pair_ids, pairs, e0, e1, per, max_slots, order, slot_expert, slot_start,
             slot_count, num_slots, cache);
}

/*
 * moe_route_sigmoid_plan_kernel: seventy_moe_route_sigmoid (csrc/latent_moe.cu, the same ids and weights) and
 * seventy_moe_plan in one launch. Block t (1024 threads) routes token t, one thread per expert. A pick is the 64-bit
 * number (order-preserving bits of the key) << 32 | ~id, so the larger number is the larger key and, between equal
 * keys, the lower id. Each warp sorts its 32 numbers (bitonic, in registers) and keeps its top k (k <= 16); warps
 * merge their lists pairwise (a bitonic merge of two lists in one warp) until one list remains: the k picks in
 * order. The weights add the k sigmoids in pick order as warp_sum does. The last block to finish (a counter, set
 * back to zero) plans all pairs (plan_pairs).
 *
 * The block has only as many threads as the experts need (1024 with an expert cache) and its scratch arrays are sized
 * to the call in dynamic shared memory: a block of 1024 threads at 64 registers needs a whole SM, so it waited until
 * the kernels of the other streams left one (about 12 us per MoE block in decode). The results do not depend on the
 * block size.
 */
__device__ __forceinline__ uint32_t ordered_key(float v) {
  const uint32_t u = __float_as_uint(v);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ uint64_t shfl_xor_u64(uint64_t v, int m) {
  const uint32_t lo = __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(v), m);
  const uint32_t hi = __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(v >> 32), m);
  return (static_cast<uint64_t>(hi) << 32) | lo;
}

__device__ __forceinline__ uint64_t bitonic_step(uint64_t v, int lane, int stride, bool descending) {
  const uint64_t o = shfl_xor_u64(v, stride);
  const bool lower = (lane & stride) == 0;
  return (lower == descending) ? (v > o ? v : o) : (v < o ? v : o);
}

constexpr int kRouteListK = 16;

__global__ void __launch_bounds__(1024) moe_route_sigmoid_plan_kernel(
    const float *logits, int64_t ld, int all_experts, int k, const float *bias, int bias_on_logits, int renorm,
    float eps, float scale, int32_t *ids, float *weights, int *counter, int pairs, int e0, int e1, int per,
    int max_slots, int32_t *order, int32_t *slot_expert, int32_t *slot_start, int32_t *slot_count,
    int32_t *num_slots, const ExpertCacheDev *cache, int scratch) {
  extern __shared__ uint64_t route_smem[];
  __shared__ int last;
  const int nlists = (all_experts + 31) / 32;
  uint64_t *list_base = route_smem;
  int *counts = reinterpret_cast<int *>(route_smem + 2 * nlists * kRouteListK);
  int *scan_a = counts + scratch;
  int *scan_b = scan_a + scratch;
  int *pair_ids = scan_b + scratch;
  float *sig_of = reinterpret_cast<float *>(scan_a);
  const int t = blockIdx.x;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if (warp < nlists) {
    const bool valid = tid < all_experts;
    const float x = valid ? logits[static_cast<int64_t>(t) * ld + tid] : 0.0f;
    const float sig = 1.0f / (1.0f + expf(-x));
    const float b = (valid && bias != nullptr) ? bias[tid] : 0.0f;
    uint64_t v = valid ? (static_cast<uint64_t>(ordered_key((bias_on_logits ? x : sig) + b)) << 32) |
                             static_cast<uint32_t>(~tid)
                       : 0ull;
    if (valid) sig_of[tid] = sig;
#pragma unroll
    for (int size = 2; size <= 32; size <<= 1)
#pragma unroll
      for (int stride = size >> 1; stride > 0; stride >>= 1)
        v = bitonic_step(v, lane, stride, (lane & size) == 0 || size == 32);
    if (lane < k) list_base[warp * kRouteListK + lane] = v;
  }
  __syncthreads();
  int buf = 0;
  for (int n = nlists; n > 1; n = (n + 1) / 2) {
    if (warp < (n + 1) / 2) {
      const int a = 2 * warp, b = 2 * warp + 1;
      uint64_t v = 0ull;
      const uint64_t *from = list_base + buf * nlists * kRouteListK;
      if (lane < 16) {
        if (lane < k) v = from[a * kRouteListK + lane];
      } else if (b < n && 31 - lane < k) {
        v = from[b * kRouteListK + 31 - lane];
      }
#pragma unroll
      for (int stride = 16; stride > 0; stride >>= 1) v = bitonic_step(v, lane, stride, true);
      if (lane < k) list_base[((buf ^ 1) * nlists + warp) * kRouteListK + lane] = v;
    }
    buf ^= 1;
    __syncthreads();
  }
  if (warp == 0) {
    const int id = lane < k ? static_cast<int>(~static_cast<uint32_t>(list_base[buf * nlists * kRouteListK + lane]))
                            : 0;
    const float s = lane < k ? sig_of[id] : 0.0f;
    const float total = warp_sum(s);
    if (lane < k) {
      ids[static_cast<int64_t>(t) * k + lane] = id;
      weights[static_cast<int64_t>(t) * k + lane] = (renorm ? s / (total + eps) : s) * scale;
    }
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) last = atomicAdd(counter, 1) == static_cast<int>(gridDim.x) - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  for (int p = tid; p < pairs; p += blockDim.x) pair_ids[p] = __ldcg(ids + p);
  plan_pairs(counts, scan_a, scan_b, pair_ids, pairs, e0, e1, per, max_slots, order, slot_expert, slot_start,
             slot_count, num_slots, cache);
  if (tid == 0) *counter = 0;
}

template <bool kNvfp4, int kRows, int kCols>
__global__ void __launch_bounds__(kMoeThreads) moe_gemm_kernel(
    void *out, const half *x, int row_div, const uint8_t *weight, const uint8_t *scales, const float *alpha, int n,
    int k, const int32_t *order, const int32_t *slot_expert, const int32_t *slot_start, const int32_t *slot_count,
    const int32_t *num_slots, const float *pair_weight, int compact, const int64_t *wptrs) {
  extern __shared__ __align__(16) half xs[];
  __shared__ int pair_of[kRows];
  const int s = blockIdx.y;
  if (s >= *num_slots) return;
  const int e = slot_expert[s];
  const int start = slot_start[s];
  const int count = slot_count[s];
  if (threadIdx.x < kRows) pair_of[threadIdx.x] = threadIdx.x < count ? order[start + threadIdx.x] : 0;
  __syncthreads();
  const int words = k / 8;
  for (int i = threadIdx.x; i < count * words; i += blockDim.x) {
    const int r = i / words, w = i % words;
    const int64_t xrow = (compact & 1) ? start + r : pair_of[r] / row_div;
    reinterpret_cast<uint4 *>(xs)[r * words + w] = reinterpret_cast<const uint4 *>(x + xrow * k)[w];
  }
  __syncthreads();
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int groups = k / 16;
  const int col0 = blockIdx.x * (kMoeThreads / 32) * kCols + warp * kCols;
  float acc[kRows][kCols];
#pragma unroll
  for (int r = 0; r < kRows; ++r)
#pragma unroll
    for (int c = 0; c < kCols; ++c) acc[r][c] = 0.0f;
  const int64_t row0 = static_cast<int64_t>(e) * n + col0;
  const half *wexp = wptrs != nullptr ? reinterpret_cast<const half *>(wptrs[e])
                                      : reinterpret_cast<const half *>(weight) + static_cast<int64_t>(e) * n * k;
  for (int g = lane; g < groups; g += 32) {
    if (kNvfp4) {
      uint2 codes[kCols];
      float sc[kCols];
#pragma unroll
      for (int c = 0; c < kCols; ++c) {
        const bool ok = col0 + c < n;
        codes[c] = ok ? reinterpret_cast<const uint2 *>(weight + (row0 + c) * (k / 2))[g] : make_uint2(0, 0);
        sc[c] = ok ? e4m3_to_float(scales[(row0 + c) * groups + g]) * 16384.0f : 0.0f;
      }
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        if (r >= count) break;
        const half *xr = xs + r * k + g * 16;
        float xv[16];
#pragma unroll
        for (int q = 0; q < 16; ++q) xv[q] = __half2float(xr[q]);
#pragma unroll
        for (int c = 0; c < kCols; ++c) {
          float sum = 0.0f;
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t word = h ? codes[c].y : codes[c].x;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const uint32_t bits = code_pair_to_half2(word << (12 - 4 * j));
              const float2 f = __half22float2(*reinterpret_cast<const half2 *>(&bits));
              sum = fmaf(xv[8 * h + j], f.x, sum);
              sum = fmaf(xv[8 * h + j + 4], f.y, sum);
            }
          }
          acc[r][c] = fmaf(sum, sc[c], acc[r][c]);
        }
      }
    } else {
      uint4 a[kCols], b[kCols];
#pragma unroll
      for (int c = 0; c < kCols; ++c) {
        a[c] = b[c] = make_uint4(0, 0, 0, 0);
        if (col0 + c < n) {
          const uint4 *src = reinterpret_cast<const uint4 *>(wexp + static_cast<int64_t>(col0 + c) * k) + 2 * g;
          a[c] = src[0];
          b[c] = src[1];
        }
      }
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        if (r >= count) break;
        const half2 *xr = reinterpret_cast<const half2 *>(xs + r * k + g * 16);
#pragma unroll
        for (int c = 0; c < kCols; ++c) {
          const half2 *ha = reinterpret_cast<const half2 *>(&a[c]);
          const half2 *hb = reinterpret_cast<const half2 *>(&b[c]);
          float sum = 0.0f;
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const float2 xa = __half22float2(xr[q]), xb = __half22float2(xr[4 + q]);
            const float2 fa = __half22float2(ha[q]), fb = __half22float2(hb[q]);
            sum = fmaf(xa.x, fa.x, fmaf(xa.y, fa.y, sum));
            sum = fmaf(xb.x, fb.x, fmaf(xb.y, fb.y, sum));
          }
          acc[r][c] += sum;
        }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    if (r >= count) break;
    const int p = pair_of[r];
    const int64_t orow = (compact & 2) ? start + r : p;
#pragma unroll
    for (int c = 0; c < kCols; ++c) {
      const float v = warp_sum(acc[r][c]);
      const int col = col0 + c;
      if (lane == c && col < n) {
        const float a = kNvfp4 ? alpha[row0 + c] : 1.0f;
        if (pair_weight != nullptr) {
          static_cast<float *>(out)[orow * n + col] = v * a * pair_weight[p];
        } else {
          static_cast<half *>(out)[orow * n + col] = __float2half_rn(v * a);
        }
      }
    }
  }
}

/*
 * moe_finish_kernel: out[t] = fp16(sigmoid(gate[t]) * shared[t] + the sum, in pick order, of y over the token's
 * picks whose expert is local (e0 <= id < e1), y row rows[pair] or pair); y rows of other picks are not read.
 */
__global__ void moe_finish_kernel(half *out, const float *y, const int32_t *ids, const int32_t *rows, int e0, int e1,
                                  int k, const half *shared, const float *gate, int64_t gate_ld, int dim) {
  const int t = blockIdx.y;
  const int j = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
  if (j >= dim) return;
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (shared != nullptr) {
    const float g = 1.0f / (1.0f + expf(-gate[static_cast<int64_t>(t) * gate_ld]));
    const half2 *sh = reinterpret_cast<const half2 *>(shared + static_cast<int64_t>(t) * dim + j);
    const float2 a = __half22float2(sh[0]), b = __half22float2(sh[1]);
    acc = make_float4(a.x * g, a.y * g, b.x * g, b.y * g);
  }
  for (int i = 0; i < k; ++i) {
    const int64_t pair = static_cast<int64_t>(t) * k + i;
    const int id = ids[pair];
    if (id < e0 || id >= e1) continue;
    const int64_t row = rows != nullptr ? rows[pair] : pair;
    const float4 v = *reinterpret_cast<const float4 *>(y + row * dim + j);
    acc.x += v.x;
    acc.y += v.y;
    acc.z += v.z;
    acc.w += v.w;
  }
  half2 *o = reinterpret_cast<half2 *>(out + static_cast<int64_t>(t) * dim + j);
  o[0] = __floats2half2_rn(acc.x, acc.y);
  o[1] = __floats2half2_rn(acc.z, acc.w);
}

/*
 * moe_finish_norm_kernel: moe_finish_kernel, then rms_norm_kernel (csrc/norm.cu) with a residual, for one token per
 * block, with the same roundings and sums: the token's local picks (their y rows, in pick order; one lane of the first
 * warp per pick) go to shared memory first, and the rows of 8 picks load before their sums (in pick order); thread i
 * takes the value pairs i, i + blockDim.x, ... (as rms_norm_kernel); s = fp16(fp16(MoE output) + residual) goes to
 * residual_out (may be residual), out = fp16(s / rms(s) * weight).
 */
template <int kPairs>
__global__ void __launch_bounds__(256) moe_finish_norm_kernel(half2 *out, half2 *residual_out, const half2 *residual,
                                                              const float *__restrict__ y,
                                                              const int32_t *__restrict__ ids,
                                                              const int32_t *__restrict__ rows, int e0, int e1, int k,
                                                              const half *__restrict__ shared,
                                                              const float *__restrict__ gate, int64_t gate_ld, int dim,
                                                              const float2 *__restrict__ weight, float eps) {
  __shared__ float scratch[32];
  __shared__ const float2 *picks[16];
  __shared__ int count;
  const int t = blockIdx.x, pairs = dim / 2;
  if (threadIdx.x < 32) {
    const int lane = threadIdx.x;
    const int64_t pair = static_cast<int64_t>(t) * k + lane;
    const int id = lane < k ? ids[pair] : -1;
    const bool local = lane < k && id >= e0 && id < e1;
    const unsigned mask = __ballot_sync(0xffffffffu, local);
    if (local)
      picks[__popc(mask & ((1u << lane) - 1u))] =
          reinterpret_cast<const float2 *>(y + (rows != nullptr ? rows[pair] : pair) * dim);
    if (lane == 0) count = __popc(mask);
  }
  const float g = shared != nullptr ? 1.0f / (1.0f + expf(-gate[static_cast<int64_t>(t) * gate_ld])) : 0.0f;
  const half2 *sh = reinterpret_cast<const half2 *>(shared + static_cast<int64_t>(t) * dim);
  const half2 *rr = residual + static_cast<int64_t>(t) * pairs;
  half2 *ro = residual_out + static_cast<int64_t>(t) * pairs;
  __syncthreads();
  const int n = count;
  float2 acc[kPairs];
#pragma unroll
  for (int u = 0; u < kPairs; ++u) {
    const int i = threadIdx.x + u * blockDim.x;
    acc[u] = make_float2(0.0f, 0.0f);
    if (i < pairs && shared != nullptr) {
      const float2 a = __half22float2(sh[i]);
      acc[u] = make_float2(a.x * g, a.y * g);
    }
  }
  for (int j0 = 0; j0 < n; j0 += 8) {
    float2 v[8][kPairs];
#pragma unroll
    for (int jj = 0; jj < 8; ++jj) {
      const float2 *yr = j0 + jj < n ? picks[j0 + jj] : nullptr;
#pragma unroll
      for (int u = 0; u < kPairs; ++u) {
        const int i = threadIdx.x + u * blockDim.x;
        v[jj][u] = yr != nullptr && i < pairs ? yr[i] : make_float2(0.0f, 0.0f);
      }
    }
#pragma unroll
    for (int jj = 0; jj < 8; ++jj) {
      if (j0 + jj >= n) break;
#pragma unroll
      for (int u = 0; u < kPairs; ++u) {
        acc[u].x += v[jj][u].x;
        acc[u].y += v[jj][u].y;
      }
    }
  }
  float sumsq = 0.0f;
  float2 sv[kPairs];
#pragma unroll
  for (int u = 0; u < kPairs; ++u) {
    const int i = threadIdx.x + u * blockDim.x;
    if (i >= pairs) continue;
    const float2 a = __half22float2(__floats2half2_rn(acc[u].x, acc[u].y));
    const float2 b = __half22float2(rr[i]);
    const half2 s2 = __floats2half2_rn(a.x + b.x, a.y + b.y);
    ro[i] = s2;
    sv[u] = __half22float2(s2);
    sumsq += sv[u].x * sv[u].x + sv[u].y * sv[u].y;
  }
  const float total = block_sum(sumsq, scratch);
  const float inv_rms = 1.0f / sqrtf(total * (1.0f / static_cast<float>(dim)) + eps);
  half2 *outr = out + static_cast<int64_t>(t) * pairs;
#pragma unroll
  for (int u = 0; u < kPairs; ++u) {
    const int i = threadIdx.x + u * blockDim.x;
    if (i >= pairs) continue;
    const float2 w = weight[i];
    outr[i] = __floats2half2_rn(sv[u].x * inv_rms * w.x, sv[u].y * inv_rms * w.y);
  }
}

}  // namespace
}  // namespace seventy

SEVENTY_API int seventy_moe_plan(const int32_t *ids, int pairs, int e0, int e1, int per, int max_slots,
                                 int32_t *order, int32_t *slot_expert, int32_t *slot_start, int32_t *slot_count,
                                 int32_t *num_slots, cudaStream_t stream) {
  using namespace seventy;
  if (ids == nullptr || order == nullptr || slot_expert == nullptr || slot_start == nullptr || slot_count == nullptr ||
      num_slots == nullptr || pairs < 0 || pairs > kMoeMaxPairs || e1 < e0 || e1 - e0 > kMoeMaxExperts || per < 1 ||
      per > kMoeMaxRows || max_slots < 1)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  moe_plan_kernel<0><<<1, 1024, 0, stream>>>(const_cast<int32_t *>(ids), pairs, e0, e1, per, max_slots, order,
                                             slot_expert, slot_start, slot_count, num_slots, nullptr, nullptr, 0, 0,
                                             1, 0, nullptr);
  return launch_status();
}

SEVENTY_API int64_t seventy_expert_cache_bytes() { return sizeof(seventy::ExpertCacheDev); }

SEVENTY_API int seventy_expert_prefetch_request(const void *cache, cudaStream_t stream) {
  using namespace seventy;
  if (cache == nullptr) return SEVENTY_ERR_INVALID_ARGUMENT;
  expert_prefetch_request_kernel<<<1, 1, 0, stream>>>(static_cast<const ExpertCacheDev *>(cache));
  return launch_status();
}

SEVENTY_API int seventy_expert_prefetch(const float *logits, int64_t ld, int rows, int experts, int e0, int e1,
                                        int top, int count, const void *cache, cudaStream_t stream) {
  using namespace seventy;
  if (logits == nullptr || cache == nullptr || rows < 1 || rows > kPrefetchRows || experts < 1 ||
      experts > kMoeMaxExperts || ld < experts || e0 < 0 || e1 <= e0 || e1 > experts || top < 1 || count < 0 ||
      count > kMaxStage)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  expert_prefetch_kernel<<<1, 1024, 0, stream>>>(logits, ld, rows, experts, e0, e1, top, count,
                                                 static_cast<const ExpertCacheDev *>(cache));
  return launch_status();
}

SEVENTY_API int seventy_moe_plan_cached(const int32_t *ids, int pairs, int e0, int e1, int per, int max_slots,
                                        int32_t *order, int32_t *slot_expert, int32_t *slot_start,
                                        int32_t *slot_count, int32_t *num_slots, const void *cache, int pool,
                                        cudaStream_t stream) {
  using namespace seventy;
  if (ids == nullptr || order == nullptr || slot_expert == nullptr || slot_start == nullptr || slot_count == nullptr ||
      num_slots == nullptr || cache == nullptr || pairs < 0 || pairs > kMoeMaxPairs || e1 < e0 ||
      e1 - e0 > kMoeMaxExperts || per < 1 || per > kMoeMaxRows || max_slots < 1 || pool < 0 || pool > kMoeMaxPool)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  moe_plan_kernel<0><<<1, 1024, 0, stream>>>(const_cast<int32_t *>(ids), pairs, e0, e1, per, max_slots, order,
                                             slot_expert, slot_start, slot_count, num_slots,
                                             static_cast<const ExpertCacheDev *>(cache), nullptr, 0, 0, 1, 0, nullptr);
  return launch_status();
}

SEVENTY_API int seventy_moe_route_plan(const float *logits, int64_t ld, int tokens, int experts, int k, int renorm,
                                       int32_t *ids, float *weights, int e0, int e1, int per, int max_slots,
                                       int32_t *order, int32_t *slot_expert, int32_t *slot_start, int32_t *slot_count,
                                       int32_t *num_slots, const void *cache, int pool, cudaStream_t stream) {
  using namespace seventy;
  const int pairs = tokens * k;
  if (logits == nullptr || ids == nullptr || weights == nullptr || order == nullptr || slot_expert == nullptr ||
      slot_start == nullptr || slot_count == nullptr || num_slots == nullptr || tokens < 0 || experts < 1 ||
      experts > kMoeMaxExperts || k < 1 || k > 16 || k > experts || ld < experts || pairs > kMoeMaxPairs || e1 < e0 ||
      e1 - e0 > kMoeMaxExperts || per < 1 || per > kMoeMaxRows || max_slots < 1 || pool < 0 || pool > kMoeMaxPool ||
      (cache == nullptr && pool != 0))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  const auto *c = static_cast<const ExpertCacheDev *>(cache);
  if (experts <= 256)
    moe_plan_kernel<8><<<1, 1024, 0, stream>>>(ids, pairs, e0, e1, per, max_slots, order, slot_expert, slot_start,
                                               slot_count, num_slots, c, logits, ld, experts, k, renorm, weights);
  else if (experts <= 512)
    moe_plan_kernel<16><<<1, 1024, 0, stream>>>(ids, pairs, e0, e1, per, max_slots, order, slot_expert, slot_start,
                                                slot_count, num_slots, c, logits, ld, experts, k, renorm, weights);
  else
    moe_plan_kernel<32><<<1, 1024, 0, stream>>>(ids, pairs, e0, e1, per, max_slots, order, slot_expert, slot_start,
                                                slot_count, num_slots, c, logits, ld, experts, k, renorm, weights);
  return launch_status();
}

SEVENTY_API int seventy_moe_route_sigmoid_plan(const float *logits, int64_t ld, int tokens, int experts, int k,
                                               const float *bias, int bias_on_logits, int renorm, float eps,
                                               float scale, int32_t *ids, float *weights, int *counter, int e0,
                                               int e1, int per, int max_slots, int32_t *order, int32_t *slot_expert,
                                               int32_t *slot_start, int32_t *slot_count, int32_t *num_slots,
                                               const void *cache, int pool, cudaStream_t stream) {
  using namespace seventy;
  const int pairs = tokens * k;
  if (logits == nullptr || ids == nullptr || weights == nullptr || counter == nullptr || order == nullptr ||
      slot_expert == nullptr || slot_start == nullptr || slot_count == nullptr || num_slots == nullptr ||
      tokens < 1 || experts < 1 || experts > kMoeMaxExperts || k < 1 || k > kRouteListK || k > experts ||
      ld < experts ||
      pairs > kMoeMaxPairs || e1 < e0 || e1 - e0 > kMoeMaxExperts || per < 1 || per > kMoeMaxRows ||
      max_slots < 1 || pool < 0 || pool > kMoeMaxPool || (cache == nullptr && pool != 0))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  const int widest = experts > e1 - e0 ? experts : e1 - e0;
  const int scratch = ((widest > pool ? widest : pool) + 31) / 32 * 32;
  const int threads = pool > 0 ? 1024 : scratch;
  const size_t bytes = 2 * ((experts + 31) / 32) * kRouteListK * sizeof(uint64_t) +
                       (3 * static_cast<size_t>(scratch) + pairs) * sizeof(int);
  moe_route_sigmoid_plan_kernel<<<tokens, threads, bytes, stream>>>(
      logits, ld, experts, k, bias, bias_on_logits, renorm, eps, scale, ids, weights, counter, pairs, e0, e1, per,
      max_slots, order, slot_expert, slot_start, slot_count, num_slots, static_cast<const ExpertCacheDev *>(cache),
      scratch);
  return launch_status();
}

SEVENTY_API int seventy_moe_gemm_ptrs(void *out, const void *x, int row_div, const void *weight, const void *scales,
                                      const float *alpha, int nvfp4, int n, int k, const int32_t *order,
                                      const int32_t *slot_expert, const int32_t *slot_start, const int32_t *slot_count,
                                      const int32_t *num_slots, int max_slots, int rows, const float *pair_weight,
                                      int compact, const void *wptrs, cudaStream_t stream) {
  using namespace seventy;
  if (out == nullptr || x == nullptr || (weight == nullptr && wptrs == nullptr) || order == nullptr || n <= 0 ||
      k <= 0 || k % 16 || row_div < 1 || max_slots < 1 || (nvfp4 && (scales == nullptr || alpha == nullptr)) ||
      (nvfp4 && wptrs != nullptr))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  const auto *wp = static_cast<const int64_t *>(wptrs);
  if (!aligned(x, 16) || !aligned(weight, 16)) return SEVENTY_ERR_MISALIGNED;
  const size_t smem = static_cast<size_t>(rows) * k * sizeof(half);
  if (smem > 48 * 1024) return SEVENTY_ERR_INVALID_ARGUMENT;
  const char *env = getenv("SEVENTY_MOE_COLS");
  const int cols = env != nullptr && env[0] >= '1' && env[0] <= '9' && env[1] == 0 ? env[0] - '0' : kMoeWarpCols;
  const int per_block = (kMoeThreads / 32) * cols;
  const dim3 grid((n + per_block - 1) / per_block, max_slots);
  const auto *xh = static_cast<const half *>(x);
  const auto *w = static_cast<const uint8_t *>(weight);
  const auto *sc = static_cast<const uint8_t *>(scales);
#define SEVENTY_MOE_LAUNCH(NV, R, C)                                                                              \
  moe_gemm_kernel<NV, R, C><<<grid, kMoeThreads, smem, stream>>>(out, xh, row_div, w, sc, alpha, n, k, order,      \
                                                                   slot_expert, slot_start, slot_count, num_slots, \
                                                                   pair_weight, compact, wp)
  if (rows != 2 && rows != 4 && rows != 8) return SEVENTY_ERR_INVALID_ARGUMENT;
  if (cols != 2 && cols != 4 && cols != 8) return SEVENTY_ERR_INVALID_ARGUMENT;
#define SEVENTY_MOE_COLS(NV, R)                 \
  if (cols == 2) SEVENTY_MOE_LAUNCH(NV, R, 2); \
  else if (cols == 4) SEVENTY_MOE_LAUNCH(NV, R, 4); \
  else SEVENTY_MOE_LAUNCH(NV, R, 8)
  if (nvfp4) {
    if (rows == 2) { SEVENTY_MOE_COLS(true, 2); }
    else if (rows == 4) { SEVENTY_MOE_COLS(true, 4); }
    else { SEVENTY_MOE_COLS(true, 8); }
  } else {
    if (rows == 2) { SEVENTY_MOE_COLS(false, 2); }
    else if (rows == 4) { SEVENTY_MOE_COLS(false, 4); }
    else { SEVENTY_MOE_COLS(false, 8); }
  }
#undef SEVENTY_MOE_COLS
#undef SEVENTY_MOE_LAUNCH
  return launch_status();
}

SEVENTY_API int seventy_moe_gemm(void *out, const void *x, int row_div, const void *weight, const void *scales,
                                 const float *alpha, int nvfp4, int n, int k, const int32_t *order,
                                 const int32_t *slot_expert, const int32_t *slot_start, const int32_t *slot_count,
                                 const int32_t *num_slots, int max_slots, int rows, const float *pair_weight,
                                 int compact, cudaStream_t stream) {
  return seventy_moe_gemm_ptrs(out, x, row_div, weight, scales, alpha, nvfp4, n, k, order, slot_expert, slot_start,
                               slot_count, num_slots, max_slots, rows, pair_weight, compact, nullptr, stream);
}

SEVENTY_API int seventy_moe_route(const float *logits, int64_t ld, int tokens, int experts, int k, int renorm,
                                  int32_t *ids, float *weights, cudaStream_t stream) {
  using namespace seventy;
  if (logits == nullptr || ids == nullptr || weights == nullptr || tokens < 0 || experts < 1 ||
      experts > kMoeMaxExperts || k < 1 || k > 16 || k > experts || ld < experts)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (tokens == 0) return SEVENTY_OK;
  const dim3 grid((tokens + kRouteWarps - 1) / kRouteWarps);
  if (experts <= 256)
    moe_route_kernel<8><<<grid, 32 * kRouteWarps, 0, stream>>>(logits, ld, tokens, experts, k, renorm, ids, weights);
  else if (experts <= 512)
    moe_route_kernel<16><<<grid, 32 * kRouteWarps, 0, stream>>>(logits, ld, tokens, experts, k, renorm, ids, weights);
  else
    moe_route_kernel<32><<<grid, 32 * kRouteWarps, 0, stream>>>(logits, ld, tokens, experts, k, renorm, ids, weights);
  return launch_status();
}

/* seventy_moe_finish, then seventy_rms_norm of its output with residual and weight (FP32 [dim]), in one launch with
   the same result: out = the normed rows, residual_out (may be residual) = the MoE output plus residual. */
SEVENTY_API int seventy_moe_finish_norm(void *out, void *residual_out, const void *residual, const float *y,
                                        const int32_t *ids,
                                        const int32_t *rows, int tokens, int k, int e0, int e1, const void *shared,
                                        const float *gate, int64_t gate_ld, int dim, const float *weight, float eps,
                                        cudaStream_t stream) {
  using namespace seventy;
  if (out == nullptr || residual_out == nullptr || residual == nullptr || y == nullptr || ids == nullptr ||
      weight == nullptr || tokens < 0 ||
      k < 1 || dim <= 0 || dim % 4 || (shared != nullptr && gate == nullptr))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (!aligned(out, 4) || !aligned(residual_out, 4) || !aligned(residual, 4) || !aligned(y, 8) || !aligned(weight, 8) ||
      (shared != nullptr && !aligned(shared, 4)))
    return SEVENTY_ERR_MISALIGNED;
  if (tokens == 0) return SEVENTY_OK;
  const int pairs = dim / 2;
  const int threads = min(256, (pairs + 31) / 32 * 32);
  if (pairs > 8 * threads || k > 16) return SEVENTY_ERR_INVALID_ARGUMENT;
  if (moe_finish_norm_split(static_cast<half2 *>(out), static_cast<half2 *>(residual_out),
                            static_cast<const half2 *>(residual), y, ids, rows, tokens, k, e0, e1,
                            static_cast<const half *>(shared), gate, gate_ld, dim,
                            reinterpret_cast<const float2 *>(weight), eps, threads, stream) == 0)
    return launch_status();
  const auto kernel = pairs <= threads ? moe_finish_norm_kernel<1> : pairs <= 2 * threads ? moe_finish_norm_kernel<2>
                      : pairs <= 4 * threads ? moe_finish_norm_kernel<4> : moe_finish_norm_kernel<8>;
  kernel<<<tokens, threads, 0, stream>>>(
      static_cast<half2 *>(out), static_cast<half2 *>(residual_out), static_cast<const half2 *>(residual), y, ids,
      rows, e0, e1, k,
      static_cast<const half *>(shared), gate, gate_ld, dim, reinterpret_cast<const float2 *>(weight), eps);
  return launch_status();
}

SEVENTY_API int seventy_moe_finish(void *out, const float *y, const int32_t *ids, const int32_t *rows, int tokens,
                                   int k, int e0, int e1, const void *shared, const float *gate, int64_t gate_ld,
                                   int dim, cudaStream_t stream) {
  using namespace seventy;
  if (out == nullptr || y == nullptr || ids == nullptr || tokens < 0 || k < 1 || dim % 4 ||
      (shared != nullptr && gate == nullptr))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (tokens == 0) return SEVENTY_OK;
  const dim3 grid((dim / 4 + 127) / 128, tokens);
  moe_finish_kernel<<<grid, 128, 0, stream>>>(static_cast<half *>(out), y, ids, rows, e0, e1, k,
                                              static_cast<const half *>(shared), gate, gate_ld, dim);
  return launch_status();
}
