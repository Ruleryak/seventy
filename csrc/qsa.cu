#include "common.cuh"

#include <cfloat>
#include <cstdlib>
#include <cstring>

/*
 * Qwen Sparse Attention (Qwen4-Exp) for the attention layers of a step, all on the GPU (CUDA graphs).
 *
 * A sequence's keys go in blocks of `compress` (c) tokens. The indexer has `heads` query heads and one key head of
 * kIdx values. qsa_pool: for every new token that completes a block (position p with (p + 1) % c == 0), the
 * block's key = RMS norm (weight already 1 + w) of the mean of its c raw indexer keys (FP16), rounded to FP16,
 * rotated (multimodal rotary on the first rotary_dim values, cos and sin times rope_scale) at the block's first
 * position (cache positions), into
 * the pooled cache [blocks, block_size / c, kIdx] at that position's block and offset. Raw keys are not kept per
 * token: the step's own come from raw [tokens, kIdx], older ones from the sequence's ring (ring [slots, ring_len,
 * kIdx], position p at p % ring_len). After the pooling, the ring takes the step's last ring_len raw keys. With
 * ring_len >= c + the rows of a verify step, a block that a rejected draft completed is pooled again from the
 * right keys when its real last token comes.
 *
 * qsa_index_prep: from the indexer projection qk FP32 [tokens, (heads + 1) * kIdx], the normed, rotated queries (FP16
 * [tokens, heads, kIdx]) and the raw keys (FP16, into idx_cache at each token's slot, or at row t with kv_slots
 * NULL).
 *
 * seventy_qsa_select_scores: qsa_select from scores that the caller computed (row lt of scores for query row row0 + lt,
 * block j at column j; only the row's visible complete blocks are read).
 *
 * qsa_score, qsa_select and qsa_attention take the rows row0 .. row0 + tokens - 1 of the step (their q, scores,
 * sel and outputs hold only those).
 * qsa_score: for every query row whose sequence has more than `top` complete blocks visible, the score of each
 * visible complete block j: sum over heads of relu(q_h . key_j) / sqrt(kIdx), into scores [rows, ld].
 * qsa_select: the positions [rows, width = top * c + c - 1] (-1: none) that a query attends to: all its visible
 * positions while they have no more than `top` complete blocks; else the positions of its `top` best blocks (ties:
 * the lower block) and of its unfinished last block.
 * qsa_attention: attention of each query row over its selected positions (one block per split, row and KV head; the
 * group's query heads, at most 32, share the row's positions; split s takes the entries s * ceil(width / splits)
 * onward of the row's sel), with partial outputs for attention_combine in csrc/attention.cu
 * (seventy_decode_attention's workspace layout with one token per row). With a split KV cache (kv_split ranks share
 * the KV head, seventy_attn_prep_split), the rank takes the entries e with e % kv_split == kv_part (sel entry e
 * holds a position p with p % compress == e % compress, so with compress % kv_split == 0 these are the positions of
 * its tokens) and reads them at row slot / kv_split; the parts of the ranks then merge (seventy_attention_partial,
 * seventy_attention_merge, or seventy_ar_attn_merge over peer-to-peer memory).
 */

namespace seventy {
namespace {

constexpr int kIdx = 128;
constexpr int kHeadD = 256;

__device__ __forceinline__ int seq_of(const int *query_start, int num_seqs, int t) {
  int b = 0;
  while (b + 1 < num_seqs && query_start[b + 1] <= t) ++b;
  return b;
}

/* kRows: k_norm holds one weight of kIdx values per row of a table, and norm_rows[t] is the table row of token t (LoRA
 * copies of the indexer's key norm, applied per adapter mix); else one weight for every token. */
template <bool kRows>
__global__ void __launch_bounds__(kIdx) qsa_pool_kernel(half *pooled, const half *raw, const half *ring, int ring_len,
                                                        const int *state_slots, const int *positions,
                                                        const int *block_tables, int table_width,
                                                        const int *query_start, const int *context_lens,
                                                        int num_seqs, const float *k_norm, const int *norm_rows,
                                                        const float *inv_freq, float rope_scale, int s1, int s2,
                                                        int rotary_dim, int c, int block_size, float eps) {
  __shared__ float scratch[32];
  __shared__ float vals[kIdx];
  const int t = blockIdx.x, d = threadIdx.x;
  const int b = seq_of(query_start, num_seqs, t);
  const int ctx = context_lens[b];
  const int p = ctx + (t - query_start[b]);
  if ((p + 1) % c) return;
  const int j0 = p + 1 - c;
  const int *table = block_tables + static_cast<int64_t>(b) * table_width;
  const half *mine = ring + static_cast<int64_t>(state_slots[b]) * ring_len * kIdx;
  float sum = 0.0f;
  for (int i = 0; i < c; ++i) {
    const int pos = j0 + i;
    const half key = pos >= ctx ? raw[static_cast<int64_t>(query_start[b] + pos - ctx) * kIdx + d]
                                : mine[static_cast<int64_t>(pos % ring_len) * kIdx + d];
    sum += __half2float(key);
  }
  const float mean = __half2float(__float2half_rn(sum / c));
  const float ss = block_sum(mean * mean, scratch);
  const float *norm = kRows ? k_norm + static_cast<int64_t>(norm_rows[t]) * kIdx : k_norm;
  vals[d] = __half2float(__float2half_rn(mean * rsqrtf(ss / kIdx + eps) * norm[d]));
  __syncthreads();
  const int half_rot = rotary_dim / 2;
  const int64_t slot0 = static_cast<int64_t>(table[j0 / block_size]) * block_size + j0 % block_size;
  float r = vals[d];
  if (d < rotary_dim) {
    const int i = d < half_rot ? d : d - half_rot;
    int axis = 0;
    if (i % 3 == 1 && i < 3 * s1) axis = 1;
    if (i % 3 == 2 && i < 3 * s2) axis = 2;
    const float pos = static_cast<float>(positions[slot0 * 3 + axis]);
    float sn, cs;
    sincosf(pos * inv_freq[i], &sn, &cs);
    sn *= rope_scale;
    cs *= rope_scale;
    r = d < half_rot ? vals[d] * cs - vals[d + half_rot] * sn : vals[d] * cs + vals[d - half_rot] * sn;
  }
  const int per_block = block_size / c;
  const int64_t out = (static_cast<int64_t>(table[j0 / block_size]) * per_block + (j0 % block_size) / c) * kIdx;
  pooled[out + d] = __float2half_rn(r);
}

__global__ void __launch_bounds__(kIdx) qsa_ring_kernel(half *ring, int ring_len, const half *raw,
                                                        const int *state_slots, const int *query_start,
                                                        const int *context_lens) {
  const int b = blockIdx.y, d = threadIdx.x;
  const int q0 = query_start[b], len = query_start[b + 1] - q0;
  if (len <= 0) return;
  const int ctx = context_lens[b];
  half *mine = ring + static_cast<int64_t>(state_slots[b]) * ring_len * kIdx;
  for (int i = max(0, len - ring_len) + blockIdx.x; i < len; i += gridDim.x) {
    const int pos = ctx + i;
    mine[static_cast<int64_t>(pos % ring_len) * kIdx + d] = raw[static_cast<int64_t>(q0 + i) * kIdx + d];
  }
}

__global__ void __launch_bounds__(128) qsa_score_kernel(float *scores, int ld, const half *q, int heads,
                                                        const half *pooled, const int *block_tables, int table_width,
                                                        const int *query_start, const int *context_lens,
                                                        int num_seqs, int c, int top, int block_size, int row0) {
  __shared__ float qs[8][kIdx];
  const int lt = blockIdx.x, t = row0 + lt;
  const int b = seq_of(query_start, num_seqs, t);
  const int visible = context_lens[b] + (t - query_start[b]) + 1;
  const int nb = visible / c;
  if (nb <= top) return;
  for (int e = threadIdx.x; e < heads * kIdx; e += blockDim.x)
    qs[e / kIdx][e % kIdx] = __half2float(q[static_cast<int64_t>(lt) * heads * kIdx + e]);
  __syncthreads();
  const int j = blockIdx.y * blockDim.x + threadIdx.x;
  if (j >= nb) return;
  const int pos = j * c;
  const int per_block = block_size / c;
  const int *table = block_tables + static_cast<int64_t>(b) * table_width;
  const half *key =
      pooled + (static_cast<int64_t>(table[pos / block_size]) * per_block + (pos % block_size) / c) * kIdx;
  float kf[kIdx];
#pragma unroll
  for (int x = 0; x < kIdx; x += 8) {
    const uint4 raw = *reinterpret_cast<const uint4 *>(key + x);
    const half2 *h = reinterpret_cast<const half2 *>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __half22float2(h[i]);
      kf[x + 2 * i] = f.x;
      kf[x + 2 * i + 1] = f.y;
    }
  }
  float total = 0.0f;
  for (int h = 0; h < heads; ++h) {
    float dot = 0.0f;
#pragma unroll
    for (int x = 0; x < kIdx; ++x) dot = fmaf(qs[h][x], kf[x], dot);
    total += fmaxf(dot, 0.0f);
  }
  scores[static_cast<int64_t>(lt) * ld + j] = total * rsqrtf(static_cast<float>(kIdx));
}

__device__ __forceinline__ uint32_t order_key(float v) {
  const uint32_t u = __float_as_uint(v);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

/*
 * qsa_select_kernel: one block of kSelThreads threads per query row. Past the budget, the row's `top` best blocks come
 * from an exact selection over the scores as ordered 32-bit keys (order_key): thr is the key of the top-th best block,
 * the better blocks (key > thr) take the slots 0 .. total_gt - 1 in ascending block order and the first top - total_gt
 * blocks with key == thr take the next slots in ascending block order (ties: the lower block).
 * Usual path (4 * top <= kSelCand): a lower bound lo comes from kSelSamples keys at even steps over the row (the key of
 * rank about 3 * top * kSelSamples / nb); one pass over the row keeps the keys >= lo and their blocks in ascending
 * block order in shared memory (all keys when nb <= kSelCand). When at least top and at most kSelCand keys pass, they
 * hold every selected block: thr comes from a radix select of 4 x 8 bits in shared memory and the slots from the
 * kept order. Else (the bound missed, or many equal keys): a histogram pass of the high 12 bits, the low 20 bits from
 * the keys of the chosen bin (in shared memory, or 2 more row passes of 10 bits when the bin holds more than kSelCand
 * keys), then a pass that writes the slots. Row passes read aligned float4 vectors with loads in flight ahead of use,
 * and a warp adds to a histogram bin once (__match_any_sync), so that the time follows the memory bandwidth and not
 * the place of the scores in memory.
 */
constexpr int kSelThreads = 1024;
constexpr int kSelWarps = kSelThreads / 32;
constexpr int kSelHigh = 4096;
constexpr int kSelLow = 1024;
constexpr int kSelCand = 4096;
constexpr int kSelSamples = 4096;
constexpr int kSelUnroll = 4;

__device__ __forceinline__ void sel_count(int *hist, uint32_t bin, bool on) {
  const unsigned active = __ballot_sync(0xffffffffu, on);
  if (!on) return;
  const unsigned peers = __match_any_sync(active, bin);
  if ((threadIdx.x & 31) == __ffs(peers) - 1) atomicAdd(&hist[bin], __popc(peers));
}

/*
 * sel_excl: the exclusive prefix sum of x over the threads of the block (thread order) and the block total (*total),
 * with one barrier. ws: 2 x kSelWarps ints; buf: 0 or 1, the other one than at the call before.
 */
__device__ __forceinline__ int sel_excl(int x, int *ws, int buf, int *total) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int incl = x;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += y;
  }
  if (lane == 31) ws[buf * kSelWarps + warp] = incl;
  __syncthreads();
  int w = ws[buf * kSelWarps + lane];
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, w, o);
    if (lane >= o) w += y;
  }
  const int before = __shfl_sync(0xffffffffu, w, (warp + 31) & 31);
  *total = __shfl_sync(0xffffffffu, w, 31);
  return (warp ? before : 0) + incl - x;
}

/*
 * sel_digit: the highest bin d of hist[0 .. bins) for which the count of bin d and of all higher bins reaches need
 * (1 <= need <= the count of all bins): into *digit, and the count of the higher bins into *above. Ends with a
 * barrier.
 */
__device__ void sel_digit(const int *hist, int bins, int need, int *ws, int *digit, int *above) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int per = (bins + kSelThreads - 1) / kSelThreads;
  int own = 0;
  for (int i = 0; i < per; ++i)
    if (tid * per + i < bins) own += hist[tid * per + i];
  int suf = own;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int x = __shfl_down_sync(0xffffffffu, suf, o);
    if (lane + o < 32) suf += x;
  }
  if (lane == 0) ws[warp] = suf;
  __syncthreads();
  for (int w = warp + 1; w < kSelWarps; ++w) suf += ws[w];
  const int after = suf - own;
  if (suf >= need && after < need) {
    int acc = after, d = min(bins - 1, tid * per + per - 1);
    for (; d > tid * per; --d) {
      if (acc + hist[d] >= need) break;
      acc += hist[d];
    }
    *digit = d;
    *above = acc;
  }
  __syncthreads();
}

/*
 * sel_smem: the need-th largest (1 <= need <= n) of the n keys in shared memory, by 4 histograms of 8 bits in hist
 * (256 ints): into *thr, and the count of the keys above it into *above.
 */
__device__ void sel_smem(const uint32_t *keys, int n, int need, int *hist, int *ws, int *digit_s, int *above_s,
                         uint32_t *thr, int *above) {
  uint32_t prefix = 0, mask = 0;
  int acc = 0;
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int i = threadIdx.x; i < 256; i += kSelThreads) hist[i] = 0;
    __syncthreads();
    for (int i0 = 0; i0 < n; i0 += kSelThreads) {
      const int i = i0 + threadIdx.x;
      const uint32_t k = i < n ? keys[i] : 0u;
      sel_count(hist, (k >> shift) & 255u, i < n && (k & mask) == prefix);
    }
    __syncthreads();
    sel_digit(hist, 256, need, ws, digit_s, above_s);
    prefix |= static_cast<uint32_t>(*digit_s) << shift;
    acc += *above_s;
    need -= *above_s;
    mask |= 0xffu << shift;
  }
  *thr = prefix;
  *above = acc;
}

/*
 * sel_hist_row: adds to hist[(key >> shift) & (bins - 1)] the keys of the row's values 0 .. nb - 1 with
 * (key & fmask) == fval. The row's value j is component (j + mis) % 4 of vector (j + mis) / 4 of v (nvec vectors).
 */
__device__ void sel_hist_row(int *hist, int bins, const float4 *v, int mis, int nb, int nvec, uint32_t fmask,
                             uint32_t fval, int shift) {
  const int tid = threadIdx.x;
  for (int g0 = 0; g0 < nvec; g0 += kSelThreads * kSelUnroll) {
    float4 x[kSelUnroll];
#pragma unroll
    for (int u = 0; u < kSelUnroll; ++u) {
      const int g = g0 + u * kSelThreads + tid;
      x[u] = g < nvec ? __ldcg(v + g) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
#pragma unroll
    for (int u = 0; u < kSelUnroll; ++u) {
      const int j = 4 * (g0 + u * kSelThreads + tid) - mis;
      const float f[4] = {x[u].x, x[u].y, x[u].z, x[u].w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t k = order_key(f[i]);
        sel_count(hist, (k >> shift) & (bins - 1), j + i >= 0 && j + i < nb && (k & fmask) == fval);
      }
    }
  }
}

/* sel_collect: the keys of the row's values with key >> 20 == high, into cand (in any order; *count: the next free). */
__device__ void sel_collect(uint32_t *cand, int *count, const float4 *v, int mis, int nb, int nvec, uint32_t high) {
  const int tid = threadIdx.x, lane = tid & 31;
  for (int g0 = 0; g0 < nvec; g0 += kSelThreads * kSelUnroll) {
    float4 x[kSelUnroll];
#pragma unroll
    for (int u = 0; u < kSelUnroll; ++u) {
      const int g = g0 + u * kSelThreads + tid;
      x[u] = g < nvec ? __ldcg(v + g) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
#pragma unroll
    for (int u = 0; u < kSelUnroll; ++u) {
      const int j = 4 * (g0 + u * kSelThreads + tid) - mis;
      const float f[4] = {x[u].x, x[u].y, x[u].z, x[u].w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t k = order_key(f[i]);
        const bool on = j + i >= 0 && j + i < nb && (k >> 20) == high;
        const unsigned m = __ballot_sync(0xffffffffu, on);
        if (m) {
          int base = 0;
          if (lane == 0) base = atomicAdd(count, __popc(m));
          base = __shfl_sync(0xffffffffu, base, 0);
          if (on) cand[base + __popc(m & ((1u << lane) - 1u))] = k;
        }
      }
    }
  }
}

/*
 * sel_gather: one pass over the row that keeps the keys >= lo and their blocks in ascending block order (the first
 * kSelCand of them in ck and cj). Returns the count of all such keys. Ends with a barrier.
 */
__device__ int sel_gather(uint32_t *ck, int *cj, const float4 *v, int mis, int nb, int nvec, uint32_t lo, int *ws) {
  const int tid = threadIdx.x;
  const float4 zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 a = tid < nvec ? __ldcg(v + tid) : zero;
  float4 b = kSelThreads + tid < nvec ? __ldcg(v + kSelThreads + tid) : zero;
  int base = 0, buf = 0;
  for (int g0 = 0; g0 < nvec; g0 += kSelThreads) {
    const float4 x = a;
    a = b;
    const int gn = g0 + 2 * kSelThreads + tid;
    b = gn < nvec ? __ldcg(v + gn) : zero;
    const int j = 4 * (g0 + tid) - mis;
    const float f[4] = {x.x, x.y, x.z, x.w};
    uint32_t k[4];
    int m = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      k[i] = order_key(f[i]);
      m |= (j + i >= 0 && j + i < nb && k[i] >= lo) << i;
    }
    int total;
    int p = base + sel_excl(__popc(m), ws, buf, &total);
    buf ^= 1;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if ((m >> i) & 1) {
        if (p < kSelCand) {
          ck[p] = k[i];
          cj[p] = j + i;
        }
        ++p;
      }
    }
    base += total;
  }
  __syncthreads();
  return base;
}

/*
 * sel_emit: the slots from the n kept keys (ascending block order): keys > thr (total_gt of them) at slots
 * 0 .. total_gt - 1, then the first take_eq keys == thr. Slot s holds the positions s * c .. s * c + c - 1 of its
 * block.
 */
__device__ void sel_emit(int *row, int c, const uint32_t *ck, const int *cj, int n, uint32_t thr, int total_gt,
                         int take_eq, int *ws) {
  int base_gt = 0, base_eq = 0, buf = 0;
  for (int i0 = 0; i0 < n; i0 += kSelThreads) {
    const int i = i0 + threadIdx.x;
    const uint32_t k = i < n ? ck[i] : 0u;
    const bool gt = i < n && k > thr, eq = i < n && k == thr;
    int total;
    const int ex = sel_excl(static_cast<int>(gt) | (static_cast<int>(eq) << 16), ws, buf, &total);
    buf ^= 1;
    int slot = -1;
    if (gt) {
      slot = base_gt + (ex & 0xffff);
    } else if (eq) {
      const int pe = base_eq + (ex >> 16);
      if (pe < take_eq) slot = total_gt + pe;
    }
    if (slot >= 0)
      for (int e = 0; e < c; ++e) row[slot * c + e] = cj[i] * c + e;
    base_gt += total & 0xffff;
    base_eq += total >> 16;
  }
}

/* sel_write: sel_emit from a pass over the row (all nb values). */
__device__ void sel_write(int *row, int c, const float4 *v, int mis, int nb, int nvec, uint32_t thr, int total_gt,
                          int take_eq, int *ws) {
  const int tid = threadIdx.x;
  const float4 zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  int base_gt = 0, base_eq = 0, buf = 0;
  float4 next = tid < nvec ? __ldcg(v + tid) : zero;
  for (int g0 = 0; g0 < nvec; g0 += kSelThreads) {
    const float4 x = next;
    const int gn = g0 + kSelThreads + tid;
    next = gn < nvec ? __ldcg(v + gn) : zero;
    const int j = 4 * (g0 + tid) - mis;
    const float f[4] = {x.x, x.y, x.z, x.w};
    int gt_mask = 0, eq_mask = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t k = order_key(f[i]);
      const bool valid = j + i >= 0 && j + i < nb;
      gt_mask |= (valid && k > thr) << i;
      eq_mask |= (valid && k == thr) << i;
    }
    int tile;
    const int before = sel_excl(__popc(gt_mask) | (__popc(eq_mask) << 16), ws, buf, &tile);
    buf ^= 1;
    int pg = base_gt + (before & 0xffff), pe = base_eq + (before >> 16);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int slot = -1;
      if ((gt_mask >> i) & 1) {
        slot = pg++;
      } else if ((eq_mask >> i) & 1) {
        if (pe < take_eq) slot = total_gt + pe;
        ++pe;
      }
      if (slot >= 0)
        for (int e = 0; e < c; ++e) row[slot * c + e] = (j + i) * c + e;
    }
    base_gt += tile & 0xffff;
    base_eq += tile >> 16;
    if (base_gt >= total_gt && base_eq >= take_eq) break;
  }
}

__global__ void __launch_bounds__(kSelThreads) qsa_select_kernel(int *sel, int width, const float *scores, int ld,
                                                                const int *query_start, const int *context_lens,
                                                                int num_seqs, int c, int top, int row0) {
  __shared__ uint32_t sa[kSelCand];
  __shared__ uint32_t sb[kSelCand];
  __shared__ int hist[kSelLow];
  __shared__ int ws[2 * kSelWarps];
  __shared__ int digit_s, above_s, count_s;
  const int lt = blockIdx.x, t = row0 + lt, tid = threadIdx.x;
  const int b = seq_of(query_start, num_seqs, t);
  const int visible = context_lens[b] + (t - query_start[b]) + 1;
  const int nb = visible / c;
  int *row = sel + static_cast<int64_t>(lt) * width;
  if (nb <= top) {
    for (int i = tid; i < width; i += blockDim.x) row[i] = i < visible ? i : -1;
    return;
  }
  const float *sc = scores + static_cast<int64_t>(lt) * ld;
  const int mis = static_cast<int>((reinterpret_cast<uintptr_t>(sc) >> 2) & 3);
  const float4 *v = reinterpret_cast<const float4 *>(sc - mis);
  const int nvec = (mis + nb + 3) / 4;
  uint32_t thr;
  int above;
  bool done = false;
  if (4 * top <= kSelCand) {
    uint32_t lo = 0;
    if (nb > kSelCand) {
      for (int i = tid; i < kSelSamples; i += kSelThreads)
        sa[i] = order_key(sc[static_cast<int64_t>(i) * nb / kSelSamples]);
      __syncthreads();
      const int64_t want = (3LL * kSelSamples * top + nb - 1) / nb;
      const int rank = want < kSelSamples ? static_cast<int>(want) : kSelSamples;
      sel_smem(sa, kSelSamples, rank, hist, ws, &digit_s, &above_s, &lo, &above);
    }
    const int kept = sel_gather(sa, reinterpret_cast<int *>(sb), v, mis, nb, nvec, lo, ws);
    if (kept >= top && kept <= kSelCand) {
      sel_smem(sa, kept, top, hist, ws, &digit_s, &above_s, &thr, &above);
      sel_emit(row, c, sa, reinterpret_cast<const int *>(sb), kept, thr, above, top - above, ws);
      done = true;
    }
  }
  if (!done) {
    int *high_hist = reinterpret_cast<int *>(sa);
    for (int i = tid; i < kSelHigh; i += kSelThreads) high_hist[i] = 0;
    if (tid == 0) count_s = 0;
    __syncthreads();
    sel_hist_row(high_hist, kSelHigh, v, mis, nb, nvec, 0u, 0u, 20);
    __syncthreads();
    sel_digit(high_hist, kSelHigh, top, ws, &digit_s, &above_s);
    const uint32_t high = digit_s;
    const int in_bin = high_hist[high];
    above = above_s;
    const int need = top - above_s;
    if (in_bin <= kSelCand) {
      sel_collect(sb, &count_s, v, mis, nb, nvec, high);
      __syncthreads();
      int low_above;
      sel_smem(sb, in_bin, need, hist, ws, &digit_s, &above_s, &thr, &low_above);
      above += low_above;
    } else {
      uint32_t prefix = high << 20;
      int rest = need;
      for (int shift = 10; shift >= 0; shift -= 10) {
        for (int i = tid; i < kSelLow; i += kSelThreads) hist[i] = 0;
        __syncthreads();
        sel_hist_row(hist, kSelLow, v, mis, nb, nvec, 0xffffffffu << (shift + 10), prefix, shift);
        __syncthreads();
        sel_digit(hist, kSelLow, rest, ws, &digit_s, &above_s);
        prefix |= static_cast<uint32_t>(digit_s) << shift;
        above += above_s;
        rest -= above_s;
      }
      thr = prefix;
    }
    sel_write(row, c, v, mis, nb, nvec, thr, above, top - above, ws);
  }
  for (int i = tid; i < c - 1; i += blockDim.x) {
    const int pos = nb * c + i;
    row[top * c + i] = pos < visible ? pos : -1;
  }
}

/*
 * qsa_index_prep_kernel: one block of kIdx threads per (token, head); head `heads` is the raw key. qk times scale (a
 * power of 2 that undoes the weight's scale, exact). Query heads: RMS
 * norm in FP32 times q_norm (already 1 + w), rotation of the first 2 * half_rot values (value j with value
 * j + half_rot), FP16 out. The raw key: FP16 into the indexer cache at the token's slot.
 */
__global__ void __launch_bounds__(kIdx) qsa_index_prep_kernel(half *q_out, half *idx_cache, const float *qk,
                                                              int64_t qk_ld, const float *q_norm,
                                                              const int *kv_slots, const float *cos,
                                                              const float *sin, int heads, int half_rot, float eps,
                                                              float scale) {
  __shared__ float scratch[32];
  __shared__ float vals[kIdx];
  const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  const float v = qk[static_cast<int64_t>(t) * qk_ld + h * kIdx + d] * scale;
  if (h == heads) {
    idx_cache[static_cast<int64_t>(kv_slots != nullptr ? kv_slots[t] : t) * kIdx + d] = __float2half_rn(v);
    return;
  }
  const float ss = block_sum(v * v, scratch);
  const float n = v * rsqrtf(ss / kIdx + eps) * q_norm[d];
  vals[d] = n;
  __syncthreads();
  float o = n;
  if (d < 2 * half_rot) {
    const int j = d < half_rot ? d : d - half_rot;
    const float c = cos[static_cast<int64_t>(t) * half_rot + j], s = sin[static_cast<int64_t>(t) * half_rot + j];
    o = d < half_rot ? n * c - vals[d + half_rot] * s : n * c + vals[j] * s;
  }
  q_out[(static_cast<int64_t>(t) * heads + h) * kIdx + d] = __float2half_rn(o);
}

/*
 * qsa_attention_kernel: one block of kAttnThreads threads per (split, query row, KV head). A split takes a fixed
 * range of the row's sel entries (entries < 0 are skipped), in chunks of kChunk positions: the cache slots of the
 * chunk's positions are looked up once, each thread loads the next chunk's keys, values and scales into registers
 * while the block computes the current chunk, and the keys and values (dequantized to FP16) go to shared memory with a
 * row stride of kHeadD + 2 halves, so that the 32 lanes of a warp, one position each, read different banks. Scores:
 * lane = position, warp w takes the rows w, w + 4, ...; online softmax per row with warp shuffles; the outputs: each
 * thread keeps 2 of the 256 values of every row.
 */
constexpr int kAttnThreads = 128;
constexpr int kKStride = kHeadD + 2;

template <typename T, bool kGrouped = false>
struct ChunkLoad;

template <>
struct ChunkLoad<int8_t, false> {
  static constexpr int kParts = kHeadD / 16;

  template <int kChunk>
  struct Regs {
    static constexpr int kIter = kChunk * kParts / kAttnThreads;
    uint4 kr[kIter], vr[kIter];
    float ks[kIter], vs[kIter];
  };

  template <int kChunk>
  static __device__ __forceinline__ void fetch(Regs<kChunk> &r, const int8_t *k_cache, const int8_t *v_cache,
                                               const void *k_scale, const void *v_scale, const int64_t *slots,
                                               int hkv, int kh) {
#pragma unroll
    for (int i = 0; i < Regs<kChunk>::kIter; ++i) {
      const int e = threadIdx.x + i * kAttnThreads;
      const int64_t slot = slots[e / kParts];
      r.kr[i] = r.vr[i] = make_uint4(0, 0, 0, 0);
      r.ks[i] = r.vs[i] = 0.0f;
      if (slot >= 0) {
        const int64_t vec = slot * hkv + kh;
        r.kr[i] = *reinterpret_cast<const uint4 *>(k_cache + vec * kHeadD + (e % kParts) * 16);
        r.vr[i] = *reinterpret_cast<const uint4 *>(v_cache + vec * kHeadD + (e % kParts) * 16);
        r.ks[i] = static_cast<const float *>(k_scale)[vec];
        r.vs[i] = static_cast<const float *>(v_scale)[vec];
      }
    }
  }

  template <int kChunk>
  static __device__ __forceinline__ void store(const Regs<kChunk> &r, half (*kd)[kKStride], half (*vd)[kKStride]) {
#pragma unroll
    for (int i = 0; i < Regs<kChunk>::kIter; ++i) {
      const int e = threadIdx.x + i * kAttnThreads;
      store16(&kd[e / kParts][(e % kParts) * 16], r.kr[i], r.ks[i]);
      store16(&vd[e / kParts][(e % kParts) * 16], r.vr[i], r.vs[i]);
    }
  }

  static __device__ __forceinline__ void store16(half *dst, const uint4 raw, float sc) {
    half2 *row = reinterpret_cast<half2 *>(dst);
    const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      row[2 * i] = __floats2half2_rn(static_cast<float>(static_cast<int8_t>(w[i] & 0xff)) * sc,
                                     static_cast<float>(static_cast<int8_t>((w[i] >> 8) & 0xff)) * sc);
      row[2 * i + 1] = __floats2half2_rn(static_cast<float>(static_cast<int8_t>((w[i] >> 16) & 0xff)) * sc,
                                         static_cast<float>(static_cast<int8_t>(w[i] >> 24)) * sc);
    }
  }
};

/*
 * INT8 caches with one BF16 scale per group of kKvGroup values: each thread's 16 values lie in one group.
 */
template <>
struct ChunkLoad<int8_t, true> : ChunkLoad<int8_t, false> {
  template <int kChunk>
  static __device__ __forceinline__ void fetch(Regs<kChunk> &r, const int8_t *k_cache, const int8_t *v_cache,
                                               const void *k_scale, const void *v_scale, const int64_t *slots,
                                               int hkv, int kh) {
    constexpr int kGroups = kHeadD / kKvGroup;
#pragma unroll
    for (int i = 0; i < Regs<kChunk>::kIter; ++i) {
      const int e = threadIdx.x + i * kAttnThreads;
      const int64_t slot = slots[e / kParts];
      r.kr[i] = r.vr[i] = make_uint4(0, 0, 0, 0);
      r.ks[i] = r.vs[i] = 0.0f;
      if (slot >= 0) {
        const int64_t vec = slot * hkv + kh;
        const int group = (e % kParts) * 16 / kKvGroup;
        r.kr[i] = *reinterpret_cast<const uint4 *>(k_cache + vec * kHeadD + (e % kParts) * 16);
        r.vr[i] = *reinterpret_cast<const uint4 *>(v_cache + vec * kHeadD + (e % kParts) * 16);
        r.ks[i] = bf16_to_float(static_cast<const uint16_t *>(k_scale)[vec * kGroups + group]);
        r.vs[i] = bf16_to_float(static_cast<const uint16_t *>(v_scale)[vec * kGroups + group]);
      }
    }
  }
};

template <>
struct ChunkLoad<half, false> {
  static constexpr int kParts = kHeadD / 8;

  template <int kChunk>
  struct Regs {
    static constexpr int kIter = kChunk * kParts / kAttnThreads;
    uint4 kr[kIter], vr[kIter];
  };

  template <int kChunk>
  static __device__ __forceinline__ void fetch(Regs<kChunk> &r, const half *k_cache, const half *v_cache,
                                               const void *, const void *, const int64_t *slots, int hkv,
                                               int kh) {
#pragma unroll
    for (int i = 0; i < Regs<kChunk>::kIter; ++i) {
      const int e = threadIdx.x + i * kAttnThreads;
      const int64_t slot = slots[e / kParts];
      r.kr[i] = r.vr[i] = make_uint4(0, 0, 0, 0);
      if (slot >= 0) {
        const int64_t at = (slot * hkv + kh) * kHeadD + (e % kParts) * 8;
        r.kr[i] = *reinterpret_cast<const uint4 *>(k_cache + at);
        r.vr[i] = *reinterpret_cast<const uint4 *>(v_cache + at);
      }
    }
  }

  template <int kChunk>
  static __device__ __forceinline__ void store(const Regs<kChunk> &r, half (*kd)[kKStride], half (*vd)[kKStride]) {
#pragma unroll
    for (int i = 0; i < Regs<kChunk>::kIter; ++i) {
      const int e = threadIdx.x + i * kAttnThreads;
      half2 *kw = reinterpret_cast<half2 *>(&kd[e / kParts][(e % kParts) * 8]);
      half2 *vw = reinterpret_cast<half2 *>(&vd[e / kParts][(e % kParts) * 8]);
      const half2 *k2 = reinterpret_cast<const half2 *>(&r.kr[i]);
      const half2 *v2 = reinterpret_cast<const half2 *>(&r.vr[i]);
#pragma unroll
      for (int x = 0; x < 4; ++x) {
        kw[x] = k2[x];
        vw[x] = v2[x];
      }
    }
  }
};

template <typename T, int kRows, int kChunk, bool kGrouped = false>
__global__ void __launch_bounds__(kAttnThreads) qsa_attention_kernel(
    float *partial_o, float *partial_ml, const half *q, const T *k_cache, const T *v_cache, const void *k_scale,
    const void *v_scale, const int *sel, int width, const int *block_tables, int table_width,
    const int *query_start, int num_seqs, int block_size, int hq, int hkv, int splits, float scale, int row0,
    int kv_split, int kv_part) {
  __shared__ __align__(16) half qs[kRows][kHeadD];
  __shared__ half ks[kChunk][kKStride];
  __shared__ half vs[kChunk][kKStride];
  __shared__ float p[kRows][kChunk + 1];
  __shared__ float row_m[kRows], row_l[kRows], row_scale[kRows];
  __shared__ int pos_list[2][kChunk];
  __shared__ int64_t slot_list[2][kChunk];
  const int split = blockIdx.x, t = blockIdx.y, kh = blockIdx.z, tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5;
  const int rows = hq / hkv;
  const int b = seq_of(query_start, num_seqs, row0 + t);
  const int *row_sel = sel + static_cast<int64_t>(t) * width + kv_part;
  const int entries = (width - kv_part + kv_split - 1) / kv_split;
  const int per = (entries + splits - 1) / splits;
  const int first = split * per, last = min(entries, first + per);
  auto pidx = [&](int r) { return (static_cast<int64_t>(t) * hq + kh * rows + r) * splits + split; };
  for (int e = tid; e < rows * (kHeadD / 8); e += kAttnThreads) {
    const int r = e / (kHeadD / 8), part = e % (kHeadD / 8);
    *reinterpret_cast<uint4 *>(&qs[r][part * 8]) = *reinterpret_cast<const uint4 *>(
        q + (static_cast<int64_t>(t) * hq + kh * rows + r) * kHeadD + part * 8);
  }
  if (tid < kRows) {
    row_m[tid] = -FLT_MAX;
    row_l[tid] = 0.0f;
  }
  float acc[kRows][2];
#pragma unroll
  for (int r = 0; r < kRows; ++r) acc[r][0] = acc[r][1] = 0.0f;
  const int *table = block_tables + static_cast<int64_t>(b) * table_width;
  auto prepare = [&](int c, int buf) {
    if (tid < kChunk) {
      const int pos = c + tid < last ? row_sel[(c + tid) * kv_split] : -1;
      pos_list[buf][tid] = pos;
      slot_list[buf][tid] =
          pos < 0 ? -1
                  : (static_cast<int64_t>(table[pos / block_size]) * block_size + pos % block_size) / kv_split;
    }
  };
  using Load = ChunkLoad<T, kGrouped>;
  typename Load::template Regs<kChunk> regs;
  prepare(first, 0);
  __syncthreads();
  if (first < last)
    Load::template fetch<kChunk>(regs, k_cache, v_cache, k_scale, v_scale, slot_list[0], hkv, kh);
  int buf = 0;
  for (int c0 = first; c0 < last; c0 += kChunk, buf ^= 1) {
    const int n = min(kChunk, last - c0);
    Load::template store<kChunk>(regs, ks, vs);
    prepare(c0 + kChunk, buf ^ 1);
    __syncthreads();
    if (c0 + kChunk < last)
      Load::template fetch<kChunk>(regs, k_cache, v_cache, k_scale, v_scale, slot_list[buf ^ 1], hkv, kh);
    const int *pos_now = pos_list[buf];
    for (int j = lane; j < kChunk; j += 32) {
      float dot[kRows / 4 > 0 ? kRows / 4 : 1];
#pragma unroll
      for (int i = 0; i < (kRows / 4 > 0 ? kRows / 4 : 1); ++i) dot[i] = 0.0f;
      const half2 *kr = reinterpret_cast<const half2 *>(&ks[j][0]);
#pragma unroll 4
      for (int x = 0; x < kHeadD / 2; ++x) {
        const float2 k2 = __half22float2(kr[x]);
#pragma unroll
        for (int i = 0; i < (kRows / 4 > 0 ? kRows / 4 : 1); ++i) {
          const int r = warp + 4 * i;
          if (r < kRows) {
            const float2 a = __half22float2(reinterpret_cast<const half2 *>(&qs[r][0])[x]);
            dot[i] = fmaf(a.x, k2.x, fmaf(a.y, k2.y, dot[i]));
          }
        }
      }
      const bool ok = pos_now[j] >= 0;
#pragma unroll
      for (int i = 0; i < (kRows / 4 > 0 ? kRows / 4 : 1); ++i) {
        const int r = warp + 4 * i;
        if (r < kRows) p[r][j] = ok ? dot[i] * scale : -FLT_MAX;
      }
    }
    __syncthreads();
    for (int r = warp; r < rows; r += 4) {
      float m = -FLT_MAX;
      for (int j = lane; j < kChunk; j += 32) m = fmaxf(m, p[r][j]);
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
      const float m_old = row_m[r];
      const float m_new = fmaxf(m_old, m);
      float l = 0.0f;
      for (int j = lane; j < kChunk; j += 32) {
        const float s = p[r][j];
        const float e = s == -FLT_MAX ? 0.0f : expf(s - m_new);
        p[r][j] = e;
        l += e;
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
      if (lane == 0) {
        const float corr = m_old == -FLT_MAX ? 0.0f : expf(m_old - m_new);
        row_scale[r] = corr;
        row_l[r] = row_l[r] * corr + l;
        row_m[r] = m_new;
      }
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      if (r < rows) {
        const float c = row_scale[r];
        float a0 = acc[r][0] * c, a1 = acc[r][1] * c;
        for (int j = 0; j < n; ++j) {
          const float2 v2 = __half22float2(reinterpret_cast<const half2 *>(&vs[j][0])[tid]);
          const float pj = p[r][j];
          a0 = fmaf(pj, v2.x, a0);
          a1 = fmaf(pj, v2.y, a1);
        }
        acc[r][0] = a0;
        acc[r][1] = a1;
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    if (r < rows) {
      float2 out;
      out.x = acc[r][0];
      out.y = acc[r][1];
      reinterpret_cast<float2 *>(partial_o + pidx(r) * kHeadD)[tid] = out;
    }
  }
  if (tid < rows) {
    partial_ml[pidx(tid) * 2] = row_m[tid];
    partial_ml[pidx(tid) * 2 + 1] = row_l[tid];
  }
}

/*
 * qsa_attention_mma_kernel: qsa_attention_kernel on the tensor cores, for INT8 caches and up to 16 query heads per KV
 * head (kMT m-tiles of 8). One block of 4 warps per (split, query row, KV head), chunks of 32 positions.
 * - The chunk's keys stay INT8 in shared memory (rows of 260 bytes) and its values INT8 transposed (vt[dim][pos],
 *   rows of 36 bytes); the key scale multiplies the scores after the products and the value scale the
 *   probabilities before them. INT8 values are exact in FP16.
 * - Scores: mma.m8n8k4 (fragment layout in csrc/nvfp4_gemm.cu), quad-pair p and index i take position 4 i + p, so
 *   the lanes of a half-warp read consecutive positions (no bank conflicts); warp w adds dims 64 w .. 64 w + 63 and
 *   the four partial scores meet in shared memory. Then the online softmax per row (one warp per row).
 * - Output: warp w keeps dims 64 w .. 64 w + 63 (two tiles of 32; quad-pair p, index i: dim 4 i + p of a tile) of
 *   every row in its accumulators, scaled by each row's correction per chunk; the probabilities go to the tensor
 *   cores in FP16.
 * - Each thread loads the next chunk's keys, values and scales into registers while the block computes the current
 *   one. The values load one position per lane, so that their transposed stores do not conflict.
 * - kGrouped (INT8 with one scale per kKvGroup = 32 values, seventy_attn_prep_grouped): a warp's 64 key dims are two
 *   groups, summed apart and scaled before the warps' sum; each 32-dim output tile is one group, and its probabilities
 *   take that group's value scale (p16 per group, one FP16 rounding). The per-group p16 takes the memory of the
 *   partial scores once every warp has read them (one more barrier per chunk), so that the block needs no more shared
 *   memory than three blocks per SM leave.
 */
constexpr int kMmaChunk = 32;
constexpr int kMmaKStride = 260;
constexpr int kMmaVStride = 36;
constexpr int kMmaQStride = 260;
constexpr int kMmaPStride = 36;

__device__ __forceinline__ void i8x4_to_half2x2(uint32_t w, uint32_t &lo, uint32_t &hi) {
  const uint32_t u = w ^ 0x80808080u;
  uint32_t a = __byte_perm(u, 0x64646464u, 0x4140);
  uint32_t b = __byte_perm(u, 0x64646464u, 0x4342);
  const __half2 bias = __float2half2_rn(1152.0f);
  __half2 ha = __hsub2(*reinterpret_cast<__half2 *>(&a), bias);
  __half2 hb = __hsub2(*reinterpret_cast<__half2 *>(&b), bias);
  lo = *reinterpret_cast<uint32_t *>(&ha);
  hi = *reinterpret_cast<uint32_t *>(&hb);
}

template <int kMT, bool kGrouped = false>
__global__ void __launch_bounds__(kAttnThreads) qsa_attention_mma_kernel(
    float *partial_o, float *partial_ml, const half *q, const int8_t *k_cache, const int8_t *v_cache,
    const void *k_scale, const void *v_scale, const int *sel, int width, const int *block_tables, int table_width,
    const int *query_start, int num_seqs, int block_size, int hq, int hkv, int splits, float scale, int row0,
    int kv_split, int kv_part) {
  constexpr int kR = kMT * 8;
  constexpr int kG = kGrouped ? kHeadD / kKvGroup : 1;
  static_assert(!kGrouped || kKvGroup == 32, "a warp's 64 key dims are two groups; an output tile is one group");
  __shared__ __align__(16) half qs[kR][kMmaQStride];
  __shared__ __align__(16) int8_t ks[kMmaChunk][kMmaKStride];
  __shared__ __align__(16) int8_t vt[kHeadD][kMmaVStride];
  constexpr int kSpartBytes = 4 * kR * (kMmaChunk + 1) * 4;
  constexpr int kP16Bytes = kG * kR * kMmaPStride * 2;
  constexpr int kBufBytes = kGrouped ? (kSpartBytes > kP16Bytes ? kSpartBytes : kP16Bytes) : kSpartBytes + kP16Bytes;
  __shared__ __align__(16) unsigned char sbuf[kBufBytes];
  float(*spart)[kR][kMmaChunk + 1] = reinterpret_cast<float(*)[kR][kMmaChunk + 1]>(sbuf);
  half(*p16)[kR][kMmaPStride] = reinterpret_cast<half(*)[kR][kMmaPStride]>(sbuf + (kGrouped ? 0 : kSpartBytes));
  __shared__ float kscl[kG][kMmaChunk], vscl[kG][kMmaChunk];
  __shared__ float row_m[kR], row_l[kR], row_scale[kR];
  __shared__ int pos_list[2][kMmaChunk];
  __shared__ int64_t slot_list[2][kMmaChunk];
  const int split = blockIdx.x, t = blockIdx.y, kh = blockIdx.z, tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5;
  const int qp = (lane >> 2) & 3, idx = (lane & 3) + ((lane >> 4) << 2);
  const int rows = hq / hkv;
  const int b = seq_of(query_start, num_seqs, row0 + t);
  const int *row_sel = sel + static_cast<int64_t>(t) * width + kv_part;
  const int entries = (width - kv_part + kv_split - 1) / kv_split;
  const int per = (entries + splits - 1) / splits;
  const int first = split * per, last = min(entries, first + per);
  auto pidx = [&](int r) { return (static_cast<int64_t>(t) * hq + kh * rows + r) * splits + split; };
  for (int e = tid; e < kR * (kHeadD / 8); e += kAttnThreads) {
    const int r = e / (kHeadD / 8), part = e % (kHeadD / 8);
    uint4 v = make_uint4(0, 0, 0, 0);
    if (r < rows)
      v = *reinterpret_cast<const uint4 *>(q + (static_cast<int64_t>(t) * hq + kh * rows + r) * kHeadD + part * 8);
    uint32_t *dst = reinterpret_cast<uint32_t *>(&qs[r][part * 8]);
    dst[0] = v.x;
    dst[1] = v.y;
    dst[2] = v.z;
    dst[3] = v.w;
  }
  if (tid < kR) {
    row_m[tid] = -FLT_MAX;
    row_l[tid] = 0.0f;
  }
  const int *table = block_tables + static_cast<int64_t>(b) * table_width;
  auto prepare = [&](int c, int buf) {
    if (tid < kMmaChunk) {
      const int pos = c + tid < last ? row_sel[(c + tid) * kv_split] : -1;
      pos_list[buf][tid] = pos;
      slot_list[buf][tid] =
          pos < 0 ? -1
                  : (static_cast<int64_t>(table[pos / block_size]) * block_size + pos % block_size) / kv_split;
    }
  };
  constexpr int kIter = kMmaChunk * 16 / kAttnThreads;
  uint4 kr[kIter], vr[kIter];
  float ksr = 0.0f, vsr = 0.0f;
  uint4 gsr = make_uint4(0, 0, 0, 0);
  auto fetch = [&](int buf) {
#pragma unroll
    for (int i = 0; i < kIter; ++i) {
      const int e = tid + i * kAttnThreads;
      const int64_t ks_slot = slot_list[buf][e / 16];
      kr[i] = ks_slot >= 0 ? *reinterpret_cast<const uint4 *>(k_cache + (ks_slot * hkv + kh) * kHeadD + (e % 16) * 16)
                           : make_uint4(0, 0, 0, 0);
      const int64_t vs_slot = slot_list[buf][e % kMmaChunk];
      vr[i] = vs_slot >= 0
                  ? *reinterpret_cast<const uint4 *>(v_cache + (vs_slot * hkv + kh) * kHeadD + (e / kMmaChunk) * 16)
                  : make_uint4(0, 0, 0, 0);
    }
    if constexpr (kGrouped) {
      if (tid < 2 * kMmaChunk) {
        const int64_t slot = slot_list[buf][tid % kMmaChunk];
        const uint16_t *src = static_cast<const uint16_t *>(tid < kMmaChunk ? k_scale : v_scale);
        gsr = slot >= 0 ? *reinterpret_cast<const uint4 *>(src + (slot * hkv + kh) * kG) : make_uint4(0, 0, 0, 0);
      }
    } else if (tid < kMmaChunk) {
      const int64_t slot = slot_list[buf][tid];
      ksr = slot >= 0 ? static_cast<const float *>(k_scale)[slot * hkv + kh] : 0.0f;
      vsr = slot >= 0 ? static_cast<const float *>(v_scale)[slot * hkv + kh] : 0.0f;
    }
  };
  float acc[kMT][2][8];
#pragma unroll
  for (int m = 0; m < kMT; ++m)
#pragma unroll
    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
      for (int j = 0; j < 8; ++j) acc[m][nt][j] = 0.0f;
  prepare(first, 0);
  __syncthreads();
  if (first < last) fetch(0);
  int buf = 0;
  for (int c0 = first; c0 < last; c0 += kMmaChunk, buf ^= 1) {
#pragma unroll
    for (int i = 0; i < kIter; ++i) {
      const int e = tid + i * kAttnThreads;
      uint32_t *kd = reinterpret_cast<uint32_t *>(&ks[e / 16][(e % 16) * 16]);
      kd[0] = kr[i].x;
      kd[1] = kr[i].y;
      kd[2] = kr[i].z;
      kd[3] = kr[i].w;
      const int pos = e % kMmaChunk, d0 = (e / kMmaChunk) * 16;
      const uint32_t w[4] = {vr[i].x, vr[i].y, vr[i].z, vr[i].w};
#pragma unroll
      for (int q4 = 0; q4 < 16; ++q4) vt[d0 + q4][pos] = static_cast<int8_t>((w[q4 >> 2] >> (8 * (q4 & 3))) & 0xff);
    }
    if constexpr (kGrouped) {
      if (tid < 2 * kMmaChunk) {
        float(*dst)[kMmaChunk] = tid < kMmaChunk ? kscl : vscl;
        const uint32_t w[4] = {gsr.x, gsr.y, gsr.z, gsr.w};
#pragma unroll
        for (int g = 0; g < kG; ++g) dst[g][tid % kMmaChunk] = bf16_to_float((w[g >> 1] >> (16 * (g & 1))) & 0xffffu);
      }
    } else if (tid < kMmaChunk) {
      kscl[0][tid] = ksr;
      vscl[0][tid] = vsr;
    }
    prepare(c0 + kMmaChunk, buf ^ 1);
    __syncthreads();
    if (c0 + kMmaChunk < last) fetch(buf ^ 1);
    {
      constexpr int kHalves = kGrouped ? 2 : 1;
      float sc[kHalves][kMT][8];
#pragma unroll
      for (int h = 0; h < kHalves; ++h)
#pragma unroll
        for (int m = 0; m < kMT; ++m)
#pragma unroll
          for (int j = 0; j < 8; ++j) sc[h][m][j] = 0.0f;
      const int pos = 4 * idx + qp;
#pragma unroll
      for (int h = 0; h < kHalves; ++h) {
#pragma unroll 4
        for (int s = 0; s < 16 / kHalves; ++s) {
          const int d0 = warp * 64 + (h * 16 / kHalves + s) * 4;
          uint32_t b0, b1;
          i8x4_to_half2x2(*reinterpret_cast<const uint32_t *>(&ks[pos][d0]), b0, b1);
#pragma unroll
          for (int m = 0; m < kMT; ++m) {
            const uint2 a = *reinterpret_cast<const uint2 *>(&qs[m * 8 + idx][d0]);
            mma_m8n8k4(sc[h][m], a.x, a.y, b0, b1);
          }
        }
      }
#pragma unroll
      for (int m = 0; m < kMT; ++m)
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int r = m * 8 + (idx & 1) + 2 * ((j >> 1) & 1) + 4 * (idx >> 2);
          const int col = (j & 1) + 2 * ((idx >> 1) & 1) + 4 * (j >> 2);
          if constexpr (kGrouped)
            spart[warp][r][4 * col + qp] =
                sc[0][m][j] * kscl[2 * warp][4 * col + qp] + sc[1][m][j] * kscl[2 * warp + 1][4 * col + qp];
          else
            spart[warp][r][4 * col + qp] = sc[0][m][j];
        }
    }
    __syncthreads();
    const int *pos_now = pos_list[buf];
    float ev[kR / 4];
#pragma unroll
    for (int i = 0; i < kR / 4; ++i) {
      const int r = warp + 4 * i;
      ev[i] = 0.0f;
      if (r < rows) {
        const float raw = spart[0][r][lane] + spart[1][r][lane] + spart[2][r][lane] + spart[3][r][lane];
        const bool ok = pos_now[lane] >= 0;
        const float sv = ok ? (kGrouped ? raw : raw * kscl[0][lane]) * scale : -FLT_MAX;
        float m = sv;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        const float m_old = row_m[r];
        const float m_new = fmaxf(m_old, m);
        const float e = ok ? expf(sv - m_new) : 0.0f;
        float l = e;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
        ev[i] = e;
        if constexpr (!kGrouped) p16[0][r][lane] = __float2half_rn(e * vscl[0][lane]);
        if (lane == 0) {
          const float corr = m_old == -FLT_MAX ? 0.0f : expf(m_old - m_new);
          row_scale[r] = corr;
          row_l[r] = row_l[r] * corr + l;
          row_m[r] = m_new;
        }
      } else {
        if constexpr (!kGrouped) p16[0][r][lane] = __float2half_rn(0.0f);
        if (lane == 0) row_scale[r] = 0.0f;
      }
    }
    if constexpr (kGrouped) {
      __syncthreads();
#pragma unroll
      for (int i = 0; i < kR / 4; ++i)
#pragma unroll
        for (int g = 0; g < kG; ++g) p16[g][warp + 4 * i][lane] = __float2half_rn(ev[i] * vscl[g][lane]);
    }
    __syncthreads();
#pragma unroll
    for (int m = 0; m < kMT; ++m)
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float cr = row_scale[m * 8 + (idx & 1) + 2 * ((j >> 1) & 1) + 4 * (idx >> 2)];
        acc[m][0][j] *= cr;
        acc[m][1][j] *= cr;
      }
#pragma unroll
    for (int s4 = 0; s4 < kMmaChunk / 4; ++s4) {
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int dim = warp * 64 + nt * 32 + 4 * idx + qp;
        uint32_t b0, b1;
        i8x4_to_half2x2(*reinterpret_cast<const uint32_t *>(&vt[dim][s4 * 4]), b0, b1);
#pragma unroll
        for (int m = 0; m < kMT; ++m) {
          const uint2 a = *reinterpret_cast<const uint2 *>(&p16[kGrouped ? 2 * warp + nt : 0][m * 8 + idx][s4 * 4]);
          mma_m8n8k4(acc[m][nt], a.x, a.y, b0, b1);
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int m = 0; m < kMT; ++m)
#pragma unroll
    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int r = m * 8 + (idx & 1) + 2 * ((j >> 1) & 1) + 4 * (idx >> 2);
        const int col = (j & 1) + 2 * ((idx >> 1) & 1) + 4 * (j >> 2);
        if (r < rows) partial_o[pidx(r) * kHeadD + warp * 64 + nt * 32 + 4 * col + qp] = acc[m][nt][j];
      }
  if (tid < rows) {
    partial_ml[pidx(tid) * 2] = row_m[tid];
    partial_ml[pidx(tid) * 2 + 1] = row_l[tid];
  }
}

/*
 * qsa_prefill_score_kernel: the block scores of qsa_score for prefill rows on the tensor cores: scores[r][j] =
 * scale * sum over heads of relu(q[r][h] . keys[j]), FP16 products with FP32 sums, written once (it replaces one
 * cuBLAS product per head and the relu and adds over the [rows, blocks] matrix). One block of 4 warps per 32 rows
 * (warp w: rows 8 w .. 8 w + 7, one m-tile) and per range of key tiles; the rows' queries of all heads stay in shared
 * memory (rows of 4 x 128 + 4 halves), each tile of 32 keys (rows of 132 halves) is loaded into registers while the
 * block computes the one before. Per 4-dim step the key fragment serves every head (mma.m8n8k4: quad-pair p and
 * index i take key 4 i + p, as in qsa_attention_mma_kernel); each head's 8 x 32 product goes through relu into the
 * sum after its last step.
 */
constexpr int kScoreRows = 32;
constexpr int kScoreKeys = 32;
constexpr int kScoreHeads = 4;
constexpr int kScoreQStride = kScoreHeads * kIdx + 4;
constexpr int kScoreKStride = kIdx + 4;

__global__ void __launch_bounds__(128) qsa_prefill_score_kernel(float *scores, int64_t ld, const half *q, int heads,
                                                               const half *keys, int nb, int rows, float scale,
                                                               int tiles_per_block) {
  __shared__ __align__(16) half qs[kScoreRows][kScoreQStride];
  __shared__ __align__(16) half ks[kScoreKeys][kScoreKStride];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int qp = (lane >> 2) & 3, idx = (lane & 3) + ((lane >> 4) << 2);
  const int r0 = blockIdx.x * kScoreRows;
  const int t0 = blockIdx.y * tiles_per_block;
  const int t1 = min((nb + kScoreKeys - 1) / kScoreKeys, t0 + tiles_per_block);
  if (t0 >= t1) return;
  for (int e = tid; e < kScoreRows * kScoreHeads * (kIdx / 8); e += 128) {
    const int r = e / (kScoreHeads * kIdx / 8), part = e % (kScoreHeads * kIdx / 8);
    const int h = part / (kIdx / 8), d8 = part % (kIdx / 8);
    uint4 v = make_uint4(0, 0, 0, 0);
    if (r0 + r < rows && h < heads)
      v = *reinterpret_cast<const uint4 *>(q + (static_cast<int64_t>(r0 + r) * heads + h) * kIdx + d8 * 8);
    uint32_t *dst = reinterpret_cast<uint32_t *>(&qs[r][h * kIdx + d8 * 8]);
    dst[0] = v.x;
    dst[1] = v.y;
    dst[2] = v.z;
    dst[3] = v.w;
  }
  constexpr int kLoads = kScoreKeys * kIdx / 8 / 128;
  uint4 kr[kLoads];
  auto fetch = [&](int tile) {
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
      const int e = tid + i * 128;
      const int key = tile * kScoreKeys + e / (kIdx / 8);
      kr[i] = key < nb
                  ? *reinterpret_cast<const uint4 *>(keys + static_cast<int64_t>(key) * kIdx + (e % (kIdx / 8)) * 8)
                  : make_uint4(0, 0, 0, 0);
    }
  };
  fetch(t0);
  for (int tile = t0; tile < t1; ++tile) {
    __syncthreads();
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
      const int e = tid + i * 128;
      uint32_t *dst = reinterpret_cast<uint32_t *>(&ks[e / (kIdx / 8)][(e % (kIdx / 8)) * 8]);
      dst[0] = kr[i].x;
      dst[1] = kr[i].y;
      dst[2] = kr[i].z;
      dst[3] = kr[i].w;
    }
    __syncthreads();
    if (tile + 1 < t1) fetch(tile + 1);
    float total[8];
    float acc[kScoreHeads][8];
#pragma unroll
    for (int j = 0; j < 8; ++j) total[j] = 0.0f;
#pragma unroll
    for (int h = 0; h < kScoreHeads; ++h)
#pragma unroll
      for (int j = 0; j < 8; ++j) acc[h][j] = 0.0f;
    const int key = 4 * idx + qp;
#pragma unroll 4
    for (int s4 = 0; s4 < kIdx / 4; ++s4) {
      const uint2 b = *reinterpret_cast<const uint2 *>(&ks[key][s4 * 4]);
#pragma unroll
      for (int h = 0; h < kScoreHeads; ++h) {
        const uint2 a = *reinterpret_cast<const uint2 *>(&qs[warp * 8 + idx][h * kIdx + s4 * 4]);
        mma_m8n8k4(acc[h], a.x, a.y, b.x, b.y);
      }
    }
#pragma unroll
    for (int h = 0; h < kScoreHeads; ++h)
#pragma unroll
      for (int j = 0; j < 8; ++j) total[j] += fmaxf(acc[h][j], 0.0f);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int r = r0 + warp * 8 + (idx & 1) + 2 * ((j >> 1) & 1) + 4 * (idx >> 2);
      const int col = (j & 1) + 2 * ((idx >> 1) & 1) + 4 * (j >> 2);
      const int k = tile * kScoreKeys + 4 * col + qp;
      if (r < rows && k < nb) scores[static_cast<int64_t>(r) * ld + k] = total[j] * scale;
    }
  }
}

/*
 * rope_cos_sin_kernel: the indexer's rotary tables of a step, cos and sin [T, half] FP32 of the angle
 * float(positions[axis[j], t]) * inv_freq[j], times scale (as the PyTorch expression it replaces, in FP32 with the
 * accurate cosf and sinf).
 */
__global__ void rope_cos_sin_kernel(float *cos_out, float *sin_out, const int64_t *positions, int64_t pos_ld,
                                    const int64_t *axis, const float *inv_freq, float scale, int t, int half) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= t * half) return;
  const int r = i / half, j = i % half;
  const float a = static_cast<float>(positions[axis[j] * pos_ld + r]) * inv_freq[j];
  cos_out[i] = cosf(a) * scale;
  sin_out[i] = sinf(a) * scale;
}

}  // namespace
}  // namespace seventy

SEVENTY_API int seventy_qsa_prefill_scores(float *scores, int64_t ld, const void *q, int heads, const void *keys,
                                           int nb, int rows, float scale, cudaStream_t stream) {
  using namespace seventy;
  if (scores == nullptr || q == nullptr || keys == nullptr || heads < 1 || heads > kScoreHeads || nb < 0 || rows < 0 ||
      ld < nb)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (rows == 0 || nb == 0) return SEVENTY_OK;
  const int row_tiles = (rows + kScoreRows - 1) / kScoreRows;
  const int key_tiles = (nb + kScoreKeys - 1) / kScoreKeys;
  int per = (key_tiles * row_tiles + 639) / 640;
  per = per < 1 ? 1 : per;
  const dim3 grid(row_tiles, (key_tiles + per - 1) / per);
  qsa_prefill_score_kernel<<<grid, 128, 0, stream>>>(scores, ld, static_cast<const half *>(q), heads,
                                                     static_cast<const half *>(keys), nb, rows, scale, per);
  return launch_status();
}

namespace seventy {
namespace {

int qsa_pool_launch(void *pooled, const void *raw, void *ring, int ring_len, const int *state_slots,
                    const int *positions, const int *block_tables, int table_width, const int *query_start,
                    const int *context_lens, int num_seqs, int tokens, const float *k_norm, const int *norm_rows,
                    const float *inv_freq, float rope_scale, int s1, int s2, int rotary_dim, int compress,
                    int block_size, float eps, cudaStream_t stream) {
  if (pooled == nullptr || raw == nullptr || ring == nullptr || positions == nullptr || state_slots == nullptr ||
      tokens < 0 || num_seqs < 1 || compress < 1 || block_size % compress || rotary_dim > kIdx ||
      ring_len < compress)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (tokens == 0) return SEVENTY_OK;
  if (norm_rows != nullptr)
    qsa_pool_kernel<true><<<tokens, kIdx, 0, stream>>>(
        static_cast<half *>(pooled), static_cast<const half *>(raw), static_cast<const half *>(ring), ring_len,
        state_slots, positions, block_tables, table_width, query_start, context_lens, num_seqs, k_norm, norm_rows,
        inv_freq, rope_scale, s1, s2, rotary_dim, compress, block_size, eps);
  else
    qsa_pool_kernel<false><<<tokens, kIdx, 0, stream>>>(
        static_cast<half *>(pooled), static_cast<const half *>(raw), static_cast<const half *>(ring), ring_len,
        state_slots, positions, block_tables, table_width, query_start, context_lens, num_seqs, k_norm, nullptr,
        inv_freq, rope_scale, s1, s2, rotary_dim, compress, block_size, eps);
  qsa_ring_kernel<<<dim3(8, num_seqs), kIdx, 0, stream>>>(static_cast<half *>(ring), ring_len,
                                                          static_cast<const half *>(raw), state_slots, query_start,
                                                          context_lens);
  return launch_status();
}

}  // namespace
}  // namespace seventy

SEVENTY_API int seventy_qsa_pool(void *pooled, const void *raw, void *ring, int ring_len, const int *state_slots,
                                 const int *positions, const int *block_tables, int table_width,
                                 const int *query_start, const int *context_lens, int num_seqs, int tokens,
                                 const float *k_norm, const float *inv_freq, float rope_scale, int s1, int s2,
                                 int rotary_dim, int compress, int block_size, float eps, cudaStream_t stream) {
  return seventy::qsa_pool_launch(pooled, raw, ring, ring_len, state_slots, positions, block_tables, table_width,
                                  query_start, context_lens, num_seqs, tokens, k_norm, nullptr, inv_freq, rope_scale,
                                  s1, s2, rotary_dim, compress, block_size, eps, stream);
}

SEVENTY_API int seventy_qsa_pool_rows(void *pooled, const void *raw, void *ring, int ring_len,
                                      const int *state_slots, const int *positions, const int *block_tables,
                                      int table_width, const int *query_start, const int *context_lens, int num_seqs,
                                      int tokens, const float *k_norm, const int *norm_rows, const float *inv_freq,
                                      float rope_scale, int s1, int s2, int rotary_dim, int compress, int block_size,
                                      float eps, cudaStream_t stream) {
  if (norm_rows == nullptr) return SEVENTY_ERR_INVALID_ARGUMENT;
  return seventy::qsa_pool_launch(pooled, raw, ring, ring_len, state_slots, positions, block_tables, table_width,
                                  query_start, context_lens, num_seqs, tokens, k_norm, norm_rows, inv_freq,
                                  rope_scale, s1, s2, rotary_dim, compress, block_size, eps, stream);
}

SEVENTY_API int seventy_rope_cos_sin(float *cos_out, float *sin_out, const int64_t *positions, int64_t pos_ld,
                                     const int64_t *axis, const float *inv_freq, float scale, int t, int half,
                                     cudaStream_t stream) {
  using namespace seventy;
  if (cos_out == nullptr || sin_out == nullptr || positions == nullptr || axis == nullptr || inv_freq == nullptr ||
      t < 0 || half < 1 || pos_ld < t)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (t == 0) return SEVENTY_OK;
  const int n = t * half;
  rope_cos_sin_kernel<<<(n + 255) / 256, 256, 0, stream>>>(cos_out, sin_out, positions, pos_ld, axis, inv_freq,
                                                           scale, t, half);
  return launch_status();
}

SEVENTY_API int seventy_qsa_index_prep(void *q_out, void *idx_cache, const float *qk, int64_t qk_ld,
                                       const float *q_norm, const int *kv_slots, const float *cos, const float *sin,
                                       int tokens, int heads, int dim, int half_rot, float eps, float scale,
                                       cudaStream_t stream) {
  using namespace seventy;
  if (q_out == nullptr || idx_cache == nullptr || qk == nullptr || q_norm == nullptr ||
      tokens < 0 || heads < 1 || dim != kIdx || half_rot < 0 || 2 * half_rot > kIdx || qk_ld < (heads + 1) * kIdx ||
      (half_rot > 0 && (cos == nullptr || sin == nullptr)))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (tokens == 0) return SEVENTY_OK;
  qsa_index_prep_kernel<<<dim3(tokens, heads + 1), kIdx, 0, stream>>>(
      static_cast<half *>(q_out), static_cast<half *>(idx_cache), qk, qk_ld, q_norm, kv_slots, cos, sin, heads,
      half_rot, eps, scale);
  return launch_status();
}

SEVENTY_API int seventy_qsa_select_scores(int *sel, int width, const float *scores, int ld, const int *query_start,
                                          const int *context_lens, int num_seqs, int row0, int tokens, int compress,
                                          int top, cudaStream_t stream) {
  using namespace seventy;
  if (sel == nullptr || scores == nullptr || tokens < 0 || width != top * compress + compress - 1 || num_seqs < 1 ||
      ld < 1)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (tokens == 0) return SEVENTY_OK;
  qsa_select_kernel<<<tokens, 1024, 0, stream>>>(sel, width, scores, ld, query_start, context_lens, num_seqs,
                                                 compress, top, row0);
  return launch_status();
}

SEVENTY_API int seventy_qsa_select(int *sel, int width, float *scores, int ld, const void *q, int heads,
                                   const void *pooled, const int *block_tables, int table_width,
                                   const int *query_start, const int *context_lens, int num_seqs, int row0,
                                   int tokens, int compress, int top, int block_size, cudaStream_t stream) {
  using namespace seventy;
  if (sel == nullptr || scores == nullptr || q == nullptr || pooled == nullptr || tokens < 0 || heads < 1 ||
      heads > 8 || width != top * compress + compress - 1 || num_seqs < 1)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (tokens == 0) return SEVENTY_OK;
  qsa_score_kernel<<<dim3(tokens, (ld + 127) / 128), 128, 0, stream>>>(
      scores, ld, static_cast<const half *>(q), heads, static_cast<const half *>(pooled), block_tables, table_width,
      query_start, context_lens, num_seqs, compress, top, block_size, row0);
  qsa_select_kernel<<<tokens, 1024, 0, stream>>>(sel, width, scores, ld, query_start, context_lens, num_seqs,
                                                 compress, top, row0);
  return launch_status();
}

namespace seventy {
namespace {

/*
 * kv: 0 FP16 caches, 1 INT8 with FP32 scales per token and KV head, 2 INT8 with BF16 scales per group of kKvGroup.
 */
int qsa_attention_launch(float *partial_o, float *partial_ml, const void *q, const void *k_cache, const void *v_cache,
                         const void *k_scale, const void *v_scale, int kv, const int *sel, int width,
                         const int *block_tables, int table_width, const int *query_start, int num_seqs, int row0,
                         int tokens, int block_size, int hq, int hkv, int splits, float scale, int kv_split,
                         int kv_part, cudaStream_t stream) {
  if (partial_o == nullptr || partial_ml == nullptr || q == nullptr || sel == nullptr || tokens < 0 || hkv < 1 ||
      hq % hkv || hq / hkv > 32 || splits < 1 || kv_split < 1 || kv_part < 0 || kv_part >= kv_split ||
      block_size % kv_split || (kv != 0 && (k_scale == nullptr || v_scale == nullptr)))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (tokens == 0) return SEVENTY_OK;
  const dim3 grid(splits, tokens, hkv);
  const int rows = hq / hkv;
#define SEVENTY_QSA_ATTN(T, R, C, G, KS, VS)                                                                        \
  qsa_attention_kernel<T, R, C, G><<<grid, kAttnThreads, 0, stream>>>(                                             \
      partial_o, partial_ml, static_cast<const half *>(q), static_cast<const T *>(k_cache),                         \
      static_cast<const T *>(v_cache), KS, VS, sel, width, block_tables, table_width, query_start, num_seqs,         \
      block_size, hq, hkv, splits, scale, row0, kv_split, kv_part)
#define SEVENTY_QSA_MMA(MT, G)                                                                                      \
  qsa_attention_mma_kernel<MT, G><<<grid, kAttnThreads, 0, stream>>>(                                             \
      partial_o, partial_ml, static_cast<const half *>(q), static_cast<const int8_t *>(k_cache),                    \
      static_cast<const int8_t *>(v_cache), k_scale, v_scale, sel, width, block_tables, table_width, query_start,   \
      num_seqs, block_size, hq, hkv, splits, scale, row0, kv_split, kv_part)
  if (kv != 0 && rows <= 16) {
    if (kv == 2) {
      if (rows <= 8)
        SEVENTY_QSA_MMA(1, true);
      else
        SEVENTY_QSA_MMA(2, true);
    } else {
      if (rows <= 8)
        SEVENTY_QSA_MMA(1, false);
      else
        SEVENTY_QSA_MMA(2, false);
    }
    return launch_status();
  }
  if (kv == 2) {
    if (rows <= 8)
      SEVENTY_QSA_ATTN(int8_t, 8, 32, true, k_scale, v_scale);
    else if (rows <= 16)
      SEVENTY_QSA_ATTN(int8_t, 16, 32, true, k_scale, v_scale);
    else
      SEVENTY_QSA_ATTN(int8_t, 32, 16, true, k_scale, v_scale);
  } else if (kv == 1) {
    if (rows <= 8)
      SEVENTY_QSA_ATTN(int8_t, 8, 32, false, k_scale, v_scale);
    else if (rows <= 16)
      SEVENTY_QSA_ATTN(int8_t, 16, 32, false, k_scale, v_scale);
    else
      SEVENTY_QSA_ATTN(int8_t, 32, 16, false, k_scale, v_scale);
  } else {
    if (rows <= 8)
      SEVENTY_QSA_ATTN(half, 8, 32, false, nullptr, nullptr);
    else if (rows <= 16)
      SEVENTY_QSA_ATTN(half, 16, 32, false, nullptr, nullptr);
    else
      SEVENTY_QSA_ATTN(half, 32, 16, false, nullptr, nullptr);
  }
#undef SEVENTY_QSA_ATTN
#undef SEVENTY_QSA_MMA
  return launch_status();
}

}  // namespace
}  // namespace seventy

SEVENTY_API int seventy_qsa_attention(float *partial_o, float *partial_ml, const void *q, const void *k_cache,
                                      const void *v_cache, const float *k_scale, const float *v_scale,
                                      const int *sel, int width, const int *block_tables, int table_width,
                                      const int *query_start, int num_seqs, int row0, int tokens, int block_size,
                                      int hq, int hkv, int splits, float scale, int kv_split, int kv_part,
                                      cudaStream_t stream) {
  return seventy::qsa_attention_launch(partial_o, partial_ml, q, k_cache, v_cache, k_scale, v_scale,
                                       k_scale != nullptr ? 1 : 0, sel, width, block_tables, table_width, query_start,
                                       num_seqs, row0, tokens, block_size, hq, hkv, splits, scale, kv_split, kv_part,
                                       stream);
}

/*
 * seventy_qsa_attention over INT8 caches with BF16 scales per group of `group` values (32) of each head
 * (seventy_attn_prep_grouped).
 */
SEVENTY_API int seventy_qsa_attention_grouped(float *partial_o, float *partial_ml, const void *q, const void *k_cache,
                                              const void *v_cache, const void *k_scale, const void *v_scale,
                                              int group, const int *sel, int width, const int *block_tables,
                                              int table_width, const int *query_start, int num_seqs, int row0,
                                              int tokens, int block_size, int hq, int hkv, int splits, float scale,
                                              int kv_split, int kv_part, cudaStream_t stream) {
  if (group != seventy::kKvGroup) return SEVENTY_ERR_INVALID_ARGUMENT;
  return seventy::qsa_attention_launch(partial_o, partial_ml, q, k_cache, v_cache, k_scale, v_scale, 2, sel, width,
                                       block_tables, table_width, query_start, num_seqs, row0, tokens, block_size,
                                       hq, hkv, splits, scale, kv_split, kv_part, stream);
}
