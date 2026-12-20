#include "dsa_common.cuh"

#include <cfloat>
#include <climits>

/*
 * The DSA key selection of long prefill steps by a sampled threshold (seventy_dsa_select_sampled). It gives the same
 * selection as seventy_dsa_select (csrc/dsa.cu): the top `top` keys of each row by score, ties to the lower position,
 * the positions in ascending order. It does not write the scores of all keys:
 *
 * - dsa_scan_kernel<false> (sample): the scores of a fixed 1/16 sample of the positions (pairs of neighbours, one pair
 *   in each run of 32 positions), as order keys, into sample_keys [rows, sample_ld].
 * - dsa_sample_threshold_kernel: per row, the m-th largest sample key (m a little above the expected count of samples
 *   among the top keys), cut to its top 22 bits: the threshold.
 * - dsa_scan_kernel<true> (pick): the scores of all keys; keys whose order key is at or above the row's threshold go
 *   to the row's candidates (order key, position), staged per warp in shared memory.
 * - dsa_pick_finish_kernel: with at least `top` and at most `cap` candidates, the top `top` of them by (order key,
 *   lower position) (a radix select on 11-bit digits of the 64-bit key order_key << 32 | ~position, which is unique),
 *   sorted ascending (bitonic). Every key outside the candidates scores below every candidate, so this is the
 *   selection of the whole row. A row with fewer or more candidates gets a flag in `failed` (failed[rows] counts
 *   them) and keeps its old sel row; the caller selects it again with seventy_dsa_select.
 *
 * Scan kernels: one group = kScanRows consecutive rows of one sequence (128 query vectors, vector 4 r + h). A block of
 * 8 warps takes items (group, chunk of key tiles) in chunk-major order, so that the blocks that run at the same time
 * read the same keys (from L2). Per item each warp keeps the A fragments of its two m-tiles (4 rows) in registers.
 * Per tile of 128 keys the block converts the E4M3 key bytes to FP16 once into shared memory ([dims / 4][key], so the
 * B fragment loads have no bank conflicts) while the next tile's bytes load into registers. The products, the
 * accumulator layout and the epilogue (index_score, the shuffle, the key scale) are those of dsa_score_kernel, so the
 * scores are bitwise the same.
 */

namespace seventy {
namespace {

constexpr int kScanWarps = 8;
constexpr int kScanThreads = 32 * kScanWarps;
constexpr int kScanMT = 2;
constexpr int kScanRows = 2 * kScanMT * kScanWarps;
constexpr int kScanVectors = kIdxHeads * kScanRows;
constexpr int kStage = 128;
constexpr int kPickSmem = 4096;
constexpr int kPickThreads = 512;
constexpr int kFetch = kTile * (kIdxDim / 16) / kScanThreads;

__host__ __device__ __forceinline__ int sample_pos(int i) {
  const int run = i >> 1;
  return (run << 5) + ((run * 10 + 6) & 30) + (i & 1);
}

__host__ __device__ __forceinline__ int sample_count(int visible) {
  const int run = visible >> 5;
  const int rest = (visible & 31) - ((run * 10 + 6) & 30);
  return 2 * run + (rest < 0 ? 0 : rest > 2 ? 2 : rest);
}

__device__ __forceinline__ void load_pred(int &v, const int *p, bool ok) {
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %2, 0;\n @q ld.global.nc.s32 %0, [%1];\n}\n"
               : "+r"(v)
               : "l"(p), "r"(static_cast<int>(ok)));
}

__device__ __forceinline__ void load_pred(float &v, const float *p, bool ok) {
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %2, 0;\n @q ld.global.nc.f32 %0, [%1];\n}\n"
               : "+f"(v)
               : "l"(p), "r"(static_cast<int>(ok)));
}

__device__ __forceinline__ void load_pred_cg(uint4 &v, const void *p, bool ok) {
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %4, 0;\n @q ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%5];\n}\n"
               : "+r"(v.x), "+r"(v.y), "+r"(v.z), "+r"(v.w)
               : "r"(static_cast<int>(ok)), "l"(p));
}

template <bool kPick>
struct ScanSmem {
  uint2 k[kIdxDim / 4][kTile];
  float ks[kTile];
  float w[kScanVectors];
  int vis[kScanRows];
  uint32_t thr[kScanRows];
  uint2 stage[kPick ? kScanWarps : 1][kPick ? 2 * kScanMT : 1][kPick ? kStage : 1];
};

template <bool kPick>
__global__ void __launch_bounds__(kScanThreads, 1)
    dsa_scan_kernel(uint32_t *sample_keys, int64_t sample_ld, uint2 *cand, int cap, int *counts, const uint32_t *thr,
                    const half *q, const float *wq, const uint8_t *idx_k, const float *idx_s,
                    const int *block_tables, int table_width, const int *query_start, const int *context_lens,
                    int num_groups, int groups_per_seq, int chunk_tiles, int chunks, int bs_shift, int top, int row0,
                    int rows) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  ScanSmem<kPick> &sm = *reinterpret_cast<ScanSmem<kPick> *>(smem_raw);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int qp = (lane >> 2) & 3, idx = (lane & 3) + ((lane >> 4) << 2);
  const int bs_mask = (1 << bs_shift) - 1;
  const int64_t chunk_stride = static_cast<int64_t>(1 << bs_shift) * 16;
  const int items = chunks * num_groups;
  int staged[2 * kScanMT] = {0, 0, 0, 0};
  for (int item = blockIdx.x; item < items; item += gridDim.x) {
    const int chunk = item / num_groups, gi = item % num_groups;
    const Group g = group_info(gi, query_start, context_lens, groups_per_seq, kScanRows, row0, rows, top);
    if (g.rows == 0 || g.last_visible <= top) continue;
    const int tiles = kPick ? (g.last_visible + kTile - 1) / kTile : (sample_count(g.last_visible) + kTile - 1) / kTile;
    const int t_begin = chunk * chunk_tiles, t_end = min(tiles, t_begin + chunk_tiles);
    if (t_begin >= t_end) continue;
    const int *table = block_tables + static_cast<int64_t>(g.seq) * table_width;
    auto visible = [&](int r) {
      return r < g.rows ? context_lens[g.seq] + (g.first + r - query_start[g.seq]) + 1 : 0;
    };
    __syncthreads();
    if (tid < kScanVectors) {
      const int r = tid / kIdxHeads, h = tid % kIdxHeads;
      sm.w[tid] = visible(r) > top ? wq[(g.first + r - row0) * kIdxHeads + h] * 256.0f : 0.0f;
    }
    if (tid < kScanRows) {
      sm.vis[tid] = visible(tid) > top ? visible(tid) : 0;
      sm.thr[tid] = kPick && tid < g.rows ? thr[g.first + tid - row0] : 0u;
    }
    uint2 a[kScanMT][kIdxDim / 4];
#pragma unroll
    for (int m = 0; m < kScanMT; ++m) {
      const int v = (warp * kScanMT + m) * 8 + idx, r = v / kIdxHeads, h = v % kIdxHeads;
      const uint2 *src = reinterpret_cast<const uint2 *>(
          q + (static_cast<int64_t>(g.first + min(r, g.rows - 1) - row0) * kIdxHeads + h) * kIdxDim);
#pragma unroll
      for (int s4 = 0; s4 < kIdxDim / 4; ++s4) a[m][s4] = r < g.rows ? src[s4] : make_uint2(0u, 0u);
    }
    uint4 kr[kFetch];
    float ksr = 0.0f;
    int block_of_key = -1;
    const int my_key = tid & (kTile - 1);
    auto tile_pos = [&](int t, int key) { return kPick ? t * kTile + key : sample_pos(t * kTile + key); };
    auto lookup = [&](int t) {
      const int pos = tile_pos(t, my_key);
      const bool ok = pos < g.last_visible;
      block_of_key = -1;
      load_pred(block_of_key, table + (ok ? pos >> bs_shift : 0), ok);
    };
    auto fetch = [&](int t) {
      const int pos = tile_pos(t, my_key);
      const bool ok = block_of_key >= 0;
      const int64_t slot = (static_cast<int64_t>(ok ? block_of_key : 0) << bs_shift) + (pos & bs_mask);
      const uint8_t *base = idx_k + (slot - (pos & bs_mask)) * kIdxDim + (pos & bs_mask) * 16;
#pragma unroll
      for (int l = 0; l < kFetch; ++l) {
        kr[l] = make_uint4(0u, 0u, 0u, 0u);
        load_pred_cg(kr[l], base + ((tid >> 7) + l * (kScanThreads / kTile)) * chunk_stride, ok);
      }
      if (tid < kTile) {
        ksr = 0.0f;
        load_pred(ksr, idx_s + slot, ok);
      }
    };
    auto flush = [&](int rr) {
      const int n = staged[rr];
      if (n == 0) return;
      const int row = g.first + 2 * (warp * kScanMT) + rr - row0;
      int base = 0;
      if (lane == 0) base = atomicAdd(&counts[row], n);
      base = __shfl_sync(0xffffffffu, base, 0);
      __syncwarp();
      uint2 *dst = cand + static_cast<int64_t>(row) * cap;
      for (int i = lane; i < n; i += 32)
        if (base + i < cap) dst[base + i] = sm.stage[kPick ? warp : 0][kPick ? rr : 0][kPick ? i : 0];
      __syncwarp();
      staged[rr] = 0;
    };
    lookup(t_begin);
    fetch(t_begin);
    if (t_begin + 1 < t_end) lookup(t_begin + 1);
    for (int t = t_begin; t < t_end; ++t) {
      __syncthreads();
#pragma unroll
      for (int l = 0; l < kFetch; ++l) {
        const int c = (tid >> 7) + l * (kScanThreads / kTile);
        const uint32_t words[4] = {kr[l].x, kr[l].y, kr[l].z, kr[l].w};
#pragma unroll
        for (int wd = 0; wd < 4; ++wd)
          sm.k[4 * c + wd][my_key] = make_uint2(e4m3x2_to_half2(__byte_perm(words[wd], 0u, 0x1404)),
                                                e4m3x2_to_half2(__byte_perm(words[wd], 0u, 0x3424)));
      }
      if (tid < kTile) sm.ks[tid] = ksr;
      __syncthreads();
      if (t + 1 < t_end) fetch(t + 1);
      if (t + 2 < t_end) lookup(t + 2);
#pragma unroll 1
      for (int kset = 0; kset < kTile / 32; ++kset) {
        const int key = kset * 32 + 4 * idx + qp;
        float acc[kScanMT][8];
#pragma unroll
        for (int m = 0; m < kScanMT; ++m)
#pragma unroll
          for (int j = 0; j < 8; ++j) acc[m][j] = 0.0f;
#pragma unroll
        for (int s4 = 0; s4 < kIdxDim / 4; ++s4) {
          const uint2 b = sm.k[s4][key];
#pragma unroll
          for (int m = 0; m < kScanMT; ++m) mma_m8n8k4(acc[m], a[m][s4].x, a[m][s4].y, b.x, b.y);
        }
        float kscale[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int j = (c & 1) + 4 * (c >> 1);
          const int col = (j & 1) + 2 * ((idx >> 1) & 1) + 4 * (j >> 2);
          kscale[c] = sm.ks[kset * 32 + qp + 4 * col];
        }
#pragma unroll
        for (int m = 0; m < kScanMT; ++m) {
          const int mt = warp * kScanMT + m;
          const int r = 2 * mt + (idx >> 2);
          const int v0 = mt * 8 + (idx & 1) + 4 * (idx >> 2);
          const float w0 = sm.w[v0], w2 = sm.w[v0 + 2];
          const int vis = sm.vis[r];
          const uint32_t row_thr = sm.thr[r];
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int j = (c & 1) + 4 * (c >> 1);
            float sc = index_score(w0, acc[m][j], w2, acc[m][j + 2]);
            sc += __shfl_xor_sync(0xffffffffu, sc, 1);
            const int col = (j & 1) + 2 * ((idx >> 1) & 1) + 4 * (j >> 2);
            const int key_in_tile = kset * 32 + qp + 4 * col;
            const int pos = tile_pos(t, key_in_tile);
            const bool valid = (idx & 1) == 0 && pos < vis;
            sc *= kscale[c];
            const uint32_t okey = order_key(sc);
            if (!kPick) {
              if (valid)
                sample_keys[static_cast<int64_t>(g.first + r - row0) * sample_ld + t * kTile + key_in_tile] = okey;
            } else {
              const bool hit = valid && okey >= row_thr;
              const uint32_t ballot = __ballot_sync(0xffffffffu, hit);
              const uint32_t half_bits = lane < 16 ? ballot & 0xffffu : ballot >> 16;
              const int rr = 2 * m + (lane >> 4);
              const int base = lane < 16 ? staged[2 * m] : staged[2 * m + 1];
              if (hit) {
                const int at = base + __popc(half_bits & ((1u << (lane & 15)) - 1u));
                sm.stage[kPick ? warp : 0][kPick ? rr : 0][kPick ? at : 0] =
                    make_uint2(okey, static_cast<uint32_t>(pos));
              }
              staged[2 * m] += __popc(ballot & 0xffffu);
              staged[2 * m + 1] += __popc(ballot >> 16);
            }
          }
        }
        if (kPick) {
          __syncwarp();
#pragma unroll
          for (int rr = 0; rr < 2 * kScanMT; ++rr)
            if (staged[rr] > kStage - 32) flush(rr);
        }
      }
    }
    if (kPick) {
      __syncwarp();
#pragma unroll
      for (int rr = 0; rr < 2 * kScanMT; ++rr) flush(rr);
    }
  }
}

/*
 * dsa_sample_threshold_kernel: one block per row. The row's n sample keys (sample_count(visible)) hold about
 * e = top n / visible keys of the row's top; m = e + 4 sqrt(e) + 2. With m >= n every key is a candidate
 * (threshold 0); else a radix select over the top 22 bits of the keys gives the bucket of the m-th largest sample, and
 * its lower edge is the threshold. The kernel also clears the row's candidate count.
 */
__global__ void __launch_bounds__(256) dsa_sample_threshold_kernel(uint32_t *thr, int *counts,
                                                                    const uint32_t *sample_keys, int64_t sample_ld,
                                                                    const int *query_start, const int *context_lens,
                                                                    int num_seqs, int top, int row0) {
  __shared__ int h[kBins];
  __shared__ int scratch[kScratch];
  const int lr = blockIdx.x, t = row0 + lr, tid = threadIdx.x;
  const int b = seq_of_row(query_start, num_seqs, t);
  const int visible = context_lens[b] + (t - query_start[b]) + 1;
  if (tid == 0) counts[lr] = 0;
  if (visible <= top) return;
  const int n = sample_count(visible);
  const float e = static_cast<float>(top) * n / visible;
  const int m = static_cast<int>(ceilf(e + 4.0f * sqrtf(e))) + 2;
  if (m >= n) {
    if (tid == 0) thr[lr] = 0u;
    return;
  }
  const uint32_t *keys = sample_keys + static_cast<int64_t>(lr) * sample_ld;
  for (int i = tid; i < kBins; i += blockDim.x) h[i] = 0;
  __syncthreads();
  for (int i = tid; i < n; i += blockDim.x) atomicAdd(&h[keys[i] >> 21], 1);
  __syncthreads();
  const int2 d1 = threshold_bin(h, m, scratch);
  for (int i = tid; i < kBins; i += blockDim.x) h[i] = 0;
  __syncthreads();
  for (int i = tid; i < n; i += blockDim.x) {
    const uint32_t k = keys[i];
    if (static_cast<int>(k >> 21) == d1.x) atomicAdd(&h[(k >> 10) & (kBins - 1)], 1);
  }
  __syncthreads();
  const int2 d2 = threshold_bin(h, m - d1.y, scratch);
  if (tid == 0) thr[lr] = (static_cast<uint32_t>(d1.x) << 21) | (static_cast<uint32_t>(d2.x) << 10);
}

/*
 * dsa_pick_finish_kernel: one block per row; see the file comment. Candidates of a row with at most kPickSmem of
 * them are read from shared memory, else from the global list.
 */
__global__ void __launch_bounds__(kPickThreads) dsa_pick_finish_kernel(int *sel, int width, int *failed,
                                                                       const uint2 *cand, int cap, const int *counts,
                                                                       const int *query_start,
                                                                       const int *context_lens, int num_seqs, int top,
                                                                       int row0, int rows) {
  __shared__ uint2 cs[kPickSmem];
  __shared__ int h[kBins];
  __shared__ int scratch[kScratch];
  __shared__ int picked;
  const int lr = blockIdx.x, t = row0 + lr, tid = threadIdx.x, lane = tid & 31;
  const int b = seq_of_row(query_start, num_seqs, t);
  const int visible = context_lens[b] + (t - query_start[b]) + 1;
  int *row = sel + static_cast<int64_t>(lr) * width;
  if (visible <= top) {
    for (int i = tid; i < width; i += blockDim.x) row[i] = i < visible ? i : -1;
    return;
  }
  const int n = counts[lr];
  if (n < top || n > cap) {
    if (tid == 0) {
      failed[lr] = 1;
      atomicAdd(&failed[rows], 1);
    }
    return;
  }
  const uint2 *row_cand = cand + static_cast<int64_t>(lr) * cap;
  const bool in_smem = n <= kPickSmem;
  if (in_smem) copy_batched(cs, row_cand, n);
  auto key_of = [&](int i) {
    const uint2 c = in_smem ? cs[i] : row_cand[i];
    return (static_cast<unsigned long long>(c.x) << 32) | static_cast<unsigned long long>(~c.y);
  };
  unsigned long long mask = 0ull, prefix = 0ull;
  int need = top;
#pragma unroll 1
  for (int shift = 53;; shift -= 11) {
    const int s = shift < 0 ? 0 : shift;
    const unsigned long long dmask = shift < 0 ? 0x1ffull : 0x7ffull;
    __syncthreads();
    for (int i = tid; i < kBins; i += blockDim.x) h[i] = 0;
    __syncthreads();
    for (int i0 = 0; i0 < n; i0 += blockDim.x) {
      const int i = i0 + tid;
      const unsigned long long key = i < n ? key_of(i) : 0ull;
      const bool hit = i < n && (key & mask) == prefix;
      const uint32_t digit = hit ? static_cast<uint32_t>((key >> s) & dmask) : 0xffffffffu;
      const unsigned peers = __match_any_sync(0xffffffffu, digit);
      if (hit && __ffs(peers) - 1 == lane) atomicAdd(&h[digit], __popc(peers));
    }
    __syncthreads();
    const int2 d = threshold_bin(h, need, scratch);
    prefix |= static_cast<unsigned long long>(d.x) << s;
    mask |= dmask << s;
    need -= d.y;
    if (h[d.x] == need || shift < 0) break;
  }
  __syncthreads();
  int *list = h;
  if (tid == 0) picked = 0;
  for (int i = top + tid; i < kBins; i += blockDim.x) list[i] = INT_MAX;
  __syncthreads();
  for (int i = tid; i < n; i += blockDim.x) {
    const unsigned long long key = key_of(i);
    if ((key & mask) >= prefix) list[atomicAdd(&picked, 1)] = static_cast<int>(~static_cast<uint32_t>(key));
  }
  __syncthreads();
  for (int k = 2; k <= kBins; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      for (int i = tid; i < kBins / 2; i += blockDim.x) {
        const int lo = 2 * i - (i & (j - 1)), hi = lo + j;
        const bool up = (lo & k) == 0;
        const int x = list[lo], y = list[hi];
        if ((x > y) == up) {
          list[lo] = y;
          list[hi] = x;
        }
      }
      __syncthreads();
    }
  }
  for (int i = tid; i < width; i += blockDim.x) row[i] = i < top ? list[i] : -1;
}

/*
 * dsa_attention_narrow_kernel: the prefill attention of dsa_attention_kernel for up to 8 query heads per GPU and one
 * split per row (every multi-GPU Nano prefill), bitwise the same output. One block of 2 warps per row (24 KB of
 * shared memory: 4 rows per SM, 3 for dsa_attention_kernel), and one head tile (no work for the 8 empty heads). Per
 * tile of 64 entries:
 * - S: warp w takes keys 32 w .. 32 w + 31 (lane: key 4 idx + qp, as dsa_attention_kernel). The warp loads the K
 *   rows of its keys (coalesced, through registers during the previous tile's PV) into its half of the shared K tile,
 *   so the B fragments and the 64-step product chain are those of dsa_attention_kernel. The online softmax is its code, with the maxima and sums of the two key halves through
 *   shared memory.
 * - PV: warp w keeps dims 128 w .. 128 w + 127 of the 8 heads in 4 accumulator tiles; lane l of quad-pair p loads 16
 *   V bytes of key 4 k4 + (l & 3) per step (dims 16 (2 p + (l >> 4)) .. + 15 of its half), and tile d takes 4 of
 *   them. Every output element has the same mma chain (the same P and V values in the same order) as in
 *   dsa_attention_kernel; only the lane that computes it differs.
 * Loads: K of the next tile after the first PV step, V of this tile with the S steps, the table entry of the next
 * tile and the sel entry of the one after with V; so each wait (one scoreboard for all loads on sm_70) finds the
 * loads it needs issued at least one phase earlier. Tiles whose first entry is -1 (rows that see fewer than `width`
 * keys) are skipped: in dsa_attention_kernel they leave m, l and o unchanged.
 */
constexpr int kNarrowHeads = 8;

struct NarrowSmem {
  __align__(16) half q[kNarrowHeads][kAttnQStride];
  __align__(16) uint8_t k[kAttnTile][kAttnKStride];
  __align__(16) half p[kNarrowHeads][kAttnPStride];
  int64_t slot[2][kAttnTile];
  float ks[2][kAttnTile];
  float vs[2][kAttnTile];
  float red_max[2][kNarrowHeads];
  float red_sum[2][kNarrowHeads];
};

__device__ __forceinline__ void load_pred_v4(uint4 &v, const void *p, bool ok) {
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %4, 0;\n @q ld.global.v4.u32 {%0, %1, %2, %3}, [%5];\n}\n"
               : "+r"(v.x), "+r"(v.y), "+r"(v.z), "+r"(v.w)
               : "r"(static_cast<int>(ok)), "l"(p));
}

__global__ void __launch_bounds__(64, 4) dsa_attention_narrow_kernel(half *out, const half *q, const int8_t *k_cache,
                                                                  const int8_t *v_cache, const float *k_scale,
                                                                  const float *v_scale, const int *sel, int width,
                                                                  const int *block_tables, int table_width,
                                                                  const int *query_start, int num_seqs, int bs_shift,
                                                                  int hq, float scale, int row0) {
  __shared__ NarrowSmem sm;
  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, kg = tid >> 5;
  const int qp = (lane >> 2) & 3, idx = (lane & 3) + ((lane >> 4) << 2);
  const int b = seq_of_row(query_start, num_seqs, row0 + t);
  const int *row_sel = sel + static_cast<int64_t>(t) * width;
  const int *table = block_tables + static_cast<int64_t>(b) * table_width;
  const int bs_mask = (1 << bs_shift) - 1;
  const int all_tiles = (width + kAttnTile - 1) / kAttnTile;
  const int tiles = __syncthreads_count(tid < all_tiles && row_sel[tid * kAttnTile] >= 0);
  for (int e = tid; e < kNarrowHeads * (kHeadDim / 8); e += blockDim.x) {
    const int h = e / (kHeadDim / 8), part = e % (kHeadDim / 8);
    uint4 v = make_uint4(0, 0, 0, 0);
    if (h < hq) v = *reinterpret_cast<const uint4 *>(q + (static_cast<int64_t>(t) * hq + h) * kHeadDim + part * 8);
    *reinterpret_cast<uint4 *>(&sm.q[h][part * 8]) = v;
  }
  const int own_key = kg * 32 + 4 * idx + qp;
  const int r_lo = (idx & 1) + 4 * (idx >> 2);
  const int v_dims = kg * 128 + 16 * (2 * qp + (lane >> 4));
  auto entry = [&](int tile) {
    const int e = tile * kAttnTile + tid;
    int pos = -1;
    load_pred(pos, row_sel + (e < width ? e : 0), tile < tiles && e < width);
    return pos;
  };
  auto table_of = [&](int pos) {
    int blk = 0;
    load_pred(blk, table + (pos >= 0 ? pos >> bs_shift : 0), pos >= 0);
    return blk;
  };
  auto slot_of = [&](int pos, int blk) {
    return pos >= 0 ? (static_cast<int64_t>(blk) << bs_shift) + (pos & bs_mask) : int64_t{-1};
  };
  uint4 kr[kHeadDim / 16], vr[kAttnTile / 4];
  float ks_own = 0.0f, vs_own = 0.0f;
  auto fetch_k = [&](int buf) {
#pragma unroll
    for (int j = 0; j < kHeadDim / 16; ++j) {
      const int64_t slot = sm.slot[buf][kg * 32 + 2 * j + (lane >> 4)];
      kr[j] = make_uint4(0u, 0u, 0u, 0u);
      load_pred_v4(kr[j], k_cache + (slot >= 0 ? slot : 0) * kHeadDim + 16 * (lane & 15), slot >= 0);
    }
    const int64_t slot = sm.slot[buf][kg * 32 + lane];
    ks_own = 0.0f;
    vs_own = 0.0f;
    load_pred(ks_own, k_scale + (slot >= 0 ? slot : 0), slot >= 0);
    load_pred(vs_own, v_scale + (slot >= 0 ? slot : 0), slot >= 0);
  };
  auto fetch_v = [&](int buf) {
#pragma unroll
    for (int k4 = 0; k4 < kAttnTile / 4; ++k4) {
      const int64_t slot = sm.slot[buf][4 * k4 + (lane & 3)];
      vr[k4] = make_uint4(0u, 0u, 0u, 0u);
      load_pred_v4(vr[k4], v_cache + (slot >= 0 ? slot : 0) * kHeadDim + v_dims, slot >= 0);
    }
  };
  float m_run[2] = {-FLT_MAX, -FLT_MAX}, l_run[2] = {0.0f, 0.0f};
  float o[4][8];
#pragma unroll
  for (int d = 0; d < 4; ++d)
#pragma unroll
    for (int j = 0; j < 8; ++j) o[d][j] = 0.0f;
  int pos_next = -1, pos_after = -1;
  if (tiles > 0) {
    const int pos0 = entry(0);
    sm.slot[0][tid] = slot_of(pos0, table_of(pos0));
    pos_next = entry(1);
  }
  __syncthreads();
  if (tiles > 0) fetch_k(0);
  for (int tile = 0; tile < tiles; ++tile) {
    const int buf = tile & 1;
    sm.ks[buf][kg * 32 + lane] = ks_own * scale;
    sm.vs[buf][kg * 32 + lane] = vs_own * 256.0f;
#pragma unroll
    for (int j = 0; j < kHeadDim / 16; ++j) {
      uint32_t *dst = reinterpret_cast<uint32_t *>(&sm.k[kg * 32 + 2 * j + (lane >> 4)][16 * (lane & 15)]);
      dst[0] = kr[j].x;
      dst[1] = kr[j].y;
      dst[2] = kr[j].z;
      dst[3] = kr[j].w;
    }
    __syncwarp();
    float s[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) s[j] = 0.0f;
    int blk_next = 0;
#pragma unroll
    for (int s4 = 0; s4 < kHeadDim / 4; ++s4) {
      const uint2 bk = int8x4_to_half4(*reinterpret_cast<const uint32_t *>(&sm.k[own_key][s4 * 4]));
      const uint2 a = *reinterpret_cast<const uint2 *>(&sm.q[idx][s4 * 4]);
      mma_m8n8k4(s, a.x, a.y, bk.x, bk.y);
      if (s4 == 0) {
        fetch_v(buf);
        blk_next = table_of(pos_next);
        pos_after = entry(tile + 2);
      }
    }
    __syncwarp();
    float mx[2] = {-FLT_MAX, -FLT_MAX};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = (j & 1) + 2 * ((idx >> 1) & 1) + 4 * (j >> 2);
      const int key = kg * 32 + 4 * col + qp;
      s[j] = sm.slot[buf][key] >= 0 ? s[j] * sm.ks[buf][key] : -FLT_MAX;
      mx[(j >> 1) & 1] = fmaxf(mx[(j >> 1) & 1], s[j]);
    }
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
#pragma unroll
      for (int o2 = 2; o2 <= 8; o2 <<= 1) mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffffu, mx[hh], o2));
    }
    if ((lane & 14) == 0) {
      sm.red_max[kg][r_lo] = mx[0];
      sm.red_max[kg][r_lo + 2] = mx[1];
    }
    if (tile + 1 < tiles) sm.slot[buf ^ 1][tid] = slot_of(pos_next, blk_next);
    pos_next = pos_after;
    __syncthreads();
    float m_new[2], corr[2], sum[2] = {0.0f, 0.0f};
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int r = r_lo + 2 * hh;
      m_new[hh] = fmaxf(m_run[hh], fmaxf(sm.red_max[0][r], sm.red_max[1][r]));
      corr[hh] = m_run[hh] == -FLT_MAX ? 0.0f : expf(m_run[hh] - m_new[hh]);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int hh = (j >> 1) & 1;
      const int col = (j & 1) + 2 * ((idx >> 1) & 1) + 4 * (j >> 2);
      const int key = kg * 32 + 4 * col + qp;
      const float e = s[j] == -FLT_MAX ? 0.0f : expf(s[j] - m_new[hh]);
      sum[hh] += e;
      sm.p[r_lo + 2 * hh][key] = __float2half_rn(e * sm.vs[buf][key]);
    }
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
#pragma unroll
      for (int o2 = 2; o2 <= 8; o2 <<= 1) sum[hh] += __shfl_xor_sync(0xffffffffu, sum[hh], o2);
    }
    if ((lane & 14) == 0) {
      sm.red_sum[kg][r_lo] = sum[0];
      sm.red_sum[kg][r_lo + 2] = sum[1];
    }
    __syncthreads();
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int r = r_lo + 2 * hh;
      l_run[hh] = l_run[hh] * corr[hh] + sm.red_sum[0][r] + sm.red_sum[1][r];
      m_run[hh] = m_new[hh];
    }
#pragma unroll
    for (int d = 0; d < 4; ++d)
#pragma unroll
      for (int j = 0; j < 8; ++j) o[d][j] *= corr[(j >> 1) & 1];
#pragma unroll
    for (int k4 = 0; k4 < kAttnTile / 4; ++k4) {
      const uint2 pa = *reinterpret_cast<const uint2 *>(&sm.p[idx][k4 * 4]);
      const uint32_t words[4] = {vr[k4].x, vr[k4].y, vr[k4].z, vr[k4].w};
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        const uint2 bv = int8x4_to_half4(words[d]);
        mma_rr(o[d], pa.x, pa.y, bv.x, bv.y);
      }
      if (k4 == 0 && tile + 1 < tiles) fetch_k(buf ^ 1);
    }
  }
#pragma unroll
  for (int d = 0; d < 4; ++d)
#pragma unroll
    for (int j = 0; j < 8; j += 2) {
      const int r = (idx & 1) + 2 * ((j >> 1) & 1) + 4 * (idx >> 2);
      const int n = (j & 1) + 2 * ((idx >> 1) & 1) + 4 * (j >> 2);
      const int dim = v_dims - 16 * (lane >> 4) + 16 * (n >> 2) + 4 * d + (n & 3);
      const float l = l_run[(j >> 1) & 1];
      const float f = l > 0.0f ? 1.0f / (256.0f * l) : 0.0f;
      if (r < hq)
        *reinterpret_cast<__half2 *>(out + (static_cast<int64_t>(t) * hq + r) * kHeadDim + dim) =
            __floats2half2_rn(o[d][j] * f, o[d][j + 1] * f);
    }
}

template <bool kPick>
int launch_scan(cudaStream_t stream, int chunk_tiles_max, uint32_t *sample_keys, int64_t sample_ld, uint2 *cand,
                int cap, int *counts, const uint32_t *thr, const half *q, const float *w, const uint8_t *idx_k,
                const float *idx_s, const int *block_tables, int table_width, const int *query_start,
                const int *context_lens, int num_groups, int groups_per_seq, int max_tiles, int bs_shift, int top,
                int row0, int rows) {
  const int bytes = static_cast<int>(sizeof(ScanSmem<kPick>));
  static const cudaError_t set =
      cudaFuncSetAttribute(dsa_scan_kernel<kPick>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
  if (set != cudaSuccess) return static_cast<int>(set);
  static int per_sm = 0, sms = 0;
  if (per_sm == 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, dsa_scan_kernel<kPick>, kScanThreads, bytes);
    if (per_sm < 1) per_sm = 1;
  }
  const int blocks = sms * per_sm;
  const int64_t work = static_cast<int64_t>(max_tiles) * num_groups;
  const int chunk_tiles =
      static_cast<int>(max(1ll, min(static_cast<long long>(chunk_tiles_max), work / (8ll * blocks))));
  const int chunks = (max_tiles + chunk_tiles - 1) / chunk_tiles;
  const int items = chunks * num_groups;
  if (items == 0) return SEVENTY_OK;
  dsa_scan_kernel<kPick><<<min(blocks, items), kScanThreads, bytes, stream>>>(
      sample_keys, sample_ld, cand, cap, counts, thr, q, w, idx_k, idx_s, block_tables, table_width, query_start,
      context_lens, num_groups, groups_per_seq, chunk_tiles, chunks, bs_shift, top, row0, rows);
  return SEVENTY_OK;
}

}  // namespace
}  // namespace seventy

SEVENTY_API int seventy_dsa_select_sampled(int *sel, int width, uint32_t *sample_keys, int64_t sample_ld,
                                           uint32_t *thr, int *counts, void *cand, int cap, int *failed,
                                           const void *q, const float *w, const void *idx_k, const float *idx_s,
                                           const int *block_tables, int table_width, const int *query_start,
                                           const int *context_lens, int num_seqs, int max_rows_per_seq, int longest,
                                           int row0, int rows, int top, int block_size, cudaStream_t stream) {
  using namespace seventy;
  if (sel == nullptr || sample_keys == nullptr || thr == nullptr || counts == nullptr || cand == nullptr ||
      failed == nullptr || q == nullptr || w == nullptr || idx_k == nullptr || idx_s == nullptr ||
      block_tables == nullptr || query_start == nullptr || context_lens == nullptr || num_seqs < 1 || rows < 0 ||
      row0 < 0 || top < 1 || top > kMaxTop || width < top || cap < top || block_size < 1 || max_rows_per_seq < 1 ||
      longest < 1 || sample_ld < sample_count(longest))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (rows == 0) return SEVENTY_OK;
  int bs_shift = 0;
  while ((1 << bs_shift) < block_size) ++bs_shift;
  if ((1 << bs_shift) != block_size) return SEVENTY_ERR_INVALID_ARGUMENT;
  const int groups_per_seq = (min(max_rows_per_seq, rows) + kScanRows - 1) / kScanRows;
  const int num_groups = num_seqs * groups_per_seq;
  const half *qh = static_cast<const half *>(q);
  const uint8_t *keys = static_cast<const uint8_t *>(idx_k);
  uint2 *cands = static_cast<uint2 *>(cand);
  cudaError_t err = cudaMemsetAsync(failed, 0, sizeof(int) * (rows + 1), stream);
  if (err != cudaSuccess) return static_cast<int>(err);
  int code = launch_scan<false>(stream, 4, sample_keys, sample_ld, cands, cap, counts, thr, qh, w, keys, idx_s,
                                block_tables, table_width, query_start, context_lens, num_groups, groups_per_seq,
                                (sample_count(longest) + kTile - 1) / kTile, bs_shift, top, row0, rows);
  if (code != SEVENTY_OK) return code;
  dsa_sample_threshold_kernel<<<rows, 256, 0, stream>>>(thr, counts, sample_keys, sample_ld, query_start, context_lens,
                                                        num_seqs, top, row0);
  code = launch_scan<true>(stream, 16, sample_keys, sample_ld, cands, cap, counts, thr, qh, w, keys, idx_s,
                           block_tables, table_width, query_start, context_lens, num_groups, groups_per_seq,
                           (longest + kTile - 1) / kTile, bs_shift, top, row0, rows);
  if (code != SEVENTY_OK) return code;
  dsa_pick_finish_kernel<<<rows, kPickThreads, 0, stream>>>(sel, width, failed, cands, cap, counts, query_start,
                                                            context_lens, num_seqs, top, row0, rows);
  return launch_status();
}

SEVENTY_API int seventy_dsa_attention_narrow(void *out, const void *q, const void *k_cache, const void *v_cache,
                                             const float *k_scale, const float *v_scale, const int *sel, int width,
                                             const int *block_tables, int table_width, const int *query_start,
                                             int num_seqs, int row0, int rows, int block_size, int hq, float scale,
                                             cudaStream_t stream) {
  using namespace seventy;
  if (out == nullptr || q == nullptr || k_cache == nullptr || v_cache == nullptr || k_scale == nullptr ||
      v_scale == nullptr || sel == nullptr || block_tables == nullptr || query_start == nullptr || num_seqs < 1 ||
      rows < 0 || hq < 1 || hq > kNarrowHeads || width < 1 || width > 64 * kAttnTile)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  int bs_shift = 0;
  while ((1 << bs_shift) < block_size) ++bs_shift;
  if ((1 << bs_shift) != block_size) return SEVENTY_ERR_INVALID_ARGUMENT;
  if (rows == 0) return SEVENTY_OK;
  dsa_attention_narrow_kernel<<<rows, 64, 0, stream>>>(
      static_cast<half *>(out), static_cast<const half *>(q), static_cast<const int8_t *>(k_cache),
      static_cast<const int8_t *>(v_cache), k_scale, v_scale, sel, width, block_tables, table_width, query_start,
      num_seqs, bs_shift, hq, scale, row0);
  return launch_status();
}
