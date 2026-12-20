#include "dsa_common.cuh"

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

