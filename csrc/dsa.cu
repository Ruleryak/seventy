#include "common.cuh"

#include <cuda_fp8.h>

#include <cfloat>

/*
 * DSA (DeepSeek sparse attention) of Mistral 5 Nano's sparse attention layers: a lightning indexer (4 query heads
 * of 128, one key of 128, FP8 E4M3 with power-of-two scales) selects the top `top` (2048) keys of each query, and
 * MQA (16 query heads, one KV head of 256) attends over them. The math follows Mistral's vLLM fork (Apache-2.0,
 * vllm/models/mistral/mistral_large5/nvidia/indexer.py and sparse_mqa.py) and llama.cpp (MIT,
 * src/models/nemochonk.cpp); see seventy/ops/dsa.py for the PyTorch definitions.
 *
 * Formats. Indexer key cache: E4M3 bytes idx_k and one power-of-two FP32 scale idx_s [slot] per token (the
 * reference's own values). A cache block of bs tokens holds 128 * bs bytes: piece c (bytes 16 c .. 16 c + 15) of
 * token j of the block at 16 (bs c + j), so that the keys of consecutive tokens load side by side. Queries: the E4M3
 * values in FP16 (exact), times a per-head weight w that holds the query scale. The byte b of an E4M3 key is the FP16
 * bit pattern (b & 0x80) << 8 | (b & 0x7f) << 7 times 2^8, so the keys go to the tensor cores without a table; each
 * product is exact in the FP32 sums.
 *
 * dsa_index_prep: from the indexer projections of a step (q_raw [T, 512], k_raw [T, 128], w_raw [T, 4]; FP32 or
 * FP16, rounded to BF16 first as the reference's BF16 GEMMs do): q8 FP16 [T, 4, 128] = e4m3(q / sq) with
 * sq = pow2ceil(amax / 448) per token and head, w [T, 4] = bf16(w_raw) * sq * weight_scale, and the key
 * k = bf16(LayerNorm(bf16(k_raw)) * k_norm_w + k_norm_b) as e4m3(k / sk) and sk into the cache at slots[t].
 *
 * dsa_kv_prep: the attention queries FP16 [T, hq, 256] (a copy), and the key and value of each token into the
 * paged KV cache at slots[t] (INT8 with one FP32 scale per token, amax / 127, as attn_prep; or FP16).
 *
 * Selection (decode, verify and prefill; no host synchronization; the work buffers hist and counts are zero before
 * and after): row t of sequence b sees visible = context_lens[b] + (t - query_start[b]) + 1 keys. A row with
 * visible <= top selects every visible position (dense causal attention). Else:
 * - dsa_score_kernel: one block per (group of up to kRows consecutive rows of one sequence, share of the key tiles of
 *   128 keys). score[r][s] = 256 * idx_s[s] * sum_h w[r][h] * relu(q8[r][h] . k[s]), on mma.m8n8k4 (the rows are the
 *   m-tile, each head has its own accumulators, the 4 warps take 32 keys each). Scores go to scores [rows, ld]; a
 *   histogram of the top 11 bits of each score's order key goes to hist [rows, 2048] (16-bit pairs in shared memory,
 *   added to the global one every 256 tiles and at the end).
 * - dsa_collect_kernel: from the histogram, the bin T of the top-th largest score. Positions of a higher bin go to
 *   sel (their count is less than top); positions in bin T go to the candidates (order key, position) of the row,
 *   at most cap.
 * - dsa_finish_kernel: the top - (count of higher bins) largest candidates by (order key, lower position first): a
 *   radix select on 11-bit digits of the 53 free bits of the 64-bit key (order key << 32 | ~position). With more than
 *   cap candidates, it reads the whole row's scores instead. Then the row's positions are sorted ascending
 *   (bitonic), so that the selection and the attention sums do not depend on the order of the atomics, and the work
 *   buffers of the row are cleared.
 *
 * dsa_combine: the split outputs of seventy_qsa_attention (no gate), FP16 [rows, hq * 256].
 */

namespace seventy {
namespace {

constexpr int kIdxDim = 128;
constexpr int kIdxHeads = 4;
constexpr int kHeadDim = 256;
constexpr int kBins = 2048;
constexpr int kBinShift = 21;
constexpr int kTile = 128;
constexpr int kFlushTiles = 256;
constexpr int kMaxTop = 2048;
constexpr int kMaxGroups = 512;
constexpr float kE4m3Max = 448.0f;

__device__ __forceinline__ float bf16_round(float x) {
  uint32_t u = __float_as_uint(x);
  u += 0x7fffu + ((u >> 16) & 1u);
  return __uint_as_float(u & 0xffff0000u);
}

__device__ __forceinline__ float ue8m0_scale(float amax) {
  const float s = fmaxf(amax, 1e-10f) / kE4m3Max;
  return __uint_as_float((__float_as_uint(s) + 0x007fffffu) & 0x7f800000u);
}

__device__ __forceinline__ uint8_t e4m3_byte(float x) {
  return static_cast<uint8_t>(__nv_cvt_float_to_fp8(fminf(fmaxf(x, -kE4m3Max), kE4m3Max), __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ uint32_t e4m3x2_to_half2(uint32_t u) {
  return (u & 0x80008000u) | ((u >> 1) & 0x3f803f80u);
}

__device__ __forceinline__ uint32_t order_key(float v) {
  uint32_t u = __float_as_uint(v);
  if ((u << 1) == 0) u = 0;
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float block_max_abs(float v, float *scratch) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = (blockDim.x + 31) >> 5;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  __syncthreads();
  if (lane == 0) scratch[warp] = v;
  __syncthreads();
  v = lane < warps ? scratch[lane] : 0.0f;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

__device__ __forceinline__ int seq_of_row(const int *query_start, int num_seqs, int t) {
  int b = 0;
  while (b + 1 < num_seqs && query_start[b + 1] <= t) ++b;
  return b;
}

template <typename T>
__device__ __forceinline__ float load_float(const T *p);

template <>
__device__ __forceinline__ float load_float<float>(const float *p) {
  return *p;
}

template <>
__device__ __forceinline__ float load_float<half>(const half *p) {
  return __half2float(*p);
}

template <typename T>
__global__ void __launch_bounds__(kIdxDim) dsa_index_prep_kernel(half *q_out, float *w_out, uint8_t *idx_k,
                                                                 float *idx_s, const T *q_raw, int64_t q_ld,
                                                                 const T *k_raw, int64_t k_ld, const T *w_raw,
                                                                 int64_t w_ld, const float *k_norm_w,
                                                                 const float *k_norm_b, const int *slots, int bs_shift,
                                                                 float eps, float weight_scale) {
  __shared__ float scratch[32];
  const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  if (h < kIdxHeads) {
    const float v = bf16_round(load_float(q_raw + t * q_ld + h * kIdxDim + d));
    const float s = ue8m0_scale(block_max_abs(fabsf(v), scratch));
    const uint8_t b = e4m3_byte(v * (1.0f / s));
    q_out[(static_cast<int64_t>(t) * kIdxHeads + h) * kIdxDim + d] = __float2half_rn(e4m3_to_float(b));
    if (d == 0) w_out[t * kIdxHeads + h] = bf16_round(load_float(w_raw + t * w_ld + h)) * s * weight_scale;
    return;
  }
  const int slot = slots[t];
  if (slot < 0) return;
  const float x = bf16_round(load_float(k_raw + t * k_ld + d));
  const float mean = block_sum(x, scratch) / kIdxDim;
  const float diff = x - mean;
  const float var = block_sum(diff * diff, scratch) / kIdxDim;
  const float n = bf16_round(diff * rsqrtf(var + eps) * k_norm_w[d] + k_norm_b[d]);
  const float s = ue8m0_scale(block_max_abs(fabsf(n), scratch));
  const int64_t block = slot >> bs_shift;
  idx_k[(block << bs_shift) * kIdxDim + (d >> 4) * (16 << bs_shift) + (slot & ((1 << bs_shift) - 1)) * 16 + (d & 15)] =
      e4m3_byte(n * (1.0f / s));
  if (d == 0) idx_s[slot] = s;
}

template <typename T>
__device__ __forceinline__ void store_token(T *cache, float *scales, int64_t at, float x, float *scratch);

template <>
__device__ __forceinline__ void store_token<half>(half *cache, float *, int64_t at, float x, float *) {
  cache[at * kHeadDim + threadIdx.x] = __float2half_rn(x);
}

template <>
__device__ __forceinline__ void store_token<int8_t>(int8_t *cache, float *scales, int64_t at, float x,
                                                    float *scratch) {
  const float scale = block_max_abs(fabsf(x), scratch) / 127.0f;
  const float q = scale > 0.0f ? fminf(fmaxf(rintf(x / scale), -127.0f), 127.0f) : 0.0f;
  cache[at * kHeadDim + threadIdx.x] = static_cast<int8_t>(q);
  if (threadIdx.x == 0) scales[at] = scale;
}

template <typename T>
__global__ void __launch_bounds__(kHeadDim) dsa_kv_prep_kernel(half *q_out, T *k_cache, T *v_cache, float *k_scale,
                                                               float *v_scale, const half *q, const half *k,
                                                               const half *v, int64_t ld, const int *slots, int hq) {
  __shared__ float scratch[32];
  const int t = blockIdx.x, head = blockIdx.y, d = threadIdx.x;
  if (head < hq) {
    q_out[(static_cast<int64_t>(t) * hq + head) * kHeadDim + d] = q[t * ld + head * kHeadDim + d];
    return;
  }
  const int slot = slots[t];
  if (slot < 0) return;
  if (head == hq)
    store_token<T>(k_cache, k_scale, slot, __half2float(k[t * ld + d]), scratch);
  else
    store_token<T>(v_cache, v_scale, slot, __half2float(v[t * ld + d]), scratch);
}

struct Group {
  int seq, first, rows, last_visible, tiles;
};

__device__ __forceinline__ Group group_info(int g, const int *query_start, const int *context_lens, int groups_per_seq,
                                            int rows_per, int row0, int rows, int top) {
  Group out{g / groups_per_seq, 0, 0, 0, 0};
  const int lo = max(query_start[out.seq], row0), hi = min(query_start[out.seq + 1], row0 + rows);
  out.first = lo + (g % groups_per_seq) * rows_per;
  out.rows = max(0, min(hi, out.first + rows_per) - out.first);
  if (out.rows == 0) return out;
  out.last_visible = context_lens[out.seq] + (out.first + out.rows - 1 - query_start[out.seq]) + 1;
  out.tiles = out.last_visible > top ? (out.last_visible + kTile - 1) / kTile : 0;
  return out;
}

template <int kMT>
struct ScoreSmem {
  half q[kMT * 8][kIdxDim + 8];
  float w[kMT * 8];
  int vis[2 * kMT];
  uint32_t hist[2 * kMT][kBins / 2];
  int scan[4];
  int prefix[kMaxGroups + 1];
};

struct KeyRegs {
  uint4 c[kIdxDim / 16];
  float scale;
};

/*
 * dsa_score_kernel: kMT m-tiles of 8 query vectors (row r, head h: vector 4 r + h), so a group holds up to 2 kMT
 * rows of one sequence. The tiles of all groups form one list; block k takes tiles [k T / G, (k + 1) T / G), so the
 * blocks share the work of sequences of any lengths. Per tile of 128 keys, warp w scores keys 32 w .. 32 w + 31: the
 * lane of quad-pair p and index i loads key 4 i + p into registers (the 8 pieces of 16 bytes of a block's keys lie
 * side by side, so each load of the warp reads 2 runs of 256 bytes), two tiles ahead of the products. One mma per
 * m-tile and 4-dim step; a lane's accumulators hold heads i & 1 and (i & 1) + 2 of its row, and the lane i ^ 1 the
 * other two, so one shuffle adds the 4 weighted heads.
 */
template <int kMT>
__global__ void __launch_bounds__(128) dsa_score_kernel(float *scores, int64_t ld, int *hist, const half *q,
                                                        const float *wq, const uint8_t *idx_k, const float *idx_s,
                                                        const int *block_tables, int table_width,
                                                        const int *query_start, const int *context_lens,
                                                        int num_groups, int groups_per_seq, int bs_shift, int top,
                                                        int row0, int rows) {
  constexpr int kRows = 2 * kMT;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  ScoreSmem<kMT> &sm = *reinterpret_cast<ScoreSmem<kMT> *>(smem_raw);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int qp = (lane >> 2) & 3, idx = (lane & 3) + ((lane >> 4) << 2);
  const int my_key = warp * 32 + 4 * idx + qp;
  const int bs_mask = (1 << bs_shift) - 1;
  if (tid == 0) sm.prefix[0] = 0;
  for (int base = 0; base < num_groups; base += blockDim.x) {
    const int g = base + tid;
    const int tiles = g < num_groups
                          ? group_info(g, query_start, context_lens, groups_per_seq, kRows, row0, rows, top).tiles
                          : 0;
    int incl = tiles;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += v;
    }
    __syncthreads();
    if (lane == 31) sm.scan[warp] = incl;
    __syncthreads();
    int before = sm.prefix[base];
    for (int w = 0; w < warp; ++w) before += sm.scan[w];
    __syncthreads();
    if (g < num_groups) sm.prefix[g + 1] = before + incl;
  }
  __syncthreads();
  const int total = sm.prefix[num_groups];
  const int t0 = static_cast<int>(static_cast<int64_t>(total) * blockIdx.x / gridDim.x);
  const int t1 = static_cast<int>(static_cast<int64_t>(total) * (blockIdx.x + 1) / gridDim.x);
  if (t0 >= t1) return;
  int cur = 0;
  while (sm.prefix[cur + 1] <= t0) ++cur;
  Group g = group_info(cur, query_start, context_lens, groups_per_seq, kRows, row0, rows, top);
  int fetch_g = cur;
  Group fg = g;
  const int64_t chunk_stride = static_cast<int64_t>(1 << bs_shift) * 16;
  auto lookup = [&](int i) -> int2 {
    if (i >= t1) return make_int2(0, -1);
    while (sm.prefix[fetch_g + 1] <= i) {
      ++fetch_g;
      fg = group_info(fetch_g, query_start, context_lens, groups_per_seq, kRows, row0, rows, top);
    }
    const int pos = (i - sm.prefix[fetch_g]) * kTile + my_key;
    if (pos >= fg.last_visible) return make_int2(0, -1);
    return make_int2(block_tables[static_cast<int64_t>(fg.seq) * table_width + (pos >> bs_shift)], pos & bs_mask);
  };
  auto fetch = [&](KeyRegs &k, int2 at) {
    if (at.y >= 0) {
      const int64_t first = static_cast<int64_t>(at.x) << bs_shift;
      const uint8_t *base = idx_k + first * kIdxDim + at.y * 16;
#pragma unroll
      for (int c = 0; c < kIdxDim / 16; ++c) k.c[c] = __ldcg(reinterpret_cast<const uint4 *>(base + c * chunk_stride));
      k.scale = idx_s[first + at.y];
    } else {
#pragma unroll
      for (int c = 0; c < kIdxDim / 16; ++c) k.c[c] = make_uint4(0, 0, 0, 0);
      k.scale = 0.0f;
    }
  };
  auto visible = [&](int r) {
    return r < g.rows ? context_lens[g.seq] + (g.first + r - query_start[g.seq]) + 1 : 0;
  };
  auto load_group = [&]() {
    for (int e = tid; e < kMT * 8 * (kIdxDim / 8); e += blockDim.x) {
      const int v = e / (kIdxDim / 8), part = e % (kIdxDim / 8), r = v / kIdxHeads, h = v % kIdxHeads;
      uint4 x = make_uint4(0, 0, 0, 0);
      if (r < g.rows)
        x = *reinterpret_cast<const uint4 *>(
            q + (static_cast<int64_t>(g.first + r - row0) * kIdxHeads + h) * kIdxDim + part * 8);
      uint32_t *dst = reinterpret_cast<uint32_t *>(&sm.q[v][part * 8]);
      dst[0] = x.x;
      dst[1] = x.y;
      dst[2] = x.z;
      dst[3] = x.w;
    }
    if (tid < kMT * 8) {
      const int r = tid / kIdxHeads, h = tid % kIdxHeads;
      sm.w[tid] = visible(r) > top ? wq[(g.first + r - row0) * kIdxHeads + h] * 256.0f : 0.0f;
    }
    if (tid < kRows) sm.vis[tid] = visible(tid) > top ? visible(tid) : 0;
    for (int e = tid; e < kRows * kBins / 2; e += blockDim.x) (&sm.hist[0][0])[e] = 0u;
    __syncthreads();
  };
  auto flush = [&]() {
    __syncthreads();
    for (int r = 0; r < g.rows; ++r) {
      if (visible(r) <= top) continue;
      int *dst = hist + static_cast<int64_t>(g.first + r - row0) * kBins;
      for (int i = tid; i < kBins / 2; i += blockDim.x) {
        const uint32_t v = sm.hist[r][i];
        if (v & 0xffffu) atomicAdd(dst + 2 * i, static_cast<int>(v & 0xffffu));
        if (v >> 16) atomicAdd(dst + 2 * i + 1, static_cast<int>(v >> 16));
        sm.hist[r][i] = 0u;
      }
    }
    __syncthreads();
  };
  int done = 0;
  auto process = [&](const KeyRegs &k, int i) {
    if (i >= sm.prefix[cur + 1]) {
      flush();
      while (sm.prefix[cur + 1] <= i) ++cur;
      g = group_info(cur, query_start, context_lens, groups_per_seq, kRows, row0, rows, top);
      __syncthreads();
      load_group();
      done = 0;
    }
    const int tile = i - sm.prefix[cur];
    float acc[kMT][8];
#pragma unroll
    for (int m = 0; m < kMT; ++m)
#pragma unroll
      for (int j = 0; j < 8; ++j) acc[m][j] = 0.0f;
#pragma unroll
    for (int s4 = 0; s4 < kIdxDim / 4; ++s4) {
      const uint4 &piece = k.c[s4 >> 2];
      const uint32_t wd = (s4 & 3) == 0 ? piece.x : (s4 & 3) == 1 ? piece.y : (s4 & 3) == 2 ? piece.z : piece.w;
      const uint32_t b0 = e4m3x2_to_half2(__byte_perm(wd, 0u, 0x1404));
      const uint32_t b1 = e4m3x2_to_half2(__byte_perm(wd, 0u, 0x3424));
#pragma unroll
      for (int m = 0; m < kMT; ++m) {
        const uint2 a = *reinterpret_cast<const uint2 *>(&sm.q[m * 8 + idx][s4 * 4]);
        mma_m8n8k4(acc[m], a.x, a.y, b0, b1);
      }
    }
    float kscale[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int j = (c & 1) + 4 * (c >> 1);
      const int col = (j & 1) + 2 * ((idx >> 1) & 1) + 4 * (j >> 2);
      kscale[c] = __shfl_sync(0xffffffffu, k.scale, (col & 3) + 4 * qp + 16 * (col >> 2));
    }
    const int key0 = tile * kTile + warp * 32 + qp;
#pragma unroll
    for (int m = 0; m < kMT; ++m) {
      const int r = 2 * m + (idx >> 2);
      const int v0 = m * 8 + (idx & 1) + 4 * (idx >> 2);
      const float w0 = sm.w[v0], w2 = sm.w[v0 + 2];
      const int vis = sm.vis[r];
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int j = (c & 1) + 4 * (c >> 1);
        float sc = w0 * fmaxf(acc[m][j], 0.0f) + w2 * fmaxf(acc[m][j + 2], 0.0f);
        sc += __shfl_xor_sync(0xffffffffu, sc, 1);
        const int col = (j & 1) + 2 * ((idx >> 1) & 1) + 4 * (j >> 2);
        const int pos = key0 + 4 * col;
        if ((idx & 1) == 0 && pos < vis) {
          sc *= kscale[c];
          scores[static_cast<int64_t>(g.first + r - row0) * ld + pos] = sc;
          const uint32_t bin = order_key(sc) >> kBinShift;
          atomicAdd(&sm.hist[r][bin >> 1], 1u << ((bin & 1u) * 16));
        }
      }
    }
    if (++done == kFlushTiles) {
      flush();
      done = 0;
    }
  };
  load_group();
  KeyRegs ka, kb;
  int2 la = lookup(t0), lb = lookup(t0 + 1);
  fetch(ka, la);
  la = lookup(t0 + 2);
  fetch(kb, lb);
  lb = lookup(t0 + 3);
  for (int i = t0; i < t1; i += 2) {
    process(ka, i);
    if (i + 2 < t1) fetch(ka, la);
    la = lookup(i + 4);
    if (i + 1 >= t1) break;
    process(kb, i + 1);
    if (i + 3 < t1) fetch(kb, lb);
    lb = lookup(i + 5);
  }
  flush();
}

template <typename T, int kU = 8>
__device__ __forceinline__ void copy_batched(T *dst, const T *src, int n) {
  for (int i0 = threadIdx.x; i0 < n; i0 += kU * blockDim.x) {
    T v[kU];
#pragma unroll
    for (int u = 0; u < kU; ++u) {
      const int i = i0 + u * blockDim.x;
      if (i < n) v[u] = src[i];
    }
#pragma unroll
    for (int u = 0; u < kU; ++u) {
      const int i = i0 + u * blockDim.x;
      if (i < n) dst[i] = v[u];
    }
  }
}

/*
 * The bin T of a 2048-bin histogram (h, in shared memory) that holds the need-th largest value (counting from the
 * highest bin), and the count of the bins above it. Every thread gets both. blockDim.x: a multiple of 32 that
 * divides 2048. scratch: kScratch ints of shared memory.
 */
constexpr int kScratch = 68;

__device__ __forceinline__ int2 threshold_bin(const int *h, int need, int *scratch) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, warps = blockDim.x >> 5;
  const int per = kBins / blockDim.x;
  int local = 0;
  for (int i = 0; i < per; ++i) local += h[tid * per + i];
  int incl = local;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += v;
  }
  if (tid == 0) {
    scratch[64] = 0;
    scratch[65] = 0;
  }
  if (lane == 31) scratch[warp] = incl;
  __syncthreads();
  if (warp == 0) {
    int v = lane < warps ? scratch[lane] : 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int u = __shfl_up_sync(0xffffffffu, v, o);
      if (lane >= o) v += u;
    }
    scratch[32 + lane] = v;
  }
  __syncthreads();
  const int before = warp > 0 ? scratch[32 + warp - 1] : 0, total = scratch[32 + warps - 1];
  const int above_me = total - (before + incl);
  if (above_me < need && above_me + local >= need) {
    int cum = above_me;
    for (int i = per - 1; i >= 0; --i) {
      const int c = h[tid * per + i];
      if (cum + c >= need) {
        scratch[64] = tid * per + i;
        scratch[65] = cum;
        break;
      }
      cum += c;
    }
  }
  __syncthreads();
  const int2 out = make_int2(scratch[64], scratch[65]);
  __syncthreads();
  return out;
}

__device__ __forceinline__ int warp_exclusive_append(int count, int *counter, int lane) {
  int incl = count;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += v;
  }
  int base = 0;
  if (lane == 31 && incl > 0) base = atomicAdd(counter, incl);
  return __shfl_sync(0xffffffffu, base, 31) + incl - count;
}

/*
 * dsa_collect_kernel: one block per (part of a row, row); each thread takes 4 consecutive scores per step (one
 * 16-byte load, the next one in flight). The positions of the bins above T go into the row's bitmap (bits, one
 * bit per position): the 8 lanes that share a 32-bit word OR their 4 bits together and one of them stores the word,
 * so every word of the row is written. Positions in bin T go to the candidates (order key, position), each warp
 * with one atomic. Block 0 stores T and the count of the bins above it in counts[row][1], counts[row][2].
 */
__global__ void __launch_bounds__(256) dsa_collect_kernel(uint32_t *bits, int64_t bits_ld, uint2 *cand, int cap,
                                                          int *counts, const float *scores, int64_t ld,
                                                          const int *hist, const int *query_start,
                                                          const int *context_lens, int num_seqs, int top, int row0) {
  __shared__ int h[kBins];
  __shared__ int scratch[kScratch];
  const int lr = blockIdx.y, t = row0 + lr, tid = threadIdx.x, lane = tid & 31;
  const int b = seq_of_row(query_start, num_seqs, t);
  const int visible = context_lens[b] + (t - query_start[b]) + 1;
  if (visible <= top) return;
  const int64_t chunk = ((static_cast<int64_t>(visible) + gridDim.x - 1) / gridDim.x + 1023) / 1024 * 1024;
  const int64_t start = chunk * blockIdx.x, end = start + chunk;
  const int i0 = static_cast<int>(start < visible ? start : visible);
  const int i1 = static_cast<int>(end < visible ? end : visible);
  if (i0 >= i1) return;
  copy_batched(h, hist + static_cast<int64_t>(lr) * kBins, kBins);
  __syncthreads();
  const int2 thr = threshold_bin(h, top, scratch);
  const int bin_t = thr.x;
  if (blockIdx.x == 0 && tid == 0) {
    counts[lr * 4 + 1] = bin_t;
    counts[lr * 4 + 2] = thr.y;
  }
  const float *sc = scores + static_cast<int64_t>(lr) * ld;
  uint32_t *row_bits = bits + static_cast<int64_t>(lr) * bits_ld;
  uint2 *row_cand = cand + static_cast<int64_t>(lr) * cap;
  auto load4 = [&](int base) {
    const int i = base + 4 * tid;
    return i < i1 ? *reinterpret_cast<const float4 *>(sc + i) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  };
  float4 next = load4(i0);
  for (int base = i0; base < i1; base += 4 * blockDim.x) {
    const int i = base + 4 * tid;
    const float4 v = next;
    next = load4(base + 4 * blockDim.x);
    const float vals[4] = {v.x, v.y, v.z, v.w};
    uint32_t keys[4];
    uint32_t nibble = 0;
    int n_eq = 0;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      keys[e] = order_key(vals[e]);
      const int bin = i + e < i1 ? static_cast<int>(keys[e] >> kBinShift) : -1;
      nibble |= static_cast<uint32_t>(bin > bin_t) << e;
      n_eq += bin == bin_t;
    }
    uint32_t word = nibble << (4 * (lane & 7));
    word |= __shfl_xor_sync(0xffffffffu, word, 1);
    word |= __shfl_xor_sync(0xffffffffu, word, 2);
    word |= __shfl_xor_sync(0xffffffffu, word, 4);
    if ((lane & 7) == 0 && i < i1) row_bits[i >> 5] = word;
    int at_eq = warp_exclusive_append(n_eq, &counts[lr * 4], lane);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int bin = i + e < i1 ? static_cast<int>(keys[e] >> kBinShift) : -1;
      if (bin == bin_t) {
        if (at_eq < cap) row_cand[at_eq] = make_uint2(keys[e], static_cast<uint32_t>(i + e));
        ++at_eq;
      }
    }
  }
}

constexpr int kSmemCand = 4096;
constexpr int kFinishThreads = 512;

/*
 * dsa_finish_kernel: the need = top - (count above T) largest candidates by (order key, lower position first): a radix
 * select on 11-bit digits of the 53 free bits of the 64-bit key (order key << 32 | ~position), in shared memory for up
 * to kSmemCand candidates, else from the candidate list, or from the whole row's scores when more than cap candidates
 * came. Their bits go into the row's bitmap; then the bitmap's set positions, in order, become the row of sel (each
 * thread counts the bits of its run of words; an exclusive scan gives its first entry). When more candidates share the
 * last selected order key than are needed (exact ties, for example many scores of 0), the key passes stop and the tied
 * positions go into a second bitmap (ties), from which the compaction takes the lowest ones and which it clears. The
 * row's histogram and counters are cleared.
 */
__global__ void __launch_bounds__(kFinishThreads) dsa_finish_kernel(int *sel, int width, uint32_t *bits,
                                                                    uint32_t *ties, int64_t bits_ld,
                                                                    const uint2 *cand, int cap,
                                                                    int *counts, int *hist, const float *scores,
                                                                    int64_t ld, const int *query_start,
                                                                    const int *context_lens, int num_seqs, int top,
                                                                    int row0) {
  __shared__ int h[kBins];
  __shared__ uint2 cs[kSmemCand];
  __shared__ int scratch[kScratch];
  const int lr = blockIdx.x, t = row0 + lr, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int b = seq_of_row(query_start, num_seqs, t);
  const int visible = context_lens[b] + (t - query_start[b]) + 1;
  int *row = sel + static_cast<int64_t>(lr) * width;
  if (visible <= top) {
    for (int i = tid; i < width; i += blockDim.x) row[i] = i < visible ? i : -1;
    return;
  }
  const int total_cand = counts[lr * 4], bin_t = counts[lr * 4 + 1], above = counts[lr * 4 + 2];
  int *row_hist = hist + static_cast<int64_t>(lr) * kBins;
  for (int i = tid; i < kBins; i += blockDim.x) row_hist[i] = 0;
  const int mode = total_cand > cap ? 2 : total_cand <= kSmemCand ? 0 : 1;
  const int n_src = mode == 2 ? visible : total_cand;
  const uint2 *row_cand = cand + static_cast<int64_t>(lr) * cap;
  const float *sc = scores + static_cast<int64_t>(lr) * ld;
  uint32_t *row_bits = bits + static_cast<int64_t>(lr) * bits_ld;
  uint32_t *row_ties = ties + static_cast<int64_t>(lr) * bits_ld;
  if (mode == 0) copy_batched(cs, row_cand, n_src);
  auto for_items = [&](auto &&fn) {
    constexpr int kU = 8;
    for (int b0 = 0; b0 < n_src; b0 += kU * blockDim.x) {
      uint32_t k[kU], pos[kU];
#pragma unroll
      for (int u = 0; u < kU; ++u) {
        const int i = b0 + tid + u * blockDim.x;
        k[u] = 0;
        pos[u] = 0;
        if (i < n_src) {
          if (mode == 0) {
            k[u] = cs[i].x;
            pos[u] = cs[i].y;
          } else if (mode == 1) {
            const uint2 c = row_cand[i];
            k[u] = c.x;
            pos[u] = c.y;
          } else {
            k[u] = order_key(sc[i]);
            pos[u] = static_cast<uint32_t>(i);
          }
        }
      }
#pragma unroll
      for (int u = 0; u < kU; ++u) {
        const int i = b0 + tid + u * blockDim.x;
        fn((static_cast<unsigned long long>(k[u]) << 32) | static_cast<unsigned long long>(~pos[u]),
           i < n_src && static_cast<int>(k[u] >> kBinShift) == bin_t);
      }
    }
  };
  unsigned long long mask = 0x7ffull << 53;
  unsigned long long prefix = static_cast<unsigned long long>(bin_t) << 53;
  int need = top - above;
  int tie_need = 0;
#pragma unroll 1
  for (int pass = 0; pass < 5; ++pass) {
    const int shift = pass < 4 ? 42 - 11 * pass : 0;
    const unsigned long long dmask = pass == 4 ? 0x1ffull : 0x7ffull;
    __syncthreads();
    for (int i = tid; i < kBins; i += blockDim.x) h[i] = 0;
    __syncthreads();
    for_items([&](unsigned long long key, bool valid) {
      const bool hit = valid && (key & mask) == prefix;
      const uint32_t digit = hit ? static_cast<uint32_t>((key >> shift) & dmask) : 0xffffffffu;
      const unsigned peers = __match_any_sync(0xffffffffu, digit);
      if (hit && __ffs(peers) - 1 == lane) atomicAdd(&h[digit], __popc(peers));
    });
    __syncthreads();
    const int2 d = threshold_bin(h, need, scratch);
    prefix |= static_cast<unsigned long long>(d.x) << shift;
    mask |= dmask << shift;
    need -= d.y;
    if (h[d.x] == need) break;
    if (pass == 1) {
      tie_need = need;
      break;
    }
  }
  for_items([&](unsigned long long key, bool valid) {
    if (!valid) return;
    const uint32_t pos = ~static_cast<uint32_t>(key & 0xffffffffull);
    if (tie_need > 0 ? (key & mask) > prefix : (key & mask) >= prefix)
      atomicOr(&row_bits[pos >> 5], 1u << (pos & 31));
    else if (tie_need > 0 && (key & mask) == prefix)
      atomicOr(&row_ties[pos >> 5], 1u << (pos & 31));
  });
  __syncthreads();
  const int words = (visible + 31) >> 5;
  const int per = (words + blockDim.x - 1) / blockDim.x;
  const int w0 = min(words, tid * per), w1 = min(words, w0 + per);
  int mine = 0, mine_ties = 0;
  for (int w = w0; w < w1; w += 16) {
    uint32_t v[16], u2[16];
#pragma unroll
    for (int u = 0; u < 16; ++u) {
      v[u] = w + u < w1 ? row_bits[w + u] : 0u;
      u2[u] = tie_need > 0 && w + u < w1 ? row_ties[w + u] : 0u;
    }
#pragma unroll
    for (int u = 0; u < 16; ++u) {
      mine += __popc(v[u]);
      mine_ties += __popc(u2[u]);
    }
  }
  int incl = mine, incl_ties = mine_ties;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int x = __shfl_up_sync(0xffffffffu, incl, o), y = __shfl_up_sync(0xffffffffu, incl_ties, o);
    if (lane >= o) {
      incl += x;
      incl_ties += y;
    }
  }
  if (lane == 31) {
    scratch[warp] = incl;
    scratch[32 + warp] = incl_ties;
  }
  __syncthreads();
  int at = incl - mine, tie_rank = incl_ties - mine_ties;
  for (int w = 0; w < warp; ++w) {
    at += scratch[w];
    tie_rank += scratch[32 + w];
  }
  at += min(tie_rank, tie_need);
  for (int wb = w0; wb < w1; wb += 16) {
    uint32_t vs[16], ts[16];
#pragma unroll
    for (int u = 0; u < 16; ++u) {
      vs[u] = wb + u < w1 ? row_bits[wb + u] : 0u;
      ts[u] = tie_need > 0 && wb + u < w1 ? row_ties[wb + u] : 0u;
    }
#pragma unroll
    for (int u = 0; u < 16; ++u) {
      const int w = wb + u;
      uint32_t v = vs[u], ties = ts[u];
      if (ties) {
        row_ties[w] = 0u;
        while (ties && tie_rank < tie_need) {
          v |= ties & (~ties + 1u);
          ties &= ties - 1u;
          ++tie_rank;
        }
      }
      while (v) {
        const int bit = __ffs(v) - 1;
        v &= v - 1;
        if (at < top) row[at] = 32 * w + bit;
        ++at;
      }
    }
  }
  for (int i = top + tid; i < width; i += blockDim.x) row[i] = -1;
  if (tid == 0) counts[lr * 4] = 0;
}

/*
 * dsa_attention_kernel: one block of 4 warps per (split, row); a split takes tiles_per_split tiles of 64 entries of
 * the row's selection, in order, with an online softmax over its tiles. The KV cache is INT8 with one FP32 scale
 * per token (one KV head of 256). Per tile:
 * - Threads 0..63 look up the cache slots and scales of the tile's positions (one tile ahead); every thread loads 8
 *   16-byte pieces of K and 8 of V into registers (the next tile's while the block computes the current one).
 * - K goes to shared memory (rows of 260 bytes). S = Q K^T on mma.m8n8k4.row.col: warp w takes m-tile w & 1 (heads
 *   8 (w & 1) ..) and keys 32 (w >> 1) .. (quad-pair p, index i: key 4 i + p), the INT8 keys converted to exact FP16
 *   integers in the B fragments. Scores times the key scale and the softmax scale; row maxima and sums through
 *   shared memory between the two warps of a head row.
 * - P = exp(S - m) times 256 times the value scale, FP16, in shared memory; V replaces K in shared memory (rows of
 *   288 bytes). O += P V on mma.m8n8k4.row.row: warp w keeps dims 64 w .. 64 w + 63 of all heads in its
 *   accumulators (B: lane l holds V[4 s + (l & 3)][dims 8 p + 4 (l >> 4) ..]).
 * With one split the block writes the FP16 output; else the unnormalized partial output and (max, sum) for
 * dsa_combine_kernel.
 */
constexpr int kAttnTile = 64;
constexpr int kAttnHeads = 16;
constexpr int kAttnQStride = kHeadDim + 8;
constexpr int kAttnKStride = kHeadDim + 4;
constexpr int kAttnVStride = kHeadDim + 32;
constexpr int kAttnPStride = kAttnTile + 8;
constexpr int kAttnOStride = kHeadDim + 4;
constexpr int kMaxSplits = 256;

struct AttnSmem {
  __align__(16) half q[kAttnHeads][kAttnQStride];
  __align__(16) uint8_t kv[kAttnTile * kAttnVStride];
  __align__(16) half p[kAttnHeads][kAttnPStride];
  float ks[kAttnTile], vs[kAttnTile];
  int valid[2][kAttnTile];
  int64_t slots[2][kAttnTile];
  float red[2][kAttnHeads];
  float alpha[kAttnHeads];
};

__device__ __forceinline__ uint2 int8x4_to_half4(uint32_t w) {
  const uint32_t u = w ^ 0x80808080u;
  uint32_t lo = __byte_perm(u, 0x64646464u, 0x5140);
  uint32_t hi = __byte_perm(u, 0x64646464u, 0x7362);
  const __half2 bias = __float2half2_rn(1152.0f);
  const __half2 a = __hsub2(*reinterpret_cast<const __half2 *>(&lo), bias);
  const __half2 b = __hsub2(*reinterpret_cast<const __half2 *>(&hi), bias);
  return make_uint2(*reinterpret_cast<const uint32_t *>(&a), *reinterpret_cast<const uint32_t *>(&b));
}

__device__ __forceinline__ void mma_rr(float (&c)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__global__ void __launch_bounds__(128) dsa_attention_kernel(half *out, float *partial_o, float *partial_ml,
                                                            const half *q, const int8_t *k_cache,
                                                            const int8_t *v_cache, const float *k_scale,
                                                            const float *v_scale, const int *sel, int width,
                                                            const int *block_tables, int table_width,
                                                            const int *query_start, int num_seqs, int bs_shift, int hq,
                                                            int splits, int tiles_per_split, float scale, int row0) {
  __shared__ AttnSmem sm;
  const int split = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int qp = (lane >> 2) & 3, idx = (lane & 3) + ((lane >> 4) << 2);
  const int b = seq_of_row(query_start, num_seqs, row0 + t);
  const int *row_sel = sel + static_cast<int64_t>(t) * width;
  const int first = split * tiles_per_split * kAttnTile;
  const int last = min(width, first + tiles_per_split * kAttnTile);
  const int bs_mask = (1 << bs_shift) - 1;
  const int64_t pidx0 = (static_cast<int64_t>(t) * hq) * splits + split;
  int tiles = first < last && row_sel[first] >= 0 ? (last - first + kAttnTile - 1) / kAttnTile : 0;
  if (tiles == 0) {
    if (splits > 1) {
      for (int h = tid; h < hq; h += blockDim.x) {
        partial_ml[(pidx0 + static_cast<int64_t>(h) * splits) * 2] = -FLT_MAX;
        partial_ml[(pidx0 + static_cast<int64_t>(h) * splits) * 2 + 1] = 0.0f;
      }
    }
    return;
  }
  for (int e = tid; e < kAttnHeads * (kHeadDim / 8); e += blockDim.x) {
    const int h = e / (kHeadDim / 8), part = e % (kHeadDim / 8);
    uint4 v = make_uint4(0, 0, 0, 0);
    if (h < hq) v = *reinterpret_cast<const uint4 *>(q + (static_cast<int64_t>(t) * hq + h) * kHeadDim + part * 8);
    *reinterpret_cast<uint4 *>(&sm.q[h][part * 8]) = v;
  }
  const int *table = block_tables + static_cast<int64_t>(b) * table_width;
  auto prepare = [&](int tile, int buf) {
    if (tid < kAttnTile) {
      const int e = first + tile * kAttnTile + tid;
      const int pos = e < last ? row_sel[e] : -1;
      sm.valid[buf][tid] = pos >= 0;
      sm.slots[buf][tid] =
          pos >= 0 ? (static_cast<int64_t>(table[pos >> bs_shift]) << bs_shift) + (pos & bs_mask) : -1;
    }
  };
  constexpr int kLoads = kAttnTile * kHeadDim / 16 / 128;
  uint4 kr[kLoads], vr[kLoads];
  float ksr = 0.0f, vsr = 0.0f;
  auto fetch = [&](int buf) {
#pragma unroll
    for (int l = 0; l < kLoads; ++l) {
      const int e = tid + l * 128;
      const int64_t slot = sm.slots[buf][e >> 4];
      kr[l] = slot >= 0 ? *reinterpret_cast<const uint4 *>(k_cache + slot * kHeadDim + (e & 15) * 16)
                        : make_uint4(0, 0, 0, 0);
      vr[l] = slot >= 0 ? *reinterpret_cast<const uint4 *>(v_cache + slot * kHeadDim + (e & 15) * 16)
                        : make_uint4(0, 0, 0, 0);
    }
    if (tid < kAttnTile) {
      const int64_t slot = sm.slots[buf][tid];
      ksr = slot >= 0 ? k_scale[slot] : 0.0f;
      vsr = slot >= 0 ? v_scale[slot] : 0.0f;
    }
  };
  prepare(0, 0);
  __syncthreads();
  fetch(0);
  const int mt = warp & 1, kg = warp >> 1;
  const int r_lo = mt * 8 + (idx & 1) + 4 * (idx >> 2);
  float m_run[2] = {-FLT_MAX, -FLT_MAX}, l_run[2] = {0.0f, 0.0f};
  float o[2][2][8];
#pragma unroll
  for (int a = 0; a < 2; ++a)
#pragma unroll
    for (int d = 0; d < 2; ++d)
#pragma unroll
      for (int j = 0; j < 8; ++j) o[a][d][j] = 0.0f;
  for (int tile = 0; tile < tiles; ++tile) {
    const int buf = tile & 1;
    __syncthreads();
    if (tile + 1 < tiles) prepare(tile + 1, buf ^ 1);
#pragma unroll
    for (int l = 0; l < kLoads; ++l) {
      const int e = tid + l * 128;
      uint32_t *dst = reinterpret_cast<uint32_t *>(&sm.kv[(e >> 4) * kAttnKStride + (e & 15) * 16]);
      dst[0] = kr[l].x;
      dst[1] = kr[l].y;
      dst[2] = kr[l].z;
      dst[3] = kr[l].w;
    }
    if (tid < kAttnTile) {
      sm.ks[tid] = ksr * scale;
      sm.vs[tid] = vsr * 256.0f;
    }
    __syncthreads();
    float s[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) s[j] = 0.0f;
    const uint8_t *krow = &sm.kv[(kg * 32 + 4 * idx + qp) * kAttnKStride];
#pragma unroll 4
    for (int s4 = 0; s4 < kHeadDim / 4; ++s4) {
      const uint2 bk = int8x4_to_half4(*reinterpret_cast<const uint32_t *>(krow + s4 * 4));
      const uint2 a = *reinterpret_cast<const uint2 *>(&sm.q[mt * 8 + idx][s4 * 4]);
      mma_m8n8k4(s, a.x, a.y, bk.x, bk.y);
    }
    float mx[2] = {-FLT_MAX, -FLT_MAX};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = (j & 1) + 2 * ((idx >> 1) & 1) + 4 * (j >> 2);
      const int key = kg * 32 + 4 * col + qp;
      s[j] = sm.valid[buf][key] ? s[j] * sm.ks[key] : -FLT_MAX;
      mx[(j >> 1) & 1] = fmaxf(mx[(j >> 1) & 1], s[j]);
    }
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
#pragma unroll
      for (int o2 = 2; o2 <= 8; o2 <<= 1) mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffffu, mx[hh], o2));
    }
    if ((lane & 14) == 0) {
      sm.red[kg][r_lo] = mx[0];
      sm.red[kg][r_lo + 2] = mx[1];
    }
    __syncthreads();
    float m_new[2], corr[2], sum[2] = {0.0f, 0.0f};
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int r = r_lo + 2 * hh;
      m_new[hh] = fmaxf(m_run[hh], fmaxf(sm.red[0][r], sm.red[1][r]));
      corr[hh] = m_run[hh] == -FLT_MAX ? 0.0f : expf(m_run[hh] - m_new[hh]);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int hh = (j >> 1) & 1;
      const int col = (j & 1) + 2 * ((idx >> 1) & 1) + 4 * (j >> 2);
      const int key = kg * 32 + 4 * col + qp;
      const float e = s[j] == -FLT_MAX ? 0.0f : expf(s[j] - m_new[hh]);
      sum[hh] += e;
      sm.p[r_lo + 2 * hh][key] = __float2half_rn(e * sm.vs[key]);
    }
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
#pragma unroll
      for (int o2 = 2; o2 <= 8; o2 <<= 1) sum[hh] += __shfl_xor_sync(0xffffffffu, sum[hh], o2);
    }
    __syncthreads();
    if ((lane & 14) == 0) {
      sm.red[kg][r_lo] = sum[0];
      sm.red[kg][r_lo + 2] = sum[1];
      if (kg == 0) {
        sm.alpha[r_lo] = corr[0];
        sm.alpha[r_lo + 2] = corr[1];
      }
    }
#pragma unroll
    for (int l = 0; l < kLoads; ++l) {
      const int e = tid + l * 128;
      *reinterpret_cast<uint4 *>(&sm.kv[(e >> 4) * kAttnVStride + (e & 15) * 16]) = vr[l];
    }
    __syncthreads();
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int r = r_lo + 2 * hh;
      l_run[hh] = l_run[hh] * corr[hh] + sm.red[0][r] + sm.red[1][r];
      m_run[hh] = m_new[hh];
    }
    if (tile + 1 < tiles) fetch(buf ^ 1);
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float c = sm.alpha[a * 8 + (idx & 1) + 2 * ((j >> 1) & 1) + 4 * (idx >> 2)];
        o[a][0][j] *= c;
        o[a][1][j] *= c;
      }
#pragma unroll 2
    for (int k4 = 0; k4 < kAttnTile / 4; ++k4) {
      const uint8_t *vrow = &sm.kv[(k4 * 4 + (lane & 3)) * kAttnVStride + warp * 64 + 8 * qp + 4 * (lane >> 4)];
      const uint2 b0 = int8x4_to_half4(*reinterpret_cast<const uint32_t *>(vrow));
      const uint2 b1 = int8x4_to_half4(*reinterpret_cast<const uint32_t *>(vrow + 32));
#pragma unroll
      for (int a = 0; a < 2; ++a) {
        const uint2 pa = *reinterpret_cast<const uint2 *>(&sm.p[a * 8 + idx][k4 * 4]);
        mma_rr(o[a][0], pa.x, pa.y, b0.x, b0.y);
        mma_rr(o[a][1], pa.x, pa.y, b1.x, b1.y);
      }
    }
  }
  __syncthreads();
  if ((lane & 14) == 0 && kg == 0) {
    sm.red[0][r_lo] = m_run[0];
    sm.red[0][r_lo + 2] = m_run[1];
    sm.red[1][r_lo] = l_run[0];
    sm.red[1][r_lo + 2] = l_run[1];
  }
  __syncthreads();
  float *stage = reinterpret_cast<float *>(sm.kv);
#pragma unroll
  for (int a = 0; a < 2; ++a)
#pragma unroll
    for (int d = 0; d < 2; ++d)
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int r = a * 8 + (idx & 1) + 2 * ((j >> 1) & 1) + 4 * (idx >> 2);
        const int dim = warp * 64 + d * 32 + 8 * qp + (j & 1) + 2 * ((idx >> 1) & 1) + 4 * (j >> 2);
        stage[r * kAttnOStride + dim] = o[a][d][j];
      }
  __syncthreads();
#pragma unroll 1
  for (int e = tid; e < hq * (kHeadDim / 4); e += blockDim.x) {
    const int r = e / (kHeadDim / 4), c4 = e % (kHeadDim / 4);
    float4 v = *reinterpret_cast<const float4 *>(&stage[r * kAttnOStride + 4 * c4]);
    if (splits == 1) {
      const float l = sm.red[1][r];
      const float f = l > 0.0f ? 1.0f / (256.0f * l) : 0.0f;
      const __half2 lo = __floats2half2_rn(v.x * f, v.y * f), hi = __floats2half2_rn(v.z * f, v.w * f);
      uint2 packed;
      packed.x = *reinterpret_cast<const uint32_t *>(&lo);
      packed.y = *reinterpret_cast<const uint32_t *>(&hi);
      *reinterpret_cast<uint2 *>(out + (static_cast<int64_t>(t) * hq + r) * kHeadDim + 4 * c4) = packed;
    } else {
      v.x *= 1.0f / 256.0f;
      v.y *= 1.0f / 256.0f;
      v.z *= 1.0f / 256.0f;
      v.w *= 1.0f / 256.0f;
      *reinterpret_cast<float4 *>(partial_o + (pidx0 + static_cast<int64_t>(r) * splits) * kHeadDim + 4 * c4) = v;
    }
  }
  if (splits > 1 && tid < hq) {
    partial_ml[(pidx0 + static_cast<int64_t>(tid) * splits) * 2] = sm.red[0][tid];
    partial_ml[(pidx0 + static_cast<int64_t>(tid) * splits) * 2 + 1] = sm.red[1][tid];
  }
}

/*
 * dsa_combine_kernel: one block per (row, head). Warp 0 takes the splits' maxima and sums, 32 at a time, and keeps
 * each split's weight exp(m_s - m) in shared memory; then every thread adds its dimension of the weighted partial
 * outputs. A split without entries writes no partial output (only m = -FLT_MAX, l = 0): its weight is 0, and its
 * partial output is not read (the workspace holds whatever was there before).
 */
__global__ void __launch_bounds__(kHeadDim) dsa_combine_kernel(half *out, const float *partial_o,
                                                               const float *partial_ml, int hq, int splits) {
  __shared__ float wts[kMaxSplits];
  __shared__ float inv_l;
  const int t = blockIdx.x, head = blockIdx.y, d = threadIdx.x, lane = d & 31;
  const int64_t base = (static_cast<int64_t>(t) * hq + head) * splits;
  if (d < 32) {
    float m = -FLT_MAX;
    for (int s = lane; s < splits; s += 32) m = fmaxf(m, partial_ml[(base + s) * 2]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float l = 0.0f;
    for (int s = lane; s < splits; s += 32) {
      const float ms = partial_ml[(base + s) * 2];
      const float w = ms == -FLT_MAX ? 0.0f : expf(ms - m);
      wts[s] = w;
      l += partial_ml[(base + s) * 2 + 1] * w;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
    if (lane == 0) inv_l = l > 0.0f ? 1.0f / l : 0.0f;
  }
  __syncthreads();
  constexpr int kU = 16;
  float o = 0.0f;
  for (int s0 = 0; s0 < splits; s0 += kU) {
    float os[kU];
#pragma unroll
    for (int u = 0; u < kU; ++u)
      os[u] = s0 + u < splits && wts[s0 + u] != 0.0f ? partial_o[(base + s0 + u) * kHeadDim + d] : 0.0f;
#pragma unroll
    for (int u = 0; u < kU; ++u)
      if (s0 + u < splits && wts[s0 + u] != 0.0f) o += os[u] * wts[s0 + u];
  }
  out[(static_cast<int64_t>(t) * hq + head) * kHeadDim + d] = __float2half_rn(o * inv_l);
}

template <int kMT>
int launch_score(int blocks_per_sm, cudaStream_t stream, float *scores, int64_t ld, int *hist, const half *q,
                 const float *w, const uint8_t *idx_k, const float *idx_s, const int *block_tables, int table_width,
                 const int *query_start, const int *context_lens, int num_groups, int groups_per_seq, int bs_shift,
                 int top, int row0, int rows) {
  const int bytes = static_cast<int>(sizeof(ScoreSmem<kMT>));
  static const cudaError_t set =
      cudaFuncSetAttribute(dsa_score_kernel<kMT>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
  if (set != cudaSuccess) return static_cast<int>(set);
  static int per_sm = 0, sms = 0;
  if (per_sm == 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, dsa_score_kernel<kMT>, 128, bytes);
    if (per_sm < 1) per_sm = 1;
  }
  const int grid = sms * (blocks_per_sm > 0 ? min(blocks_per_sm, per_sm) : per_sm);
  dsa_score_kernel<kMT><<<grid, 128, bytes, stream>>>(scores, ld, hist, q, w, idx_k, idx_s, block_tables, table_width,
                                                      query_start, context_lens, num_groups, groups_per_seq, bs_shift,
                                                      top, row0, rows);
  return SEVENTY_OK;
}

}  // namespace
}  // namespace seventy

SEVENTY_API int seventy_dsa_index_prep(void *q_out, float *w_out, void *idx_k, float *idx_s, const void *q_raw,
                                       int64_t q_ld, const void *k_raw, int64_t k_ld, const void *w_raw, int64_t w_ld,
                                       int raw_half, const float *k_norm_w, const float *k_norm_b, const int *slots,
                                       int block_size, int tokens, float eps, float weight_scale,
                                       cudaStream_t stream) {
  using namespace seventy;
  int bs_shift = 0;
  while ((1 << bs_shift) < block_size) ++bs_shift;
  if (block_size < 1 || (1 << bs_shift) != block_size) return SEVENTY_ERR_INVALID_ARGUMENT;
  if (q_out == nullptr || w_out == nullptr || idx_k == nullptr || idx_s == nullptr || q_raw == nullptr ||
      k_raw == nullptr || w_raw == nullptr || k_norm_w == nullptr || k_norm_b == nullptr || slots == nullptr ||
      tokens < 0 || q_ld < kIdxHeads * kIdxDim || k_ld < kIdxDim || w_ld < kIdxHeads)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (tokens == 0) return SEVENTY_OK;
  const dim3 grid(tokens, kIdxHeads + 1);
  if (raw_half)
    dsa_index_prep_kernel<half><<<grid, kIdxDim, 0, stream>>>(
        static_cast<half *>(q_out), w_out, static_cast<uint8_t *>(idx_k), idx_s, static_cast<const half *>(q_raw),
        q_ld, static_cast<const half *>(k_raw), k_ld, static_cast<const half *>(w_raw), w_ld, k_norm_w, k_norm_b,
        slots, bs_shift, eps, weight_scale);
  else
    dsa_index_prep_kernel<float><<<grid, kIdxDim, 0, stream>>>(
        static_cast<half *>(q_out), w_out, static_cast<uint8_t *>(idx_k), idx_s, static_cast<const float *>(q_raw),
        q_ld, static_cast<const float *>(k_raw), k_ld, static_cast<const float *>(w_raw), w_ld, k_norm_w, k_norm_b,
        slots, bs_shift, eps, weight_scale);
  return launch_status();
}

SEVENTY_API int seventy_dsa_kv_prep(void *q_out, void *k_cache, void *v_cache, float *k_scale, float *v_scale,
                                    int kv_int8, const void *q, const void *k, const void *v, int64_t ld,
                                    const int *slots, int tokens, int hq, cudaStream_t stream) {
  using namespace seventy;
  if (q_out == nullptr || k_cache == nullptr || v_cache == nullptr || q == nullptr || k == nullptr || v == nullptr ||
      slots == nullptr || tokens < 0 || hq < 1 || (kv_int8 && (k_scale == nullptr || v_scale == nullptr)))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (tokens == 0) return SEVENTY_OK;
  const dim3 grid(tokens, hq + 2);
  if (kv_int8)
    dsa_kv_prep_kernel<int8_t><<<grid, kHeadDim, 0, stream>>>(
        static_cast<half *>(q_out), static_cast<int8_t *>(k_cache), static_cast<int8_t *>(v_cache), k_scale, v_scale,
        static_cast<const half *>(q), static_cast<const half *>(k), static_cast<const half *>(v), ld, slots, hq);
  else
    dsa_kv_prep_kernel<half><<<grid, kHeadDim, 0, stream>>>(
        static_cast<half *>(q_out), static_cast<half *>(k_cache), static_cast<half *>(v_cache), nullptr, nullptr,
        static_cast<const half *>(q), static_cast<const half *>(k), static_cast<const half *>(v), ld, slots, hq);
  return launch_status();
}

SEVENTY_API int seventy_dsa_select(int *sel, int width, float *scores, int64_t ld, int *hist, int *counts, void *cand,
                                   int cap, uint32_t *bits, uint32_t *ties, int64_t bits_ld, const void *q,
                                   const float *w, const void *idx_k, const float *idx_s, const int *block_tables,
                                   int table_width, const int *query_start, const int *context_lens, int num_seqs,
                                   int max_rows_per_seq, int row0, int rows, int top, int block_size,
                                   int score_blocks, int collect_blocks, cudaStream_t stream) {
  using namespace seventy;
  if (sel == nullptr || scores == nullptr || hist == nullptr || counts == nullptr || cand == nullptr ||
      bits == nullptr || ties == nullptr || bits_ld * 32 < ld || q == nullptr ||
      w == nullptr || idx_k == nullptr ||
      idx_s == nullptr || block_tables == nullptr || query_start == nullptr || context_lens == nullptr ||
      num_seqs < 1 || rows < 0 || row0 < 0 || top < 1 || top > kMaxTop || width < top || cap < 1 || block_size < 1 ||
      max_rows_per_seq < 1 || collect_blocks < 1 || ld < top)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (rows == 0) return SEVENTY_OK;
  int bs_shift = 0;
  while ((1 << bs_shift) < block_size) ++bs_shift;
  if ((1 << bs_shift) != block_size) return SEVENTY_ERR_INVALID_ARGUMENT;
  const half *qh = static_cast<const half *>(q);
  const uint8_t *keys = static_cast<const uint8_t *>(idx_k);
  const int mt = max_rows_per_seq <= 2 ? 1 : max_rows_per_seq <= 4 ? 2 : 4;
  const int groups_per_seq = (max_rows_per_seq + 2 * mt - 1) / (2 * mt);
  const int num_groups = num_seqs * groups_per_seq;
  if (num_groups > kMaxGroups) return SEVENTY_ERR_INVALID_ARGUMENT;
  int code;
  if (mt == 1)
    code = launch_score<1>(score_blocks, stream, scores, ld, hist, qh, w, keys, idx_s, block_tables, table_width,
                           query_start, context_lens, num_groups, groups_per_seq, bs_shift, top, row0, rows);
  else if (mt == 2)
    code = launch_score<2>(score_blocks, stream, scores, ld, hist, qh, w, keys, idx_s, block_tables, table_width,
                           query_start, context_lens, num_groups, groups_per_seq, bs_shift, top, row0, rows);
  else
    code = launch_score<4>(score_blocks, stream, scores, ld, hist, qh, w, keys, idx_s, block_tables, table_width,
                           query_start, context_lens, num_groups, groups_per_seq, bs_shift, top, row0, rows);
  if (code != SEVENTY_OK) return code;
  uint2 *cands = static_cast<uint2 *>(cand);
  dsa_collect_kernel<<<dim3(collect_blocks, rows), 256, 0, stream>>>(bits, bits_ld, cands, cap, counts, scores, ld,
                                                                     hist, query_start, context_lens, num_seqs, top,
                                                                     row0);
  dsa_finish_kernel<<<rows, kFinishThreads, 0, stream>>>(sel, width, bits, ties, bits_ld, cands, cap, counts, hist,
                                                         scores, ld, query_start, context_lens, num_seqs, top, row0);
  return launch_status();
}

SEVENTY_API int seventy_dsa_combine(void *out, const float *workspace, int rows, int hq, int splits,
                                    cudaStream_t stream) {
  using namespace seventy;
  if (out == nullptr || workspace == nullptr || rows < 0 || hq < 1 || splits < 1 || splits > kMaxSplits)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (rows == 0) return SEVENTY_OK;
  const float *po = workspace;
  const float *pml = po + static_cast<int64_t>(rows) * hq * splits * kHeadDim;
  dsa_combine_kernel<<<dim3(rows, hq), kHeadDim, 0, stream>>>(static_cast<half *>(out), po, pml, hq, splits);
  return launch_status();
}

SEVENTY_API int seventy_dsa_attention(void *out, float *workspace, const void *q, const void *k_cache,
                                      const void *v_cache, const float *k_scale, const float *v_scale, const int *sel,
                                      int width, const int *block_tables, int table_width, const int *query_start,
                                      int num_seqs, int row0, int rows, int block_size, int hq, int splits,
                                      int tiles_per_split, float scale, cudaStream_t stream) {
  using namespace seventy;
  if (out == nullptr || q == nullptr || k_cache == nullptr || v_cache == nullptr || k_scale == nullptr ||
      v_scale == nullptr || sel == nullptr || block_tables == nullptr || query_start == nullptr || num_seqs < 1 ||
      rows < 0 || hq < 1 || hq > kAttnHeads || splits < 1 || splits > kMaxSplits || tiles_per_split < 1 ||
      width < 1 ||
      (splits > 1 && workspace == nullptr) ||
      static_cast<int64_t>(splits) * tiles_per_split * kAttnTile < width)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  int bs_shift = 0;
  while ((1 << bs_shift) < block_size) ++bs_shift;
  if ((1 << bs_shift) != block_size) return SEVENTY_ERR_INVALID_ARGUMENT;
  if (rows == 0) return SEVENTY_OK;
  float *po = workspace;
  float *pml = splits > 1 ? po + static_cast<int64_t>(rows) * hq * splits * kHeadDim : nullptr;
  dsa_attention_kernel<<<dim3(splits, rows), 128, 0, stream>>>(
      static_cast<half *>(out), po, pml, static_cast<const half *>(q), static_cast<const int8_t *>(k_cache),
      static_cast<const int8_t *>(v_cache), k_scale, v_scale, sel, width, block_tables, table_width, query_start,
      num_seqs, bs_shift, hq, splits, tiles_per_split, scale, row0);
  if (splits > 1)
    dsa_combine_kernel<<<dim3(rows, hq), kHeadDim, 0, stream>>>(static_cast<half *>(out), po, pml, hq, splits);
  return launch_status();
}
