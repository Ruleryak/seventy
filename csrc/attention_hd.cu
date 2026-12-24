#include <cfloat>
#include <mma.h>

#include "attention_hd_warp.cuh"
#include "common.cuh"
#include "verify_int8.cuh"

#include <climits>
#include <cstdlib>
#include <cstring>

/*
 * Attention over the paged KV cache for heads of D = 128 values (families whose heads are not 256 values: MiniCPM5).
 * The projection row is [per query head: query D | gate D][keys hkv * D][values hkv * D], or without a gate (gated 0)
 * [queries hq * D][keys][values]. Queries and
 * keys take RoPE on their first rotary_dim values (rotate-half pairs j, j + rotary_dim / 2, the temporal row of the
 * positions) and no norm. The output is FP16 [T, hq * D]: the attention, times sigmoid(gate) when gated.
 *
 * attn_prep_hd: one block of D threads per (token, head). Query heads: rotated query, rounded to FP16, to q_out
 * [T, hq, D]. KV heads: the rotated key and the raw value to the paged caches at the token's slot (INT8 with one FP32
 * scale per token and head, amax / 127, or FP16), as csrc/attention.cu attn_prep_kernel does for heads of 256.
 *
 * decode_attention_hd: steps with few new tokens per sequence (decode, speculative verify, short chunks): one block
 * per (context split, sequence, KV head, group of up to 64 query rows), WMMA tiles, then a combine kernel that merges
 * the splits and gates. INT8 caches with blocks of a power of 2 tokens, 8 or more: up to 16 rows (decode),
 * decode_i8w_hd (csrc/attention_hd_warp.cu); more than 16 rows with verify_from > 0, decode_i8w_hd per 16 rows
 * (per-token blocks, split_cap splits) for the sequences with fewer context keys than verify_from and verify_i8_hd
 * (csrc/attention_hd_verify.cu) for the others; else more than 32 rows verify_i8_hd; all three with combine_w_kernel.
 * The other steps on INT8 caches with blocks of a power of 2 tokens: decode_i8_hd_kernel (8 warps, 128-key tiles,
 * the INT8 methods of csrc/verify_int8.cu); other caches decode_mma_hd_kernel (4 warps, 64-key tiles).
 *
 * prefill_attention_hd: csrc/flash_attention.cu's flash_attention_wmma for heads of D: one block of 8 warps per
 * (64-token query tile of one sequence, query head), 64-key tiles on WMMA 16 x 16 x 16 tiles, online softmax in FP32,
 * P rounded to FP16, gated FP16 output.
 */

namespace seventy {
namespace {

constexpr int kHdTile = 64;
constexpr int kHdWarps = 8;
constexpr int kHdThreads = kHdWarps * 32;

__device__ __forceinline__ float hd_block_max(float v, float *scratch) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int warps = (blockDim.x + 31) >> 5;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  __syncthreads();
  if (lane == 0) scratch[warp] = v;
  __syncthreads();
  v = (lane < warps) ? scratch[lane] : 0.0f;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

template <int D, typename T>
__device__ __forceinline__ void hd_store(T *cache, float *scales, int64_t vec, float x, float *scratch);

template <>
__device__ __forceinline__ void hd_store<128, half>(half *cache, float *, int64_t vec, float x, float *) {
  cache[vec * 128 + threadIdx.x] = __float2half_rn(x);
}

template <>
__device__ __forceinline__ void hd_store<128, int8_t>(int8_t *cache, float *scales, int64_t vec, float x,
                                                      float *scratch) {
  const float amax = hd_block_max(fabsf(x), scratch);
  const float scale = amax / 127.0f;
  const float q = scale > 0.0f ? fminf(fmaxf(rintf(x / scale), -127.0f), 127.0f) : 0.0f;
  cache[vec * 128 + threadIdx.x] = static_cast<int8_t>(q);
  if (threadIdx.x == 0) scales[vec] = scale;
}

template <int D, typename T>
__global__ void __launch_bounds__(D) attn_prep_hd_kernel(half *q_out, T *k_cache, T *v_cache, float *k_scale,
                                                         float *v_scale, const half *qkv, int ld,
                                                         const int64_t *positions, const float *inv_freq,
                                                         float rope_scale, int rotary_dim, const int *slots, int hq,
                                                         int hkv, int gated) {
  __shared__ float scratch[32];
  __shared__ float vals[D];
  const int qw = gated ? 2 * D : D;
  const int t = blockIdx.x;
  const int head = blockIdx.y;
  const int d = threadIdx.x;
  const bool is_q = head < hq;
  const int kv = head - hq;
  const half *row = qkv + static_cast<int64_t>(t) * ld;
  vals[d] = __half2float(is_q ? row[head * qw + d] : row[hq * qw + kv * D + d]);
  __syncthreads();
  const int half_rot = rotary_dim / 2;
  float r = vals[d];
  if (d < rotary_dim) {
    const int i = d < half_rot ? d : d - half_rot;
    float sn, cs;
    sincosf(static_cast<float>(positions[t]) * inv_freq[i], &sn, &cs);
    sn *= rope_scale;
    cs *= rope_scale;
    r = d < half_rot ? vals[d] * cs - vals[d + half_rot] * sn : vals[d] * cs + vals[d - half_rot] * sn;
  }
  const half out = __float2half_rn(r);
  if (is_q) {
    q_out[(static_cast<int64_t>(t) * hq + head) * D + d] = out;
  } else {
    const int64_t vec = static_cast<int64_t>(slots[t]) * hkv + kv;
    hd_store<D, T>(k_cache, k_scale, vec, __half2float(out), scratch);
    hd_store<D, T>(v_cache, v_scale, vec, __half2float(row[hq * qw + hkv * D + kv * D + d]), scratch);
  }
}

constexpr int kMmaSplitKeys = 64;
constexpr int kCombineSplits = 256;

/*
 * combine_hd_kernel: one block per (token, query head) merges the context splits of decode_attention_hd. Warp 0 forms
 * the weight exp(m_s - m) of each split and the sum l of the split sums. Warp g then adds the weighted partial outputs
 * of splits g, g + 4, ... (16-byte loads of 4 columns per lane; the splits past the last multiple of 4 go to warp 0),
 * and the 4 sums add as (0 + 1) + (2 + 3), times 1 / l, then times the sigmoid of the gate.
 */
template <int D>
__global__ void __launch_bounds__(D) combine_hd_kernel(half *out, const float *partial_o, const float *partial_ml,
                                                       const half *qkv, int ld, int hq, int splits, int gated,
                                                       const int *query_start, const int *context_lens,
                                                       int split_keys) {
  const int t = blockIdx.x;
  const int head = blockIdx.y;
  const int d = threadIdx.x;
  int b = 0;
  while (query_start[b + 1] <= t) ++b;
  const int total = context_lens[b] + query_start[b + 1] - query_start[b];
  const int used = max(1, min(splits, (total + split_keys - 1) / split_keys));
  const int64_t base = (static_cast<int64_t>(t) * hq + head) * splits;
  __shared__ float wgt[kCombineSplits];
  __shared__ float stat[2];
  const int n = min(used, kCombineSplits);
  if (d < 32) {
    float m = -FLT_MAX;
    for (int s = d; s < n; s += 32) m = fmaxf(m, partial_ml[(base + s) * 2]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float l = 0.0f;
    for (int s = d; s < n; s += 32) {
      const float ms = partial_ml[(base + s) * 2];
      const float w = ms == -FLT_MAX ? 0.0f : expf(ms - m);
      wgt[s] = w;
      l += partial_ml[(base + s) * 2 + 1] * w;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
    if (d == 0) stat[0] = 1.0f / l;
  }
  __syncthreads();
  static_assert(D == 128, "four groups of 32 lanes with 4 values each");
  __shared__ float4 part[4][D / 4];
  const int group = d >> 5, col = d & 31, whole = n & ~3;
  const float4 *po = reinterpret_cast<const float4 *>(partial_o + base * D) + col;
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  auto add = [&](int i) {
    const float w = wgt[i];
    const float4 x = po[static_cast<int64_t>(i) * (D / 4)];
    acc.x += w == 0.0f ? 0.0f : w * x.x;
    acc.y += w == 0.0f ? 0.0f : w * x.y;
    acc.z += w == 0.0f ? 0.0f : w * x.z;
    acc.w += w == 0.0f ? 0.0f : w * x.w;
  };
#pragma unroll 4
  for (int i = group; i < whole; i += 4) add(i);
  if (group == 0)
    for (int i = whole; i < n; ++i) add(i);
  part[group][col] = acc;
  __syncthreads();
  const float *pf = reinterpret_cast<const float *>(part);
  const float o0 = pf[d], o1 = pf[D + d], o2 = pf[2 * D + d], o3 = pf[3 * D + d];
  const float a = __half2float(__float2half_rn(((o0 + o1) + (o2 + o3)) * stat[0]));
  if (!gated) {
    out[(static_cast<int64_t>(t) * hq + head) * D + d] = __float2half_rn(a);
    return;
  }
  const float g = __half2float(qkv[static_cast<int64_t>(t) * ld + head * 2 * D + D + d]);
  out[(static_cast<int64_t>(t) * hq + head) * D + d] = __float2half_rn(a / (1.0f + expf(-g)));
}

/*
 * The merge of seventy_decode_attention_hd_canon: row t reads the ranges of its own keys (its sequence's context plus
 * its place in the step plus one) at canon entries per row, in range order.
 */
__global__ void __launch_bounds__(128) combine_hd_canon_kernel(half *out, const float *partial_o,
                                                               const float *partial_ml, const half *qkv, int ld,
                                                               int hq, int gated, const int *query_start,
                                                               const int *context_lens, int num_seqs, int canon) {
  const int t = blockIdx.x;
  const int head = blockIdx.y;
  const int d = threadIdx.x;
  int b = 0;
  while (b + 1 < num_seqs && query_start[b + 1] <= t) ++b;
  const int tiles = (context_lens[b] + (t - query_start[b]) + 1 + 63) / 64;
  const int level = verify_canon_tiles(tiles, canon);
  const int used = (tiles + level - 1) / level;
  const int64_t base = (static_cast<int64_t>(t) * hq + head) * canon;
  float m = -FLT_MAX;
  for (int s = 0; s < used; ++s) m = fmaxf(m, partial_ml[(base + s) * 2]);
  float l = 0.0f, o = 0.0f;
  for (int s = 0; s < used; ++s) {
    const float ms = partial_ml[(base + s) * 2];
    if (ms != -FLT_MAX) {
      const float w = expf(ms - m);
      l += partial_ml[(base + s) * 2 + 1] * w;
      o += partial_o[(base + s) * 128 + d] * w;
    }
  }
  const float a = __half2float(__float2half_rn(o / l));
  if (!gated) {
    out[(static_cast<int64_t>(t) * hq + head) * 128 + d] = __float2half_rn(a);
    return;
  }
  const float g = __half2float(qkv[static_cast<int64_t>(t) * ld + head * 2 * 128 + 128 + d]);
  out[(static_cast<int64_t>(t) * hq + head) * 128 + d] = __float2half_rn(a / (1.0f + expf(-g)));
}

__device__ __forceinline__ int hd_swz(int r) { return (r & 3) | ((r & 8) >> 1); }

__device__ __forceinline__ int hd_a_row(int lane) {
  return (lane & 3) + 8 * ((lane >> 2) & 1) + 4 * ((lane >> 4) & 1);
}

template <typename Frag>
__device__ __forceinline__ void hd_load_a(Frag &a, const half *base, int row0, int chunks_per_row, int k) {
  const int r = row0 + hd_a_row(threadIdx.x & 31);
  const uint4 *rowp = reinterpret_cast<const uint4 *>(base) + r * chunks_per_row;
  const int c = k / 8;
  const uint4 v0 = rowp[c ^ hd_swz(r)], v1 = rowp[(c + 1) ^ hd_swz(r)];
  const half *h0 = reinterpret_cast<const half *>(&v0);
  const half *h1 = reinterpret_cast<const half *>(&v1);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    a.x[i] = h0[i];
    a.x[8 + i] = h1[i];
  }
}

__device__ __forceinline__ int hd_acc_row(int lane, int i) {
  return (lane & 1) + 8 * ((lane >> 2) & 1) + 4 * ((lane >> 4) & 1) + 2 * ((i >> 1) & 1);
}

__device__ __forceinline__ int hd_acc_col(int lane, int i) {
  return 2 * ((lane >> 1) & 1) + 8 * ((lane >> 3) & 1) + (i & 1) + 4 * (i >> 2);
}

__device__ __forceinline__ void hd_int8x4(uint32_t w, float s, half *dst) {
  dst[0] = __float2half_rn(static_cast<float>(static_cast<int8_t>(w & 0xff)) * s);
  dst[1] = __float2half_rn(static_cast<float>(static_cast<int8_t>((w >> 8) & 0xff)) * s);
  dst[2] = __float2half_rn(static_cast<float>(static_cast<int8_t>((w >> 16) & 0xff)) * s);
  dst[3] = __float2half_rn(static_cast<float>(static_cast<int8_t>(w >> 24)) * s);
}

template <int D>
constexpr int kHdLdw = D + 8;
constexpr int kHdLdS = kHdTile + 4;

template <int D>
constexpr int hd_prefill_smem() {
  return (kHdTile * D + kHdTile * kHdLdw<D> + kHdTile * kHdTile) * static_cast<int>(sizeof(half)) +
         (kHdTile * kHdLdS + 3 * kHdTile) * static_cast<int>(sizeof(float));
}

template <int D, typename T>
struct HdTile {
  static constexpr int kPer = 16 / sizeof(T);
  static constexpr int kChunks = kHdTile * D / kPer / kHdThreads;
  uint4 v[kChunks];
  float s[kChunks];
};

template <int D, typename T>
__device__ __forceinline__ void hd_tile_load(HdTile<D, T> &raw, const T *cache, const float *scales, const int *table,
                                             int k0, int n, int block_size, int hkv, int kh) {
  constexpr int kPer = HdTile<D, T>::kPer;
#pragma unroll
  for (int i = 0; i < HdTile<D, T>::kChunks; ++i) {
    const int e = threadIdx.x + i * kHdThreads;
    const int j = e / (D / kPer);
    const int c = (e % (D / kPer)) * kPer;
    raw.v[i] = make_uint4(0, 0, 0, 0);
    raw.s[i] = 0.0f;
    if (j < n) {
      const int pos = k0 + j;
      const int64_t vec = (static_cast<int64_t>(table[pos / block_size]) * block_size + pos % block_size) * hkv + kh;
      raw.v[i] = *reinterpret_cast<const uint4 *>(cache + vec * D + c);
      raw.s[i] = sizeof(T) == 1 ? scales[vec] : 1.0f;
    }
  }
}

template <int D, typename T>
__device__ __forceinline__ void hd_tile_store(half *dst, const HdTile<D, T> &raw) {
  constexpr int kPer = HdTile<D, T>::kPer;
  constexpr int ldw = kHdLdw<D>;
#pragma unroll
  for (int i = 0; i < HdTile<D, T>::kChunks; ++i) {
    const int e = threadIdx.x + i * kHdThreads;
    const int j = e / (D / kPer);
    const int c = (e % (D / kPer)) * kPer;
    if constexpr (sizeof(T) == 2) {
      *reinterpret_cast<uint4 *>(dst + j * ldw + c) = raw.v[i];
    } else {
      half h[16];
      hd_int8x4(raw.v[i].x, raw.s[i], h);
      hd_int8x4(raw.v[i].y, raw.s[i], h + 4);
      hd_int8x4(raw.v[i].z, raw.s[i], h + 8);
      hd_int8x4(raw.v[i].w, raw.s[i], h + 12);
      *reinterpret_cast<uint4 *>(dst + j * ldw + c) = *reinterpret_cast<uint4 *>(h);
      *reinterpret_cast<uint4 *>(dst + j * ldw + c + 8) = *reinterpret_cast<uint4 *>(h + 8);
    }
  }
}

template <int D, typename T>
__global__ void __launch_bounds__(kHdThreads, 1) prefill_attention_hd_kernel(
    half *out, const half *q, const T *k_cache, const T *v_cache, const float *k_scale, const float *v_scale,
    const half *qkv, int ld, const int *tiles, const int *block_tables, int table_width, const int *query_start,
    const int *context_lens, int block_size, int hq, int hkv, float scale, int gated) {
  using namespace nvcuda;
  constexpr int ldw = kHdLdw<D>;
  constexpr int kFrags = D / 2 / 16;
  extern __shared__ __align__(16) unsigned char hd_smem[];
  half *qs = reinterpret_cast<half *>(hd_smem);
  half *kv = qs + kHdTile * D;
  half *ps = kv + kHdTile * ldw;
  float *ss = reinterpret_cast<float *>(ps + kHdTile * kHdTile);
  float *m_s = ss + kHdTile * kHdLdS;
  float *l_s = m_s + kHdTile;
  float *fac_s = l_s + kHdTile;

  const int b = tiles[2 * blockIdx.x];
  const int q0 = tiles[2 * blockIdx.x + 1];
  const int head = blockIdx.y;
  const int kh = head / (hq / hkv);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int t0 = query_start[b];
  const int n_new = query_start[b + 1] - t0;
  const int ctx = context_lens[b];
  const int rows = min(kHdTile, n_new - q0);
  const int key_end = ctx + q0 + rows;
  const int *table = block_tables + static_cast<int64_t>(b) * table_width;
  const int row_tiles = (rows + 15) / 16;
  for (int e = threadIdx.x; e < kHdTile * (D / 8); e += kHdThreads) {
    const int r = e / (D / 8);
    const int c = (e % (D / 8)) * 8;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (r < rows) v = *reinterpret_cast<const uint4 *>(q + (static_cast<int64_t>(t0 + q0 + r) * hq + head) * D + c);
    reinterpret_cast<uint4 *>(qs)[r * (D / 8) + ((c / 8) ^ hd_swz(r))] = v;
  }
  for (int r = threadIdx.x; r < kHdTile; r += kHdThreads) {
    m_s[r] = -FLT_MAX;
    l_s[r] = 0.0f;
  }
  const int rt = warp >> 1, ct = (warp & 1) * 2, cols = (warp & 1) * (D / 2);
  const bool active = rt < row_tiles;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> o[kFrags];
#pragma unroll
  for (int j = 0; j < kFrags; ++j) wmma::fill_fragment(o[j], 0.0f);

  HdTile<D, T> rk, rv;
  hd_tile_load<D, T>(rk, k_cache, k_scale, table, 0, min(kHdTile, key_end), block_size, hkv, kh);
  hd_tile_load<D, T>(rv, v_cache, v_scale, table, 0, min(kHdTile, key_end), block_size, hkv, kh);
  for (int k0 = 0; k0 < key_end; k0 += kHdTile) {
    const int k1 = k0 + kHdTile;
    const int n1 = min(kHdTile, key_end - k1);
    __syncthreads();
    hd_tile_store<D, T>(kv, rk);
    __syncthreads();
    if (k1 < key_end) hd_tile_load<D, T>(rk, k_cache, k_scale, table, k1, n1, block_size, hkv, kh);
    if (active) {
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> s0, s1, s2, s3;
      wmma::fill_fragment(s0, 0.0f);
      wmma::fill_fragment(s1, 0.0f);
      wmma::fill_fragment(s2, 0.0f);
      wmma::fill_fragment(s3, 0.0f);
#pragma unroll 2
      for (int k = 0; k < D; k += 32) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a, a2;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b0, b1, b2, b3;
        hd_load_a(a, qs, rt * 16, D / 8, k);
        hd_load_a(a2, qs, rt * 16, D / 8, k + 16);
        wmma::load_matrix_sync(b0, kv + ct * 16 * ldw + k, ldw);
        wmma::load_matrix_sync(b1, kv + (ct + 1) * 16 * ldw + k, ldw);
        wmma::load_matrix_sync(b2, kv + ct * 16 * ldw + k + 16, ldw);
        wmma::load_matrix_sync(b3, kv + (ct + 1) * 16 * ldw + k + 16, ldw);
        wmma::mma_sync(s0, a, b0, s0);
        wmma::mma_sync(s1, a, b1, s1);
        wmma::mma_sync(s2, a2, b2, s2);
        wmma::mma_sync(s3, a2, b3, s3);
      }
#pragma unroll
      for (int i = 0; i < s0.num_elements; ++i) {
        s0.x[i] += s2.x[i];
        s1.x[i] += s3.x[i];
      }
      wmma::store_matrix_sync(ss + rt * 16 * kHdLdS + ct * 16, s0, kHdLdS, wmma::mem_row_major);
      wmma::store_matrix_sync(ss + rt * 16 * kHdLdS + (ct + 1) * 16, s1, kHdLdS, wmma::mem_row_major);
    }
    __syncthreads();
    hd_tile_store<D, T>(kv, rv);
    if (k1 < key_end) hd_tile_load<D, T>(rv, v_cache, v_scale, table, k1, n1, block_size, hkv, kh);
    {
      const int r = warp * 8 + (lane >> 2);
      const int c0 = (lane & 3) * 16;
      if (warp * 8 < row_tiles * 16) {
        const int limit = ctx + q0 + r;
        float v[16];
        const float4 *src = reinterpret_cast<const float4 *>(ss + r * kHdLdS + c0);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float4 f = src[i];
          v[4 * i] = f.x;
          v[4 * i + 1] = f.y;
          v[4 * i + 2] = f.z;
          v[4 * i + 3] = f.w;
        }
        float mx = -FLT_MAX;
#pragma unroll
        for (int c = 0; c < 16; ++c) {
          const int key = k0 + c0 + c;
          const bool ok = r < rows && key < key_end && key <= limit;
          v[c] = ok ? v[c] * scale : -FLT_MAX;
          mx = fmaxf(mx, v[c]);
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float m_old = m_s[r];
        const float m_new = fmaxf(m_old, mx);
        const float corr = (m_old == -FLT_MAX) ? 0.0f : expf(m_old - m_new);
        float sum = 0.0f;
        half ph[16];
#pragma unroll
        for (int c = 0; c < 16; ++c) {
          ph[c] = __float2half_rn((v[c] == -FLT_MAX) ? 0.0f : expf(v[c] - m_new));
          sum += __half2float(ph[c]);
        }
        uint4 *prow = reinterpret_cast<uint4 *>(ps) + r * (kHdTile / 8);
        prow[(c0 / 8) ^ hd_swz(r)] = *reinterpret_cast<uint4 *>(ph);
        prow[(c0 / 8 + 1) ^ hd_swz(r)] = *reinterpret_cast<uint4 *>(ph + 8);
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        if ((lane & 3) == 0) {
          m_s[r] = m_new;
          l_s[r] = l_s[r] * corr + sum;
          fac_s[r] = corr;
        }
      }
    }
    __syncthreads();
    if (active) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float f = fac_s[rt * 16 + hd_acc_row(lane, i)];
#pragma unroll
        for (int j = 0; j < kFrags; ++j) o[j].x[i] *= f;
      }
#pragma unroll
      for (int k = 0; k < kHdTile; k += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
        hd_load_a(a, ps, rt * 16, kHdTile / 8, k);
#pragma unroll
        for (int j = 0; j < kFrags; ++j) {
          wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> bv;
          wmma::load_matrix_sync(bv, kv + k * ldw + cols + 16 * j, ldw);
          wmma::mma_sync(o[j], a, bv, o[j]);
        }
      }
    }
  }
  if (!active) return;
#pragma unroll
  for (int j = 0; j < kFrags; ++j)
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int row = rt * 16 + hd_acc_row(lane, i);
      if (row >= rows) continue;
      const int col = cols + 16 * j + hd_acc_col(lane, i);
      const int64_t t = t0 + q0 + row;
      const float a = __half2float(__float2half_rn(o[j].x[i] / l_s[row]));
      if (!gated) {
        out[(t * hq + head) * D + col] = __float2half_rn(a);
        continue;
      }
      const float g = __half2float(qkv[t * ld + head * 2 * D + D + col]);
      out[(t * hq + head) * D + col] = __float2half_rn(a / (1.0f + expf(-g)));
    }
}

constexpr int kMmaKeys = 64;
constexpr int kMmaThreads = 128;
constexpr int kHdDecodeMaxRows = 4096;

template <int D, int Rows>
constexpr int hd_decode_mma_smem() {
  return (Rows * D + kMmaKeys * kHdLdw<D> + Rows * kMmaKeys) * static_cast<int>(sizeof(half)) +
         (Rows * kHdLdS + 3 * Rows) * static_cast<int>(sizeof(float));
}

template <int D, typename T>
struct MmaTile {
  static constexpr int kPer = 16 / sizeof(T);
  static constexpr int kChunks = kMmaKeys * D / kPer / kMmaThreads;
  uint4 v[kChunks];
  float s[kChunks];
};

template <int D, typename T>
__device__ __forceinline__ void hd_mma_load(MmaTile<D, T> &raw, const T *cache, const float *scales,
                                            const int *table, int k0, int n, int block_size, int hkv, int kh) {
  constexpr int kPer = MmaTile<D, T>::kPer;
#pragma unroll
  for (int i = 0; i < MmaTile<D, T>::kChunks; ++i) {
    const int e = threadIdx.x + i * kMmaThreads;
    const int j = e / (D / kPer);
    const int c = (e % (D / kPer)) * kPer;
    raw.v[i] = make_uint4(0, 0, 0, 0);
    raw.s[i] = 0.0f;
    if (j < n) {
      const int pos = k0 + j;
      const int64_t vec = (static_cast<int64_t>(table[pos / block_size]) * block_size + pos % block_size) * hkv + kh;
      raw.v[i] = *reinterpret_cast<const uint4 *>(cache + vec * D + c);
      raw.s[i] = sizeof(T) == 1 ? scales[vec] : 1.0f;
    }
  }
}

template <int D, typename T>
__device__ __forceinline__ void hd_mma_store(half *dst, const MmaTile<D, T> &raw) {
  constexpr int kPer = MmaTile<D, T>::kPer;
  constexpr int ldw = kHdLdw<D>;
#pragma unroll
  for (int i = 0; i < MmaTile<D, T>::kChunks; ++i) {
    const int e = threadIdx.x + i * kMmaThreads;
    const int j = e / (D / kPer);
    const int c = (e % (D / kPer)) * kPer;
    if constexpr (sizeof(T) == 2) {
      *reinterpret_cast<uint4 *>(dst + j * ldw + c) = raw.v[i];
    } else {
      half h[16];
      hd_int8x4(raw.v[i].x, raw.s[i], h);
      hd_int8x4(raw.v[i].y, raw.s[i], h + 4);
      hd_int8x4(raw.v[i].z, raw.s[i], h + 8);
      hd_int8x4(raw.v[i].w, raw.s[i], h + 12);
      *reinterpret_cast<uint4 *>(dst + j * ldw + c) = *reinterpret_cast<uint4 *>(h);
      *reinterpret_cast<uint4 *>(dst + j * ldw + c + 8) = *reinterpret_cast<uint4 *>(h + 8);
    }
  }
}

/*
 * decode_mma_hd_kernel: attention of the few new tokens of each sequence over its cached tokens, on WMMA tiles. One
 * block of 4 warps per (context split, sequence, KV head, group of Rows query rows; row r of a sequence is token
 * r / group, head r % group), 64-key tiles, an online softmax in FP32. Each warp computes S for its 16 keys of the
 * tile over all row tiles; the softmax takes 2 threads per row; each warp computes 32 output columns of O += P V. P
 * is rounded to FP16 and the row sums are of the rounded P (as prefill_attention_hd_kernel). The unnormalized partial
 * outputs, row maxima and sums go to the workspace, which combine_hd_kernel merges.
 */
template <int D, int Rows, typename T>
__global__ void __launch_bounds__(kMmaThreads) decode_mma_hd_kernel(
    float *partial_o, float *partial_ml, const half *q, const T *k_cache, const T *v_cache, const float *k_scale,
    const float *v_scale, const int *block_tables, int table_width, const int *query_start, const int *context_lens,
    int block_size, int hq, int hkv, int max_splits, float scale, int row_groups) {
  using namespace nvcuda;
  constexpr int ldw = kHdLdw<D>;
  constexpr int kColFrags = D / 4 / 16;
  constexpr int kRowTiles = Rows / 16;
  extern __shared__ __align__(16) unsigned char mma_smem[];
  half *qs = reinterpret_cast<half *>(mma_smem);
  half *kv = qs + Rows * D;
  half *ps = kv + kMmaKeys * ldw;
  float *ss = reinterpret_cast<float *>(ps + Rows * kMmaKeys);
  float *m_s = ss + Rows * kHdLdS;
  float *l_s = m_s + Rows;
  float *fac_s = l_s + Rows;
  const int split = blockIdx.x;
  const int b = blockIdx.y;
  const int kh = blockIdx.z / row_groups;
  const int r0 = (blockIdx.z % row_groups) * Rows;
  const int group = hq / hkv;
  const int t0 = query_start[b];
  const int tokens = query_start[b + 1] - t0;
  const int rows = min(Rows, group * tokens - r0);
  const int ctx = context_lens[b];
  const int total = ctx + tokens;
  const int seq_blocks = (total + block_size - 1) / block_size;
  const int used = max(1, min(max_splits, (total + kMmaSplitKeys - 1) / kMmaSplitKeys));
  const int blocks_per_split = (seq_blocks + used - 1) / used;
  const int first = split < used ? split * blocks_per_split * block_size : total;
  const int last = min(total, first + blocks_per_split * block_size);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (tokens <= 0 || rows <= 0) return;
  auto pidx = [&](int r) {
    return (static_cast<int64_t>(t0 + (r0 + r) / group) * hq + kh * group + (r0 + r) % group) * max_splits + split;
  };
  if (first >= last) {
    for (int r = threadIdx.x; r < rows; r += kMmaThreads) {
      partial_ml[pidx(r) * 2] = -FLT_MAX;
      partial_ml[pidx(r) * 2 + 1] = 0.0f;
    }
    return;
  }
  const int *table = block_tables + static_cast<int64_t>(b) * table_width;
  MmaTile<D, T> rk, rv;
  hd_mma_load<D, T>(rk, k_cache, k_scale, table, first, min(kMmaKeys, last - first), block_size, hkv, kh);
  hd_mma_load<D, T>(rv, v_cache, v_scale, table, first, min(kMmaKeys, last - first), block_size, hkv, kh);
  const int row_tiles = (rows + 15) / 16;
  for (int e = threadIdx.x; e < row_tiles * 16 * (D / 8); e += kMmaThreads) {
    const int r = e / (D / 8);
    const int c = (e % (D / 8)) * 8;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (r < rows)
      v = *reinterpret_cast<const uint4 *>(
          q + (static_cast<int64_t>(t0 + (r0 + r) / group) * hq + kh * group + (r0 + r) % group) * D + c);
    reinterpret_cast<uint4 *>(qs)[r * (D / 8) + ((c / 8) ^ hd_swz(r))] = v;
  }
  for (int r = threadIdx.x; r < Rows; r += kMmaThreads) {
    m_s[r] = -FLT_MAX;
    l_s[r] = 0.0f;
  }
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> o[kRowTiles][kColFrags];
#pragma unroll
  for (int rt = 0; rt < kRowTiles; ++rt)
#pragma unroll
    for (int j = 0; j < kColFrags; ++j) wmma::fill_fragment(o[rt][j], 0.0f);
  const int cols = warp * (D / 4);
  for (int k0 = first; k0 < last; k0 += kMmaKeys) {
    const int n = min(kMmaKeys, last - k0);
    __syncthreads();
    hd_mma_store<D, T>(kv, rk);
    __syncthreads();
#pragma unroll
    for (int rt = 0; rt < kRowTiles; ++rt) {
      if (rt < row_tiles) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> sacc;
        wmma::fill_fragment(sacc, 0.0f);
#pragma unroll
        for (int k = 0; k < D; k += 16) {
          wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
          wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bk;
          hd_load_a(a, qs, rt * 16, D / 8, k);
          wmma::load_matrix_sync(bk, kv + warp * 16 * ldw + k, ldw);
          wmma::mma_sync(sacc, a, bk, sacc);
        }
        wmma::store_matrix_sync(ss + rt * 16 * kHdLdS + warp * 16, sacc, kHdLdS, wmma::mem_row_major);
      }
    }
    __syncthreads();
    hd_mma_store<D, T>(kv, rv);
    if (k0 + kMmaKeys < last) {
      const int n1 = min(kMmaKeys, last - k0 - kMmaKeys);
      hd_mma_load<D, T>(rk, k_cache, k_scale, table, k0 + kMmaKeys, n1, block_size, hkv, kh);
      hd_mma_load<D, T>(rv, v_cache, v_scale, table, k0 + kMmaKeys, n1, block_size, hkv, kh);
    }
    {
      constexpr int kTpr = kMmaThreads / Rows;
      constexpr int kKpt = kMmaKeys / kTpr;
      const int r = threadIdx.x / kTpr;
      const int c0 = (threadIdx.x % kTpr) * kKpt;
      if (r < row_tiles * 16) {
        const int limit = ctx + (r0 + r) / group;
        float v[kKpt];
        float mx = -FLT_MAX;
#pragma unroll
        for (int c = 0; c < kKpt; ++c) {
          const int key = k0 + c0 + c;
          const bool ok = r < rows && c0 + c < n && key <= limit;
          v[c] = ok ? ss[r * kHdLdS + c0 + c] * scale : -FLT_MAX;
          mx = fmaxf(mx, v[c]);
        }
#pragma unroll
        for (int o = 1; o < kTpr; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        const float m_old = m_s[r];
        const float m_new = fmaxf(m_old, mx);
        const float corr = (m_old == -FLT_MAX) ? 0.0f : expf(m_old - m_new);
        float sum = 0.0f;
        half ph[kKpt];
#pragma unroll
        for (int c = 0; c < kKpt; ++c) {
          ph[c] = __float2half_rn((v[c] == -FLT_MAX) ? 0.0f : expf(v[c] - m_new));
          sum += __half2float(ph[c]);
        }
        uint4 *prow = reinterpret_cast<uint4 *>(ps) + r * (kMmaKeys / 8);
#pragma unroll
        for (int i = 0; i < kKpt / 8; ++i) prow[(c0 / 8 + i) ^ hd_swz(r)] = *reinterpret_cast<uint4 *>(ph + 8 * i);
#pragma unroll
        for (int o = 1; o < kTpr; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        __syncwarp();
        if (threadIdx.x % kTpr == 0) {
          m_s[r] = m_new;
          l_s[r] = l_s[r] * corr + sum;
          fac_s[r] = corr;
        }
      }
    }
    __syncthreads();
#pragma unroll
    for (int rt = 0; rt < kRowTiles; ++rt) {
      if (rt < row_tiles) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float f = fac_s[rt * 16 + hd_acc_row(lane, i)];
#pragma unroll
          for (int j = 0; j < kColFrags; ++j) o[rt][j].x[i] *= f;
        }
#pragma unroll
        for (int k = 0; k < kMmaKeys; k += 16) {
          wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
          hd_load_a(a, ps, rt * 16, kMmaKeys / 8, k);
#pragma unroll
          for (int j = 0; j < kColFrags; ++j) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> bv;
            wmma::load_matrix_sync(bv, kv + k * ldw + cols + 16 * j, ldw);
            wmma::mma_sync(o[rt][j], a, bv, o[rt][j]);
          }
        }
      }
    }
  }
#pragma unroll
  for (int rt = 0; rt < kRowTiles; ++rt) {
    if (rt < row_tiles) {
#pragma unroll
      for (int j = 0; j < kColFrags; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int row = rt * 16 + hd_acc_row(lane, i);
          if (row < rows) partial_o[pidx(row) * D + cols + 16 * j + hd_acc_col(lane, i)] = o[rt][j].x[i];
        }
    }
  }
  __syncthreads();
  for (int r = threadIdx.x; r < rows; r += kMmaThreads) {
    partial_ml[pidx(r) * 2] = m_s[r];
    partial_ml[pidx(r) * 2 + 1] = l_s[r];
  }
}

template <int D, int Rows, typename T>
int decode_mma_rows(float *po, float *pml, const half *q, const T *k, const T *v, const float *ks, const float *vs,
                    const int *block_tables, int table_width, const int *query_start, const int *context_lens,
                    int num_seqs, int rows, int block_size, int hq, int hkv, int splits, float scale,
                    cudaStream_t stream) {
  constexpr int smem = hd_decode_mma_smem<D, Rows>();
  if (smem > 48 * 1024) {
    const cudaError_t e = cudaFuncSetAttribute(decode_mma_hd_kernel<D, Rows, T>,
                                               cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (e != cudaSuccess) return static_cast<int>(e);
  }
  const int row_groups = (rows + Rows - 1) / Rows;
  decode_mma_hd_kernel<D, Rows, T><<<dim3(splits, num_seqs, hkv * row_groups), kMmaThreads, smem, stream>>>(
      po, pml, q, k, v, ks, vs, block_tables, table_width, query_start, context_lens, block_size, hq, hkv, splits,
      scale, row_groups);
  return SEVENTY_OK;
}

template <int D, typename T>
int decode_mma_hd_launch(float *po, float *pml, const half *q, const T *k, const T *v, const float *ks,
                         const float *vs, const int *block_tables, int table_width, const int *query_start,
                         const int *context_lens, int num_seqs, int rows, int block_size, int hq, int hkv,
                         int splits, float scale, cudaStream_t stream) {
  if (rows <= 16)
    return decode_mma_rows<D, 16, T>(po, pml, q, k, v, ks, vs, block_tables, table_width, query_start, context_lens,
                                     num_seqs, rows, block_size, hq, hkv, splits, scale, stream);
  if (rows <= 32)
    return decode_mma_rows<D, 32, T>(po, pml, q, k, v, ks, vs, block_tables, table_width, query_start, context_lens,
                                     num_seqs, rows, block_size, hq, hkv, splits, scale, stream);
  return decode_mma_rows<D, 64, T>(po, pml, q, k, v, ks, vs, block_tables, table_width, query_start, context_lens,
                                   num_seqs, rows, block_size, hq, hkv, splits, scale, stream);
}

/*
 * decode_i8_hd_kernel: decode_attention_hd on an INT8 cache with blocks of 2^block_shift tokens, for up to 16 MT
 * query rows per block (row r of a sequence is token r / group, head r % group). The INT8 methods of
 * csrc/verify_int8.cu (verify_int8_kernel, head size 256) on heads of 128: one block of 8 warps per (split of whole
 * 128-key tiles, sequence, KV head, row group). Per tile:
 *   - K, V (128 keys x 128 bytes each) and their scales are in registers from the previous iteration and go to
 *     shared memory as INT8; the block-table entries for the tile after it load one iteration earlier.
 *   - Warp w computes S = Q K^T for keys 16 w .. 16 w + 15 and all row tiles. K converts to exact FP16 integers while
 *     its col_major B fragments load (lane l holds key (l & 3) + 8 ((l >> 3) & 1) + 4 ((l >> 4) & 1), values 0..15
 *     in order). The K scale multiplies each score column in FP32.
 *   - The softmax runs on the accumulator registers; the row maxima and sums of the 8 warps add through shared
 *     memory, and every lane keeps the running maximum and sum of its rows in registers. The V scale times 256
 *     multiplies each P column before P is rounded to FP16; the output is divided by 256 at the end.
 *   - Warp w computes O += P V for output columns 16 w .. 16 w + 15; V converts while its B fragments load.
 * Precision: FP16 Q, K, V and P operands with FP32 accumulation and FP32 softmax statistics.
 */
constexpr int kI8Keys = 128;
constexpr int kI8Warps = 8;
constexpr int kI8Threads = kI8Warps * 32;
constexpr int kI8KvLd = 128 + 16;
constexpr int kI8QLd = 128 + 8;

template <int MT>
struct HdI8Smem {
  alignas(16) half q[MT * 16 * kI8QLd];
  alignas(16) uint8_t k[kI8Keys * kI8KvLd];
  alignas(16) uint8_t v[kI8Keys * kI8KvLd];
  alignas(16) half p[MT * 16 * kI8QLd];
  float red_max[kI8Warps][MT * 16];
  float red_sum[kI8Warps][MT * 16];
  float ks[kI8Keys];
  float vs[kI8Keys];
};

/* Bytes 0, 1 (lo) or 2, 3 (hi) of four int8 values as two exact FP16 integers (csrc/verify_int8.cu i8x2_lo). */
__device__ __forceinline__ uint32_t hd_i8x2_lo(uint32_t w) {
  const uint32_t x = __byte_perm(w ^ 0x80808080u, 0x64646464u, 0x4140);
  const __half2 h = __hsub2(*reinterpret_cast<const __half2 *>(&x), __float2half2_rn(1152.f));
  return *reinterpret_cast<const uint32_t *>(&h);
}

__device__ __forceinline__ uint32_t hd_i8x2_hi(uint32_t w) {
  const uint32_t x = __byte_perm(w ^ 0x80808080u, 0x64646464u, 0x4342);
  const __half2 h = __hsub2(*reinterpret_cast<const __half2 *>(&x), __float2half2_rn(1152.f));
  return *reinterpret_cast<const uint32_t *>(&h);
}

/* Byte offset of a Q or P row: bit 6 flips on rows with bit 3 set (csrc/verify_int8.cu swz). */
__device__ __forceinline__ int hd_byte_swz(int row, int byte_off) { return byte_off ^ (((row >> 3) & 1) << 6); }

__device__ __forceinline__ void hd_load_a_byte_swz(
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, half, nvcuda::wmma::row_major> &f, const half *tile,
    int col0, int lane) {
  const int r = (lane & 3) + ((lane >> 2) & 1) * 8 + ((lane >> 4) & 1) * 4;
  const char *p = reinterpret_cast<const char *>(tile) + r * kI8QLd * 2 + hd_byte_swz(r, col0 * 2);
  uint4 *x = reinterpret_cast<uint4 *>(&f.x[0]);
  x[0] = *reinterpret_cast<const uint4 *>(p);
  x[1] = *reinterpret_cast<const uint4 *>(p + 16);
}

__device__ __forceinline__ void hd_ldg_cg_pred(uint4 &r, const void *p, bool pred) {
  asm volatile("{\n\t.reg .pred q;\n\tsetp.ne.b32 q, %5, 0;\n\t@q ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];\n\t}"
               : "+r"(r.x), "+r"(r.y), "+r"(r.z), "+r"(r.w)
               : "l"(p), "r"(static_cast<int>(pred)));
}

__device__ __forceinline__ void hd_ldg_f32_pred(float &r, const void *p, bool pred) {
  asm volatile("{\n\t.reg .pred q;\n\tsetp.ne.b32 q, %2, 0;\n\t@q ld.global.cg.f32 %0, [%1];\n\t}"
               : "+f"(r)
               : "l"(p), "r"(static_cast<int>(pred)));
}

template <int MT>
__global__ void __launch_bounds__(kI8Threads, MT == 1 ? 2 : 1) decode_i8_hd_kernel(
    float *partial_o, float *partial_ml, const half *q, const int8_t *k_cache, const int8_t *v_cache,
    const float *k_scale, const float *v_scale, const int *block_tables, int table_width, const int *query_start,
    const int *context_lens, int block_shift, int hq, int hkv, int max_splits, float scale, int row_groups) {
  using namespace nvcuda;
  constexpr int D = 128;
  constexpr int kRows = MT * 16;
  extern __shared__ __align__(16) unsigned char i8_smem[];
  HdI8Smem<MT> &s = *reinterpret_cast<HdI8Smem<MT> *>(i8_smem);
  const int split = blockIdx.x, b = blockIdx.y;
  const int kh = blockIdx.z / row_groups, r0 = (blockIdx.z % row_groups) * kRows;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int group = hq / hkv;
  const int t0 = query_start[b];
  const int tokens = query_start[b + 1] - t0;
  const int rows = min(kRows, group * tokens - r0);
  if (tokens <= 0 || rows <= 0) return;
  const int ctx = context_lens[b];
  const int total = ctx + tokens;
  const int total_tiles = (total + kI8Keys - 1) / kI8Keys;
  const int used = max(1, min(max_splits, total_tiles));
  auto pidx = [&](int r) {
    const int rr = r0 + r;
    return (static_cast<int64_t>(t0 + rr / group) * hq + kh * group + rr % group) * max_splits + split;
  };
  if (split >= used) {
    for (int r = tid; r < rows; r += kI8Threads) {
      partial_ml[pidx(r) * 2] = -FLT_MAX;
      partial_ml[pidx(r) * 2 + 1] = 0.0f;
    }
    return;
  }
  const int base_tiles = total_tiles / used;
  const int extra = total_tiles - base_tiles * used;
  const int tile0 = split * base_tiles + min(split, extra);
  const int ntiles = base_tiles + (split < extra ? 1 : 0);
  const int row_tiles = (rows + 15) / 16;

  for (int idx = tid; idx < kRows * (D / 8); idx += kI8Threads) {
    const int r = idx / (D / 8), c = idx % (D / 8);
    uint4 val = make_uint4(0, 0, 0, 0);
    if (r < rows) {
      const int rr = r0 + r;
      val = __ldg(reinterpret_cast<const uint4 *>(
                      q + (static_cast<int64_t>(t0 + rr / group) * hq + kh * group + rr % group) * D) +
                  c);
    }
    *reinterpret_cast<uint4 *>(reinterpret_cast<char *>(s.q + r * kI8QLd) + hd_byte_swz(r, c * 16)) = val;
  }

  const int *table = block_tables + static_cast<int64_t>(b) * table_width;
  const int last_block = (total - 1) >> block_shift;
  const int bmask = (1 << block_shift) - 1;
  const int my_tok = tid >> 3, chunk = tid & 7;
  int blk_next[4], blk_scale_next = 0;
  auto lookup = [&](int t) {
    const int tok0 = t * kI8Keys;
#pragma unroll
    for (int j = 0; j < 4; ++j) blk_next[j] = __ldg(table + min((tok0 + my_tok + 32 * j) >> block_shift, last_block));
    if (tid < kI8Keys) blk_scale_next = __ldg(table + min((tok0 + tid) >> block_shift, last_block));
  };
  uint4 pk[4], pv[4];
  float psk = 0.f, psv = 0.f;
  auto load_tile = [&](int t) {
    const int tok0 = t * kI8Keys;
    int blk[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) blk[j] = blk_next[j];
    const int blk_scale = blk_scale_next;
    if (t + 1 < tile0 + ntiles) lookup(t + 1);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int pos = tok0 + my_tok + 32 * j;
      const bool ok = pos < total;
      const int64_t vec = ((static_cast<int64_t>(blk[j]) << block_shift) + (pos & bmask)) * hkv + kh;
      pk[j] = make_uint4(0, 0, 0, 0);
      pv[j] = make_uint4(0, 0, 0, 0);
      hd_ldg_cg_pred(pk[j], k_cache + vec * D + chunk * 16, ok);
      hd_ldg_cg_pred(pv[j], v_cache + vec * D + chunk * 16, ok);
    }
    if (tid < kI8Keys) {
      const int pos = tok0 + tid;
      const bool ok = pos < total;
      const int64_t vec = ((static_cast<int64_t>(blk_scale) << block_shift) + (pos & bmask)) * hkv + kh;
      psk = 0.f;
      psv = 0.f;
      hd_ldg_f32_pred(psk, k_scale + vec, ok);
      hd_ldg_f32_pred(psv, v_scale + vec, ok);
    }
  };
  auto store_tile = [&]() {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int tok = my_tok + 32 * j;
      *reinterpret_cast<uint4 *>(s.k + tok * kI8KvLd + chunk * 16) = pk[j];
      *reinterpret_cast<uint4 *>(s.v + tok * kI8KvLd + chunk * 16) = pv[j];
    }
    if (tid < kI8Keys) {
      s.ks[tid] = psk;
      s.vs[tid] = psv * 256.f;
    }
  };

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> o[MT];
#pragma unroll
  for (int m = 0; m < MT; ++m) wmma::fill_fragment(o[m], 0.f);
  const int ar = (lane & 1) + ((lane >> 2) & 1) * 8 + ((lane >> 4) & 1) * 4;
  const int ac = ((lane >> 1) & 1) * 2 + ((lane >> 3) & 1) * 8;
  const int bn = (lane & 3) + ((lane >> 3) & 1) * 8 + ((lane >> 4) & 1) * 4;
  const int vq = lane & 3;
  const int vn0 = ((lane >> 4) & 1) * 4 + ((lane >> 3) & 1) * 8;
  int len[MT][2];
  float run_max[MT][2], run_sum[MT][2];
#pragma unroll
  for (int m = 0; m < MT; ++m)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int r = m * 16 + ar + 2 * h;
      len[m][h] = r < rows ? ctx + (r0 + r) / group + 1 : 0;
      run_max[m][h] = -INFINITY;
      run_sum[m][h] = 0.f;
    }

  lookup(tile0);
  load_tile(tile0);
  for (int it = 0; it < ntiles; ++it) {
    const int t = tile0 + it;
    store_tile();
    __syncthreads();
    if (it + 1 < ntiles) load_tile(t + 1);
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> sc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) wmma::fill_fragment(sc[m], 0.f);
    {
      const uint8_t *kb = s.k + (warp * 16 + bn) * kI8KvLd;
#pragma unroll
      for (int kk = 0; kk < D; kk += 16) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> kf;
        const uint4 w = *reinterpret_cast<const uint4 *>(kb + kk);
        uint32_t *kx = reinterpret_cast<uint32_t *>(&kf.x[0]);
        kx[0] = hd_i8x2_lo(w.x);
        kx[1] = hd_i8x2_hi(w.x);
        kx[2] = hd_i8x2_lo(w.y);
        kx[3] = hd_i8x2_hi(w.y);
        kx[4] = hd_i8x2_lo(w.z);
        kx[5] = hd_i8x2_hi(w.z);
        kx[6] = hd_i8x2_lo(w.w);
        kx[7] = hd_i8x2_hi(w.w);
#pragma unroll
        for (int m = 0; m < MT; ++m) {
          if (m < row_tiles) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> qa;
            hd_load_a_byte_swz(qa, s.q + m * 16 * kI8QLd, kk, lane);
            wmma::mma_sync(sc[m], qa, kf, sc[m]);
          }
        }
      }
    }
    const int tc = warp * 16 + ac;
    const float ksc[4] = {s.ks[tc], s.ks[tc + 1], s.ks[tc + 4], s.ks[tc + 5]};
    const float vsc[4] = {s.vs[tc], s.vs[tc + 1], s.vs[tc + 4], s.vs[tc + 5]};
    const int col_base = t * kI8Keys + tc;
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int col = col_base + (i & 1) + ((i >> 2) & 1) * 4;
        const int h = (i >> 1) & 1;
        float val = sc[m].x[i] * scale * ksc[(i & 1) + ((i >> 2) & 1) * 2];
        val = col < len[m][h] ? val : -INFINITY;
        sc[m].x[i] = val;
        if (h)
          mx1 = fmaxf(mx1, val);
        else
          mx0 = fmaxf(mx0, val);
      }
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 8));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 8));
      if ((lane & 0xA) == 0) {
        s.red_max[warp][m * 16 + ar] = mx0;
        s.red_max[warp][m * 16 + ar + 2] = mx1;
      }
    }
    __syncthreads();
    float alpha[MT][2];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      float sum[2] = {0.f, 0.f}, sub[2];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r = m * 16 + ar + 2 * h;
        float tmax = s.red_max[0][r];
#pragma unroll
        for (int w = 1; w < kI8Warps; ++w) tmax = fmaxf(tmax, s.red_max[w][r]);
        const float nm = fmaxf(run_max[m][h], tmax);
        alpha[m][h] = run_max[m][h] == -INFINITY ? 0.f : __expf(run_max[m][h] - nm);
        run_max[m][h] = nm;
        sub[h] = nm == -INFINITY ? 0.f : nm;
      }
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        const int h = (i >> 1) & 1;
        const float p0 = __expf(sc[m].x[i] - sub[h]);
        const float p1 = __expf(sc[m].x[i + 1] - sub[h]);
        const int vi = ((i >> 2) & 1) * 2;
        const int row = m * 16 + ar + 2 * h;
        const int cl = tc + ((i >> 2) & 1) * 4;
        *reinterpret_cast<__half2 *>(reinterpret_cast<char *>(s.p + row * kI8QLd) + hd_byte_swz(row, cl * 2)) =
            __floats2half2_rn(p0 * vsc[vi], p1 * vsc[vi + 1]);
        sum[h] += p0 + p1;
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        sum[h] += __shfl_xor_sync(0xffffffffu, sum[h], 2);
        sum[h] += __shfl_xor_sync(0xffffffffu, sum[h], 8);
      }
      if ((lane & 0xA) == 0) {
        s.red_sum[warp][m * 16 + ar] = sum[0];
        s.red_sum[warp][m * 16 + ar + 2] = sum[1];
      }
    }
    __syncthreads();
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r = m * 16 + ar + 2 * h;
        float ts = 0.f;
#pragma unroll
        for (int w = 0; w < kI8Warps; ++w) ts += s.red_sum[w][r];
        run_sum[m][h] = run_sum[m][h] * alpha[m][h] + ts;
      }
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      if (m < row_tiles) {
#pragma unroll
        for (int i = 0; i < 8; ++i) o[m].x[i] *= alpha[m][(i >> 1) & 1];
      }
    }
    {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> pa;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> vb;
      const uint8_t *vcol = s.v + vq * kI8KvLd + warp * 16 + vn0;
#pragma unroll
      for (int kt = 0; kt < kI8Keys / 16; ++kt) {
        uint32_t *vx = reinterpret_cast<uint32_t *>(&vb.x[0]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t w = *reinterpret_cast<const uint32_t *>(vcol + (kt * 16 + 4 * j) * kI8KvLd);
          vx[2 * j] = hd_i8x2_lo(w);
          vx[2 * j + 1] = hd_i8x2_hi(w);
        }
#pragma unroll
        for (int m = 0; m < MT; ++m) {
          if (m < row_tiles) {
            hd_load_a_byte_swz(pa, s.p + m * 16 * kI8QLd, kt * 16, lane);
            wmma::mma_sync(o[m], pa, vb, o[m]);
          }
        }
      }
    }
    __syncthreads();
  }

  constexpr float kInv256 = 1.f / 256.f;
#pragma unroll
  for (int m = 0; m < MT; ++m) {
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
      const int row = m * 16 + ar + ((i >> 1) & 1) * 2;
      const int col = warp * 16 + ac + ((i >> 2) & 1) * 4;
      if (row < rows)
        *reinterpret_cast<float2 *>(partial_o + pidx(row) * D + col) =
            make_float2(o[m].x[i] * kInv256, o[m].x[i + 1] * kInv256);
    }
  }
  if (warp == 0 && (lane & 0xA) == 0) {
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int row = m * 16 + ar + 2 * h;
        if (row < rows) {
          partial_ml[pidx(row) * 2] = run_sum[m][h] > 0.f ? run_max[m][h] : -FLT_MAX;
          partial_ml[pidx(row) * 2 + 1] = run_sum[m][h];
        }
      }
  }
}

template <int MT>
int decode_i8_rows(float *po, float *pml, const half *q, const int8_t *k, const int8_t *v, const float *ks,
                   const float *vs, const int *block_tables, int table_width, const int *query_start,
                   const int *context_lens, int num_seqs, int rows, int block_shift, int hq, int hkv, int splits,
                   float scale, cudaStream_t stream) {
  constexpr int smem = static_cast<int>(sizeof(HdI8Smem<MT>));
  cudaError_t e = cudaFuncSetAttribute(decode_i8_hd_kernel<MT>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  if (e == cudaSuccess)
    e = cudaFuncSetAttribute(decode_i8_hd_kernel<MT>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  if (e != cudaSuccess) return static_cast<int>(e);
  const int row_groups = (rows + MT * 16 - 1) / (MT * 16);
  decode_i8_hd_kernel<MT><<<dim3(splits, num_seqs, hkv * row_groups), kI8Threads, smem, stream>>>(
      po, pml, q, k, v, ks, vs, block_tables, table_width, query_start, context_lens, block_shift, hq, hkv, splits,
      scale, row_groups);
  return SEVENTY_OK;
}

int decode_i8_hd_launch(float *po, float *pml, const half *q, const int8_t *k, const int8_t *v, const float *ks,
                        const float *vs, const int *block_tables, int table_width, const int *query_start,
                        const int *context_lens, int num_seqs, int rows, int block_size, int hq, int hkv, int splits,
                        float scale, cudaStream_t stream) {
  int shift = 0;
  while ((1 << shift) < block_size) ++shift;
  if (rows <= 16)
    return decode_i8_rows<1>(po, pml, q, k, v, ks, vs, block_tables, table_width, query_start, context_lens,
                             num_seqs, rows, shift, hq, hkv, splits, scale, stream);
  if (rows <= 32)
    return decode_i8_rows<2>(po, pml, q, k, v, ks, vs, block_tables, table_width, query_start, context_lens,
                             num_seqs, rows, shift, hq, hkv, splits, scale, stream);
  return decode_i8_rows<4>(po, pml, q, k, v, ks, vs, block_tables, table_width, query_start, context_lens, num_seqs,
                           rows, shift, hq, hkv, splits, scale, stream);
}

template <int D, typename T>
int prefill_hd_launch(half *out, const half *q, const T *k, const T *v, const float *ks, const float *vs,
                      const half *qkv, int ld, const int *tiles, int num_tiles, const int *block_tables,
                      int table_width, const int *query_start, const int *context_lens, int block_size, int hq,
                      int hkv, float scale, int gated, cudaStream_t stream) {
  constexpr int smem = hd_prefill_smem<D>();
  const cudaError_t e =
      cudaFuncSetAttribute(prefill_attention_hd_kernel<D, T>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  if (e != cudaSuccess) return static_cast<int>(e);
  prefill_attention_hd_kernel<D, T><<<dim3(num_tiles, hq), kHdThreads, smem, stream>>>(
      out, q, k, v, ks, vs, qkv, ld, tiles, block_tables, table_width, query_start, context_lens, block_size, hq, hkv,
      scale, gated);
  return launch_status();
}


}  // namespace
}  // namespace seventy

SEVENTY_API int seventy_attn_prep_hd(void *q_out, void *k_cache, void *v_cache, float *k_scale, float *v_scale,
                                     int kv_type, const void *qkv, int ld, const int64_t *positions,
                                     const float *inv_freq, float rope_scale, int rotary_dim, const int *slots,
                                     int tokens, int hq, int hkv, int head_dim, int gated, cudaStream_t stream) {
  using namespace seventy;
  if (q_out == nullptr || k_cache == nullptr || v_cache == nullptr || qkv == nullptr || positions == nullptr ||
      inv_freq == nullptr || slots == nullptr)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (kv_type != 0 && (kv_type != 1 || k_scale == nullptr || v_scale == nullptr)) return SEVENTY_ERR_INVALID_ARGUMENT;
  if (head_dim != 128 || rotary_dim <= 0 || rotary_dim > head_dim || rotary_dim % 2 || hq <= 0 || hkv <= 0 ||
      tokens < 0)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (tokens == 0) return SEVENTY_OK;
  const dim3 grid(tokens, hq + hkv);
  if (kv_type == 1) {
    attn_prep_hd_kernel<128, int8_t><<<grid, 128, 0, stream>>>(
        static_cast<half *>(q_out), static_cast<int8_t *>(k_cache), static_cast<int8_t *>(v_cache), k_scale, v_scale,
        static_cast<const half *>(qkv), ld, positions, inv_freq, rope_scale, rotary_dim, slots, hq, hkv, gated);
  } else {
    attn_prep_hd_kernel<128, half><<<grid, 128, 0, stream>>>(
        static_cast<half *>(q_out), static_cast<half *>(k_cache), static_cast<half *>(v_cache), nullptr, nullptr,
        static_cast<const half *>(qkv), ld, positions, inv_freq, rope_scale, rotary_dim, slots, hq, hkv, gated);
  }
  return launch_status();
}

SEVENTY_API int64_t seventy_decode_attention_hd_workspace(int tokens, int hq, int head_dim, int splits) {
  return static_cast<int64_t>(tokens) * hq * splits * (head_dim + 2) * static_cast<int64_t>(sizeof(float));
}

/* The verify kernel of steps with more than kHdVerifyMinRows query rows per (sequence, KV head) outside the
   row-invariant mode: verify_tile_hd (csrc/attention_hd_tile.cu) above 64 rows, verify_i8_hd up to 64 rows (one
   V100, MiniCPM5 shapes, 1-8 sequences x 2K-128K keys, both in one process: the tile kernel 0-9 % faster at 96, 128,
   256 and 512 rows, up to 14 % slower at 48 and 64 rows). */
static int verify_hd_launch(float *po, float *pml, const half *q, const int8_t *k_cache, const int8_t *v_cache,
                            const float *k_scale, const float *v_scale, const int *block_tables, int table_width,
                            const int *query_start, const int *context_lens, int num_seqs, int rows, int shift, int hq,
                            int hkv, int splits, float scale, cudaStream_t stream,
                            seventy::VerifyShortBelow short_below) {
  if (rows <= 64)
    return seventy::verify_i8_hd_launch(po, pml, q, k_cache, v_cache, k_scale, v_scale, block_tables, table_width,
                                        query_start, context_lens, num_seqs, rows, shift, hq, hkv, splits, scale,
                                        stream, seventy::VerifyCanon{0}, short_below);
  return seventy::verify_tile_hd_launch(po, pml, q, k_cache, v_cache, k_scale, v_scale, block_tables, table_width,
                                        query_start, context_lens, num_seqs, rows, shift, hq, hkv, splits, scale,
                                        stream, short_below);
}

SEVENTY_API int seventy_decode_attention_hd(void *out, const void *q, const void *k_cache, const void *v_cache,
                                            const float *k_scale, const float *v_scale, int kv_type, const void *qkv,
                                            int ld, const int *block_tables, int table_width,
                                            const int *query_start, const int *context_lens, int num_seqs,
                                            int tokens, int max_query_len, int block_size, int hq, int hkv,
                                            int head_dim, int splits, int split_cap, int verify_from, float scale,
                                            int gated, void *workspace, int64_t workspace_bytes, cudaStream_t stream) {
  using namespace seventy;
  if (out == nullptr || q == nullptr || k_cache == nullptr || v_cache == nullptr || qkv == nullptr ||
      block_tables == nullptr || query_start == nullptr || context_lens == nullptr || workspace == nullptr)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  const int rows = hkv > 0 && hq % hkv == 0 ? (hq / hkv) * max_query_len : 0;
  if (head_dim != 128 || rows <= 0 || rows > kHdDecodeMaxRows || splits < 1 || splits > kCombineSplits ||
      block_size < 1)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (workspace_bytes < seventy_decode_attention_hd_workspace(tokens, hq, head_dim, splits))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (kv_type != 0 && (kv_type != 1 || k_scale == nullptr || v_scale == nullptr)) return SEVENTY_ERR_INVALID_ARGUMENT;
  if (num_seqs == 0 || tokens == 0) return SEVENTY_OK;
  auto *po = static_cast<float *>(workspace);
  auto *pml = po + static_cast<int64_t>(tokens) * hq * splits * head_dim;
  const auto *qh = static_cast<const half *>(q);
  const bool i8_kernel = kv_type == 1 && (block_size & (block_size - 1)) == 0;
  static const bool block_kernel =
      getenv("SEVENTY_HD_DECODE") != nullptr && strcmp(getenv("SEVENTY_HD_DECODE"), "block") == 0;
  const bool new_kernels = i8_kernel && block_size >= 8 && !block_kernel;
  const bool warp_kernel = new_kernels && rows <= kHdWarpMaxRows;
  const bool verify_kernel = new_kernels && rows > kHdVerifyMinRows;
  int shift = 0;
  while ((1 << shift) < block_size) ++shift;
  if (new_kernels && rows > kHdWarpMaxRows && verify_from > 0) {
    if (split_cap < 1 || split_cap > splits) return SEVENTY_ERR_INVALID_ARGUMENT;
    if (verify_from < INT_MAX) {
      const int vcode = verify_hd_launch(po, pml, qh, static_cast<const int8_t *>(k_cache),
                                         static_cast<const int8_t *>(v_cache), k_scale, v_scale, block_tables,
                                         table_width, query_start, context_lens, num_seqs, rows, shift, hq, hkv,
                                         splits, scale, stream, VerifyShortBelow{verify_from});
      if (vcode != SEVENTY_OK) return vcode;
    }
    const int dcode = decode_i8w_hd_launch(po, pml, qh, static_cast<const int8_t *>(k_cache),
                                           static_cast<const int8_t *>(v_cache), k_scale, v_scale, block_tables,
                                           table_width, query_start, context_lens, num_seqs, rows, shift, hq, hkv,
                                           splits, split_cap, verify_from, scale, stream);
    if (dcode != SEVENTY_OK) return dcode;
    combine_w_launch(static_cast<half *>(out), po, pml, static_cast<const half *>(qkv), ld, tokens, hq, splits, gated,
                     query_start, context_lens, num_seqs, split_cap, verify_from, stream);
    return launch_status();
  }
  const int code =
      warp_kernel
          ? decode_i8w_hd_launch(po, pml, qh, static_cast<const int8_t *>(k_cache),
                                 static_cast<const int8_t *>(v_cache), k_scale, v_scale, block_tables, table_width,
                                 query_start, context_lens, num_seqs, rows, shift, hq, hkv, splits, splits, INT_MAX,
                                 scale, stream)
      : verify_kernel
          ? verify_hd_launch(po, pml, qh, static_cast<const int8_t *>(k_cache),
                             static_cast<const int8_t *>(v_cache), k_scale, v_scale, block_tables, table_width,
                             query_start, context_lens, num_seqs, rows, shift, hq, hkv, splits, scale, stream,
                             VerifyShortBelow{0})
      : i8_kernel
          ? decode_i8_hd_launch(po, pml, qh, static_cast<const int8_t *>(k_cache),
                                static_cast<const int8_t *>(v_cache), k_scale, v_scale, block_tables, table_width,
                                query_start, context_lens, num_seqs, rows, block_size, hq, hkv, splits, scale, stream)
      : kv_type == 1
          ? decode_mma_hd_launch<128, int8_t>(po, pml, qh, static_cast<const int8_t *>(k_cache),
                                              static_cast<const int8_t *>(v_cache), k_scale, v_scale, block_tables,
                                              table_width, query_start, context_lens, num_seqs, rows, block_size, hq,
                                              hkv, splits, scale, stream)
          : decode_mma_hd_launch<128, half>(po, pml, qh, static_cast<const half *>(k_cache),
                                            static_cast<const half *>(v_cache), nullptr, nullptr, block_tables,
                                            table_width, query_start, context_lens, num_seqs, rows, block_size, hq,
                                            hkv, splits, scale, stream);
  if (code != SEVENTY_OK) return code;
  if (warp_kernel || verify_kernel) {
    combine_w_launch(static_cast<half *>(out), po, pml, static_cast<const half *>(qkv), ld, tokens, hq, splits, gated,
                     nullptr, nullptr, 0, splits, INT_MAX, stream);
    return launch_status();
  }
  combine_hd_kernel<128><<<dim3(tokens, hq), 128, 0, stream>>>(static_cast<half *>(out), po, pml,
                                                               static_cast<const half *>(qkv), ld, hq, splits, gated,
                                                               query_start, context_lens,
                                                               warp_kernel ? kHdWarpSplitKeys
                                                               : i8_kernel ? kI8Keys
                                                                           : kMmaSplitKeys);
  return launch_status();
}

SEVENTY_API int seventy_decode_attention_hd_canon(void *out, const void *q, const void *k_cache, const void *v_cache,
                                                  const float *k_scale, const float *v_scale, const void *qkv, int ld,
                                                  const int *block_tables, int table_width, const int *query_start,
                                                  const int *context_lens, int num_seqs, int tokens,
                                                  int max_query_len, int block_size, int hq, int hkv, int canon,
                                                  float scale, int gated, void *workspace, int64_t workspace_bytes,
                                                  cudaStream_t stream) {
  using namespace seventy;
  if (out == nullptr || q == nullptr || k_cache == nullptr || v_cache == nullptr || k_scale == nullptr ||
      v_scale == nullptr || qkv == nullptr || block_tables == nullptr || query_start == nullptr ||
      context_lens == nullptr || workspace == nullptr)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  const int rows = hkv > 0 && hq % hkv == 0 ? (hq / hkv) * max_query_len : 0;
  if (rows <= 0 || canon < 1 || canon > 1024 || block_size < 8 || (block_size & (block_size - 1)))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  const int64_t need = static_cast<int64_t>(tokens) * hq * canon * 130 * static_cast<int64_t>(sizeof(float));
  if (workspace_bytes < need) return SEVENTY_ERR_INVALID_ARGUMENT;
  if (num_seqs == 0 || tokens == 0) return SEVENTY_OK;
  auto *po = static_cast<float *>(workspace);
  auto *pml = po + static_cast<int64_t>(tokens) * hq * canon * 128;
  int shift = 0;
  while ((1 << shift) < block_size) ++shift;
  const int code =
      rows <= kHdWarpMaxRows
          ? canon_plain_i8_hd_launch(po, pml, static_cast<const half *>(q), static_cast<const int8_t *>(k_cache),
                                     static_cast<const int8_t *>(v_cache), k_scale, v_scale, block_tables,
                                     table_width, query_start, context_lens, num_seqs, shift, hq, hkv, scale, canon,
                                     stream)
          : verify_i8_hd_launch(po, pml, static_cast<const half *>(q), static_cast<const int8_t *>(k_cache),
                                static_cast<const int8_t *>(v_cache), k_scale, v_scale, block_tables, table_width,
                                query_start, context_lens, num_seqs, rows, shift, hq, hkv, canon, scale, stream,
                                VerifyCanon{canon}, VerifyShortBelow{0});
  if (code != SEVENTY_OK) return code;
  combine_hd_canon_kernel<<<dim3(tokens, hq), 128, 0, stream>>>(static_cast<half *>(out), po, pml,
                                                                 static_cast<const half *>(qkv), ld, hq, gated,
                                                                 query_start, context_lens, num_seqs, canon);
  return launch_status();
}

SEVENTY_API int seventy_prefill_attention_hd(void *out, const void *q, const void *k_cache, const void *v_cache,
                                             const float *k_scale, const float *v_scale, int kv_type, const void *qkv,
                                             int ld, const int *tiles, int num_tiles, const int *block_tables,
                                             int table_width, const int *query_start, const int *context_lens,
                                             int block_size, int hq, int hkv, int head_dim, float scale, int gated,
                                             cudaStream_t stream) {
  using namespace seventy;
  if (out == nullptr || q == nullptr || k_cache == nullptr || v_cache == nullptr || qkv == nullptr ||
      tiles == nullptr || block_tables == nullptr || query_start == nullptr || context_lens == nullptr)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (head_dim != 128 || hkv <= 0 || hq % hkv || num_tiles < 0) return SEVENTY_ERR_INVALID_ARGUMENT;
  if (kv_type != 0 && (kv_type != 1 || k_scale == nullptr || v_scale == nullptr)) return SEVENTY_ERR_INVALID_ARGUMENT;
  if (num_tiles == 0) return SEVENTY_OK;
  if (kv_type == 1)
    return prefill_hd_launch<128, int8_t>(
        static_cast<half *>(out), static_cast<const half *>(q), static_cast<const int8_t *>(k_cache),
        static_cast<const int8_t *>(v_cache), k_scale, v_scale, static_cast<const half *>(qkv), ld, tiles, num_tiles,
        block_tables, table_width, query_start, context_lens, block_size, hq, hkv, scale, gated, stream);
  return prefill_hd_launch<128, half>(static_cast<half *>(out), static_cast<const half *>(q),
                                      static_cast<const half *>(k_cache), static_cast<const half *>(v_cache), nullptr,
                                      nullptr, static_cast<const half *>(qkv), ld, tiles, num_tiles, block_tables,
                                      table_width, query_start, context_lens, block_size, hq, hkv, scale, gated,
                                      stream);
}
