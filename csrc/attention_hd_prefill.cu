#include <cfloat>
#include <cstdint>

#include "common.cuh"

/*
 * Prefill attention for heads of 128 values over the paged KV cache (INT8 with one FP32 scale per token and KV head,
 * or FP16), causal, with an optional output gate (out = attention * sigmoid(gate)) and an optional attention sink
 * per token and head (one more logit with a zero value vector) and an optional relative bias rel[t, h] . proj_t[d]
 * for the distances d = p_t - p_j < extent (both as Inkling's global layers). The PyTorch references are
 * seventy.ops.reference.paged_attention (+ sigmoid_gate) and seventy.ops.inkling_reference.attention;
 * tests/test_attention_hd_prefill.py compares.
 *
 * One block of 8 warps per (tile of 128 new tokens of one sequence, query head, key split); warp w owns the tile's
 * rows 16 w .. 16 w + 15. The block walks the keys of its split in tiles of 64: each tile's K and V are loaded into
 * registers one tile ahead and stored to a double buffer in shared memory as exact FP16 integers (INT8 caches), so
 * one block barrier per tile suffices. The FP32 key factor (K scale times the softmax scale times log2 e) multiplies
 * each score column, and the value factor (V scale times 256) each P column before P is rounded to FP16; the epilogue
 * divides by 256 again (FP16 caches use the factors scale * log2 e and 1).
 *
 * Tensor-core layout (mma.m8n8k4; quad-pair q = (lane >> 2) & 3 is (qi, qj) = (q & 1, q >> 1); thread index
 * idx = (lane & 3) | (lane >> 4) << 2 within the quad-pair):
 *   S = Q K^T: quad-pair (qi, qj) takes row block qi (rows 8 qi .. 8 qi + 7 of the warp) and keys 32 qj .. 32 qj + 31
 *   (four 8-key blocks). Its Q fragments (one row, all 128 values) stay in 64 registers for the whole tile loop. The B
 *   fragment of thread idx in key block n is key 32 qj + 8 n + idx; quad-pairs (0, qj) and (1, qj) read the same
 *   keys, so each quarter-warp of a 16-byte load reads 4 distinct addresses.
 *   Softmax in base 2 on the accumulators: a row's 16 scores of a thread, then the maxima over lane ^ 2 (the other
 *   key columns of the quad-pair) and lane ^ 8 (the other key half). Row sums stay per thread until the epilogue.
 *   P to A fragments in registers: thread idx holds rows idx and idx ^ 2 of its block for 4 of the 8 keys of each
 *   key block; it swaps the row of its partner (lane ^ 2), so that it holds A row idx for all 8 keys; then each
 *   quad-pair takes the A fragments of the other key half from lane ^ 8. No shared memory for P.
 *   O += P V (mma.m8n8k4.row.row): quad-pair (qi, qj) owns rows of block qi and values 64 qj .. 64 qj + 63 (64 FP32
 *   accumulators per thread). The B fragment of thread idx for k step s is V row 4 s + (idx & 3) at values
 *   64 qj + 32 (idx >> 2) + 8 m .. + 7 (m = 0..3, n-tiles 2 m and 2 m + 1).
 * Shared memory: K and V rows of 256 bytes; piece p (8 values) of key k is stored at piece
 * p ^ (k & 3) ^ ((p >> 3) & 1), so that the 4 keys of a quarter-warp's fragment loads, and the 8 pieces of a
 * quarter-warp's stores (pieces 2 c or 2 c + 1 of the INT8 chunks c), hit distinct banks.
 * Causal mask: only the key tiles past a warp's first row limit mask (key > context + first new token of the tile +
 * row); a warp skips the tiles past its last row's limit.
 * Relative bias (a template variant): the block's rows of rel go to shared memory once; in the key tiles that hold a
 * distance below extent for a warp's rows, each score with 0 <= d < extent adds rel . proj_t[d] (FP32 FMAs, proj_t
 * through the read-only cache), before the causal mask.
 * Positions to cache blocks: pos / block_size as (pos * ceil(2^40 / block_size)) >> 40, exact below 2^22 positions.
 * Splits (grid of tiles x heads x splits): a block with n key tiles uses u = min(splits, ceil(n / min_split_tiles))
 * splits; split s < u takes tiles n * s / u .. n * (s + 1) / u and writes its unnormalized O and its row maxima
 * (base 2) and sums to the workspace, which prefill_hd128_combine merges, normalizes and gates; split s >= u writes a
 * zero sum. The blocks of the longest query tiles start first.
 */

namespace seventy {
namespace {

constexpr int kPhRows = 128;
constexpr int kPhWarps = 8;
constexpr int kPhThreads = kPhWarps * 32;
constexpr int kPhKeys = 64;
constexpr int kPhD = 128;
constexpr float kPhLog2e = 1.4426950408889634f;
constexpr float kPhFloor = -1e30f;
constexpr int kPhMinSplitTiles = 4;
constexpr int kPhRel = 16;

struct PhSmem {
  alignas(16) half k[2][kPhKeys * kPhD];
  alignas(16) half v[2][kPhKeys * kPhD];
  alignas(16) float kf[2][kPhKeys];
  alignas(16) float vf[2][kPhKeys];
  alignas(16) float rel[kPhRows * kPhRel];
};

struct PhArgs {
  half *out;
  const half *q;
  const void *k_cache;
  const void *v_cache;
  const float *k_scale;
  const float *v_scale;
  const half *gate;
  int gate_ld;
  int gate_head_stride;
  const half *sink;
  int sink_ld;
  const int *tiles;
  int num_tiles;
  const int *block_tables;
  int table_width;
  const int *query_start;
  const int *context_lens;
  int tokens;
  int block_size;
  uint64_t block_magic;
  int hq;
  int hkv;
  float scale_log2;
  int splits;
  float *partial_o;
  float *partial_ml;
  const float *rel;
  const float *proj_t;
  int extent;
};

__device__ __forceinline__ void ph_mma_rr(float (&c)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float ph_exp2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ uint32_t ph_pack(float lo, float hi) {
  const __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<const uint32_t *>(&h);
}

__device__ __forceinline__ uint32_t ph_i8pair(uint32_t biased, uint32_t selector) {
  const uint32_t magic = __byte_perm(biased, 0x64646464u, selector);
  const __half2 h = __hsub2(*reinterpret_cast<const __half2 *>(&magic), __half2half2(__ushort_as_half(0x6480)));
  return *reinterpret_cast<const uint32_t *>(&h);
}

__device__ __forceinline__ void ph_i8x16(const uint4 &w, uint4 &lo, uint4 &hi) {
  const uint32_t x = w.x ^ 0x80808080u, y = w.y ^ 0x80808080u, z = w.z ^ 0x80808080u, t = w.w ^ 0x80808080u;
  lo = make_uint4(ph_i8pair(x, 0x4140), ph_i8pair(x, 0x4342), ph_i8pair(y, 0x4140), ph_i8pair(y, 0x4342));
  hi = make_uint4(ph_i8pair(z, 0x4140), ph_i8pair(z, 0x4342), ph_i8pair(t, 0x4140), ph_i8pair(t, 0x4342));
}

__device__ __forceinline__ void ph_ldg16(uint4 &v, const void *p, bool ok) {
  asm volatile(
      "{\n .reg .pred q;\n setp.ne.b32 q, %5, 0;\n @q ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];\n}\n"
      : "+r"(v.x), "+r"(v.y), "+r"(v.z), "+r"(v.w)
      : "l"(p), "r"(static_cast<int>(ok)));
}

__device__ __forceinline__ void ph_ldg4(float &v, const float *p, bool ok) {
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %2, 0;\n @q ld.global.nc.f32 %0, [%1];\n}\n"
               : "+f"(v)
               : "l"(p), "r"(static_cast<int>(ok)));
}

template <bool kInt8>
struct PhStage {
  static constexpr int kShift = kInt8 ? 3 : 4;
  static constexpr int kLoads = kInt8 ? 2 : 4;
  static constexpr int kRowBytes = kInt8 ? kPhD : 2 * kPhD;
  uint4 k[kLoads];
  uint4 v[kLoads];
  int blk[kLoads];
  int blk_s;
  float kf;
  float vf;
};

__device__ __forceinline__ int ph_block_of(const PhArgs &a, int pos) {
  return static_cast<int>((static_cast<uint64_t>(pos) * a.block_magic) >> 40);
}

__device__ __forceinline__ int64_t ph_vector(const PhArgs &a, int blk, int pos, int kh) {
  const int in_block = pos - ph_block_of(a, pos) * a.block_size;
  return (static_cast<int64_t>(blk) * a.block_size + in_block) * a.hkv + kh;
}

template <bool kInt8>
__device__ __forceinline__ void ph_table(PhStage<kInt8> &st, const PhArgs &a, const int *table, int k0, int key_end) {
  using S = PhStage<kInt8>;
  const int tid = threadIdx.x;
#pragma unroll
  for (int i = 0; i < S::kLoads; ++i)
    st.blk[i] = table[ph_block_of(a, min(k0 + ((tid + i * kPhThreads) >> S::kShift), key_end - 1))];
  if (tid < kPhKeys) st.blk_s = table[ph_block_of(a, min(k0 + tid, key_end - 1))];
}

template <bool kInt8>
__device__ __forceinline__ void ph_load(PhStage<kInt8> &st, const PhArgs &a, int k0, int key_end, int kh) {
  using S = PhStage<kInt8>;
  const int tid = threadIdx.x;
  const auto *kc = static_cast<const unsigned char *>(a.k_cache);
  const auto *vc = static_cast<const unsigned char *>(a.v_cache);
#pragma unroll
  for (int i = 0; i < S::kLoads; ++i) {
    const int e = tid + i * kPhThreads;
    const int pos = k0 + (e >> S::kShift);
    const int64_t off = ph_vector(a, st.blk[i], pos, kh) * S::kRowBytes + (e & ((1 << S::kShift) - 1)) * 16;
    st.k[i] = make_uint4(0, 0, 0, 0);
    st.v[i] = make_uint4(0, 0, 0, 0);
    ph_ldg16(st.k[i], kc + off, pos < key_end);
    ph_ldg16(st.v[i], vc + off, pos < key_end);
  }
  if (tid < kPhKeys) {
    const int pos = k0 + tid;
    const bool ok = pos < key_end;
    if constexpr (kInt8) {
      const int64_t vec = ph_vector(a, st.blk_s, pos, kh);
      st.kf = 0.0f;
      st.vf = 0.0f;
      ph_ldg4(st.kf, a.k_scale + vec, ok);
      ph_ldg4(st.vf, a.v_scale + vec, ok);
    } else {
      st.kf = ok ? 1.0f : 0.0f;
      st.vf = st.kf;
    }
  }
}

__device__ __forceinline__ int ph_piece(int key, int piece) {
  return key * kPhD + 8 * (piece ^ (key & 3) ^ ((piece >> 3) & 1));
}

template <bool kInt8>
__device__ __forceinline__ void ph_store(const PhStage<kInt8> &st, PhSmem &sm, int buf, float scale_log2) {
  using S = PhStage<kInt8>;
  const int tid = threadIdx.x;
#pragma unroll
  for (int i = 0; i < S::kLoads; ++i) {
    const int e = tid + i * kPhThreads;
    const int key = e >> S::kShift;
    const int chunk = e & ((1 << S::kShift) - 1);
    if constexpr (kInt8) {
      uint4 klo, khi, vlo, vhi;
      ph_i8x16(st.k[i], klo, khi);
      ph_i8x16(st.v[i], vlo, vhi);
      *reinterpret_cast<uint4 *>(sm.k[buf] + ph_piece(key, 2 * chunk)) = klo;
      *reinterpret_cast<uint4 *>(sm.v[buf] + ph_piece(key, 2 * chunk)) = vlo;
      *reinterpret_cast<uint4 *>(sm.k[buf] + ph_piece(key, 2 * chunk + 1)) = khi;
      *reinterpret_cast<uint4 *>(sm.v[buf] + ph_piece(key, 2 * chunk + 1)) = vhi;
    } else {
      *reinterpret_cast<uint4 *>(sm.k[buf] + ph_piece(key, chunk)) = st.k[i];
      *reinterpret_cast<uint4 *>(sm.v[buf] + ph_piece(key, chunk)) = st.v[i];
    }
  }
  if (tid < kPhKeys) {
    sm.kf[buf][tid] = st.kf * scale_log2;
    sm.vf[buf][tid] = kInt8 ? st.vf * 256.0f : st.vf;
  }
}

__device__ __forceinline__ void ph_bias(float (&s)[4][8], const PhArgs &a, const float *rel_rows, int dist0, int qj,
                                        int kc) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const float4 *rr = reinterpret_cast<const float4 *>(rel_rows + 2 * h * kPhRel);
    const float4 r0 = rr[0], r1 = rr[1], r2 = rr[2], r3 = rr[3];
#pragma unroll
    for (int n = 0; n < 4; ++n)
#pragma unroll
      for (int e = 0; e < 6; ++e) {
        if (e == 2 || e == 3) continue;
        const int d = dist0 + 2 * h - (32 * qj + 8 * n + kc + e);
        if (static_cast<unsigned>(d) >= static_cast<unsigned>(a.extent)) continue;
        const float4 *pp = reinterpret_cast<const float4 *>(a.proj_t + static_cast<int64_t>(d) * kPhRel);
        const float4 p0 = __ldg(pp), p1 = __ldg(pp + 1), p2 = __ldg(pp + 2), p3 = __ldg(pp + 3);
        float dot = r0.x * p0.x + r0.y * p0.y + r0.z * p0.z + r0.w * p0.w;
        dot += r1.x * p1.x + r1.y * p1.y + r1.z * p1.z + r1.w * p1.w;
        dot += r2.x * p2.x + r2.y * p2.y + r2.z * p2.z + r2.w * p2.w;
        dot += r3.x * p3.x + r3.y * p3.y + r3.z * p3.z + r3.w * p3.w;
        s[n][2 * h + e] += dot * kPhLog2e;
      }
  }
}

template <bool kInt8, bool kBias>
__global__ void __launch_bounds__(kPhThreads, 1) prefill_hd128_kernel(const PhArgs a) {
  extern __shared__ __align__(16) unsigned char ph_raw[];
  PhSmem &sm = *reinterpret_cast<PhSmem *>(ph_raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int idx = (lane & 3) | ((lane >> 4) << 2);
  const int qi = (lane >> 2) & 1, qj = (lane >> 3) & 1;
  const int bsel = (lane >> 1) & 1;

  int flat = blockIdx.x;
  const int head = flat % a.hq;
  flat /= a.hq;
  const int split = flat % a.splits;
  const int tile = a.num_tiles - 1 - flat / a.splits;
  const int seq = a.tiles[2 * tile], q0 = a.tiles[2 * tile + 1];
  const int kh = head / (a.hq / a.hkv);
  const int t0 = a.query_start[seq];
  const int n_new = a.query_start[seq + 1] - t0;
  const int ctx = a.context_lens[seq];
  const int rows = min(kPhRows, n_new - q0);
  const int lim = ctx + q0;
  const int key_end = lim + rows;
  const int n_tiles = (key_end + kPhKeys - 1) / kPhKeys;
  int tile_lo = 0, tile_hi = n_tiles;
  if (a.splits > 1) {
    const int used = min(a.splits, (n_tiles + kPhMinSplitTiles - 1) / kPhMinSplitTiles);
    tile_lo = split < used ? n_tiles * split / used : n_tiles;
    tile_hi = split < used ? n_tiles * (split + 1) / used : n_tiles;
  }
  const int *table = a.block_tables + static_cast<int64_t>(seq) * a.table_width;

  const int row_in_block = (idx & 1) + 4 * (idx >> 2);
  const int row0 = 16 * warp + 8 * qi;
  const bool warp_live = 16 * warp < rows;

  uint32_t qa[64];
  {
    const int r = row0 + idx;
    const bool ok = r < rows;
    const uint4 *src = reinterpret_cast<const uint4 *>(a.q + (static_cast<int64_t>(t0 + q0 + (ok ? r : 0)) * a.hq +
                                                              head) * kPhD);
#pragma unroll
    for (int c = 0; c < 16; ++c) {
      const uint4 w = ok ? src[c] : make_uint4(0, 0, 0, 0);
      qa[4 * c] = w.x;
      qa[4 * c + 1] = w.y;
      qa[4 * c + 2] = w.z;
      qa[4 * c + 3] = w.w;
    }
    uint32_t ready = 0;
#pragma unroll
    for (int i = 0; i < 64; ++i) ready ^= qa[i];
    if (ready == 0x9e3779b9u) sm.kf[1][0] = 0.0f;
  }

  float o[8][8];
#pragma unroll
  for (int u = 0; u < 8; ++u)
#pragma unroll
    for (int j = 0; j < 8; ++j) o[u][j] = 0.0f;
  float m[2] = {kPhFloor, kPhFloor}, l[2] = {0.0f, 0.0f};

  if constexpr (kBias) {
    for (int e = tid; e < kPhRows * kPhRel / 4; e += kPhThreads) {
      const int r = e / (kPhRel / 4);
      float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (r < rows)
        val = reinterpret_cast<const float4 *>(a.rel + (static_cast<int64_t>(t0 + q0 + r) * a.hq + head) * kPhRel)
            [e % (kPhRel / 4)];
      reinterpret_cast<float4 *>(sm.rel)[e] = val;
    }
  }

  PhStage<kInt8> st;
  if (tile_lo < tile_hi) {
    ph_table<kInt8>(st, a, table, tile_lo * kPhKeys, key_end);
    ph_load<kInt8>(st, a, tile_lo * kPhKeys, key_end, kh);
    ph_store<kInt8>(st, sm, 0, a.scale_log2);
    if (tile_lo + 1 < tile_hi) {
      ph_table<kInt8>(st, a, table, (tile_lo + 1) * kPhKeys, key_end);
      ph_load<kInt8>(st, a, (tile_lo + 1) * kPhKeys, key_end, kh);
      ph_table<kInt8>(st, a, table, (tile_lo + 2) * kPhKeys, key_end);
    }
  }
  __syncthreads();

  const int swz = idx & 3;
  const int kbase = (32 * qj + idx) * kPhD;
  const int vpiece = 8 * qj + 4 * (idx >> 2);
  const int vswz = swz ^ qj;
  const int kc = 2 * bsel;

#pragma unroll 1
  for (int kt = tile_lo; kt < tile_hi; ++kt) {
    const int buf = (kt - tile_lo) & 1;
    if (kt + 1 < tile_hi) {
      ph_store<kInt8>(st, sm, buf ^ 1, a.scale_log2);
      if (kt + 2 < tile_hi) {
        ph_load<kInt8>(st, a, (kt + 2) * kPhKeys, key_end, kh);
        ph_table<kInt8>(st, a, table, (kt + 3) * kPhKeys, key_end);
      }
    }
    const int k0 = kt * kPhKeys;
    if (warp_live && k0 <= lim + 16 * warp + 15) {
      const half *kb = sm.k[buf];
      float s[4][8];
#pragma unroll
      for (int n = 0; n < 4; ++n)
#pragma unroll
        for (int j = 0; j < 8; ++j) s[n][j] = 0.0f;
#pragma unroll
      for (int c = 0; c < 16; ++c) {
        uint4 b[4];
#pragma unroll
        for (int n = 0; n < 4; ++n)
          b[n] = *reinterpret_cast<const uint4 *>(kb + kbase + 8 * n * kPhD + 8 * (c ^ ((c >> 3) & 1) ^ swz));
#pragma unroll
        for (int n = 0; n < 4; ++n) mma_m8n8k4(s[n], qa[4 * c], qa[4 * c + 1], b[n].x, b[n].y);
#pragma unroll
        for (int n = 0; n < 4; ++n) mma_m8n8k4(s[n], qa[4 * c + 2], qa[4 * c + 3], b[n].z, b[n].w);
      }

      const float *kf = sm.kf[buf];
      const float *vf = sm.vf[buf];
      const bool diag = k0 + kPhKeys - 1 > lim + 16 * warp;
      float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        const int key = 32 * qj + 8 * n + kc;
        const float2 f01 = *reinterpret_cast<const float2 *>(kf + key);
        const float2 f45 = *reinterpret_cast<const float2 *>(kf + key + 4);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          s[n][2 * h] *= f01.x;
          s[n][2 * h + 1] *= f01.y;
          s[n][2 * h + 4] *= f45.x;
          s[n][2 * h + 5] *= f45.y;
        }
      }
      if constexpr (kBias) {
        if (k0 + kPhKeys - 1 > lim + 16 * warp - a.extent)
          ph_bias(s, a, sm.rel + (row0 + row_in_block) * kPhRel, lim - k0 + row0 + row_in_block, qj, kc);
      }
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        const int key = 32 * qj + 8 * n + kc;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          if (diag) {
            const int limit = lim + row0 + row_in_block + 2 * h - k0 - key;
            if (limit < 0) s[n][2 * h] = -INFINITY;
            if (limit < 1) s[n][2 * h + 1] = -INFINITY;
            if (limit < 4) s[n][2 * h + 4] = -INFINITY;
            if (limit < 5) s[n][2 * h + 5] = -INFINITY;
          }
          mx[h] = fmaxf(mx[h], fmaxf(fmaxf(s[n][2 * h], s[n][2 * h + 1]), fmaxf(s[n][2 * h + 4], s[n][2 * h + 5])));
        }
      }
      float corr[2];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xffffffffu, mx[h], 2));
        mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xffffffffu, mx[h], 8));
        const float nm = fmaxf(m[h], mx[h]);
        corr[h] = ph_exp2(m[h] - nm);
        m[h] = nm;
        l[h] *= corr[h];
      }
      if (__any_sync(0xffffffffu, corr[0] != 1.0f || corr[1] != 1.0f)) {
#pragma unroll
        for (int u = 0; u < 8; ++u)
#pragma unroll
          for (int j = 0; j < 8; ++j) o[u][j] *= corr[(j >> 1) & 1];
      }

      uint32_t own[4][4];
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        const int key = 32 * qj + 8 * n + kc;
        const float2 v01 = *reinterpret_cast<const float2 *>(vf + key);
        const float2 v45 = *reinterpret_cast<const float2 *>(vf + key + 4);
        uint32_t p01[2], p45[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const float e0 = ph_exp2(s[n][2 * h] - m[h]), e1 = ph_exp2(s[n][2 * h + 1] - m[h]);
          const float e4 = ph_exp2(s[n][2 * h + 4] - m[h]), e5 = ph_exp2(s[n][2 * h + 5] - m[h]);
          l[h] += (e0 + e1) + (e4 + e5);
          p01[h] = ph_pack(e0 * v01.x, e1 * v01.y);
          p45[h] = ph_pack(e4 * v45.x, e5 * v45.y);
        }
        const uint32_t mine01 = bsel ? p01[1] : p01[0], mine45 = bsel ? p45[1] : p45[0];
        const uint32_t give01 = bsel ? p01[0] : p01[1], give45 = bsel ? p45[0] : p45[1];
        const uint32_t got01 = __shfl_xor_sync(0xffffffffu, give01, 2);
        const uint32_t got45 = __shfl_xor_sync(0xffffffffu, give45, 2);
        own[n][0] = bsel ? got01 : mine01;
        own[n][1] = bsel ? mine01 : got01;
        own[n][2] = bsel ? got45 : mine45;
        own[n][3] = bsel ? mine45 : got45;
      }

      const half *vb = sm.v[buf];
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        uint32_t other[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) other[r] = __shfl_xor_sync(0xffffffffu, own[n][r], 8);
#pragma unroll
        for (int half_ = 0; half_ < 2; ++half_)
#pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            const int vrow = (half_ ? 32 * (1 - qj) : 32 * qj) + 8 * n + 4 * ks + (idx & 3);
            const uint32_t a0 = half_ ? other[2 * ks] : own[n][2 * ks];
            const uint32_t a1 = half_ ? other[2 * ks + 1] : own[n][2 * ks + 1];
            uint4 w[4];
#pragma unroll
            for (int mm = 0; mm < 4; ++mm)
              w[mm] = *reinterpret_cast<const uint4 *>(vb + vrow * kPhD + 8 * ((vpiece + mm) ^ vswz));
#pragma unroll
            for (int mm = 0; mm < 4; ++mm) {
              ph_mma_rr(o[2 * mm], a0, a1, w[mm].x, w[mm].y);
              ph_mma_rr(o[2 * mm + 1], a0, a1, w[mm].z, w[mm].w);
            }
          }
      }
    }
    __syncthreads();
  }

  if (!warp_live) return;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    l[h] += __shfl_xor_sync(0xffffffffu, l[h], 2);
    l[h] += __shfl_xor_sync(0xffffffffu, l[h], 8);
  }
  const float vmul = kInt8 ? 1.0f / 256.0f : 1.0f;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int r = row0 + row_in_block + 2 * h;
    if (r >= rows) continue;
    const int64_t t = t0 + q0 + r;
    const int64_t row_out = t * a.hq + head;
    if (a.splits > 1) {
      float *po = a.partial_o + (static_cast<int64_t>(split) * a.tokens * a.hq + row_out) * kPhD;
#pragma unroll
      for (int u = 0; u < 8; ++u)
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
          const int j = 2 * h + 4 * jj;
          const int col = 64 * qj + 32 * jj + 4 * u + kc;
          *reinterpret_cast<float2 *>(po + col) = make_float2(o[u][j] * vmul, o[u][j + 1] * vmul);
        }
      if (qj == 0 && bsel == 0) {
        float *pml = a.partial_ml + (static_cast<int64_t>(split) * a.tokens * a.hq + row_out) * 2;
        pml[0] = m[h];
        pml[1] = l[h];
      }
      continue;
    }
    float total = l[h];
    if (a.sink != nullptr) total += ph_exp2(__half2float(a.sink[t * a.sink_ld + head]) * kPhLog2e - m[h]);
    const float inv = total > 0.0f ? vmul / total : 0.0f;
    half *dst = a.out + row_out * kPhD;
    const half *g = a.gate != nullptr ? a.gate + t * a.gate_ld + static_cast<int64_t>(head) * a.gate_head_stride
                                      : nullptr;
#pragma unroll
    for (int u = 0; u < 8; ++u)
#pragma unroll
      for (int jj = 0; jj < 2; ++jj) {
        const int j = 2 * h + 4 * jj;
        const int col = 64 * qj + 32 * jj + 4 * u + kc;
        float x0 = __half2float(__float2half_rn(o[u][j] * inv));
        float x1 = __half2float(__float2half_rn(o[u][j + 1] * inv));
        if (g != nullptr) {
          const float2 gv = __half22float2(*reinterpret_cast<const __half2 *>(g + col));
          x0 = x0 / (1.0f + expf(-gv.x));
          x1 = x1 / (1.0f + expf(-gv.y));
        }
        *reinterpret_cast<__half2 *>(dst + col) = __floats2half2_rn(x0, x1);
      }
  }
}

__global__ void __launch_bounds__(128) prefill_hd128_combine(const PhArgs a) {
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= a.tokens * a.hq) return;
  const int lane = threadIdx.x & 31;
  const int64_t t = row / a.hq;
  const int head = row % a.hq;
  const int64_t plane = static_cast<int64_t>(a.tokens) * a.hq;
  float mt = kPhFloor;
  for (int s = 0; s < a.splits; ++s) {
    const float *ml = a.partial_ml + (s * plane + row) * 2;
    if (ml[1] > 0.0f) mt = fmaxf(mt, ml[0]);
  }
  float total = 0.0f;
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  for (int s = 0; s < a.splits; ++s) {
    const float *ml = a.partial_ml + (s * plane + row) * 2;
    if (!(ml[1] > 0.0f)) continue;
    const float w = ph_exp2(ml[0] - mt);
    total += w * ml[1];
    const float4 v = reinterpret_cast<const float4 *>(a.partial_o + (s * plane + row) * kPhD)[lane];
    acc.x += w * v.x;
    acc.y += w * v.y;
    acc.z += w * v.z;
    acc.w += w * v.w;
  }
  if (a.sink != nullptr) total += ph_exp2(__half2float(a.sink[t * a.sink_ld + head]) * kPhLog2e - mt);
  const float inv = total > 0.0f ? 1.0f / total : 0.0f;
  float x[4] = {acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv};
  const int col = 4 * lane;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    x[i] = __half2float(__float2half_rn(x[i]));
    if (a.gate != nullptr) {
      const float g = __half2float(a.gate[t * a.gate_ld + static_cast<int64_t>(head) * a.gate_head_stride + col + i]);
      x[i] = x[i] / (1.0f + expf(-g));
    }
  }
  half *dst = a.out + static_cast<int64_t>(row) * kPhD + col;
  *reinterpret_cast<__half2 *>(dst) = __floats2half2_rn(x[0], x[1]);
  *reinterpret_cast<__half2 *>(dst + 2) = __floats2half2_rn(x[2], x[3]);
}

template <bool kInt8, bool kBias>
int prefill_hd128_launch(const PhArgs &a, cudaStream_t stream) {
  constexpr int smem = static_cast<int>(sizeof(PhSmem));
  static const cudaError_t attr =
      cudaFuncSetAttribute(prefill_hd128_kernel<kInt8, kBias>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  if (attr != cudaSuccess) return static_cast<int>(attr);
  prefill_hd128_kernel<kInt8, kBias><<<a.num_tiles * a.hq * a.splits, kPhThreads, smem, stream>>>(a);
  const int rc = launch_status();
  if (rc != 0 || a.splits == 1) return rc;
  prefill_hd128_combine<<<(a.tokens * a.hq + 3) / 4, 128, 0, stream>>>(a);
  return launch_status();
}

}  // namespace
}  // namespace seventy

SEVENTY_API int64_t seventy_prefill_hd128_workspace(int tokens, int hq, int splits) {
  if (tokens < 0 || hq < 0 || splits < 1) return -1;
  if (splits == 1) return 0;
  return static_cast<int64_t>(splits) * tokens * hq * (seventy::kPhD + 2) * static_cast<int64_t>(sizeof(float));
}

SEVENTY_API int seventy_prefill_hd128(void *out, const void *q, const void *k_cache, const void *v_cache,
                                      const float *k_scale, const float *v_scale, int kv_type, const void *gate,
                                      int gate_ld, int gate_head_stride, const void *sink, int sink_ld,
                                      const int *tiles, int num_tiles, const int *block_tables, int table_width,
                                      const int *query_start, const int *context_lens, int tokens, int block_size,
                                      int hq, int hkv, float scale, const float *rel, const float *proj_t,
                                      int extent, int splits, void *workspace, int64_t workspace_bytes,
                                      cudaStream_t stream) {
  using namespace seventy;
  if (out == nullptr || q == nullptr || k_cache == nullptr || v_cache == nullptr || tiles == nullptr ||
      block_tables == nullptr || query_start == nullptr || context_lens == nullptr || num_tiles < 0 || tokens < 0 ||
      block_size < 1 || block_size > 65536 || hq < 1 || hkv < 1 || hq % hkv != 0 || splits < 1 || splits > 64)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (kv_type == 1 && (k_scale == nullptr || v_scale == nullptr)) return SEVENTY_ERR_INVALID_ARGUMENT;
  if (kv_type != 0 && kv_type != 1) return SEVENTY_ERR_INVALID_ARGUMENT;
  if (rel != nullptr && (proj_t == nullptr || extent < 1 || !aligned(rel, 16) || !aligned(proj_t, 16)))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (!aligned(out, 16) || !aligned(q, 16) || !aligned(k_cache, 16) || !aligned(v_cache, 16) ||
      (gate != nullptr && (!aligned(gate, 4) || gate_ld % 2 != 0 || gate_head_stride % 2 != 0)))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (num_tiles == 0 || tokens == 0) return SEVENTY_OK;
  if (splits > 1 && (workspace == nullptr ||
                     workspace_bytes < seventy_prefill_hd128_workspace(tokens, hq, splits) || !aligned(workspace, 16)))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  PhArgs a;
  a.out = static_cast<half *>(out);
  a.q = static_cast<const half *>(q);
  a.k_cache = k_cache;
  a.v_cache = v_cache;
  a.k_scale = k_scale;
  a.v_scale = v_scale;
  a.gate = static_cast<const half *>(gate);
  a.gate_ld = gate_ld;
  a.gate_head_stride = gate_head_stride;
  a.sink = static_cast<const half *>(sink);
  a.sink_ld = sink_ld;
  a.tiles = tiles;
  a.num_tiles = num_tiles;
  a.block_tables = block_tables;
  a.table_width = table_width;
  a.query_start = query_start;
  a.context_lens = context_lens;
  a.tokens = tokens;
  a.block_size = block_size;
  a.block_magic = ((uint64_t{1} << 40) + static_cast<uint64_t>(block_size) - 1) / static_cast<uint64_t>(block_size);
  a.hq = hq;
  a.hkv = hkv;
  a.scale_log2 = scale * kPhLog2e;
  a.splits = splits;
  a.partial_o = static_cast<float *>(workspace);
  a.partial_ml = a.partial_o + static_cast<int64_t>(splits) * tokens * hq * kPhD;
  a.rel = rel;
  a.proj_t = proj_t;
  a.extent = extent;
  if (rel != nullptr)
    return kv_type == 1 ? prefill_hd128_launch<true, true>(a, stream) : prefill_hd128_launch<false, true>(a, stream);
  return kv_type == 1 ? prefill_hd128_launch<true, false>(a, stream) : prefill_hd128_launch<false, false>(a, stream);
}
