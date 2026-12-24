#include <cfloat>
#include <cstdint>

#include "attention_hd_warp.cuh"
#include "common.cuh"

/*
 * verify_tile_hd: the partial attention of steps with more than 32 query rows per (sequence, KV head) (speculative
 * verify) over an INT8 paged cache (blocks of a power of 2 tokens, at least 8; heads of 128 values), on the structure
 * of csrc/attention_hd_prefill.cu: the queries stay in registers, P goes from the score accumulators to the A
 * operand of the PV product through shuffles (not through shared memory), K and V tiles of 64 keys are FP16 in
 * shared memory, double buffered, with one barrier per tile. Same inputs and workspace layout as verify_i8_hd
 * (csrc/attention_hd_verify.cu); combine_w_kernel merges the splits.
 *
 * One block of 8 warps per (split, sequence, KV head, group of 128 rows; row r: new token r / group, query head
 * r % group); warp w owns rows 16 w .. 16 w + 15 and holds their queries as FP16 pairs. A split takes a range of
 * the sequence's 64-key tiles. Per tile each thread loads 2 x 16 INT8 keys and values one tile ahead and stores them
 * as exact FP16 integers (16-byte pieces XOR-swizzled per key) with the key scales times the softmax scale and log2 e
 * and the value scales times 256. Each warp computes S = Q K^T (16 x 64, mma.m8n8k4 row.col), scales the columns,
 * masks the keys after each row's token (the causal limit ctx + token + 1), runs the online softmax in base 2,
 * multiplies P by the value scales and rounds it to FP16, swaps halves of P between lanes so that each lane holds
 * the A fragments of the PV product, and adds O += P V (mma.m8n8k4 row.row). The block writes each row's partial
 * output (divided by 256), maximum (natural log) and sum. Sequences with fewer context keys than short_below are left
 * out (no writes: per-token decode blocks compute them). Precision: FP16 Q, K, V and P operands, FP32 accumulation.
 */

namespace seventy {
namespace {

constexpr int kRows = 128;
constexpr int kWarps = 8;
constexpr int kThreads = kWarps * 32;
constexpr int kKeys = 64;
constexpr int kD = 128;
constexpr float kLog2e = 1.4426950408889634f;
constexpr float kLn2 = 0.6931471805599453f;
constexpr float kFloor = -1e30f;

struct Smem {
  alignas(16) half k[2][kKeys * kD];
  alignas(16) half v[2][kKeys * kD];
  alignas(16) float kf[2][kKeys];
  alignas(16) float vf[2][kKeys];
};

struct Args {
  float *po;
  float *pml;
  const half *q;
  const int8_t *kc;
  const int8_t *vc;
  const float *ks;
  const float *vs;
  const int *tables;
  int width;
  const int *qs;
  const int *ctx;
  int shift;
  int hq;
  int hkv;
  int group;
  unsigned magic;
  int splits;
  float scale_log2;
  int row_groups;
  int short_below;
};

__device__ __forceinline__ void mma_rr(float (&c)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ uint32_t pack(float lo, float hi) {
  const __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<const uint32_t *>(&h);
}

__device__ __forceinline__ uint32_t i8pair(uint32_t biased, uint32_t selector) {
  const uint32_t magic = __byte_perm(biased, 0x64646464u, selector);
  const __half2 h = __hsub2(*reinterpret_cast<const __half2 *>(&magic), __half2half2(__ushort_as_half(0x6480)));
  return *reinterpret_cast<const uint32_t *>(&h);
}

__device__ __forceinline__ void i8x16(const uint4 &w, uint4 &lo, uint4 &hi) {
  const uint32_t x = w.x ^ 0x80808080u, y = w.y ^ 0x80808080u, z = w.z ^ 0x80808080u, t = w.w ^ 0x80808080u;
  lo = make_uint4(i8pair(x, 0x4140), i8pair(x, 0x4342), i8pair(y, 0x4140), i8pair(y, 0x4342));
  hi = make_uint4(i8pair(z, 0x4140), i8pair(z, 0x4342), i8pair(t, 0x4140), i8pair(t, 0x4342));
}

__device__ __forceinline__ void ldg16(uint4 &v, const void *p, bool ok) {
  asm volatile(
      "{\n .reg .pred q;\n setp.ne.b32 q, %5, 0;\n @q ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];\n}\n"
      : "+r"(v.x), "+r"(v.y), "+r"(v.z), "+r"(v.w)
      : "l"(p), "r"(static_cast<int>(ok)));
}

__device__ __forceinline__ void ldg4(float &v, const float *p, bool ok) {
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %2, 0;\n @q ld.global.nc.f32 %0, [%1];\n}\n"
               : "+f"(v)
               : "l"(p), "r"(static_cast<int>(ok)));
}

struct Stage {
  uint4 k[2];
  uint4 v[2];
  int blk[2];
  int blk_s;
  float kf;
  float vf;
};

__device__ __forceinline__ void stage_table(Stage &st, const Args &a, const int *table, int k0, int key_end) {
  const int tid = threadIdx.x;
#pragma unroll
  for (int i = 0; i < 2; ++i) st.blk[i] = table[min(k0 + ((tid + i * kThreads) >> 3), key_end - 1) >> a.shift];
  if (tid < kKeys) st.blk_s = table[min(k0 + tid, key_end - 1) >> a.shift];
}

__device__ __forceinline__ void stage_load(Stage &st, const Args &a, int k0, int key_end, int kh) {
  const int tid = threadIdx.x;
  const int bmask = (1 << a.shift) - 1;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int e = tid + i * kThreads;
    const int pos = k0 + (e >> 3);
    const int64_t vec = ((static_cast<int64_t>(st.blk[i]) << a.shift) + (pos & bmask)) * a.hkv + kh;
    const int64_t off = vec * kD + (e & 7) * 16;
    st.k[i] = make_uint4(0, 0, 0, 0);
    st.v[i] = make_uint4(0, 0, 0, 0);
    ldg16(st.k[i], a.kc + off, pos < key_end);
    ldg16(st.v[i], a.vc + off, pos < key_end);
  }
  if (tid < kKeys) {
    const int pos = k0 + tid;
    const bool ok = pos < key_end;
    const int64_t vec = ((static_cast<int64_t>(st.blk_s) << a.shift) + (pos & bmask)) * a.hkv + kh;
    st.kf = 0.0f;
    st.vf = 0.0f;
    ldg4(st.kf, a.ks + vec, ok);
    ldg4(st.vf, a.vs + vec, ok);
  }
}

__device__ __forceinline__ int piece_at(int key, int piece) {
  return key * kD + 8 * (piece ^ (key & 3) ^ ((piece >> 3) & 1));
}

__device__ __forceinline__ void stage_store(const Stage &st, Smem &sm, int buf, float scale_log2) {
  const int tid = threadIdx.x;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int e = tid + i * kThreads;
    const int key = e >> 3;
    const int chunk = e & 7;
    uint4 klo, khi, vlo, vhi;
    i8x16(st.k[i], klo, khi);
    i8x16(st.v[i], vlo, vhi);
    *reinterpret_cast<uint4 *>(sm.k[buf] + piece_at(key, 2 * chunk)) = klo;
    *reinterpret_cast<uint4 *>(sm.v[buf] + piece_at(key, 2 * chunk)) = vlo;
    *reinterpret_cast<uint4 *>(sm.k[buf] + piece_at(key, 2 * chunk + 1)) = khi;
    *reinterpret_cast<uint4 *>(sm.v[buf] + piece_at(key, 2 * chunk + 1)) = vhi;
  }
  if (tid < kKeys) {
    sm.kf[buf][tid] = st.kf * scale_log2;
    sm.vf[buf][tid] = st.vf * 256.0f;
  }
}

__global__ void __launch_bounds__(kThreads, 1) verify_tile_hd_kernel(const Args a) {
  extern __shared__ __align__(16) unsigned char raw[];
  Smem &sm = *reinterpret_cast<Smem *>(raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int idx = (lane & 3) | ((lane >> 4) << 2);
  const int qi = (lane >> 2) & 1, qj = (lane >> 3) & 1;
  const int bsel = (lane >> 1) & 1;
  const int split = blockIdx.x, b = blockIdx.y;
  const int kh = blockIdx.z / a.row_groups, r0 = (blockIdx.z % a.row_groups) * kRows;
  const int t0 = a.qs[b];
  const int tokens = a.qs[b + 1] - t0;
  const int rows = min(kRows, a.group * tokens - r0);
  if (rows <= 0) return;
  const int ctx = a.ctx[b];
  if (ctx < a.short_below) return;
  const int key_end = ctx + tokens;
  const int n_tiles = (key_end + kKeys - 1) / kKeys;
  const int used = max(1, min(a.splits, n_tiles));
  auto token_of = [&](int r) {
    return a.group == 1 ? r : static_cast<int>(__umulhi(static_cast<unsigned>(r), a.magic));
  };
  auto q_row = [&](int r) {
    const int tok = token_of(r);
    return (t0 + tok) * a.hq + kh * a.group + (r - tok * a.group);
  };
  if (split >= used) {
    for (int r = tid; r < rows; r += kThreads) {
      const int64_t i = static_cast<int64_t>(q_row(r0 + r)) * a.splits + split;
      a.pml[i * 2] = -FLT_MAX;
      a.pml[i * 2 + 1] = 0.0f;
    }
    return;
  }
  const int tile_lo = n_tiles * split / used;
  const int tile_hi = n_tiles * (split + 1) / used;
  const int *table = a.tables + static_cast<int64_t>(b) * a.width;

  const int row_in_block = (idx & 1) + 4 * (idx >> 2);
  const int row0 = 16 * warp + 8 * qi;
  const bool warp_live = 16 * warp < rows;
  const int warp_first = ctx + token_of(r0 + min(16 * warp, rows - 1));
  const int warp_last = ctx + token_of(r0 + min(16 * warp + 15, rows - 1));
  int lastk[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) lastk[h] = ctx + token_of(r0 + min(row0 + row_in_block + 2 * h, rows - 1));

  uint32_t qa[64];
  {
    const int r = row0 + idx;
    const bool ok = r < rows;
    const uint4 *src = reinterpret_cast<const uint4 *>(a.q + static_cast<int64_t>(q_row(r0 + (ok ? r : 0))) * kD);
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
  float m[2] = {kFloor, kFloor}, l[2] = {0.0f, 0.0f};

  Stage st;
  stage_table(st, a, table, tile_lo * kKeys, key_end);
  stage_load(st, a, tile_lo * kKeys, key_end, kh);
  stage_store(st, sm, 0, a.scale_log2);
  if (tile_lo + 1 < tile_hi) {
    stage_table(st, a, table, (tile_lo + 1) * kKeys, key_end);
    stage_load(st, a, (tile_lo + 1) * kKeys, key_end, kh);
    stage_table(st, a, table, (tile_lo + 2) * kKeys, key_end);
  }
  __syncthreads();

  const int swz = idx & 3;
  const int kbase = (32 * qj + idx) * kD;
  const int vpiece = 8 * qj + 4 * (idx >> 2);
  const int vswz = swz ^ qj;
  const int kc = 2 * bsel;

#pragma unroll 1
  for (int kt = tile_lo; kt < tile_hi; ++kt) {
    const int buf = (kt - tile_lo) & 1;
    if (kt + 1 < tile_hi) {
      stage_store(st, sm, buf ^ 1, a.scale_log2);
      if (kt + 2 < tile_hi) {
        stage_load(st, a, (kt + 2) * kKeys, key_end, kh);
        stage_table(st, a, table, (kt + 3) * kKeys, key_end);
      }
    }
    const int k0 = kt * kKeys;
    if (warp_live && k0 <= warp_last) {
      const half *kb = sm.k[buf];
      float s[4][8];
#pragma unroll
      for (int n = 0; n < 4; ++n)
#pragma unroll
        for (int j = 0; j < 8; ++j) s[n][j] = 0.0f;
#pragma unroll
      for (int c = 0; c < 16; ++c) {
        uint4 bb[4];
#pragma unroll
        for (int n = 0; n < 4; ++n)
          bb[n] = *reinterpret_cast<const uint4 *>(kb + kbase + 8 * n * kD + 8 * (c ^ ((c >> 3) & 1) ^ swz));
#pragma unroll
        for (int n = 0; n < 4; ++n) mma_m8n8k4(s[n], qa[4 * c], qa[4 * c + 1], bb[n].x, bb[n].y);
#pragma unroll
        for (int n = 0; n < 4; ++n) mma_m8n8k4(s[n], qa[4 * c + 2], qa[4 * c + 3], bb[n].z, bb[n].w);
      }

      const float *kf = sm.kf[buf];
      const float *vf = sm.vf[buf];
      const bool diag = k0 + kKeys - 1 > warp_first;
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
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        const int key = 32 * qj + 8 * n + kc;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          if (diag) {
            const int limit = lastk[h] - k0 - key;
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
        corr[h] = ex2(m[h] - nm);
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
          const float e0 = ex2(s[n][2 * h] - m[h]), e1 = ex2(s[n][2 * h + 1] - m[h]);
          const float e4 = ex2(s[n][2 * h + 4] - m[h]), e5 = ex2(s[n][2 * h + 5] - m[h]);
          l[h] += (e0 + e1) + (e4 + e5);
          p01[h] = pack(e0 * v01.x, e1 * v01.y);
          p45[h] = pack(e4 * v45.x, e5 * v45.y);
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
              w[mm] = *reinterpret_cast<const uint4 *>(vb + vrow * kD + 8 * ((vpiece + mm) ^ vswz));
#pragma unroll
            for (int mm = 0; mm < 4; ++mm) {
              mma_rr(o[2 * mm], a0, a1, w[mm].x, w[mm].y);
              mma_rr(o[2 * mm + 1], a0, a1, w[mm].z, w[mm].w);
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
  constexpr float kInv256 = 1.0f / 256.0f;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int r = row0 + row_in_block + 2 * h;
    if (r >= rows) continue;
    const int64_t i = static_cast<int64_t>(q_row(r0 + r)) * a.splits + split;
    float *po = a.po + i * kD;
#pragma unroll
    for (int u = 0; u < 8; ++u)
#pragma unroll
      for (int jj = 0; jj < 2; ++jj) {
        const int j = 2 * h + 4 * jj;
        const int col = 64 * qj + 32 * jj + 4 * u + kc;
        *reinterpret_cast<float2 *>(po + col) = make_float2(o[u][j] * kInv256, o[u][j + 1] * kInv256);
      }
    if (qj == 0 && bsel == 0) {
      a.pml[i * 2] = l[h] > 0.0f ? m[h] * kLn2 : -FLT_MAX;
      a.pml[i * 2 + 1] = l[h];
    }
  }
}

}  // namespace

int verify_tile_hd_launch(float *partial_o, float *partial_ml, const half *q, const int8_t *k_cache,
                          const int8_t *v_cache, const float *k_scale, const float *v_scale, const int *block_tables,
                          int table_width, const int *query_start, const int *context_lens, int num_seqs, int rows,
                          int block_shift, int hq, int hkv, int splits, float scale, cudaStream_t stream,
                          VerifyShortBelow short_below) {
  constexpr int smem = static_cast<int>(sizeof(Smem));
  static const cudaError_t attr =
      cudaFuncSetAttribute(verify_tile_hd_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  if (attr != cudaSuccess) return static_cast<int>(attr);
  Args a;
  a.po = partial_o;
  a.pml = partial_ml;
  a.q = q;
  a.kc = k_cache;
  a.vc = v_cache;
  a.ks = k_scale;
  a.vs = v_scale;
  a.tables = block_tables;
  a.width = table_width;
  a.qs = query_start;
  a.ctx = context_lens;
  a.shift = block_shift;
  a.hq = hq;
  a.hkv = hkv;
  a.group = hq / hkv;
  a.magic = a.group > 1 ? static_cast<unsigned>((0x100000000ull + a.group - 1) / a.group) : 0u;
  a.splits = splits;
  a.scale_log2 = scale * kLog2e;
  a.row_groups = (rows + kRows - 1) / kRows;
  a.short_below = short_below.value;
  verify_tile_hd_kernel<<<dim3(splits, num_seqs, hkv * a.row_groups), kThreads, smem, stream>>>(a);
  return SEVENTY_OK;
}

}  // namespace seventy
