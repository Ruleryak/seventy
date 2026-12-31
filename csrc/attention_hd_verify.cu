#include <cfloat>

#include "attention_hd_warp.cuh"
#include "common.cuh"
#include "verify_int8.cuh"

/*
 * verify_i8_hd: attention of a few new tokens per sequence (speculative verify, short chunks) over an INT8 paged
 * cache (blocks of a power of 2 tokens, at least 8; heads of 128 values) when a (sequence, KV head) has more than 32
 * query rows (row r: new token r / group, query head r % group). seventy_decode_attention_hd (csrc/attention_hd.cu)
 * takes it for these steps.
 *
 * One block of 8 warps per (split, sequence, KV head, group of 128 rows); warp w owns rows 16 w .. 16 w + 15. A split
 * takes a range of 64-key tiles of the sequence's keys. Per tile the block stores K and V (loaded into registers one
 * tile ahead, 16 INT8 values per load) to shared memory as exact FP16 integers, with the keys' scales; then each warp
 *   - computes S = Q K^T (16 x 64) on mma.m8n8k4 (row.col): quad-pair p takes keys 16 p .. 16 p + 15;
 *   - scales each score column by its K scale (times the softmax scale and log2 e), masks the keys after the row's
 *     token (the causal limit ctx + token + 1), runs the online softmax in base 2 on the accumulators, multiplies
 *     each P column by its V scale times 256 and stores P as FP16;
 *   - computes O += P V on mma.m8n8k4 (row.row): quad-pair p owns output values 32 p .. 32 p + 31 (n-tile u, column c
 *     is value 32 p + 16 (c / 4) + 4 u + c % 4).
 * The block writes each row's partial output (divided by 256), maximum (natural log) and sum in the workspace layout
 * of seventy_decode_attention_hd; combine_w_kernel merges the splits. The 16-byte pieces of the shared-memory rows
 * are XOR-swizzled as in csrc/dense_attention.cu. Precision: FP16 Q, K, V and P operands, FP32 accumulation, FP32
 * key scales on the scores and softmax statistics.
 *
 * Row-invariant mode (canon > 0, seventy_decode_attention_hd_canon): the key ranges of csrc/verify_int8.cu's mode (a
 * row's keys in aligned ranges of verify_canon_level(its own 64-key tiles, canon) tiles; class 0 blocks take the
 * ranges of the block's last row, class 1 those of its first row when they differ). A block writes the rows of its
 * class at canon entries per row. Each warp's rows do not depend on the other warps, and tiles past a row's keys leave
 * its state unchanged, so plain steps and verify steps give a row the same bits. Steps with at most 16 rows per
 * (sequence, KV head) take canon_plain_i8_hd below, which spreads the work of the first warp over 8 warps.
 */

namespace seventy {
namespace {

constexpr int kVfD = 128;
constexpr int kVfRows = 128;
constexpr int kVfKeys = 64;
constexpr int kVfWarps = 8;
constexpr int kVfThreads = kVfWarps * 32;
constexpr int kVfPLd = kVfKeys + 8;
constexpr float kVfLog2e = 1.4426950408889634f;
constexpr float kVfLn2 = 0.6931471805599453f;

struct VfSmem {
  alignas(16) half q[kVfRows * kVfD];
  alignas(16) half k[kVfKeys * kVfD];
  alignas(16) half v[kVfKeys * kVfD];
  alignas(16) half p[kVfWarps][16 * kVfPLd];
  alignas(16) float kf[kVfKeys];
  alignas(16) float vf[kVfKeys];
};

__device__ __forceinline__ void vf_mma_rr(float (&c)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float vf_exp2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ uint32_t vf_i8x2(uint32_t w, uint32_t sel) {
  const uint32_t x = __byte_perm(w ^ 0x80808080u, 0x64646464u, sel);
  const __half2 h = __hsub2(*reinterpret_cast<const __half2 *>(&x), __float2half2_rn(1152.f));
  return *reinterpret_cast<const uint32_t *>(&h);
}

__device__ __forceinline__ void vf_ldg(uint4 &r, const void *p, bool pred) {
  asm volatile("{\n\t.reg .pred q;\n\tsetp.ne.b32 q, %5, 0;\n\t@q ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];\n\t}"
               : "+r"(r.x), "+r"(r.y), "+r"(r.z), "+r"(r.w)
               : "l"(p), "r"(static_cast<int>(pred)));
}

__device__ __forceinline__ int vf_qswz(int r) { return r & 3; }

__device__ __forceinline__ int vf_kswz(int r) { return (r & 3) | (((r >> 4) & 1) << 2); }

__device__ __forceinline__ int vf_vswz(int r) { return r & 3; }

__device__ __forceinline__ const uint4 *vf_piece(const half *base, int row, int piece, int swz) {
  return reinterpret_cast<const uint4 *>(base + row * kVfD) + (piece ^ swz);
}

__device__ __forceinline__ void vf_store_i8(half *base, int row, int piece16, int swz, const uint4 &w) {
  uint4 lo, hi;
  lo.x = vf_i8x2(w.x, 0x4140);
  lo.y = vf_i8x2(w.x, 0x4342);
  lo.z = vf_i8x2(w.y, 0x4140);
  lo.w = vf_i8x2(w.y, 0x4342);
  hi.x = vf_i8x2(w.z, 0x4140);
  hi.y = vf_i8x2(w.z, 0x4342);
  hi.z = vf_i8x2(w.w, 0x4140);
  hi.w = vf_i8x2(w.w, 0x4342);
  uint4 *row_base = reinterpret_cast<uint4 *>(base + row * kVfD);
  row_base[(2 * piece16) ^ swz] = lo;
  row_base[(2 * piece16 + 1) ^ swz] = hi;
}

__global__ void __launch_bounds__(kVfThreads, 1) verify_i8_hd_kernel(
    float *partial_o, float *partial_ml, const half *q, const int8_t *k_cache, const int8_t *v_cache,
    const float *k_scale, const float *v_scale, const int *block_tables, int table_width, const int *query_start,
    const int *context_lens, int block_shift, int hq, int hkv, int group, unsigned group_magic, int max_splits,
    float scale, int row_groups, VerifyCanon canon_option, VerifyShortBelow short_option) {
  const int canon = canon_option.value, short_below = short_option.value;
  extern __shared__ __align__(16) unsigned char vf_smem[];
  VfSmem &s = *reinterpret_cast<VfSmem *>(vf_smem);
  const int split = blockIdx.x, b = blockIdx.y;
  const int kh = blockIdx.z / row_groups, r0 = (blockIdx.z % row_groups) * kVfRows;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int quad = (lane >> 2) & 3, idx = (lane & 3) + ((lane >> 4) << 2);
  const int t0 = query_start[b];
  const int tokens = query_start[b + 1] - t0;
  const int rows = min(kVfRows, group * tokens - r0);
  if (rows <= 0) return;
  const int ctx = context_lens[b];
  if (ctx < short_below) return;
  const int total = ctx + tokens;
  const int ntiles = (total + kVfKeys - 1) / kVfKeys;
  auto token_of = [&](int r) {
    return group == 1 ? r0 + r : static_cast<int>(__umulhi(static_cast<unsigned>(r0 + r), group_magic));
  };
  auto q_row = [&](int r) {
    const int tok = token_of(r);
    return (t0 + tok) * hq + kh * group + (r0 + r - tok * group);
  };
  auto row_tiles = [&](int r) { return (ctx + token_of(r) + 1 + kVfKeys - 1) / kVfKeys; };
  int tile_begin, tile_end, slot = split, stride = max_splits, cls = 0, level0 = 0;
  int nb = 0, level = 0, last_tiles = 0, first0 = 0;
  if (canon > 0) {
    stride = canon;
    nb = gridDim.x / 2;
    cls = split >= nb ? 1 : 0;
    slot = split - cls * nb;
    level0 = verify_canon_level(row_tiles(rows - 1), canon);
    const int level1 = verify_canon_level(row_tiles(0), canon);
    if (cls == 1 && level1 == level0) return;
    last_tiles = row_tiles(rows - 1);
    for (int tok = token_of(0); tok <= token_of(rows - 1); ++tok) {
      const int tr = (ctx + tok + 1 + kVfKeys - 1) / kVfKeys;
      if (verify_canon_level(tr, canon) != level0) {
        first0 = min(rows, (tok + 1) * group - r0);
        if (cls == 1) last_tiles = tr;
      }
    }
    level = cls ? level1 : level0;
    if (slot * level >= last_tiles) return;
    tile_begin = slot * level;
    tile_end = min(tile_begin + level, last_tiles);
  } else {
    const int used = max(1, min(max_splits, ntiles));
    if (split >= used) {
      for (int r = tid; r < rows; r += kVfThreads) {
        const int64_t i = static_cast<int64_t>(q_row(r)) * max_splits + split;
        partial_ml[i * 2] = -FLT_MAX;
        partial_ml[i * 2 + 1] = 0.0f;
      }
      return;
    }
    tile_begin = static_cast<int>(static_cast<int64_t>(ntiles) * split / used);
    tile_end = static_cast<int>(static_cast<int64_t>(ntiles) * (split + 1) / used);
  }

  const int *table = block_tables + static_cast<int64_t>(b) * table_width;
  const int last_block = (total - 1) >> block_shift;
  const int bmask = (1 << block_shift) - 1;
  const int lkey = tid >> 3, lpiece = tid & 7;
  auto table_entry = [&](int tile, int j) {
    const int pos = tile * kVfKeys + lkey + 32 * j;
    return __ldg(table + min(pos >> block_shift, last_block));
  };
  uint4 kr[2] = {make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0)}, vr[2] = {kr[0], kr[1]};
  float ksr[2] = {0.f, 0.f}, vsr[2] = {0.f, 0.f};
  int blk[2];
  auto load_tile = [&](int tile) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int pos = tile * kVfKeys + lkey + 32 * j;
      const bool ok = pos < total;
      const int64_t vec = static_cast<int64_t>(((blk[j] << block_shift) + (pos & bmask)) * hkv + kh);
      vf_ldg(kr[j], k_cache + vec * kVfD + lpiece * 16, ok);
      vf_ldg(vr[j], v_cache + vec * kVfD + lpiece * 16, ok);
      if (lpiece == 0) {
        ksr[j] = ok ? __ldg(k_scale + vec) : 0.f;
        vsr[j] = ok ? __ldg(v_scale + vec) : 0.f;
      }
    }
  };
#pragma unroll
  for (int j = 0; j < 2; ++j) blk[j] = table_entry(tile_begin, j);
  load_tile(tile_begin);
  if (tile_begin + 1 < tile_end) {
#pragma unroll
    for (int j = 0; j < 2; ++j) blk[j] = table_entry(tile_begin + 1, j);
  }

  for (int e = tid; e < kVfRows * (kVfD / 8); e += kVfThreads) {
    const int r = e / (kVfD / 8), c = e % (kVfD / 8);
    uint4 val = make_uint4(0, 0, 0, 0);
    if (r < rows) val = __ldg(reinterpret_cast<const uint4 *>(q + static_cast<int64_t>(q_row(r)) * kVfD) + c);
    *reinterpret_cast<uint4 *>(s.q + r * kVfD + 8 * (c ^ vf_qswz(r))) = val;
  }

  for (;;) {
  float o[2][4][8];
#pragma unroll
  for (int t = 0; t < 2; ++t)
#pragma unroll
    for (int u = 0; u < 4; ++u)
#pragma unroll
      for (int j = 0; j < 8; ++j) o[t][u][j] = 0.f;
  float run_max[2][2], run_sum[2][2];
  int len[2][2];
#pragma unroll
  for (int t = 0; t < 2; ++t)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int r = 16 * warp + (idx & 1) + 2 * h + 4 * (idx >> 2) + 8 * t;
      len[t][h] = r < rows ? ctx + token_of(r) + 1 : 0;
      run_max[t][h] = -INFINITY;
      run_sum[t][h] = 0.f;
    }
  const bool active = 16 * warp < rows;
  const float kfac = scale * kVfLog2e;
  half *pw = s.p[warp];
  const int qrow0 = 16 * warp + idx;
  const int vk = lane & 3;
  const int vpiece = 4 * quad + 2 * (idx >> 2);
  const int kc = 2 * ((idx >> 1) & 1);

#pragma unroll 1
  for (int tile = tile_begin; tile < tile_end; ++tile) {
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int r = lkey + 32 * j;
      vf_store_i8(s.k, r, lpiece, vf_kswz(r), kr[j]);
      vf_store_i8(s.v, r, lpiece, vf_vswz(r), vr[j]);
      if (lpiece == 0) {
        s.kf[r] = ksr[j] * kfac;
        s.vf[r] = vsr[j] * 256.f;
      }
    }
    __syncthreads();
    if (tile + 1 < tile_end) {
      load_tile(tile + 1);
      if (tile + 2 < tile_end) {
#pragma unroll
        for (int j = 0; j < 2; ++j) blk[j] = table_entry(tile + 2, j);
      }
    }
    if (!active) continue;

    float sc[2][2][8];
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
      for (int nn = 0; nn < 2; ++nn)
#pragma unroll
        for (int j = 0; j < 8; ++j) sc[t][nn][j] = 0.f;
#pragma unroll 4
    for (int c = 0; c < kVfD / 8; ++c) {
      uint4 a[2], bk[2];
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        const int r = qrow0 + 8 * t;
        a[t] = *vf_piece(s.q, r, c, vf_qswz(r));
      }
#pragma unroll
      for (int nn = 0; nn < 2; ++nn) {
        const int r = 16 * quad + 8 * nn + idx;
        bk[nn] = *vf_piece(s.k, r, c, vf_kswz(r));
      }
#pragma unroll
      for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int nn = 0; nn < 2; ++nn) mma_m8n8k4(sc[t][nn], a[t].x, a[t].y, bk[nn].x, bk[nn].y);
#pragma unroll
      for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int nn = 0; nn < 2; ++nn) mma_m8n8k4(sc[t][nn], a[t].z, a[t].w, bk[nn].z, bk[nn].w);
    }

    const int pos0 = tile * kVfKeys;
    float kfv[2][4], vfv[2][4];
#pragma unroll
    for (int nn = 0; nn < 2; ++nn) {
      const int key = 16 * quad + 8 * nn + kc;
      const float2 a01 = *reinterpret_cast<const float2 *>(s.kf + key);
      const float2 a45 = *reinterpret_cast<const float2 *>(s.kf + key + 4);
      const float2 b01 = *reinterpret_cast<const float2 *>(s.vf + key);
      const float2 b45 = *reinterpret_cast<const float2 *>(s.vf + key + 4);
      kfv[nn][0] = a01.x;
      kfv[nn][1] = a01.y;
      kfv[nn][2] = a45.x;
      kfv[nn][3] = a45.y;
      vfv[nn][0] = b01.x;
      vfv[nn][1] = b01.y;
      vfv[nn][2] = b45.x;
      vfv[nn][3] = b45.y;
    }
    float alpha[2][2];
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float x[2][4];
        float mx = -INFINITY;
#pragma unroll
        for (int nn = 0; nn < 2; ++nn)
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int j = 2 * h + (e & 1) + 4 * (e >> 1);
            const int pos = pos0 + 16 * quad + 8 * nn + kc + (e & 1) + 4 * (e >> 1);
            x[nn][e] = pos < len[t][h] ? sc[t][nn][j] * kfv[nn][e] : -INFINITY;
            mx = fmaxf(mx, x[nn][e]);
          }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
        const float nm = fmaxf(run_max[t][h], mx);
        alpha[t][h] = run_max[t][h] == -INFINITY ? 0.f : vf_exp2(run_max[t][h] - nm);
        run_max[t][h] = nm;
        const float sub = nm == -INFINITY ? 0.f : nm;
        const int row = (idx & 1) + 2 * h + 4 * (idx >> 2) + 8 * t;
        float sum = 0.f;
#pragma unroll
        for (int nn = 0; nn < 2; ++nn) {
          float p[4];
#pragma unroll
          for (int e = 0; e < 4; ++e) p[e] = vf_exp2(x[nn][e] - sub);
          sum += (p[0] + p[1]) + (p[2] + p[3]);
          const int key = 16 * quad + 8 * nn + kc;
          *reinterpret_cast<__half2 *>(pw + row * kVfPLd + key) =
              __floats2half2_rn(p[0] * vfv[nn][0], p[1] * vfv[nn][1]);
          *reinterpret_cast<__half2 *>(pw + row * kVfPLd + key + 4) =
              __floats2half2_rn(p[2] * vfv[nn][2], p[3] * vfv[nn][3]);
        }
        run_sum[t][h] = run_sum[t][h] * alpha[t][h] + sum;
      }
    bool rescale = false;
#pragma unroll
    for (int t = 0; t < 2; ++t) rescale |= alpha[t][0] != 1.f || alpha[t][1] != 1.f;
    if (__any_sync(0xffffffffu, rescale)) {
#pragma unroll
      for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int u = 0; u < 4; ++u)
#pragma unroll
          for (int j = 0; j < 8; ++j) o[t][u][j] *= alpha[t][(j >> 1) & 1];
    }
    __syncwarp();

#pragma unroll 4
    for (int st = 0; st < kVfKeys / 4; ++st) {
      const int vrow = 4 * st + vk;
      const uint4 v0 = *vf_piece(s.v, vrow, vpiece, vf_vswz(vrow));
      const uint4 v1 = *vf_piece(s.v, vrow, vpiece + 1, vf_vswz(vrow));
      uint2 pa[2];
#pragma unroll
      for (int t = 0; t < 2; ++t) pa[t] = *reinterpret_cast<const uint2 *>(pw + (8 * t + idx) * kVfPLd + 4 * st);
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        vf_mma_rr(o[t][0], pa[t].x, pa[t].y, v0.x, v0.y);
        vf_mma_rr(o[t][1], pa[t].x, pa[t].y, v0.z, v0.w);
        vf_mma_rr(o[t][2], pa[t].x, pa[t].y, v1.x, v1.y);
        vf_mma_rr(o[t][3], pa[t].x, pa[t].y, v1.z, v1.w);
      }
    }
    __syncwarp();
  }

  const bool more = canon > 0 && (slot + nb) * level < last_tiles;
  if (more) {
    tile_begin = (slot + nb) * level;
    tile_end = min(tile_begin + level, last_tiles);
#pragma unroll
    for (int j = 0; j < 2; ++j) blk[j] = table_entry(tile_begin, j);
    load_tile(tile_begin);
    if (tile_begin + 1 < tile_end) {
#pragma unroll
      for (int j = 0; j < 2; ++j) blk[j] = table_entry(tile_begin + 1, j);
    }
  }
  constexpr float kInv256 = 1.f / 256.f;
#pragma unroll
  for (int t = 0; t < 2; ++t)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float l = run_sum[t][h];
      l += __shfl_xor_sync(0xffffffffu, l, 2);
      l += __shfl_xor_sync(0xffffffffu, l, 4);
      l += __shfl_xor_sync(0xffffffffu, l, 8);
      const int row = 16 * warp + (idx & 1) + 2 * h + 4 * (idx >> 2) + 8 * t;
      if (row >= rows) continue;
      if (canon > 0 && (row >= first0 ? 0 : 1) != cls) continue;
      const int64_t i = static_cast<int64_t>(q_row(row)) * stride + slot;
      float *po = partial_o + i * kVfD;
#pragma unroll
      for (int u = 0; u < 4; ++u)
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
          const int j = 2 * h + 4 * jj;
          const int col = 32 * quad + 16 * jj + 4 * u + kc;
          *reinterpret_cast<float2 *>(po + col) = make_float2(o[t][u][j] * kInv256, o[t][u][j + 1] * kInv256);
        }
      if ((lane & 0xE) == 0) {
        partial_ml[i * 2] = l > 0.f ? run_max[t][h] * kVfLn2 : -FLT_MAX;
        partial_ml[i * 2 + 1] = l;
      }
    }
  if (!more) return;
  slot += nb;
  }
}


constexpr int kCpStage = 2;
constexpr int kCpRows = 16;

struct CpSmem {
  alignas(16) half q[kCpRows * kVfD];
  alignas(16) half k[kCpStage][kVfKeys * kVfD];
  alignas(16) half v[kCpStage][kVfKeys * kVfD];
  alignas(16) half p[kCpStage][kCpRows * kVfPLd];
  alignas(16) float kf[kCpStage][kVfKeys];
  alignas(16) float vf[kCpStage][kVfKeys];
  float mx[kCpStage][2][kCpRows];
  float alpha[kCpStage][kCpRows];
  float rmax[2][kCpRows];
  float sum[kCpStage][2][2][2][32];
};

/*
 * canon_plain_i8_hd: the row-invariant mode of verify_i8_hd for steps with at most 16 query rows per (sequence, KV
 * head), which are the plain steps of MiniCPM5. verify_i8_hd computes these rows on its first warp only. This kernel
 * gives each row the same operations in the same order on all 8 warps of the block. The key ranges, the classes and
 * the workspace entries are those of verify_i8_hd. A block takes the tiles of its range in stages of kCpStage tiles:
 *   - the block stores the stage's K and V (loaded into registers one stage before) to shared memory as FP16;
 *   - warp w computes the scores of tile w / 4 for rows 8 (w % 2) .. 8 (w % 2) + 7 and the 32 keys of half
 *     (w / 2) % 2 (the accumulator sc[t][nn] of verify_i8_hd), masks and scales them, and writes their row maxima;
 *   - each warp gets the running maximum before its tile from the maxima of the earlier tiles, computes P and its
 *     part of the row sums, and stores P as FP16;
 *   - warp w then owns the output values of n-tile w / 2 for rows 8 (w % 2) .. 8 (w % 2) + 7 (o[t][u] of
 *     verify_i8_hd) and computes O = alpha O + P V for the tiles of the stage in order; warps 0 and 1 also keep the
 *     row sums in the lane layout of verify_i8_hd.
 * A maximum does not depend on the order of its operands, and each sum and output value gets the operations of
 * verify_i8_hd in the same order, so a row gets the bits of a verify step.
 */
__global__ void __launch_bounds__(kVfThreads, 1) canon_plain_i8_hd_kernel(
    float *partial_o, float *partial_ml, const half *q, const int8_t *k_cache, const int8_t *v_cache,
    const float *k_scale, const float *v_scale, const int *block_tables, int table_width, const int *query_start,
    const int *context_lens, int block_shift, int hq, int hkv, int group, unsigned group_magic, float scale,
    int canon) {
  extern __shared__ __align__(16) unsigned char cp_smem[];
  CpSmem &s = *reinterpret_cast<CpSmem *>(cp_smem);
  const int split = blockIdx.x, b = blockIdx.y, kh = blockIdx.z;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int quad = (lane >> 2) & 3, idx = (lane & 3) + ((lane >> 4) << 2);
  const int t0 = query_start[b];
  const int tokens = query_start[b + 1] - t0;
  const int rows = min(kCpRows, group * tokens);
  if (rows <= 0) return;
  const int ctx = context_lens[b];
  const int total = ctx + tokens;
  auto token_of = [&](int r) {
    return group == 1 ? r : static_cast<int>(__umulhi(static_cast<unsigned>(r), group_magic));
  };
  auto q_row = [&](int r) {
    const int tok = token_of(r);
    return (t0 + tok) * hq + kh * group + (r - tok * group);
  };
  auto row_tiles = [&](int r) { return (ctx + token_of(r) + 1 + kVfKeys - 1) / kVfKeys; };
  const int nb = gridDim.x / 2;
  const int cls = split >= nb ? 1 : 0;
  int slot = split - cls * nb;
  const int level0 = verify_canon_level(row_tiles(rows - 1), canon);
  const int level1 = verify_canon_level(row_tiles(0), canon);
  if (cls == 1 && level1 == level0) return;
  int last_tiles = row_tiles(rows - 1), first0 = 0;
  for (int tok = 0; tok <= token_of(rows - 1); ++tok) {
    const int tr = (ctx + tok + 1 + kVfKeys - 1) / kVfKeys;
    if (verify_canon_level(tr, canon) != level0) {
      first0 = min(rows, (tok + 1) * group);
      if (cls == 1) last_tiles = tr;
    }
  }
  const int level = cls ? level1 : level0;
  if (slot * level >= last_tiles) return;
  int tile_begin = slot * level;
  int tile_end = min(tile_begin + level, last_tiles);

  const int *table = block_tables + static_cast<int64_t>(b) * table_width;
  const int last_block = (total - 1) >> block_shift;
  const int bmask = (1 << block_shift) - 1;
  const int lkey = tid >> 3, lpiece = tid & 7;
  uint4 kr[kCpStage][2], vr[kCpStage][2];
  float ksr[kCpStage][2], vsr[kCpStage][2];
  int blk[kCpStage][2];
#pragma unroll
  for (int i = 0; i < kCpStage; ++i)
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      kr[i][j] = make_uint4(0, 0, 0, 0);
      vr[i][j] = kr[i][j];
      ksr[i][j] = 0.f;
      vsr[i][j] = 0.f;
    }
  auto fetch_tables = [&](int first) {
#pragma unroll
    for (int i = 0; i < kCpStage; ++i)
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int pos = (first + i) * kVfKeys + lkey + 32 * j;
        blk[i][j] = __ldg(table + min(pos >> block_shift, last_block));
      }
  };
  auto load_stage_at = [&](int first, int end) {
#pragma unroll
    for (int i = 0; i < kCpStage; ++i)
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int pos = (first + i) * kVfKeys + lkey + 32 * j;
        const bool ok = first + i < end && pos < total;
        const int64_t vec = static_cast<int64_t>(((blk[i][j] << block_shift) + (pos & bmask)) * hkv + kh);
        vf_ldg(kr[i][j], k_cache + vec * kVfD + lpiece * 16, ok);
        vf_ldg(vr[i][j], v_cache + vec * kVfD + lpiece * 16, ok);
        if (lpiece == 0) {
          ksr[i][j] = ok ? __ldg(k_scale + vec) : 0.f;
          vsr[i][j] = ok ? __ldg(v_scale + vec) : 0.f;
        }
      }
  };
  fetch_tables(tile_begin);
  load_stage_at(tile_begin, tile_end);
  if (tile_begin + kCpStage < tile_end) fetch_tables(tile_begin + kCpStage);

  for (int e = tid; e < kCpRows * (kVfD / 8); e += kVfThreads) {
    const int r = e / (kVfD / 8), c = e % (kVfD / 8);
    uint4 val = make_uint4(0, 0, 0, 0);
    if (r < rows) val = __ldg(reinterpret_cast<const uint4 *>(q + static_cast<int64_t>(q_row(r)) * kVfD) + c);
    *reinterpret_cast<uint4 *>(s.q + r * kVfD + 8 * (c ^ vf_qswz(r))) = val;
  }
  const int qi = warp >> 2, qt = warp & 1, qn = (warp >> 1) & 1;
  const int pt = warp & 1, pu = warp >> 1;
  const int kc = 2 * ((idx >> 1) & 1);
  auto row_of = [&](int t, int h) { return (idx & 1) + 2 * h + 4 * (idx >> 2) + 8 * t; };
  int qlen[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int r = row_of(qt, h);
    qlen[h] = r < rows ? ctx + token_of(r) + 1 : 0;
  }
  const float kfac = scale * kVfLog2e;
  const int vk = lane & 3;
  const int vpiece = 4 * quad + 2 * (idx >> 2) + (pu >> 1);
  const int qkey = 16 * quad + 8 * qn + kc;
  for (;;) {
  if (tid < kCpRows) s.rmax[0][tid] = -INFINITY;
  float o[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) o[j] = 0.f;
  float run_sum[2] = {0.f, 0.f};
  int par = 0;

#pragma unroll 1
  for (int first = tile_begin; first < tile_end; first += kCpStage, par ^= 1) {
    const int nt = min(kCpStage, tile_end - first);
    __syncthreads();
#pragma unroll
    for (int i = 0; i < kCpStage; ++i) {
      if (i >= nt) break;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int r = lkey + 32 * j;
        vf_store_i8(s.k[i], r, lpiece, vf_kswz(r), kr[i][j]);
        vf_store_i8(s.v[i], r, lpiece, vf_vswz(r), vr[i][j]);
        if (lpiece == 0) {
          s.kf[i][r] = ksr[i][j] * kfac;
          s.vf[i][r] = vsr[i][j] * 256.f;
        }
      }
    }
    __syncthreads();
    if (first + kCpStage < tile_end) {
      load_stage_at(first + kCpStage, tile_end);
      if (first + 2 * kCpStage < tile_end) fetch_tables(first + 2 * kCpStage);
    }

    const bool qk = qi < nt;
    float x[2][4];
    if (qk) {
      float sc[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) sc[j] = 0.f;
      const int ar = idx + 8 * qt, br = 16 * quad + 8 * qn + idx;
#pragma unroll 4
      for (int c = 0; c < kVfD / 8; ++c) {
        const uint4 a = *vf_piece(s.q, ar, c, vf_qswz(ar));
        const uint4 bk = *vf_piece(s.k[qi], br, c, vf_kswz(br));
        mma_m8n8k4(sc, a.x, a.y, bk.x, bk.y);
        mma_m8n8k4(sc, a.z, a.w, bk.z, bk.w);
      }
      const float2 a01 = *reinterpret_cast<const float2 *>(s.kf[qi] + qkey);
      const float2 a45 = *reinterpret_cast<const float2 *>(s.kf[qi] + qkey + 4);
      const float kfv[4] = {a01.x, a01.y, a45.x, a45.y};
      const int pos0 = (first + qi) * kVfKeys;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float mx = -INFINITY;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int j = 2 * h + (e & 1) + 4 * (e >> 1);
          const int pos = pos0 + qkey + (e & 1) + 4 * (e >> 1);
          x[h][e] = pos < qlen[h] ? sc[j] * kfv[e] : -INFINITY;
          mx = fmaxf(mx, x[h][e]);
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
        if ((lane & 0xE) == 0) s.mx[qi][qn][row_of(qt, h)] = mx;
      }
    }
    __syncthreads();

    if (qk) {
      const float2 b01 = *reinterpret_cast<const float2 *>(s.vf[qi] + qkey);
      const float2 b45 = *reinterpret_cast<const float2 *>(s.vf[qi] + qkey + 4);
      const float vfv[4] = {b01.x, b01.y, b45.x, b45.y};
      half *pw = s.p[qi];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int row = row_of(qt, h);
        float before = s.rmax[par][row];
        float nm = before;
#pragma unroll
        for (int i = 0; i < kCpStage; ++i) {
          if (i > qi) break;
          before = nm;
          nm = fmaxf(nm, fmaxf(s.mx[i][0][row], s.mx[i][1][row]));
        }
        const float alpha = before == -INFINITY ? 0.f : vf_exp2(before - nm);
        const float sub = nm == -INFINITY ? 0.f : nm;
        float p[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) p[e] = vf_exp2(x[h][e] - sub);
        s.sum[qi][qt][qn][h][lane] = (p[0] + p[1]) + (p[2] + p[3]);
        *reinterpret_cast<__half2 *>(pw + row * kVfPLd + qkey) = __floats2half2_rn(p[0] * vfv[0], p[1] * vfv[1]);
        *reinterpret_cast<__half2 *>(pw + row * kVfPLd + qkey + 4) =
            __floats2half2_rn(p[2] * vfv[2], p[3] * vfv[3]);
        if (qn == 0 && (lane & 0xE) == 0) {
          s.alpha[qi][row] = alpha;
          if (qi == nt - 1) s.rmax[par ^ 1][row] = nm;
        }
      }
    }
    __syncthreads();

#pragma unroll
    for (int i = 0; i < kCpStage; ++i) {
      if (i >= nt) break;
      const float al[2] = {s.alpha[i][row_of(pt, 0)], s.alpha[i][row_of(pt, 1)]};
      if (pu == 0) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          float sum = 0.f;
          sum += s.sum[i][pt][0][h][lane];
          sum += s.sum[i][pt][1][h][lane];
          run_sum[h] = run_sum[h] * al[h] + sum;
        }
      }
      if (__any_sync(0xffffffffu, s.alpha[i][lane & 15] != 1.f)) {
#pragma unroll
        for (int j = 0; j < 8; ++j) o[j] *= al[(j >> 1) & 1];
      }
      const half *pw = s.p[i];
#pragma unroll 4
      for (int st = 0; st < kVfKeys / 4; ++st) {
        const int vrow = 4 * st + vk;
        const uint4 vv = *vf_piece(s.v[i], vrow, vpiece, vf_vswz(vrow));
        const uint2 pa = *reinterpret_cast<const uint2 *>(pw + (8 * pt + idx) * kVfPLd + 4 * st);
        if (pu & 1)
          vf_mma_rr(o, pa.x, pa.y, vv.z, vv.w);
        else
          vf_mma_rr(o, pa.x, pa.y, vv.x, vv.y);
      }
    }
  }

  const int next = slot + nb;
  const bool more = next * level < last_tiles;
  if (more) {
    fetch_tables(next * level);
    load_stage_at(next * level, min(next * level + level, last_tiles));
    if (next * level + kCpStage < min(next * level + level, last_tiles)) fetch_tables(next * level + kCpStage);
  }
  constexpr float kInv256 = 1.f / 256.f;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    float l = run_sum[h];
    l += __shfl_xor_sync(0xffffffffu, l, 2);
    l += __shfl_xor_sync(0xffffffffu, l, 4);
    l += __shfl_xor_sync(0xffffffffu, l, 8);
    const int row = row_of(pt, h);
    if (row >= rows) continue;
    if ((row >= first0 ? 0 : 1) != cls) continue;
    const int64_t i = static_cast<int64_t>(q_row(row)) * canon + slot;
    float *po = partial_o + i * kVfD;
#pragma unroll
    for (int jj = 0; jj < 2; ++jj) {
      const int j = 2 * h + 4 * jj;
      const int col = 32 * quad + 16 * jj + 4 * pu + kc;
      *reinterpret_cast<float2 *>(po + col) = make_float2(o[j] * kInv256, o[j + 1] * kInv256);
    }
    if (pu == 0 && (lane & 0xE) == 0) {
      partial_ml[i * 2] = l > 0.f ? s.rmax[par][row] * kVfLn2 : -FLT_MAX;
      partial_ml[i * 2 + 1] = l;
    }
  }
  if (!more) return;
  slot = next;
  tile_begin = slot * level;
  tile_end = min(tile_begin + level, last_tiles);
  __syncthreads();
  }
}

}  // namespace

/*
 * Blocks per class of the row-invariant kernels for `pairs` (sequence, KV head, row group) triples: about one block
 * per SM (one block of these kernels fits an SM), at most one per range. Block j of a class takes the ranges j,
 * j + blocks, ... in turn: each range writes its own partial output, so the result does not depend on the count.
 */
int hd_canon_blocks(int pairs, int canon) {
  constexpr int kDevices = 64;
  static int sms[kDevices] = {0};
  int dev = 0;
  cudaGetDevice(&dev);
  int n = 80;
  if (dev >= 0 && dev < kDevices) {
    if (!sms[dev]) cudaDeviceGetAttribute(&sms[dev], cudaDevAttrMultiProcessorCount, dev);
    n = sms[dev];
  }
  return max(1, min(canon, (n + max(1, pairs) - 1) / max(1, pairs)));
}

int verify_i8_hd_launch(float *partial_o, float *partial_ml, const half *q, const int8_t *k_cache,
                        const int8_t *v_cache, const float *k_scale, const float *v_scale, const int *block_tables,
                        int table_width, const int *query_start, const int *context_lens, int num_seqs, int rows,
                        int block_shift, int hq, int hkv, int splits, float scale, cudaStream_t stream,
                        VerifyCanon canon, VerifyShortBelow short_below) {
  constexpr int smem = static_cast<int>(sizeof(VfSmem));
  static const cudaError_t attr =
      cudaFuncSetAttribute(verify_i8_hd_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  if (attr != cudaSuccess) return static_cast<int>(attr);
  const int group = hq / hkv;
  const unsigned magic = group > 1 ? static_cast<unsigned>((0x100000000ull + group - 1) / group) : 0u;
  const int row_groups = (rows + kVfRows - 1) / kVfRows;
  const int grid = canon.value > 0 ? 2 * hd_canon_blocks(num_seqs * hkv * row_groups, canon.value) : splits;
  verify_i8_hd_kernel<<<dim3(grid, num_seqs, hkv * row_groups), kVfThreads, smem,
                        stream>>>(partial_o, partial_ml, q, k_cache, v_cache, k_scale, v_scale, block_tables,
                                  table_width, query_start, context_lens, block_shift, hq, hkv, group, magic, splits,
                                  scale, row_groups, canon, short_below);
  return SEVENTY_OK;
}

int canon_plain_i8_hd_launch(float *partial_o, float *partial_ml, const half *q, const int8_t *k_cache,
                             const int8_t *v_cache, const float *k_scale, const float *v_scale,
                             const int *block_tables, int table_width, const int *query_start,
                             const int *context_lens, int num_seqs, int block_shift, int hq, int hkv, float scale,
                             int canon, cudaStream_t stream) {
  constexpr int smem = static_cast<int>(sizeof(CpSmem));
  static const cudaError_t attr =
      cudaFuncSetAttribute(canon_plain_i8_hd_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  if (attr != cudaSuccess) return static_cast<int>(attr);
  const int group = hq / hkv;
  const unsigned magic = group > 1 ? static_cast<unsigned>((0x100000000ull + group - 1) / group) : 0u;
  canon_plain_i8_hd_kernel<<<dim3(2 * hd_canon_blocks(num_seqs * hkv, canon), num_seqs, hkv), kVfThreads, smem,
                             stream>>>(
      partial_o, partial_ml, q, k_cache, v_cache, k_scale, v_scale, block_tables, table_width, query_start,
      context_lens, block_shift, hq, hkv, group, magic, scale, canon);
  return SEVENTY_OK;
}

}  // namespace seventy
