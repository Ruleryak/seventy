#include <cfloat>

#include "attention_hd_warp.cuh"
#include "common.cuh"
#include "verify_int8.cuh"

/*
 * verify_i8_hd: attention of a few new tokens per sequence (speculative verify, short chunks) over an INT8 paged
 * cache (blocks of a power of 2 tokens, at least 8; heads of 128 values) when a (sequence, KV head) has more than 32
 * query rows (row r: new token r / group, query head r % group). seventy_decode_attention_hd (csrc/attention_hd.cu)
 * takes it for these steps; SEVENTY_HD_DECODE=block selects decode_i8_hd_kernel instead.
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
 * row's keys in aligned ranges of verify_canon_tiles(its own 64-key tiles, canon) tiles; class 0 blocks take the
 * ranges of the block's last row, class 1 those of its first row when they differ). A block writes the rows of its
 * class at canon entries per row. Each warp's rows do not depend on the other warps, and tiles past a row's keys leave
 * its state unchanged, so plain steps (16 rows) and verify steps give a row the same bits.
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
    float scale, int row_groups, int canon) {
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
  if (canon > 0) {
    stride = canon;
    cls = split >= canon ? 1 : 0;
    slot = split - cls * canon;
    level0 = verify_canon_tiles(row_tiles(rows - 1), canon);
    const int level1 = verify_canon_tiles(row_tiles(0), canon);
    if (cls == 1 && level1 == level0) return;
    int last_tiles = row_tiles(rows - 1);
    if (cls == 1)
      for (int r = 0; r < rows; r += group) {
        const int tr = row_tiles(r);
        if (verify_canon_tiles(tr, canon) == level1) last_tiles = tr;
      }
    const int level = cls ? level1 : level0;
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

  if (!active) return;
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
      if (canon > 0 && (verify_canon_tiles(row_tiles(row), canon) == level0 ? 0 : 1) != cls) continue;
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
}

}  // namespace

int verify_i8_hd_launch(float *partial_o, float *partial_ml, const half *q, const int8_t *k_cache,
                        const int8_t *v_cache, const float *k_scale, const float *v_scale, const int *block_tables,
                        int table_width, const int *query_start, const int *context_lens, int num_seqs, int rows,
                        int block_shift, int hq, int hkv, int splits, float scale, cudaStream_t stream, int canon) {
  constexpr int smem = static_cast<int>(sizeof(VfSmem));
  static const cudaError_t attr =
      cudaFuncSetAttribute(verify_i8_hd_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  if (attr != cudaSuccess) return static_cast<int>(attr);
  const int group = hq / hkv;
  const unsigned magic = group > 1 ? static_cast<unsigned>((0x100000000ull + group - 1) / group) : 0u;
  const int row_groups = (rows + kVfRows - 1) / kVfRows;
  verify_i8_hd_kernel<<<dim3(canon > 0 ? 2 * canon : splits, num_seqs, hkv * row_groups), kVfThreads, smem,
                        stream>>>(partial_o, partial_ml, q, k_cache, v_cache, k_scale, v_scale, block_tables,
                                  table_width, query_start, context_lens, block_shift, hq, hkv, group, magic, splits,
                                  scale, row_groups, canon);
  return SEVENTY_OK;
}

}  // namespace seventy
