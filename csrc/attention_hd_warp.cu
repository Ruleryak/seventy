#include <cfloat>
#include <climits>

#include "attention_hd_warp.cuh"
#include "common.cuh"

/*
 * decode_i8w_hd: decode attention over an INT8 paged cache (blocks of a power of 2 tokens, at least 8; heads of 128
 * values) for the query rows of a (sequence, KV head) in groups of 16 (8 when a step has at most 8 rows per KV head):
 * row r of a sequence is new token r / group, query head r % group. A row group takes the keys up to its last token
 * (its split ranges come from that key count; the rows of earlier tokens mask the later keys).
 * seventy_decode_attention_hd (csrc/attention_hd.cu) takes it for steps of up to 16 rows, which are the decode steps
 * of MiniCPM5; SEVENTY_HD_DECODE=block selects decode_i8_hd_kernel instead.
 *
 * One block of 8 warps per (split, row group, sequence, KV head), row group fastest; seventy.ops.attention_hd.
 * decode_splits gives about one block per SM. A split takes whole 32-key chunks; warp w of the block takes chunks w,
 * w + 8, ... of the split and keeps its
 * own online softmax, so the warps never wait for each other inside the key loop. Per chunk, a warp:
 *   - stores the chunk's K, V and scales (in registers since the previous chunk) to its own shared memory. A load
 *     covers 8 consecutive keys of one cache block per 8 lanes (16 bytes per lane), so a warp load reads 4 whole
 *     key rows; the 16-byte pieces of a row are XOR-swizzled by the key so that the fragment loads below hit
 *     distinct banks. It then starts the loads of the next chunk's K and scales;
 *   - computes S = Q K^T on mma.m8n8k4 (row.col): quad-pair p takes keys 8 p .. 8 p + 7, the thread holds key
 *     8 p + i as the B column (INT8 converted to exact FP16 integers), Q comes from shared memory (A rows i, i + 8);
 *   - starts the loads of the next chunk's V;
 *   - runs the online softmax in base 2 on the accumulators (row maxima over the 8 lanes of a row), multiplies each
 *     P column by the V scale times 256 and stores P as FP16; the outputs are rescaled only when a maximum moved;
 *   - computes O += P V on mma.m8n8k4 (row.row): quad-pair p owns output values 32 p .. 32 p + 31; the B fragment
 *     of a thread is one 16-byte piece of a V row: n-tile u, column c of quad-pair p is value
 *     32 p + 16 (c / 4) + 4 u + c % 4.
 * At the end each warp writes its maxima, sums and outputs to its shared memory; the block merges the 8 warps in a
 * fixed order and writes one partial output with its maximum (natural log) and sum. combine_w_kernel merges the
 * splits; with counters, the last block of a (sequence, KV head, row group) to finish merges them itself with the same
 * arithmetic (merge_warps; a single used split writes the output directly), which saves the combine launch.
 * Precision: FP16 Q, K, V and P operands, FP32 accumulation and softmax statistics.
 *
 * Kernel time on one V100 (MiniCPM5 shapes, 32 query and 2 KV heads, one token per sequence; eager profiler, decode
 * + combine): 32K tokens 1 sequence 35.6 + 5.0 us (decode_i8_hd_kernel 39.5 + 6.7), 128K 95.4 + 5.0 (115.0 + 6.7),
 * 4 sequences of 32K 96.6 + 4.1 (109.1 + 5.9), of 128K 338.9 + 4.3 (384.6 in all, CUDA graph).
 */

namespace seventy {
namespace {

constexpr int kWD = 128;
constexpr int kWChunk = 32;
constexpr int kWWarps = 8;
constexpr int kWThreads = kWWarps * 32;
constexpr int kWQLd = kWD + 8;
constexpr int kWPLd = kWChunk + 8;
constexpr int kWBufLd = kWD + 4;
constexpr float kWLog2e = 1.4426950408889634f;
constexpr float kWLn2 = 0.6931471805599453f;

struct HdWarpTile {
  alignas(16) uint8_t k[kWChunk * kWD];
  alignas(16) uint8_t v[kWChunk * kWD];
  alignas(16) half p[16 * kWPLd];
  alignas(16) float kf[kWChunk];
  alignas(16) float vf[kWChunk];
};

struct HdWarpSmem {
  alignas(16) half q[16 * kWQLd];
  HdWarpTile w[kWWarps];
  float wm[kWWarps][16];
  float wl[kWWarps][16];
};

static_assert(sizeof(HdWarpTile) >= 16 * kWBufLd * sizeof(float), "a warp tile holds the warp's output for the merge");

__device__ __forceinline__ void w_mma_rr(float (&c)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float w_exp2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ uint32_t w_i8x2_lo(uint32_t w) {
  const uint32_t x = __byte_perm(w ^ 0x80808080u, 0x64646464u, 0x4140);
  const __half2 h = __hsub2(*reinterpret_cast<const __half2 *>(&x), __float2half2_rn(1152.f));
  return *reinterpret_cast<const uint32_t *>(&h);
}

__device__ __forceinline__ uint32_t w_i8x2_hi(uint32_t w) {
  const uint32_t x = __byte_perm(w ^ 0x80808080u, 0x64646464u, 0x4342);
  const __half2 h = __hsub2(*reinterpret_cast<const __half2 *>(&x), __float2half2_rn(1152.f));
  return *reinterpret_cast<const uint32_t *>(&h);
}

__device__ __forceinline__ void w_ldg_pred(uint4 &r, const void *p, bool pred) {
  asm volatile("{\n\t.reg .pred q;\n\tsetp.ne.b32 q, %5, 0;\n\t@q ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];\n\t}"
               : "+r"(r.x), "+r"(r.y), "+r"(r.z), "+r"(r.w)
               : "l"(p), "r"(static_cast<int>(pred)));
}

__device__ __forceinline__ void w_ldg_f32_pred(float &r, const void *p, bool pred) {
  asm volatile("{\n\t.reg .pred q;\n\tsetp.ne.b32 q, %2, 0;\n\t@q ld.global.cg.f32 %0, [%1];\n\t}"
               : "+f"(r)
               : "l"(p), "r"(static_cast<int>(pred)));
}

__device__ __forceinline__ void w_ldg_f2_pred(float2 &r, const void *p, bool pred) {
  asm volatile("{\n\t.reg .pred q;\n\tsetp.ne.b32 q, %3, 0;\n\t@q ld.global.cg.v2.f32 {%0, %1}, [%2];\n\t}"
               : "+f"(r.x), "+f"(r.y)
               : "l"(p), "r"(static_cast<int>(pred)));
}

__device__ __forceinline__ int w_kswz(int key) { return (key & 3) | (((key >> 3) & 1) << 2); }

__device__ __forceinline__ int w_vswz(int key) { return (key & 1) | ((key & 2) << 1); }

__device__ __forceinline__ uint32_t w_word(const uint4 &v, int i) {
  return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

/*
 * One round of combine_w_kernel for a lane: 8 splits (maximum and sum ml, 4 output values x) into the running maximum
 * m, sum l and outputs acc; a split without keys (maximum -FLT_MAX) adds nothing.
 */
__device__ __forceinline__ void combine_round(float &m, float &l, float4 &acc, const float2 (&ml)[8],
                                              const float4 (&x)[8]) {
  float mr = m;
#pragma unroll
  for (int i = 0; i < 8; ++i) mr = fmaxf(mr, ml[i].x);
  const float keep = m == -FLT_MAX ? 0.f : expf(m - mr);
  acc.x *= keep;
  acc.y *= keep;
  acc.z *= keep;
  acc.w *= keep;
  l *= keep;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float w = ml[i].x == -FLT_MAX ? 0.f : expf(ml[i].x - mr);
    acc.x += w == 0.f ? 0.f : w * x[i].x;
    acc.y += w == 0.f ? 0.f : w * x[i].y;
    acc.z += w == 0.f ? 0.f : w * x[i].z;
    acc.w += w == 0.f ? 0.f : w * x[i].w;
    l += w * ml[i].y;
  }
  m = mr;
}

/*
 * Value d of query row qr (token * hq + head) of the output from the merged quotient: rounded to FP16, then times
 * sigmoid(gate) when gated (gate at qkv[token * ld + head * 256 + 128 + d]).
 */
__device__ __forceinline__ void out_value(half *out, const half *qkv, int ld, int hq, int gated, int qr, int d,
                                          float quot) {
  const float a = __half2float(__float2half_rn(quot));
  const int64_t oi = static_cast<int64_t>(qr) * kWD + d;
  if (!gated) {
    out[oi] = __float2half_rn(a);
    return;
  }
  const int t = qr / hq, head = qr - t * hq;
  const float g = __half2float(qkv[static_cast<int64_t>(t) * ld + head * 2 * kWD + kWD + d]);
  out[oi] = __float2half_rn(a / (1.0f + expf(-g)));
}

/* Scratch of combine_task. */
struct CombineSmem {
  float4 wacc[4][kWD / 4];
  float wm[4], wl[4];
};

/*
 * The merge of the splits of (token t, query head) by 128 threads (c = 0..127, the caller's barriers in step): every
 * split below `splits` has a maximum and a sum (unused splits: -FLT_MAX and 0), so all loads issue at once: warp
 * c / 32 takes splits 8 w .. 8 w + 7, then 32 more, ...; each lane holds 4 output values. The warps merge their
 * maxima, sums and outputs through shared memory in a fixed order, then the result is divided by the sum, rounded to
 * FP16 and multiplied by sigmoid(gate) when gated. Inactive threads only take part in the barrier.
 */
__device__ __forceinline__ void combine_task(CombineSmem &cs, half *out, const float *partial_o,
                                             const float *partial_ml, const half *qkv, int ld, int hq, int splits,
                                             int gated, int t, int head, int c, bool active) {
  constexpr int kPer = 8;
  const int warp = c >> 5, lane = c & 31;
  if (active) {
    const int64_t base = (static_cast<int64_t>(t) * hq + head) * splits;
    const float4 *po = reinterpret_cast<const float4 *>(partial_o) + base * (kWD / 4) + lane;
    const float2 *pml = reinterpret_cast<const float2 *>(partial_ml) + base;
    float m = -FLT_MAX, l = 0.f;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 1
    for (int s0 = warp * kPer; s0 < splits; s0 += 4 * kPer) {
      float2 ml[kPer];
      float4 x[kPer];
#pragma unroll
      for (int i = 0; i < kPer; ++i) {
        const bool ok = s0 + i < splits;
        ml[i] = ok ? __ldcg(pml + s0 + i) : make_float2(-FLT_MAX, 0.f);
        x[i] = ok ? __ldcg(po + static_cast<int64_t>(s0 + i) * (kWD / 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
      }
      combine_round(m, l, acc, ml, x);
    }
    cs.wacc[warp][lane] = acc;
    if (lane == 0) {
      cs.wm[warp] = m;
      cs.wl[warp] = l;
    }
  }
  __syncthreads();
  if (active) {
    const float mx = fmaxf(fmaxf(cs.wm[0], cs.wm[1]), fmaxf(cs.wm[2], cs.wm[3]));
    float o = 0.f, sum = 0.f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const float f = cs.wm[w] == -FLT_MAX ? 0.f : expf(cs.wm[w] - mx);
      o += f * reinterpret_cast<const float *>(cs.wacc[w])[c];
      sum += f * cs.wl[w];
    }
    out_value(out, qkv, ld, hq, gated, t * hq + head, c, o / sum);
  }
  __syncthreads();
}

/*
 * combine_task's merge, one warp per task: task i (first, first + step, ... below tasks) merges the splits of query
 * row q_row(i) (token * hq + head): the first `count` of its `stride` entries, the same rounds and arithmetic as
 * combine_task (splits from `count` on hold no keys: leaving them out gives the same bits). The warp issues the loads
 * of all 4 virtual warps at once, keeps their states in its shared memory c and writes the row's 128 outputs.
 */
template <class QRow>
__device__ __forceinline__ void merge_warps(half *out, const float *partial_o, const float *partial_ml,
                                            const half *qkv, int ld, int hq, int count, int stride, int gated,
                                            int first, int tasks, int step, QRow q_row, CombineSmem &c) {
  constexpr int kPer = 8;
  const int lane = threadIdx.x & 31;
#pragma unroll 1
  for (int i = first; i < tasks; i += step) {
    const int qr = q_row(i);
    const int64_t base = static_cast<int64_t>(qr) * stride;
    const float4 *po = reinterpret_cast<const float4 *>(partial_o) + base * (kWD / 4) + lane;
    const float2 *pml = reinterpret_cast<const float2 *>(partial_ml) + base;
    float2 ml[4][kPer];
    float4 x[4][kPer];
#pragma unroll
    for (int vw = 0; vw < 4; ++vw)
#pragma unroll
      for (int k = 0; k < kPer; ++k) {
        const int sp = vw * kPer + k;
        ml[vw][k] = make_float2(-FLT_MAX, 0.f);
        x[vw][k] = make_float4(0.f, 0.f, 0.f, 0.f);
        w_ldg_f2_pred(ml[vw][k], pml + sp, sp < count);
        w_ldg_pred(reinterpret_cast<uint4 &>(x[vw][k]), po + static_cast<int64_t>(sp) * (kWD / 4), sp < count);
      }
#pragma unroll
    for (int vw = 0; vw < 4; ++vw) {
      float m = -FLT_MAX, l = 0.f;
      float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
      if (vw * kPer < count) combine_round(m, l, acc, ml[vw], x[vw]);
#pragma unroll 1
      for (int s0 = vw * kPer + 4 * kPer; s0 < count; s0 += 4 * kPer) {
        float2 mr[kPer];
        float4 xr[kPer];
#pragma unroll
        for (int k = 0; k < kPer; ++k) {
          mr[k] = make_float2(-FLT_MAX, 0.f);
          xr[k] = make_float4(0.f, 0.f, 0.f, 0.f);
          w_ldg_f2_pred(mr[k], pml + s0 + k, s0 + k < count);
          w_ldg_pred(reinterpret_cast<uint4 &>(xr[k]), po + static_cast<int64_t>(s0 + k) * (kWD / 4), s0 + k < count);
        }
        combine_round(m, l, acc, mr, xr);
      }
      c.wacc[vw][lane] = acc;
      if (lane == 0) {
        c.wm[vw] = m;
        c.wl[vw] = l;
      }
    }
    __syncwarp();
    const float mx = fmaxf(fmaxf(c.wm[0], c.wm[1]), fmaxf(c.wm[2], c.wm[3]));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int d = lane + 32 * j;
      float o = 0.f, sum = 0.f;
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const float f = c.wm[w] == -FLT_MAX ? 0.f : expf(c.wm[w] - mx);
        o += f * reinterpret_cast<const float *>(c.wacc[w])[d];
        sum += f * c.wl[w];
      }
      out_value(out, qkv, ld, hq, gated, qr, d, o / sum);
    }
    __syncwarp();
  }
}

template <int MT, bool FUSED>
__global__ void __launch_bounds__(kWThreads, 1) decode_i8w_hd_kernel(
    float *partial_o, float *partial_ml, const half *q, const int8_t *k_cache, const int8_t *v_cache,
    const float *k_scale, const float *v_scale, const int *block_tables, int table_width, const int *query_start,
    const int *context_lens, int block_shift, int hq, int hkv, int group, int group_magic, int max_splits,
    float scale, int row_groups, half *out, const half *qkv, int ld, int gated, int *counters, int split_cap,
    int long_from) {
  extern __shared__ __align__(16) unsigned char w_smem[];
  HdWarpSmem &s = *reinterpret_cast<HdWarpSmem *>(w_smem);
  const int split = blockIdx.x / row_groups, rg = blockIdx.x % row_groups, b = blockIdx.y, kh = blockIdx.z;
  const int r0 = rg * 8 * MT;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int quad = (lane >> 2) & 3, idx = (lane & 3) + ((lane >> 4) << 2);
  const int t0 = query_start[b];
  const int tokens = query_start[b + 1] - t0;
  const int ctx = context_lens[b];
  if (ctx >= long_from) {
    merge_warps(out, partial_o, partial_ml, qkv, ld, hq, max_splits, max_splits, gated, blockIdx.x * kWWarps + warp,
                tokens * group, gridDim.x * kWWarps,
                [&](int i) { return (t0 + i / group) * hq + kh * group + i % group; },
                reinterpret_cast<CombineSmem *>(w_smem)[warp]);
    return;
  }
  const int rows = min(8 * MT, group * tokens - r0);
  if (tokens <= 0 || rows <= 0 || split >= split_cap) return;
  auto token_of = [&](int r) { return ((r0 + r) * group_magic) >> 16; };
  const int total = ctx + token_of(rows - 1) + 1;
  const int used = max(1, min(split_cap, (total + kHdWarpSplitKeys - 1) / kHdWarpSplitKeys));
  auto q_row = [&](int r) {
    const int tok = token_of(r);
    return (t0 + tok) * hq + kh * group + r0 + r - tok * group;
  };
  if (split >= used) {
    if (!FUSED && tid < rows) {
      const int64_t i = static_cast<int64_t>(q_row(tid)) * max_splits + split;
      partial_ml[i * 2] = -FLT_MAX;
      partial_ml[i * 2 + 1] = 0.0f;
    }
    return;
  }
  const int chunks = (total + kWChunk - 1) / kWChunk;
  const int base = chunks / used, extra = chunks - base * used;
  const int c_begin = split * base + min(split, extra);
  const int c_count = base + (split < extra ? 1 : 0);
  const int my_count = c_count > warp ? (c_count - warp + kWWarps - 1) / kWWarps : 0;
  auto chunk_of = [&](int k) { return c_begin + warp + k * kWWarps; };

  const int *table = block_tables + static_cast<int64_t>(b) * table_width;
  const int last_block = (total - 1) >> block_shift;
  const int bmask = (1 << block_shift) - 1;
  auto table_load = [&](int c) {
    const int pos = c * kWChunk + lane;
    return __ldg(table + min(pos >> block_shift, last_block));
  };
  uint4 kraw[8], vraw[8];
  float ksr = 0.f, vsr = 0.f;
  const int kload_group = lane >> 3, kload_piece = lane & 7;
  int blk_next = my_count > 0 ? table_load(chunk_of(0)) : 0;

  HdWarpTile &wt = s.w[warp];
  float o[MT][4][8];
#pragma unroll
  for (int t = 0; t < MT; ++t)
#pragma unroll
    for (int u = 0; u < 4; ++u)
#pragma unroll
      for (int j = 0; j < 8; ++j) o[t][u][j] = 0.f;
  float run_max[MT][2], run_sum[MT][2];
  int len[MT][2];
#pragma unroll
  for (int t = 0; t < MT; ++t)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int r = (idx & 1) + 2 * h + 4 * (idx >> 2) + 8 * t;
      len[t][h] = r < rows ? ctx + token_of(r) + 1 : 0;
      run_max[t][h] = -INFINITY;
      run_sum[t][h] = 0.f;
    }
  const float kfac = scale * kWLog2e;
  const int my_key = 8 * quad + idx;
  const uint8_t *krow = wt.k + my_key * kWD;
  const int ksw = w_kswz(my_key);
  const uint8_t *vrow = wt.v + (lane & 3) * kWD;
  const int vpiece = 2 * quad + (lane >> 4);
  const int vsw = w_vswz(lane & 3);
  const int kb = 8 * quad + 2 * ((idx >> 1) & 1);

  const int8_t *kp = k_cache, *vp = v_cache;
  int left = 0, vec = 0;
  bool scale_ok = false;
  auto prep_chunk = [&](int k) {
    const bool live = k < my_count;
    const int cn = live ? chunk_of(k) : c_begin;
    const int pos = cn * kWChunk + lane;
    vec = ((blk_next << block_shift) + (pos & bmask)) * hkv + kh;
    const int vec8 = __shfl_sync(0xffffffffu, vec, 8 * kload_group);
    kp = k_cache + static_cast<int64_t>(vec8) * kWD + kload_piece * 16;
    vp = v_cache + static_cast<int64_t>(vec8) * kWD + kload_piece * 16;
    left = live ? total - (cn * kWChunk + 8 * kload_group) : 0;
    scale_ok = live && pos < total;
    blk_next = k + 1 < my_count ? table_load(chunk_of(k + 1)) : blk_next;
  };
  auto load_k = [&]() {
#pragma unroll
    for (int i = 0; i < 8; ++i) w_ldg_pred(kraw[i], kp + i * hkv * kWD, i < left);
    ksr = 0.f;
    vsr = 0.f;
    w_ldg_f32_pred(ksr, k_scale + vec, scale_ok);
    w_ldg_f32_pred(vsr, v_scale + vec, scale_ok);
  };
  auto load_v = [&]() {
#pragma unroll
    for (int i = 0; i < 8; ++i) w_ldg_pred(vraw[i], vp + i * hkv * kWD, i < left);
  };
  auto load_chunk = [&](int k) {
    prep_chunk(k);
    load_k();
    load_v();
  };

  static_assert(16 * (kWD / 8) == kWThreads, "one 16-byte piece of Q per thread");
  const int q_r = tid / (kWD / 8), q_c = tid % (kWD / 8);
  uint4 q_val = make_uint4(0, 0, 0, 0);
  if (q_r < rows) q_val = __ldg(reinterpret_cast<const uint4 *>(q + static_cast<int64_t>(q_row(q_r)) * kWD) + q_c);
  load_chunk(0);
  if (q_r < 8 * MT) *reinterpret_cast<uint4 *>(s.q + q_r * kWQLd + q_c * 8) = q_val;
  __syncthreads();

#pragma unroll 1
  for (int k = 0; k < my_count; ++k) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int key = 8 * kload_group + i;
      *reinterpret_cast<uint4 *>(wt.k + key * kWD + ((kload_piece ^ w_kswz(key)) << 4)) = kraw[i];
      *reinterpret_cast<uint4 *>(wt.v + key * kWD + ((kload_piece ^ w_vswz(key)) << 4)) = vraw[i];
    }
    wt.kf[lane] = ksr * kfac;
    wt.vf[lane] = vsr * 256.f;
    __syncwarp();
    prep_chunk(k + 1);
    load_k();
    const int c = chunk_of(k);

    float sc[MT][8];
#pragma unroll
    for (int t = 0; t < MT; ++t)
#pragma unroll
      for (int j = 0; j < 8; ++j) sc[t][j] = 0.f;
#pragma unroll 2
    for (int c16 = 0; c16 < kWD / 16; ++c16) {
      const uint4 kw = *reinterpret_cast<const uint4 *>(krow + ((c16 ^ ksw) << 4));
      uint4 qa[MT][2];
#pragma unroll
      for (int t = 0; t < MT; ++t) {
        const half *qr = s.q + (8 * t + idx) * kWQLd + 16 * c16;
        qa[t][0] = *reinterpret_cast<const uint4 *>(qr);
        qa[t][1] = *reinterpret_cast<const uint4 *>(qr + 8);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t w = w_word(kw, i);
        const uint32_t b0 = w_i8x2_lo(w), b1 = w_i8x2_hi(w);
#pragma unroll
        for (int t = 0; t < MT; ++t) {
          const uint4 &a = qa[t][i >> 1];
          if (i & 1)
            mma_m8n8k4(sc[t], a.z, a.w, b0, b1);
          else
            mma_m8n8k4(sc[t], a.x, a.y, b0, b1);
        }
      }
    }

    load_v();
    const float2 kf01 = *reinterpret_cast<const float2 *>(wt.kf + kb);
    const float2 kf45 = *reinterpret_cast<const float2 *>(wt.kf + kb + 4);
    const float2 vf01 = *reinterpret_cast<const float2 *>(wt.vf + kb);
    const float2 vf45 = *reinterpret_cast<const float2 *>(wt.vf + kb + 4);
    const float kfj[4] = {kf01.x, kf01.y, kf45.x, kf45.y};
    const float vfj[4] = {vf01.x, vf01.y, vf45.x, vf45.y};
    const int pos0 = c * kWChunk + kb;
    float alpha[MT][2];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float x[4];
        float mx = -INFINITY;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int j = 2 * h + (e & 1) + 4 * (e >> 1);
          const int pos = pos0 + (e & 1) + 4 * (e >> 1);
          x[e] = pos < len[t][h] ? sc[t][j] * kfj[e] : -INFINITY;
          mx = fmaxf(mx, x[e]);
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
        const float nm = fmaxf(run_max[t][h], mx);
        alpha[t][h] = run_max[t][h] == -INFINITY ? 0.f : w_exp2(run_max[t][h] - nm);
        run_max[t][h] = nm;
        const float sub = nm == -INFINITY ? 0.f : nm;
        float p[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) p[e] = w_exp2(x[e] - sub);
        run_sum[t][h] = run_sum[t][h] * alpha[t][h] + ((p[0] + p[1]) + (p[2] + p[3]));
        const int row = (idx & 1) + 2 * h + 4 * (idx >> 2) + 8 * t;
        *reinterpret_cast<__half2 *>(wt.p + row * kWPLd + kb) = __floats2half2_rn(p[0] * vfj[0], p[1] * vfj[1]);
        *reinterpret_cast<__half2 *>(wt.p + row * kWPLd + kb + 4) =
            __floats2half2_rn(p[2] * vfj[2], p[3] * vfj[3]);
      }
    }
    bool rescale = false;
#pragma unroll
    for (int t = 0; t < MT; ++t) rescale |= alpha[t][0] != 1.f || alpha[t][1] != 1.f;
    if (__any_sync(0xffffffffu, rescale)) {
#pragma unroll
      for (int t = 0; t < MT; ++t)
#pragma unroll
        for (int u = 0; u < 4; ++u)
#pragma unroll
          for (int j = 0; j < 8; ++j) o[t][u][j] *= alpha[t][(j >> 1) & 1];
    }
    __syncwarp();

#pragma unroll 2
    for (int st = 0; st < kWChunk / 4; ++st) {
      const uint4 vw = *reinterpret_cast<const uint4 *>(vrow + st * 4 * kWD + ((vpiece ^ vsw) << 4));
      uint2 pa[MT];
#pragma unroll
      for (int t = 0; t < MT; ++t) pa[t] = *reinterpret_cast<const uint2 *>(wt.p + (8 * t + idx) * kWPLd + 4 * st);
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const uint32_t w = w_word(vw, u);
        const uint32_t b0 = w_i8x2_lo(w), b1 = w_i8x2_hi(w);
#pragma unroll
        for (int t = 0; t < MT; ++t) w_mma_rr(o[t][u], pa[t].x, pa[t].y, b0, b1);
      }
    }
    __syncwarp();
  }

  float *buf = reinterpret_cast<float *>(&wt);
#pragma unroll
  for (int t = 0; t < MT; ++t)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float l = run_sum[t][h];
      l += __shfl_xor_sync(0xffffffffu, l, 2);
      l += __shfl_xor_sync(0xffffffffu, l, 4);
      l += __shfl_xor_sync(0xffffffffu, l, 8);
      const int row = (idx & 1) + 2 * h + 4 * (idx >> 2) + 8 * t;
      if ((lane & 0xE) == 0) {
        s.wm[warp][row] = run_max[t][h];
        s.wl[warp][row] = l;
      }
#pragma unroll
      for (int u = 0; u < 4; ++u)
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
          const int j = 2 * h + 4 * jj;
          const int col = 32 * quad + 16 * jj + 4 * u + 2 * ((idx >> 1) & 1);
          *reinterpret_cast<float2 *>(buf + row * kWBufLd + col) = make_float2(o[t][u][j], o[t][u][j + 1]);
        }
    }
  __syncthreads();
  constexpr float kInv256 = 1.f / 256.f;
#pragma unroll 1
  for (int e = tid; e < rows * (kWD / 4); e += kWThreads) {
    const int row = e / (kWD / 4), c4 = e % (kWD / 4);
    float m = s.wm[0][row];
#pragma unroll
    for (int w = 1; w < kWWarps; ++w) m = fmaxf(m, s.wm[w][row]);
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    float l = 0.f;
#pragma unroll
    for (int w = 0; w < kWWarps; ++w) {
      const float mw = s.wm[w][row];
      const float f = mw == -INFINITY ? 0.f : w_exp2(mw - m) * kInv256;
      const float4 x = *reinterpret_cast<const float4 *>(reinterpret_cast<const float *>(&s.w[w]) +
                                                         row * kWBufLd + 4 * c4);
      acc.x += f * x.x;
      acc.y += f * x.y;
      acc.z += f * x.z;
      acc.w += f * x.w;
      l += f * s.wl[w][row];
    }
    if (FUSED && used == 1) {
      const float sum = l * 256.f;
      const float av[4] = {acc.x, acc.y, acc.z, acc.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) out_value(out, qkv, ld, hq, gated, q_row(row), 4 * c4 + j, av[j] / sum);
      continue;
    }
    const int64_t i = static_cast<int64_t>(q_row(row)) * max_splits + split;
    *reinterpret_cast<float4 *>(partial_o + i * kWD + 4 * c4) = acc;
    if (c4 == 0) {
      partial_ml[i * 2] = l > 0.f ? m * kWLn2 : -FLT_MAX;
      partial_ml[i * 2 + 1] = l * 256.f;
    }
  }
  if (!FUSED || used == 1) return;
  __shared__ int last;
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    int *counter = counters + (static_cast<int64_t>(b) * gridDim.z + kh) * row_groups + rg;
    const int ticket = atomicAdd(counter, 1);
    last = ticket == used - 1;
    if (last) *counter = 0;
  }
  __syncthreads();
  if (!last) return;
  __threadfence();
  merge_warps(out, partial_o, partial_ml, qkv, ld, hq, used, max_splits, gated, warp, rows, kWWarps, q_row,
              reinterpret_cast<CombineSmem *>(w_smem)[warp]);
}

/*
 * combine_w_kernel: one block of 4 warps per (token, query head) merges the splits of decode_i8w_hd or verify_i8_hd
 * (combine_task).
 */
__global__ void __launch_bounds__(128) combine_w_kernel(half *out, const float *partial_o, const float *partial_ml,
                                                        const half *qkv, int ld, int hq, int splits, int gated) {
  __shared__ CombineSmem cs;
  combine_task(cs, out, partial_o, partial_ml, qkv, ld, hq, splits, gated, blockIdx.x, blockIdx.y, threadIdx.x, true);
}

template <int MT, bool FUSED>
int decode_i8w_rows(float *po, float *pml, const half *q, const int8_t *k, const int8_t *v, const float *ks,
                    const float *vs, const int *block_tables, int table_width, const int *query_start,
                    const int *context_lens, int num_seqs, int rows, int block_shift, int hq, int hkv, int splits,
                    int split_cap, int long_from, float scale, half *out, const half *qkv, int ld, int gated,
                    int *counters, cudaStream_t stream) {
  constexpr int smem = static_cast<int>(sizeof(HdWarpSmem));
  static_assert(kWWarps * sizeof(CombineSmem) <= sizeof(HdWarpSmem), "the combine scratch fits");
  auto kern = decode_i8w_hd_kernel<MT, FUSED>;
  static const cudaError_t attr = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  if (attr != cudaSuccess) return static_cast<int>(attr);
  const int group = hq / hkv;
  const int magic = (65536 + group - 1) / group;
  const int row_groups = (rows + 8 * MT - 1) / (8 * MT);
  int blocks = split_cap * row_groups;
  if (long_from < INT_MAX) blocks = max(blocks, (rows + kWWarps - 1) / kWWarps);
  kern<<<dim3(blocks, num_seqs, hkv), kWThreads, smem, stream>>>(
      po, pml, q, k, v, ks, vs, block_tables, table_width, query_start, context_lens, block_shift, hq, hkv, group,
      magic, splits, scale, row_groups, out, qkv, ld, gated, counters, split_cap, long_from);
  return SEVENTY_OK;
}

}  // namespace

int decode_i8w_hd_launch(float *partial_o, float *partial_ml, const half *q, const int8_t *k_cache,
                         const int8_t *v_cache, const float *k_scale, const float *v_scale, const int *block_tables,
                         int table_width, const int *query_start, const int *context_lens, int num_seqs, int rows,
                         int block_shift, int hq, int hkv, int splits, int split_cap, int long_from, float scale,
                         half *out, const half *qkv, int ld, int gated, int *counters, cudaStream_t stream) {
  if (split_cap < 1 || split_cap > splits ||
      (counters == nullptr && (rows > kHdWarpMaxRows || long_from < INT_MAX || split_cap != splits)))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (counters != nullptr) {
    if (rows <= 8)
      return decode_i8w_rows<1, true>(partial_o, partial_ml, q, k_cache, v_cache, k_scale, v_scale, block_tables,
                                      table_width, query_start, context_lens, num_seqs, rows, block_shift, hq, hkv,
                                      splits, split_cap, long_from, scale, out, qkv, ld, gated, counters, stream);
    return decode_i8w_rows<2, true>(partial_o, partial_ml, q, k_cache, v_cache, k_scale, v_scale, block_tables,
                                    table_width, query_start, context_lens, num_seqs, rows, block_shift, hq, hkv,
                                    splits, split_cap, long_from, scale, out, qkv, ld, gated, counters, stream);
  }
  if (rows <= 8)
    return decode_i8w_rows<1, false>(partial_o, partial_ml, q, k_cache, v_cache, k_scale, v_scale, block_tables,
                                     table_width, query_start, context_lens, num_seqs, rows, block_shift, hq, hkv,
                                     splits, split_cap, long_from, scale, out, qkv, ld, gated, nullptr, stream);
  return decode_i8w_rows<2, false>(partial_o, partial_ml, q, k_cache, v_cache, k_scale, v_scale, block_tables,
                                   table_width, query_start, context_lens, num_seqs, rows, block_shift, hq, hkv,
                                   splits, split_cap, long_from, scale, out, qkv, ld, gated, nullptr, stream);
}


int combine_w_launch(half *out, const float *partial_o, const float *partial_ml, const half *qkv, int ld, int tokens,
                     int hq, int splits, int gated, cudaStream_t stream) {
  combine_w_kernel<<<dim3(tokens, hq), 128, 0, stream>>>(out, partial_o, partial_ml, qkv, ld, hq, splits, gated);
  return SEVENTY_OK;
}

}
