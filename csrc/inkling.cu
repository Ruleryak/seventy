#include <cfloat>
#include <cstdlib>
#include <cstring>

#include "common.cuh"

/*
 * The attention of Inkling 2 (head size 128, no RoPE): see docs/DESIGN.md (Inkling 2 models) and
 * seventy/ops/inkling_reference.py for the math.
 *
 * inkling_prep_kernel: one launch per layer step. KV blocks (one per sequence and KV head, or one per token and KV
 * head): 256 threads, the first 128 on the key channels of the head and the other 128 on the value channels. Each
 * runs the short convolution over time (static taps [C, 4], lag j in column j, or static plus the per-token dynamic
 * taps of the head), adds the input and divides by sqrt(5) or 3, then clips the key head to its L2 limit or
 * normalizes the value head (RMS, no weight), and stores both as INT8 with one FP32 scale (max |x| / 127) at the
 * token's cache row, or as FP16 when the caches have no scales. The convolution history is the state slot of the sequence (FP16 [C, 3], oldest first; zero for
 * a sequence without context). A block of one sequence walks its rows in order and, with commit, writes the new
 * state; blocks of one token never write the state (seventy_inkling_conv_commit does that after the step). Query
 * blocks (one per token): one warp per query head scales, clips and multiplies by tau the query (FP16 out) and the
 * relative state (FP32 out).
 *
 * The attention (seventy_inkling_attention): causal attention over the INT8 or FP16 KV cache (FP16 when the call
 * gives no scales; the K and V tiles of a warp then share one buffer) with the relative bias, the
 * window, the attention sink and the output gate, on mma.m8n8k4 (Volta tensor cores, FP16 operands, FP32
 * accumulation). Up to 16 rows per (sequence, KV head) (rows r = token * group + head) run on inkling_mma_kernel, up
 * to 64 on inkling_group_kernel (see their comments). Both split each sequence's keys into 32-key chunks and up to
 * `splits` ranges; warps stream chunks without block barriers, and the last block of a sequence to finish merges the
 * splits (counters), so one launch serves decode, verify and prefill groups at any context length. Keys are exact
 * FP16 integers in the score products; the K scale multiplies each score column in FP32 and the V scale times 256
 * each P column. Key sources: the paged cache (block tables), a ring of ring_rows rows per state slot (row of
 * position p: p % ring_rows), or that ring for the positions before a prefill chunk and the chunk's own rows (cache
 * format, [T, Hkv, 128]) after it. The relative bias of a score is rel[row] . proj_t[d] for the distance d = row
 * position - key position below extent: one more product per chunk and token (A: the relative states of the token's
 * rows, B: the proj_t rows of the chunk's distances, as FP16) into a bias accumulator of the score layout.
 *
 * inkling_short_conv_kernel: the static short convolution of the hidden-size convolutions with the residual and the
 * divisor, optionally plus an addend, FP16 or FP32 out. inkling_conv_commit_kernel: the state of each sequence after
 * its first commit_lens rows (or all rows) of a step, for a list of (state, input) pairs.
 */

namespace seventy {
namespace {

constexpr int kD = 128;
constexpr int kRel = 16;
constexpr int kTaps = 4;
constexpr int kHist = kTaps - 1;
constexpr int kModePaged = 0;
constexpr int kModeRing = 1;
constexpr int kModeChunk = 2;
constexpr int kKStride16 = 2 * kD + 16;
constexpr int kVRow16 = 2 * kD;

struct AttnParams {
  half *out;
  float *partial_o;
  float *partial_ml;
  const half *q;
  const int8_t *k_cache;
  const int8_t *v_cache;
  const float *k_scale;
  const float *v_scale;
  const int8_t *k_chunk;
  const int8_t *v_chunk;
  const float *k_chunk_scale;
  const float *v_chunk_scale;
  const float *rel;
  const float *proj_t;
  int extent;
  const half *sink;
  int sink_ld;
  const half *gate;
  int gate_ld;
  const int *block_tables;
  int table_width;
  const int *table_rows;
  int block_shift;
  const int *ring_slots;
  int ring_rows;
  const int *chunk_start;
  const int *chunk_row;
  const int *query_start;
  const int *context_lens;
  int hq;
  int hkv;
  int window;
  int splits;
  int min_split_keys;
  float qk_scale;
  int *counters;
  int heads_per_block;
  int canon;
};

/*
 * Stores 16 bytes x (bytes 16 piece .. 16 piece + 15 of FP16 value row `row`) in a tile of FP16 value rows (2 * kD
 * bytes each), where byte b of row r is at r * 2 kD + (b ^ 8 (r & 1) ^ 64 ((r >> 1) & 1)): rows with bit 0 set swap
 * the 8-byte halves of each 16 bytes, rows with bit 1 set the 64-byte halves of each 128 bytes. The 8-byte B-fragment
 * loads of O += P V (4 rows, 4 dims of 4 quad pairs per half warp) then hit 32 different banks.
 */
__device__ __forceinline__ void store_v16(uint8_t *tile, int row, int piece, uint4 x) {
  if (row & 1) x = make_uint4(x.z, x.w, x.x, x.y);
  *reinterpret_cast<uint4 *>(tile + row * kVRow16 + ((16 * piece) ^ (64 * ((row >> 1) & 1)))) = x;
}

__device__ __forceinline__ uint32_t i8x2_lo(uint32_t w) {
  const uint32_t x = __byte_perm(w ^ 0x80808080u, 0x64646464u, 0x4140);
  const __half2 h = __hsub2(*reinterpret_cast<const __half2 *>(&x), __float2half2_rn(1152.f));
  return *reinterpret_cast<const uint32_t *>(&h);
}

__device__ __forceinline__ uint32_t i8x2_hi(uint32_t w) {
  const uint32_t x = __byte_perm(w ^ 0x80808080u, 0x64646464u, 0x4342);
  const __half2 h = __hsub2(*reinterpret_cast<const __half2 *>(&x), __float2half2_rn(1152.f));
  return *reinterpret_cast<const uint32_t *>(&h);
}

__device__ __forceinline__ void ldg_cg_pred(uint4 &r, const void *ptr, bool pred) {
  asm volatile("{\n\t.reg .pred q;\n\tsetp.ne.b32 q, %5, 0;\n\t@q ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];\n\t}"
               : "+r"(r.x), "+r"(r.y), "+r"(r.z), "+r"(r.w)
               : "l"(ptr), "r"(static_cast<int>(pred)));
}

__device__ __forceinline__ void ldg_f32_pred(float &r, const void *ptr, bool pred) {
  asm volatile("{\n\t.reg .pred q;\n\tsetp.ne.b32 q, %2, 0;\n\t@q ld.global.cg.f32 %0, [%1];\n\t}"
               : "+f"(r)
               : "l"(ptr), "r"(static_cast<int>(pred)));
}

__device__ __forceinline__ int sequence_of(const int *query_start, int num_seqs, int t) {
  int lo = 0, hi = num_seqs - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) / 2;
    if (query_start[mid] <= t) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

/*
 * The cache row of the key at position pos = chunk_pos + key (key < 32, chunk_pos a multiple of 32). ring_base:
 * chunk_pos % ring_rows (ring_rows >= 32), so the ring row needs no division per key.
 */
__device__ __forceinline__ int64_t key_row(const AttnParams &prm, int mode, int pos, int key, int blk, int ring_slot,
                                           int ring_base, int cstart, int crow, bool &from_chunk) {
  from_chunk = false;
  if (mode == kModePaged) return (static_cast<int64_t>(blk) << prm.block_shift) + (pos & ((1 << prm.block_shift) - 1));
  if (mode == kModeChunk && pos >= cstart) {
    from_chunk = true;
    return static_cast<int64_t>(crow) + (pos - cstart);
  }
  int row = ring_base + key;
  if (row >= prm.ring_rows) row -= prm.ring_rows;
  return static_cast<int64_t>(ring_slot) * prm.ring_rows + row;
}

/*
 * The output rows of the KV heads kh0 .. kh0 + heads - 1 of a sequence from the partial outputs of its used splits
 * (all written and visible), with the sink and the gate. One warp per row reads the maxima and sums of the row's
 * splits once (up to 4 per lane), computes the row maximum and the weight of each split (into scratch: heads * rows *
 * (used + 1) floats of shared memory), then every thread adds the splits of some output values. The loads of 8
 * splits of two output values issue together; each output value keeps its order of additions (4 running sums over
 * the splits in groups of 4, the rest on the first). Every thread of the block takes part.
 */
__device__ void merge_splits(const AttnParams &prm, int kh0, int heads, int t0, int rows, int group, int used,
                             float *scratch) {
  const int nr = heads * rows;
  float *wts = scratch;
  float *inv = scratch + nr * used;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
  for (int r = warp; r < nr; r += warps) {
    const int rr = r % rows;
    const int t = t0 + rr / group, h = (kh0 + r / rows) * group + rr % group;
    const int64_t base = (static_cast<int64_t>(t) * prm.hq + h) * prm.splits;
    const float2 *pml = reinterpret_cast<const float2 *>(prm.partial_ml) + base;
    float2 ml[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int sp = lane + 32 * i;
      ml[i] = sp < used ? __ldcg(pml + sp) : make_float2(-FLT_MAX, 0.0f);
    }
    float m = -FLT_MAX;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      if (lane + 32 * i < used) m = fmaxf(m, ml[i].x);
#pragma unroll
    for (int x = 16; x > 0; x >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, x));
    float sk = -FLT_MAX;
    if (prm.sink != nullptr) {
      sk = __half2float(prm.sink[static_cast<int64_t>(t) * prm.sink_ld + h]);
      m = fmaxf(m, sk);
    }
    float l = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int sp = lane + 32 * i;
      if (sp < used) {
        const float wgt = ml[i].x == -FLT_MAX ? 0.0f : __expf(ml[i].x - m);
        wts[r * used + sp] = wgt;
        l += ml[i].y * wgt;
      }
    }
    l = warp_sum(l);
    if (lane == 0) {
      if (prm.sink != nullptr) l += __expf(sk - m);
      inv[r] = l > 0.0f ? 1.0f / l : 0.0f;
    }
  }
  __syncthreads();
  const int total = nr * kD;
  const int n4 = used & ~3;
  for (int idx0 = threadIdx.x; idx0 < total; idx0 += 2 * blockDim.x) {
    const float *po[2];
    const float *wr[2];
    float o[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int idx = min(idx0 + k * static_cast<int>(blockDim.x), total - 1);
      const int r = idx / kD, d = idx % kD, rr = r % rows;
      const int t = t0 + rr / group, h = (kh0 + r / rows) * group + rr % group;
      po[k] = prm.partial_o + (static_cast<int64_t>(t) * prm.hq + h) * prm.splits * kD + d;
      wr[k] = wts + r * used;
    }
    int sp = 0;
    for (; sp + 8 <= n4; sp += 8) {
      float x[2][8];
#pragma unroll
      for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int i = 0; i < 8; ++i) x[k][i] = __ldcg(po[k] + (sp + i) * kD);
#pragma unroll
      for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int i = 0; i < 8; ++i) o[k][i & 3] += x[k][i] * wr[k][sp + i];
    }
    for (; sp + 4 <= n4; sp += 4) {
      float x[2][4];
#pragma unroll
      for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int i = 0; i < 4; ++i) x[k][i] = __ldcg(po[k] + (sp + i) * kD);
#pragma unroll
      for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int i = 0; i < 4; ++i) o[k][i] += x[k][i] * wr[k][sp + i];
    }
    for (; sp < used; ++sp) {
#pragma unroll
      for (int k = 0; k < 2; ++k) o[k][0] += __ldcg(po[k] + sp * kD) * wr[k][sp];
    }
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int idx = idx0 + k * static_cast<int>(blockDim.x);
      if (idx >= total) continue;
      const int r = idx / kD, d = idx % kD, rr = r % rows;
      const int t = t0 + rr / group, h = (kh0 + r / rows) * group + rr % group;
      float a = __half2float(__float2half_rn(((o[k][0] + o[k][1]) + (o[k][2] + o[k][3])) * inv[r]));
      if (prm.gate != nullptr)
        a = a / (1.0f + __expf(-__half2float(prm.gate[static_cast<int64_t>(t) * prm.gate_ld + h * kD + d])));
      prm.out[(static_cast<int64_t>(t) * prm.hq + h) * kD + d] = __float2half_rn(a);
    }
  }
}

/*
 * After a block wrote its partial outputs: true in the last of the used splits of (b, kh) to arrive, which then
 * merges them (merge_splits) and has reset the counter for the next launch.
 */
__device__ __forceinline__ bool last_split(const AttnParams &prm, int b, int kh, int used, int *flag) {
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    int *counter = prm.counters + static_cast<int64_t>(b) * prm.hkv + kh;
    const int ticket = atomicAdd(counter, 1);
    *flag = ticket == used - 1;
    if (*flag) *counter = 0;
  }
  __syncthreads();
  if (*flag) __threadfence();
  return *flag;
}

/*
 * Row-invariant mode (canon > 0, seventy_inkling_attention): a row's keys split into aligned ranges of sc 32-key chunks
 * (canon_chunks of the row's own chunk count, at most canon ranges), each range into its even and its odd chunks, which
 * one warp (inkling_mma_kernel<1>) or one warp group (inkling_group_kernel<4>) each fold in chunk order. The two folds
 * of a range merge in the block (as the warps of a head do in the other mode); the ranges merge in merge_canon in the
 * order of their absolute index. A row's bits thus depend on its own position and keys only: not on the other rows of
 * the step, the other sequences or the step's kernel. When the rows of a step have two layouts (their chunk counts
 * cross a step of the ladder), the second half of the blocks (class 1) runs the layout of the first row for the rows
 * that have it, the first half (class 0) that of the last row for the others. The group kernel's blocks of a class
 * take several ranges in turn (canon_group_blocks); each range writes its own partial output, so the merge is the
 * same for any number of blocks.
 */
constexpr int kMKeys = 32;

__device__ __forceinline__ int canon_chunks(int n, int target) {
  const int m = (n + target - 1) / target;
  if (m <= 2) return 2;
  if (m <= 4) return 4;
  if (m <= 8) return 8;
  const int step = max(8, 1 << (29 - __clz(m)));
  return (m + step - 1) / step * step;
}

__device__ __forceinline__ int canon_span(int pos, int window) {
  const int lo = window > 0 ? max(0, pos - window + 1) : 0;
  return (pos + kMKeys) / kMKeys - lo / kMKeys;
}

struct CanonSplit {
  int sc_last, sc_first, s_lo0, s_lo1, used0, used1;
  int cls, block, arrivals;
  bool works, direct;
};

/*
 * The canonical ranges of a sequence's step (ctx keys before it, tokens rows) for this block: class, block within the
 * class (spb ranges per block), the ranges of both classes, and the blocks that write ranges (arrivals).
 */
__device__ __forceinline__ CanonSplit canon_split(const AttnParams &prm, int ctx, int tokens, int spb) {
  CanonSplit cs;
  const int window = prm.window;
  cs.sc_last = canon_chunks(canon_span(ctx + tokens - 1, window), prm.canon);
  cs.sc_first = canon_chunks(canon_span(ctx, window), prm.canon);
  const int kstart = window > 0 ? max(0, ctx - window + 1) : 0;
  const int c_lo = kstart / kMKeys, c_end = (ctx + tokens + kMKeys - 1) / kMKeys;
  cs.s_lo0 = c_lo / cs.sc_last;
  cs.used0 = (c_end + cs.sc_last - 1) / cs.sc_last - cs.s_lo0;
  cs.s_lo1 = c_lo / cs.sc_first;
  cs.used1 = cs.sc_first == cs.sc_last ? 0 : (c_end + cs.sc_first - 1) / cs.sc_first - cs.s_lo1;
  const int half = gridDim.x / 2;
  cs.cls = static_cast<int>(blockIdx.x) >= half ? 1 : 0;
  cs.block = blockIdx.x - cs.cls * half;
  cs.works = cs.block * spb < (cs.cls ? cs.used1 : cs.used0);
  cs.arrivals = (cs.used0 + spb - 1) / spb + (cs.used1 + spb - 1) / spb;
  cs.direct = cs.used1 == 0 && cs.used0 == 1;
  return cs;
}

/* The class of the row at position pos (0: the layout of the step's last row). */
__device__ __forceinline__ int canon_class(const AttnParams &prm, const CanonSplit &cs, int pos) {
  return canon_chunks(canon_span(pos, prm.window), prm.canon) == cs.sc_last ? 0 : 1;
}

/*
 * The gated FP16 output value of a row from its merged range sum: o the weighted sum of the ranges' outputs (times
 * 1 / 256), inv the inverse of the weighted sum of their exponentials plus the sink's.
 */
__device__ __forceinline__ void canon_store(const AttnParams &prm, int t, int h, int d, float o, float inv) {
  float a = __half2float(__float2half_rn(__fmul_rn(o, inv)));
  if (prm.gate != nullptr) {
    const float g = __half2float(prm.gate[static_cast<int64_t>(t) * prm.gate_ld + h * kD + d]);
    a = a / (1.0f + __expf(-g));
  }
  prm.out[(static_cast<int64_t>(t) * prm.hq + h) * kD + d] = __float2half_rn(a);
}

/*
 * The output rows of KV head kh of a sequence (row r: token t0 + r / group, query head kh * group + r % group) from the
 * written ranges of their class: the range maximum and the sink give the weights, the exponential sums add on lane
 * (absolute range index % 32), the outputs on accumulator (absolute range index % 4), each in range order, so that
 * ranges that a row does not reach (zero weight) add exact zeros. scratch: rows * (entries + 1) floats.
 */
__device__ void merge_canon(const AttnParams &prm, const CanonSplit &cs, int kh, int t0, int rows, int group, int ctx,
                            float *scratch) {
  const int entries = prm.splits / 2;
  float *wts = scratch;
  float *inv = scratch + rows * entries;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
  for (int r = warp; r < rows; r += warps) {
    const int t = t0 + r / group, h = kh * group + r % group;
    const int cls = canon_class(prm, cs, ctx + r / group);
    const int used = cls ? cs.used1 : cs.used0, s_lo = cls ? cs.s_lo1 : cs.s_lo0;
    const int64_t base = (static_cast<int64_t>(t) * prm.hq + h) * prm.splits + cls * entries;
    float m = -FLT_MAX;
    for (int i = lane; i < used; i += 32) m = fmaxf(m, __ldcg(prm.partial_ml + (base + i) * 2));
#pragma unroll
    for (int x = 16; x > 0; x >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, x));
    float sk = -FLT_MAX;
    if (prm.sink != nullptr) {
      sk = __half2float(prm.sink[static_cast<int64_t>(t) * prm.sink_ld + h]);
      m = fmaxf(m, sk);
    }
    float l = 0.0f;
    for (int i = (lane - s_lo % 32 + 32) % 32; i < used; i += 32) {
      const float ms = __ldcg(prm.partial_ml + (base + i) * 2);
      const float w = ms == -FLT_MAX ? 0.0f : __expf(ms - m);
      wts[r * entries + i] = w;
      l = __fmaf_rn(__ldcg(prm.partial_ml + (base + i) * 2 + 1), w, l);
    }
    l = warp_sum(l);
    if (lane == 0) {
      if (prm.sink != nullptr) l = __fadd_rn(l, __expf(sk - m));
      inv[r] = l > 0.0f ? 1.0f / l : 0.0f;
    }
  }
  __syncthreads();
  for (int idx = threadIdx.x; idx < rows * kD; idx += blockDim.x) {
    const int r = idx / kD, d = idx % kD;
    const int t = t0 + r / group, h = kh * group + r % group;
    const int cls = canon_class(prm, cs, ctx + r / group);
    const int used = cls ? cs.used1 : cs.used0, s_lo = cls ? cs.s_lo1 : cs.s_lo0;
    const int64_t base = (static_cast<int64_t>(t) * prm.hq + h) * prm.splits + cls * entries;
    const float *po = prm.partial_o + base * kD + d;
    const float *wr = wts + r * entries;
    float acc[4];
#pragma unroll
    for (int a = 0; a < 4; ++a) {
      float o = 0.0f;
      for (int i = (a - s_lo % 4 + 4) % 4; i < used; i += 4) o = __fmaf_rn(__ldcg(po + i * kD), wr[i], o);
      acc[a] = o;
    }
    canon_store(prm, t, h, d, __fadd_rn(__fadd_rn(acc[0], acc[1]), __fadd_rn(acc[2], acc[3])), inv[r]);
  }
}

/*
 * The end of a block in row-invariant mode, after the in-block merge of the two folds of each of its spb ranges
 * (row_m, row_l: [spb][kR]; osum(range, row, d)): with one range in all (direct), the output rows as merge_canon gives
 * them for that range; else the ranges' partial outputs, and the last block of the sequence's KV head merges.
 */
template <typename OSum>
__device__ void canon_end(const AttnParams &prm, const CanonSplit &cs, int b, int kh, int t0, int rows, int group,
                          int ctx, int spb, int kR, const float *row_m, const float *row_l, OSum osum, float *scratch,
                          int *flag) {
  constexpr float kInv256 = 1.f / 256.f;
  const int entries = prm.splits / 2;
  if (cs.direct) {
    for (int e = threadIdx.x; e < rows * kD; e += blockDim.x) {
      const int r = e / kD, d = e % kD;
      const int t = t0 + r / group, h = kh * group + r % group;
      const float ll = row_l[r];
      const float mp = ll > 0.0f ? row_m[r] : -FLT_MAX;
      float m = fmaxf(-FLT_MAX, mp), sk = -FLT_MAX;
      if (prm.sink != nullptr) {
        sk = __half2float(prm.sink[static_cast<int64_t>(t) * prm.sink_ld + h]);
        m = fmaxf(m, sk);
      }
      const float w = mp == -FLT_MAX ? 0.0f : __expf(mp - m);
      float l = __fmaf_rn(ll, w, 0.0f);
      if (prm.sink != nullptr) l = __fadd_rn(l, __expf(sk - m));
      const float inv = l > 0.0f ? 1.0f / l : 0.0f;
      canon_store(prm, t, h, d, __fmaf_rn(osum(0, r, d) * kInv256, w, 0.0f), inv);
    }
    return;
  }
  const int used = cs.cls ? cs.used1 : cs.used0;
  for (int e = threadIdx.x; e < spb * rows * kD; e += blockDim.x) {
    const int lo = e / (rows * kD), r = (e / kD) % rows, d = e % kD;
    const int s_rel = cs.block * spb + lo;
    if (s_rel >= used) continue;
    const int64_t i = (static_cast<int64_t>(t0 + r / group) * prm.hq + kh * group + r % group) * prm.splits +
                      cs.cls * entries + s_rel;
    prm.partial_o[i * kD + d] = osum(lo, r, d) * kInv256;
  }
  for (int e = threadIdx.x; e < spb * rows; e += blockDim.x) {
    const int lo = e / rows, r = e % rows;
    const int s_rel = cs.block * spb + lo;
    if (s_rel >= used) continue;
    const int64_t i = (static_cast<int64_t>(t0 + r / group) * prm.hq + kh * group + r % group) * prm.splits +
                      cs.cls * entries + s_rel;
    const float ll = row_l[lo * kR + r];
    prm.partial_ml[i * 2] = ll > 0.0f ? row_m[lo * kR + r] : -FLT_MAX;
    prm.partial_ml[i * 2 + 1] = ll;
  }
  if (last_split(prm, b, kh, cs.arrivals, flag)) merge_canon(prm, cs, kh, t0, rows, group, ctx, scratch);
}

/*
 * inkling_mma_kernel<kRB>: the attention for up to 8 * kRB rows per (sequence, KV head) (decode, and verify steps of
 * up to 8 tokens with 3 query heads per KV head) on mma.m8n8k4 (fragment layouts: csrc/nvfp4_gemm.cu,
 * csrc/flash_attention.cu). One block of 8 warps (6 for more than 8 rows, for the shared memory) per (split,
 * sequence, group of heads_per_block KV heads): warp w
 * works on KV head w % heads_per_block of the group and takes every (warps / heads_per_block)-th 32-key chunk of the
 * split on its own (no block barrier in the loop); with all KV heads in one block, its warps read the whole cache
 * rows of the same keys together. A warp loads a chunk one chunk ahead, 8 lanes per 128-byte key row (lane-per-row
 * loads reach only about 40 % of the bandwidth), and stores K and V to its shared memory. Lane l owns key 8 q + i
 * of a chunk (quad-pair q = (l >> 2) & 3, i = (l & 3) + 4 (l >> 4)), the B column of the scores: it reads its K row
 * back for S = Q K^T, the K bytes becoming exact FP16 integers in the B fragments. Q is the A operand (row i of each
 * block of 8 rows): in registers for one row block, else read from shared memory. P (times the V scale and 256) goes
 * to shared memory for the A fragments of O += P V (mma row.row; B: 4 V bytes of key 4 s + (l & 3)). The warps of a
 * KV head merge through shared memory: each warp stores its rescaled output to its own tile, and the output pass adds
 * the tiles of a head in warp order (no atomics: the same bits in every run); one split writes the gated output,
 * several write partial outputs that the last block of the (sequence, group) to finish merges (counters), or
 * inkling_combine_kernel without counters.
 */
constexpr int kMKStride = 144;
constexpr int kMVStride = 160;
constexpr int kMPStride = 40;
constexpr int kMQStride = kD + 8;

template <int kRB>
struct MmaCfg {
  static constexpr int kMaxHeads = kRB == 1 ? 8 : 2;
  static constexpr int kWarps = kRB == 1 ? 8 : 6;
  static constexpr int kThreads = kWarps * 32;
};

template <int kRB, bool kF16>
struct MmaWarp {
  alignas(16) uint8_t k[kMKeys * kMKStride];
  alignas(16) uint8_t v[kMKeys * kMVStride];
  alignas(16) half p[8 * kRB * kMPStride];
};

/*
 * FP16 caches: one tile per warp holds the chunk's keys (rows of kKStride16 bytes) and then, after the scores, its
 * values (store_v16 layout), so that a warp needs the shared memory and the prefetch registers of INT8 keys and
 * values. (An L2 prefetch of the value rows with the key loads made the decode step slower, 12-19.)
 */
template <int kRB>
struct MmaWarp<kRB, true> {
  alignas(16) uint8_t k[kMKeys * kKStride16];
  alignas(16) half p[8 * kRB * kMPStride];
};

template <int kRB, bool kF16>
struct MmaSmem {
  static constexpr int kR = 8 * kRB;
  static constexpr int kH = MmaCfg<kRB>::kMaxHeads;
  alignas(16) float rel[kH * kR * kRel];
  alignas(16) half q[kRB == 1 ? 8 : kH * kR * kMQStride];
  union {
    MmaWarp<kRB, kF16> w[MmaCfg<kRB>::kWarps];
    float o[MmaCfg<kRB>::kWarps * kR * kD];
  } u;
  float ml[MmaCfg<kRB>::kWarps][kR][2];
  float row_m[kH * kR];
  float row_l[kH * kR];
  int last;
};

__device__ __forceinline__ void mma_rr(float (&c)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

/*
 * The relative bias of one block of 8 rows (rows row0 .. row0 + 7 of the step's rows for a KV head) against the
 * lane's key (the B column of the m8n8k4 layout) into acc, in the layout of the scores: for each token of the rows,
 * one product of the token's relative states (A: FP16, the rows of other tokens zero; rel8 = the 8 rows in shared
 * memory) and the proj_t row of the distance from the token to the key (B: FP16, zero outside 0 .. extent - 1).
 */
__device__ __forceinline__ void bias_tile(float (&acc)[8], const float *rel8, int row0, int rows, int group, int ctx,
                                          int key, const float *proj_t, int extent, int idx) {
#pragma unroll
  for (int j = 0; j < 8; ++j) acc[j] = 0.f;
  if (row0 >= rows) return;
  const int my_row = row0 + idx;
  const bool row_ok = my_row < rows;
  const int my_tok = my_row / group;
  uint32_t a[kRel / 4][2];
#pragma unroll
  for (int st = 0; st < kRel / 4; ++st) {
    const float4 r = row_ok ? *reinterpret_cast<const float4 *>(rel8 + idx * kRel + 4 * st) : make_float4(0, 0, 0, 0);
    const __half2 lo = __floats2half2_rn(r.x, r.y), hi = __floats2half2_rn(r.z, r.w);
    a[st][0] = *reinterpret_cast<const uint32_t *>(&lo);
    a[st][1] = *reinterpret_cast<const uint32_t *>(&hi);
  }
  const int t_last = min(rows - 1, row0 + 7) / group;
  for (int tt = row0 / group; tt <= t_last; ++tt) {
    const int d = ctx + tt - key;
    const bool ok = d >= 0 && d < extent;
    const bool mine = my_tok == tt;
    const float4 *pr = reinterpret_cast<const float4 *>(proj_t + static_cast<int64_t>(ok ? d : 0) * kRel);
#pragma unroll
    for (int st = 0; st < kRel / 4; ++st) {
      const float4 p = ok ? __ldg(pr + st) : make_float4(0, 0, 0, 0);
      const __half2 lo = __floats2half2_rn(p.x, p.y), hi = __floats2half2_rn(p.z, p.w);
      mma_m8n8k4(acc, mine ? a[st][0] : 0u, mine ? a[st][1] : 0u, *reinterpret_cast<const uint32_t *>(&lo),
                 *reinterpret_cast<const uint32_t *>(&hi));
    }
  }
}

template <int kRB, int kMode, bool kF16, bool kCanon = false>
__global__ void __launch_bounds__(MmaCfg<kRB>::kThreads, 1) inkling_mma_kernel(const AttnParams prm) {
  constexpr int kR = 8 * kRB;
  constexpr int kW = MmaCfg<kRB>::kWarps;
  constexpr int kT = MmaCfg<kRB>::kThreads;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  MmaSmem<kRB, kF16> &s = *reinterpret_cast<MmaSmem<kRB, kF16> *>(smem_raw);
  const int split = blockIdx.x, b = gridDim.y - 1 - blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int hq = prm.hq, hkv = prm.hkv;
  const int group = hq / hkv;
  const int hpb = kCanon ? kW / 2 : prm.heads_per_block;
  const int kh0 = kCanon ? static_cast<int>(blockIdx.z) : blockIdx.z * hpb;
  const int nsub = kW / hpb;
  const int local = warp % hpb, sub = warp / hpb;
  const int kh = kCanon ? kh0 : kh0 + local;
  const int t0 = prm.query_start[b];
  const int tokens = prm.query_start[b + 1] - t0;
  const int rows = group * tokens;
  if (tokens <= 0 || rows > kR) return;
  const int ctx = prm.context_lens[b];
  const int total = ctx + tokens;
  const int window = prm.window;
  const int kstart = window > 0 ? max(0, ctx - window + 1) : 0;
  const int c_lo = kstart / kMKeys;
  const int nchunks = (total + kMKeys - 1) / kMKeys - c_lo;
  const int splits = prm.splits;
  CanonSplit cs{};
  int used, c0, c_end;
  int canon_sc = 0, canon_lo = 0, canon_nb = 1, quad_rel = 0;
  auto canon_range = [&](int q, int &first, int &end) {
    const int s_rel = q * hpb + local;
    first = end = 0;
    if (s_rel < used) {
      const int sp = canon_lo + s_rel;
      first = max(c_lo, sp * canon_sc);
      end = min(c_lo + nchunks, (sp + 1) * canon_sc);
      first += (first ^ sub) & 1;
    }
  };
  if constexpr (kCanon) {
    cs = canon_split(prm, ctx, tokens, hpb);
    if (!cs.works) return;
    used = cs.cls ? cs.used1 : cs.used0;
    canon_sc = cs.cls ? cs.sc_first : cs.sc_last;
    canon_lo = cs.cls ? cs.s_lo1 : cs.s_lo0;
    canon_nb = gridDim.x / 2;
    cs.arrivals = min(canon_nb, (cs.used0 + hpb - 1) / hpb) + min(canon_nb, (cs.used1 + hpb - 1) / hpb);
    quad_rel = cs.block;
    canon_range(quad_rel, c0, c_end);
  } else {
    used = max(1, min(min(splits, nchunks), (total - kstart + prm.min_split_keys - 1) / prm.min_split_keys));
    const int all_rows = hpb * rows;
    auto pidx = [&](int head, int r) {
      return (static_cast<int64_t>(t0 + r / group) * hq + head * group + r % group) * splits + split;
    };
    if (split >= used) {
      if (prm.partial_ml != nullptr) {
        for (int e = tid; e < all_rows; e += kT) {
          prm.partial_ml[pidx(kh0 + e / rows, e % rows) * 2] = -FLT_MAX;
          prm.partial_ml[pidx(kh0 + e / rows, e % rows) * 2 + 1] = 0.0f;
        }
      }
      return;
    }
    const int base_chunks = nchunks / used;
    const int extra = nchunks - base_chunks * used;
    c0 = c_lo + split * base_chunks + min(split, extra);
    c_end = c0 + base_chunks + (split < extra ? 1 : 0);
    c0 += sub;
  }
  const int all_rows = hpb * rows;
  auto pidx = [&](int head, int r) {
    return (static_cast<int64_t>(t0 + r / group) * hq + head * group + r % group) * splits + split;
  };
  const bool has_rel = prm.rel != nullptr;
  const int extent = prm.extent;

  int ring_slot = 0, cstart = 0x7fffffff, crow = 0;
  const int *table = nullptr;
  int last_block = 0;
  if constexpr (kMode == kModePaged) {
    table = prm.block_tables +
            static_cast<int64_t>(prm.table_rows != nullptr ? prm.table_rows[b] : b) * prm.table_width;
    last_block = (total - 1) >> prm.block_shift;
  } else {
    ring_slot = prm.ring_slots[b];
    if constexpr (kMode == kModeChunk) {
      cstart = prm.chunk_start[b];
      crow = prm.chunk_row[b];
    }
  }
  const int quad = (lane >> 2) & 3;
  const int idx = (lane & 3) + 4 * (lane >> 4);
  const int my_key = 8 * quad + idx;
  int blk_next = 0;
  auto lookup = [&](int c) {
    if constexpr (kMode == kModePaged)
      blk_next = __ldg(table + min((c * kMKeys + lane) >> prm.block_shift, last_block));
  };
  uint4 pk[8], pv[8];
  float pks = 0.f, pvs = 0.f;
  auto load = [&](int c) {
    const int blk = blk_next;
    if (c + nsub < c_end) lookup(c + nsub);
    const int ring_base = kMode == kModePaged ? 0 : (c * kMKeys) % prm.ring_rows;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int key = 4 * i + (lane >> 3);
      const int bk = __shfl_sync(0xffffffffu, blk, key);
      const int pos = c * kMKeys + key;
      const bool ok = pos >= kstart && pos < total;
      bool from_chunk;
      const int64_t vec =
          key_row(prm, kMode, pos, key, bk, ring_slot, ring_base, cstart, crow, from_chunk) * hkv + kh;
      const int off = (lane & 7) * 16;
      pk[i] = make_uint4(0, 0, 0, 0);
      pv[i] = make_uint4(0, 0, 0, 0);
      ldg_cg_pred(pk[i], (from_chunk ? prm.k_chunk : prm.k_cache) + vec * kD + off, ok);
      ldg_cg_pred(pv[i], (from_chunk ? prm.v_chunk : prm.v_cache) + vec * kD + off, ok);
    }
    const int pos = c * kMKeys + lane;
    const bool ok = pos >= kstart && pos < total;
    bool from_chunk;
    const int64_t vec =
        key_row(prm, kMode, pos, lane, blk, ring_slot, ring_base, cstart, crow, from_chunk) * hkv + kh;
    pks = 0.f;
    pvs = 0.f;
    ldg_f32_pred(pks, (from_chunk ? prm.k_chunk_scale : prm.k_scale) + vec, ok);
    ldg_f32_pred(pvs, (from_chunk ? prm.v_chunk_scale : prm.v_scale) + vec, ok);
  };
  int blk_cur = 0;
  auto load16 = [&](int c, bool values) {
    if (!values) {
      blk_cur = blk_next;
      if (c + nsub < c_end) lookup(c + nsub);
    }
    const int ring_base = kMode == kModePaged ? 0 : (c * kMKeys) % prm.ring_rows;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int key = 2 * i + (lane >> 4);
      const int bk = __shfl_sync(0xffffffffu, blk_cur, key);
      const int pos = c * kMKeys + key;
      const bool ok = pos >= kstart && pos < total;
      bool from_chunk;
      const int64_t vec =
          key_row(prm, kMode, pos, key, bk, ring_slot, ring_base, cstart, crow, from_chunk) * hkv + kh;
      const int8_t *src = values ? (from_chunk ? prm.v_chunk : prm.v_cache) : (from_chunk ? prm.k_chunk : prm.k_cache);
      uint4 &r = i < 8 ? pk[i] : pv[i - 8];
      r = make_uint4(0, 0, 0, 0);
      ldg_cg_pred(r, src + vec * kVRow16 + (lane & 15) * 16, ok);
    }
  };

  int c = c0;
  if (c < c_end) {
    lookup(c);
    if constexpr (kF16)
      load16(c, false);
    else
      load(c);
  }
  uint32_t qa[kRB == 1 ? kD / 2 : 1];
  if constexpr (kRB == 1) {
    const int r = idx;
    const half *src = prm.q + (static_cast<int64_t>(t0 + r / group) * hq + kh * group + r % group) * kD;
#pragma unroll
    for (int i = 0; i < kD / 8; ++i) {
      uint4 x = make_uint4(0, 0, 0, 0);
      if (r < rows) x = __ldg(reinterpret_cast<const uint4 *>(src) + i);
      qa[4 * i] = x.x;
      qa[4 * i + 1] = x.y;
      qa[4 * i + 2] = x.z;
      qa[4 * i + 3] = x.w;
    }
  } else {
    for (int e = tid; e < hpb * kR * (kD / 8); e += kT) {
      const int head = e / (kR * (kD / 8)), r = (e / (kD / 8)) % kR, part = e % (kD / 8);
      uint4 x = make_uint4(0, 0, 0, 0);
      if (r < rows)
        x = __ldg(reinterpret_cast<const uint4 *>(
                      prm.q + (static_cast<int64_t>(t0 + r / group) * hq + (kh0 + head) * group + r % group) * kD) +
                  part);
      *reinterpret_cast<uint4 *>(s.q + (head * kR + r) * kMQStride + part * 8) = x;
    }
  }
  if (has_rel) {
    for (int e = tid; e < hpb * kR * kRel; e += kT) {
      const int head = kCanon ? kh0 : kh0 + e / (kR * kRel), r = (e / kRel) % kR;
      s.rel[e] = r < rows ? __ldg(prm.rel + (static_cast<int64_t>(t0 + r / group) * hq + head * group + r % group) *
                                                kRel + e % kRel)
                          : 0.f;
    }
  }
  __syncthreads();

  MmaWarp<kRB, kF16> &w = s.u.w[warp];
  const float *rel_rows = s.rel + local * kR * kRel;
  const half *q_rows = s.q + local * kR * kMQStride;
  const int r0 = (idx & 1) + 4 * (idx >> 2);
  int hi[kRB][2], lo[kRB][2];
#pragma unroll
  for (int rb = 0; rb < kRB; ++rb)
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      const int r = 8 * rb + r0 + 2 * hr;
      bool in = r < rows;
      if constexpr (kCanon) in = in && canon_class(prm, cs, ctx + r / group) == cs.cls;
      hi[rb][hr] = in ? ctx + r / group : -1;
      lo[rb][hr] = window > 0 ? hi[rb][hr] - window + 1 : 0;
    }
  const int cbase = 2 * ((idx >> 1) & 1);
  const int vk = lane & 3;
  const int vn = 8 * quad + 4 * (lane >> 4);
  const float qk_scale = prm.qk_scale;
  for (;;) {
  float m[kRB][2], l[kRB][2];
  float o[kRB][kD / 32][8];
#pragma unroll
  for (int rb = 0; rb < kRB; ++rb) {
    m[rb][0] = m[rb][1] = -INFINITY;
    l[rb][0] = l[rb][1] = 0.f;
#pragma unroll
    for (int n = 0; n < kD / 32; ++n)
#pragma unroll
      for (int j = 0; j < 8; ++j) o[rb][n][j] = 0.f;
  }

  for (; c < c_end; c += nsub) {
    if constexpr (kF16) {
#pragma unroll
      for (int i = 0; i < 16; ++i)
        *reinterpret_cast<uint4 *>(w.k + (2 * i + (lane >> 4)) * kKStride16 + (lane & 15) * 16) =
            i < 8 ? pk[i] : pv[i - 8];
      __syncwarp();
      load16(c, true);
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int row = 4 * i + (lane >> 3);
        *reinterpret_cast<uint4 *>(w.k + row * kMKStride + (lane & 7) * 16) = pk[i];
        *reinterpret_cast<uint4 *>(w.v + row * kMVStride + (lane & 7) * 16) = pv[i];
      }
    }
    const float ks_own = kF16 ? 1.f : pks, vs_own = kF16 ? 256.f : pvs * 256.f;
    if constexpr (!kF16) {
      __syncwarp();
      if (c + nsub < c_end) load(c + nsub);
    }

    float sc[kRB][8];
    float sc2[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      sc2[j] = 0.f;
#pragma unroll
      for (int rb = 0; rb < kRB; ++rb) sc[rb][j] = 0.f;
    }
#pragma unroll
    for (int i = 0; i < (kF16 ? 16 : 8); ++i) {
      const uint4 kw = *reinterpret_cast<const uint4 *>(w.k + my_key * (kF16 ? kKStride16 : kMKStride) + i * 16);
      const uint32_t words[4] = {kw.x, kw.y, kw.z, kw.w};
#pragma unroll
      for (int e = 0; e < (kF16 ? 2 : 4); ++e) {
        const int st = (kF16 ? 2 : 4) * i + e;
        const uint32_t b0 = kF16 ? words[2 * e] : i8x2_lo(words[e]);
        const uint32_t b1 = kF16 ? words[2 * e + 1] : i8x2_hi(words[e]);
        if constexpr (kRB == 1) {
          if (e & 1)
            mma_m8n8k4(sc2, qa[2 * st], qa[2 * st + 1], b0, b1);
          else
            mma_m8n8k4(sc[0], qa[2 * st], qa[2 * st + 1], b0, b1);
        } else {
#pragma unroll
          for (int rb = 0; rb < kRB; ++rb) {
            const uint2 a = *reinterpret_cast<const uint2 *>(q_rows + (8 * rb + idx) * kMQStride + 4 * st);
            mma_m8n8k4(sc[rb], a.x, a.y, b0, b1);
          }
        }
      }
    }
    if constexpr (kRB == 1) {
#pragma unroll
      for (int j = 0; j < 8; ++j) sc[0][j] += sc2[j];
    }
    const int k0 = c * kMKeys;
    const int dmin = ctx - (k0 + kMKeys - 1);
    const bool band = has_rel && dmin < extent;
    float bacc[kRB][8];
#pragma unroll
    for (int rb = 0; rb < kRB; ++rb) {
      if (band)
        bias_tile(bacc[rb], rel_rows + 8 * rb * kRel, 8 * rb, rows, group, ctx, k0 + my_key, prm.proj_t, extent, idx);
      else
#pragma unroll
        for (int j = 0; j < 8; ++j) bacc[rb][j] = 0.f;
    }
    float vsc[4];
    float mx[kRB][2];
#pragma unroll
    for (int rb = 0; rb < kRB; ++rb) mx[rb][0] = mx[rb][1] = -INFINITY;
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) {
      const int col = cbase + (jj & 1) + 4 * (jj >> 1);
      const int src = 8 * quad + col;
      const float ksc = (kF16 ? ks_own : __shfl_sync(0xffffffffu, ks_own, src)) * qk_scale;
      vsc[jj] = kF16 ? vs_own : __shfl_sync(0xffffffffu, vs_own, src);
      const int key = k0 + 8 * quad + col;
#pragma unroll
      for (int rb = 0; rb < kRB; ++rb) {
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
          const int j = (jj & 1) + 2 * hr + 4 * (jj >> 1);
          float val = sc[rb][j] * ksc + bacc[rb][j];
          val = (key <= hi[rb][hr] && key >= lo[rb][hr]) ? val : -INFINITY;
          sc[rb][j] = val;
          mx[rb][hr] = fmaxf(mx[rb][hr], val);
        }
      }
    }
#pragma unroll
    for (int rb = 0; rb < kRB; ++rb) {
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) {
        float mv = mx[rb][hr];
#pragma unroll
        for (int x = 2; x <= 8; x <<= 1) mv = fmaxf(mv, __shfl_xor_sync(0xffffffffu, mv, x));
        const float nm = fmaxf(m[rb][hr], mv);
        const float alpha = m[rb][hr] == -INFINITY ? 0.f : __expf(m[rb][hr] - nm);
        const float sb = nm == -INFINITY ? 0.f : nm;
        float sum = 0.f;
#pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
          const int j = 2 * hr + 4 * pair;
          const float p0 = __expf(sc[rb][j] - sb), p1 = __expf(sc[rb][j + 1] - sb);
          sum += p0 + p1;
          *reinterpret_cast<__half2 *>(w.p + (8 * rb + r0 + 2 * hr) * kMPStride + 8 * quad + cbase + 4 * pair) =
              __floats2half2_rn(p0 * vsc[2 * pair], p1 * vsc[2 * pair + 1]);
        }
#pragma unroll
        for (int x = 2; x <= 8; x <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, x);
        l[rb][hr] = l[rb][hr] * alpha + sum;
        m[rb][hr] = nm;
#pragma unroll
        for (int n = 0; n < kD / 32; ++n) {
          o[rb][n][2 * hr] *= alpha;
          o[rb][n][2 * hr + 1] *= alpha;
          o[rb][n][2 * hr + 4] *= alpha;
          o[rb][n][2 * hr + 5] *= alpha;
        }
      }
    }
    __syncwarp();
    if constexpr (kF16) {
#pragma unroll
      for (int i = 0; i < 16; ++i) store_v16(w.k, 2 * i + (lane >> 4), lane & 15, i < 8 ? pk[i] : pv[i - 8]);
      __syncwarp();
      if (c + nsub < c_end) load16(c + nsub, false);
    }
#pragma unroll 2
    for (int st = 0; st < kMKeys / 4; ++st) {
      uint32_t vb[kD / 32][2];
      if constexpr (kF16) {
        const uint8_t *vrow = w.k + (4 * st + vk) * kVRow16 + ((2 * vn) ^ (8 * (vk & 1)));
#pragma unroll
        for (int n = 0; n < kD / 32; ++n) {
          const uint2 x = *reinterpret_cast<const uint2 *>(vrow + 64 * (n ^ (vk >> 1)));
          vb[n][0] = x.x;
          vb[n][1] = x.y;
        }
      } else {
        const uint8_t *vrow = w.v + (4 * st + vk) * kMVStride + vn;
#pragma unroll
        for (int n = 0; n < kD / 32; ++n) {
          const uint32_t wv = *reinterpret_cast<const uint32_t *>(vrow + 32 * n);
          vb[n][0] = i8x2_lo(wv);
          vb[n][1] = i8x2_hi(wv);
        }
      }
#pragma unroll
      for (int rb = 0; rb < kRB; ++rb) {
        const uint2 pa = *reinterpret_cast<const uint2 *>(w.p + (8 * rb + idx) * kMPStride + 4 * st);
#pragma unroll
        for (int n = 0; n < kD / 32; ++n) mma_rr(o[rb][n], pa.x, pa.y, vb[n][0], vb[n][1]);
      }
    }
    __syncwarp();
  }

  const bool next_quad = kCanon && !kF16 && (quad_rel + canon_nb) * hpb < used;
  if (next_quad) {
    canon_range(quad_rel + canon_nb, c0, c_end);
    c = c0;
    if (c < c_end) {
      lookup(c);
      load(c);
    }
  }
  if ((lane & 0xE) == 0) {
#pragma unroll
    for (int rb = 0; rb < kRB; ++rb) {
      s.ml[warp][8 * rb + r0][0] = m[rb][0];
      s.ml[warp][8 * rb + r0][1] = l[rb][0];
      s.ml[warp][8 * rb + r0 + 2][0] = m[rb][1];
      s.ml[warp][8 * rb + r0 + 2][1] = l[rb][1];
    }
  }
  __syncthreads();
  if (tid < hpb * kR) {
    const int head = tid / kR, r = tid % kR;
    float mm = -INFINITY;
    for (int sb = 0; sb < nsub; ++sb) mm = fmaxf(mm, s.ml[sb * hpb + head][r][0]);
    float ll = 0.f;
    for (int sb = 0; sb < nsub; ++sb) {
      const float mw = s.ml[sb * hpb + head][r][0];
      if (mw != -INFINITY) ll += s.ml[sb * hpb + head][r][1] * __expf(mw - mm);
    }
    s.row_m[tid] = mm;
    s.row_l[tid] = ll;
  }
  __syncthreads();
  {
    float *tile = s.u.o + warp * kR * kD;
#pragma unroll
    for (int rb = 0; rb < kRB; ++rb) {
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) {
        const int row = 8 * rb + r0 + 2 * hr;
        const float mv = m[rb][hr];
        const float wgt = mv == -INFINITY ? 0.f : __expf(mv - s.row_m[local * kR + row]);
        if (row >= rows) continue;
#pragma unroll
        for (int n = 0; n < kD / 32; ++n) {
#pragma unroll
          for (int jc = 0; jc < 4; ++jc) {
            const int j = (jc & 1) + 2 * hr + 4 * (jc >> 1);
            const int col = 32 * n + 8 * quad + (jc & 1) + cbase + 4 * (jc >> 1);
            tile[row * kD + col] = o[rb][n][j] * wgt;
          }
        }
      }
    }
  }
  __syncthreads();
  const auto osum = [&](int head, int r, int d) {
    float acc = 0.f;
    for (int sb = 0; sb < nsub; ++sb) acc += s.u.o[((sb * hpb + head) * kR + r) * kD + d];
    return acc;
  };
  if constexpr (kCanon) {
    __syncthreads();
    if (cs.direct) {
      canon_end(prm, cs, b, kh, t0, rows, group, ctx, hpb, kR, s.row_m, s.row_l, osum,
                reinterpret_cast<float *>(&s.u.w[0]), &s.last);
      return;
    }
    const int entries = prm.splits / 2;
    for (int e = tid; e < hpb * rows * kD; e += kT) {
      const int lo = e / (rows * kD), r = (e / kD) % rows, d = e % kD;
      const int s_rel = quad_rel * hpb + lo;
      if (s_rel >= used) continue;
      const int64_t i = (static_cast<int64_t>(t0 + r / group) * hq + kh * group + r % group) * prm.splits +
                        cs.cls * entries + s_rel;
      prm.partial_o[i * kD + d] = osum(lo, r, d) * (1.f / 256.f);
    }
    for (int e = tid; e < hpb * rows; e += kT) {
      const int lo = e / rows, r = e % rows;
      const int s_rel = quad_rel * hpb + lo;
      if (s_rel >= used) continue;
      const int64_t i = (static_cast<int64_t>(t0 + r / group) * hq + kh * group + r % group) * prm.splits +
                        cs.cls * entries + s_rel;
      const float ll = s.row_l[lo * kR + r];
      prm.partial_ml[i * 2] = ll > 0.0f ? s.row_m[lo * kR + r] : -FLT_MAX;
      prm.partial_ml[i * 2 + 1] = ll;
    }
    if (!next_quad) break;
    quad_rel += canon_nb;
    __syncthreads();
    continue;
  }
  constexpr float kInv256 = 1.f / 256.f;
  const bool direct = prm.partial_o == nullptr || (prm.counters != nullptr && used == 1);
  if (direct) {
    for (int e = tid; e < all_rows * kD; e += kT) {
      const int head = e / (rows * kD), r = (e / kD) % rows, d = e % kD;
      const int t = t0 + r / group, h = (kh0 + head) * group + r % group;
      const float mm = s.row_m[head * kR + r], ll = s.row_l[head * kR + r];
      float top = mm, denom = ll;
      if (prm.sink != nullptr) {
        const float sk = __half2float(prm.sink[static_cast<int64_t>(t) * prm.sink_ld + h]);
        top = fmaxf(mm, sk);
        denom = (mm == -INFINITY ? 0.f : ll * __expf(mm - top)) + __expf(sk - top);
      }
      const float f = denom > 0.f && mm != -INFINITY ? __expf(mm - top) / denom * kInv256 : 0.f;
      float a = __half2float(__float2half_rn(osum(head, r, d) * f));
      if (prm.gate != nullptr) {
        const float g = __half2float(prm.gate[static_cast<int64_t>(t) * prm.gate_ld + h * kD + d]);
        a = a / (1.0f + __expf(-g));
      }
      prm.out[(static_cast<int64_t>(t) * hq + h) * kD + d] = __float2half_rn(a);
    }
    return;
  }
  for (int e = tid; e < all_rows * kD; e += kT) {
    const int head = e / (rows * kD), r = (e / kD) % rows, d = e % kD;
    prm.partial_o[pidx(kh0 + head, r) * kD + d] = osum(head, r, d) * kInv256;
  }
  if (tid < all_rows) {
    const int head = tid / rows, r = tid % rows;
    const float ll = s.row_l[head * kR + r];
    prm.partial_ml[pidx(kh0 + head, r) * 2] = ll > 0.f ? s.row_m[head * kR + r] : -FLT_MAX;
    prm.partial_ml[pidx(kh0 + head, r) * 2 + 1] = ll;
  }
  if (prm.counters != nullptr && last_split(prm, b, blockIdx.z, used, &s.last))
    merge_splits(prm, kh0, hpb, t0, rows, group, used, s.u.o);
  return;
  }
  if constexpr (kCanon) {
    if (last_split(prm, b, kh, cs.arrivals, &s.last))
      merge_canon(prm, cs, kh, t0, rows, group, ctx, reinterpret_cast<float *>(&s.u.w[0]));
  }
}

/*
 * inkling_window_kernel<kF16, kGroup, kRB, kMode>: inkling_mma_kernel<kRB> (with the same split partition, chunk
 * order and arithmetic, so the same bits) for decode and verify steps with one KV head per block: up to 8 rows per KV
 * head on 8 warps (kRB 1, Q in registers) or 9 to 16 rows on 6 warps (kRB 2, Q in shared memory, one score
 * accumulator per block of 8 rows), as inkling_mma_kernel<1> and <2>. kMode: the ring caches of the windowed layers
 * (FP16 or INT8), or the INT8 paged caches of the global layers (blocks of 16 keys: the two block numbers of a chunk
 * load one chunk ahead, every lane reads both). A decode or verify step of a short context reads few bytes and runs
 * each part of its code a few times per block, so it waits mostly for instruction fetches (ncu: "no instruction" is
 * the first stall reason of inkling_mma_kernel at 1 to 2 sequences, 43 to 52 % of the cycles) and for the chain at its
 * end (block barriers, the last split's counter, the merge on one SM). The kernel keeps the executed code short: the
 * token and head of each row come from a table in shared memory (no integer division per element), the cache
 * addresses step from one base per lane (two on the paged caches), and the merge (merge_rows) is about a seventh of
 * merge_splits. Also: the indices of the sequence load at once; each warp prefetches the proj_t rows of its bias to
 * the L1 cache with its loads, and the block the gate and sink values of the merge; the block merges its warps with
 * two barriers; one thread per block fences and counts (last_split_once); the last block loads its first partial
 * outputs before the split weights. The keys load first and the values when the keys are in (FP16), as in
 * inkling_mma_kernel: with the values issued at once, every warp waited for its last bytes before the scores (8 %
 * slower at 1 sequence). A warp with more chunks loads its next chunk when the current one is in shared memory.
 * kGroup: query heads per KV head when known at compile time (3 for Inkling 2), else 0 (hq / hkv).
 */
constexpr int kWinMaxUsed = 16;
constexpr int kWinChunksPerWarp = 2;

template <bool kF16, int kRB = 1>
struct WinSmem {
  static constexpr int kR = 8 * kRB;
  static constexpr int kW = MmaCfg<kRB>::kWarps;
  alignas(16) float rel[kR * kRel];
  union {
    MmaWarp<kRB, kF16> w[kW];
    float o[kW * kR * kD];
  } u;
  float ml[kW][kR][2];
  float row_m[kR];
  float row_l[kR];
  float wts[kR * 32];
  float inv[kR];
  int row_t[kR];
  int row_h[kR];
  int last;
  alignas(16) half q[kRB == 1 ? 8 : kR * kMQStride];
};

__device__ __forceinline__ void prefetch_l1(const void *p) {
  asm volatile("prefetch.global.L1 [%0];" : : "l"(p));
}

/*
 * last_split with the release and acquire of one thread (the pattern of a cooperative-groups grid sync): a block
 * barrier orders the block's partial outputs before thread 0's fence.acq_rel.gpu and counter increment; the last
 * block's thread 0 fences again before the barrier that lets the block read the other splits.
 */
__device__ __forceinline__ bool last_split_once(const AttnParams &prm, int b, int kh, int used, int *flag) {
  __syncthreads();
  if (threadIdx.x == 0) {
    int *counter = prm.counters + static_cast<int64_t>(b) * prm.hkv + kh;
    asm volatile("fence.acq_rel.gpu;" : : : "memory");
    const int ticket = atomicAdd(counter, 1);
    *flag = ticket == used - 1;
    if (*flag) {
      *counter = 0;
      asm volatile("fence.acq_rel.gpu;" : : : "memory");
    }
  }
  __syncthreads();
  return *flag;
}

/*
 * merge_splits for the rows of one KV head in inkling_window_kernel (at most 8 kRB rows, the weights of row r on
 * warp r % warps; at most kMaxUsed <= 32 used splits; row r: token row_t[r], query head row_h[r]): the same values
 * in the same order of additions (each output value: 4 running sums, split sp on sum sp % 4 below used & ~3 and the
 * rest on the first, each in split order; the split weights and sums as merge_splits gives them), in short code. A
 * thread's first two output values load their partial outputs before the split weights.
 */
template <int kMaxUsed, bool kF16, int kRB>
__device__ void merge_rows(const AttnParams &prm, WinSmem<kF16, kRB> &s, int rows, int used) {
  constexpr int kW = WinSmem<kF16, kRB>::kW;
  constexpr int kVals = (WinSmem<kF16, kRB>::kR * kD + 32 * kW - 1) / (32 * kW);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int total = rows * kD;
  const int64_t ld_o = static_cast<int64_t>(prm.splits) * kD;
  float x[2][kMaxUsed];
  auto load_pair = [&](int j0) {
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int idx = threadIdx.x + (j0 + k) * blockDim.x;
      const int r = min(idx >> 7, rows - 1);
      const float *po = prm.partial_o + (static_cast<int64_t>(s.row_t[r]) * prm.hq + s.row_h[r]) * ld_o + (idx & 127);
#pragma unroll
      for (int sp = 0; sp < kMaxUsed; ++sp) x[k][sp] = idx < total && sp < used ? __ldcg(po + sp * kD) : 0.0f;
    }
  };
  load_pair(0);
  auto weights = [&](int r) {
    const int t = s.row_t[r], h = s.row_h[r];
    const float2 ml = lane < used ? __ldcg(reinterpret_cast<const float2 *>(prm.partial_ml) +
                                           (static_cast<int64_t>(t) * prm.hq + h) * prm.splits + lane)
                                  : make_float2(-FLT_MAX, 0.0f);
    float m = -FLT_MAX;
    if (lane < used) m = fmaxf(m, ml.x);
#pragma unroll
    for (int x2 = 16; x2 > 0; x2 >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, x2));
    float sk = -FLT_MAX;
    if (prm.sink != nullptr) {
      sk = __half2float(prm.sink[static_cast<int64_t>(t) * prm.sink_ld + h]);
      m = fmaxf(m, sk);
    }
    float l = 0.0f;
    if (lane < used) {
      const float wgt = ml.x == -FLT_MAX ? 0.0f : __expf(ml.x - m);
      s.wts[r * 32 + lane] = wgt;
      l += ml.y * wgt;
    }
    l = warp_sum(l);
    if (lane == 0) {
      if (prm.sink != nullptr) l += __expf(sk - m);
      s.inv[r] = l > 0.0f ? 1.0f / l : 0.0f;
    }
  };
  if constexpr (kRB == 1) {
    if (warp < rows) weights(warp);
  } else {
    for (int r = warp; r < rows; r += kW) weights(r);
  }
  __syncthreads();
  const int n4 = used & ~3;
#pragma unroll 1
  for (int j0 = 0; j0 < kVals && threadIdx.x + j0 * blockDim.x < total; j0 += 2) {
    if (j0 > 0) load_pair(j0);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int idx = threadIdx.x + (j0 + k) * blockDim.x;
      if (idx >= total) continue;
      const int r = idx >> 7, d = idx & 127;
      const float *wr = s.wts + r * 32;
      float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (int sp = 0; sp < kMaxUsed; ++sp) {
        if (sp < n4)
          o[sp & 3] += x[k][sp] * wr[sp];
        else if (sp < used)
          o[0] += x[k][sp] * wr[sp];
      }
      const int t = s.row_t[r], h = s.row_h[r];
      float a = __half2float(__float2half_rn(((o[0] + o[1]) + (o[2] + o[3])) * s.inv[r]));
      if (prm.gate != nullptr)
        a = a / (1.0f + __expf(-__half2float(prm.gate[static_cast<int64_t>(t) * prm.gate_ld + h * kD + d])));
      prm.out[(static_cast<int64_t>(t) * prm.hq + h) * kD + d] = __float2half_rn(a);
    }
  }
}

template <bool kF16, int kGroup, int kRB = 1, int kMode = kModeRing>
__global__ void __launch_bounds__(MmaCfg<kRB>::kThreads, 1) inkling_window_kernel(const AttnParams prm) {
  constexpr int kR = 8 * kRB;
  constexpr int kW = MmaCfg<kRB>::kWarps;
  constexpr int kT = kW * 32;
  constexpr int kRowBytes = kF16 ? kVRow16 : kD;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  WinSmem<kF16, kRB> &s = *reinterpret_cast<WinSmem<kF16, kRB> *>(smem_raw);
  const int split = blockIdx.x, b = gridDim.y - 1 - blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int hq = prm.hq;
  const int hkv = prm.hkv;
  const int group = kGroup > 0 ? kGroup : hq / hkv;
  const int kh = blockIdx.z;
  const int t0 = prm.query_start[b];
  const int t1 = prm.query_start[b + 1];
  const int ctx = prm.context_lens[b];
  const int ring_slot = kMode == kModeRing ? prm.ring_slots[b] : 0;
  const int *table = nullptr;
  if constexpr (kMode == kModePaged)
    table = prm.block_tables +
            static_cast<int64_t>(prm.table_rows != nullptr ? prm.table_rows[b] : b) * prm.table_width;
  const int tokens = t1 - t0;
  const int rows = group * tokens;
  if (tokens <= 0 || rows > kR) return;
  const int total = ctx + tokens;
  const int window = prm.window;
  const int kstart = window > 0 ? max(0, ctx - window + 1) : 0;
  const int c_lo = kstart / kMKeys;
  const int nchunks = (total + kMKeys - 1) / kMKeys - c_lo;
  const int splits = prm.splits;
  const int used = max(1, min(min(splits, nchunks), (total - kstart + prm.min_split_keys - 1) / prm.min_split_keys));
  if (split >= used) {
    if (tid < rows) {
      const int64_t i = (static_cast<int64_t>(t0 + tid / group) * hq + kh * group + tid % group) * splits + split;
      prm.partial_ml[i * 2] = -FLT_MAX;
      prm.partial_ml[i * 2 + 1] = 0.0f;
    }
    return;
  }
  const int base_chunks = nchunks / used;
  const int extra = nchunks - base_chunks * used;
  const int c0 = c_lo + split * base_chunks + min(split, extra);
  const int c_end = c0 + base_chunks + (split < extra ? 1 : 0);
  const bool has_rel = prm.rel != nullptr;
  const int extent = prm.extent;
  const int quad = (lane >> 2) & 3;
  const int idx = (lane & 3) + 4 * (lane >> 4);
  const int my_key = 8 * quad + idx;

  const int64_t row_bytes = static_cast<int64_t>(hkv) * kRowBytes;
  const int64_t ring_bytes = static_cast<int64_t>(prm.ring_rows) * row_bytes;
  const int key_step = kF16 ? 2 : 4;
  const int key0 = kF16 ? lane >> 4 : lane >> 3;
  const int64_t lane_off = static_cast<int64_t>(ring_slot) * ring_bytes + kh * kRowBytes +
                           (kF16 ? lane & 15 : lane & 7) * 16;
  uint4 kr[kF16 ? 16 : 8], vr[kF16 ? 1 : 8];
  float pks = 0.f, pvs = 0.f;
  auto issue_rows = [&](int c, const int8_t *cache, uint4 *dst, const int8_t *cache2, uint4 *dst2) {
    const int row0 = (c * kMKeys) % prm.ring_rows + key0;
    const int pos0 = c * kMKeys + key0;
    const int64_t off0 = lane_off + row0 * row_bytes;
    constexpr int kSpan = (kF16 ? 2 : 4) * ((kF16 ? 16 : 8) - 1);
    if (pos0 >= kstart && pos0 + kSpan < total && row0 + kSpan < prm.ring_rows) {
      const int64_t step = key_step * row_bytes;
#pragma unroll
      for (int i = 0; i < (kF16 ? 16 : 8); ++i) {
        dst[i] = __ldcg(reinterpret_cast<const uint4 *>(cache + off0 + i * step));
        if (cache2 != nullptr) dst2[i] = __ldcg(reinterpret_cast<const uint4 *>(cache2 + off0 + i * step));
      }
      return;
    }
#pragma unroll
    for (int i = 0; i < (kF16 ? 16 : 8); ++i) {
      const int pos = pos0 + key_step * i;
      const bool ok = pos >= kstart && pos < total;
      const int64_t off = off0 + (key_step * i) * row_bytes - (row0 + key_step * i >= prm.ring_rows ? ring_bytes : 0);
      dst[i] = make_uint4(0, 0, 0, 0);
      ldg_cg_pred(dst[i], cache + off, ok);
      if (cache2 != nullptr) {
        dst2[i] = make_uint4(0, 0, 0, 0);
        ldg_cg_pred(dst2[i], cache2 + off, ok);
      }
    }
  };
  int blk_a = 0, blk_b = 0;
  const int last_block = (total - 1) >> 4;
  auto lookup = [&](int c) {
    if constexpr (kMode == kModePaged) {
      blk_a = __ldg(table + min(2 * c, last_block));
      blk_b = __ldg(table + min(2 * c + 1, last_block));
    }
  };
  auto issue_paged = [&](int c) {
    if constexpr (kMode == kModePaged && !kF16) {
      const int64_t step = 4 * row_bytes;
      const int64_t off_a = (static_cast<int64_t>(blk_a) * 16 + key0) * row_bytes + lane_off;
      const int64_t off_b = (static_cast<int64_t>(blk_b) * 16 + key0) * row_bytes + lane_off;
      const int64_t vec = (static_cast<int64_t>(lane < 16 ? blk_a : blk_b) * 16 + (lane & 15)) * hkv + kh;
      if (c * kMKeys >= kstart && c * kMKeys + kMKeys <= total) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int64_t off = (i < 4 ? off_a : off_b) + (i & 3) * step;
          kr[i] = __ldcg(reinterpret_cast<const uint4 *>(prm.k_cache + off));
          vr[i] = __ldcg(reinterpret_cast<const uint4 *>(prm.v_cache + off));
        }
        pks = __ldcg(prm.k_scale + vec);
        pvs = __ldcg(prm.v_scale + vec);
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int pos = c * kMKeys + key0 + 4 * i;
          const bool ok = pos >= kstart && pos < total;
          const int64_t off = (i < 4 ? off_a : off_b) + (i & 3) * step;
          kr[i] = make_uint4(0, 0, 0, 0);
          vr[i] = make_uint4(0, 0, 0, 0);
          ldg_cg_pred(kr[i], prm.k_cache + off, ok);
          ldg_cg_pred(vr[i], prm.v_cache + off, ok);
        }
        const int pos = c * kMKeys + lane;
        const bool ok = pos >= kstart && pos < total;
        pks = 0.f;
        pvs = 0.f;
        ldg_f32_pred(pks, prm.k_scale + vec, ok);
        ldg_f32_pred(pvs, prm.v_scale + vec, ok);
      }
      if (c + kW < c_end) lookup(c + kW);
    }
  };
  auto issue = [&](int c) {
    if constexpr (kMode == kModePaged)
      issue_paged(c);
    else
      issue_rows(c, prm.k_cache, kr, kF16 ? nullptr : prm.v_cache, kF16 ? kr : vr);
    if constexpr (!kF16 && kMode == kModeRing) {
      const int pos = c * kMKeys + lane;
      const bool ok = pos >= kstart && pos < total;
      int row = (c * kMKeys) % prm.ring_rows + lane;
      if (row >= prm.ring_rows) row -= prm.ring_rows;
      const int64_t vec = (static_cast<int64_t>(ring_slot) * prm.ring_rows + row) * hkv + kh;
      pks = 0.f;
      pvs = 0.f;
      ldg_f32_pred(pks, prm.k_scale + vec, ok);
      ldg_f32_pred(pvs, prm.v_scale + vec, ok);
    }
    if (has_rel && ctx - (c * kMKeys + kMKeys - 1) < extent) {
      const int key = c * kMKeys + my_key;
      const int t_last = (min(rows - 1, kR - 1)) / group;
      for (int tt = 0; tt <= t_last; ++tt) {
        const int d = ctx + tt - key;
        if (d >= 0 && d < extent) prefetch_l1(prm.proj_t + static_cast<int64_t>(d) * kRel);
      }
    }
  };

  int c = c0 + warp;
  if (c < c_end) {
    lookup(c);
    issue(c);
  }
  if (tid < kR) {
    s.row_t[tid] = t0 + tid / group;
    s.row_h[tid] = kh * group + tid % group;
  }
  uint32_t qa[kRB == 1 ? kD / 2 : 1];
  if constexpr (kRB == 1) {
    const half *src = prm.q + (static_cast<int64_t>(t0 + idx / group) * hq + kh * group + idx % group) * kD;
#pragma unroll
    for (int i = 0; i < kD / 8; ++i) {
      uint4 x = make_uint4(0, 0, 0, 0);
      if (idx < rows) x = __ldg(reinterpret_cast<const uint4 *>(src) + i);
      qa[4 * i] = x.x;
      qa[4 * i + 1] = x.y;
      qa[4 * i + 2] = x.z;
      qa[4 * i + 3] = x.w;
    }
  } else {
    for (int e = tid; e < kR * (kD / 8); e += kT) {
      const int r = e / (kD / 8), part = e % (kD / 8);
      uint4 x = make_uint4(0, 0, 0, 0);
      if (r < rows)
        x = __ldg(reinterpret_cast<const uint4 *>(
                      prm.q + (static_cast<int64_t>(t0 + r / group) * hq + kh * group + r % group) * kD) +
                  part);
      *reinterpret_cast<uint4 *>(s.q + r * kMQStride + part * 8) = x;
    }
  }
  if constexpr (kRB == 1) {
    if (has_rel && tid < kR * kRel) {
      const int r = tid / kRel;
      s.rel[tid] = r < rows ? __ldg(prm.rel + (static_cast<int64_t>(t0 + r / group) * hq + kh * group + r % group) *
                                                  kRel + tid % kRel)
                            : 0.f;
    }
  } else if (has_rel) {
    for (int e = tid; e < kR * kRel; e += kT) {
      const int r = e / kRel;
      s.rel[e] = r < rows ? __ldg(prm.rel + (static_cast<int64_t>(t0 + r / group) * hq + kh * group + r % group) *
                                                kRel + e % kRel)
                          : 0.f;
    }
  }
  __syncthreads();
  if (prm.gate != nullptr && tid < 4 * rows)
    prefetch_l1(prm.gate + static_cast<int64_t>(s.row_t[tid >> 2]) * prm.gate_ld + s.row_h[tid >> 2] * kD +
                (tid & 3) * 32);
  if (prm.sink != nullptr && tid < rows)
    prefetch_l1(prm.sink + static_cast<int64_t>(s.row_t[tid]) * prm.sink_ld + s.row_h[tid]);

  MmaWarp<kRB, kF16> &w = s.u.w[warp];
  const int r0 = (idx & 1) + 4 * (idx >> 2);
  int hi[kRB][2], lo[kRB][2];
#pragma unroll
  for (int rb = 0; rb < kRB; ++rb)
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      const int r = 8 * rb + r0 + 2 * hr;
      hi[rb][hr] = r < rows ? ctx + s.row_t[r] - t0 : -1;
      lo[rb][hr] = window > 0 ? hi[rb][hr] - window + 1 : 0;
    }
  const int cbase = 2 * ((idx >> 1) & 1);
  const int vk = lane & 3;
  const int vn = 8 * quad + 4 * (lane >> 4);
  const float qk_scale = prm.qk_scale;
  float m[kRB][2], l[kRB][2];
  float o[kRB][kD / 32][8];
#pragma unroll
  for (int rb = 0; rb < kRB; ++rb) {
    m[rb][0] = m[rb][1] = -INFINITY;
    l[rb][0] = l[rb][1] = 0.f;
#pragma unroll
    for (int n = 0; n < kD / 32; ++n)
#pragma unroll
      for (int j = 0; j < 8; ++j) o[rb][n][j] = 0.f;
  }

  for (; c < c_end; c += kW) {
    if constexpr (kF16) {
#pragma unroll
      for (int i = 0; i < 16; ++i)
        *reinterpret_cast<uint4 *>(w.k + (2 * i + (lane >> 4)) * kKStride16 + (lane & 15) * 16) = kr[i];
      __syncwarp();
      issue_rows(c, prm.v_cache, kr, nullptr, kr);
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int row = 4 * i + (lane >> 3);
        *reinterpret_cast<uint4 *>(w.k + row * kMKStride + (lane & 7) * 16) = kr[i];
        *reinterpret_cast<uint4 *>(w.v + row * kMVStride + (lane & 7) * 16) = vr[i];
      }
    }
    const float ks_own = kF16 ? 1.f : pks, vs_own = kF16 ? 256.f : pvs * 256.f;
    __syncwarp();
    if constexpr (!kF16) {
      if (c + kW < c_end) issue(c + kW);
    }

    float sc[kRB][8];
    float sc2[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      sc2[j] = 0.f;
#pragma unroll
      for (int rb = 0; rb < kRB; ++rb) sc[rb][j] = 0.f;
    }
#pragma unroll
    for (int i = 0; i < (kF16 ? 16 : 8); ++i) {
      const uint4 kw = *reinterpret_cast<const uint4 *>(w.k + my_key * (kF16 ? kKStride16 : kMKStride) + i * 16);
      const uint32_t words[4] = {kw.x, kw.y, kw.z, kw.w};
#pragma unroll
      for (int e = 0; e < (kF16 ? 2 : 4); ++e) {
        const int st = (kF16 ? 2 : 4) * i + e;
        const uint32_t b0 = kF16 ? words[2 * e] : i8x2_lo(words[e]);
        const uint32_t b1 = kF16 ? words[2 * e + 1] : i8x2_hi(words[e]);
        if constexpr (kRB == 1) {
          if (e & 1)
            mma_m8n8k4(sc2, qa[2 * st], qa[2 * st + 1], b0, b1);
          else
            mma_m8n8k4(sc[0], qa[2 * st], qa[2 * st + 1], b0, b1);
        } else {
#pragma unroll
          for (int rb = 0; rb < kRB; ++rb) {
            const uint2 a = *reinterpret_cast<const uint2 *>(s.q + (8 * rb + idx) * kMQStride + 4 * st);
            mma_m8n8k4(sc[rb], a.x, a.y, b0, b1);
          }
        }
      }
    }
    if constexpr (kRB == 1) {
#pragma unroll
      for (int j = 0; j < 8; ++j) sc[0][j] += sc2[j];
    }
    const int k0 = c * kMKeys;
    const int dmin = ctx - (k0 + kMKeys - 1);
    const bool band = has_rel && dmin < extent;
    float bacc[kRB][8];
#pragma unroll
    for (int rb = 0; rb < kRB; ++rb) {
      if (band)
        bias_tile(bacc[rb], s.rel + 8 * rb * kRel, 8 * rb, rows, group, ctx, k0 + my_key, prm.proj_t, extent, idx);
      else
#pragma unroll
        for (int j = 0; j < 8; ++j) bacc[rb][j] = 0.f;
    }
    float vsc[4];
    float mx[kRB][2];
#pragma unroll
    for (int rb = 0; rb < kRB; ++rb) mx[rb][0] = mx[rb][1] = -INFINITY;
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) {
      const int col = cbase + (jj & 1) + 4 * (jj >> 1);
      const int src = 8 * quad + col;
      const float ksc = (kF16 ? ks_own : __shfl_sync(0xffffffffu, ks_own, src)) * qk_scale;
      vsc[jj] = kF16 ? vs_own : __shfl_sync(0xffffffffu, vs_own, src);
      const int key = k0 + 8 * quad + col;
#pragma unroll
      for (int rb = 0; rb < kRB; ++rb) {
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
          const int j = (jj & 1) + 2 * hr + 4 * (jj >> 1);
          float val = sc[rb][j] * ksc + bacc[rb][j];
          val = (key <= hi[rb][hr] && key >= lo[rb][hr]) ? val : -INFINITY;
          sc[rb][j] = val;
          mx[rb][hr] = fmaxf(mx[rb][hr], val);
        }
      }
    }
#pragma unroll
    for (int rb = 0; rb < kRB; ++rb) {
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) {
        float mv = mx[rb][hr];
#pragma unroll
        for (int x = 2; x <= 8; x <<= 1) mv = fmaxf(mv, __shfl_xor_sync(0xffffffffu, mv, x));
        const float nm = fmaxf(m[rb][hr], mv);
        const float alpha = m[rb][hr] == -INFINITY ? 0.f : __expf(m[rb][hr] - nm);
        const float sb = nm == -INFINITY ? 0.f : nm;
        float sum = 0.f;
#pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
          const int j = 2 * hr + 4 * pair;
          const float p0 = __expf(sc[rb][j] - sb), p1 = __expf(sc[rb][j + 1] - sb);
          sum += p0 + p1;
          *reinterpret_cast<__half2 *>(w.p + (8 * rb + r0 + 2 * hr) * kMPStride + 8 * quad + cbase + 4 * pair) =
              __floats2half2_rn(p0 * vsc[2 * pair], p1 * vsc[2 * pair + 1]);
        }
#pragma unroll
        for (int x = 2; x <= 8; x <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, x);
        l[rb][hr] = l[rb][hr] * alpha + sum;
        m[rb][hr] = nm;
#pragma unroll
        for (int n = 0; n < kD / 32; ++n) {
          o[rb][n][2 * hr] *= alpha;
          o[rb][n][2 * hr + 1] *= alpha;
          o[rb][n][2 * hr + 4] *= alpha;
          o[rb][n][2 * hr + 5] *= alpha;
        }
      }
    }
    __syncwarp();
    if constexpr (kF16) {
#pragma unroll
      for (int i = 0; i < 16; ++i) store_v16(w.k, 2 * i + (lane >> 4), lane & 15, kr[i]);
      __syncwarp();
      if (c + kW < c_end) issue(c + kW);
    }
#pragma unroll 2
    for (int st = 0; st < kMKeys / 4; ++st) {
      uint32_t vb[kD / 32][2];
      if constexpr (kF16) {
        const uint8_t *vrow = w.k + (4 * st + vk) * kVRow16 + ((2 * vn) ^ (8 * (vk & 1)));
#pragma unroll
        for (int n = 0; n < kD / 32; ++n) {
          const uint2 x = *reinterpret_cast<const uint2 *>(vrow + 64 * (n ^ (vk >> 1)));
          vb[n][0] = x.x;
          vb[n][1] = x.y;
        }
      } else {
        const uint8_t *vrow = w.v + (4 * st + vk) * kMVStride + vn;
#pragma unroll
        for (int n = 0; n < kD / 32; ++n) {
          const uint32_t wv = *reinterpret_cast<const uint32_t *>(vrow + 32 * n);
          vb[n][0] = i8x2_lo(wv);
          vb[n][1] = i8x2_hi(wv);
        }
      }
#pragma unroll
      for (int rb = 0; rb < kRB; ++rb) {
        const uint2 pa = *reinterpret_cast<const uint2 *>(w.p + (8 * rb + idx) * kMPStride + 4 * st);
#pragma unroll
        for (int n = 0; n < kD / 32; ++n) mma_rr(o[rb][n], pa.x, pa.y, vb[n][0], vb[n][1]);
      }
    }
    __syncwarp();
  }

  if ((lane & 0xE) == 0) {
#pragma unroll
    for (int rb = 0; rb < kRB; ++rb) {
      s.ml[warp][8 * rb + r0][0] = m[rb][0];
      s.ml[warp][8 * rb + r0][1] = l[rb][0];
      s.ml[warp][8 * rb + r0 + 2][0] = m[rb][1];
      s.ml[warp][8 * rb + r0 + 2][1] = l[rb][1];
    }
  }
  __syncthreads();
  if (tid < kR) {
    float mm = -INFINITY;
    for (int sb = 0; sb < kW; ++sb) mm = fmaxf(mm, s.ml[sb][tid][0]);
    float ll = 0.f;
    for (int sb = 0; sb < kW; ++sb) {
      const float mw = s.ml[sb][tid][0];
      if (mw != -INFINITY) ll += s.ml[sb][tid][1] * __expf(mw - mm);
    }
    s.row_m[tid] = mm;
    s.row_l[tid] = ll;
  }
  {
    float *tile = s.u.o + warp * kR * kD;
#pragma unroll
    for (int rb = 0; rb < kRB; ++rb) {
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) {
        const int row = 8 * rb + r0 + 2 * hr;
        float mm = -INFINITY;
        for (int sb = 0; sb < kW; ++sb) mm = fmaxf(mm, s.ml[sb][row][0]);
        const float mv = m[rb][hr];
        const float wgt = mv == -INFINITY ? 0.f : __expf(mv - mm);
        if (row >= rows) continue;
#pragma unroll
        for (int n = 0; n < kD / 32; ++n) {
#pragma unroll
          for (int jc = 0; jc < 4; ++jc) {
            const int j = (jc & 1) + 2 * hr + 4 * (jc >> 1);
            const int col = 32 * n + 8 * quad + (jc & 1) + cbase + 4 * (jc >> 1);
            tile[row * kD + col] = o[rb][n][j] * wgt;
          }
        }
      }
    }
  }
  __syncthreads();
  const auto osum = [&](int r, int d) {
    float acc = 0.f;
    for (int sb = 0; sb < kW; ++sb) acc += s.u.o[(sb * kR + r) * kD + d];
    return acc;
  };
  constexpr float kInv256 = 1.f / 256.f;
  if (used == 1) {
    for (int e = tid; e < rows * kD; e += kT) {
      const int r = e >> 7, d = e & 127;
      const int t = s.row_t[r], h = s.row_h[r];
      const float mm = s.row_m[r], ll = s.row_l[r];
      float top = mm, denom = ll;
      if (prm.sink != nullptr) {
        const float sk = __half2float(prm.sink[static_cast<int64_t>(t) * prm.sink_ld + h]);
        top = fmaxf(mm, sk);
        denom = (mm == -INFINITY ? 0.f : ll * __expf(mm - top)) + __expf(sk - top);
      }
      const float f = denom > 0.f && mm != -INFINITY ? __expf(mm - top) / denom * kInv256 : 0.f;
      float a = __half2float(__float2half_rn(osum(r, d) * f));
      if (prm.gate != nullptr) {
        const float g = __half2float(prm.gate[static_cast<int64_t>(t) * prm.gate_ld + h * kD + d]);
        a = a / (1.0f + __expf(-g));
      }
      prm.out[(static_cast<int64_t>(t) * hq + h) * kD + d] = __float2half_rn(a);
    }
    return;
  }
  for (int e = tid; e < rows * kD; e += kT) {
    const int r = e >> 7, d = e & 127;
    prm.partial_o[((static_cast<int64_t>(s.row_t[r]) * hq + s.row_h[r]) * splits + split) * kD + d] =
        osum(r, d) * kInv256;
  }
  if (tid < rows) {
    const float ll = s.row_l[tid];
    const int64_t i = (static_cast<int64_t>(s.row_t[tid]) * hq + s.row_h[tid]) * splits + split;
    prm.partial_ml[i * 2] = ll > 0.f ? s.row_m[tid] : -FLT_MAX;
    prm.partial_ml[i * 2 + 1] = ll;
  }
  if (last_split_once(prm, b, kh, used, &s.last)) {
    if (used <= 8)
      merge_rows<8>(prm, s, rows, used);
    else if (used <= kWinMaxUsed)
      merge_rows<kWinMaxUsed>(prm, s, rows, used);
    else
      merge_splits(prm, kh, 1, t0, rows, group, used, s.u.o);
  }
}

/*
 * inkling_group_kernel<kG>: the attention for up to 8 * kG rows per (sequence, KV head) (verify steps of 3 to 21
 * tokens with 3 query heads per KV head) on mma.m8n8k4. A block of 8 warps holds 8 / kG groups of kG warps; a
 * group works on one KV head and a share of the split's 32-key chunks, and its warp w owns rows 8 w .. 8 w + 7
 * (Q in registers as A fragments, P V accumulators, row statistics), as the warps of inkling_mma_kernel<1> do. The
 * group loads each chunk together one chunk ahead (8 lanes per 128-byte key row) and stores it to a double buffer
 * of the group: K converted to exact FP16 integers at row rho(key) (so that the readback of a lane's key row is
 * free of bank conflicts), V as INT8, and the scales; one named barrier per chunk. Each warp then reads its key's
 * K row for the B fragments, and V bytes for O += P V. Warps whose rows are all past the step's rows only load.
 */
constexpr int kGKStride = kD + 8;
constexpr int kGVStride = 160;

template <int kG, bool kF16 = false>
struct GroupCfg {
  static constexpr int kGroups = 8 / kG;
  static constexpr int kPieces = kF16 ? kD / 8 : kD / 16;
  static constexpr int kUnits = 2 * kMKeys * kPieces / (kG * 32);
};

template <bool kF16>
struct GroupBuf {
  alignas(16) half k[kMKeys * kGKStride];
  alignas(16) uint8_t v[kMKeys * (kF16 ? kVRow16 : kGVStride)];
  float ks[kMKeys];
  float vs[kMKeys];
};

template <int kG, bool kF16>
struct GroupSmem {
  static constexpr int kGroups = GroupCfg<kG>::kGroups;
  static constexpr int kR = 8 * kG;
  alignas(16) float rel[kGroups * kR * kRel];
  union {
    GroupBuf<kF16> buf[kGroups][2];
    float o[kGroups * kR * kD];
  } u;
  alignas(16) half p[8][8 * kMPStride];
  float ml[8][8][2];
  float row_m[kGroups * kR];
  float row_l[kGroups * kR];
  int last;
};

__device__ __forceinline__ int group_key_row(int key) {
  return (key & 3) | ((key >> 3) << 2) | (((key >> 2) & 1) << 4);
}

template <int kG, int kMode, bool kF16, bool kCanon = false>
__global__ void __launch_bounds__(256, 1) inkling_group_kernel(const AttnParams prm) {
  constexpr int kGroups = GroupCfg<kG>::kGroups;
  constexpr int kU = GroupCfg<kG, kF16>::kUnits;
  constexpr int kP = GroupCfg<kG, kF16>::kPieces;
  constexpr int kR = 8 * kG;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  GroupSmem<kG, kF16> &s = *reinterpret_cast<GroupSmem<kG, kF16> *>(smem_raw);
  const int split = blockIdx.x, b = gridDim.y - 1 - blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int hq = prm.hq, hkv = prm.hkv;
  const int group = hq / hkv;
  const int hpb = prm.heads_per_block;
  const int kh0 = blockIdx.z * hpb;
  const int grp = warp / kG, gw = warp % kG, gl = gw * 32 + lane;
  const int nsub = kGroups / hpb;
  const int local = grp % hpb, sub = grp / hpb;
  const int kh = kh0 + local;
  const int t0 = prm.query_start[b];
  const int tokens = prm.query_start[b + 1] - t0;
  const int rows = group * tokens;
  if (tokens <= 0 || rows > kR) return;
  const bool compute = 8 * gw < rows;
  const int ctx = prm.context_lens[b];
  const int total = ctx + tokens;
  const int window = prm.window;
  const int kstart = window > 0 ? max(0, ctx - window + 1) : 0;
  const int c_lo = kstart / kMKeys;
  const int nchunks = (total + kMKeys - 1) / kMKeys - c_lo;
  const int splits = prm.splits;
  CanonSplit cs{};
  int used, c0, c_end;
  int canon_sc = 0, canon_lo = 0, canon_nb = 1, s_rel = 0;
  auto canon_range = [&](int s, int &first, int &end) {
    const int sp = canon_lo + s;
    first = max(c_lo, sp * canon_sc);
    end = min(c_lo + nchunks, (sp + 1) * canon_sc);
    first += (first ^ sub) & 1;
  };
  if constexpr (kCanon) {
    cs = canon_split(prm, ctx, tokens, 1);
    if (!cs.works) return;
    used = cs.cls ? cs.used1 : cs.used0;
    canon_sc = cs.cls ? cs.sc_first : cs.sc_last;
    canon_lo = cs.cls ? cs.s_lo1 : cs.s_lo0;
    canon_nb = gridDim.x / 2;
    cs.arrivals = min(canon_nb, cs.used0) + min(canon_nb, cs.used1);
    s_rel = cs.block;
    canon_range(s_rel, c0, c_end);
  } else {
    used = max(1, min(min(splits, nchunks), (total - kstart + prm.min_split_keys - 1) / prm.min_split_keys));
    const int all_rows = hpb * rows;
    auto pidx = [&](int head, int r) {
      return (static_cast<int64_t>(t0 + r / group) * hq + head * group + r % group) * splits + split;
    };
    if (split >= used) {
      if (prm.partial_ml != nullptr) {
        for (int e = tid; e < all_rows; e += 256) {
          prm.partial_ml[pidx(kh0 + e / rows, e % rows) * 2] = -FLT_MAX;
          prm.partial_ml[pidx(kh0 + e / rows, e % rows) * 2 + 1] = 0.0f;
        }
      }
      return;
    }
    const int base_chunks = nchunks / used;
    const int extra = nchunks - base_chunks * used;
    c0 = c_lo + split * base_chunks + min(split, extra);
    c_end = c0 + base_chunks + (split < extra ? 1 : 0);
    c0 += sub;
  }
  const int all_rows = hpb * rows;
  auto pidx = [&](int head, int r) {
    return (static_cast<int64_t>(t0 + r / group) * hq + head * group + r % group) * splits + split;
  };
  const bool has_rel = prm.rel != nullptr;
  const int extent = prm.extent;

  int ring_slot = 0, cstart = 0x7fffffff, crow = 0;
  const int *table = nullptr;
  int last_block = 0;
  if constexpr (kMode == kModePaged) {
    table = prm.block_tables +
            static_cast<int64_t>(prm.table_rows != nullptr ? prm.table_rows[b] : b) * prm.table_width;
    last_block = (total - 1) >> prm.block_shift;
  } else {
    ring_slot = prm.ring_slots[b];
    if constexpr (kMode == kModeChunk) {
      cstart = prm.chunk_start[b];
      crow = prm.chunk_row[b];
    }
  }
  uint4 pu[kU];
  float psc = 0.f;
  auto unit_key = [&](int i) { return ((gl + i * kG * 32) % (kMKeys * kP)) / kP; };
  auto load = [&](int c) {
    const int ring_base = kMode == kModePaged ? 0 : (c * kMKeys) % prm.ring_rows;
#pragma unroll
    for (int i = 0; i < kU; ++i) {
      const int e = gl + i * kG * 32;
      const bool is_v = e >= kMKeys * kP;
      const int key = unit_key(i);
      const int pos = c * kMKeys + key;
      const bool ok = pos >= kstart && pos < total;
      int blk = 0;
      if constexpr (kMode == kModePaged) blk = __ldg(table + min(pos >> prm.block_shift, last_block));
      bool from_chunk;
      const int64_t vec =
          key_row(prm, kMode, pos, key, blk, ring_slot, ring_base, cstart, crow, from_chunk) * hkv + kh;
      const int8_t *base = is_v ? (from_chunk ? prm.v_chunk : prm.v_cache) : (from_chunk ? prm.k_chunk : prm.k_cache);
      pu[i] = make_uint4(0, 0, 0, 0);
      ldg_cg_pred(pu[i], base + vec * (kF16 ? kVRow16 : kD) + (e % kP) * 16, ok);
    }
    psc = 0.f;
    if (!kF16 && gl < 2 * kMKeys) {
      const int key = gl % kMKeys;
      const int pos = c * kMKeys + key;
      const bool ok = pos >= kstart && pos < total;
      int blk = 0;
      if constexpr (kMode == kModePaged) blk = __ldg(table + min(pos >> prm.block_shift, last_block));
      bool from_chunk;
      const int64_t vec =
          key_row(prm, kMode, pos, key, blk, ring_slot, ring_base, cstart, crow, from_chunk) * hkv + kh;
      const float *sp = gl < kMKeys ? (from_chunk ? prm.k_chunk_scale : prm.k_scale)
                                    : (from_chunk ? prm.v_chunk_scale : prm.v_scale);
      ldg_f32_pred(psc, sp + vec, ok);
    }
  };
  auto store = [&](GroupBuf<kF16> &buf) {
#pragma unroll
    for (int i = 0; i < kU; ++i) {
      const int e = gl + i * kG * 32;
      const int key = unit_key(i);
      const int part = e % kP;
      if constexpr (kF16) {
        if (e < kMKeys * kP)
          *reinterpret_cast<uint4 *>(buf.k + group_key_row(key) * kGKStride + part * 8) = pu[i];
        else
          store_v16(buf.v, key, part, pu[i]);
        continue;
      }
      if (e < kMKeys * kP) {
        uint4 lo, hi;
        lo.x = i8x2_lo(pu[i].x);
        lo.y = i8x2_hi(pu[i].x);
        lo.z = i8x2_lo(pu[i].y);
        lo.w = i8x2_hi(pu[i].y);
        hi.x = i8x2_lo(pu[i].z);
        hi.y = i8x2_hi(pu[i].z);
        hi.z = i8x2_lo(pu[i].w);
        hi.w = i8x2_hi(pu[i].w);
        uint4 *dst = reinterpret_cast<uint4 *>(buf.k + group_key_row(key) * kGKStride + part * 16);
        dst[0] = lo;
        dst[1] = hi;
      } else {
        *reinterpret_cast<uint4 *>(buf.v + key * kGVStride + part * 16) = pu[i];
      }
    }
    if constexpr (!kF16) {
      if (gl < kMKeys)
        buf.ks[gl] = psc;
      else if (gl < 2 * kMKeys)
        buf.vs[gl - kMKeys] = psc * 256.f;
    }
  };
  auto group_sync = [&]() { asm volatile("bar.sync %0, %1;" ::"r"(1 + grp), "r"(kG * 32) : "memory"); };

  const int quad = (lane >> 2) & 3;
  const int idx = (lane & 3) + 4 * (lane >> 4);
  const int my_key = 8 * quad + idx;
  const int rb = gw;
  uint32_t qa[kD / 2];
  {
    const int r = 8 * rb + idx;
    const half *src = prm.q + (static_cast<int64_t>(t0 + r / group) * hq + kh * group + r % group) * kD;
#pragma unroll
    for (int i = 0; i < kD / 8; ++i) {
      uint4 x = make_uint4(0, 0, 0, 0);
      if (r < rows) x = __ldg(reinterpret_cast<const uint4 *>(src) + i);
      qa[4 * i] = x.x;
      qa[4 * i + 1] = x.y;
      qa[4 * i + 2] = x.z;
      qa[4 * i + 3] = x.w;
    }
  }
  if (has_rel) {
    for (int e = tid; e < hpb * kR * kRel; e += 256) {
      const int head = kh0 + e / (kR * kRel), r = (e / kRel) % kR;
      s.rel[e] = r < rows ? __ldg(prm.rel + (static_cast<int64_t>(t0 + r / group) * hq + head * group + r % group) *
                                                kRel + e % kRel)
                          : 0.f;
    }
  }
  int c = c0;
  if (c < c_end) {
    load(c);
    store(s.u.buf[grp][0]);
    if (c + nsub < c_end) load(c + nsub);
  }
  __syncthreads();

  const float *rel_rows = s.rel + local * kR * kRel;
  half *pw = s.p[warp];
  const int r0 = (idx & 1) + 4 * (idx >> 2);
  int hi[2], lo[2];
#pragma unroll
  for (int hr = 0; hr < 2; ++hr) {
    const int r = 8 * rb + r0 + 2 * hr;
    bool in = r < rows;
    if constexpr (kCanon) in = in && canon_class(prm, cs, ctx + r / group) == cs.cls;
    hi[hr] = in ? ctx + r / group : -1;
    lo[hr] = window > 0 ? hi[hr] - window + 1 : 0;
  }
  const int cbase = 2 * ((idx >> 1) & 1);
  const int vk = lane & 3;
  const int vn = 8 * quad + 4 * (lane >> 4);
  const float qk_scale = prm.qk_scale;
  for (;;) {
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
  float o[kD / 32][8];
#pragma unroll
  for (int n = 0; n < kD / 32; ++n)
#pragma unroll
    for (int j = 0; j < 8; ++j) o[n][j] = 0.f;

  for (int it = 0; c < c_end; c += nsub, ++it) {
    GroupBuf<kF16> &buf = s.u.buf[grp][it & 1];
    if (it > 0) group_sync();
    if (c + nsub < c_end) {
      store(s.u.buf[grp][(it + 1) & 1]);
      if (c + 2 * nsub < c_end) load(c + 2 * nsub);
    }
    if (!compute) continue;
    float sc[8], sc2[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      sc[j] = 0.f;
      sc2[j] = 0.f;
    }
    const half *krow = buf.k + group_key_row(my_key) * kGKStride;
#pragma unroll
    for (int i = 0; i < kD / 8; ++i) {
      const uint4 kw = *reinterpret_cast<const uint4 *>(krow + i * 8);
      mma_m8n8k4(sc, qa[4 * i], qa[4 * i + 1], kw.x, kw.y);
      mma_m8n8k4(sc2, qa[4 * i + 2], qa[4 * i + 3], kw.z, kw.w);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) sc[j] += sc2[j];
    const int k0 = c * kMKeys;
    const int dmin = ctx - (k0 + kMKeys - 1);
    const bool band = has_rel && dmin < extent;
    float bacc[8];
    if (band)
      bias_tile(bacc, rel_rows + 8 * rb * kRel, 8 * rb, rows, group, ctx, k0 + my_key, prm.proj_t, extent, idx);
    else
#pragma unroll
      for (int j = 0; j < 8; ++j) bacc[j] = 0.f;
    float vsc[4];
    float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) {
      const int col = cbase + (jj & 1) + 4 * (jj >> 1);
      const int kc = 8 * quad + col;
      const float ksc = kF16 ? qk_scale : buf.ks[kc] * qk_scale;
      vsc[jj] = kF16 ? 256.f : buf.vs[kc];
      const int key = k0 + kc;
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) {
        const int j = (jj & 1) + 2 * hr + 4 * (jj >> 1);
        float val = sc[j] * ksc + bacc[j];
        val = (key <= hi[hr] && key >= lo[hr]) ? val : -INFINITY;
        sc[j] = val;
        mx[hr] = fmaxf(mx[hr], val);
      }
    }
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      float mv = mx[hr];
#pragma unroll
      for (int x = 2; x <= 8; x <<= 1) mv = fmaxf(mv, __shfl_xor_sync(0xffffffffu, mv, x));
      const float nm = fmaxf(m[hr], mv);
      const float alpha = m[hr] == -INFINITY ? 0.f : __expf(m[hr] - nm);
      const float sb = nm == -INFINITY ? 0.f : nm;
      float sum = 0.f;
#pragma unroll
      for (int pair = 0; pair < 2; ++pair) {
        const int j = 2 * hr + 4 * pair;
        const float p0 = __expf(sc[j] - sb), p1 = __expf(sc[j + 1] - sb);
        sum += p0 + p1;
        *reinterpret_cast<__half2 *>(pw + (r0 + 2 * hr) * kMPStride + 8 * quad + cbase + 4 * pair) =
            __floats2half2_rn(p0 * vsc[2 * pair], p1 * vsc[2 * pair + 1]);
      }
#pragma unroll
      for (int x = 2; x <= 8; x <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, x);
      l[hr] = l[hr] * alpha + sum;
      m[hr] = nm;
#pragma unroll
      for (int n = 0; n < kD / 32; ++n) {
        o[n][2 * hr] *= alpha;
        o[n][2 * hr + 1] *= alpha;
        o[n][2 * hr + 4] *= alpha;
        o[n][2 * hr + 5] *= alpha;
      }
    }
    __syncwarp();
#pragma unroll 2
    for (int st = 0; st < kMKeys / 4; ++st) {
      const uint2 pa = *reinterpret_cast<const uint2 *>(pw + idx * kMPStride + 4 * st);
      if constexpr (kF16) {
        const uint8_t *vrow = buf.v + (4 * st + vk) * kVRow16 + ((2 * vn) ^ (8 * (vk & 1)));
#pragma unroll
        for (int n = 0; n < kD / 32; ++n) {
          const uint2 x = *reinterpret_cast<const uint2 *>(vrow + 64 * (n ^ (vk >> 1)));
          mma_rr(o[n], pa.x, pa.y, x.x, x.y);
        }
      } else {
        const uint8_t *vrow = buf.v + (4 * st + vk) * kGVStride + vn;
#pragma unroll
        for (int n = 0; n < kD / 32; ++n) {
          const uint32_t wv = *reinterpret_cast<const uint32_t *>(vrow + 32 * n);
          mma_rr(o[n], pa.x, pa.y, i8x2_lo(wv), i8x2_hi(wv));
        }
      }
    }
    __syncwarp();
  }

  int next_c0 = 0, next_end = 0;
  const bool next_range = kCanon && s_rel + canon_nb < used;
  if (next_range) {
    canon_range(s_rel + canon_nb, next_c0, next_end);
    if (next_c0 < next_end) load(next_c0);
  }
  if ((lane & 0xE) == 0) {
    s.ml[warp][r0][0] = m[0];
    s.ml[warp][r0][1] = l[0];
    s.ml[warp][r0 + 2][0] = m[1];
    s.ml[warp][r0 + 2][1] = l[1];
  }
  __syncthreads();
  if (tid < hpb * kR) {
    const int head = tid / kR, r = tid % kR, w8 = r / 8;
    float mm = -INFINITY;
    for (int sb = 0; sb < nsub; ++sb) mm = fmaxf(mm, s.ml[(sb * hpb + head) * kG + w8][r % 8][0]);
    float ll = 0.f;
    for (int sb = 0; sb < nsub; ++sb) {
      const float mw = s.ml[(sb * hpb + head) * kG + w8][r % 8][0];
      if (mw != -INFINITY) ll += s.ml[(sb * hpb + head) * kG + w8][r % 8][1] * __expf(mw - mm);
    }
    s.row_m[tid] = mm;
    s.row_l[tid] = ll;
  }
  __syncthreads();
  if (compute) {
    float *tile = s.u.o + grp * kR * kD;
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      const int row = 8 * rb + r0 + 2 * hr;
      const float wgt = m[hr] == -INFINITY ? 0.f : __expf(m[hr] - s.row_m[local * kR + row]);
      if (row >= rows) continue;
#pragma unroll
      for (int n = 0; n < kD / 32; ++n) {
#pragma unroll
        for (int jc = 0; jc < 4; ++jc) {
          const int j = (jc & 1) + 2 * hr + 4 * (jc >> 1);
          const int col = 32 * n + 8 * quad + (jc & 1) + cbase + 4 * (jc >> 1);
          tile[row * kD + col] = o[n][j] * wgt;
        }
      }
    }
  }
  __syncthreads();
  const auto osum = [&](int head, int r, int d) {
    float acc = 0.f;
    for (int sb = 0; sb < nsub; ++sb) acc += s.u.o[((sb * hpb + head) * kR + r) * kD + d];
    return acc;
  };
  if constexpr (kCanon) {
    __syncthreads();
    if (cs.direct) {
      canon_end(prm, cs, b, kh, t0, rows, group, ctx, 1, kR, s.row_m, s.row_l, osum,
                reinterpret_cast<float *>(&s.u.buf[0][0]), &s.last);
      return;
    }
    const int entries = prm.splits / 2;
    for (int e = tid; e < rows * kD; e += 256) {
      const int r = e / kD, d = e % kD;
      const int64_t i = (static_cast<int64_t>(t0 + r / group) * hq + kh * group + r % group) * prm.splits +
                        cs.cls * entries + s_rel;
      prm.partial_o[i * kD + d] = osum(0, r, d) * (1.f / 256.f);
    }
    for (int r = tid; r < rows; r += 256) {
      const int64_t i = (static_cast<int64_t>(t0 + r / group) * hq + kh * group + r % group) * prm.splits +
                        cs.cls * entries + s_rel;
      const float ll = s.row_l[r];
      prm.partial_ml[i * 2] = ll > 0.0f ? s.row_m[r] : -FLT_MAX;
      prm.partial_ml[i * 2 + 1] = ll;
    }
    if (!next_range) break;
    __syncthreads();
    s_rel += canon_nb;
    c = c0 = next_c0;
    c_end = next_end;
    if (c < c_end) {
      store(s.u.buf[grp][0]);
      if (c + nsub < c_end) load(c + nsub);
    }
    __syncthreads();
    continue;
  }
  constexpr float kInv256 = 1.f / 256.f;
  const bool direct = prm.partial_o == nullptr || (prm.counters != nullptr && used == 1);
  if (direct) {
    for (int e = tid; e < all_rows * kD; e += 256) {
      const int head = e / (rows * kD), r = (e / kD) % rows, d = e % kD;
      const int t = t0 + r / group, h = (kh0 + head) * group + r % group;
      const float mm = s.row_m[head * kR + r], ll = s.row_l[head * kR + r];
      float top = mm, denom = ll;
      if (prm.sink != nullptr) {
        const float sk = __half2float(prm.sink[static_cast<int64_t>(t) * prm.sink_ld + h]);
        top = fmaxf(mm, sk);
        denom = (mm == -INFINITY ? 0.f : ll * __expf(mm - top)) + __expf(sk - top);
      }
      const float f = denom > 0.f && mm != -INFINITY ? __expf(mm - top) / denom * kInv256 : 0.f;
      float a = __half2float(__float2half_rn(osum(head, r, d) * f));
      if (prm.gate != nullptr) {
        const float g = __half2float(prm.gate[static_cast<int64_t>(t) * prm.gate_ld + h * kD + d]);
        a = a / (1.0f + __expf(-g));
      }
      prm.out[(static_cast<int64_t>(t) * hq + h) * kD + d] = __float2half_rn(a);
    }
    return;
  }
  for (int e = tid; e < all_rows * kD; e += 256) {
    const int head = e / (rows * kD), r = (e / kD) % rows, d = e % kD;
    prm.partial_o[pidx(kh0 + head, r) * kD + d] = osum(head, r, d) * kInv256;
  }
  if (tid < all_rows) {
    const int head = tid / rows, r = tid % rows;
    const float ll = s.row_l[head * kR + r];
    prm.partial_ml[pidx(kh0 + head, r) * 2] = ll > 0.f ? s.row_m[head * kR + r] : -FLT_MAX;
    prm.partial_ml[pidx(kh0 + head, r) * 2 + 1] = ll;
  }
  if (prm.counters != nullptr && last_split(prm, b, blockIdx.z, used, &s.last))
    merge_splits(prm, kh0, hpb, t0, rows, group, used, s.u.o);
  return;
  }
  if constexpr (kCanon) {
    if (last_split(prm, b, kh, cs.arrivals, &s.last))
      merge_canon(prm, cs, kh, t0, rows, group, ctx, reinterpret_cast<float *>(&s.u.buf[0][0]));
  }
}

__global__ void __launch_bounds__(kD) inkling_combine_kernel(half *out, const float *partial_o,
                                                             const float *partial_ml, const half *sink, int sink_ld,
                                                             const half *gate, int gate_ld, int hq, int splits) {
  const int t = blockIdx.x;
  const int head = blockIdx.y;
  const int d = threadIdx.x;
  const int64_t base = (static_cast<int64_t>(t) * hq + head) * splits;
  float m = -FLT_MAX;
  for (int sp = 0; sp < splits; ++sp) m = fmaxf(m, partial_ml[(base + sp) * 2]);
  float sk = -FLT_MAX;
  if (sink != nullptr) {
    sk = __half2float(sink[static_cast<int64_t>(t) * sink_ld + head]);
    m = fmaxf(m, sk);
  }
  float l = sink != nullptr ? expf(sk - m) : 0.0f, o = 0.0f;
  for (int sp = 0; sp < splits; ++sp) {
    const float ms = partial_ml[(base + sp) * 2];
    if (ms == -FLT_MAX) continue;
    const float w = expf(ms - m);
    l += partial_ml[(base + sp) * 2 + 1] * w;
    o += partial_o[(base + sp) * kD + d] * w;
  }
  float a = __half2float(__float2half_rn(l > 0.0f ? o / l : 0.0f));
  if (gate != nullptr) a = a / (1.0f + expf(-__half2float(gate[static_cast<int64_t>(t) * gate_ld + head * kD + d])));
  out[(static_cast<int64_t>(t) * hq + head) * kD + d] = __float2half_rn(a);
}

struct PrepParams {
  half *q_out;
  float *rel_out;
  const half *q_raw;
  int q_ld;
  const half *r_raw;
  int r_ld;
  const half *k_in;
  int k_ld;
  const half *v_in;
  int v_ld;
  const half *k_taps;
  int k_taps_ld;
  const half *v_taps;
  int v_taps_ld;
  const float *q_scale;
  const float *r_scale;
  const float *k_conv;
  const float *v_conv;
  half *k_state;
  half *v_state;
  void *k_cache;
  void *v_cache;
  float *k_cache_scale;
  float *v_cache_scale;
  const int *kv_rows;
  int kv_ring;
  const int *query_start;
  const int *context_lens;
  const int *state_slots;
  int num_seqs;
  int tokens;
  int per_sequence;
  int commit;
  int hq;
  int hkv;
  float log_alpha;
  float log_floor;
  float q_clip;
  float r_clip;
  float k_clip;
  float v_eps;
};

constexpr int kPrepThreads = 256;

__device__ void prep_kv(const PrepParams &prm, int job, float *red) {
  const int head = job % prm.hkv;
  const int unit = job / prm.hkv;
  int b, r0, r1;
  if (prm.per_sequence) {
    b = unit;
    r0 = prm.query_start[b];
    r1 = prm.query_start[b + 1];
  } else {
    r0 = unit;
    r1 = unit + 1;
    b = sequence_of(prm.query_start, prm.num_seqs, unit);
  }
  if (r1 <= r0) return;
  const int tid = threadIdx.x;
  const int is_v = tid >> 7;
  const int c = tid & (kD - 1);
  const int warp = tid >> 5, lane = tid & 31;
  const int channels = prm.hkv * kD;
  const int chan = head * kD + c;
  const int s0 = prm.query_start[b];
  const bool fresh = prm.context_lens[b] == 0;
  const half *in = is_v ? prm.v_in : prm.k_in;
  const int ld = is_v ? prm.v_ld : prm.k_ld;
  const half *taps = is_v ? prm.v_taps : prm.k_taps;
  const int taps_ld = is_v ? prm.v_taps_ld : prm.k_taps_ld;
  const float *wc = (is_v ? prm.v_conv : prm.k_conv) + static_cast<int64_t>(chan) * kTaps;
  half *state =
      (is_v ? prm.v_state : prm.k_state) + (static_cast<int64_t>(prm.state_slots[b]) * channels + chan) * kHist;
  void *cache = is_v ? prm.v_cache : prm.k_cache;
  float *cache_scale = is_v ? prm.v_cache_scale : prm.k_cache_scale;
  const float divisor = taps != nullptr ? 3.0f : 2.2360679774997896f;
  const bool fp16 = prm.k_cache_scale == nullptr;
  float w[kTaps];
#pragma unroll
  for (int j = 0; j < kTaps; ++j) w[j] = wc[j];
  auto input_at = [&](int row) -> float {
    if (row >= s0) return __half2float(in[static_cast<int64_t>(row) * ld + chan]);
    return fresh ? 0.0f : __half2float(state[kHist - (s0 - row)]);
  };
  float x1 = input_at(r0 - 1), x2 = input_at(r0 - 2), x3 = input_at(r0 - 3);
  for (int row = r0; row < r1; ++row) {
    const float x0 = __half2float(in[static_cast<int64_t>(row) * ld + chan]);
    float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    if (taps != nullptr) {
      const half *tp = taps + static_cast<int64_t>(row) * taps_ld + head * kTaps;
      w0 += __half2float(tp[0]);
      w1 += __half2float(tp[1]);
      w2 += __half2float(tp[2]);
      w3 += __half2float(tp[3]);
    }
    const float y = ((w0 * x0 + w1 * x1) + w2 * x2) + w3 * x3;
    const float out = (y + x0) / divisor;
    const int half_red = fp16 ? 8 * (row & 1) : 0;
    float ss = warp_sum(out * out);
    if (lane == 0) red[half_red + warp] = ss;
    __syncthreads();
    ss = red[half_red + is_v * 4] + red[half_red + is_v * 4 + 1] + red[half_red + is_v * 4 + 2] +
         red[half_red + is_v * 4 + 3];
    const float factor = is_v ? rsqrtf(ss / kD + prm.v_eps) : fminf(1.0f, prm.k_clip / (sqrtf(ss) + 1e-6f));
    const float val = out * factor;
    int64_t kv_row = row;
    if (prm.kv_rows != nullptr)
      kv_row = prm.kv_rows[row];
    else if (prm.kv_ring > 0)
      kv_row = static_cast<int64_t>(prm.state_slots[b]) * prm.kv_ring + (prm.context_lens[b] + row - s0) % prm.kv_ring;
    const int64_t vec = kv_row * prm.hkv + head;
    if (fp16) {
      static_cast<half *>(cache)[vec * kD + c] = __float2half_rn(val);
    } else {
      float amax = fabsf(val);
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
      if (lane == 0) red[8 + warp] = amax;
      __syncthreads();
      amax = fmaxf(fmaxf(red[8 + is_v * 4], red[8 + is_v * 4 + 1]),
                   fmaxf(red[8 + is_v * 4 + 2], red[8 + is_v * 4 + 3]));
      const float scale = amax / 127.0f;
      const float q8 = scale > 0.0f ? fminf(fmaxf(rintf(val / scale), -127.0f), 127.0f) : 0.0f;
      static_cast<int8_t *>(cache)[vec * kD + c] = static_cast<int8_t>(q8);
      if (c == 0) cache_scale[vec] = scale;
    }
    x3 = x2;
    x2 = x1;
    x1 = x0;
  }
  if (prm.per_sequence && prm.commit) {
    state[0] = __float2half_rn(x3);
    state[1] = __float2half_rn(x2);
    state[2] = __float2half_rn(x1);
  }
}

__device__ void prep_q(const PrepParams &prm, int t) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int b = sequence_of(prm.query_start, prm.num_seqs, t);
  const int pos = prm.context_lens[b] + t - prm.query_start[b];
  const float tau = prm.log_floor > 0.0f
                        ? 1.0f + prm.log_alpha * logf(fmaxf((static_cast<float>(pos) + 1.0f) / prm.log_floor, 1.0f))
                        : 1.0f;
  for (int h = warp; h < prm.hq; h += kPrepThreads / 32) {
    const half2 *src = reinterpret_cast<const half2 *>(prm.q_raw + static_cast<int64_t>(t) * prm.q_ld + h * kD);
    const float *sc = prm.q_scale + h * kD + lane * 4;
    const float2 a = __half22float2(src[lane * 2]);
    const float2 bb = __half22float2(src[lane * 2 + 1]);
    float f[4] = {a.x * sc[0], a.y * sc[1], bb.x * sc[2], bb.y * sc[3]};
    const float ss = warp_sum(f[0] * f[0] + f[1] * f[1] + f[2] * f[2] + f[3] * f[3]);
    const float factor = fminf(1.0f, prm.q_clip / (sqrtf(ss) + 1e-6f));
    half2 *dst = reinterpret_cast<half2 *>(prm.q_out + (static_cast<int64_t>(t) * prm.hq + h) * kD + lane * 4);
    dst[0] = __floats2half2_rn(f[0] * factor * tau, f[1] * factor * tau);
    dst[1] = __floats2half2_rn(f[2] * factor * tau, f[3] * factor * tau);
    float g = 0.0f;
    if (lane < kRel)
      g = __half2float(prm.r_raw[static_cast<int64_t>(t) * prm.r_ld + h * kRel + lane]) * prm.r_scale[h * kRel + lane];
    const float rs = warp_sum(g * g);
    const float rf = fminf(1.0f, prm.r_clip / (sqrtf(rs) + 1e-6f));
    if (lane < kRel) prm.rel_out[(static_cast<int64_t>(t) * prm.hq + h) * kRel + lane] = g * rf * tau;
  }
}

__global__ void __launch_bounds__(kPrepThreads) inkling_prep_kernel(const PrepParams prm, int kv_jobs) {
  __shared__ float red[16];
  if (static_cast<int>(blockIdx.x) < kv_jobs)
    prep_kv(prm, blockIdx.x, red);
  else
    prep_q(prm, blockIdx.x - kv_jobs);
}

constexpr int kConvThreads = 256;

template <typename Out>
__global__ void __launch_bounds__(kConvThreads) inkling_short_conv_kernel(
    Out *out, int out_ld, const Out *add, int add_ld, const half *x, int ld, const float *weight, half *state,
    const int *query_start, const int *context_lens, const int *state_slots, int num_seqs, int channels,
    int per_sequence, int commit, float divisor) {
  const int c = blockIdx.x * kConvThreads + threadIdx.x;
  if (c >= channels) return;
  const int unit = blockIdx.y;
  int b, r0, r1;
  if (per_sequence) {
    b = unit;
    r0 = query_start[b];
    r1 = query_start[b + 1];
  } else {
    r0 = unit;
    r1 = unit + 1;
    b = sequence_of(query_start, num_seqs, unit);
  }
  if (r1 <= r0) return;
  const int s0 = query_start[b];
  const bool fresh = context_lens[b] == 0;
  half *hist = state + (static_cast<int64_t>(state_slots[b]) * channels + c) * kHist;
  float w[kTaps];
#pragma unroll
  for (int j = 0; j < kTaps; ++j) w[j] = weight[static_cast<int64_t>(c) * kTaps + j];
  auto input_at = [&](int row) -> float {
    if (row >= s0) return __half2float(x[static_cast<int64_t>(row) * ld + c]);
    return fresh ? 0.0f : __half2float(hist[kHist - (s0 - row)]);
  };
  float x1 = input_at(r0 - 1), x2 = input_at(r0 - 2), x3 = input_at(r0 - 3);
  for (int row = r0; row < r1; ++row) {
    const float x0 = __half2float(x[static_cast<int64_t>(row) * ld + c]);
    const float y = ((w[0] * x0 + w[1] * x1) + w[2] * x2) + w[3] * x3;
    float val = (y + x0) / divisor;
    if (add != nullptr) {
      if constexpr (sizeof(Out) == 2)
        val += __half2float(add[static_cast<int64_t>(row) * add_ld + c]);
      else
        val += add[static_cast<int64_t>(row) * add_ld + c];
    }
    if constexpr (sizeof(Out) == 2)
      out[static_cast<int64_t>(row) * out_ld + c] = __float2half_rn(val);
    else
      out[static_cast<int64_t>(row) * out_ld + c] = val;
    x3 = x2;
    x2 = x1;
    x1 = x0;
  }
  if (per_sequence && commit) {
    hist[0] = __float2half_rn(x3);
    hist[1] = __float2half_rn(x2);
    hist[2] = __float2half_rn(x1);
  }
}

__global__ void __launch_bounds__(kConvThreads) inkling_conv_commit_kernel(const int64_t *entries,
                                                                           const int *query_start,
                                                                           const int *context_lens,
                                                                           const int *state_slots,
                                                                           const int *commit_lens) {
  const int64_t *e = entries + static_cast<int64_t>(blockIdx.z) * 4;
  half *state = reinterpret_cast<half *>(e[0]);
  const half *x = reinterpret_cast<const half *>(e[1]);
  const int64_t ld = e[2];
  const int channels = static_cast<int>(e[3]);
  const int c = blockIdx.x * kConvThreads + threadIdx.x;
  const int b = blockIdx.y;
  if (c >= channels) return;
  const int s0 = query_start[b];
  const int n = commit_lens != nullptr ? min(commit_lens[b], query_start[b + 1] - s0) : query_start[b + 1] - s0;
  if (n <= 0) return;
  const bool fresh = context_lens[b] == 0;
  half *hist = state + (static_cast<int64_t>(state_slots[b]) * channels + c) * kHist;
  half next[kHist];
#pragma unroll
  for (int j = 0; j < kHist; ++j) {
    const int r = n - kHist + j;
    next[j] = r >= 0 ? x[static_cast<int64_t>(s0 + r) * ld + c] : (fresh ? __float2half(0.0f) : hist[kHist + r]);
  }
#pragma unroll
  for (int j = 0; j < kHist; ++j) hist[j] = next[j];
}

template <int kRB, int kMode, bool kF16, bool kCanon = false>
int launch_mma(const AttnParams &prm, int num_seqs, int splits, cudaStream_t stream) {
  static_assert(sizeof(MmaSmem<kRB, kF16>) <= 96 * 1024, "shared memory of inkling_mma_kernel");
  const size_t smem = sizeof(MmaSmem<kRB, kF16>);
  auto kernel = inkling_mma_kernel<kRB, kMode, kF16, kCanon>;
  cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  if (e == cudaSuccess) e = cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  if (e != cudaSuccess) return static_cast<int>(e);
  kernel<<<dim3(splits, num_seqs, prm.hkv / prm.heads_per_block), MmaCfg<kRB>::kThreads, smem, stream>>>(prm);
  return launch_status();
}

template <int kG, int kMode, bool kF16, bool kCanon = false>
int launch_group(const AttnParams &prm, int num_seqs, int splits, cudaStream_t stream) {
  static_assert(sizeof(GroupSmem<kG, kF16>) <= 96 * 1024, "shared memory of inkling_group_kernel");
  const size_t smem = sizeof(GroupSmem<kG, kF16>);
  auto kernel = inkling_group_kernel<kG, kMode, kF16, kCanon>;
  cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  if (e == cudaSuccess) e = cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  if (e != cudaSuccess) return static_cast<int>(e);
  kernel<<<dim3(splits, num_seqs, prm.hkv / prm.heads_per_block), 256, smem, stream>>>(prm);
  return launch_status();
}

template <int kG, bool kF16>
int launch_group_mode(const AttnParams &prm, int mode, int num_seqs, int splits, cudaStream_t stream) {
  if (mode == kModePaged) return launch_group<kG, kModePaged, kF16>(prm, num_seqs, splits, stream);
  if (mode == kModeRing) return launch_group<kG, kModeRing, kF16>(prm, num_seqs, splits, stream);
  return launch_group<kG, kModeChunk, kF16>(prm, num_seqs, splits, stream);
}

template <int kRB, bool kF16>
int launch_mma_mode(const AttnParams &prm, int mode, int num_seqs, int splits, cudaStream_t stream) {
  if (mode == kModePaged) return launch_mma<kRB, kModePaged, kF16>(prm, num_seqs, splits, stream);
  if (mode == kModeRing) return launch_mma<kRB, kModeRing, kF16>(prm, num_seqs, splits, stream);
  return launch_mma<kRB, kModeChunk, kF16>(prm, num_seqs, splits, stream);
}

/*
 * Blocks per class of the row-invariant group kernel for num_seqs sequences: about two blocks per SM over the
 * sequences and KV heads, at most one per range (entries). Block j of a class takes the ranges j, j + blocks, ... of
 * its (sequence, KV head) in turn; a range's sums do not depend on the block that computes it.
 */
int canon_group_blocks(int num_seqs, int hkv, int entries) {
  constexpr int kDevices = 64;
  static int sms[kDevices] = {0};
  int dev = 0;
  cudaGetDevice(&dev);
  int n = 80;
  if (dev >= 0 && dev < kDevices) {
    if (!sms[dev]) cudaDeviceGetAttribute(&sms[dev], cudaDevAttrMultiProcessorCount, dev);
    n = sms[dev];
  }
  const int per = max(1, num_seqs * hkv);
  return max(1, min(entries, (2 * n + per - 1) / per));
}

template <bool kF16>
int launch_canon(const AttnParams &prm, int rows, int mode, int num_seqs, cudaStream_t stream) {
  const int entries = prm.splits / 2;
  if (rows <= 8) {
    const int quads = (entries + MmaCfg<1>::kWarps / 2 - 1) / (MmaCfg<1>::kWarps / 2);
    const int grid = 2 * (kF16 ? quads : canon_group_blocks(num_seqs, prm.hkv, quads));
    if (mode == kModePaged) return launch_mma<1, kModePaged, kF16, true>(prm, num_seqs, grid, stream);
    return launch_mma<1, kModeRing, kF16, true>(prm, num_seqs, grid, stream);
  }
  const int grid = 2 * canon_group_blocks(num_seqs, prm.hkv, entries);
  if (mode == kModePaged) return launch_group<4, kModePaged, kF16, true>(prm, num_seqs, grid, stream);
  return launch_group<4, kModeRing, kF16, true>(prm, num_seqs, grid, stream);
}

template <bool kF16, int kRB, int kMode>
int launch_window(const AttnParams &prm, int num_seqs, int splits, cudaStream_t stream) {
  static_assert(sizeof(WinSmem<kF16, kRB>) <= 96 * 1024, "shared memory of inkling_window_kernel");
  const size_t smem = sizeof(WinSmem<kF16, kRB>);
  auto kernel = prm.hq == 3 * prm.hkv ? inkling_window_kernel<kF16, 3, kRB, kMode>
                                      : inkling_window_kernel<kF16, 0, kRB, kMode>;
  cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  if (e == cudaSuccess) e = cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  if (e != cudaSuccess) return static_cast<int>(e);
  kernel<<<dim3(splits, num_seqs, prm.hkv), MmaCfg<kRB>::kThreads, smem, stream>>>(prm);
  return launch_status();
}

/*
 * Whether inkling_window_kernel takes a step: at most 16 rows per KV head, one KV head per block, split counters, and
 * either the ring caches of a windowed layer with at most one 32-key chunk per warp (up to 8 rows) or
 * kWinChunksPerWarp (9 to 16 rows) at the full window (the window's chunks in `splits` splits, or in splits of
 * min_split_keys keys), or the INT8 paged caches of a global layer (blocks of 16 keys, no window) at any context.
 * SEVENTY_INKLING_WINDOW=0 keeps inkling_mma_kernel.
 */
bool window_kernel_takes(const AttnParams &prm, int rows, int mode, int max_query_len) {
  if (rows > 16 || prm.heads_per_block != 1 || prm.counters == nullptr || prm.canon > 0) return false;
  const char *env = getenv("SEVENTY_INKLING_WINDOW");
  if (env != nullptr && strcmp(env, "0") == 0) return false;
  if (mode == kModePaged) return prm.k_scale != nullptr && prm.block_shift == 4 && prm.window == 0;
  if (mode != kModeRing || prm.window <= 0) return false;
  const int chunks = (prm.window + max_query_len - 1 + kMKeys - 1) / kMKeys + 1;
  const int per_block = rows <= 8 ? MmaCfg<1>::kWarps : kWinChunksPerWarp * MmaCfg<2>::kWarps;
  return (chunks + prm.splits - 1) / prm.splits <= per_block && prm.min_split_keys <= 6 * kMKeys;
}

template <bool kF16>
int launch_attention(const AttnParams &prm, int rows, int mode, int num_seqs, int splits, int max_query_len,
                     cudaStream_t stream) {
  if (prm.canon > 0) return launch_canon<kF16>(prm, rows, mode, num_seqs, stream);
  if (window_kernel_takes(prm, rows, mode, max_query_len)) {
    if constexpr (!kF16) {
      if (mode == kModePaged)
        return rows <= 8 ? launch_window<false, 1, kModePaged>(prm, num_seqs, splits, stream)
                         : launch_window<false, 2, kModePaged>(prm, num_seqs, splits, stream);
    }
    return rows <= 8 ? launch_window<kF16, 1, kModeRing>(prm, num_seqs, splits, stream)
                     : launch_window<kF16, 2, kModeRing>(prm, num_seqs, splits, stream);
  }
  if (rows <= 8) return launch_mma_mode<1, kF16>(prm, mode, num_seqs, splits, stream);
  if (rows <= 16) return launch_mma_mode<2, kF16>(prm, mode, num_seqs, splits, stream);
  if (rows <= 32) return launch_group_mode<4, kF16>(prm, mode, num_seqs, splits, stream);
  return launch_group_mode<8, kF16>(prm, mode, num_seqs, splits, stream);
}

}  // namespace
}  // namespace seventy

SEVENTY_API int64_t seventy_inkling_attention_workspace(int tokens, int hq, int splits) {
  if (splits <= 1) return 0;
  return static_cast<int64_t>(tokens) * hq * splits * (seventy::kD + 2) * static_cast<int64_t>(sizeof(float));
}

SEVENTY_API int seventy_inkling_attention(
    void *out, const void *q, const void *k_cache, const void *v_cache, const float *k_scale, const float *v_scale,
    const void *k_chunk, const void *v_chunk, const float *k_chunk_scale, const float *v_chunk_scale,
    const float *rel, const float *proj_t, int extent, const void *sink, int sink_ld, const void *gate, int gate_ld,
    const int *block_tables, int table_width, const int *table_rows, int block_size, const int *ring_slots,
    int ring_rows, const int *chunk_start, const int *chunk_row, const int *query_start, const int *context_lens,
    int num_seqs, int tokens, int max_query_len, int hq, int hkv, int window, float scale, int splits,
    int min_split_keys, int heads_per_block, int canon, int *counters, void *workspace, int64_t workspace_bytes,
    cudaStream_t stream) {
  using namespace seventy;
  const bool fp16 = k_scale == nullptr;
  if (out == nullptr || q == nullptr || k_cache == nullptr || v_cache == nullptr || (v_scale == nullptr) != fp16 ||
      query_start == nullptr || context_lens == nullptr || hkv < 1 || hq % hkv || splits < 1 || max_query_len < 0 ||
      window < 0)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (rel != nullptr && (proj_t == nullptr || extent < 1)) return SEVENTY_ERR_INVALID_ARGUMENT;
  int mode;
  int shift = 0;
  if (block_tables != nullptr) {
    if (block_size < 1 || (block_size & (block_size - 1))) return SEVENTY_ERR_INVALID_ARGUMENT;
    while ((1 << shift) < block_size) ++shift;
    mode = kModePaged;
  } else {
    if (ring_slots == nullptr || ring_rows < 32) return SEVENTY_ERR_INVALID_ARGUMENT;
    mode = kModeRing;
    if (k_chunk != nullptr) {
      if (v_chunk == nullptr || (k_chunk_scale == nullptr) != fp16 || (v_chunk_scale == nullptr) != fp16 ||
          chunk_start == nullptr || chunk_row == nullptr)
        return SEVENTY_ERR_INVALID_ARGUMENT;
      mode = kModeChunk;
    }
  }
  const int rows = (hq / hkv) * max_query_len;
  if (rows > 64 || splits > 128) return SEVENTY_ERR_INVALID_ARGUMENT;
  const int max_heads = rows <= 8 ? MmaCfg<1>::kMaxHeads
                        : rows <= 16 ? MmaCfg<2>::kMaxHeads
                        : rows <= 32 ? GroupCfg<4>::kGroups
                                     : GroupCfg<8>::kGroups;
  if (heads_per_block <= 0 || heads_per_block > max_heads) {
    heads_per_block = 1;
    while (heads_per_block * 2 <= max_heads && hkv % (heads_per_block * 2) == 0) heads_per_block *= 2;
  }
  if (hkv % heads_per_block) return SEVENTY_ERR_INVALID_ARGUMENT;
  if (canon < 0 || (canon > 0 && (rows > 32 || heads_per_block != 1 || counters == nullptr || mode == kModeChunk ||
                                  splits % 2 || splits < 2 * (canon + 2))))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  const bool partials = splits > 1 || canon > 0;
  if (partials && (workspace == nullptr ||
                   workspace_bytes < seventy_inkling_attention_workspace(tokens, hq, max(splits, 2))))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (num_seqs == 0 || tokens == 0) return SEVENTY_OK;
  AttnParams prm{};
  prm.out = static_cast<half *>(out);
  prm.partial_o = partials ? static_cast<float *>(workspace) : nullptr;
  prm.partial_ml = partials ? prm.partial_o + static_cast<int64_t>(tokens) * hq * splits * kD : nullptr;
  prm.q = static_cast<const half *>(q);
  prm.k_cache = static_cast<const int8_t *>(k_cache);
  prm.v_cache = static_cast<const int8_t *>(v_cache);
  prm.k_scale = k_scale;
  prm.v_scale = v_scale;
  prm.k_chunk = static_cast<const int8_t *>(k_chunk);
  prm.v_chunk = static_cast<const int8_t *>(v_chunk);
  prm.k_chunk_scale = k_chunk_scale;
  prm.v_chunk_scale = v_chunk_scale;
  prm.rel = rel;
  prm.proj_t = proj_t;
  prm.extent = extent;
  prm.sink = static_cast<const half *>(sink);
  prm.sink_ld = sink_ld;
  prm.gate = static_cast<const half *>(gate);
  prm.gate_ld = gate_ld;
  prm.block_tables = block_tables;
  prm.table_width = table_width;
  prm.table_rows = table_rows;
  prm.block_shift = shift;
  prm.ring_slots = ring_slots;
  prm.ring_rows = ring_rows;
  prm.chunk_start = chunk_start;
  prm.chunk_row = chunk_row;
  prm.query_start = query_start;
  prm.context_lens = context_lens;
  prm.hq = hq;
  prm.hkv = hkv;
  prm.window = window;
  prm.splits = splits;
  prm.min_split_keys = max(1, min_split_keys);
  prm.qk_scale = scale;
  prm.counters = partials ? counters : nullptr;
  prm.heads_per_block = heads_per_block;
  prm.canon = canon;
  const int code = fp16 ? launch_attention<true>(prm, rows, mode, num_seqs, splits, max_query_len, stream)
                        : launch_attention<false>(prm, rows, mode, num_seqs, splits, max_query_len, stream);
  if (code != 0 || !partials || prm.counters != nullptr) return code;
  inkling_combine_kernel<<<dim3(tokens, hq), kD, 0, stream>>>(prm.out, prm.partial_o, prm.partial_ml, prm.sink,
                                                              sink_ld, prm.gate, gate_ld, hq, splits);
  return launch_status();
}

SEVENTY_API int seventy_inkling_attn_prep(
    void *q_out, float *rel_out, const void *q_raw, int q_ld, const void *r_raw, int r_ld, const void *k_in, int k_ld,
    const void *v_in, int v_ld, const void *k_taps, int k_taps_ld, const void *v_taps, int v_taps_ld,
    const float *q_scale, const float *r_scale, const float *k_conv, const float *v_conv, void *k_state,
    void *v_state, void *k_cache, void *v_cache, float *k_cache_scale, float *v_cache_scale, const int *kv_rows,
    int kv_ring, const int *query_start, const int *context_lens, const int *state_slots, int num_seqs, int tokens,
    int per_sequence, int commit, int hq, int hkv, float log_alpha, float log_floor, float q_clip, float r_clip,
    float k_clip, float v_eps, cudaStream_t stream) {
  using namespace seventy;
  if (q_out == nullptr || rel_out == nullptr || q_raw == nullptr || r_raw == nullptr || k_in == nullptr ||
      v_in == nullptr || q_scale == nullptr || r_scale == nullptr || k_conv == nullptr || v_conv == nullptr ||
      k_state == nullptr || v_state == nullptr || k_cache == nullptr || v_cache == nullptr ||
      (k_cache_scale == nullptr) != (v_cache_scale == nullptr) || kv_ring < 0 || query_start == nullptr ||
      context_lens == nullptr || state_slots == nullptr || hq < 1 || hkv < 1 || num_seqs < 0 || tokens < 0)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if ((k_taps == nullptr) != (v_taps == nullptr)) return SEVENTY_ERR_INVALID_ARGUMENT;
  if (q_ld % 2 || !aligned(q_raw, 4)) return SEVENTY_ERR_MISALIGNED;
  if (num_seqs == 0 || tokens == 0) return SEVENTY_OK;
  PrepParams prm{};
  prm.q_out = static_cast<half *>(q_out);
  prm.rel_out = rel_out;
  prm.q_raw = static_cast<const half *>(q_raw);
  prm.q_ld = q_ld;
  prm.r_raw = static_cast<const half *>(r_raw);
  prm.r_ld = r_ld;
  prm.k_in = static_cast<const half *>(k_in);
  prm.k_ld = k_ld;
  prm.v_in = static_cast<const half *>(v_in);
  prm.v_ld = v_ld;
  prm.k_taps = static_cast<const half *>(k_taps);
  prm.k_taps_ld = k_taps_ld;
  prm.v_taps = static_cast<const half *>(v_taps);
  prm.v_taps_ld = v_taps_ld;
  prm.q_scale = q_scale;
  prm.r_scale = r_scale;
  prm.k_conv = k_conv;
  prm.v_conv = v_conv;
  prm.k_state = static_cast<half *>(k_state);
  prm.v_state = static_cast<half *>(v_state);
  prm.k_cache = k_cache;
  prm.v_cache = v_cache;
  prm.k_cache_scale = k_cache_scale;
  prm.v_cache_scale = v_cache_scale;
  prm.kv_rows = kv_rows;
  prm.kv_ring = kv_ring;
  prm.query_start = query_start;
  prm.context_lens = context_lens;
  prm.state_slots = state_slots;
  prm.num_seqs = num_seqs;
  prm.tokens = tokens;
  prm.per_sequence = per_sequence;
  prm.commit = commit;
  prm.hq = hq;
  prm.hkv = hkv;
  prm.log_alpha = log_alpha;
  prm.log_floor = log_floor;
  prm.q_clip = q_clip;
  prm.r_clip = r_clip;
  prm.k_clip = k_clip;
  prm.v_eps = v_eps;
  const int kv_jobs = (per_sequence ? num_seqs : tokens) * hkv;
  inkling_prep_kernel<<<kv_jobs + tokens, kPrepThreads, 0, stream>>>(prm, kv_jobs);
  return launch_status();
}

SEVENTY_API int seventy_inkling_short_conv(void *out, int out_ld, int out_fp32, const void *add, int add_ld,
                                           const void *x, int x_ld, const float *weight, void *state,
                                           const int *query_start, const int *context_lens, const int *state_slots,
                                           int num_seqs, int tokens, int channels, int per_sequence, int commit,
                                           float divisor, cudaStream_t stream) {
  using namespace seventy;
  if (out == nullptr || x == nullptr || weight == nullptr || state == nullptr || query_start == nullptr ||
      context_lens == nullptr || state_slots == nullptr || channels < 1 || num_seqs < 0 || tokens < 0 ||
      divisor == 0.0f)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (num_seqs == 0 || tokens == 0) return SEVENTY_OK;
  const dim3 grid((channels + kConvThreads - 1) / kConvThreads, per_sequence ? num_seqs : tokens);
  if (out_fp32) {
    inkling_short_conv_kernel<float><<<grid, kConvThreads, 0, stream>>>(
        static_cast<float *>(out), out_ld, static_cast<const float *>(add), add_ld, static_cast<const half *>(x), x_ld,
        weight, static_cast<half *>(state), query_start, context_lens, state_slots, num_seqs, channels, per_sequence,
        commit, divisor);
  } else {
    inkling_short_conv_kernel<half><<<grid, kConvThreads, 0, stream>>>(
        static_cast<half *>(out), out_ld, static_cast<const half *>(add), add_ld, static_cast<const half *>(x), x_ld,
        weight, static_cast<half *>(state), query_start, context_lens, state_slots, num_seqs, channels, per_sequence,
        commit, divisor);
  }
  return launch_status();
}

SEVENTY_API int seventy_inkling_conv_commit(const int64_t *entries, int num_entries, int max_channels,
                                            const int *query_start, const int *context_lens, const int *state_slots,
                                            const int *commit_lens, int num_seqs, cudaStream_t stream) {
  using namespace seventy;
  if (entries == nullptr || query_start == nullptr || context_lens == nullptr || state_slots == nullptr ||
      num_entries < 0 || num_seqs < 0 || max_channels < 1)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (num_entries == 0 || num_seqs == 0) return SEVENTY_OK;
  const dim3 grid((max_channels + kConvThreads - 1) / kConvThreads, num_seqs, num_entries);
  inkling_conv_commit_kernel<<<grid, kConvThreads, 0, stream>>>(entries, query_start, context_lens, state_slots,
                                                               commit_lens);
  return launch_status();
}
