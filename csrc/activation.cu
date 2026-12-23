#include "common.cuh"

/*
 * silu_mul: out[r, i] = silu(gate[r, i]) * up[r, i] for FP16 gate_up [rows, 2 * inter] = [gate | up], in FP32 with
 * one rounding to FP16 (as the reference).
 */

namespace seventy {
namespace {

__global__ void silu_mul_kernel(half2 *out, const half2 *gate_up, int inter2, int64_t total) {
  const int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= total) return;
  const int64_t row = e / inter2;
  const int i = static_cast<int>(e % inter2);
  const float2 g = __half22float2(gate_up[row * 2 * inter2 + i]);
  const float2 u = __half22float2(gate_up[row * 2 * inter2 + inter2 + i]);
  out[e] = __floats2half2_rn(g.x / (1.0f + expf(-g.x)) * u.x, g.y / (1.0f + expf(-g.y)) * u.y);
}

}  // namespace
}  // namespace seventy

SEVENTY_API int seventy_silu_mul(void *out, const void *gate_up, int64_t rows, int inter, cudaStream_t stream) {
  using namespace seventy;
  if (out == nullptr || gate_up == nullptr || rows < 0 || inter <= 0 || inter % 2) return SEVENTY_ERR_INVALID_ARGUMENT;
  if (!aligned(out, 4) || !aligned(gate_up, 4)) return SEVENTY_ERR_MISALIGNED;
  const int64_t total = rows * (inter / 2);
  if (total == 0) return SEVENTY_OK;
  silu_mul_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
      static_cast<half2 *>(out), static_cast<const half2 *>(gate_up), inter / 2, total);
  return launch_status();
}

/*
 * lora_add: y[t, col_p + c] += sum_j u[t, r0_p + j] b_p[j, c] for the parts p of one launch (up to kLoraParts): FP16
 * y [rows, ...] (row stride y_ld), u [rows, ...] (row stride u_ld) and b_p [r_p, n_p], rows up to kLoraRows, r_p a
 * multiple of 16 up to kLoraRank: the second products of the low-rank terms of one projection (seventy/model/loop.py),
 * in FP32 with one rounding of each sum into y. A thread takes two columns of one part for all rows, 8 rows at a time
 * (their u in shared memory) and 16 ranks at a time. Its first 16 values of b and 8 values of y load before u goes to
 * shared memory, so the three loads overlap: the launch takes about one memory latency more than its reads. Threads
 * past the part's columns load and store nothing but share the barriers. When all parts' ranks are multiples of 256
 * (or 64), KS = 16 (or 4) threads share two columns, each with r / KS ranks; their sums meet in shared memory, where
 * all threads take a share of the additions and stores: one batch of loads for each thread at rank 256 (or 64), and
 * KS times the blocks.
 */
namespace seventy {
namespace {

constexpr int kLoraRows = 64;
constexpr int kLoraRank = 256;
constexpr int kLoraParts = 8;
constexpr int kLoraThreads = 128;

struct LoraParts {
  const half2 *b[kLoraParts];
  int col2[kLoraParts];
  int n2[kLoraParts];
  int r0[kLoraParts];
  int r[kLoraParts];
  int start[kLoraParts];
};

template <int KS>
__global__ void __launch_bounds__(kLoraThreads) lora_add_kernel(half2 *y, int64_t y_ld, const half *u, int64_t u_ld,
                                                                LoraParts p, int rows) {
  constexpr int kCols = kLoraThreads / KS;
  __shared__ float us[8 * kLoraRank];
  __shared__ float2 part[KS > 1 ? 8 * kLoraThreads : 1];
  int q = 0;
#pragma unroll
  for (int i = 1; i < kLoraParts; ++i) q += static_cast<int>(blockIdx.x) >= p.start[i];
  const int lane = static_cast<int>(threadIdx.x) % kCols, slice = static_cast<int>(threadIdx.x) / kCols;
  const int c = (static_cast<int>(blockIdx.x) - p.start[q]) * kCols + lane;
  const int n2 = p.n2[q], r = p.r[q], r0 = p.r0[q];
  const int j_begin = slice * (r / KS), j_end = j_begin + r / KS;
  const bool live = c < n2;
  const bool writer = live && KS == 1;
  const half2 *b = p.b[q] + (live ? c : 0);
  half2 *yc = y + p.col2[q] + (live ? c : 0);
  const half2 zero = __float2half2_rn(0.0f);
  half2 w[16], yv[8];
#pragma unroll
  for (int j = 0; j < 16; ++j) w[j] = live ? b[static_cast<int64_t>(j_begin + j) * n2] : zero;
#pragma unroll
  for (int i = 0; i < 8; ++i) yv[i] = writer && i < rows ? yc[static_cast<int64_t>(i) * y_ld] : zero;
  for (int t0 = 0; t0 < rows; t0 += 8) {
    const int count = min(8, rows - t0);
    if (t0 > 0) {
      __syncthreads();
#pragma unroll
      for (int i = 0; i < 8; ++i) yv[i] = writer && t0 + i < rows ? yc[static_cast<int64_t>(t0 + i) * y_ld] : zero;
    }
    for (int i = threadIdx.x; i < count * r; i += kLoraThreads)
      us[i] = __half2float(u[static_cast<int64_t>(t0 + i / r) * u_ld + r0 + i % r]);
    __syncthreads();
    float2 acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = make_float2(0.0f, 0.0f);
    for (int j0 = j_begin; j0 < j_end; j0 += 16) {
      if (t0 > 0 || j0 > j_begin) {
#pragma unroll
        for (int j = 0; j < 16; ++j) w[j] = live ? b[static_cast<int64_t>(j0 + j) * n2] : zero;
      }
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const float2 wf = __half22float2(w[j]);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float uv = i < count ? us[i * r + j0 + j] : 0.0f;
          acc[i].x = fmaf(uv, wf.x, acc[i].x);
          acc[i].y = fmaf(uv, wf.y, acc[i].y);
        }
      }
    }
    if constexpr (KS > 1) {
#pragma unroll
      for (int i = 0; i < 8; ++i) part[(slice * 8 + i) * kCols + lane] = acc[i];
      __syncthreads();
      const int base = (static_cast<int>(blockIdx.x) - p.start[q]) * kCols;
      for (int o = threadIdx.x; o < 8 * kCols; o += kLoraThreads) {
        const int i = o / kCols, ln = o % kCols;
        if (i >= count || base + ln >= n2) continue;
        float2 sum = make_float2(0.0f, 0.0f);
#pragma unroll 4
        for (int s2 = 0; s2 < KS; ++s2) {
          const float2 v = part[(s2 * 8 + i) * kCols + ln];
          sum.x += v.x;
          sum.y += v.y;
        }
        half2 *dst = y + p.col2[q] + base + ln + static_cast<int64_t>(t0 + i) * y_ld;
        const float2 v = __half22float2(*dst);
        *dst = __floats2half2_rn(v.x + sum.x, v.y + sum.y);
      }
    }
    if (writer) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (i >= count) break;
        const float2 v = __half22float2(yv[i]);
        yc[static_cast<int64_t>(t0 + i) * y_ld] = __floats2half2_rn(v.x + acc[i].x, v.y + acc[i].y);
      }
    }
  }
}

}  // namespace
}  // namespace seventy

SEVENTY_API int seventy_lora_add(void *y, int64_t y_ld, const void *u, int64_t u_ld, const void *const *b,
                                 const int *cols, const int *ns, const int *r0s, const int *rs, int parts, int rows,
                                 cudaStream_t stream) {
  using namespace seventy;
  if (y == nullptr || u == nullptr || b == nullptr || cols == nullptr || ns == nullptr || r0s == nullptr ||
      rs == nullptr || parts < 1 || parts > kLoraParts || rows < 0 || rows > kLoraRows || y_ld % 2)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (!aligned(y, 4)) return SEVENTY_ERR_MISALIGNED;
  int fine = 16;
  for (int i = 0; i < parts; ++i) {
    if (b[i] == nullptr || ns[i] <= 0 || ns[i] % 2 || cols[i] < 0 || cols[i] % 2 || cols[i] + ns[i] > y_ld ||
        rs[i] < 16 || rs[i] > kLoraRank || rs[i] % 16 || r0s[i] < 0 || r0s[i] + rs[i] > u_ld)
      return SEVENTY_ERR_INVALID_ARGUMENT;
    if (!aligned(b[i], 4)) return SEVENTY_ERR_MISALIGNED;
    while (fine > 1 && rs[i] % (16 * fine)) fine /= 4;
  }
  const int ks = fine;
  const int cols_per_block = kLoraThreads / ks;
  LoraParts p{};
  int blocks = 0;
  for (int i = 0; i < kLoraParts; ++i) p.start[i] = 1 << 30;
  for (int i = 0; i < parts; ++i) {
    p.b[i] = static_cast<const half2 *>(b[i]);
    p.col2[i] = cols[i] / 2;
    p.n2[i] = ns[i] / 2;
    p.r0[i] = r0s[i];
    p.r[i] = rs[i];
    p.start[i] = blocks;
    blocks += (ns[i] / 2 + cols_per_block - 1) / cols_per_block;
  }
  if (rows == 0) return SEVENTY_OK;
  if (ks == 16)
    lora_add_kernel<16><<<blocks, kLoraThreads, 0, stream>>>(static_cast<half2 *>(y), y_ld / 2,
                                                             static_cast<const half *>(u), u_ld, p, rows);
  else if (ks == 4)
    lora_add_kernel<4><<<blocks, kLoraThreads, 0, stream>>>(static_cast<half2 *>(y), y_ld / 2,
                                                            static_cast<const half *>(u), u_ld, p, rows);
  else
    lora_add_kernel<1><<<blocks, kLoraThreads, 0, stream>>>(static_cast<half2 *>(y), y_ld / 2,
                                                            static_cast<const half *>(u), u_ld, p, rows);
  return launch_status();
}

/*
 * lora_add with b in lane order (seventy_lora_add_lanes; kernels.LoraParts packs b): the same sums as
 * lora_add_kernel, bit for bit. KS (16, 4 or 1, from the ranks as in seventy_lora_add) lanes share a column pair,
 * lane s with the ranks s L .. s L + L - 1 (L = r / KS) in FP32 from 0, and the KS sums add in slice order from 0
 * (with KS = 1 the one sum goes straight into y). A warp takes 32 / KS adjacent column pairs (a group) and reads 512
 * contiguous bytes of b per load: group g holds L / 4 quads of 4 ranks, quad q of lane l at uint4 (g L / 4 + q) 32 + l
 * (4 ranks of its column pair, rank-major). A block of kLaneWarps warps takes adjacent groups of one part; every load
 * of b is issued before the block waits for anything, so that the launch reads b in one wave. The rows run in groups
 * of 8 with their u in shared memory (FP32, 4 floats of padding after each 16 ranks: the lanes of a warp read
 * different banks), and the KS sums of a column pair meet in shared memory, where each lane adds its own values in
 * slice order.
 */
namespace seventy {
namespace {

constexpr int kLaneWarps = 8;
constexpr int kLanePad = 20;
constexpr int kLaneRed = 17;

struct LoraLaneParts {
  const uint4 *b[kLoraParts];
  int col2[kLoraParts];
  int n2[kLoraParts];
  int r0[kLoraParts];
  int r[kLoraParts];
  int start[kLoraParts];
};

/* KS for the ranks of one launch: 16 when all are multiples of 256, 4 when all are multiples of 64, else 1. */
int lora_slices(const int *rs, int parts) {
  int fine = 16;
  for (int i = 0; i < parts; ++i)
    while (fine > 1 && rs[i] % (16 * fine)) fine /= 4;
  return fine;
}

/* acc[t] += the 16 ranks of one chunk (4 quads of b, rank order) times u of row t (ub: the chunk's first rank of row
   0, rp floats between rows). */
__device__ __forceinline__ void lane_chunk(float2 (&acc)[8], const uint4 (&w)[4], const float *ub, int rp) {
#pragma unroll
  for (int qq = 0; qq < 4; ++qq) {
    const float2 w0 = __half22float2(*reinterpret_cast<const half2 *>(&w[qq].x));
    const float2 w1 = __half22float2(*reinterpret_cast<const half2 *>(&w[qq].y));
    const float2 w2 = __half22float2(*reinterpret_cast<const half2 *>(&w[qq].z));
    const float2 w3 = __half22float2(*reinterpret_cast<const half2 *>(&w[qq].w));
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      const float4 uv = *reinterpret_cast<const float4 *>(ub + t * rp + 4 * qq);
      acc[t].x = fmaf(uv.x, w0.x, acc[t].x);
      acc[t].y = fmaf(uv.x, w0.y, acc[t].y);
      acc[t].x = fmaf(uv.y, w1.x, acc[t].x);
      acc[t].y = fmaf(uv.y, w1.y, acc[t].y);
      acc[t].x = fmaf(uv.z, w2.x, acc[t].x);
      acc[t].y = fmaf(uv.z, w2.y, acc[t].y);
      acc[t].x = fmaf(uv.w, w3.x, acc[t].x);
      acc[t].y = fmaf(uv.w, w3.y, acc[t].y);
    }
  }
}

template <int KS>
__global__ void __launch_bounds__(kLaneWarps * 32, KS == 16 ? 3 : 2)
    lora_add_lanes_kernel(half2 *y, int64_t y_ld2, const half *u, int64_t u_ld, LoraLaneParts p, int rows) {
  constexpr int P = 32 / KS;
  constexpr int kPer = 16 / KS;
  __shared__ __align__(16) float us[8 * 16 * kLanePad];
  __shared__ float red[KS > 1 ? kLaneWarps * 32 * kLaneRed : 1];
  int q = 0;
#pragma unroll
  for (int i = 1; i < kLoraParts; ++i) q += static_cast<int>(blockIdx.x) >= p.start[i];
  const int lane = static_cast<int>(threadIdx.x) & 31, warp = static_cast<int>(threadIdx.x) >> 5;
  const int cp = lane / KS, s = lane % KS;
  const int r = p.r[q], nch = KS == 16 ? 1 : r / (16 * KS), n2 = p.n2[q];
  const int g = (static_cast<int>(blockIdx.x) - p.start[q]) * kLaneWarps + warp;
  const int c2 = g * P + cp;
  const bool has = g * P < n2, live = c2 < n2;
  const uint4 *bq = p.b[q] + (static_cast<int64_t>(has ? g : 0) * nch * 4 * 32 + lane);
  const int rp = (r / 16) * kLanePad;
  const half *ur = u + p.r0[q];
  half2 *yc = y + p.col2[q] + (live ? c2 : 0);
  const float *ub = us + s * nch * kLanePad;
  float *mine = red + (warp * 32 + cp * KS) * kLaneRed;
  uint4 w0[4], w1[4];
  if (has) {
#pragma unroll
    for (int qq = 0; qq < 4; ++qq) w0[qq] = __ldg(bq + qq * 32);
  }
  for (int t0 = 0; t0 < rows; t0 += 8) {
    const int count = min(8, rows - t0);
    half2 yo[KS == 1 ? 8 : kPer];
    if constexpr (KS == 1) {
#pragma unroll
      for (int t = 0; t < 8; ++t)
        if (live && t < count) yo[t] = yc[static_cast<int64_t>(t0 + t) * y_ld2];
    } else {
#pragma unroll
      for (int e = 0; e < kPer; ++e) {
        const int v = s + KS * e;
        if (live && !(v & 1) && (v >> 1) < count) yo[e] = yc[static_cast<int64_t>(t0 + (v >> 1)) * y_ld2];
      }
    }
    if (t0 > 0) __syncthreads();
    const int r8 = r / 8;
    for (int i = threadIdx.x; i < count * r8; i += kLaneWarps * 32) {
      const int t = i / r8, j = (i - t * r8) * 8;
      const uint4 v = __ldg(reinterpret_cast<const uint4 *>(ur + static_cast<int64_t>(t0 + t) * u_ld + j));
      const float2 a = __half22float2(*reinterpret_cast<const half2 *>(&v.x));
      const float2 b = __half22float2(*reinterpret_cast<const half2 *>(&v.y));
      const float2 c = __half22float2(*reinterpret_cast<const half2 *>(&v.z));
      const float2 d = __half22float2(*reinterpret_cast<const half2 *>(&v.w));
      float *dst = us + t * rp + (j >> 4) * kLanePad + (j & 15);
      *reinterpret_cast<float4 *>(dst) = make_float4(a.x, a.y, b.x, b.y);
      *reinterpret_cast<float4 *>(dst + 4) = make_float4(c.x, c.y, d.x, d.y);
    }
    __syncthreads();
    float2 acc[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = make_float2(0.0f, 0.0f);
    if (has) {
      for (int ch = 0; ch < nch; ch += 2) {
        if (ch + 1 < nch) {
#pragma unroll
          for (int qq = 0; qq < 4; ++qq) w1[qq] = __ldg(bq + (4 * (ch + 1) + qq) * 32);
        }
        lane_chunk(acc, w0, ub + ch * kLanePad, rp);
        if (ch + 1 < nch) {
          if (ch + 2 < nch) {
#pragma unroll
            for (int qq = 0; qq < 4; ++qq) w0[qq] = __ldg(bq + (4 * (ch + 2) + qq) * 32);
          }
          lane_chunk(acc, w1, ub + (ch + 1) * kLanePad, rp);
        }
      }
      if (nch > 2 && t0 + 8 < rows) {
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) w0[qq] = __ldg(bq + qq * 32);
      }
    }
    if constexpr (KS == 1) {
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        if (live && t < count) {
          const float2 v = __half22float2(yo[t]);
          yc[static_cast<int64_t>(t0 + t) * y_ld2] = __floats2half2_rn(v.x + acc[t].x, v.y + acc[t].y);
        }
      }
    } else {
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        mine[s * kLaneRed + 2 * t] = acc[t].x;
        mine[s * kLaneRed + 2 * t + 1] = acc[t].y;
      }
      __syncwarp();
#pragma unroll
      for (int e = 0; e < kPer; ++e) {
        const int v = s + KS * e, t = v >> 1;
        float sum = 0.0f;
#pragma unroll
        for (int s2 = 0; s2 < KS; ++s2) sum += mine[s2 * kLaneRed + v];
        const float other = __shfl_xor_sync(0xffffffffu, sum, 1);
        if (live && !(v & 1) && t < count) {
          const float2 old = __half22float2(yo[e]);
          yc[static_cast<int64_t>(t0 + t) * y_ld2] = __floats2half2_rn(old.x + sum, old.y + other);
        }
      }
      __syncwarp();
    }
  }
}

}  // namespace
}  // namespace seventy

SEVENTY_API int seventy_lora_slices(const int *rs, int parts) {
  using namespace seventy;
  if (rs == nullptr || parts < 1 || parts > kLoraParts) return SEVENTY_ERR_INVALID_ARGUMENT;
  return lora_slices(rs, parts);
}

SEVENTY_API int seventy_lora_add_lanes(void *y, int64_t y_ld, const void *u, int64_t u_ld, const void *const *b,
                                       const int *cols, const int *ns, const int *r0s, const int *rs, int parts,
                                       int rows, cudaStream_t stream) {
  using namespace seventy;
  if (y == nullptr || u == nullptr || b == nullptr || cols == nullptr || ns == nullptr || r0s == nullptr ||
      rs == nullptr || parts < 1 || parts > kLoraParts || rows < 0 || rows > kLoraRows || y_ld % 2 || u_ld % 8)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (!aligned(y, 4) || !aligned(u, 16)) return SEVENTY_ERR_MISALIGNED;
  for (int i = 0; i < parts; ++i) {
    if (b[i] == nullptr || ns[i] <= 0 || ns[i] % 2 || cols[i] < 0 || cols[i] % 2 || cols[i] + ns[i] > y_ld ||
        rs[i] < 16 || rs[i] > kLoraRank || rs[i] % 16 || r0s[i] < 0 || r0s[i] % 8 || r0s[i] + rs[i] > u_ld)
      return SEVENTY_ERR_INVALID_ARGUMENT;
    if (!aligned(b[i], 16)) return SEVENTY_ERR_MISALIGNED;
  }
  const int ks = lora_slices(rs, parts);
  const int pairs_per_warp = 32 / ks;
  LoraLaneParts p{};
  int blocks = 0;
  for (int i = 0; i < kLoraParts; ++i) p.start[i] = 1 << 30;
  for (int i = 0; i < parts; ++i) {
    p.b[i] = static_cast<const uint4 *>(b[i]);
    p.col2[i] = cols[i] / 2;
    p.n2[i] = ns[i] / 2;
    p.r0[i] = r0s[i];
    p.r[i] = rs[i];
    p.start[i] = blocks;
    const int groups = (ns[i] / 2 + pairs_per_warp - 1) / pairs_per_warp;
    blocks += (groups + kLaneWarps - 1) / kLaneWarps;
  }
  if (rows == 0) return SEVENTY_OK;
  auto *yh = static_cast<half2 *>(y);
  const auto *uh = static_cast<const half *>(u);
  if (ks == 16)
    lora_add_lanes_kernel<16><<<blocks, kLaneWarps * 32, 0, stream>>>(yh, y_ld / 2, uh, u_ld, p, rows);
  else if (ks == 4)
    lora_add_lanes_kernel<4><<<blocks, kLaneWarps * 32, 0, stream>>>(yh, y_ld / 2, uh, u_ld, p, rows);
  else
    lora_add_lanes_kernel<1><<<blocks, kLaneWarps * 32, 0, stream>>>(yh, y_ld / 2, uh, u_ld, p, rows);
  return launch_status();
}
