#include <math.h>

#include "common.cuh"

/*
 * Inkling 2 model kernels (seventy/model/inkling2.py; the math of transformers' modeling_inkling2_loop.py,
 * Apache-2.0): the block attention residual with the input norm after it, the SiTU-GLU expert activation and the
 * message gates of the loop passes. The experts' sigmoid routing is seventy_moe_route_sigmoid(_plan).
 */
namespace seventy {
namespace {

constexpr int kMixThreads = 256;
constexpr int kMixStates = 8;

/*
 * One block per (token, query) pair (block t * num_queries + q), so that the queries of a token run on several SMs.
 * Each thread keeps EPT columns of the S states in registers: the block states (FP32 [num_blocks, T, dim], block
 * stride block_ld; num_blocks <= S - 1) and cur; it loads them, the query and the norm weight at once. One block
 * reduction gives the dot products of the query with the states and the sum of squares of cur; the scores are the dot
 * products divided by sqrt(dim) (cur enters normed: rms(cur) with mix_eps); their softmax mixes the states. The mixed
 * row goes to mixed (FP32, row stride mixed_ld, query stride mixed_q_ld) and, with normed, as FP16
 * rms(mixed) * weight[q] (a second block reduction) to normed (row stride normed_ld, query stride normed_q_ld). With
 * cur_normed, the block of query 0 writes the normed cur there (FP32 [T, dim]): it becomes a block state when the
 * layer starts a block. A decode step runs these blocks on separate SMs with cold instruction caches: the code stays
 * short and the loads go out together.
 */
constexpr int kMixWarps = kMixThreads / 32;

template <int EPT, int S>
__global__ void __launch_bounds__(kMixThreads) mix_kernel(float *mixed, int64_t mixed_ld, int64_t mixed_q_ld,
                                                          half *normed, int64_t normed_ld, int64_t normed_q_ld,
                                                          float *cur_normed, const float *blocks, int64_t block_ld,
                                                          int num_blocks, const float *cur, const float *query,
                                                          int num_queries, const float *weight, int weight_ld, int dim,
                                                          float mix_eps, float norm_eps) {
  __shared__ float partial[kMixWarps][S + 1];
  __shared__ float out_partial[kMixWarps];
  const int64_t t = blockIdx.x / num_queries;
  const int q = blockIdx.x % num_queries;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const float *w = weight != nullptr ? weight + static_cast<int64_t>(q) * weight_ld : nullptr;
  float v[S][EPT];
  float qv[EPT];
  float wv[EPT];
#pragma unroll
  for (int e = 0; e < EPT; ++e) {
    const int c = threadIdx.x + e * kMixThreads;
    const bool in = c < dim;
    v[S - 1][e] = in ? cur[t * dim + c] : 0.0f;
    qv[e] = in ? query[static_cast<int64_t>(q) * dim + c] : 0.0f;
    wv[e] = in && w != nullptr ? w[c] : 0.0f;
#pragma unroll
    for (int s = 0; s < S - 1; ++s) v[s][e] = in && s < num_blocks ? blocks[s * block_ld + t * dim + c] : 0.0f;
  }
  float part[S + 1];
#pragma unroll
  for (int s = 0; s <= S; ++s) part[s] = 0.0f;
#pragma unroll
  for (int e = 0; e < EPT; ++e) {
#pragma unroll
    for (int s = 0; s < S; ++s) part[s] += v[s][e] * qv[e];
    part[S] += v[S - 1][e] * v[S - 1][e];
  }
#pragma unroll
  for (int s = 0; s <= S; ++s) part[s] = warp_sum(part[s]);
  if (lane == 0) {
#pragma unroll
    for (int s = 0; s <= S; ++s) partial[warp][s] = part[s];
  }
  __syncthreads();
#pragma unroll
  for (int s = 0; s <= S; ++s) {
    part[s] = 0.0f;
#pragma unroll
    for (int i = 0; i < kMixWarps; ++i) part[s] += partial[i][s];
  }
  const float inv_cur = rsqrtf(part[S] / dim + mix_eps);
  const float scale = rsqrtf(static_cast<float>(dim));
  float p[S];
  float top = -INFINITY;
#pragma unroll
  for (int s = 0; s < S; ++s) {
    p[s] = s == S - 1 ? part[s] * scale * inv_cur : s < num_blocks ? part[s] * scale : -INFINITY;
    top = fmaxf(top, p[s]);
  }
  float sum = 0.0f;
#pragma unroll
  for (int s = 0; s < S; ++s) {
    p[s] = s == S - 1 || s < num_blocks ? __expf(p[s] - top) : 0.0f;
    sum += p[s];
  }
  const float inv_sum = 1.0f / sum;
#pragma unroll
  for (int s = 0; s < S; ++s) p[s] *= s == S - 1 ? inv_sum * inv_cur : inv_sum;
  float out[EPT];
  float osq = 0.0f;
#pragma unroll
  for (int e = 0; e < EPT; ++e) {
    float o = 0.0f;
#pragma unroll
    for (int s = 0; s < S; ++s) o += p[s] * v[s][e];
    out[e] = o;
    osq += o * o;
  }
#pragma unroll
  for (int e = 0; e < EPT; ++e) {
    const int c = threadIdx.x + e * kMixThreads;
    if (c >= dim) continue;
    if (cur_normed != nullptr && q == 0) cur_normed[t * dim + c] = v[S - 1][e] * inv_cur;
    if (mixed != nullptr) mixed[t * mixed_ld + q * mixed_q_ld + c] = out[e];
  }
  if (normed == nullptr) return;
  osq = warp_sum(osq);
  if (lane == 0) out_partial[warp] = osq;
  __syncthreads();
  float total = 0.0f;
#pragma unroll
  for (int i = 0; i < kMixWarps; ++i) total += out_partial[i];
  const float inv = rsqrtf(total / dim + norm_eps);
#pragma unroll
  for (int e = 0; e < EPT; ++e) {
    const int c = threadIdx.x + e * kMixThreads;
    if (c < dim) normed[t * normed_ld + q * normed_q_ld + c] = __float2half_rn(out[e] * inv * wv[e]);
  }
}

/*
 * RMS norms of FP32 rows (row t at x + t * x_ld): out32 (FP32 [tokens, dim]) x * rsqrt(mean(x^2) + eps32), times
 * w32 when given; out16 (FP16 [tokens, dim]) x * rsqrt(mean(x^2) + eps16), times w16 when given. One block per row
 * with a fixed shape, so a row's sum of squares adds in the same order in a launch of any number of rows.
 */
template <int EPT>
__global__ void __launch_bounds__(kMixThreads) rms_kernel(float *out32, half *out16, const float *x, int64_t x_ld,
                                                          const float *w32, const float *w16, int dim, float eps32,
                                                          float eps16) {
  __shared__ float partial[kMixWarps];
  const int64_t t = blockIdx.x;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  float v[EPT];
  float ss = 0.0f;
#pragma unroll
  for (int e = 0; e < EPT; ++e) {
    const int c = threadIdx.x + e * kMixThreads;
    v[e] = c < dim ? x[t * x_ld + c] : 0.0f;
    ss += v[e] * v[e];
  }
  ss = warp_sum(ss);
  if (lane == 0) partial[warp] = ss;
  __syncthreads();
  float total = 0.0f;
#pragma unroll
  for (int i = 0; i < kMixWarps; ++i) total += partial[i];
  const float mean = total / dim;
  const float r32 = rsqrtf(mean + eps32), r16 = rsqrtf(mean + eps16);
#pragma unroll
  for (int e = 0; e < EPT; ++e) {
    const int c = threadIdx.x + e * kMixThreads;
    if (c >= dim) continue;
    if (out32 != nullptr) {
      const float y = v[e] * r32;
      out32[t * dim + c] = w32 != nullptr ? y * w32[c] : y;
    }
    if (out16 != nullptr) {
      const float y = v[e] * r16;
      out16[t * dim + c] = __float2half_rn(w16 != nullptr ? y * w16[c] : y);
    }
  }
}

/*
 * SiTU-GLU of FP16 [rows, 2 * inter] = [gate | up]: gate_cap tanh(g / gate_cap) sigmoid(g) * up_cap tanh(u / up_cap)
 * in FP32, FP16 [rows, inter].
 */
__global__ void situ_kernel(half2 *out, const half2 *gate_up, int pairs, int64_t total, float gate_cap,
                            float up_cap) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const int64_t row = i / pairs;
  const int col = static_cast<int>(i - row * pairs);
  const float2 g = __half22float2(gate_up[row * 2 * pairs + col]);
  const float2 u = __half22float2(gate_up[row * 2 * pairs + pairs + col]);
  const float ax = gate_cap * tanhf(g.x / gate_cap) / (1.0f + __expf(-g.x)) * up_cap * tanhf(u.x / up_cap);
  const float ay = gate_cap * tanhf(g.y / gate_cap) / (1.0f + __expf(-g.y)) * up_cap * tanhf(u.y / up_cap);
  out[i] = __floats2half2_rn(ax, ay);
}

/*
 * Message gate inputs: one block per (gate, token). z[g, t] = [rms(x_g[t]); rms(m_g[t])] (FP32 [gates, T, 2 dim]),
 * without weights. x_g = x + g * x_gate_ld, m_g = m + g * m_gate_ld (row strides x_ld, m_ld).
 */
__global__ void gate_prep_kernel(float *z, const float *x, int64_t x_ld, int64_t x_gate_ld, const float *m,
                                 int64_t m_ld, int64_t m_gate_ld, int tokens, int dim, float eps) {
  __shared__ float scratch[32];
  const int t = blockIdx.x;
  const int g = blockIdx.y;
  const float *xr = x + g * x_gate_ld + t * x_ld;
  const float *mr = m + g * m_gate_ld + t * m_ld;
  float *zr = z + (static_cast<int64_t>(g) * tokens + t) * 2 * dim;
  float sx = 0.0f, sm = 0.0f;
  for (int c = threadIdx.x; c < dim; c += blockDim.x) {
    sx += xr[c] * xr[c];
    sm += mr[c] * mr[c];
  }
  const float ix = rsqrtf(block_sum(sx, scratch) / dim + eps);
  const float im = rsqrtf(block_sum(sm, scratch) / dim + eps);
  for (int c = threadIdx.x; c < dim; c += blockDim.x) {
    zr[c] = xr[c] * ix;
    zr[dim + c] = mr[c] * im;
  }
}

/*
 * Message gate outputs: one block per (gate, token). y = (1 - tanh(f)) x + tanh(gn) m with fg[g, t] = [f | gn] (FP32
 * [gates, T, 2 dim]), then FP16 rms(y) * weight_g to out (row stride out_ld, gate stride out_gate_ld; weight_g =
 * weight + g * weight_ld).
 */
__global__ void gate_out_kernel(half *out, int64_t out_ld, int64_t out_gate_ld, const float *fg, const float *x,
                                int64_t x_ld, int64_t x_gate_ld, const float *m, int64_t m_ld, int64_t m_gate_ld,
                                const float *weight, int64_t weight_ld, int tokens, int dim, float eps) {
  __shared__ float scratch[32];
  extern __shared__ float y[];
  const int t = blockIdx.x;
  const int g = blockIdx.y;
  const float *xr = x + g * x_gate_ld + t * x_ld;
  const float *mr = m + g * m_gate_ld + t * m_ld;
  const float *fr = fg + (static_cast<int64_t>(g) * tokens + t) * 2 * dim;
  float s = 0.0f;
  for (int c = threadIdx.x; c < dim; c += blockDim.x) {
    const float v = (1.0f - tanhf(fr[c])) * xr[c] + tanhf(fr[dim + c]) * mr[c];
    y[c] = v;
    s += v * v;
  }
  const float inv = rsqrtf(block_sum(s, scratch) / dim + eps);
  const float *w = weight + g * weight_ld;
  half *o = out + g * out_gate_ld + t * out_ld;
  for (int c = threadIdx.x; c < dim; c += blockDim.x) o[c] = __float2half_rn(y[c] * inv * w[c]);
}

constexpr int kGateTokens = 16;

__device__ __forceinline__ float bf16_bits(uint16_t b) { return __uint_as_float(static_cast<uint32_t>(b) << 16); }

/*
 * Message gates, step 1 of 3 (decode and verify steps, at most kGateTokens tokens): u[g, t, r] = sum_c D_g[r, c] z[c]
 * with z = [x / rms(x); m / rms(m)] of token t (no weights). One block per (gate, row r of D: BF16 bits [gates, rank,
 * 2 dim]); one pass gives the dot products of the row with the raw x and m of each token and their sums of squares,
 * which scale the dot products afterwards. The first block also zeroes ssq (FP32 [2, gates, tokens]; the int view of
 * ssq[1] holds the block counters of step 2, ssq[0] is not used).
 */
__global__ void gate_down_kernel(float *u, float *ssq, const uint16_t *down, const float *x, int64_t x_ld,
                                 int64_t x_gate_ld, const float *m, int64_t m_ld, int64_t m_gate_ld, int tokens,
                                 int dim, int rank, float eps) {
  __shared__ float part[8][4 * kGateTokens];
  const int g = blockIdx.x, r = blockIdx.y;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const float *xg = x + g * x_gate_ld;
  const float *mg = m + g * m_gate_ld;
  if (blockIdx.x == 0 && blockIdx.y == 0)
    for (int i = threadIdx.x; i < 2 * gridDim.x * tokens; i += blockDim.x) ssq[i] = 0.0f;
  const uint16_t *row = down + (static_cast<int64_t>(g) * rank + r) * 2 * dim;
  float acc[4][kGateTokens];
#pragma unroll
  for (int t = 0; t < kGateTokens; ++t) acc[0][t] = acc[1][t] = acc[2][t] = acc[3][t] = 0.0f;
  for (int c = threadIdx.x; c < dim; c += blockDim.x) {
    const float dx = bf16_bits(row[c]), dm = bf16_bits(row[dim + c]);
#pragma unroll
    for (int t = 0; t < kGateTokens; ++t) {
      if (t < tokens) {
        const float a = xg[t * x_ld + c], b = mg[t * m_ld + c];
        acc[0][t] += dx * a;
        acc[1][t] += dm * b;
        acc[2][t] += a * a;
        acc[3][t] += b * b;
      }
    }
  }
#pragma unroll
  for (int t = 0; t < kGateTokens; ++t) {
    if (t >= tokens) break;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float v = warp_sum(acc[k][t]);
      if (lane == 0) part[warp][k * kGateTokens + t] = v;
    }
  }
  __syncthreads();
  if (warp == 0) {
    for (int t = lane; t < tokens; t += 32) {
      float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (int w = 0; w < (blockDim.x >> 5); ++w) {
#pragma unroll
        for (int k = 0; k < 4; ++k) s[k] += part[w][k * kGateTokens + t];
      }
      u[(static_cast<int64_t>(g) * tokens + t) * rank + r] =
          s[0] * rsqrtf(s[2] / dim + eps) + s[1] * rsqrtf(s[3] / dim + eps);
    }
  }
}

/*
 * Message gates, step 1 of 3, for rows of 16-byte vectors (dim a multiple of 8, at most 256 * V; x and m rows
 * 16-byte aligned): the same u as gate_down_kernel. One warp per row r of D (grid (gates, rank / 8, token groups of
 * tpb), 8 warps): the warp loads its row once (V vectors of 8 BF16 per lane for each half) and runs over the tokens
 * of its group; each warp sums the squares of x and m itself. All loads of a token go out together, so a decode step
 * waits for few round trips. A token's sums do not depend on its group.
 */
template <int V>
__global__ void __launch_bounds__(256) gate_down_rows_kernel(float *u, float *ssq, const uint16_t *down, const float *x,
                                                             int64_t x_ld, int64_t x_gate_ld, const float *m,
                                                             int64_t m_ld, int64_t m_gate_ld, int tokens, int dim,
                                                             int rank, float eps, int tpb) {
  const int g = blockIdx.x;
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.y * 8 + (threadIdx.x >> 5);
  if (blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0)
    for (int i = threadIdx.x; i < 2 * gridDim.x * tokens; i += blockDim.x) ssq[i] = 0.0f;
  if (r >= rank) return;
  const int vecs = dim / 8;
  const uint4 *row = reinterpret_cast<const uint4 *>(down + (static_cast<int64_t>(g) * rank + r) * 2 * dim);
  uint4 wx[V];
  uint4 wm[V];
#pragma unroll
  for (int i = 0; i < V; ++i) {
    const int c = lane + 32 * i;
    wx[i] = c < vecs ? row[c] : make_uint4(0, 0, 0, 0);
    wm[i] = c < vecs ? row[vecs + c] : make_uint4(0, 0, 0, 0);
  }
  const int t_end = min(tokens, static_cast<int>(blockIdx.z + 1) * tpb);
  for (int t = blockIdx.z * tpb; t < t_end; ++t) {
    const float4 *xr = reinterpret_cast<const float4 *>(x + g * x_gate_ld + t * x_ld);
    const float4 *mr = reinterpret_cast<const float4 *>(m + g * m_gate_ld + t * m_ld);
    float dx = 0.0f, dm = 0.0f, sx = 0.0f, sm = 0.0f;
#pragma unroll
    for (int i = 0; i < V; ++i) {
      const int c = lane + 32 * i;
      if (c >= vecs) continue;
      const float4 a[2] = {xr[2 * c], xr[2 * c + 1]};
      const float4 b[2] = {mr[2 * c], mr[2 * c + 1]};
      const uint32_t px[4] = {wx[i].x, wx[i].y, wx[i].z, wx[i].w};
      const uint32_t pm[4] = {wm[i].x, wm[i].y, wm[i].z, wm[i].w};
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        dx += __uint_as_float(px[2 * h] << 16) * a[h].x + __uint_as_float(px[2 * h] & 0xffff0000u) * a[h].y +
              __uint_as_float(px[2 * h + 1] << 16) * a[h].z + __uint_as_float(px[2 * h + 1] & 0xffff0000u) * a[h].w;
        dm += __uint_as_float(pm[2 * h] << 16) * b[h].x + __uint_as_float(pm[2 * h] & 0xffff0000u) * b[h].y +
              __uint_as_float(pm[2 * h + 1] << 16) * b[h].z + __uint_as_float(pm[2 * h + 1] & 0xffff0000u) * b[h].w;
        sx += a[h].x * a[h].x + a[h].y * a[h].y + a[h].z * a[h].z + a[h].w * a[h].w;
        sm += b[h].x * b[h].x + b[h].y * b[h].y + b[h].z * b[h].z + b[h].w * b[h].w;
      }
    }
    dx = warp_sum(dx);
    dm = warp_sum(dm);
    sx = warp_sum(sx);
    sm = warp_sum(sm);
    if (lane == 0) u[(static_cast<int64_t>(g) * tokens + t) * rank + r] = dx * rsqrtf(sx / dim + eps) +
                                                                          dm * rsqrtf(sm / dim + eps);
  }
}

/*
 * Message gates, steps 2 and 3: one thread per channel c of gate g and token t (grid (gates, tokens, dim / 256)):
 * f = F_g[c] . u, gn = G_g[c] . u (fg: BF16 bits [gates, 2, dim, rank]: the forget rows, then the gain rows; rank a
 * multiple of 8), y = (1 - tanh(f)) x + tanh(gn) m into y (FP32 [gates, tokens, dim]). The last block of (g, t) to
 * finish (counters: the int view of ssq[1], zero before) sums the squares of the whole y row in a fixed order (each
 * thread its channels in order, then block_sum), so the result does not depend on the order in which the blocks
 * finish, and writes the row: out (FP16, gate stride out_gate_ld, row stride out_ld) = y * rsqrt(sum / dim + eps) *
 * weight_g.
 */
__global__ void __launch_bounds__(256) gate_up_kernel(half *out, int64_t out_ld, int64_t out_gate_ld, float *y,
                                                      float *ssq, const float *u, const uint16_t *fg, const float *x,
                                                      int64_t x_ld, int64_t x_gate_ld, const float *m, int64_t m_ld,
                                                      int64_t m_gate_ld, const float *weight, int64_t weight_ld,
                                                      int tokens, int dim, int rank, float eps) {
  extern __shared__ float us[];
  __shared__ float scratch[32];
  __shared__ int last;
  const int g = blockIdx.x, t = blockIdx.y;
  const int c = blockIdx.z * blockDim.x + threadIdx.x;
  const int64_t row = static_cast<int64_t>(g) * tokens + t;
  for (int i = threadIdx.x; i < rank; i += blockDim.x) us[i] = u[row * rank + i];
  __syncthreads();
  float v = 0.0f;
  if (c < dim) {
    const uint16_t *fr = fg + (static_cast<int64_t>(g) * 2 * dim + c) * rank;
    const uint16_t *gr = fr + static_cast<int64_t>(dim) * rank;
    float f = 0.0f, gn = 0.0f;
#pragma unroll 4
    for (int i = 0; i < rank; i += 8) {
      const uint4 a = *reinterpret_cast<const uint4 *>(fr + i);
      const uint4 b = *reinterpret_cast<const uint4 *>(gr + i);
      const uint32_t aw[4] = {a.x, a.y, a.z, a.w}, bw[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        f += __uint_as_float(aw[j] << 16) * us[i + 2 * j] + __uint_as_float(aw[j] & 0xffff0000u) * us[i + 2 * j + 1];
        gn += __uint_as_float(bw[j] << 16) * us[i + 2 * j] + __uint_as_float(bw[j] & 0xffff0000u) * us[i + 2 * j + 1];
      }
    }
    v = (1.0f - tanhf(f)) * x[g * x_gate_ld + t * x_ld + c] + tanhf(gn) * m[g * m_gate_ld + t * m_ld + c];
    y[row * dim + c] = v;
  }
  int *counters = reinterpret_cast<int *>(ssq + gridDim.x * tokens);
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) last = atomicAdd(counters + row, 1) == static_cast<int>(gridDim.z) - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  const float *yr = y + row * dim;
  float sq = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    const float yi = __ldcg(yr + i);
    sq += yi * yi;
  }
  const float inv = rsqrtf(block_sum(sq, scratch) / dim + eps);
  const float *w = weight + g * weight_ld;
  half *o = out + g * out_gate_ld + t * out_ld;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) o[i] = __float2half_rn(__ldcg(yr + i) * inv * w[i]);
}

constexpr int kGateUpRank = 64;
constexpr int kGateTokenGroup = 8;

/*
 * Message gates, steps 2 and 3, for steps of more than kGateTokens tokens with rank kGateUpRank (the row-invariant
 * mode): the operations of gate_up_kernel for each (gate, token, channel), in the same order, with the tokens in a loop
 * of the block. One block per (gate, 256 channels, group of tpb tokens); each thread keeps the forget and gain rows of
 * its channel in registers, so a block reads them once for its tokens. The last block of a row to finish writes it,
 * as in gate_up_kernel.
 */
__global__ void __launch_bounds__(256) gate_up_tokens_kernel(half *out, int64_t out_ld, int64_t out_gate_ld, float *y,
                                                             float *ssq, const float *u, const uint16_t *fg,
                                                             const float *x, int64_t x_ld, int64_t x_gate_ld,
                                                             const float *m, int64_t m_ld, int64_t m_gate_ld,
                                                             const float *weight, int64_t weight_ld, int tokens,
                                                             int dim, float eps, int tpb) {
  constexpr int rank = kGateUpRank;
  __shared__ float uall[kGateTokenGroup * kGateUpRank];
  __shared__ float scratch[32];
  __shared__ int last;
  const int g = blockIdx.x;
  const int c = blockIdx.y * blockDim.x + threadIdx.x;
  const int t0 = blockIdx.z * tpb, t1 = min(tokens, t0 + tpb);
  for (int i = threadIdx.x; i < (t1 - t0) * rank; i += blockDim.x)
    uall[i] = u[(static_cast<int64_t>(g) * tokens + t0) * rank + i];
  uint4 fa[rank / 8], gb[rank / 8];
  if (c < dim) {
    const uint16_t *fr = fg + (static_cast<int64_t>(g) * 2 * dim + c) * rank;
    const uint16_t *gr = fr + static_cast<int64_t>(dim) * rank;
#pragma unroll
    for (int k = 0; k < rank / 8; ++k) {
      fa[k] = *reinterpret_cast<const uint4 *>(fr + 8 * k);
      gb[k] = *reinterpret_cast<const uint4 *>(gr + 8 * k);
    }
  }
  __syncthreads();
  int *counters = reinterpret_cast<int *>(ssq + gridDim.x * tokens);
  for (int t = t0; t < t1; ++t) {
    const float *us = uall + (t - t0) * rank;
    const int64_t row = static_cast<int64_t>(g) * tokens + t;
    if (c < dim) {
      float f = 0.0f, gn = 0.0f;
#pragma unroll
      for (int i = 0; i < rank; i += 8) {
        const uint4 a = fa[i / 8];
        const uint4 b = gb[i / 8];
        const uint32_t aw[4] = {a.x, a.y, a.z, a.w}, bw[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          f += __uint_as_float(aw[j] << 16) * us[i + 2 * j] + __uint_as_float(aw[j] & 0xffff0000u) * us[i + 2 * j + 1];
          gn += __uint_as_float(bw[j] << 16) * us[i + 2 * j] + __uint_as_float(bw[j] & 0xffff0000u) * us[i + 2 * j + 1];
        }
      }
      const float v = (1.0f - tanhf(f)) * x[g * x_gate_ld + t * x_ld + c] + tanhf(gn) * m[g * m_gate_ld + t * m_ld + c];
      y[row * dim + c] = v;
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(counters + row, 1) == static_cast<int>(gridDim.y) - 1;
    __syncthreads();
    if (!last) continue;
    __threadfence();
    const float *yr = y + row * dim;
    float sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
      const float yi = __ldcg(yr + i);
      sq += yi * yi;
    }
    const float inv = rsqrtf(block_sum(sq, scratch) / dim + eps);
    const float *w = weight + g * weight_ld;
    half *o = out + g * out_gate_ld + t * out_ld;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) o[i] = __float2half_rn(__ldcg(yr + i) * inv * w[i]);
  }
}

}  // namespace
}  // namespace seventy

SEVENTY_API int seventy_inkling_mix(float *mixed, int64_t mixed_ld, int64_t mixed_q_ld, void *normed,
                                    int64_t normed_ld, int64_t normed_q_ld, float *cur_normed, const float *blocks,
                                    int64_t block_ld, int num_blocks,
                                    const float *cur, const float *query, int num_queries, const float *weight,
                                    int weight_ld, int tokens, int dim, float mix_eps, float norm_eps,
                                    cudaStream_t stream) {
  using namespace seventy;
  if (cur == nullptr || query == nullptr || tokens < 0 || dim <= 0 || num_blocks < 0 ||
      num_blocks > kMixStates - 1 || num_queries <= 0 || (num_blocks > 0 && blocks == nullptr) ||
      (normed != nullptr && weight == nullptr) || (mixed == nullptr && normed == nullptr && cur_normed == nullptr))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (tokens == 0) return SEVENTY_OK;
  const int ept = (dim + kMixThreads - 1) / kMixThreads;
  half *nh = static_cast<half *>(normed);
  const int64_t grid = static_cast<int64_t>(tokens) * num_queries;
  if (grid > 2147483647LL) return SEVENTY_ERR_INVALID_ARGUMENT;
#define SEVENTY_MIX(E, S)                                                                                            \
  mix_kernel<E, S><<<static_cast<unsigned>(grid), kMixThreads, 0, stream>>>(                                         \
      mixed, mixed_ld, mixed_q_ld, nh, normed_ld, normed_q_ld, cur_normed, blocks, block_ld, num_blocks, cur, query, \
      num_queries, weight, weight_ld, dim, mix_eps, norm_eps)
#define SEVENTY_MIX_EPT(E)                    \
  case E:                                     \
    if (num_blocks <= 4) {                    \
      SEVENTY_MIX(E, 5);                      \
    } else {                                  \
      SEVENTY_MIX(E, kMixStates);             \
    }                                         \
    break;
  switch (ept <= 4 ? 4 : ept <= 8 ? 8 : ept <= 9 ? 9 : ept <= 12 ? 12 : ept <= 16 ? 16 : 0) {
    SEVENTY_MIX_EPT(4)
    SEVENTY_MIX_EPT(8)
    SEVENTY_MIX_EPT(9)
    SEVENTY_MIX_EPT(12)
    SEVENTY_MIX_EPT(16)
    default:
      return SEVENTY_ERR_INVALID_ARGUMENT;
  }
#undef SEVENTY_MIX_EPT
#undef SEVENTY_MIX
  return launch_status();
}

SEVENTY_API int seventy_inkling_rms(float *out32, void *out16, const float *x, int64_t x_ld, const float *w32,
                                    const float *w16, int tokens, int dim, float eps32, float eps16,
                                    cudaStream_t stream) {
  using namespace seventy;
  if (x == nullptr || tokens < 0 || dim <= 0 || x_ld < dim || (out32 == nullptr && out16 == nullptr))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (tokens == 0) return SEVENTY_OK;
  const int ept = (dim + kMixThreads - 1) / kMixThreads;
  half *o16 = static_cast<half *>(out16);
#define SEVENTY_RMS(E)                                                                                    \
  case E:                                                                                                 \
    rms_kernel<E><<<static_cast<unsigned>(tokens), kMixThreads, 0, stream>>>(out32, o16, x, x_ld, w32, w16, dim, \
                                                                            eps32, eps16);                \
    break;
  switch (ept <= 4 ? 4 : ept <= 8 ? 8 : ept <= 9 ? 9 : ept <= 12 ? 12 : ept <= 16 ? 16 : 0) {
    SEVENTY_RMS(4)
    SEVENTY_RMS(8)
    SEVENTY_RMS(9)
    SEVENTY_RMS(12)
    SEVENTY_RMS(16)
    default:
      return SEVENTY_ERR_INVALID_ARGUMENT;
  }
#undef SEVENTY_RMS
  return launch_status();
}

SEVENTY_API int seventy_inkling_situ(void *out, const void *gate_up, int64_t rows, int inter, float gate_cap,
                                     float up_cap, cudaStream_t stream) {
  using namespace seventy;
  if (out == nullptr || gate_up == nullptr || rows < 0 || inter <= 0 || inter % 2 || gate_cap <= 0 || up_cap <= 0)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (!aligned(out, 4) || !aligned(gate_up, 4)) return SEVENTY_ERR_MISALIGNED;
  const int64_t total = rows * (inter / 2);
  if (total == 0) return SEVENTY_OK;
  situ_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
      static_cast<half2 *>(out), static_cast<const half2 *>(gate_up), inter / 2, total, gate_cap, up_cap);
  return launch_status();
}

SEVENTY_API int seventy_inkling_gate_prep(float *z, const float *x, int64_t x_ld, int64_t x_gate_ld, const float *m,
                                          int64_t m_ld, int64_t m_gate_ld, int gates, int tokens, int dim, float eps,
                                          cudaStream_t stream) {
  using namespace seventy;
  if (z == nullptr || x == nullptr || m == nullptr || gates <= 0 || gates > 65535 || tokens < 0 || dim <= 0)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (tokens == 0) return SEVENTY_OK;
  gate_prep_kernel<<<dim3(tokens, gates), 256, 0, stream>>>(z, x, x_ld, x_gate_ld, m, m_ld, m_gate_ld, tokens, dim,
                                                            eps);
  return launch_status();
}

SEVENTY_API int seventy_inkling_gate_out(void *out, int64_t out_ld, int64_t out_gate_ld, const float *fg,
                                         const float *x, int64_t x_ld, int64_t x_gate_ld, const float *m,
                                         int64_t m_ld, int64_t m_gate_ld, const float *weight, int64_t weight_ld,
                                         int gates, int tokens, int dim, float eps, cudaStream_t stream) {
  using namespace seventy;
  if (out == nullptr || fg == nullptr || x == nullptr || m == nullptr || weight == nullptr || gates <= 0 ||
      gates > 65535 || tokens < 0 || dim <= 0 || dim * sizeof(float) > 40000)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (tokens == 0) return SEVENTY_OK;
  gate_out_kernel<<<dim3(tokens, gates), 256, dim * sizeof(float), stream>>>(
      static_cast<half *>(out), out_ld, out_gate_ld, fg, x, x_ld, x_gate_ld, m, m_ld, m_gate_ld, weight, weight_ld,
      tokens, dim, eps);
  return launch_status();
}

SEVENTY_API int seventy_inkling_gates_fused(void *out, int64_t out_ld, int64_t out_gate_ld, float *u, float *y,
                                            float *ssq, const uint16_t *down, const uint16_t *fg, const float *x,
                                            int64_t x_ld, int64_t x_gate_ld, const float *m, int64_t m_ld,
                                            int64_t m_gate_ld, const float *weight, int64_t weight_ld, int gates,
                                            int tokens, int dim, int rank, float eps, cudaStream_t stream) {
  using namespace seventy;
  if (out == nullptr || u == nullptr || y == nullptr || ssq == nullptr || down == nullptr || fg == nullptr ||
      x == nullptr || m == nullptr || weight == nullptr || gates <= 0 || tokens < 0 || gates * tokens > 256 ||
      dim <= 0 || rank <= 0 || rank % 8 || rank > 1024)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (!aligned(fg, 16)) return SEVENTY_ERR_MISALIGNED;
  if (tokens == 0) return SEVENTY_OK;
  const bool rows = dim % 8 == 0 && dim <= 256 * 9 && aligned(down, 16) && aligned(x, 16) && aligned(m, 16) &&
                    x_ld % 4 == 0 && x_gate_ld % 4 == 0 && m_ld % 4 == 0 && m_gate_ld % 4 == 0;
  if (!rows && tokens > kGateTokens) return SEVENTY_ERR_INVALID_ARGUMENT;
  const bool many = tokens > kGateTokens;
  const int tpb = many ? kGateTokenGroup : tokens;
  const int groups = (tokens + tpb - 1) / tpb;
  if (rows) {
    gate_down_rows_kernel<9><<<dim3(gates, (rank + 7) / 8, groups), 256, 0, stream>>>(
        u, ssq, down, x, x_ld, x_gate_ld, m, m_ld, m_gate_ld, tokens, dim, rank, eps, tpb);
  } else {
    gate_down_kernel<<<dim3(gates, rank), 256, 0, stream>>>(
        u, ssq, down, x, x_ld, x_gate_ld, m, m_ld, m_gate_ld, tokens, dim, rank, eps);
  }
  if (many && rank == kGateUpRank) {
    gate_up_tokens_kernel<<<dim3(gates, (dim + 255) / 256, groups), 256, 0, stream>>>(
        static_cast<half *>(out), out_ld, out_gate_ld, y, ssq, u, fg, x, x_ld, x_gate_ld, m, m_ld, m_gate_ld, weight,
        weight_ld, tokens, dim, eps, tpb);
    return launch_status();
  }
  gate_up_kernel<<<dim3(gates, tokens, (dim + 255) / 256), 256, rank * sizeof(float), stream>>>(
      static_cast<half *>(out), out_ld, out_gate_ld, y, ssq, u, fg, x, x_ld, x_gate_ld, m, m_ld, m_gate_ld, weight,
      weight_ld, tokens, dim, rank, eps);
  return launch_status();
}
