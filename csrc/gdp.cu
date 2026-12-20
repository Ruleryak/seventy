#include "common.cuh"

/*
 * Gated DeltaProduct (GDP, the linear attention of Mistral 5 Nano) for decode and verify steps (a few new tokens
 * per sequence), fused: causal convolution with the cached inputs, SiLU, L2 norms of q and of the nh keys, the
 * decay and write gates, the nh delta-rule steps of each token, the output and the gated RMS norm. The definition is
 * seventy/ops/gdp_reference.py. Prefill (long token runs) uses the chunked form (csrc/gdp_chunk.cu).
 *
 * Per token, with the state S [Dv = 64, Dk = 128] of a head, a = exp(g), the L2-normalized keys k_j and query q
 * (q also scaled by 1 / sqrt(Dk)):
 *   S = a S;  for j < nh: S = S + beta_j (v_j - S k_j) k_j^T;  o = S q;
 *   out = rms_norm(o * silu(z)) * w (over the head's 64 values, one weight per value column of every head).
 * All nh steps start from the decayed state S0 = a S: with d_j = S0 k_j, the step coefficients are
 *   c_j = beta_j (v_j - d_j - sum_{i < j} c_i (k_i . k_j)),  S' = S0 + sum_j c_j k_j^T,
 *   o = S0 q + sum_j c_j (k_j . q).
 * So one pass over the state gives every dot product of a token, and one more pass adds the nh updates. The
 * convolution output and o are rounded to FP16 where the chunked prefill keeps them in FP16; the convolution sums
 * its taps in the order of the prefill kernel, so decode and prefill give the same convolution output.
 *
 * The rows of S (value columns) are independent, so a head can split over kS blocks (1, 2 or 4) of 64 / kS rows:
 * few sequences then use more SMs. Row r of a block belongs to the 8 lanes 8 r .. 8 r + 7; lane p keeps the columns
 * 4 p + 32 c .. + 3 (c < 4) in registers, so the state loads and stores are coalesced 16-byte accesses and the 8
 * lanes of a row read different shared-memory banks. The state is read once and written once. The query and key heads
 * are the value heads (n_qk_heads == n_v_heads). Every block of a head runs the convolution of q and k and of its own
 * value rows. With kS > 1 the blocks of a head finish together through a counter: each block writes o * silu(z) of
 * its rows and its part of the sum of squares to a workspace, and the last block of the head to arrive (atomic count;
 * the counter returns to 0 for the next launch, so CUDA graphs can replay it) applies the RMS norm to all 64 values
 * and writes the q and k convolution history, which the other blocks no longer read. Each block writes its own state
 * rows and value history.
 *
 * The tokens run in chunks of kChunk. Per chunk, everything that does not depend on the state runs first, for all
 * tokens of the chunk in parallel: the block's columns of the y rows and the convolution history go to shared memory
 * with 16-byte loads (scalar loads where y or the history is not 16-byte aligned; the first chunk's loads are issued
 * with the state loads), the convolution runs in place (a thread per channel), the gates, then per token one warp for
 * the norms and the dot products k_i . k_j and k_j . q. The token loop then has no barrier.
 *
 * Speculative decoding runs the kernel twice, as csrc/gdn.cu does: the verify pass (commit = 0) computes the
 * outputs of all drafted tokens and leaves the state and the convolution history untouched; after acceptance, the
 * commit pass (commit_lens, out may be null) replays only the first commit_lens[b] rows of each sequence and writes
 * the state back. seventy_gdp_commit_layers runs the commit pass of many layers in one launch (blockIdx.y is the
 * layer; the arrays of layer l are at fixed strides from those of layer 0).
 */

namespace seventy {
namespace {

constexpr int kGdpDk = 128;
constexpr int kGdpDv = 64;
constexpr int kGdpLanes = 8;
constexpr int kGdpPer = kGdpDk / kGdpLanes;
constexpr int kGdpChunk = 8;
constexpr int kGdpThreads1 = kGdpDv * kGdpLanes;

__device__ __forceinline__ float gdp_round_half(float x) { return __half2float(__float2half_rn(x)); }

__device__ __forceinline__ float gdp_softplus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

__device__ __forceinline__ float gdp_silu(float x) { return __fdividef(x, 1.0f + __expf(-x)); }

__device__ __forceinline__ float dot4(float4 a, float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }

__device__ __forceinline__ float4 lds4(const float *p) {
  float4 v;
  const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(p));
  asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a));
  return v;
}

__device__ __forceinline__ float4 half4_to_float4(uint2 v) {
  const float2 lo = __half22float2(*reinterpret_cast<const half2 *>(&v.x));
  const float2 hi = __half22float2(*reinterpret_cast<const half2 *>(&v.y));
  return make_float4(lo.x, lo.y, hi.x, hi.y);
}

/*
 * The columns of one head in a row of y, in the order the kernel keeps them (raw index i): the convolution channels
 * q (128), k (nh * 128), v (nh * 64), then z (64), b (nh) and a (1). A block of split s uses q, k, and the rows
 * s * kR .. + kR of v and z; its channels lc are q, k, then the kR rows of each v_j.
 */
template <int kNh, int kS>
struct GdpShape {
  static constexpr int kChannels = kGdpDk + kNh * kGdpDk + kNh * kGdpDv;
  static constexpr int kValues = kGdpDk + kNh * kGdpDk;
  static constexpr int kZ = kChannels;
  static constexpr int kB = kZ + kGdpDv;
  static constexpr int kA = kB + kNh;
  static constexpr int kRaw = kA + 1;
  static constexpr int kPitch = (kRaw + 7) / 8 * 8;
  static constexpr int kR = kGdpDv / kS;
  static constexpr int kThreads = kGdpLanes * kR;
  static constexpr int kWarps = kThreads / 32;
  static constexpr int kChB = kValues + kNh * kR;
  static constexpr int kVecB = kValues / 8 + (kNh + 1) * kR / 8;
  static constexpr int kConvPer = (kChB + kThreads - 1) / kThreads;
  static constexpr int kPairs = kNh * (kNh - 1) / 2;
  static constexpr int kDots = kPairs + kNh;
  static constexpr int pair(int i, int j) { return i * (2 * kNh - i - 1) / 2 + (j - i - 1); }

  __device__ static int column(int i, int h, int heads) {
    if (i < kGdpDk) return h * kGdpDk + i;
    if (i < kValues) return heads * kGdpDk + h * kNh * kGdpDk + (i - kGdpDk);
    if (i < kZ) return heads * kValues + h * kNh * kGdpDv + (i - kValues);
    if (i < kB) return heads * kChannels + h * kGdpDv + (i - kZ);
    if (i < kA) return heads * kB + h * kNh + (i - kB);
    return heads * kA + h;
  }

  __device__ static int raw_of(int lc, int split) {
    if (lc < kValues) return lc;
    const int w = lc - kValues;
    return kValues + (w / kR) * kGdpDv + split * kR + w % kR;
  }

  __device__ static int vector_raw(int vi, int split) {
    if (vi < kValues / 8) return 8 * vi;
    const int w = vi - kValues / 8, seg = w / (kR / 8), off = 8 * (w % (kR / 8));
    return (seg < kNh ? kValues + seg * kGdpDv : kZ) + split * kR + off;
  }

  template <int kT1>
  __device__ static int history(int i, int split, int h, int heads) {
    if (i < kValues * kT1) {
      const int seg = i < kGdpDk * kT1 ? 0 : kGdpDk;
      return column(seg, h, heads) * kT1 + (i - seg * kT1);
    }
    const int w = i - kValues * kT1, seg = w / (kR * kT1);
    return column(kValues + seg * kGdpDv + split * kR, h, heads) * kT1 + w % (kR * kT1);
  }
};

template <int kNh, int kTaps, int kS>
__global__ void __launch_bounds__(GdpShape<kNh, kS>::kThreads, kS == 4 ? 2 : 1) gdp_recurrent_kernel(
    half *out, half *conv_state, float *state, const half *y, int ld, const float *conv_w, const float *a_log,
    const float *dt_bias, const float *norm_w, const int *query_start, const int *context_lens,
    const int *state_slots, const int *commit_lens, int commit, int heads, float eps, float decay_min, int64_t y_ls,
    int64_t conv_ls, int64_t state_ls, int params_ls, int vec_y, int vec_hist, float *work, int *counters) {
  using Shape = GdpShape<kNh, kS>;
  constexpr int kT1 = kTaps - 1;
  constexpr int kR = Shape::kR;
  constexpr int kThreads = Shape::kThreads;
  constexpr int kChB = Shape::kChB;
  __shared__ __align__(16) half raw[kGdpChunk][Shape::kPitch];
  __shared__ __align__(16) half hist[kChB * kT1];
  __shared__ __align__(16) float qk[kGdpChunk][1 + kNh][kGdpDk];
  __shared__ float os[kGdpChunk][kR];
  __shared__ float dots[kGdpChunk][Shape::kDots];
  __shared__ float decay_s[kGdpChunk];
  __shared__ float beta_s[kGdpChunk][kNh];
  __shared__ int last_s;

  const int bh = blockIdx.x / kS;
  const int split = blockIdx.x % kS;
  const int b = bh / heads;
  const int h = bh % heads;
  const int t0 = query_start[b];
  const int tokens = commit_lens != nullptr ? commit_lens[b] : query_start[b + 1] - t0;
  if (tokens <= 0) return;
  const bool fresh = context_lens[b] == 0;
  const int slot = state_slots[b];
  const int conv_dim = heads * Shape::kChannels;
  if (blockIdx.y > 0) {
    const int layer = blockIdx.y;
    y += layer * y_ls;
    conv_state += layer * conv_ls;
    state += layer * state_ls;
    if (params_ls) {
      conv_w += static_cast<int64_t>(layer) * conv_dim * kTaps;
      a_log += layer * heads;
      dt_bias += layer * heads;
      if (norm_w != nullptr) norm_w += layer * heads * kGdpDv;
    }
  }
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int row = tid / kGdpLanes;
  const int grow = split * kR + row;
  const int part = tid % kGdpLanes;
  const bool outputs = out != nullptr;
  float *ss_work = kS > 1 && outputs ? work + static_cast<int64_t>(query_start[gridDim.x / kS / heads]) * heads * kGdpDv
                                     : nullptr;

  float S[kGdpPer];
  float *sp = state + ((static_cast<int64_t>(slot) * heads + h) * kGdpDv + grow) * kGdpDk + part * 4;
#pragma unroll
  for (int c = 0; c < kGdpPer / 4; ++c) {
    const float4 x = fresh ? make_float4(0.0f, 0.0f, 0.0f, 0.0f) : *reinterpret_cast<const float4 *>(sp + 32 * c);
    S[4 * c] = x.x;
    S[4 * c + 1] = x.y;
    S[4 * c + 2] = x.z;
    S[4 * c + 3] = x.w;
  }

  half *hist_slot = conv_state + static_cast<int64_t>(slot) * conv_dim * kT1;
  constexpr int kHistVectors = kChB * kT1 / 8;
  constexpr int kHistPer = (kHistVectors + kThreads - 1) / kThreads;
  constexpr int kRowPer = (kGdpChunk * Shape::kVecB + kThreads - 1) / kThreads;
  uint4 hraw[kHistPer];
#pragma unroll
  for (int p = 0; p < kHistPer; ++p) {
    const int i = tid + p * kThreads;
    hraw[p] = (vec_hist && !fresh && i < kHistVectors)
                  ? *reinterpret_cast<const uint4 *>(hist_slot + Shape::template history<kT1>(8 * i, split, h, heads))
                  : make_uint4(0u, 0u, 0u, 0u);
  }
  const int n0 = min(kGdpChunk, tokens);
  uint4 yraw[kRowPer];
#pragma unroll
  for (int p = 0; p < kRowPer; ++p) {
    const int e = tid + p * kThreads;
    const int t = e / Shape::kVecB, i = Shape::vector_raw(e % Shape::kVecB, split);
    yraw[p] = (vec_y && e < n0 * Shape::kVecB)
                  ? *reinterpret_cast<const uint4 *>(y + static_cast<int64_t>(t0 + t) * ld + Shape::column(i, h, heads))
                  : make_uint4(0u, 0u, 0u, 0u);
  }
  half graw = __float2half(0.0f);
  if (vec_y && tid < n0 * (kNh + 1)) {
    const int t = tid / (kNh + 1), i = Shape::kB + tid % (kNh + 1);
    graw = y[static_cast<int64_t>(t0 + t) * ld + Shape::column(i, h, heads)];
  }
  float w[Shape::kConvPer][kTaps];
#pragma unroll
  for (int ci = 0; ci < Shape::kConvPer; ++ci) {
    const int lc = tid + ci * kThreads;
    const int col = Shape::column(Shape::raw_of(lc < kChB ? lc : 0, split), h, heads);
    const float *wp = conv_w + static_cast<int64_t>(col) * kTaps;
    if (kTaps == 4) {
      const float4 w4 = *reinterpret_cast<const float4 *>(wp);
      w[ci][0] = w4.x;
      w[ci][1] = w4.y;
      w[ci][2] = w4.z;
      w[ci][kTaps - 1] = w4.w;
    } else {
#pragma unroll
      for (int j = 0; j < kTaps; ++j) w[ci][j] = wp[j];
    }
  }
  const float decay_scale = -expf(a_log[h]);
  const float bias = dt_bias[h];
  const float nw0 = (kS == 1 && outputs) ? norm_w[h * kGdpDv + lane] : 0.0f;
  const float nw1 = (kS == 1 && outputs) ? norm_w[h * kGdpDv + lane + 32] : 0.0f;
  const float qscale = rsqrtf(static_cast<float>(kGdpDk));

  if (vec_hist) {
#pragma unroll
    for (int p = 0; p < kHistPer; ++p)
      if (tid + p * kThreads < kHistVectors) reinterpret_cast<uint4 *>(hist)[tid + p * kThreads] = hraw[p];
  } else {
    for (int i = tid; i < kChB * kT1; i += kThreads)
      hist[i] = fresh ? __float2half(0.0f) : hist_slot[Shape::template history<kT1>(i, split, h, heads)];
  }

  for (int c0 = 0; c0 < tokens; c0 += kGdpChunk) {
    const int n = min(kGdpChunk, tokens - c0);
    const half *rows = y + static_cast<int64_t>(t0 + c0) * ld;
    if (vec_y && c0 == 0) {
#pragma unroll
      for (int p = 0; p < kRowPer; ++p) {
        const int e = tid + p * kThreads;
        if (e < n * Shape::kVecB)
          *reinterpret_cast<uint4 *>(&raw[e / Shape::kVecB][Shape::vector_raw(e % Shape::kVecB, split)]) = yraw[p];
      }
      if (tid < n * (kNh + 1)) raw[tid / (kNh + 1)][Shape::kB + tid % (kNh + 1)] = graw;
    } else {
      for (int e = tid; e < n * Shape::kVecB * (vec_y ? 1 : 8); e += kThreads) {
        if (vec_y) {
          const int t = e / Shape::kVecB, i = Shape::vector_raw(e % Shape::kVecB, split);
          *reinterpret_cast<uint4 *>(&raw[t][i]) =
              *reinterpret_cast<const uint4 *>(rows + static_cast<int64_t>(t) * ld + Shape::column(i, h, heads));
        } else {
          const int t = e / (8 * Shape::kVecB), q = e % (8 * Shape::kVecB);
          const int i = Shape::vector_raw(q / 8, split) + q % 8;
          raw[t][i] = rows[static_cast<int64_t>(t) * ld + Shape::column(i, h, heads)];
        }
      }
      if (tid < n * (kNh + 1)) {
        const int t = tid / (kNh + 1), i = Shape::kB + tid % (kNh + 1);
        raw[t][i] = rows[static_cast<int64_t>(t) * ld + Shape::column(i, h, heads)];
      }
    }
    __syncthreads();

#pragma unroll
    for (int ci = 0; ci < Shape::kConvPer; ++ci) {
      const int lc = tid + ci * kThreads;
      if (lc < kChB) {
        const int ri = Shape::raw_of(lc, split);
        float win[kT1];
#pragma unroll
        for (int j = 0; j < kT1; ++j) win[j] = __half2float(hist[lc * kT1 + j]);
#pragma unroll 1
        for (int t = 0; t < n; ++t) {
          const float x = __half2float(raw[t][ri]);
          float acc = 0.0f;
#pragma unroll
          for (int j = 0; j < kT1; ++j) acc += w[ci][j] * win[j];
          acc += w[ci][kT1] * x;
#pragma unroll
          for (int j = 0; j < kT1 - 1; ++j) win[j] = win[j + 1];
          win[kT1 - 1] = x;
          raw[t][ri] = __float2half_rn(gdp_silu(acc));
        }
#pragma unroll
        for (int j = 0; j < kT1; ++j) hist[lc * kT1 + j] = __float2half_rn(win[j]);
      }
    }
    if (tid < n * (1 + kNh)) {
      const int t = tid / (1 + kNh), j = tid % (1 + kNh);
      if (j == 0) {
        const float a = __half2float(raw[t][Shape::kA]) + bias;
        decay_s[t] = expf(fmaxf(decay_scale * gdp_softplus(a), decay_min));
      } else {
        beta_s[t][j - 1] = 1.0f / (1.0f + expf(-__half2float(raw[t][Shape::kB + j - 1])));
      }
    }
    __syncthreads();

    for (int t = warp; t < n; t += Shape::kWarps) {
      float4 q4 = half4_to_float4(*reinterpret_cast<const uint2 *>(&raw[t][4 * lane]));
      float4 k4[kNh];
#pragma unroll
      for (int j = 0; j < kNh; ++j)
        k4[j] = half4_to_float4(*reinterpret_cast<const uint2 *>(&raw[t][kGdpDk + j * kGdpDk + 4 * lane]));
      float sums[1 + kNh + Shape::kDots];
      sums[0] = dot4(q4, q4);
#pragma unroll
      for (int j = 0; j < kNh; ++j) sums[1 + j] = dot4(k4[j], k4[j]);
#pragma unroll
      for (int i = 0; i < kNh; ++i) {
#pragma unroll
        for (int j = i + 1; j < kNh; ++j) sums[1 + kNh + Shape::pair(i, j)] = dot4(k4[i], k4[j]);
        sums[1 + kNh + Shape::kPairs + i] = dot4(k4[i], q4);
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1)
#pragma unroll
        for (int i = 0; i < 1 + kNh + Shape::kDots; ++i) sums[i] += __shfl_xor_sync(0xffffffffu, sums[i], off);
      const float qn = qscale * rsqrtf(sums[0] + 1e-6f);
      float kn[kNh];
#pragma unroll
      for (int j = 0; j < kNh; ++j) kn[j] = rsqrtf(sums[1 + j] + 1e-6f);
      reinterpret_cast<float4 *>(qk[t][0])[lane] = make_float4(q4.x * qn, q4.y * qn, q4.z * qn, q4.w * qn);
#pragma unroll
      for (int j = 0; j < kNh; ++j)
        reinterpret_cast<float4 *>(qk[t][1 + j])[lane] =
            make_float4(k4[j].x * kn[j], k4[j].y * kn[j], k4[j].z * kn[j], k4[j].w * kn[j]);
      if (lane == 0) {
#pragma unroll
        for (int i = 0; i < kNh; ++i) {
#pragma unroll
          for (int j = i + 1; j < kNh; ++j)
            dots[t][Shape::pair(i, j)] = sums[1 + kNh + Shape::pair(i, j)] * kn[i] * kn[j];
          dots[t][Shape::kPairs + i] = sums[1 + kNh + Shape::kPairs + i] * kn[i] * qn;
        }
      }
    }
    __syncthreads();

#pragma unroll 1
    for (int t = 0; t < n; ++t) {
      const float decay = decay_s[t];
      float pk[kNh], pq = 0.0f;
#pragma unroll
      for (int j = 0; j < kNh; ++j) pk[j] = 0.0f;
#pragma unroll
      for (int c = 0; c < kGdpPer / 4; ++c) {
        S[4 * c] *= decay;
        S[4 * c + 1] *= decay;
        S[4 * c + 2] *= decay;
        S[4 * c + 3] *= decay;
        const float4 s4 = make_float4(S[4 * c], S[4 * c + 1], S[4 * c + 2], S[4 * c + 3]);
        if (outputs) pq += dot4(s4, reinterpret_cast<const float4 *>(qk[t][0])[part + 8 * c]);
#pragma unroll
        for (int j = 0; j < kNh; ++j) pk[j] += dot4(s4, reinterpret_cast<const float4 *>(qk[t][1 + j])[part + 8 * c]);
      }
#pragma unroll
      for (int off = 1; off < kGdpLanes; off <<= 1) {
#pragma unroll
        for (int j = 0; j < kNh; ++j) pk[j] += __shfl_xor_sync(0xffffffffu, pk[j], off);
        if (outputs) pq += __shfl_xor_sync(0xffffffffu, pq, off);
      }
      float cf[kNh];
#pragma unroll
      for (int j = 0; j < kNh; ++j) {
        float d = pk[j];
#pragma unroll
        for (int i = 0; i < j; ++i) d += cf[i] * dots[t][Shape::pair(i, j)];
        cf[j] = beta_s[t][j] * (__half2float(raw[t][Shape::kValues + j * kGdpDv + grow]) - d);
      }
#pragma unroll
      for (int c = 0; c < kGdpPer / 4; ++c) {
#pragma unroll
        for (int j = 0; j < kNh; ++j) {
          const float4 k = lds4(&qk[t][1 + j][4 * part + 32 * c]);
          S[4 * c] += cf[j] * k.x;
          S[4 * c + 1] += cf[j] * k.y;
          S[4 * c + 2] += cf[j] * k.z;
          S[4 * c + 3] += cf[j] * k.w;
        }
      }
      if (outputs && part == 0) {
        float o = pq;
#pragma unroll
        for (int j = 0; j < kNh; ++j) o += cf[j] * dots[t][Shape::kPairs + j];
        os[t][row] = gdp_round_half(o);
      }
    }

    if (outputs) {
      __syncthreads();
      if (kS == 1) {
        if (warp < n) {
          const int t = warp;
          float x[2], ss = 0.0f;
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int v = lane + 32 * i;
            x[i] = os[t][v] * gdp_silu(__half2float(raw[t][Shape::kZ + v]));
            ss += x[i] * x[i];
          }
          const float r = rsqrtf(warp_sum(ss) / kGdpDv + eps);
          half *dst = out + static_cast<int64_t>(t0 + c0 + t) * heads * kGdpDv + h * kGdpDv;
#pragma unroll
          for (int i = 0; i < 2; ++i) dst[lane + 32 * i] = __float2half_rn(x[i] * r * (i == 0 ? nw0 : nw1));
        }
      } else {
        const int t = tid / kR, r = tid % kR;
        const bool valid = t < n;
        const float x = valid ? os[t][r] * gdp_silu(__half2float(raw[t][Shape::kZ + split * kR + r])) : 0.0f;
        const int64_t task = static_cast<int64_t>(t0 + c0 + t) * heads + h;
        if (valid) work[task * kGdpDv + split * kR + r] = x;
        float ss = x * x;
#pragma unroll
        for (int off = kR / 2; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
        if (valid && r == 0) ss_work[task * kS + split] = ss;
      }
    }
    __syncthreads();
  }

  if (kS > 1) {
    __threadfence();
    __syncthreads();
    if (tid == 0) last_s = atomicAdd(&counters[blockIdx.y * (gridDim.x / kS) + bh], 1) == kS - 1;
    __syncthreads();
    if (last_s) {
      __threadfence();
      if (outputs) {
        for (int e = tid; e < tokens * kGdpDv; e += kThreads) {
          const int t = e / kGdpDv, v = e % kGdpDv;
          const int64_t task = static_cast<int64_t>(t0 + t) * heads + h;
          float ss = 0.0f;
#pragma unroll
          for (int s = 0; s < kS; ++s) ss += __ldcg(ss_work + task * kS + s);
          const float r = rsqrtf(ss / kGdpDv + eps);
          out[task * kGdpDv + v] = __float2half_rn(__ldcg(work + task * kGdpDv + v) * r * norm_w[h * kGdpDv + v]);
        }
      }
      if (commit) {
        if (vec_hist) {
          for (int i = tid; i < Shape::kValues * kT1 / 8; i += kThreads)
            *reinterpret_cast<uint4 *>(hist_slot + Shape::template history<kT1>(8 * i, split, h, heads)) =
                reinterpret_cast<const uint4 *>(hist)[i];
        } else {
          for (int i = tid; i < Shape::kValues * kT1; i += kThreads)
            hist_slot[Shape::template history<kT1>(i, split, h, heads)] = hist[i];
        }
      }
      if (tid == 0) counters[blockIdx.y * (gridDim.x / kS) + bh] = 0;
    }
  }

  if (!commit) return;
#pragma unroll
  for (int c = 0; c < kGdpPer / 4; ++c)
    *reinterpret_cast<float4 *>(sp + 32 * c) = make_float4(S[4 * c], S[4 * c + 1], S[4 * c + 2], S[4 * c + 3]);
  const int first = kS == 1 ? 0 : Shape::kValues * kT1;
  if (vec_hist) {
    for (int i = first / 8 + tid; i < kHistVectors; i += kThreads)
      *reinterpret_cast<uint4 *>(hist_slot + Shape::template history<kT1>(8 * i, split, h, heads)) =
          reinterpret_cast<const uint4 *>(hist)[i];
  } else {
    for (int i = first + tid; i < kChB * kT1; i += kThreads)
      hist_slot[Shape::template history<kT1>(i, split, h, heads)] = hist[i];
  }
}

/*
 * The record of one (row, head) that gdp_front_kernel writes for gdp_state_kernel (FP32): the normalized q (scaled
 * by 1 / sqrt(Dk)) and keys, the values, the decay a = exp(g), the betas and the dot products k_i . k_j, k_j . q.
 */
template <int kNh>
struct GdpRecord {
  static constexpr int kQ = 0;
  static constexpr int kKeys = kGdpDk;
  static constexpr int kV = kGdpDk * (1 + kNh);
  static constexpr int kDecay = kV + kNh * kGdpDv;
  static constexpr int kBeta = kDecay + 1;
  static constexpr int kDots = kBeta + kNh;
  static constexpr int kSize = (kDots + GdpShape<kNh, 1>::kDots + 3) / 4 * 4;
};

/*
 * Many sequences, first kernel: one block of 128 threads per (sequence, head). Thread i runs the convolution of the 8
 * channels 8 i .. 8 i + 7 (q, k and v channels are in groups of 8, so the inputs, the 4 taps of each channel and the
 * history of the 8 channels are 16-byte loads), keeps the history in registers over the rows and writes it back when
 * it commits. Then a warp per row computes the norms and the dot products and writes the row's record. The state
 * kernel then needs few registers, so two of its blocks share an SM and the state traffic of one overlaps the
 * arithmetic of the other.
 */
template <int kNh, int kTaps>
__global__ void __launch_bounds__(128) gdp_front_kernel(
    float *rec, half *conv_state, const half *y, int ld, const float *conv_w, const float *a_log, const float *dt_bias,
    const int *query_start, const int *context_lens, const int *state_slots, const int *commit_lens, int commit,
    int heads, float decay_min) {
  using Shape = GdpShape<kNh, 1>;
  using Rec = GdpRecord<kNh>;
  constexpr int kCh = Shape::kChannels;
  constexpr int kT1 = kTaps - 1;
  constexpr int kGroups = kCh / 8;
  __shared__ __align__(16) half conv[kGdpChunk][Shape::kValues + kNh * kGdpDv];
  __shared__ float gates[kGdpChunk][1 + kNh];

  const int b = blockIdx.x / heads;
  const int h = blockIdx.x % heads;
  const int t0 = query_start[b];
  const int tokens = commit_lens != nullptr ? commit_lens[b] : query_start[b + 1] - t0;
  if (tokens <= 0) return;
  const bool fresh = context_lens[b] == 0;
  const int conv_dim = heads * kCh;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const bool owns = tid < kGroups;
  const int col = owns ? Shape::column(8 * tid, h, heads) : 0;
  half *hist = conv_state + (static_cast<int64_t>(state_slots[b]) * conv_dim + col) * kT1;
  float win[8][kT1], w[8][kTaps];
  if (owns) {
    uint4 hv[kT1];
#pragma unroll
    for (int i = 0; i < kT1; ++i) hv[i] = fresh ? make_uint4(0u, 0u, 0u, 0u) : reinterpret_cast<const uint4 *>(hist)[i];
    const half *hh = reinterpret_cast<const half *>(hv);
#pragma unroll
    for (int c = 0; c < 8; ++c)
#pragma unroll
      for (int j = 0; j < kT1; ++j) win[c][j] = __half2float(hh[c * kT1 + j]);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      if (kTaps == 4) {
        const float4 w4 = reinterpret_cast<const float4 *>(conv_w)[col + c];
        w[c][0] = w4.x;
        w[c][1] = w4.y;
        w[c][2] = w4.z;
        w[c][kTaps - 1] = w4.w;
      } else {
#pragma unroll
        for (int j = 0; j < kTaps; ++j) w[c][j] = conv_w[static_cast<int64_t>(col + c) * kTaps + j];
      }
    }
  }
  const float decay_scale = -expf(a_log[h]);
  const float bias = dt_bias[h];
  const float qscale = rsqrtf(static_cast<float>(kGdpDk));

  for (int c0 = 0; c0 < tokens; c0 += kGdpChunk) {
    const int n = min(kGdpChunk, tokens - c0);
    if (owns) {
#pragma unroll 1
      for (int t = 0; t < n; ++t) {
        const uint4 xv = *reinterpret_cast<const uint4 *>(y + static_cast<int64_t>(t0 + c0 + t) * ld + col);
        const half *xh = reinterpret_cast<const half *>(&xv);
        uint4 ov;
        half *oh = reinterpret_cast<half *>(&ov);
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          const float x = __half2float(xh[c]);
          float acc = 0.0f;
#pragma unroll
          for (int j = 0; j < kT1; ++j) acc += w[c][j] * win[c][j];
          acc += w[c][kT1] * x;
#pragma unroll
          for (int j = 0; j < kT1 - 1; ++j) win[c][j] = win[c][j + 1];
          win[c][kT1 - 1] = x;
          oh[c] = __float2half_rn(gdp_silu(acc));
        }
        *reinterpret_cast<uint4 *>(&conv[t][8 * tid]) = ov;
      }
    } else if (tid - kGroups < n * (1 + kNh)) {
      const int e = tid - kGroups, t = e / (1 + kNh), j = e % (1 + kNh);
      const half *row = y + static_cast<int64_t>(t0 + c0 + t) * ld;
      if (j == 0) {
        const float a = __half2float(row[Shape::column(Shape::kA, h, heads)]) + bias;
        gates[t][0] = expf(fmaxf(decay_scale * gdp_softplus(a), decay_min));
      } else {
        gates[t][j] = 1.0f / (1.0f + expf(-__half2float(row[Shape::column(Shape::kB + j - 1, h, heads)])));
      }
    }
    __syncthreads();
    for (int t = warp; t < n; t += 4) {
      float *r = rec + (static_cast<int64_t>(t0 + c0 + t) * heads + h) * Rec::kSize;
      float4 q4 = half4_to_float4(*reinterpret_cast<const uint2 *>(&conv[t][4 * lane]));
      float4 k4[kNh];
#pragma unroll
      for (int j = 0; j < kNh; ++j)
        k4[j] = half4_to_float4(*reinterpret_cast<const uint2 *>(&conv[t][kGdpDk + j * kGdpDk + 4 * lane]));
      float sums[1 + kNh + Shape::kDots];
      sums[0] = dot4(q4, q4);
#pragma unroll
      for (int j = 0; j < kNh; ++j) sums[1 + j] = dot4(k4[j], k4[j]);
#pragma unroll
      for (int i = 0; i < kNh; ++i) {
#pragma unroll
        for (int j = i + 1; j < kNh; ++j) sums[1 + kNh + Shape::pair(i, j)] = dot4(k4[i], k4[j]);
        sums[1 + kNh + Shape::kPairs + i] = dot4(k4[i], q4);
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1)
#pragma unroll
        for (int i = 0; i < 1 + kNh + Shape::kDots; ++i) sums[i] += __shfl_xor_sync(0xffffffffu, sums[i], off);
      const float qn = qscale * rsqrtf(sums[0] + 1e-6f);
      float kn[kNh];
#pragma unroll
      for (int j = 0; j < kNh; ++j) kn[j] = rsqrtf(sums[1 + j] + 1e-6f);
      reinterpret_cast<float4 *>(r + Rec::kQ)[lane] = make_float4(q4.x * qn, q4.y * qn, q4.z * qn, q4.w * qn);
#pragma unroll
      for (int j = 0; j < kNh; ++j)
        reinterpret_cast<float4 *>(r + Rec::kKeys + j * kGdpDk)[lane] =
            make_float4(k4[j].x * kn[j], k4[j].y * kn[j], k4[j].z * kn[j], k4[j].w * kn[j]);
#pragma unroll
      for (int i = lane; i < kNh * kGdpDv; i += 32) r[Rec::kV + i] = __half2float(conv[t][Shape::kValues + i]);
      if (lane <= kNh) r[Rec::kDecay + lane] = gates[t][lane];
      if (lane == 0) {
#pragma unroll
        for (int i = 0; i < kNh; ++i) {
#pragma unroll
          for (int j = i + 1; j < kNh; ++j)
            r[Rec::kDots + Shape::pair(i, j)] = sums[1 + kNh + Shape::pair(i, j)] * kn[i] * kn[j];
          r[Rec::kDots + Shape::kPairs + i] = sums[1 + kNh + Shape::kPairs + i] * kn[i] * qn;
        }
      }
    }
    __syncthreads();
  }
  if (!commit || !owns) return;
  uint4 hv[kT1];
  half *hh = reinterpret_cast<half *>(hv);
#pragma unroll
  for (int c = 0; c < 8; ++c)
#pragma unroll
    for (int j = 0; j < kT1; ++j) hh[c * kT1 + j] = __float2half_rn(win[c][j]);
#pragma unroll
  for (int i = 0; i < kT1; ++i) reinterpret_cast<uint4 *>(hist)[i] = hv[i];
}

/*
 * Many sequences, second kernel: one block of 512 threads per (sequence, head), two blocks per SM, runs the delta-rule
 * steps from the records (read through the L1 cache: every warp reads the same q and keys) and the gated RMS norm.
 */
template <int kNh>
__global__ void __launch_bounds__(kGdpThreads1, 2) gdp_state_kernel(
    half *out, float *state, const float *rec, const half *y, int ld, const float *norm_w, const int *query_start,
    const int *context_lens, const int *state_slots, const int *commit_lens, int commit, int heads, float eps) {
  using Shape = GdpShape<kNh, 1>;
  using Rec = GdpRecord<kNh>;
  __shared__ float os[kGdpChunk][kGdpDv];
  const int b = blockIdx.x / heads;
  const int h = blockIdx.x % heads;
  const int t0 = query_start[b];
  const int tokens = commit_lens != nullptr ? commit_lens[b] : query_start[b + 1] - t0;
  if (tokens <= 0) return;
  const bool fresh = context_lens[b] == 0;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int row = tid / kGdpLanes;
  const int part = tid % kGdpLanes;
  const bool outputs = out != nullptr;
  float S[kGdpPer];
  float *sp = state + ((static_cast<int64_t>(state_slots[b]) * heads + h) * kGdpDv + row) * kGdpDk + part * 4;
#pragma unroll
  for (int c = 0; c < kGdpPer / 4; ++c) {
    const float4 x = fresh ? make_float4(0.0f, 0.0f, 0.0f, 0.0f) : *reinterpret_cast<const float4 *>(sp + 32 * c);
    S[4 * c] = x.x;
    S[4 * c + 1] = x.y;
    S[4 * c + 2] = x.z;
    S[4 * c + 3] = x.w;
  }
  for (int c0 = 0; c0 < tokens; c0 += kGdpChunk) {
    const int n = min(kGdpChunk, tokens - c0);
#pragma unroll 1
    for (int t = 0; t < n; ++t) {
      const float *r = rec + (static_cast<int64_t>(t0 + c0 + t) * heads + h) * Rec::kSize;
      const float decay = __ldg(r + Rec::kDecay);
      float pk[kNh], pq = 0.0f;
#pragma unroll
      for (int j = 0; j < kNh; ++j) pk[j] = 0.0f;
#pragma unroll
      for (int c = 0; c < kGdpPer / 4; ++c) {
        S[4 * c] *= decay;
        S[4 * c + 1] *= decay;
        S[4 * c + 2] *= decay;
        S[4 * c + 3] *= decay;
        const float4 s4 = make_float4(S[4 * c], S[4 * c + 1], S[4 * c + 2], S[4 * c + 3]);
        if (outputs) pq += dot4(s4, __ldg(reinterpret_cast<const float4 *>(r + Rec::kQ) + part + 8 * c));
#pragma unroll
        for (int j = 0; j < kNh; ++j)
          pk[j] += dot4(s4, __ldg(reinterpret_cast<const float4 *>(r + Rec::kKeys + j * kGdpDk) + part + 8 * c));
      }
#pragma unroll
      for (int off = 1; off < kGdpLanes; off <<= 1) {
#pragma unroll
        for (int j = 0; j < kNh; ++j) pk[j] += __shfl_xor_sync(0xffffffffu, pk[j], off);
        if (outputs) pq += __shfl_xor_sync(0xffffffffu, pq, off);
      }
      float cf[kNh];
#pragma unroll
      for (int j = 0; j < kNh; ++j) {
        float d = pk[j];
#pragma unroll
        for (int i = 0; i < j; ++i) d += cf[i] * __ldg(r + Rec::kDots + Shape::pair(i, j));
        cf[j] = __ldg(r + Rec::kBeta + j) * (__ldg(r + Rec::kV + j * kGdpDv + row) - d);
      }
#pragma unroll
      for (int c = 0; c < kGdpPer / 4; ++c) {
#pragma unroll
        for (int j = 0; j < kNh; ++j) {
          const float4 k = __ldg(reinterpret_cast<const float4 *>(r + Rec::kKeys + j * kGdpDk) + part + 8 * c);
          S[4 * c] += cf[j] * k.x;
          S[4 * c + 1] += cf[j] * k.y;
          S[4 * c + 2] += cf[j] * k.z;
          S[4 * c + 3] += cf[j] * k.w;
        }
      }
      if (outputs && part == 0) {
        float o = pq;
#pragma unroll
        for (int j = 0; j < kNh; ++j) o += cf[j] * __ldg(r + Rec::kDots + Shape::kPairs + j);
        os[t][row] = gdp_round_half(o);
      }
    }
    if (outputs) {
      __syncthreads();
      if (warp < n) {
        const int t = warp;
        const half *z = y + static_cast<int64_t>(t0 + c0 + t) * ld + Shape::column(Shape::kZ, h, heads);
        float x[2], ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int v = lane + 32 * i;
          x[i] = os[t][v] * gdp_silu(__half2float(z[v]));
          ss += x[i] * x[i];
        }
        const float rr = rsqrtf(warp_sum(ss) / kGdpDv + eps);
        half *dst = out + static_cast<int64_t>(t0 + c0 + t) * heads * kGdpDv + h * kGdpDv;
#pragma unroll
        for (int i = 0; i < 2; ++i)
          dst[lane + 32 * i] = __float2half_rn(x[i] * rr * norm_w[h * kGdpDv + lane + 32 * i]);
      }
      __syncthreads();
    }
  }
  if (!commit) return;
#pragma unroll
  for (int c = 0; c < kGdpPer / 4; ++c)
    *reinterpret_cast<float4 *>(sp + 32 * c) = make_float4(S[4 * c], S[4 * c + 1], S[4 * c + 2], S[4 * c + 3]);
}

template <int kNh, int kTaps, int kS>
void launch_gdp(dim3 grid, half *out, half *conv_state, float *state, const half *y, int ld, const float *conv_w,
                const float *a_log, const float *dt_bias, const float *norm_w, const int *query_start,
                const int *context_lens, const int *state_slots, const int *commit_lens, int commit, int heads,
                float eps, float decay_min, int64_t y_ls, int64_t conv_ls, int64_t state_ls, int params_ls,
                float *work, int *counters, cudaStream_t stream) {
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(gdp_recurrent_kernel<kNh, kTaps, kS>, cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    configured = true;
  }
  const int vec_y = aligned(y, 16) && ld % 8 == 0 && y_ls % 8 == 0;
  const int vec_hist = aligned(conv_state, 16) && conv_ls % 8 == 0;
  grid.x *= kS;
  gdp_recurrent_kernel<kNh, kTaps, kS><<<grid, GdpShape<kNh, kS>::kThreads, 0, stream>>>(
      out, conv_state, state, y, ld, conv_w, a_log, dt_bias, norm_w, query_start, context_lens, state_slots,
      commit_lens, commit, heads, eps, decay_min, y_ls, conv_ls, state_ls, params_ls, vec_y, vec_hist, work, counters);
}

using GdpLaunch = void (*)(dim3, half *, half *, float *, const half *, int, const float *, const float *,
                           const float *, const float *, const int *, const int *, const int *, const int *, int,
                           int, float, float, int64_t, int64_t, int64_t, int, float *, int *, cudaStream_t);

GdpLaunch gdp_launcher(int nh, int taps, int splits) {
  if (nh == 3 && taps == 4 && splits == 4) return launch_gdp<3, 4, 4>;
  if (nh == 3 && taps == 4 && splits == 2) return launch_gdp<3, 4, 2>;
  if (nh == 3) return taps == 2 ? launch_gdp<3, 2, 1> : taps == 3 ? launch_gdp<3, 3, 1> : launch_gdp<3, 4, 1>;
  if (nh == 2) return taps == 2 ? launch_gdp<2, 2, 1> : taps == 3 ? launch_gdp<2, 3, 1> : launch_gdp<2, 4, 1>;
  return taps == 2 ? launch_gdp<1, 2, 1> : taps == 3 ? launch_gdp<1, 3, 1> : launch_gdp<1, 4, 1>;
}

/*
 * The blocks per head: 2 for few (sequence, head) pairs (measured on bench/bench_gdp.py: 1 to 4 sequences of 6 or 24
 * heads), 1 where the pairs fill more of the GPU (4 blocks per head were never faster). Only nh = 3, taps = 4 (Nano)
 * has split kernels.
 */
int gdp_splits(int requested, int pairs, int nh, int taps, bool can_split) {
  if (!can_split || nh != 3 || taps != 4) return 1;
  if (requested == 1 || requested == 2 || requested == 4) return requested;
  return pairs <= 24 ? 2 : 1;
}

/*
 * From this many (sequence, head) pairs, the decode steps (one row per sequence) and commit passes of
 * seventy_gdp_recurrent run as the two kernels (measured on bench/bench_gdp.py: faster from 96 pairs, slower at 48;
 * verify steps of 4 rows stay on the fused kernel, where q and k stay in shared memory). seventy_gdp_commit_layers
 * (the commit of many layers in one launch) always runs the fused kernel.
 */
constexpr int kGdpTwoKernelPairs = 64;

bool gdp_shape_ok(int heads, int dk, int dv, int nh, int taps) {
  return dk == kGdpDk && dv == kGdpDv && heads > 0 && nh >= 1 && nh <= 3 && taps >= 2 && taps <= 4;
}

}  // namespace
}  // namespace seventy

SEVENTY_API int seventy_gdp_recurrent(void *out, void *conv_state, float *state, const void *y, int ld,
                                      const float *conv_w, const float *a_log, const float *dt_bias,
                                      const float *norm_w, const int *query_start, const int *context_lens,
                                      const int *state_slots, const int *commit_lens, int commit, int num_seqs,
                                      int heads, int dk, int dv, int nh, int taps, float eps, float decay_min,
                                      float *work, int64_t work_floats, int rows, int *counters, int splits,
                                      cudaStream_t stream) {
  using namespace seventy;
  if ((out == nullptr && commit_lens == nullptr) || conv_state == nullptr || state == nullptr || y == nullptr ||
      conv_w == nullptr || a_log == nullptr || dt_bias == nullptr || (out != nullptr && norm_w == nullptr) ||
      query_start == nullptr || context_lens == nullptr || state_slots == nullptr || num_seqs < 0 ||
      !gdp_shape_ok(heads, dk, dv, nh, taps))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (!aligned(state, 16) || !aligned(conv_w, 16)) return SEVENTY_ERR_MISALIGNED;
  if (num_seqs == 0) return SEVENTY_OK;
  const bool two = nh == 3 && taps == 4 && work != nullptr && rows >= 0 && aligned(y, 16) && ld % 8 == 0 &&
                   aligned(conv_state, 16) && aligned(conv_w, 16) &&
                   work_floats >= static_cast<int64_t>(rows) * heads * GdpRecord<3>::kSize &&
                   (splits == -1 || (splits == 0 && num_seqs * heads > kGdpTwoKernelPairs &&
                                     (rows == num_seqs || out == nullptr)));
  if (two) {
    gdp_front_kernel<3, 4><<<num_seqs * heads, 128, 0, stream>>>(
        work, static_cast<half *>(conv_state), static_cast<const half *>(y), ld, conv_w, a_log, dt_bias, query_start,
        context_lens, state_slots, commit_lens, commit, heads, decay_min);
    gdp_state_kernel<3><<<num_seqs * heads, kGdpThreads1, 0, stream>>>(
        static_cast<half *>(out), state, work, static_cast<const half *>(y), ld, norm_w, query_start, context_lens,
        state_slots, commit_lens, commit, heads, eps);
    return launch_status();
  }
  const int ks = gdp_splits(splits, num_seqs * heads, nh, taps,
                            counters != nullptr && (out == nullptr || work != nullptr));
  gdp_launcher(nh, taps, ks)(dim3(static_cast<unsigned>(num_seqs * heads)), static_cast<half *>(out),
                             static_cast<half *>(conv_state), state, static_cast<const half *>(y), ld, conv_w, a_log,
                             dt_bias, norm_w, query_start, context_lens, state_slots, commit_lens, commit, heads, eps,
                             decay_min, 0, 0, 0, 0, work, counters, stream);
  return launch_status();
}

SEVENTY_API int seventy_gdp_commit_layers(void *conv_state, float *state, const void *y, int ld, int64_t y_ls,
                                          int64_t conv_ls, int64_t state_ls, const float *conv_w,
                                          const float *a_log, const float *dt_bias, const int *query_start,
                                          const int *context_lens, const int *state_slots, const int *commit_lens,
                                          int num_seqs, int layers, int heads, int dk, int dv, int nh, int taps,
                                          float decay_min, int *counters, int splits, cudaStream_t stream) {
  using namespace seventy;
  if (conv_state == nullptr || state == nullptr || y == nullptr || conv_w == nullptr || a_log == nullptr ||
      dt_bias == nullptr || query_start == nullptr || context_lens == nullptr || state_slots == nullptr ||
      commit_lens == nullptr || layers < 1 || layers > 65535 || y_ls < 0 || conv_ls < 0 || state_ls < 0 ||
      num_seqs < 0 || !gdp_shape_ok(heads, dk, dv, nh, taps))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (!aligned(state, 16) || state_ls % 4 || !aligned(conv_w, 16)) return SEVENTY_ERR_MISALIGNED;
  if (num_seqs == 0) return SEVENTY_OK;
  const int ks = gdp_splits(splits, num_seqs * heads * layers, nh, taps, counters != nullptr);
  gdp_launcher(nh, taps, ks)(dim3(static_cast<unsigned>(num_seqs * heads), static_cast<unsigned>(layers)), nullptr,
                             static_cast<half *>(conv_state), state, static_cast<const half *>(y), ld, conv_w, a_log,
                             dt_bias, nullptr, query_start, context_lens, state_slots, commit_lens, 1, heads, 0.0f,
                             decay_min, y_ls, conv_ls, state_ls, 1, nullptr, counters, stream);
  return launch_status();
}
