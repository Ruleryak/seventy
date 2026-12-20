#include "common.cuh"

/*
 * Kernels of the latent mixture-of-experts layer (Mistral 5 Nano) and of the other sigmoid-routed MoE models.
 *
 * seventy_moe_route_sigmoid: for each token, s = sigmoid(logit) of each expert (FP32, 1 / (1 + expf(-x))); the key is
 * s + bias[e] (score space) or logit + bias[e] (logit space); the k picks are the k largest keys in descending order
 * (ties: the lower expert id); pick j has weight s_j / (sum of the k s + eps) * scale (renorm) or s_j * scale. One warp
 * per token: each lane keeps the keys of the experts lane, lane + 32, ... in registers.
 *
 * seventy_relu2_clamp: out = relu(c tanh(x / c))^2 in FP32 (relu2_tanh_clamp, csrc/common.cuh) with one rounding
 * to FP16 (c <= 0: relu(x)^2).
 *
 * seventy_moe_latent_norm: for each token, the FP32 sum of the y rows (FP32, already times the pair weights) of its
 * picks of the local experts [e0, e1), in pick order (y row rows[pair], or pair when rows is NULL); or the FP32 row of
 * sums when y is NULL. Without weight the sums go to sums (for an all-reduce over the expert-parallel ranks). With
 * weight, out = fp16(v / sqrt(mean(v^2) + eps) * weight) of the sums v. One block per token.
 */

namespace seventy {
namespace {

constexpr int kSigmoidRouteWarps = 4;
constexpr int kSigmoidRouteMaxK = 32;

template <int kPer>
__global__ void __launch_bounds__(32 * kSigmoidRouteWarps) moe_route_sigmoid_kernel(
    const float *logits, int64_t ld, int tokens, int experts, int k, const float *bias, int bias_on_logits,
    int renorm, float eps, float scale, int32_t *ids, float *weights) {
  const int t = blockIdx.x * kSigmoidRouteWarps + (threadIdx.x >> 5);
  if (t >= tokens) return;
  const int lane = threadIdx.x & 31;
  const float *row = logits + static_cast<int64_t>(t) * ld;
  float x[kPer], b[kPer];
#pragma unroll
  for (int i = 0; i < kPer; ++i) {
    const int e = lane + 32 * i;
    x[i] = e < experts ? row[e] : 0.0f;
    b[i] = (bias != nullptr && e < experts) ? bias[e] : 0.0f;
  }
  float key[kPer], sig[kPer];
#pragma unroll
  for (int i = 0; i < kPer; ++i) {
    sig[i] = 1.0f / (1.0f + expf(-x[i]));
    key[i] = lane + 32 * i < experts ? (bias_on_logits ? x[i] : sig[i]) + b[i] : -INFINITY;
  }
  float lb = -INFINITY, ls = 0.0f;
  int li = experts;
#pragma unroll
  for (int i = 0; i < kPer; ++i)
    if (key[i] > lb) {
      lb = key[i];
      ls = sig[i];
      li = lane + 32 * i;
    }
  int mine = 0;
  float s = 0.0f;
  for (int j = 0; j < k; ++j) {
    float best = lb;
    int bi = li;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, best, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > best || (ov == best && oi < bi)) {
        best = ov;
        bi = oi;
      }
    }
    const float bs = __shfl_sync(0xffffffffu, ls, bi & 31);
    if (lane == j) {
      mine = bi;
      s = bs;
    }
    if (li == bi) {
      lb = -INFINITY;
      li = experts;
#pragma unroll
      for (int i = 0; i < kPer; ++i) {
        if (lane + 32 * i == bi) key[i] = -INFINITY;
        if (key[i] > lb) {
          lb = key[i];
          ls = sig[i];
          li = lane + 32 * i;
        }
      }
    }
  }
  const float total = warp_sum(s);
  if (lane < k) {
    ids[static_cast<int64_t>(t) * k + lane] = mine;
    weights[static_cast<int64_t>(t) * k + lane] = (renorm ? s / (total + eps) : s) * scale;
  }
}

__global__ void relu2_clamp_kernel(uint4 *out, const uint4 *x, int64_t vecs, float clamp, float inv_clamp) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= vecs) return;
  uint4 v = x[i];
  half2 *h = reinterpret_cast<half2 *>(&v);
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const float2 f = __half22float2(h[q]);
    h[q] = __floats2half2_rn(relu2_tanh_clamp(f.x, clamp, inv_clamp), relu2_tanh_clamp(f.y, clamp, inv_clamp));
  }
  out[i] = v;
}

constexpr int kLatentThreads = 256;
constexpr int kLatentPer = 4;
constexpr int kLatentMaxPicks = 32;
constexpr int kLatentBatch = 8;

__global__ void __launch_bounds__(kLatentThreads) moe_latent_norm_kernel(half *out, float *sums, const float *y,
                                                                          const int32_t *ids, const int32_t *rows,
                                                                          int k, int e0, int e1, int dim,
                                                                          const float *weight, float eps) {
  __shared__ float scratch[32];
  __shared__ int64_t picks[kLatentMaxPicks];
  __shared__ int count;
  const int t = blockIdx.x;
  if (y != nullptr && threadIdx.x < 32) {
    const int lane = threadIdx.x;
    const int64_t pair = static_cast<int64_t>(t) * k + lane;
    const int id = lane < k ? ids[pair] : -1;
    const bool local = lane < k && id >= e0 && id < e1;
    const unsigned mask = __ballot_sync(0xffffffffu, local);
    if (local) picks[__popc(mask & ((1u << lane) - 1u))] = rows != nullptr ? rows[pair] : pair;
    if (lane == 0) count = __popc(mask);
  }
  __syncthreads();
  float v[kLatentPer];
#pragma unroll
  for (int u = 0; u < kLatentPer; ++u) {
    const int i = threadIdx.x + u * kLatentThreads;
    v[u] = (y == nullptr && i < dim) ? sums[static_cast<int64_t>(t) * dim + i] : 0.0f;
  }
  if (y != nullptr) {
    const int n = count;
    for (int j0 = 0; j0 < n; j0 += kLatentBatch) {
      float r[kLatentBatch][kLatentPer];
#pragma unroll
      for (int jj = 0; jj < kLatentBatch; ++jj)
#pragma unroll
        for (int u = 0; u < kLatentPer; ++u) {
          const int i = threadIdx.x + u * kLatentThreads;
          r[jj][u] = (j0 + jj < n && i < dim) ? y[picks[j0 + jj] * dim + i] : 0.0f;
        }
#pragma unroll
      for (int jj = 0; jj < kLatentBatch; ++jj)
#pragma unroll
        for (int u = 0; u < kLatentPer; ++u)
          if (j0 + jj < n) v[u] += r[jj][u];
    }
  }
  if (weight == nullptr) {
#pragma unroll
    for (int u = 0; u < kLatentPer; ++u) {
      const int i = threadIdx.x + u * kLatentThreads;
      if (i < dim) sums[static_cast<int64_t>(t) * dim + i] = v[u];
    }
    return;
  }
  float sq = 0.0f;
#pragma unroll
  for (int u = 0; u < kLatentPer; ++u) sq += v[u] * v[u];
  const float total = block_sum(sq, scratch);
  const float inv_rms = 1.0f / sqrtf(total / static_cast<float>(dim) + eps);
#pragma unroll
  for (int u = 0; u < kLatentPer; ++u) {
    const int i = threadIdx.x + u * kLatentThreads;
    if (i < dim) out[static_cast<int64_t>(t) * dim + i] = __float2half_rn(v[u] * inv_rms * weight[i]);
  }
}

}  // namespace
}  // namespace seventy

SEVENTY_API int seventy_moe_route_sigmoid(const float *logits, int64_t ld, int tokens, int experts, int k,
                                          const float *bias, int bias_on_logits, int renorm, float eps, float scale,
                                          int32_t *ids, float *weights, cudaStream_t stream) {
  using namespace seventy;
  if (logits == nullptr || ids == nullptr || weights == nullptr || tokens < 0 || experts < 1 || experts > 1024 ||
      k < 1 || k > kSigmoidRouteMaxK || k > experts || ld < experts)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (tokens == 0) return SEVENTY_OK;
  const dim3 grid((tokens + kSigmoidRouteWarps - 1) / kSigmoidRouteWarps);
  const dim3 block(32 * kSigmoidRouteWarps);
#define SEVENTY_SIGMOID_ROUTE(PER)                                                                              \
  moe_route_sigmoid_kernel<PER><<<grid, block, 0, stream>>>(logits, ld, tokens, experts, k, bias, bias_on_logits, \
                                                            renorm, eps, scale, ids, weights)
  if (experts <= 128)
    SEVENTY_SIGMOID_ROUTE(4);
  else if (experts <= 256)
    SEVENTY_SIGMOID_ROUTE(8);
  else if (experts <= 512)
    SEVENTY_SIGMOID_ROUTE(16);
  else
    SEVENTY_SIGMOID_ROUTE(32);
#undef SEVENTY_SIGMOID_ROUTE
  return launch_status();
}

SEVENTY_API int seventy_relu2_clamp(void *out, const void *x, int64_t n, float clamp, cudaStream_t stream) {
  using namespace seventy;
  if (out == nullptr || x == nullptr || n < 0 || n % 8) return SEVENTY_ERR_INVALID_ARGUMENT;
  if (!aligned(out, 16) || !aligned(x, 16)) return SEVENTY_ERR_MISALIGNED;
  const int64_t vecs = n / 8;
  if (vecs == 0) return SEVENTY_OK;
  relu2_clamp_kernel<<<static_cast<unsigned>((vecs + 255) / 256), 256, 0, stream>>>(
      static_cast<uint4 *>(out), static_cast<const uint4 *>(x), vecs, clamp, clamp > 0.0f ? 1.0f / clamp : 0.0f);
  return launch_status();
}

SEVENTY_API int seventy_moe_latent_norm(void *out, float *sums, const float *y, const int32_t *ids,
                                        const int32_t *rows, int tokens, int k, int e0, int e1, int dim,
                                        const float *weight, float eps, cudaStream_t stream) {
  using namespace seventy;
  if (tokens < 0 || dim <= 0 || dim > kLatentThreads * kLatentPer || (y != nullptr && (ids == nullptr || k < 1 ||
      k > kLatentMaxPicks)) || (y == nullptr && sums == nullptr) || (weight == nullptr && sums == nullptr) ||
      (weight != nullptr && out == nullptr))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (tokens == 0) return SEVENTY_OK;
  moe_latent_norm_kernel<<<tokens, kLatentThreads, 0, stream>>>(static_cast<half *>(out), sums, y, ids, rows, k, e0,
                                                                e1, dim, weight, eps);
  return launch_status();
}
