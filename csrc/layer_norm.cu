#include "common.cuh"

/*
 * LayerNorm of FP16 rows with FP32 math (biased variance) and FP16 output:
 * out[t] = (x[t] - mean(x[t])) / sqrt(var(x[t]) + eps) * weight + bias. Mistral 5 Nano's indexer normalizes its query
 * input with it (seventy/model/nemochonk.py). One block per row; each thread keeps its values in registers, so every
 * value is read once.
 */

namespace seventy {
namespace {

constexpr int kLnThreads = 256;
constexpr int kLnMaxCols = 16;

__global__ void __launch_bounds__(kLnThreads) layer_norm_kernel(half *out, int64_t out_ld, const half *x,
                                                                int64_t x_ld, const float *weight, const float *bias,
                                                                int dim, float eps) {
  __shared__ float scratch[32];
  const int64_t row = blockIdx.x;
  const half *src = x + row * x_ld;
  float v[kLnMaxCols];
  float sum = 0.0f;
#pragma unroll
  for (int c = 0; c < kLnMaxCols; ++c) {
    const int j = threadIdx.x + c * kLnThreads;
    v[c] = j < dim ? __half2float(src[j]) : 0.0f;
    sum += v[c];
  }
  const float mean = block_sum(sum, scratch) / dim;
  float sq = 0.0f;
#pragma unroll
  for (int c = 0; c < kLnMaxCols; ++c) {
    const int j = threadIdx.x + c * kLnThreads;
    const float d = j < dim ? v[c] - mean : 0.0f;
    sq += d * d;
  }
  const float inv = rsqrtf(block_sum(sq, scratch) / dim + eps);
  half *dst = out + row * out_ld;
#pragma unroll
  for (int c = 0; c < kLnMaxCols; ++c) {
    const int j = threadIdx.x + c * kLnThreads;
    if (j < dim) dst[j] = __float2half_rn((v[c] - mean) * inv * weight[j] + bias[j]);
  }
}

}  // namespace
}  // namespace seventy

SEVENTY_API int seventy_layer_norm(void *out, int64_t out_ld, const void *x, int64_t x_ld, const float *weight,
                                   const float *bias, int rows, int dim, float eps, cudaStream_t stream) {
  using namespace seventy;
  if (out == nullptr || x == nullptr || weight == nullptr || bias == nullptr || rows < 0 || dim <= 0 ||
      dim > kLnThreads * kLnMaxCols || x_ld < dim || out_ld < dim)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (rows == 0) return 0;
  layer_norm_kernel<<<rows, kLnThreads, 0, stream>>>(static_cast<half *>(out), out_ld, static_cast<const half *>(x),
                                                     x_ld, weight, bias, dim, eps);
  return launch_status();
}
