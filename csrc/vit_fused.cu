#include "common.cuh"

/*
 * Element-wise parts of a pre-norm ViT block (the Inkling 2 vision tower, seventy/model/inkling_vision.py) in one
 * launch each, on the FP32 residual stream.
 *
 * seventy_vit_residual_ln: x += y (optional), x += bias (optional), then FP16 out = LayerNorm(x) * weight + beta
 * (optional; FP32 math, biased variance). The adds round as the separate PyTorch adds do (x + y, then + bias).
 * One block per row; each thread keeps its values in registers.
 *
 * seventy_vit_rope_qkv: the fused q, k, v rows [rows, 3, heads, D] (FP16) of a chunk to the head-major tensors
 * q, k, v [heads, n, D] at rows start .. start + rows, with the rotary embedding on q and k: for the pair halves
 * (j, j + D / 2), out[j] = x[j] * cos[j] - x[j + D / 2] * sin[j] and out[j + D / 2] = x[j + D / 2] * cos[j + D / 2]
 * + x[j] * sin[j + D / 2] (cos, sin FP32 [rows, D]). Each product and the sum round in FP32 as PyTorch's separate
 * multiplies and add do, then to FP16: the result equals the PyTorch path bit for bit. One warp per (row, head).
 */

namespace seventy {
namespace {

constexpr int kVlnThreads = 256;
constexpr int kVlnMaxCols = 8;

__global__ void __launch_bounds__(kVlnThreads) vit_residual_ln_kernel(float *x, int64_t x_ld, const float *y,
                                                                      int64_t y_ld, const float *bias,
                                                                      const float *weight, const float *beta,
                                                                      half *out, int64_t out_ld, int dim, float eps) {
  __shared__ float scratch[32];
  const int64_t row = blockIdx.x;
  float *xr = x + row * x_ld;
  const float *yr = y != nullptr ? y + row * y_ld : nullptr;
  float v[kVlnMaxCols];
  float sum = 0.0f;
#pragma unroll
  for (int c = 0; c < kVlnMaxCols; ++c) {
    const int j = threadIdx.x + c * kVlnThreads;
    float val = 0.0f;
    if (j < dim) {
      val = xr[j];
      if (yr != nullptr) val = __fadd_rn(val, yr[j]);
      if (bias != nullptr) val = __fadd_rn(val, bias[j]);
      if (yr != nullptr || bias != nullptr) xr[j] = val;
    }
    v[c] = val;
    sum += val;
  }
  if (out == nullptr) return;
  const float mean = block_sum(sum, scratch) / dim;
  float sq = 0.0f;
#pragma unroll
  for (int c = 0; c < kVlnMaxCols; ++c) {
    const int j = threadIdx.x + c * kVlnThreads;
    const float d = j < dim ? v[c] - mean : 0.0f;
    sq += d * d;
  }
  const float inv = rsqrtf(block_sum(sq, scratch) / dim + eps);
  half *dst = out + row * out_ld;
#pragma unroll
  for (int c = 0; c < kVlnMaxCols; ++c) {
    const int j = threadIdx.x + c * kVlnThreads;
    if (j < dim) dst[j] = __float2half_rn((v[c] - mean) * inv * weight[j] + beta[j]);
  }
}

__device__ __forceinline__ half rope_value(float x, float partner, float c, float s) {
  return __float2half_rn(__fadd_rn(__fmul_rn(x, c), __fmul_rn(partner, s)));
}

__global__ void __launch_bounds__(256) vit_rope_qkv_kernel(half *q, half *k, half *v, const half *qkv,
                                                           int64_t qkv_ld, const float *cos, const float *sin,
                                                           int64_t cs_ld, int rows, int heads, int dim, int64_t n,
                                                           int64_t start) {
  const int64_t warp = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (warp >= static_cast<int64_t>(rows) * heads) return;
  const int row = static_cast<int>(warp / heads), head = static_cast<int>(warp % heads);
  const int half_dim = dim / 2;
  const half *src = qkv + row * qkv_ld + static_cast<int64_t>(head) * dim;
  const int64_t width = static_cast<int64_t>(heads) * dim;
  const float *cr = cos + row * cs_ld, *sr = sin + row * cs_ld;
  const int64_t dst = (static_cast<int64_t>(head) * n + start + row) * dim;
  for (int j = lane; j < half_dim; j += 32) {
    const float c0 = cr[j], c1 = cr[j + half_dim], s0 = sr[j], s1 = sr[j + half_dim];
#pragma unroll
    for (int part = 0; part < 2; ++part) {
      const half *p = src + part * width;
      const float lo = __half2float(p[j]), hi = __half2float(p[j + half_dim]);
      half *o = (part == 0 ? q : k) + dst;
      o[j] = rope_value(lo, -hi, c0, s0);
      o[j + half_dim] = rope_value(hi, lo, c1, s1);
    }
    v[dst + j] = src[2 * width + j];
    v[dst + j + half_dim] = src[2 * width + j + half_dim];
  }
}

}  // namespace
}  // namespace seventy

SEVENTY_API int seventy_vit_residual_ln(void *x, int64_t x_ld, const void *y, int64_t y_ld, const float *bias,
                                        const float *weight, const float *beta, void *out, int64_t out_ld, int rows,
                                        int dim, float eps, cudaStream_t stream) {
  using namespace seventy;
  if (x == nullptr || rows < 0 || dim <= 0 || dim > kVlnThreads * kVlnMaxCols || x_ld < dim ||
      (y != nullptr && y_ld < dim) || (out != nullptr && (weight == nullptr || beta == nullptr || out_ld < dim)))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (rows == 0) return SEVENTY_OK;
  vit_residual_ln_kernel<<<rows, kVlnThreads, 0, stream>>>(static_cast<float *>(x), x_ld,
                                                           static_cast<const float *>(y), y_ld, bias, weight, beta,
                                                           static_cast<half *>(out), out_ld, dim, eps);
  return launch_status();
}

SEVENTY_API int seventy_vit_rope_qkv(void *q, void *k, void *v, const void *qkv, int64_t qkv_ld, const float *cos,
                                     const float *sin, int64_t cs_ld, int rows, int heads, int dim, int64_t n,
                                     int64_t start, cudaStream_t stream) {
  using namespace seventy;
  if (q == nullptr || k == nullptr || v == nullptr || qkv == nullptr || cos == nullptr || sin == nullptr ||
      rows < 0 || heads <= 0 || dim <= 0 || dim % 2 || qkv_ld < 3LL * heads * dim || cs_ld < dim || start < 0 ||
      start + rows > n)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (rows == 0) return SEVENTY_OK;
  const int64_t threads = static_cast<int64_t>(rows) * heads * 32;
  vit_rope_qkv_kernel<<<static_cast<unsigned>((threads + 255) / 256), 256, 0, stream>>>(
      static_cast<half *>(q), static_cast<half *>(k), static_cast<half *>(v), static_cast<const half *>(qkv), qkv_ld,
      cos, sin, cs_ld, rows, heads, dim, n, start);
  return launch_status();
}
