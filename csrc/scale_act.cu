#include "common.cuh"

/*
 * The FP16 output of a prefill product with FP32 sums in one pass: out[r, c] = act(y[r, c] * col_scale[c]) (col_scale
 * NULL: 1), act 0: none, act 1: relu(clamp * tanh(v / clamp))^2 (clamp <= 0: relu(v)^2), FP32 math, one rounding to
 * FP16. The FP8 block-32 projections of Mistral 5 Nano (seventy.ops.latent_moe.fp8_block_linear) take it after
 * cuBLAS: it replaces a multiply, the activation's elementwise steps and the cast (two to seven passes over the FP32
 * sums).
 */

namespace seventy {
namespace {

constexpr int kScaleThreads = 256;

__device__ __forceinline__ float scale_act(float v, int act, float clamp) {
  if (act == 1) {
    if (clamp > 0.0f) v = clamp * tanhf(v / clamp);
    v = fmaxf(v, 0.0f);
    v = v * v;
  }
  return v;
}

__global__ void __launch_bounds__(kScaleThreads) scale_act_f16_kernel(half *out, const float *y, int64_t rows, int n,
                                                                      int64_t y_ld, const float *col_scale, int act,
                                                                      float clamp) {
  const int quads = n / 4;
  const int64_t total = rows * quads;
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < total;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t r = i / quads;
    const int c = static_cast<int>(i % quads) * 4;
    const float4 v = *reinterpret_cast<const float4 *>(y + r * y_ld + c);
    float4 s = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    if (col_scale != nullptr) s = *reinterpret_cast<const float4 *>(col_scale + c);
    const __half2 lo = __floats2half2_rn(scale_act(v.x * s.x, act, clamp), scale_act(v.y * s.y, act, clamp));
    const __half2 hi = __floats2half2_rn(scale_act(v.z * s.z, act, clamp), scale_act(v.w * s.w, act, clamp));
    __half2 *dst = reinterpret_cast<__half2 *>(out + r * n + c);
    dst[0] = lo;
    dst[1] = hi;
  }
}

}  // namespace
}  // namespace seventy

SEVENTY_API int seventy_scale_act_f16(void *out, const float *y, int64_t rows, int n, int64_t y_ld,
                                      const float *col_scale, int act, float clamp, cudaStream_t stream) {
  using namespace seventy;
  if (out == nullptr || y == nullptr || rows < 0 || n <= 0 || n % 4 || y_ld < n || y_ld % 4 || (act != 0 && act != 1))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (!aligned(y, 16) || !aligned(out, 8) || (col_scale != nullptr && !aligned(col_scale, 16)))
    return SEVENTY_ERR_MISALIGNED;
  if (rows == 0) return 0;
  const int64_t total = rows * (n / 4);
  int64_t blocks = (total + kScaleThreads - 1) / kScaleThreads;
  if (blocks > 4096) blocks = 4096;
  scale_act_f16_kernel<<<static_cast<int>(blocks), kScaleThreads, 0, stream>>>(static_cast<half *>(out), y, rows, n,
                                                                                y_ld, col_scale, act, clamp);
  return launch_status();
}
