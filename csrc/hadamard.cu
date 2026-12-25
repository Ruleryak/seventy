#include <cmath>

#include "common.cuh"

/*
 * Block Walsh-Hadamard transform of FP16 rows, for GGUF weights that hold a Hadamard rotation (prism.hadamard,
 * seventy.gguf.Rotation). On each run of `block` values v of each row of x [rows, width]: out = H (s v) (signs
 * before: the input of a folded weight), or out = s (H v) (signs after: the latent rows of an embedding table). H is
 * the normalized Sylvester-Walsh-Hadamard matrix (entry (r, c) = (-1)^popcount(r & c) / sqrt(block)); s holds the
 * FP16 signs (+1 or -1) of the values of a row (null: all +1). One thread block of block / 8 threads per run: each
 * thread holds 8 consecutive values in registers (the stages of distance 1, 2 and 4), the stages of distance 8 to 128
 * exchange values in the warp (shuffles), the larger ones through shared memory. FP32 sums, FP16 output; out may be x.
 */

namespace seventy {
namespace {

__device__ __forceinline__ void unpack8(const uint4 &u, float (&v)[8]) {
  const __half2 *h = reinterpret_cast<const __half2 *>(&u);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 f = __half22float2(h[j]);
    v[2 * j] = f.x;
    v[2 * j + 1] = f.y;
  }
}

__device__ __forceinline__ uint4 pack8(const float (&v)[8]) {
  uint4 u;
  __half2 *h = reinterpret_cast<__half2 *>(&u);
#pragma unroll
  for (int j = 0; j < 4; ++j) h[j] = __floats2half2_rn(v[2 * j], v[2 * j + 1]);
  return u;
}

__global__ void hadamard_rows_kernel(half *out, int64_t out_ld, const half *x, int64_t x_ld, const half *signs,
                                     int width, int block, int after, float scale) {
  extern __shared__ float swap[];
  const int runs = width / block;
  const int64_t row = blockIdx.x / runs;
  const int run = static_cast<int>(blockIdx.x % runs);
  const int t = threadIdx.x, threads = blockDim.x;
  const int col = run * block + 8 * t;
  float v[8], s[8];
  unpack8(*reinterpret_cast<const uint4 *>(x + row * x_ld + col), v);
  if (signs != nullptr) {
    unpack8(__ldg(reinterpret_cast<const uint4 *>(signs + col)), s);
    if (!after) {
#pragma unroll
      for (int j = 0; j < 8; ++j) v[j] *= s[j];
    }
  }
#pragma unroll
  for (int h = 1; h < 8; h <<= 1) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      if (!(j & h)) {
        const float a = v[j], b = v[j + h];
        v[j] = a + b;
        v[j + h] = a - b;
      }
    }
  }
  for (int m = 1; m < threads && m < 32; m <<= 1) {
    const bool upper = t & m;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float o = __shfl_xor_sync(0xffffffffu, v[j], m);
      v[j] = upper ? o - v[j] : v[j] + o;
    }
  }
  for (int m = 32; m < threads; m <<= 1) {
#pragma unroll
    for (int j = 0; j < 8; ++j) swap[j * threads + t] = v[j];
    __syncthreads();
    const bool upper = t & m;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float o = swap[j * threads + (t ^ m)];
      v[j] = upper ? o - v[j] : v[j] + o;
    }
    __syncthreads();
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) v[j] *= scale;
  if (signs != nullptr && after) {
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] *= s[j];
  }
  *reinterpret_cast<uint4 *>(out + row * out_ld + col) = pack8(v);
}

}  // namespace
}  // namespace seventy

SEVENTY_API int seventy_hadamard_rows(void *out, int64_t out_ld, const void *x, int64_t x_ld, const void *signs,
                                      int64_t rows, int width, int block, int after, cudaStream_t stream) {
  using namespace seventy;
  if (out == nullptr || x == nullptr || rows < 0 || block < 256 || block > 8192 || (block & (block - 1)) ||
      width <= 0 || width % block || x_ld < width || out_ld < width)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (!aligned(out, 16) || !aligned(x, 16) || (signs != nullptr && !aligned(signs, 16)) || x_ld % 8 || out_ld % 8)
    return SEVENTY_ERR_MISALIGNED;
  if (rows == 0) return SEVENTY_OK;
  const int64_t blocks = rows * (width / block);
  if (blocks > 0x7fffffff) return SEVENTY_ERR_INVALID_ARGUMENT;
  const int threads = block / 8;
  hadamard_rows_kernel<<<static_cast<unsigned>(blocks), threads, threads > 32 ? block * sizeof(float) : 0, stream>>>(
      static_cast<half *>(out), out_ld, static_cast<const half *>(x), x_ld, static_cast<const half *>(signs), width,
      block, after, static_cast<float>(1.0 / std::sqrt(static_cast<double>(block))));
  return launch_status();
}
