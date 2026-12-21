#include "common.cuh"

/*
 * The argmax of each row of FP16 logits in one launch (seventy.model.qwen3_5.Qwen35TextModel.head_top with k = 1 on
 * the FP16 output of a draft head): out[r] = (the largest value as FP32, its id as int32 bits), the layout that
 * head_top gathers over the vocabulary shards. The order is that of seventy_topk on the same values in FP32
 * (order-preserving keys, so -0 is below +0; between equal values the smaller id), so the value and id are those of
 * topk with k = 1 after the FP32 conversion. One block of 512 threads per row; each thread loads its 16-byte chunks
 * eight at a time (whole batches without a bounds test and with a maximum per chunk, so that the loads are in flight
 * together; then the tail one by one) and keeps its best (key, inverted id) pair; the block takes the largest pair.
 */

namespace seventy {
namespace {

constexpr int kArgmaxThreads = 512;
constexpr int kArgmaxBatch = 8;

__device__ __forceinline__ uint32_t argmax_key(float f) {
  const uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ unsigned long long argmax_pair(half h, int id) {
  return (static_cast<unsigned long long>(argmax_key(__half2float(h))) << 32) | static_cast<uint32_t>(~id);
}

__device__ __forceinline__ unsigned long long argmax_chunk(unsigned long long best, const uint4 &v, int id0) {
  const half *h = reinterpret_cast<const half *>(&v);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const unsigned long long p = argmax_pair(h[j], id0 + j);
    best = p > best ? p : best;
  }
  return best;
}

__global__ void __launch_bounds__(kArgmaxThreads, 1) argmax_rows_kernel(float *out, const half *x, int64_t ld, int n,
                                                                     int id_offset) {
  __shared__ unsigned long long warp_best[kArgmaxThreads / 32];
  const int row = blockIdx.x;
  const uint4 *src = reinterpret_cast<const uint4 *>(x + static_cast<int64_t>(row) * ld);
  const int chunks = n / 8;
  unsigned long long best = 0;
  int base = threadIdx.x;
  for (; base + (kArgmaxBatch - 1) * kArgmaxThreads < chunks; base += kArgmaxThreads * kArgmaxBatch) {
    uint4 v[kArgmaxBatch];
#pragma unroll
    for (int b = 0; b < kArgmaxBatch; ++b) v[b] = __ldg(src + base + b * kArgmaxThreads);
    unsigned long long part[kArgmaxBatch];
#pragma unroll
    for (int b = 0; b < kArgmaxBatch; ++b) part[b] = argmax_chunk(0, v[b], id_offset + (base + b * kArgmaxThreads) * 8);
#pragma unroll
    for (int b = 0; b < kArgmaxBatch; ++b) best = part[b] > best ? part[b] : best;
  }
  for (; base < chunks; base += kArgmaxThreads) best = argmax_chunk(best, __ldg(src + base), id_offset + base * 8);
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const unsigned long long o = __shfl_xor_sync(0xffffffffu, best, offset);
    best = o > best ? o : best;
  }
  if ((threadIdx.x & 31) == 0) warp_best[threadIdx.x >> 5] = best;
  __syncthreads();
  if (threadIdx.x >= 32) return;
  best = threadIdx.x < kArgmaxThreads / 32 ? warp_best[threadIdx.x] : 0;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const unsigned long long o = __shfl_xor_sync(0xffffffffu, best, offset);
    best = o > best ? o : best;
  }
  if (threadIdx.x == 0) {
    const uint32_t key = static_cast<uint32_t>(best >> 32);
    out[2 * static_cast<int64_t>(row)] = __uint_as_float((key & 0x80000000u) ? (key & 0x7fffffffu) : ~key);
    out[2 * static_cast<int64_t>(row) + 1] = __int_as_float(static_cast<int>(~static_cast<uint32_t>(best)));
  }
}

}  // namespace
}  // namespace seventy

SEVENTY_API int seventy_argmax_rows(float *out, const void *x, int64_t ld, int rows, int n, int id_offset,
                                    cudaStream_t stream) {
  using namespace seventy;
  if (out == nullptr || x == nullptr || rows < 0 || n < 8 || n % 8 || ld < n || ld % 8)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (!aligned(x, 16)) return SEVENTY_ERR_MISALIGNED;
  if (rows == 0) return SEVENTY_OK;
  argmax_rows_kernel<<<rows, kArgmaxThreads, 0, stream>>>(out, static_cast<const half *>(x), ld, n, id_offset);
  return launch_status();
}
