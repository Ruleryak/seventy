#include "common.cuh"

/*
 * The top k of the vocabulary shards' candidates after their all-gather (seventy.model.qwen3_5.Qwen35TextModel.
 * head_top on several GPUs), in one launch: parts holds, for each of `size` ranks, rows x [k values (FP32), k ids
 * (int32 bits)]. For each row, the k largest candidates by value descending and then id ascending (the order of
 * seventy_topk: order-preserving keys, so -0 is below +0; negative ids are skipped), as FP32 values, int64 ids and
 * the int64 argmax. One block of 256 threads per row; a candidate's place is the count of larger candidates.
 */

namespace seventy {
namespace {

constexpr int kMergeThreads = 256;

__device__ __forceinline__ uint32_t merge_key(float f) {
  const uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__global__ void top_merge_kernel(int64_t *argmax, float *values, int64_t *ids, const float *parts, int size, int rows,
                                 int k) {
  __shared__ unsigned long long pairs[kMergeThreads];
  const int row = blockIdx.x;
  const int n = size * k;
  const int t = threadIdx.x;
  unsigned long long mine = 0;
  if (t < n) {
    const int s = t / k, j = t % k;
    const float *base = parts + (static_cast<int64_t>(s) * rows + row) * 2 * k;
    const int id = __float_as_int(base[k + j]);
    if (id >= 0)
      mine = (static_cast<unsigned long long>(merge_key(base[j])) << 32) | static_cast<uint32_t>(~id);
  }
  pairs[t] = mine;
  __syncthreads();
  if (t >= n || mine == 0) return;
  int rank = 0;
  for (int i = 0; i < n; ++i) rank += pairs[i] > mine;
  if (rank >= k) return;
  const uint32_t key = static_cast<uint32_t>(mine >> 32);
  const float v = __uint_as_float((key & 0x80000000u) ? (key & 0x7fffffffu) : ~key);
  const int64_t id = static_cast<int64_t>(~static_cast<uint32_t>(mine & 0xffffffffu));
  values[static_cast<int64_t>(row) * k + rank] = v;
  ids[static_cast<int64_t>(row) * k + rank] = id;
  if (rank == 0) argmax[row] = id;
}

}  // namespace
}  // namespace seventy

SEVENTY_API int seventy_top_merge(int64_t *argmax, float *values, int64_t *ids, const float *parts, int size, int rows,
                                  int k, cudaStream_t stream) {
  using namespace seventy;
  if (argmax == nullptr || values == nullptr || ids == nullptr || parts == nullptr || size < 1 || rows < 0 || k < 1 ||
      size * k > kMergeThreads)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (rows == 0) return SEVENTY_OK;
  top_merge_kernel<<<rows, kMergeThreads, 0, stream>>>(argmax, values, ids, parts, size, rows, k);
  return launch_status();
}
