#include "common.cuh"

/*
 * Rows of an FP16 embedding table for token ids (decode, verify and draft steps), in one launch: out[t] =
 * table[ids[t] - v0] * 1 when v0 <= ids[t] < v1, else table[clamp(ids[t] - v0, 0, v1 - v0 - 1)] * 0. This is the
 * vocabulary-parallel gather of seventy.model.qwen3_5.Qwen35TextModel.embed_tokens (the rows of the other GPUs' tokens
 * are signed zeros, as the product of the row and the FP16 mask), for the all-reduce that follows; with the whole
 * vocabulary (v0 = 0, v1 = rows) it is a plain gather. One block of 128 threads per token, 16-byte copies.
 */

namespace seventy {
namespace {

__global__ void embed_rows_kernel(half *out, const int64_t *ids, const half *table, int64_t v0, int64_t v1, int dim) {
  const int t = blockIdx.x;
  const int64_t id = ids[t];
  const bool inside = id >= v0 && id < v1;
  const int64_t local = min(max(id - v0, static_cast<int64_t>(0)), v1 - v0 - 1);
  const uint4 *src = reinterpret_cast<const uint4 *>(table + local * dim);
  uint4 *dst = reinterpret_cast<uint4 *>(out + static_cast<int64_t>(t) * dim);
  const __half2 mask = __float2half2_rn(inside ? 1.0f : 0.0f);
  for (int i = threadIdx.x; i < dim / 8; i += blockDim.x) {
    uint4 v = __ldg(src + i);
    __half2 *h = reinterpret_cast<__half2 *>(&v);
#pragma unroll
    for (int j = 0; j < 4; ++j) h[j] = __hmul2(h[j], mask);
    dst[i] = v;
  }
}

}  // namespace
}  // namespace seventy

SEVENTY_API int seventy_embed_rows(void *out, const int64_t *ids, const void *table, int64_t v0, int64_t v1, int tokens,
                                   int dim, cudaStream_t stream) {
  using namespace seventy;
  if (out == nullptr || ids == nullptr || table == nullptr || tokens < 0 || dim <= 0 || dim % 8 || v1 <= v0)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (!aligned(out, 16) || !aligned(table, 16)) return SEVENTY_ERR_MISALIGNED;
  if (tokens == 0) return SEVENTY_OK;
  embed_rows_kernel<<<tokens, 128, 0, stream>>>(static_cast<half *>(out), ids, static_cast<const half *>(table), v0, v1,
                                                dim);
  return launch_status();
}
