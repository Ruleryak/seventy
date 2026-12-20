#include "common.cuh"

/*
 * The token counts of the sampling penalties (seventy/engine/penalties.py, SlotPenalties.add) in one launch, for the
 * decode and speculative CUDA graphs (the PyTorch form takes about 30 small launches): for sequence b, each token
 * tokens[b, j] with j < count[b] adds 1 to counts[slots[b], col], and each token leaving[b, j] with j < count[b] and
 * a value of 0 or more takes 1 away. col = id - lo for lo <= id < lo + width (this rank's vocabulary shard), else
 * width (the extra column for the tokens of other shards). The sums are integers, so the order of the atomic adds
 * does not change them.
 */

namespace seventy {
namespace {

constexpr int kCountThreads = 128;

__global__ void __launch_bounds__(kCountThreads) penalty_counts_kernel(int *counts, int64_t counts_ld,
                                                                       const int *slots, const int64_t *tokens,
                                                                       int64_t tokens_ld, int k,
                                                                       const int64_t *leaving, int64_t leaving_ld,
                                                                       int kl, const void *count, int count_64,
                                                                       int lo, int width, int batch) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int per = k + kl;
  if (i >= batch * per) return;
  const int b = i / per;
  const int j = i % per;
  const int64_t n = count_64 ? static_cast<const int64_t *>(count)[b] : static_cast<const int *>(count)[b];
  int64_t id;
  int delta;
  if (j < k) {
    if (j >= n) return;
    id = tokens[b * tokens_ld + j];
    delta = 1;
  } else {
    if (j - k >= n) return;
    id = leaving[b * leaving_ld + (j - k)];
    if (id < 0) return;
    delta = -1;
  }
  const int64_t t = id - lo;
  const int col = (t >= 0 && t < width) ? static_cast<int>(t) : width;
  atomicAdd(counts + static_cast<int64_t>(slots[b]) * counts_ld + col, delta);
}

}  // namespace
}  // namespace seventy

SEVENTY_API int seventy_penalty_counts(int *counts, int64_t counts_ld, const int *slots, const int64_t *tokens,
                                       int64_t tokens_ld, int k, const int64_t *leaving, int64_t leaving_ld, int kl,
                                       const void *count, int count_64, int lo, int width, int batch,
                                       cudaStream_t stream) {
  using namespace seventy;
  if (counts == nullptr || slots == nullptr || tokens == nullptr || count == nullptr || k <= 0 || kl < 0 ||
      batch < 0 || width <= 0 || counts_ld < width + 1 || tokens_ld < k || (kl > 0 && leaving == nullptr) ||
      (kl > 0 && leaving_ld < kl))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (batch == 0) return 0;
  const int total = batch * (k + kl);
  penalty_counts_kernel<<<(total + kCountThreads - 1) / kCountThreads, kCountThreads, 0, stream>>>(
      counts, counts_ld, slots, tokens, tokens_ld, k, leaving, leaving_ld, kl, count, count_64, lo, width, batch);
  return launch_status();
}
