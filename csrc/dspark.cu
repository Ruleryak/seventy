#include "common.cuh"

/*
 * The DSpark Markov walk (seventy/model/dspark.py DSparkDrafter.walk has the reference): draft l of row b picks one
 * of the k candidates ids[b, l, :] (k <= 32) with score values[b, l, c] + W1[prev] . W2[ids[b, l, c]], where prev
 * is the anchor at l = 0 and the candidate chosen at l - 1 after that.
 *
 *   dspark_edges  one block per (step l, row b) puts the rank-r rows W1[prev candidates] and W2[candidates] in shared
 *                 memory and forms every edge score edges[b, l, p, c] = values[b, l, c] + W1[p] . W2[c] in FP32 (p:
 *                 the anchor at l = 0, else each candidate of step l - 1), so the steps run in parallel.
 *   dspark_walk   one warp per row walks the edge tables from the anchor: lane c holds candidate c; scaled =
 *                 score / t (t = 1 for greedy rows, temperature 0); the choice is the first argmax of scaled (plus
 *                 gumbel[b, l, c] for sampled rows); probs[b, l] is one-hot (greedy) or softmax(scaled).
 */

namespace seventy {
namespace {

constexpr int kDsMaxK = 32;
constexpr int kDsMaxRank = 256;
constexpr int kDsLd = kDsMaxRank + 2;
constexpr int kDsThreads = 256;

__global__ void __launch_bounds__(kDsThreads) dspark_edges_kernel(float *edges, const int64_t *anchors,
                                                                  const float *values, const int64_t *ids,
                                                                  const half *w1, const half *w2, int n, int k,
                                                                  int rank) {
  __shared__ __align__(16) half prev_rows[kDsMaxK * kDsLd];
  __shared__ __align__(16) half cand_rows[kDsMaxK * kDsLd];
  const int l = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
  const int64_t step = static_cast<int64_t>(b) * n + l;
  const int np = l == 0 ? 1 : k;
  const int chunks = rank / 2;
  for (int e = tid; e < np * chunks; e += kDsThreads) {
    const int p = e / chunks, j = e % chunks;
    const int64_t tok = l == 0 ? anchors[b] : ids[(step - 1) * k + p];
    reinterpret_cast<half2 *>(prev_rows + p * kDsLd)[j] = reinterpret_cast<const half2 *>(w1 + tok * rank)[j];
  }
  for (int e = tid; e < k * chunks; e += kDsThreads) {
    const int c = e / chunks, j = e % chunks;
    const int64_t tok = ids[step * k + c];
    reinterpret_cast<half2 *>(cand_rows + c * kDsLd)[j] = reinterpret_cast<const half2 *>(w2 + tok * rank)[j];
  }
  __syncthreads();
  for (int e = tid; e < np * k; e += kDsThreads) {
    const int p = e / k, c = e % k;
    const half2 *a = reinterpret_cast<const half2 *>(prev_rows + p * kDsLd);
    const half2 *w = reinterpret_cast<const half2 *>(cand_rows + c * kDsLd);
    float acc = 0.0f;
    for (int j = 0; j < chunks; ++j) {
      const float2 x = __half22float2(a[j]);
      const float2 y = __half22float2(w[j]);
      acc = fmaf(x.x, y.x, acc);
      acc = fmaf(x.y, y.y, acc);
    }
    edges[(step * kDsMaxK + p) * kDsMaxK + c] = values[step * k + c] + acc;
  }
}

__global__ void dspark_walk_kernel(int64_t *tokens, float *probs, const float *edges, const int64_t *ids,
                                   const float *temps, const float *gumbel, int n, int k) {
  const int b = blockIdx.x, lane = threadIdx.x;
  const float temp = temps[b];
  const bool greedy = temp == 0.0f;
  const float safe = greedy ? 1.0f : temp;
  const bool in = lane < k;
  int prev = 0;
  for (int l = 0; l < n; ++l) {
    const int64_t step = static_cast<int64_t>(b) * n + l;
    const float scaled = in ? edges[(step * kDsMaxK + prev) * kDsMaxK + lane] / safe : -INFINITY;
    const float noisy = in && !greedy && gumbel != nullptr ? scaled + gumbel[step * k + lane] : scaled;
    float best = noisy;
    int at = in ? lane : kDsMaxK;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ob = __shfl_xor_sync(0xffffffffu, best, o);
      const int oa = __shfl_xor_sync(0xffffffffu, at, o);
      if (ob > best || (ob == best && oa < at)) {
        best = ob;
        at = oa;
      }
    }
    float p;
    if (greedy) {
      p = lane == at ? 1.0f : 0.0f;
    } else {
      float m = scaled;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
      const float e = in ? expf(scaled - m) : 0.0f;
      p = e / warp_sum(e);
    }
    if (in) probs[step * k + lane] = p;
    if (lane == 0) tokens[step] = ids[step * k + at];
    prev = at;
  }
}

}  // namespace
}  // namespace seventy

SEVENTY_API int64_t seventy_dspark_walk_workspace(int rows, int n) {
  using namespace seventy;
  return static_cast<int64_t>(rows) * n * kDsMaxK * kDsMaxK * static_cast<int64_t>(sizeof(float));
}

SEVENTY_API int seventy_dspark_walk(int64_t *tokens, float *probs, const int64_t *anchors, const float *values,
                                    const int64_t *ids, const void *w1, const void *w2, const float *temps,
                                    const float *gumbel, void *workspace, int64_t workspace_bytes, int rows, int n,
                                    int k, int rank, cudaStream_t stream) {
  using namespace seventy;
  if (tokens == nullptr || probs == nullptr || anchors == nullptr || values == nullptr || ids == nullptr ||
      w1 == nullptr || w2 == nullptr || temps == nullptr || workspace == nullptr || rows < 0 || n < 1 || k < 1 ||
      k > kDsMaxK || rank < 2 || rank > kDsMaxRank || rank % 2)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (workspace_bytes < seventy_dspark_walk_workspace(rows, n)) return SEVENTY_ERR_INVALID_ARGUMENT;
  if (rows == 0) return SEVENTY_OK;
  if (!aligned(w1, 4) || !aligned(w2, 4)) return SEVENTY_ERR_MISALIGNED;
  auto *edges = static_cast<float *>(workspace);
  dspark_edges_kernel<<<dim3(n, rows), kDsThreads, 0, stream>>>(edges, anchors, values, ids,
                                                                static_cast<const half *>(w1),
                                                                static_cast<const half *>(w2), n, k, rank);
  dspark_walk_kernel<<<rows, 32, 0, stream>>>(tokens, probs, edges, ids, temps, gumbel, n, k);
  return launch_status();
}
