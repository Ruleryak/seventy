#include "common.cuh"

/*
 * moe_finish_norm_split_kernel: seventy_moe_finish_norm for steps of few tokens, with the same sums and roundings as
 * moe_finish_norm_kernel (csrc/moe.cu), on more blocks. A token's dim / 2 value pairs split into parts of at most
 * 128 pairs, one block each:
 *   - Each block adds, for each of its pairs, sigmoid(gate) * shared and the y rows of the token's local picks (pick
 *     order, 8 rows loaded before their sums), rounds to FP16, adds the residual and writes s = fp16(...) to
 *     residual_out. One thread takes one pair, so the order of the sums of each value is that of the one-block kernel.
 *   - The last block of the token (a counter per token in moe_finish_counters, reset by that block) reads s back and
 *     forms the norm exactly as moe_finish_norm_kernel: thread i takes the pairs i, i + blockDim.x, ... (blockDim.x
 *     is that kernel's block size), block_sum, out = fp16(s / rms(s) * weight).
 * The counters belong to the device: two of these launches must not run at the same time on one GPU.
 */

namespace seventy {
namespace {

constexpr int kSplitPairs = 128;
constexpr int kSplitTokens = 64;

__device__ unsigned int moe_finish_counters[kSplitTokens];

template <int kPairs>
__global__ void __launch_bounds__(256) moe_finish_norm_split_kernel(half2 *out, half2 *residual_out,
                                                                    const half2 *residual, const float *__restrict__ y,
                                                                    const int32_t *__restrict__ ids,
                                                                    const int32_t *__restrict__ rows, int e0, int e1,
                                                                    int k, const half *__restrict__ shared,
                                                                    const float *__restrict__ gate, int64_t gate_ld,
                                                                    int dim, const float2 *__restrict__ weight,
                                                                    float eps, int parts) {
  __shared__ float scratch[32];
  __shared__ const float2 *picks[16];
  __shared__ int count;
  __shared__ int last;
  const int t = blockIdx.x / parts, part = blockIdx.x % parts, pairs = dim / 2;
  if (threadIdx.x < 32) {
    const int lane = threadIdx.x;
    const int64_t pair = static_cast<int64_t>(t) * k + lane;
    const int id = lane < k ? ids[pair] : -1;
    const bool local = lane < k && id >= e0 && id < e1;
    const unsigned mask = __ballot_sync(0xffffffffu, local);
    if (local)
      picks[__popc(mask & ((1u << lane) - 1u))] =
          reinterpret_cast<const float2 *>(y + (rows != nullptr ? rows[pair] : pair) * dim);
    if (lane == 0) count = __popc(mask);
  }
  const float g = shared != nullptr ? 1.0f / (1.0f + expf(-gate[static_cast<int64_t>(t) * gate_ld])) : 0.0f;
  const half2 *sh = reinterpret_cast<const half2 *>(shared + static_cast<int64_t>(t) * dim);
  const half2 *rr = residual + static_cast<int64_t>(t) * pairs;
  half2 *ro = residual_out + static_cast<int64_t>(t) * pairs;
  __syncthreads();
  const int n = count;
  const int i = part * kSplitPairs + threadIdx.x;
  if (threadIdx.x < kSplitPairs && i < pairs) {
    float2 acc = make_float2(0.0f, 0.0f);
    if (shared != nullptr) {
      const float2 a = __half22float2(sh[i]);
      acc = make_float2(a.x * g, a.y * g);
    }
    for (int j0 = 0; j0 < n; j0 += 8) {
      float2 v[8];
#pragma unroll
      for (int jj = 0; jj < 8; ++jj) v[jj] = j0 + jj < n ? picks[j0 + jj][i] : make_float2(0.0f, 0.0f);
#pragma unroll
      for (int jj = 0; jj < 8; ++jj) {
        if (j0 + jj >= n) break;
        acc.x += v[jj].x;
        acc.y += v[jj].y;
      }
    }
    const float2 a = __half22float2(__floats2half2_rn(acc.x, acc.y));
    const float2 b = __half22float2(rr[i]);
    ro[i] = __floats2half2_rn(a.x + b.x, a.y + b.y);
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) last = atomicAdd(&moe_finish_counters[t], 1u) == static_cast<unsigned>(parts - 1);
  __syncthreads();
  if (!last) return;
  if (threadIdx.x == 0) moe_finish_counters[t] = 0u;
  __threadfence();
  float sumsq = 0.0f;
  float2 sv[kPairs];
#pragma unroll
  for (int u = 0; u < kPairs; ++u) {
    const int j = threadIdx.x + u * blockDim.x;
    sv[u] = make_float2(0.0f, 0.0f);
    if (j < pairs) {
      const unsigned int bits = __ldcg(reinterpret_cast<const unsigned int *>(ro + j));
      sv[u] = __half22float2(*reinterpret_cast<const half2 *>(&bits));
    }
  }
#pragma unroll
  for (int u = 0; u < kPairs; ++u) {
    const int j = threadIdx.x + u * blockDim.x;
    if (j >= pairs) continue;
    sumsq += sv[u].x * sv[u].x + sv[u].y * sv[u].y;
  }
  const float total = block_sum(sumsq, scratch);
  const float inv_rms = 1.0f / sqrtf(total * (1.0f / static_cast<float>(dim)) + eps);
  half2 *outr = out + static_cast<int64_t>(t) * pairs;
#pragma unroll
  for (int u = 0; u < kPairs; ++u) {
    const int j = threadIdx.x + u * blockDim.x;
    if (j >= pairs) continue;
    const float2 w = weight[j];
    outr[j] = __floats2half2_rn(sv[u].x * inv_rms * w.x, sv[u].y * inv_rms * w.y);
  }
}

}  // namespace

/* Launches moe_finish_norm_split_kernel when the step has at most kSplitTokens tokens and more than one part per
   token; returns -1 (nothing launched) otherwise. threads: the block size of moe_finish_norm_kernel. */
int moe_finish_norm_split(half2 *out, half2 *residual_out, const half2 *residual, const float *y, const int32_t *ids,
                          const int32_t *rows, int tokens, int k, int e0, int e1, const half *shared,
                          const float *gate, int64_t gate_ld, int dim, const float2 *weight, float eps, int threads,
                          cudaStream_t stream) {
  const int pairs = dim / 2;
  const int parts = (pairs + kSplitPairs - 1) / kSplitPairs;
  if (tokens > kSplitTokens || parts < 2 || threads < kSplitPairs) return -1;
  const auto kernel = pairs <= threads       ? moe_finish_norm_split_kernel<1>
                      : pairs <= 2 * threads ? moe_finish_norm_split_kernel<2>
                      : pairs <= 4 * threads ? moe_finish_norm_split_kernel<4>
                                             : moe_finish_norm_split_kernel<8>;
  kernel<<<tokens * parts, threads, 0, stream>>>(out, residual_out, residual, y, ids, rows, e0, e1, k, shared, gate,
                                                gate_ld, dim, weight, eps, parts);
  return 0;
}

}  // namespace seventy
