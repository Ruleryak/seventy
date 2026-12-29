#include "common.cuh"

/*
 * The residual streams of Mistral 5 Nano (seventy/model/nemochonk.py): per token, count streams of hidden FP32
 * values, [rows, count, hidden].
 *
 * seventy_nano_streams, one launch per block boundary:
 * 1. with an update (FP16 [rows, hidden], row stride update_ld): streams[t, s] = retention[s] * streams[t, s] +
 *    write[s] * update[t] (FP32, stored);
 * 2. for each read r (one or two, the second optional): mix = sum_s factors_r[s] * streams[t, s] (FP32), and
 *    out_r[t] = mix / sqrt(mean(mix^2) + eps) * norm_r (FP16).
 * Many rows: one thread block per token. Each thread keeps its columns of the two mixes in registers (hidden up to
 * kStreamThreads * kMaxCols), so every value is loaded once, and all loads of a thread are issued before their use.
 *
 * Few rows (rows * hidden / kStreamThreads blocks at most kSplitBlocks, with a workspace): one block per
 * kStreamThreads columns of a row, one column per thread. Each block stores its columns of the mixes in the
 * workspace, then counts itself in the row's counter and waits until every block of the row has counted (the grid is
 * small enough to be resident at once); the last block to leave sets the counters back to zero for the next launch.
 * Every block then adds the row's squares from the workspace in the order of the one-block-per-row kernel (thread t:
 * columns t, t + kStreamThreads, ... in turn, then block_sum), so that a row gets the same bits in a call of any
 * number of rows (the row-invariant mode: a speculative verify step has more rows than a decode step).
 */

namespace seventy {
namespace {

constexpr int kStreamThreads = 256;
constexpr int kMaxCols = 16;
constexpr int kMaxStreams = 4;
constexpr int kSplitBlocks = 192;

template <int kCount>
__global__ void __launch_bounds__(kStreamThreads) nano_streams_kernel(
    float *streams, int hidden, const half *update, int64_t update_ld, const float *retention, const float *write,
    const float *read1, const float *norm1, half *out1, const float *read2, const float *norm2, half *out2,
    float eps) {
  __shared__ float scratch[32];
  const int64_t row = blockIdx.x;
  float *base = streams + row * kCount * hidden;
  float ret[kCount], wr[kCount], f1[kCount], f2[kCount];
#pragma unroll
  for (int s = 0; s < kCount; ++s) {
    ret[s] = update != nullptr ? retention[s] : 1.0f;
    wr[s] = update != nullptr ? write[s] : 0.0f;
    f1[s] = read1[s];
    f2[s] = read2 != nullptr ? read2[s] : 0.0f;
  }
  float x[kMaxCols][kCount];
  float u[kMaxCols];
#pragma unroll
  for (int c = 0; c < kMaxCols; ++c) {
    const int j = threadIdx.x + c * kStreamThreads;
    u[c] = 0.0f;
#pragma unroll
    for (int s = 0; s < kCount; ++s) x[c][s] = j < hidden ? base[static_cast<int64_t>(s) * hidden + j] : 0.0f;
    if (update != nullptr && j < hidden) u[c] = __half2float(update[row * update_ld + j]);
  }
  float m1[kMaxCols], m2[kMaxCols];
  float ss1 = 0.0f, ss2 = 0.0f;
#pragma unroll
  for (int c = 0; c < kMaxCols; ++c) {
    const int j = threadIdx.x + c * kStreamThreads;
    m1[c] = 0.0f;
    m2[c] = 0.0f;
#pragma unroll
    for (int s = 0; s < kCount; ++s) {
      const float v = fmaf(wr[s], u[c], x[c][s] * ret[s]);
      if (update != nullptr && j < hidden) base[static_cast<int64_t>(s) * hidden + j] = v;
      m1[c] = fmaf(f1[s], v, m1[c]);
      m2[c] = fmaf(f2[s], v, m2[c]);
    }
    ss1 = fmaf(m1[c], m1[c], ss1);
    ss2 = fmaf(m2[c], m2[c], ss2);
  }
  const float inv1 = rsqrtf(block_sum(ss1, scratch) / hidden + eps);
  const float inv2 = read2 != nullptr ? rsqrtf(block_sum(ss2, scratch) / hidden + eps) : 0.0f;
#pragma unroll
  for (int c = 0; c < kMaxCols; ++c) {
    const int j = threadIdx.x + c * kStreamThreads;
    if (j >= hidden) continue;
    out1[row * hidden + j] = __float2half_rn(m1[c] * inv1 * norm1[j]);
    if (read2 != nullptr) out2[row * hidden + j] = __float2half_rn(m2[c] * inv2 * norm2[j]);
  }
}

template <int kCount>
__global__ void __launch_bounds__(kStreamThreads) nano_streams_split_kernel(
    float *streams, int hidden, const half *update, int64_t update_ld, const float *retention, const float *write,
    const float *read1, const float *norm1, half *out1, const float *read2, const float *norm2, half *out2,
    float eps, float *mixes, unsigned int *counters) {
  __shared__ float scratch[32];
  const int64_t row = blockIdx.y;
  const int splits = gridDim.x;
  const int j = blockIdx.x * kStreamThreads + threadIdx.x;
  float *base = streams + row * kCount * hidden;
  float x[kCount];
#pragma unroll
  for (int s = 0; s < kCount; ++s) x[s] = j < hidden ? base[static_cast<int64_t>(s) * hidden + j] : 0.0f;
  const float u = update != nullptr && j < hidden ? __half2float(update[row * update_ld + j]) : 0.0f;
  float m1 = 0.0f, m2 = 0.0f;
#pragma unroll
  for (int s = 0; s < kCount; ++s) {
    float v = x[s];
    if (update != nullptr) {
      v = fmaf(write[s], u, v * retention[s]);
      if (j < hidden) base[static_cast<int64_t>(s) * hidden + j] = v;
    }
    m1 = fmaf(read1[s], v, m1);
    if (read2 != nullptr) m2 = fmaf(read2[s], v, m2);
  }
  float *mix1 = mixes + row * 2 * hidden;
  float *mix2 = mix1 + hidden;
  if (j < hidden) {
    mix1[j] = m1;
    if (read2 != nullptr) mix2[j] = m2;
  }
  __threadfence();
  __syncthreads();
  unsigned int *arrived = counters + 2 * row;
  unsigned int *left = arrived + 1;
  if (threadIdx.x == 0) {
    atomicAdd(arrived, 1u);
    while (atomicAdd(arrived, 0u) < static_cast<unsigned int>(splits)) {
    }
    __threadfence();
  }
  __syncthreads();
  float ss1 = 0.0f, ss2 = 0.0f;
#pragma unroll
  for (int c = 0; c < kMaxCols; ++c) {
    const int k = threadIdx.x + c * kStreamThreads;
    const float a1 = k < hidden ? __ldcg(mix1 + k) : 0.0f;
    const float a2 = k < hidden && read2 != nullptr ? __ldcg(mix2 + k) : 0.0f;
    ss1 = fmaf(a1, a1, ss1);
    ss2 = fmaf(a2, a2, ss2);
  }
  const float inv1 = rsqrtf(block_sum(ss1, scratch) / hidden + eps);
  const float inv2 = read2 != nullptr ? rsqrtf(block_sum(ss2, scratch) / hidden + eps) : 0.0f;
  if (threadIdx.x == 0 && atomicAdd(left, 1u) == static_cast<unsigned int>(splits) - 1) {
    atomicExch(left, 0u);
    atomicExch(arrived, 0u);
  }
  if (j < hidden) {
    out1[row * hidden + j] = __float2half_rn(m1 * inv1 * norm1[j]);
    if (read2 != nullptr) out2[row * hidden + j] = __float2half_rn(m2 * inv2 * norm2[j]);
  }
}

}  // namespace
}  // namespace seventy

SEVENTY_API int seventy_nano_streams(float *streams, int rows, int count, int hidden, const void *update,
                                     int64_t update_ld, const float *retention, const float *write,
                                     const float *read1, const float *norm1, void *out1, const float *read2,
                                     const float *norm2, void *out2, float eps, void *workspace,
                                     cudaStream_t stream) {
  using namespace seventy;
  if (streams == nullptr || read1 == nullptr || norm1 == nullptr || out1 == nullptr || rows < 0 || count < 1 ||
      count > kMaxStreams || hidden < 1 || hidden > kStreamThreads * kMaxCols ||
      (update != nullptr && (retention == nullptr || write == nullptr)) ||
      (read2 != nullptr && (norm2 == nullptr || out2 == nullptr)))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (rows == 0) return SEVENTY_OK;
  const half *u = static_cast<const half *>(update);
  half *o1 = static_cast<half *>(out1);
  half *o2 = static_cast<half *>(out2);
  const int splits = (hidden + kStreamThreads - 1) / kStreamThreads;
  if (workspace != nullptr && static_cast<int64_t>(rows) * splits <= kSplitBlocks) {
    float *mixes = static_cast<float *>(workspace);
    unsigned int *counters = reinterpret_cast<unsigned int *>(mixes + 2 * kSplitBlocks * kStreamThreads);
    const dim3 grid(splits, rows);
    switch (count) {
      case 1:
        nano_streams_split_kernel<1><<<grid, kStreamThreads, 0, stream>>>(
            streams, hidden, u, update_ld, retention, write, read1, norm1, o1, read2, norm2, o2, eps, mixes,
            counters);
        break;
      case 2:
        nano_streams_split_kernel<2><<<grid, kStreamThreads, 0, stream>>>(
            streams, hidden, u, update_ld, retention, write, read1, norm1, o1, read2, norm2, o2, eps, mixes,
            counters);
        break;
      case 3:
        nano_streams_split_kernel<3><<<grid, kStreamThreads, 0, stream>>>(
            streams, hidden, u, update_ld, retention, write, read1, norm1, o1, read2, norm2, o2, eps, mixes,
            counters);
        break;
      default:
        nano_streams_split_kernel<4><<<grid, kStreamThreads, 0, stream>>>(
            streams, hidden, u, update_ld, retention, write, read1, norm1, o1, read2, norm2, o2, eps, mixes,
            counters);
        break;
    }
    return launch_status();
  }
  switch (count) {
    case 1:
      nano_streams_kernel<1><<<rows, kStreamThreads, 0, stream>>>(streams, hidden, u, update_ld, retention, write,
                                                                   read1, norm1, o1, read2, norm2, o2, eps);
      break;
    case 2:
      nano_streams_kernel<2><<<rows, kStreamThreads, 0, stream>>>(streams, hidden, u, update_ld, retention, write,
                                                                   read1, norm1, o1, read2, norm2, o2, eps);
      break;
    case 3:
      nano_streams_kernel<3><<<rows, kStreamThreads, 0, stream>>>(streams, hidden, u, update_ld, retention, write,
                                                                   read1, norm1, o1, read2, norm2, o2, eps);
      break;
    default:
      nano_streams_kernel<4><<<rows, kStreamThreads, 0, stream>>>(streams, hidden, u, update_ld, retention, write,
                                                                   read1, norm1, o1, read2, norm2, o2, eps);
      break;
  }
  return launch_status();
}

SEVENTY_API int64_t seventy_nano_streams_workspace() {
  using namespace seventy;
  return static_cast<int64_t>(2 * kSplitBlocks * kStreamThreads) * sizeof(float) +
         2 * kSplitBlocks * sizeof(unsigned int);
}
