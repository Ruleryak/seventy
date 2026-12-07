#include "common.cuh"

/*
 * Sampling penalties on a rank's vocabulary shard of FP32 logits (seventy/engine/penalties.py has the reference),
 * with the definitions of vLLM and the OpenAI API:
 *
 *   repetition  for each token of the prompt or the output: logit / r when the logit is positive, else logit * r
 *   frequency   logit -= f * (times the token is in the output)
 *   presence    logit -= p when the token is in the output
 *
 * in that order. Row r of the logits belongs to sequence b = r / rows_per_seq at position j = r % rows_per_seq of a
 * verify block: the output of that position is the sequence's output so far (counts[slot, :], kept per state slot)
 * and the drafts before it, tokens[b, 1 .. j] (tokens[b, 0] is the newest token, already counted). tokens may be
 * null (one row per sequence, no drafts). prompt[slot, v] is 1 for the tokens of the prompt. A sequence with p = 0,
 * f = 0 and r = 1 leaves its rows as they are, at the cost of one read of its three values.
 */

namespace seventy {
namespace {

constexpr int kPenaltyMaxRows = 64;
constexpr int kPenaltyThreads = 256;
constexpr int kPenaltyChunk = 8192;

__global__ void apply_penalties_kernel(float *logits, int64_t ld, int width, const int *counts,
                                       const uint8_t *prompt, int64_t counts_ld, const int *slots,
                                       const int64_t *tokens, int rows_per_seq, int64_t vocab_lo,
                                       const float *presence, const float *frequency, const float *repetition) {
  const int row = blockIdx.y;
  const int b = row / rows_per_seq, j = row % rows_per_seq;
  const float pres = presence[b], freq = frequency[b], rep = repetition[b];
  if (pres == 0.0f && freq == 0.0f && rep == 1.0f) return;
  __shared__ int64_t drafts[kPenaltyMaxRows];
  const int nd = tokens != nullptr ? j : 0;
  const int64_t *own = tokens != nullptr ? tokens + static_cast<int64_t>(b) * rows_per_seq + 1 : nullptr;
  for (int i = threadIdx.x; i < nd; i += blockDim.x) drafts[i] = own[i] - vocab_lo;
  __syncthreads();
  const int64_t slot = slots[b];
  const int *c_row = counts + slot * counts_ld;
  const uint8_t *p_row = prompt + slot * counts_ld;
  float *x_row = logits + static_cast<int64_t>(row) * ld;
  const int v0 = blockIdx.x * kPenaltyChunk;
  const int v1 = min(width, v0 + kPenaltyChunk);
  for (int v = v0 + threadIdx.x; v < v1; v += blockDim.x) {
    int c = c_row[v];
    for (int i = 0; i < nd; ++i) c += drafts[i] == v;
    float x = x_row[v];
    if (rep != 1.0f && (c > 0 || p_row[v])) x = x > 0.0f ? x / rep : x * rep;
    x -= freq * static_cast<float>(c);
    if (c > 0) x -= pres;
    x_row[v] = x;
  }
}

}  // namespace
}  // namespace seventy

SEVENTY_API int seventy_apply_penalties(float *logits, int64_t ld, int rows, int width, const int *counts,
                                        const uint8_t *prompt, int64_t counts_ld, const int *slots,
                                        const int64_t *tokens, int rows_per_seq, int64_t vocab_lo,
                                        const float *presence, const float *frequency, const float *repetition,
                                        cudaStream_t stream) {
  using namespace seventy;
  if (logits == nullptr || counts == nullptr || prompt == nullptr || slots == nullptr || presence == nullptr ||
      frequency == nullptr || repetition == nullptr || rows < 0 || width < 1 || ld < width ||
      counts_ld < width || rows_per_seq < 1 || rows_per_seq > kPenaltyMaxRows || rows % rows_per_seq)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (rows == 0) return SEVENTY_OK;
  const dim3 grid((width + kPenaltyChunk - 1) / kPenaltyChunk, rows);
  apply_penalties_kernel<<<grid, kPenaltyThreads, 0, stream>>>(logits, ld, width, counts, prompt, counts_ld, slots,
                                                               tokens, rows_per_seq, vocab_lo, presence, frequency,
                                                               repetition);
  return launch_status();
}
