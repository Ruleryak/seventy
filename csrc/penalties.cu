#include <math.h>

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
 * f = 0 and r = 1 and no forced token leaves its rows as they are, at the cost of one read of its values.
 *
 * Penalty window (leaving, may be null): the counts of a sequence with a window hold only its last tokens; row j
 * also drops leaving[b, 0 .. j), the tokens that leave the window as the drafts before row j join it (-1: none).
 *
 * Forced tokens (force_off, may be null; the thinking budget): row j of sequence b takes the token
 * close[b, j - force_off[b]] when 0 <= j - force_off[b] < close_len[b]: its logit becomes 0 and every other logit
 * -inf, so every sampler and the acceptance pick it. A draft tokens[b, i] equal to think_end[b] at a position before
 * the forced ones (i - 1 < force_off[b]) means the thinking closed by itself: the later rows of the block take no
 * forced token.
 *
 * Grammar masks (mask_row, may be null; constrained decoding, seventy/engine/constrain.py): row r takes the mask
 * mask_bits[mask_row[r], :] (bit t % 32 of word t / 32 allows token t of the whole vocabulary) when mask_row[r] >= 0:
 * the logits of the tokens that it refuses become -inf, after the penalties. A row with mask_row -1 costs one read.
 * A forced row takes its forced token and no mask (the grammars allow the closing tokens of the reasoning).
 */

namespace seventy {
namespace {

constexpr int kPenaltyMaxRows = 64;
constexpr int kPenaltyThreads = 256;
constexpr int kPenaltyChunk = 8192;

__global__ void apply_penalties_kernel(float *logits, int64_t ld, int width, const int *counts,
                                       const uint8_t *prompt, int64_t counts_ld, const int *slots,
                                       const int64_t *tokens, int rows_per_seq, int64_t vocab_lo,
                                       const float *presence, const float *frequency, const float *repetition,
                                       const int64_t *leaving, const int *force_off, const int64_t *close,
                                       int close_ld, const int *close_len, const int64_t *think_end,
                                       const int *mask_bits, int64_t mask_ld, const int *mask_row) {
  const int row = blockIdx.y;
  const int b = row / rows_per_seq, j = row % rows_per_seq;
  float *x_row = logits + static_cast<int64_t>(row) * ld;
  const int v0 = blockIdx.x * kPenaltyChunk;
  const int v1 = min(width, v0 + kPenaltyChunk);
  if (force_off != nullptr) {
    const int off = force_off[b];
    const int idx = j - off;
    if (idx >= 0 && idx < close_len[b]) {
      bool closed = false;
      if (tokens != nullptr) {
        const int64_t *own = tokens + static_cast<int64_t>(b) * rows_per_seq;
        for (int i = 1; i <= j; ++i) closed |= (i - 1 < off) && own[i] == think_end[b];
      }
      if (!closed) {
        const int64_t forced = close[static_cast<int64_t>(b) * close_ld + idx] - vocab_lo;
        for (int v = v0 + threadIdx.x; v < v1; v += blockDim.x) x_row[v] = v == forced ? 0.0f : -INFINITY;
        return;
      }
    }
  }
  const float pres = presence[b], freq = frequency[b], rep = repetition[b];
  const int m = mask_row != nullptr ? mask_row[row] : -1;
  const int *bits = m >= 0 ? mask_bits + static_cast<int64_t>(m) * mask_ld : nullptr;
  if (pres == 0.0f && freq == 0.0f && rep == 1.0f) {
    if (bits == nullptr) return;
    for (int v = v0 + threadIdx.x; v < v1; v += blockDim.x) {
      const int64_t t = vocab_lo + v;
      if (!((bits[t >> 5] >> (t & 31)) & 1)) x_row[v] = -INFINITY;
    }
    return;
  }
  __shared__ int64_t drafts[kPenaltyMaxRows];
  __shared__ int64_t gone[kPenaltyMaxRows];
  const int nd = tokens != nullptr ? j : 0;
  const int64_t *own = tokens != nullptr ? tokens + static_cast<int64_t>(b) * rows_per_seq + 1 : nullptr;
  const int64_t *out = leaving != nullptr ? leaving + static_cast<int64_t>(b) * rows_per_seq : nullptr;
  for (int i = threadIdx.x; i < nd; i += blockDim.x) {
    drafts[i] = own[i] - vocab_lo;
    gone[i] = out != nullptr && out[i] >= 0 ? out[i] - vocab_lo : -1;
  }
  __syncthreads();
  const int64_t slot = slots[b];
  const int *c_row = counts + slot * counts_ld;
  const uint8_t *p_row = prompt + slot * counts_ld;
  for (int v = v0 + threadIdx.x; v < v1; v += blockDim.x) {
    int c = c_row[v];
    for (int i = 0; i < nd; ++i) c += (drafts[i] == v) - (gone[i] == v);
    float x = x_row[v];
    if (rep != 1.0f && (c > 0 || p_row[v])) x = x > 0.0f ? x / rep : x * rep;
    x -= freq * static_cast<float>(c);
    if (c > 0) x -= pres;
    if (bits != nullptr && !((bits[(vocab_lo + v) >> 5] >> ((vocab_lo + v) & 31)) & 1)) x = -INFINITY;
    x_row[v] = x;
  }
}

__global__ void apply_token_mask_kernel(float *logits, int64_t ld, int width, const int *bits, int64_t bits_ld,
                                        const int *mask_row) {
  const int row = blockIdx.y;
  const int m = mask_row[row];
  if (m < 0) return;
  float *x_row = logits + static_cast<int64_t>(row) * ld;
  const int *b_row = bits + static_cast<int64_t>(m) * bits_ld;
  const int v1 = min(width, static_cast<int>(blockIdx.x + 1) * kPenaltyChunk);
  for (int v = blockIdx.x * kPenaltyChunk + threadIdx.x; v < v1; v += blockDim.x)
    if (!((b_row[v >> 5] >> (v & 31)) & 1)) x_row[v] = -INFINITY;
}

}  // namespace
}  // namespace seventy

SEVENTY_API int seventy_apply_token_mask(float *logits, int64_t ld, int rows, int width, const int *bits,
                                         int64_t bits_ld, const int *mask_row, cudaStream_t stream) {
  using namespace seventy;
  if (logits == nullptr || bits == nullptr || mask_row == nullptr || rows < 0 || width < 1 || ld < width ||
      bits_ld < (width + 31) / 32)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (rows == 0) return SEVENTY_OK;
  const dim3 grid((width + kPenaltyChunk - 1) / kPenaltyChunk, rows);
  apply_token_mask_kernel<<<grid, kPenaltyThreads, 0, stream>>>(logits, ld, width, bits, bits_ld, mask_row);
  return launch_status();
}

SEVENTY_API int seventy_apply_token_mask_staged(float *logits, int64_t ld, int rows, int width, const int *host,
                                                int *dev, int mask_rows, int64_t bits_ld, cudaEvent_t done,
                                                cudaStream_t stream) {
  using namespace seventy;
  if (logits == nullptr || host == nullptr || dev == nullptr || rows < 0 || mask_rows < 0 || width < 1 || ld < width ||
      bits_ld < (width + 31) / 32)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (rows == 0) return SEVENTY_OK;
  const int64_t words = static_cast<int64_t>(mask_rows) * bits_ld;
  const cudaError_t err = cudaMemcpyAsync(dev, host, static_cast<size_t>(words + rows) * sizeof(int),
                                          cudaMemcpyHostToDevice, stream);
  if (err != cudaSuccess) return static_cast<int>(err);
  const dim3 grid((width + kPenaltyChunk - 1) / kPenaltyChunk, rows);
  apply_token_mask_kernel<<<grid, kPenaltyThreads, 0, stream>>>(logits, ld, width, dev, bits_ld, dev + words);
  const int status = launch_status();
  if (status != SEVENTY_OK || done == nullptr) return status;
  return static_cast<int>(cudaEventRecord(done, stream));
}

SEVENTY_API int seventy_apply_penalties(float *logits, int64_t ld, int rows, int width, const int *counts,
                                        const uint8_t *prompt, int64_t counts_ld, const int *slots,
                                        const int64_t *tokens, int rows_per_seq, int64_t vocab_lo,
                                        const float *presence, const float *frequency, const float *repetition,
                                        const int64_t *leaving, const int *force_off, const int64_t *close,
                                        int close_ld, const int *close_len, const int64_t *think_end,
                                        const int *mask_bits, int64_t mask_ld, const int *mask_row,
                                        cudaStream_t stream) {
  using namespace seventy;
  if (logits == nullptr || counts == nullptr || prompt == nullptr || slots == nullptr || presence == nullptr ||
      frequency == nullptr || repetition == nullptr || rows < 0 || width < 1 || ld < width ||
      counts_ld < width || rows_per_seq < 1 || rows_per_seq > kPenaltyMaxRows || rows % rows_per_seq ||
      (force_off != nullptr && (close == nullptr || close_len == nullptr || think_end == nullptr || close_ld < 1)) ||
      (mask_row != nullptr && (mask_bits == nullptr || mask_ld < (vocab_lo + width + 31) / 32)))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (rows == 0) return SEVENTY_OK;
  const dim3 grid((width + kPenaltyChunk - 1) / kPenaltyChunk, rows);
  apply_penalties_kernel<<<grid, kPenaltyThreads, 0, stream>>>(logits, ld, width, counts, prompt, counts_ld, slots,
                                                               tokens, rows_per_seq, vocab_lo, presence, frequency,
                                                               repetition, leaving, force_off, close, close_ld,
                                                               close_len, think_end, mask_bits, mask_ld, mask_row);
  return launch_status();
}
