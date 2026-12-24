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
 * A forced row takes its forced token and no mask (the grammars allow the closing tokens of the reasoning). Each
 * block reads the mask words of its chunk once, side by side, into shared memory (stage_mask_words): the words can
 * be in mapped host memory (the mask board of the speculative graphs), where one read of a word per thread would be
 * one bus transaction per word.
 *
 * Logit bias (bias_tok, may be null): sequence b adds bias_val[b, i] to the logit of token bias_tok[b, i] (-1: an
 * empty slot; -inf: the token never comes) before the penalties, in the order of i (the host's order), on every row
 * that takes no forced token. Warp 0 of each block finds the slots in its chunk with one ballot; a block without
 * such a slot reads no more.
 *
 * Early stops (ban, may be null; min_tokens): rows j < ban_rows[b] of sequence b give -inf to the tokens
 * ban[b, 0 .. ban_ld) (the end and stop tokens; -1: an empty slot), after the penalties, the masks and a forced
 * token, as the host's ban_early_stops.
 *
 * Waits for host values (seventy_wait_host_value): the speculative graphs start before the host has computed the
 * grammar masks of the step; one thread waits until the host writes the step's number, then the penalties read the
 * masks. The wait reads the number with system-scope acquire loads: the host wrote the masks before the number, so
 * every later kernel of the stream sees the masks with plain loads (PTX memory model: the acquire synchronizes with
 * the host's stores, and stream order carries it to the next kernel; cache-volatile loads of the words were 4 to 20
 * times slower than a copy). A wait that passes its time limit writes 1 to the abort word (mapped host memory) and
 * lets the step go on; the host reads that word after the step and drops the step.
 */

namespace seventy {
namespace {

constexpr int kPenaltyMaxRows = 64;
constexpr int kPenaltyThreads = 256;
constexpr int kPenaltyChunk = 8192;
constexpr int kMaskWords = kPenaltyChunk / 32 + 1;
constexpr int kBiasSlots = 32;
/*
 * The bias slots of sequence b whose token is in [lo + v0, lo + v1), in slot order, into col (shard column) and val
 * (shared memory). Returns their count. Every thread of the block must call it.
 */
__device__ __forceinline__ int stage_bias(int *col, float *val, const int64_t *bias_tok, const float *bias_val,
                                          int bias_ld, int b, int64_t lo, int v0, int v1) {
  __shared__ int count;
  if (threadIdx.x < 32) {
    const int i = threadIdx.x;
    const int64_t t = i < bias_ld ? bias_tok[static_cast<int64_t>(b) * bias_ld + i] : -1;
    const bool in = t >= 0 && t - lo >= v0 && t - lo < v1;
    const unsigned ballot = __ballot_sync(0xffffffffu, in);
    if (in) {
      const int at = __popc(ballot & ((1u << i) - 1u));
      col[at] = static_cast<int>(t - lo);
      val[at] = bias_val[static_cast<int64_t>(b) * bias_ld + i];
    }
    if (i == 0) count = __popc(ballot);
  }
  __syncthreads();
  return count;
}
/*
 * min_tokens: -inf for the ban tokens of sequence b in [lo + v0, lo + v1) when row j is one of its first ban_rows[b]
 * rows. Called after a __syncthreads that ends the block's other writes of the row.
 */
__device__ __forceinline__ void ban_stops(float *x_row, const int64_t *ban, int ban_ld, const int *ban_rows, int b,
                                          int j, int64_t lo, int v0, int v1) {
  if (ban == nullptr || j >= ban_rows[b]) return;
  for (int i = threadIdx.x; i < ban_ld; i += blockDim.x) {
    const int64_t t = ban[static_cast<int64_t>(b) * ban_ld + i];
    if (t >= 0 && t - lo >= v0 && t - lo < v1) x_row[t - lo] = -INFINITY;
  }
}

/*
 * The mask words of tokens [lo + v0, lo + v1) of a mask row into dst (shared memory), side by side: word t / 32 of
 * the row is dst[t / 32 - w0]. Returns w0. Every thread of the block must call it.
 */
__device__ __forceinline__ int64_t stage_mask_words(int *dst, const int *bits, int64_t lo, int v0, int v1) {
  const int64_t w0 = (lo + v0) >> 5;
  const int n = v1 > v0 ? static_cast<int>(((lo + v1 - 1) >> 5) - w0 + 1) : 0;
  for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = bits[w0 + i];
  __syncthreads();
  return w0;
}

__device__ __forceinline__ bool mask_allows(const int *words, int64_t w0, int64_t t) {
  return (words[(t >> 5) - w0] >> (t & 31)) & 1;
}

__global__ void apply_penalties_kernel(float *logits, int64_t ld, int width, const int *counts,
                                       const uint8_t *prompt, int64_t counts_ld, const int *slots,
                                       const int64_t *tokens, int rows_per_seq, int64_t vocab_lo,
                                       const float *presence, const float *frequency, const float *repetition,
                                       const int64_t *leaving, const int *force_off, const int64_t *close,
                                       int close_ld, const int *close_len, const int64_t *think_end,
                                       const int *mask_bits, int64_t mask_ld, const int *mask_row,
                                       const int64_t *bias_tok, const float *bias_val, int bias_ld,
                                       const int64_t *ban, int ban_ld, const int *ban_rows) {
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
        if (ban != nullptr) {
          __syncthreads();
          ban_stops(x_row, ban, ban_ld, ban_rows, b, j, vocab_lo, v0, v1);
        }
        return;
      }
    }
  }
  const float pres = presence[b], freq = frequency[b], rep = repetition[b];
  const int m = mask_row != nullptr ? mask_row[row] : -1;
  __shared__ int words[kMaskWords];
  const int64_t w0 = m >= 0 ? stage_mask_words(words, mask_bits + static_cast<int64_t>(m) * mask_ld, vocab_lo, v0, v1)
                            : 0;
  __shared__ int bias_col[kBiasSlots];
  __shared__ float bias_add[kBiasSlots];
  const int nb = bias_tok != nullptr ? stage_bias(bias_col, bias_add, bias_tok, bias_val, bias_ld, b, vocab_lo, v0, v1)
                                     : 0;
  const bool banned = ban != nullptr && j < ban_rows[b];
  if (pres == 0.0f && freq == 0.0f && rep == 1.0f) {
    if (m < 0 && nb == 0 && !banned) return;
    if (nb > 0 && threadIdx.x == 0)
      for (int i = 0; i < nb; ++i) x_row[bias_col[i]] += bias_add[i];
    if (m >= 0) {
      __syncthreads();
      for (int v = v0 + threadIdx.x; v < v1; v += blockDim.x)
        if (!mask_allows(words, w0, vocab_lo + v)) x_row[v] = -INFINITY;
    }
    if (banned) {
      __syncthreads();
      ban_stops(x_row, ban, ban_ld, ban_rows, b, j, vocab_lo, v0, v1);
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
    for (int i = 0; i < nb; ++i)
      if (bias_col[i] == v) x += bias_add[i];
    if (rep != 1.0f && (c > 0 || p_row[v])) x = x > 0.0f ? x / rep : x * rep;
    x -= freq * static_cast<float>(c);
    if (c > 0) x -= pres;
    if (m >= 0 && !mask_allows(words, w0, vocab_lo + v)) x = -INFINITY;
    x_row[v] = x;
  }
  if (banned) {
    __syncthreads();
    ban_stops(x_row, ban, ban_ld, ban_rows, b, j, vocab_lo, v0, v1);
  }
}

__global__ void apply_token_mask_kernel(float *logits, int64_t ld, int width, const int *bits, int64_t bits_ld,
                                        const int *mask_row) {
  const int row = blockIdx.y;
  const int m = mask_row[row];
  if (m < 0) return;
  float *x_row = logits + static_cast<int64_t>(row) * ld;
  const int v0 = blockIdx.x * kPenaltyChunk;
  const int v1 = min(width, v0 + kPenaltyChunk);
  __shared__ int words[kMaskWords];
  const int64_t w0 = stage_mask_words(words, bits + static_cast<int64_t>(m) * bits_ld, 0, v0, v1);
  for (int v = v0 + threadIdx.x; v < v1; v += blockDim.x)
    if (!mask_allows(words, w0, v)) x_row[v] = -INFINITY;
}

__device__ __forceinline__ uint64_t globaltimer_ns() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__device__ __forceinline__ long long load_acquire_sys(const int64_t *p) {
  long long v;
  asm volatile("ld.acquire.sys.global.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}

__global__ void wait_host_value_kernel(const int64_t *value, int *abort, const int64_t *want, int64_t timeout_ns) {
  const long long w = *want;
  if (w <= 0) return;
  uint64_t start = 0;
  for (uint32_t polls = 1; load_acquire_sys(value) < w; ++polls) {
    if ((polls & 255u) == 0) {
      const uint64_t now = globaltimer_ns();
      if (start == 0) {
        start = now;
      } else if (now - start > static_cast<uint64_t>(timeout_ns)) {
        *reinterpret_cast<volatile int *>(abort) = 1;
        __threadfence_system();
        return;
      }
    }
    __nanosleep(256);
  }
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

SEVENTY_API int seventy_wait_host_value(const int64_t *value, int *abort, const int64_t *want, int64_t timeout_ns,
                                        cudaStream_t stream) {
  using namespace seventy;
  if (value == nullptr || abort == nullptr || want == nullptr || timeout_ns <= 0) return SEVENTY_ERR_INVALID_ARGUMENT;
  wait_host_value_kernel<<<1, 1, 0, stream>>>(value, abort, want, timeout_ns);
  return launch_status();
}

SEVENTY_API int seventy_apply_penalties(float *logits, int64_t ld, int rows, int width, const int *counts,
                                        const uint8_t *prompt, int64_t counts_ld, const int *slots,
                                        const int64_t *tokens, int rows_per_seq, int64_t vocab_lo,
                                        const float *presence, const float *frequency, const float *repetition,
                                        const int64_t *leaving, const int *force_off, const int64_t *close,
                                        int close_ld, const int *close_len, const int64_t *think_end,
                                        const int *mask_bits, int64_t mask_ld, const int *mask_row,
                                        const int64_t *bias_tok, const float *bias_val, int bias_ld,
                                        const int64_t *ban, int ban_ld, const int *ban_rows, cudaStream_t stream) {
  using namespace seventy;
  if (logits == nullptr || counts == nullptr || prompt == nullptr || slots == nullptr || presence == nullptr ||
      frequency == nullptr || repetition == nullptr || rows < 0 || width < 1 || ld < width ||
      counts_ld < width || rows_per_seq < 1 || rows_per_seq > kPenaltyMaxRows || rows % rows_per_seq ||
      (force_off != nullptr && (close == nullptr || close_len == nullptr || think_end == nullptr || close_ld < 1)) ||
      (mask_row != nullptr && (mask_bits == nullptr || mask_ld < (vocab_lo + width + 31) / 32)) ||
      (bias_tok != nullptr && (bias_val == nullptr || bias_ld < 1 || bias_ld > kBiasSlots)) ||
      (ban != nullptr && (ban_rows == nullptr || ban_ld < 1)))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (rows == 0) return SEVENTY_OK;
  const dim3 grid((width + kPenaltyChunk - 1) / kPenaltyChunk, rows);
  apply_penalties_kernel<<<grid, kPenaltyThreads, 0, stream>>>(logits, ld, width, counts, prompt, counts_ld, slots,
                                                               tokens, rows_per_seq, vocab_lo, presence, frequency,
                                                               repetition, leaving, force_off, close, close_ld,
                                                               close_len, think_end, mask_bits, mask_ld, mask_row,
                                                               bias_tok, bias_val, bias_ld, ban, ban_ld, ban_rows);
  return launch_status();
}
