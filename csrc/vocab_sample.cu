#include "common.cuh"
#include "keyed.cuh"

/*
 * Speculative acceptance over the whole vocabulary (seventy/engine/spec.py: FullVocab.measure and full_vocab_accept
 * are the reference; seventy/ops/reference.py has vocab_chunk_sums). A row's weight of a token is
 * e = exp((x - top) * (1 / temp)), kept when e >= min_p (top: the row's largest logit over the whole vocabulary).
 * Rows with temp <= 0 do not sample from the whole vocabulary.
 *
 *   vocab_chunk_sums   sums[r, c]: the kept weights of chunk c (kFullChunk entries) of row r. One block of 256
 *                      threads per (chunk, row); rows with temp <= 0 get zeros.
 *   vocab_row_stats    stats[r] = (the row's sum of its chunk sums, the kept weight of the row's probe token when this
 *                      rank's vocabulary span holds it, else 0). One block per row.
 *   full_vocab_accept  per sequence (one block): the accepted drafts n (draft j passes while u_accept * q(draft) <=
 *                      e(draft) / total), the correction min(e(c), q(c) * total) of each candidate c at position n
 *                      that this rank holds (q summed over equal candidates, counted at the first of them) and its
 *                      column, and this rank's sums of the residual (each chunk sum minus its corrections, at least
 *                      0) and of the plain weights.
 *   full_vocab_pick    per sequence (one block): the rank whose span holds the point u_residual[n] * total of the
 *                      CDF over every rank's sums (residual weights when position n has a draft distribution and
 *                      some residual is left, else plain weights; ranks in vocabulary order), and on this rank the
 *                      chunk and the entry of that point: the first entry whose cumulative weight passes it, at most
 *                      the last entry of positive weight.
 *   full_vocab_finish  per sequence (one thread) with temp > 0: the drafts up to n, then the picked rank's token, cut
 *                      at the first stop token and at the token limit (cut_at_stops), written over the top-k
 *                      acceptance's accepted count and new tokens.
 *   keyed_vocab_best   per keyed row: the largest x / temp + keyed_gumbel of the kept tokens of this rank's span
 *                      and its token. One block per row and chunk of kKeyedChunk tokens (keyed_vocab_part); a token
 *                      whose x / temp + kGumbelMax does not pass the thread's best so far cannot win and skips its
 *                      Gumbel number. Each block puts its best into the row's 64-bit word with atomicMax: the order
 *                      of the value (keyed_order) above, 2^32 - 1 - token below, so the word of the largest value and
 *                      of the smallest token of equal values wins in any order of the blocks (keyed_better's rule,
 *                      the same result as one block per row). keyed_vocab_unpack then writes the value and the token.
 */

namespace seventy {
namespace {

constexpr int kChunkThreads = 256;
constexpr int kFullChunk = 1024;
constexpr int kMaxCands = 64;
constexpr int kMaxChunks = 4096;
constexpr int kMaxRanks = 8;

__device__ __forceinline__ float kept_weight(float x, float top, float inv, float min_p) {
  const float e = expf((x - top) * inv);
  return e >= min_p ? e : 0.0f;
}

__device__ __forceinline__ float warp_inclusive(float v) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    const float other = __shfl_up_sync(0xffffffffu, v, offset);
    if (lane >= offset) v += other;
  }
  return v;
}

/*
 * Inclusive prefix sum of v over the block in thread order; *total gets the block's sum. scratch: 33 floats.
 */
__device__ float block_inclusive(float v, float *scratch, float *total) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
  v = warp_inclusive(v);
  __syncthreads();
  if (lane == 31) scratch[warp] = v;
  __syncthreads();
  if (warp == 0) {
    float w = lane < warps ? scratch[lane] : 0.0f;
    w = warp_inclusive(w);
    if (lane < warps) scratch[lane] = w;
    if (lane == warps - 1) scratch[32] = w;
  }
  __syncthreads();
  if (warp > 0) v += scratch[warp - 1];
  *total = scratch[32];
  __syncthreads();
  return v;
}

__device__ int block_max_int(int v, int *scratch) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) v = max(v, __shfl_xor_sync(0xffffffffu, v, offset));
  __syncthreads();
  if (lane == 0) scratch[warp] = v;
  __syncthreads();
  v = lane < warps ? scratch[lane] : -1;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) v = max(v, __shfl_xor_sync(0xffffffffu, v, offset));
  __syncthreads();
  return v;
}

__device__ int block_count(bool flag, int *scratch) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
  int v = __popc(__ballot_sync(0xffffffffu, flag));
  __syncthreads();
  if (lane == 0) scratch[warp] = v;
  __syncthreads();
  v = lane < warps ? scratch[lane] : 0;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_xor_sync(0xffffffffu, v, offset);
  __syncthreads();
  return v;
}

__global__ void vocab_chunk_sums_kernel(float *sums, const float *x, int64_t ld, int n, int chunk, int chunks,
                                        const float *top, const float *temp, const float *min_p) {
  __shared__ float scratch[32];
  const int c = blockIdx.x, r = blockIdx.y;
  const float t = temp[r];
  float acc = 0.0f;
  if (t > 0.0f) {
    const float hi = top[r], inv = 1.0f / t, floor_p = min_p[r];
    const float *row = x + static_cast<int64_t>(r) * ld;
    const int start = c * chunk, stop = min(n, start + chunk);
    for (int i = start + threadIdx.x; i < stop; i += blockDim.x) acc += kept_weight(row[i], hi, inv, floor_p);
  }
  acc = block_sum(acc, scratch);
  if (threadIdx.x == 0) sums[static_cast<int64_t>(r) * chunks + c] = acc;
}

__global__ void vocab_row_stats_kernel(float *stats, const float *sums, int chunks, const float *x, int64_t ld, int n,
                                       int64_t lo, const int64_t *probe, const float *top, const float *temp,
                                       const float *min_p) {
  __shared__ float scratch[32];
  const int r = blockIdx.x;
  float acc = 0.0f;
  for (int c = threadIdx.x; c < chunks; c += blockDim.x) acc += sums[static_cast<int64_t>(r) * chunks + c];
  acc = block_sum(acc, scratch);
  if (threadIdx.x == 0) {
    float e = 0.0f;
    const int64_t col = probe[r] - lo;
    if (temp[r] > 0.0f && col >= 0 && col < n)
      e = kept_weight(x[static_cast<int64_t>(r) * ld + col], top[r], 1.0f / temp[r], min_p[r]);
    stats[2 * r] = acc;
    stats[2 * r + 1] = e;
  }
}

__global__ void full_vocab_accept_kernel(int64_t *n_out, float *totals, float *corr_out, int64_t *corr_col_out,
                                         const float *stats, const float *sums, int chunks, const float *x,
                                         int64_t ld, int n_cols, int64_t lo, const int64_t *drafts,
                                         int64_t drafts_ld, const float *q, const int64_t *cand,
                                         const float *u_accept, const float *top, const float *temp,
                                         const float *min_p, int k, int c) {
  __shared__ float corr[kMaxCands];
  __shared__ int64_t corr_col[kMaxCands];
  __shared__ int n_sh;
  __shared__ float scratch[32];
  const int b = blockIdx.x, t = threadIdx.x, k1 = k + 1;
  if (t == 0) {
    int n = 0;
    for (; n < k; ++n) {
      const int64_t d = drafts[b * drafts_ld + n];
      const int64_t base = (static_cast<int64_t>(b) * k + n) * c;
      float qd = 0.0f;
      for (int j = 0; j < c; ++j)
        if (cand[base + j] == d) qd += q[base + j];
      const int row = b * k1 + n;
      const float pd = stats[2 * row + 1] / fmaxf(stats[2 * row], 1e-30f);
      if (!(qd > 0.0f && u_accept[b * k + n] * qd <= pd)) break;
    }
    n_sh = n;
    n_out[b] = n;
  }
  __syncthreads();
  const int n = n_sh, r = b * k1 + n;
  const float tp = temp[r], inv = tp > 0.0f ? 1.0f / tp : 1.0f, hi = top[r], mp = min_p[r];
  const float total = stats[2 * r];
  if (t < c) {
    float value = 0.0f;
    int64_t col_kept = -1;
    if (n < k && tp > 0.0f) {
      const int64_t base = (static_cast<int64_t>(b) * k + n) * c;
      const int64_t id = cand[base + t];
      bool first = true;
      float q_token = 0.0f;
      for (int j = 0; j < c; ++j) {
        if (cand[base + j] == id) {
          q_token += q[base + j];
          if (j < t) first = false;
        }
      }
      const int64_t col = id - lo;
      if (first && col >= 0 && col < n_cols) {
        value = fminf(kept_weight(x[static_cast<int64_t>(r) * ld + col], hi, inv, mp), q_token * total);
        col_kept = col;
      }
    }
    corr[t] = value;
    corr_col[t] = col_kept;
    corr_out[static_cast<int64_t>(b) * c + t] = value;
    corr_col_out[static_cast<int64_t>(b) * c + t] = col_kept;
  }
  __syncthreads();
  float res = 0.0f, plain = 0.0f;
  for (int ch = t; ch < chunks; ch += blockDim.x) {
    const float s = sums[static_cast<int64_t>(r) * chunks + ch];
    float minus = 0.0f;
    for (int j = 0; j < c; ++j)
      if (corr_col[j] >= 0 && corr_col[j] / kFullChunk == ch) minus += corr[j];
    res += fmaxf(s - minus, 0.0f);
    plain += s;
  }
  res = block_sum(res, scratch);
  plain = block_sum(plain, scratch);
  if (t == 0) {
    totals[2 * b] = res;
    totals[2 * b + 1] = plain;
  }
}

__global__ void full_vocab_pick_kernel(int64_t *pick, int64_t *owner_out, const float *every, int size, int rank,
                                       int rows, const int64_t *n_in, const float *corr_in,
                                       const int64_t *corr_col_in, const float *sums, int chunks, const float *x,
                                       int64_t ld, int n_cols, int64_t lo, const float *u_residual, const float *top,
                                       const float *temp, const float *min_p, int k, int c) {
  __shared__ float cum[kMaxChunks];
  __shared__ float wts[kMaxChunks];
  __shared__ float corr[kMaxCands];
  __shared__ int64_t corr_col[kMaxCands];
  __shared__ float scratch[33];
  __shared__ int iscratch[32];
  __shared__ float target_sh;
  __shared__ int use_sh;
  const int b = blockIdx.x, t = threadIdx.x, k1 = k + 1;
  const int n = static_cast<int>(n_in[b]), r = b * k1 + n;
  const float tp = temp[r], inv = tp > 0.0f ? 1.0f / tp : 1.0f, hi = top[r], mp = min_p[r];
  if (t == 0) {
    float res_all = 0.0f;
    for (int s = 0; s < size; ++s) res_all += every[(static_cast<int64_t>(s) * rows + b) * 2];
    const int use = n < k && res_all > 0.0f;
    float per[kMaxRanks], ends[kMaxRanks], acc = 0.0f;
    for (int s = 0; s < size; ++s) {
      per[s] = every[(static_cast<int64_t>(s) * rows + b) * 2 + (use ? 0 : 1)];
      acc += per[s];
      ends[s] = acc;
    }
    const float target = u_residual[b * k1 + n] * acc;
    int owner = 0, last_rank = 0;
    for (int s = 0; s < size; ++s) {
      owner += ends[s] <= target ? 1 : 0;
      if (per[s] > 0.0f) last_rank = s;
    }
    owner_out[b] = min(owner, last_rank);
    target_sh = fmaxf(target - (ends[rank] - per[rank]), 0.0f);
    use_sh = use;
  }
  __syncthreads();
  const bool use = use_sh != 0;
  const float tgt = target_sh;
  if (t < c) {
    corr[t] = use ? corr_in[static_cast<int64_t>(b) * c + t] : 0.0f;
    corr_col[t] = use ? corr_col_in[static_cast<int64_t>(b) * c + t] : -1;
  }
  __syncthreads();
  float carry = 0.0f;
  int last = -1, below = 0;
  for (int start = 0; start < chunks; start += blockDim.x) {
    const int ch = start + t;
    float w = 0.0f;
    if (ch < chunks) {
      w = sums[static_cast<int64_t>(r) * chunks + ch];
      if (use) {
        float minus = 0.0f;
        for (int j = 0; j < c; ++j)
          if (corr_col[j] >= 0 && corr_col[j] / kFullChunk == ch) minus += corr[j];
        w = fmaxf(w - minus, 0.0f);
      }
    }
    float tile_total;
    const float inclusive = carry + block_inclusive(w, scratch, &tile_total);
    if (ch < chunks) {
      wts[ch] = w;
      cum[ch] = inclusive;
    }
    below += block_count(ch < chunks && inclusive <= tgt, iscratch);
    last = max(last, block_max_int(ch < chunks && w > 0.0f ? ch : -1, iscratch));
    carry += tile_total;
  }
  __syncthreads();
  const int ci = max(0, min(below, last));
  const float t_in = tgt - (cum[ci] - wts[ci]);
  constexpr int per_thread = kFullChunk / kChunkThreads;
  float w[per_thread], run = 0.0f;
  const int64_t base_col = static_cast<int64_t>(ci) * kFullChunk;
#pragma unroll
  for (int i = 0; i < per_thread; ++i) {
    const int64_t col = base_col + t * per_thread + i;
    float v = 0.0f;
    if (col < n_cols && tp > 0.0f) {
      v = kept_weight(x[static_cast<int64_t>(r) * ld + col], hi, inv, mp);
      for (int j = 0; j < c; ++j)
        if (corr_col[j] == col) v = fmaxf(v - corr[j], 0.0f);
    }
    w[i] = v;
    run += v;
  }
  float block_total;
  const float before = block_inclusive(run, scratch, &block_total) - run;
  float acc = before;
  int count = 0, last_entry = -1;
#pragma unroll
  for (int i = 0; i < per_thread; ++i) {
    acc += w[i];
    count += acc <= t_in ? 1 : 0;
    if (w[i] > 0.0f) last_entry = t * per_thread + i;
  }
  __syncthreads();
  if (t < 32) iscratch[t] = 0;
  __syncthreads();
  atomicAdd(&iscratch[0], count);
  __syncthreads();
  const int below_entries = iscratch[0];
  const int last_pos = block_max_int(last_entry, iscratch);
  if (t == 0) pick[b] = lo + base_col + max(0, min(below_entries, last_pos));
}

__global__ void full_vocab_finish_kernel(int64_t *n_io, int64_t *new_io, const int64_t *picks, const int64_t *owner,
                                         int rows, const int64_t *n_full, const int64_t *drafts, int64_t drafts_ld,
                                         const int64_t *stop, int stops, const int64_t *limit, const float *wide_temp,
                                         int k) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= rows || !(wide_temp[b] > 0.0f)) return;
  const int k1 = k + 1;
  const int64_t nf = n_full[b];
  const int64_t token = picks[owner[b] * rows + b];
  int64_t first = k1;
  for (int j = 0; j < k1; ++j) {
    const int64_t v = j < nf ? drafts[b * drafts_ld + j] : (j == nf ? token : (j < k ? drafts[b * drafts_ld + j] : 0));
    new_io[static_cast<int64_t>(b) * k1 + j] = v;
    if (j <= nf && first == k1)
      for (int s = 0; s < stops; ++s)
        if (stop[static_cast<int64_t>(b) * stops + s] == v) {
          first = j;
          break;
        }
  }
  int64_t n = nf < first ? nf : first;
  const int64_t cap = limit[b] - 1;
  n_io[b] = n < cap ? n : cap;
}

constexpr int kKeyedChunk = 4096;

__device__ __forceinline__ uint32_t keyed_order(float v) {
  const uint32_t u = __float_as_uint(v == 0.0f ? 0.0f : v);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float keyed_value(uint32_t k) {
  return __uint_as_float((k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k);
}

__global__ void keyed_vocab_part_kernel(unsigned long long *packed, const float *x, int64_t ld, int n, int64_t lo,
                                        const float *top, const float *temp, const float *min_p,
                                        const int64_t *keys) {
  __shared__ float sv[32];
  __shared__ int64_t st[32];
  const int r = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
  const int start = blockIdx.y * kKeyedChunk, stop = min(n, start + kKeyedChunk);
  float best = -INFINITY;
  int64_t tok = kNoToken;
  const float t = temp[r];
  if (t > 0.0f && keys[3 * r] != 0) {
    const float hi = top[r], inv = 1.0f / t, floor_p = min_p[r];
    const int64_t key = keys[3 * r + 1], pos = keys[3 * r + 2];
    const float *row = x + static_cast<int64_t>(r) * ld;
    for (int i = start + threadIdx.x; i < stop; i += blockDim.x) {
      const float xi = row[i];
      if (kept_weight(xi, hi, inv, floor_p) <= 0.0f) continue;
      const float scaled = xi / t;
      if (scaled + kGumbelMax <= best) continue;
      const float s = scaled + keyed_gumbel(key, pos, lo + i);
      keyed_better(best, tok, s, lo + i);
    }
  }
  keyed_warp_best(best, tok);
  if (lane == 0) {
    sv[warp] = best;
    st[warp] = tok;
  }
  __syncthreads();
  if (warp == 0) {
    best = lane < warps ? sv[lane] : -INFINITY;
    tok = lane < warps ? st[lane] : kNoToken;
    keyed_warp_best(best, tok);
    if (lane == 0 && best > -INFINITY)
      atomicMax(packed + r, (static_cast<unsigned long long>(keyed_order(best)) << 32) |
                                (0xFFFFFFFFull - static_cast<uint32_t>(tok)));
  }
}

__global__ void keyed_vocab_unpack_kernel(float *best_out, int64_t *best_id, int rows) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  const unsigned long long w = reinterpret_cast<const unsigned long long *>(best_id)[r];
  best_out[r] = w ? keyed_value(static_cast<uint32_t>(w >> 32)) : -INFINITY;
  best_id[r] = w ? static_cast<int64_t>(0xFFFFFFFFull - (w & 0xFFFFFFFFull)) : kNoToken;
}

}  // namespace
}  // namespace seventy

SEVENTY_API int seventy_keyed_vocab_best(float *best, int64_t *best_id, const float *x, int64_t ld, int rows, int n,
                                         int64_t lo, const float *top, const float *temp, const float *min_p,
                                         const int64_t *keys, cudaStream_t stream) {
  using namespace seventy;
  if (best == nullptr || best_id == nullptr || x == nullptr || top == nullptr || temp == nullptr ||
      min_p == nullptr || keys == nullptr || rows < 0 || n < 0 || lo < 0 || lo + n > 0x7FFFFFFF)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (rows == 0) return SEVENTY_OK;
  const cudaError_t cleared = cudaMemsetAsync(best_id, 0, sizeof(int64_t) * static_cast<size_t>(rows), stream);
  if (cleared != cudaSuccess) return static_cast<int>(cleared);
  const int chunks = (n + kKeyedChunk - 1) / kKeyedChunk;
  if (chunks > 0)
    keyed_vocab_part_kernel<<<dim3(rows, chunks), kChunkThreads, 0, stream>>>(
        reinterpret_cast<unsigned long long *>(best_id), x, ld, n, lo, top, temp, min_p, keys);
  keyed_vocab_unpack_kernel<<<(rows + 255) / 256, 256, 0, stream>>>(best, best_id, rows);
  return launch_status();
}

SEVENTY_API int seventy_vocab_chunk_sums(float *sums, const float *x, int64_t ld, int rows, int n, int chunk,
                                         const float *top, const float *temp, const float *min_p,
                                         cudaStream_t stream) {
  using namespace seventy;
  if (sums == nullptr || x == nullptr || top == nullptr || temp == nullptr || min_p == nullptr || rows < 0 || n < 1 ||
      chunk < 1 || ld < n || rows > 65535)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (rows == 0) return SEVENTY_OK;
  const int chunks = (n + chunk - 1) / chunk;
  vocab_chunk_sums_kernel<<<dim3(chunks, rows), kChunkThreads, 0, stream>>>(sums, x, ld, n, chunk, chunks, top, temp,
                                                                            min_p);
  return launch_status();
}

SEVENTY_API int seventy_vocab_row_stats(float *stats, const float *sums, int chunks, const float *x, int64_t ld,
                                        int rows, int n, int64_t lo, const int64_t *probe, const float *top,
                                        const float *temp, const float *min_p, cudaStream_t stream) {
  using namespace seventy;
  if (stats == nullptr || sums == nullptr || x == nullptr || probe == nullptr || rows < 0 || n < 1 || ld < n ||
      chunks < 1)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (rows == 0) return SEVENTY_OK;
  vocab_row_stats_kernel<<<rows, kChunkThreads, 0, stream>>>(stats, sums, chunks, x, ld, n, lo, probe, top, temp,
                                                             min_p);
  return launch_status();
}

SEVENTY_API int seventy_full_vocab_accept(int64_t *n_out, float *totals, float *corr, int64_t *corr_col,
                                          const float *stats, const float *sums, int chunks, const float *x,
                                          int64_t ld, int n, int64_t lo, const int64_t *drafts, int64_t drafts_ld,
                                          const float *q, const int64_t *cand, const float *u_accept,
                                          const float *top, const float *temp, const float *min_p, int rows, int k,
                                          int c, cudaStream_t stream) {
  using namespace seventy;
  if (n_out == nullptr || totals == nullptr || corr == nullptr || corr_col == nullptr || stats == nullptr ||
      sums == nullptr || x == nullptr || rows < 0 || k < 0 || c < 1 || c > kMaxCands || chunks < 1)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (rows == 0) return SEVENTY_OK;
  full_vocab_accept_kernel<<<rows, kChunkThreads, 0, stream>>>(n_out, totals, corr, corr_col, stats, sums, chunks, x,
                                                               ld, n, lo, drafts, drafts_ld, q, cand, u_accept, top,
                                                               temp, min_p, k, c);
  return launch_status();
}

SEVENTY_API int seventy_full_vocab_pick(int64_t *pick, int64_t *owner, const float *every, int size, int rank,
                                        const int64_t *n_in, const float *corr, const int64_t *corr_col,
                                        const float *sums, int chunks, const float *x, int64_t ld, int n, int64_t lo,
                                        const float *u_residual, const float *top, const float *temp,
                                        const float *min_p, int rows, int k, int c, cudaStream_t stream) {
  using namespace seventy;
  if (pick == nullptr || owner == nullptr || every == nullptr || size < 1 || size > kMaxRanks || rank < 0 ||
      rank >= size || rows < 0 || c < 1 || c > kMaxCands || chunks < 1 || chunks > kMaxChunks ||
      kFullChunk % kChunkThreads != 0)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (rows == 0) return SEVENTY_OK;
  full_vocab_pick_kernel<<<rows, kChunkThreads, 0, stream>>>(pick, owner, every, size, rank, rows, n_in, corr,
                                                             corr_col, sums, chunks, x, ld, n, lo, u_residual, top,
                                                             temp, min_p, k, c);
  return launch_status();
}

SEVENTY_API int seventy_full_vocab_finish(int64_t *n_io, int64_t *new_io, const int64_t *picks, const int64_t *owner,
                                          const int64_t *n_full, const int64_t *drafts, int64_t drafts_ld,
                                          const int64_t *stop, int stops, const int64_t *limit,
                                          const float *wide_temp, int rows, int k, cudaStream_t stream) {
  using namespace seventy;
  if (n_io == nullptr || new_io == nullptr || picks == nullptr || owner == nullptr || n_full == nullptr ||
      limit == nullptr || wide_temp == nullptr || rows < 0 || k < 0 || stops < 0)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (rows == 0) return SEVENTY_OK;
  full_vocab_finish_kernel<<<(rows + 63) / 64, 64, 0, stream>>>(n_io, new_io, picks, owner, rows, n_full, drafts,
                                                                drafts_ld, stop, stops, limit, wide_temp, k);
  return launch_status();
}
