#include "common.cuh"

/*
 * The radix passes of the top-p nucleus over the whole vocabulary (seventy/engine/spec.py, nucleus_floor; reference:
 * _radix_hist there). A logit x has the order-preserving 32-bit key k(x) (bits | 1 << 31 for x >= 0, ~bits for
 * x < 0), so a larger key is a larger logit.
 *
 *   vocab_radix_hist  hist[r, b]: the sum of the weights exp((x - top[r]) * inv[r]) of the logits of row r whose key
 *                     has the bits above `shift + 8` equal to prefix[r] and bits shift .. shift + 7 equal to b. One
 *                     block of 256 threads per row; rows with active[r] == 0 get zeros. The bins add in shared
 *                     memory with atomic adds, so their last bits can change between runs.
 *   nucleus_floor     the whole of seventy.engine.spec.nucleus_floor for one rank (no tensor parallel): one block of
 *                     256 threads per row. Rows with temp <= 0 or top_p >= 1 get 0 at once. The total weight adds in
 *                     thread order (block_sum); when the row's top values hold the nucleus, its last token comes
 *                     from their cumulative weights (one warp, in order); else four radix passes in shared memory
 *                     (vocab_radix_hist's bins, then the lowest bin whose higher bins weigh at most top_p times the
 *                     total). floor = exp((tau - top) / temp) * (1 - margin).
 *   nucleus_held      the steps of nucleus_floor on tensor-parallel ranks before the radix passes, one warp per row:
 *                     target = top_p * total, the nucleus from the merged top values when they hold it (tau), and
 *                     active (temp > 0, top_p < 1, not held) for the radix passes.
 *   nucleus_select    one radix pass's choice on tensor-parallel ranks, one warp per row: the bins of all ranks add
 *                     in rank order, the lowest bin whose higher bins weigh at most the target extends the prefix,
 *                     and the last pass (shift 0) writes the floor of every row (radix tau for active rows, the held
 *                     tau for the others with temp > 0 and top_p < 1, else 0).
 */

namespace seventy {
namespace {

constexpr int kRadixBins = 256;

__global__ void __launch_bounds__(kRadixBins) vocab_radix_hist_kernel(float *hist, const float *x, int64_t ld,
                                                                      int n, const float *top, const float *inv,
                                                                      const int64_t *prefix, int shift,
                                                                      const uint8_t *active) {
  __shared__ float bins[kRadixBins];
  const int r = blockIdx.x, tid = threadIdx.x;
  bins[tid] = 0.0f;
  __syncthreads();
  if (active[r]) {
    const float t = top[r], s = inv[r];
    const uint64_t want = static_cast<uint64_t>(prefix[r]);
    const float *row = x + static_cast<int64_t>(r) * ld;
    for (int i = tid; i < n; i += kRadixBins) {
      const float v = row[i];
      const uint32_t b = __float_as_uint(v);
      const uint32_t key = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
      if ((static_cast<uint64_t>(key) >> (shift + 8)) == want)
        atomicAdd(&bins[(key >> shift) & 0xffu], expf((v - t) * s));
    }
  }
  __syncthreads();
  hist[static_cast<int64_t>(r) * kRadixBins + tid] = bins[tid];
}

__device__ __forceinline__ uint32_t nucleus_key(float v) {
  const uint32_t b = __float_as_uint(v);
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ float nucleus_value(uint32_t key) {
  return __uint_as_float((key & 0x80000000u) ? (key & 0x7fffffffu) : ~key);
}

/* The cumulative weights of vals (one warp): the number of values whose earlier values weigh at most target, and
   whether all kvals values weigh more than target. */
__device__ __forceinline__ void held_count(const float *vals, int kvals, float mx, float inv, float target, int lane,
                                           int &count, bool &held) {
  float cum = 0.0f;
  count = 0;
  for (int j0 = 0; j0 < kvals; j0 += 32) {
    const int j = j0 + lane;
    const float v = j < kvals ? vals[j] : -INFINITY;
    const float w = j < kvals ? expf((v - mx) * inv) : 0.0f;
    float incl = w;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const float other = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += other;
    }
    incl += cum;
    count += __popc(__ballot_sync(0xffffffffu, j < kvals && incl - w <= target));
    cum = __shfl_sync(0xffffffffu, incl, 31);
  }
  held = cum > target;
}

__global__ void __launch_bounds__(kRadixBins) nucleus_floor_kernel(float *floor, const float *x, int64_t ld, int n,
                                                                   const float *top, const float *temp,
                                                                   const float *top_p, const float *vals,
                                                                   int64_t vals_ld, int kvals, float margin) {
  __shared__ float bins[kRadixBins];
  __shared__ float scratch[32];
  __shared__ float pick_state[2];
  __shared__ uint32_t pick_prefix;
  const int r = blockIdx.x, tid = threadIdx.x;
  const float t = temp[r], p = top_p[r];
  if (!(t > 0.0f) || !(p < 1.0f)) {
    if (tid == 0) floor[r] = 0.0f;
    return;
  }
  const float inv = 1.0f / t, mx = top[r];
  const float *row = x + static_cast<int64_t>(r) * ld;
  float part = 0.0f;
  for (int i = tid; i < n; i += kRadixBins) part += expf((row[i] - mx) * inv);
  const float target = p * block_sum(part, scratch);
  if (tid < 32) {
    int count = 0;
    bool held = false;
    if (vals != nullptr)
      held_count(vals + static_cast<int64_t>(r) * vals_ld, kvals, mx, inv, target, tid, count, held);
    if (tid == 0) {
      pick_state[0] = held ? 1.0f : 0.0f;
      pick_state[1] = held ? vals[static_cast<int64_t>(r) * vals_ld + max(count, 1) - 1] : 0.0f;
    }
  }
  __syncthreads();
  if (pick_state[0] > 0.0f) {
    if (tid == 0) floor[r] = expf((pick_state[1] - mx) * inv) * (1.0f - margin);
    return;
  }
  uint32_t prefix = 0;
  float above = 0.0f;
  for (int shift = 24; shift >= 0; shift -= 8) {
    bins[tid] = 0.0f;
    __syncthreads();
    for (int i = tid; i < n; i += kRadixBins) {
      const float v = row[i];
      const uint32_t key = nucleus_key(v);
      if ((static_cast<uint64_t>(key) >> (shift + 8)) == prefix)
        atomicAdd(&bins[(key >> shift) & 0xffu], expf((v - mx) * inv));
    }
    __syncthreads();
    if (tid < 32) {
      float higher = 0.0f;
      int pick = 255;
      for (int b0 = kRadixBins - 32; b0 >= 0; b0 -= 32) {
        const int b = b0 + 31 - tid;
        const float h = bins[b];
        float incl = h;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
          const float other = __shfl_up_sync(0xffffffffu, incl, o);
          if (tid >= o) incl += other;
        }
        const float excl = higher + incl - h;
        const unsigned ok = __ballot_sync(0xffffffffu, h > 0.0f && above + excl <= target);
        if (ok) {
          const int lane = 31 - __clz(ok);
          pick = b0 + 31 - lane;
          if (tid == lane) pick_state[0] = above + excl;
        }
        higher += __shfl_sync(0xffffffffu, incl, 31);
      }
      if (tid == 0) pick_prefix = (prefix << 8) | static_cast<uint32_t>(pick);
    }
    __syncthreads();
    above = pick_state[0];
    prefix = pick_prefix;
    __syncthreads();
  }
  if (tid == 0) floor[r] = expf((nucleus_value(prefix) - mx) * inv) * (1.0f - margin);
}

__global__ void __launch_bounds__(32) nucleus_held_kernel(float *target, float *tau, uint8_t *active,
                                                          const float *total, const float *top, const float *temp,
                                                          const float *top_p, const float *vals, int64_t vals_ld,
                                                          int kvals) {
  const int r = blockIdx.x, lane = threadIdx.x;
  const float t = temp[r], p = top_p[r];
  const bool on = t > 0.0f && p < 1.0f;
  const float goal = p * total[r];
  int count = 0;
  bool held = false;
  if (on && vals != nullptr) held_count(vals + static_cast<int64_t>(r) * vals_ld, kvals, top[r], 1.0f / t, goal,
                                       lane, count, held);
  if (lane == 0) {
    target[r] = goal;
    tau[r] = held ? vals[static_cast<int64_t>(r) * vals_ld + max(count, 1) - 1] : top[r];
    active[r] = on && !held ? 1 : 0;
  }
}

__global__ void __launch_bounds__(32) nucleus_select_kernel(int64_t *prefix, float *above, float *floor,
                                                            const float *hist, int size, int rows,
                                                            const float *target, const uint8_t *active,
                                                            const float *tau, const float *top, const float *temp,
                                                            const float *top_p, int shift, float margin) {
  const int r = blockIdx.x, lane = threadIdx.x;
  if (active[r]) {
    const float goal = target[r], base = above[r];
    float higher = 0.0f, next_above = base;
    int pick = 255;
    for (int b0 = kRadixBins - 32; b0 >= 0; b0 -= 32) {
      const int b = b0 + 31 - lane;
      float h = 0.0f;
      for (int k = 0; k < size; ++k) h += hist[(static_cast<int64_t>(k) * rows + r) * kRadixBins + b];
      float incl = h;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const float other = __shfl_up_sync(0xffffffffu, incl, o);
        if (lane >= o) incl += other;
      }
      const float excl = higher + incl - h;
      const unsigned ok = __ballot_sync(0xffffffffu, h > 0.0f && base + excl <= goal);
      if (ok) {
        const int sel = 31 - __clz(ok);
        pick = b0 + 31 - sel;
        next_above = base + __shfl_sync(0xffffffffu, excl, sel);
      }
      higher += __shfl_sync(0xffffffffu, incl, 31);
    }
    if (lane == 0) {
      prefix[r] = prefix[r] * kRadixBins + pick;
      above[r] = next_above;
    }
  }
  if (shift == 0 && lane == 0) {
    const float t = temp[r];
    const bool on = t > 0.0f && top_p[r] < 1.0f;
    const float v = active[r] ? nucleus_value(static_cast<uint32_t>(prefix[r])) : tau[r];
    floor[r] = on ? expf((v - top[r]) * (1.0f / t)) * (1.0f - margin) : 0.0f;
  }
}

}  // namespace
}  // namespace seventy

SEVENTY_API int seventy_vocab_radix_hist(float *hist, const float *x, int64_t ld, int rows, int n, const float *top,
                                         const float *inv, const int64_t *prefix, int shift, const uint8_t *active,
                                         cudaStream_t stream) {
  using namespace seventy;
  if (hist == nullptr || x == nullptr || top == nullptr || inv == nullptr || prefix == nullptr || active == nullptr ||
      rows < 0 || n < 0 || ld < n || shift < 0 || shift > 24 || shift % 8)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (rows == 0) return SEVENTY_OK;
  vocab_radix_hist_kernel<<<rows, kRadixBins, 0, stream>>>(hist, x, ld, n, top, inv, prefix, shift, active);
  return launch_status();
}

SEVENTY_API int seventy_nucleus_floor(float *floor, const float *x, int64_t ld, int rows, int n, const float *top,
                                      const float *temp, const float *top_p, const float *vals, int64_t vals_ld,
                                      int kvals, float margin, cudaStream_t stream) {
  using namespace seventy;
  if (floor == nullptr || x == nullptr || top == nullptr || temp == nullptr || top_p == nullptr || rows < 0 ||
      n < 1 || ld < n || (vals != nullptr && (kvals < 1 || vals_ld < kvals)))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (rows == 0) return SEVENTY_OK;
  nucleus_floor_kernel<<<rows, kRadixBins, 0, stream>>>(floor, x, ld, n, top, temp, top_p, vals, vals_ld,
                                                        vals != nullptr ? kvals : 0, margin);
  return launch_status();
}

SEVENTY_API int seventy_nucleus_held(float *target, float *tau, uint8_t *active, const float *total, const float *top,
                                     const float *temp, const float *top_p, const float *vals, int64_t vals_ld,
                                     int kvals, int rows, cudaStream_t stream) {
  using namespace seventy;
  if (target == nullptr || tau == nullptr || active == nullptr || total == nullptr || top == nullptr ||
      temp == nullptr || top_p == nullptr || rows < 0 || (vals != nullptr && (kvals < 1 || vals_ld < kvals)))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (rows == 0) return SEVENTY_OK;
  nucleus_held_kernel<<<rows, 32, 0, stream>>>(target, tau, active, total, top, temp, top_p, vals, vals_ld,
                                               vals != nullptr ? kvals : 0);
  return launch_status();
}

SEVENTY_API int seventy_nucleus_select(int64_t *prefix, float *above, float *floor, const float *hist, int size,
                                       int rows, const float *target, const uint8_t *active, const float *tau,
                                       const float *top, const float *temp, const float *top_p, int shift,
                                       float margin, cudaStream_t stream) {
  using namespace seventy;
  if (prefix == nullptr || above == nullptr || floor == nullptr || hist == nullptr || size < 1 || rows < 0 ||
      target == nullptr || active == nullptr || tau == nullptr || top == nullptr || temp == nullptr ||
      top_p == nullptr || shift < 0 || shift > 24 || shift % 8)
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (rows == 0) return SEVENTY_OK;
  nucleus_select_kernel<<<rows, 32, 0, stream>>>(prefix, above, floor, hist, size, rows, target, active, tau, top,
                                                 temp, top_p, shift, margin);
  return launch_status();
}
