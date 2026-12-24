#pragma once

#include <cstdint>

/*
 * Keyed sampling numbers (seventy/engine/noise.py is the reference): the Gumbel number of (key, position, token) from
 * the 32-bit finalizer of MurmurHash3 (Austin Appleby, public domain). The uniform number is an odd multiple of 2^-24
 * (exact in FP32); the two logarithms run in FP64 and the result is rounded to FP32 once, as the reference does.
 */

namespace seventy {

constexpr uint32_t kKeyedSalt = 0x9E3779B9u;
constexpr float kGumbelMax = 16.7f;
constexpr int64_t kNoToken = int64_t(1) << 62;

__device__ __forceinline__ uint32_t keyed_mix(uint32_t h) {
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  h *= 0xC2B2AE35u;
  h ^= h >> 16;
  return h;
}

__device__ __forceinline__ float keyed_gumbel(int64_t key, int64_t position, int64_t token) {
  uint32_t h = keyed_mix(static_cast<uint32_t>(token) + kKeyedSalt);
  h = keyed_mix(h ^ static_cast<uint32_t>(position));
  h = keyed_mix(h ^ static_cast<uint32_t>(key));
  h = keyed_mix(h ^ static_cast<uint32_t>(static_cast<uint64_t>(key) >> 32));
  const float u = static_cast<float>((h >> 8) | 1u) * 5.9604644775390625e-08f;
  return static_cast<float>(-log(-log(static_cast<double>(u))));
}

/*
 * The better of two (score, token) pairs: the larger score, the smaller token of equal scores.
 */
__device__ __forceinline__ void keyed_better(float &best, int64_t &token, float other, int64_t other_token) {
  if (other > best || (other == best && other_token < token)) {
    best = other;
    token = other_token;
  }
}

__device__ __forceinline__ void keyed_warp_best(float &best, int64_t &token) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ob = __shfl_xor_sync(0xffffffffu, best, o);
    const int64_t ot = __shfl_xor_sync(0xffffffffu, token, o);
    keyed_better(best, token, ob, ot);
  }
}

}  // namespace seventy
