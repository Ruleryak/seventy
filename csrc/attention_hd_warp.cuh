#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include <type_traits>

namespace seventy {

/* Keys per split of decode_i8w_hd (csrc/attention_hd_warp.cu): the combine kernel counts used splits with it. */
constexpr int kHdWarpSplitKeys = 256;

/* Most query rows per (sequence, KV head) that decode_i8w_hd takes. */
constexpr int kHdWarpMaxRows = 16;

/* verify_i8_hd takes steps with more query rows per (sequence, KV head) than this (fewer: decode_i8_hd_kernel). */
constexpr int kHdVerifyMinRows = 32;

/*
 * Decode attention over an INT8 cache with blocks of 2^block_shift tokens and heads of 128 values
 * (csrc/attention_hd_warp.cu), per (sequence, KV head) in groups of up to kHdWarpMaxRows query rows (a group takes
 * the keys of its last token), split_cap key splits per group (at most splits). Partial outputs go to the workspace
 * layout of seventy_decode_attention_hd: partial_o [tokens, hq, splits, 128], partial_ml [tokens, hq, splits, 2]
 * (splits from split_cap on stay unwritten). Sequences with long_from context keys or more (INT_MAX: none) are left
 * out (verify_i8_hd_launch computes them). combine_w_launch merges the splits.
 */
int decode_i8w_hd_launch(float *partial_o, float *partial_ml, const half *q, const int8_t *k_cache,
                         const int8_t *v_cache, const float *k_scale, const float *v_scale, const int *block_tables,
                         int table_width, const int *query_start, const int *context_lens, int num_seqs, int rows,
                         int block_shift, int hq, int hkv, int splits, int split_cap, int long_from, float scale,
                         cudaStream_t stream);

/*
 * The two options of verify_i8_hd_launch. Each is a type of its own, so that every call names both and neither takes
 * the other's value or a plain int: VerifyCanon, the row-invariant mode (value > 0: at most `value` key ranges per row from the row's own key count,
 * in the canon workspace layout; 0: the split layout of `splits`); VerifyShortBelow, the context length below which a
 * sequence is left out (no writes: per-token decode blocks compute it; 0: none).
 */
struct VerifyCanon {
  int value;
};
struct VerifyShortBelow {
  int value;
};
static_assert(!std::is_convertible<int, VerifyCanon>::value && !std::is_convertible<int, VerifyShortBelow>::value &&
                  !std::is_convertible<VerifyCanon, VerifyShortBelow>::value &&
                  !std::is_convertible<VerifyShortBelow, VerifyCanon>::value,
              "the options of verify_i8_hd_launch take no other value");

/*
 * Partial attention of steps with more than kHdVerifyMinRows query rows per (sequence, KV head) (speculative verify,
 * short chunks) over the same caches (csrc/attention_hd_verify.cu), in the same workspace layout; rows in groups of
 * 128. combine_w_launch merges it. canon, short_below: VerifyCanon, VerifyShortBelow.
 */
int verify_i8_hd_launch(float *partial_o, float *partial_ml, const half *q, const int8_t *k_cache,
                        const int8_t *v_cache, const float *k_scale, const float *v_scale, const int *block_tables,
                        int table_width, const int *query_start, const int *context_lens, int num_seqs, int rows,
                        int block_shift, int hq, int hkv, int splits, float scale, cudaStream_t stream,
                        VerifyCanon canon, VerifyShortBelow short_below);

/*
 * verify_i8_hd_launch's work without its row-invariant mode on the tile structure of csrc/attention_hd_prefill.cu
 * (csrc/attention_hd_tile.cu): the same inputs, workspace layout and short_below.
 */
int verify_tile_hd_launch(float *partial_o, float *partial_ml, const half *q, const int8_t *k_cache,
                          const int8_t *v_cache, const float *k_scale, const float *v_scale, const int *block_tables,
                          int table_width, const int *query_start, const int *context_lens, int num_seqs, int rows,
                          int block_shift, int hq, int hkv, int splits, float scale, cudaStream_t stream,
                          VerifyShortBelow short_below);

/*
 * The row-invariant mode of verify_i8_hd_launch (canon > 0) for steps with at most kHdWarpMaxRows query rows per
 * (sequence, KV head): the same bits per row, with the work of a row group spread over the 8 warps of a block.
 */
int canon_plain_i8_hd_launch(float *partial_o, float *partial_ml, const half *q, const int8_t *k_cache,
                             const int8_t *v_cache, const float *k_scale, const float *v_scale,
                             const int *block_tables, int table_width, const int *query_start,
                             const int *context_lens, int num_seqs, int block_shift, int hq, int hkv, float scale,
                             int canon, cudaStream_t stream);

/*
 * Merge of the splits of decode_i8w_hd_launch or verify_i8_hd_launch into out [tokens, hq * 128] FP16, times
 * sigmoid(gate) when gated (the gate of query head h of token t is qkv[t * ld + h * 256 + 128 ..]). query_start
 * nullptr: every row merges its `splits` entries; else the rows of a sequence with fewer than long_from context keys
 * merge their first split_cap entries (per-token decode blocks), the other rows all `splits`.
 */
int combine_w_launch(half *out, const float *partial_o, const float *partial_ml, const half *qkv, int ld, int tokens,
                     int hq, int splits, int gated, const int *query_start, const int *context_lens, int num_seqs,
                     int split_cap, int long_from, cudaStream_t stream);

}  // namespace seventy
