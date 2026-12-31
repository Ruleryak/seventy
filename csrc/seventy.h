#pragma once

#include <cuda_runtime_api.h>
#include <stdint.h>

#if defined(__cplusplus)
#define SEVENTY_EXTERN extern "C"
#else
#define SEVENTY_EXTERN
#endif
#define SEVENTY_API SEVENTY_EXTERN __attribute__((visibility("default")))

#define SEVENTY_ABI_VERSION 5

/*
 * Every function returns 0 on success. A value below 10000 is a cudaError_t from the launch. A value from
 * 10000 up is one of the codes below. seventy_error_string() gives the text for any code.
 */
enum seventy_status {
  SEVENTY_OK = 0,
  SEVENTY_ERR_INVALID_ARGUMENT = 10001,
  SEVENTY_ERR_MISALIGNED = 10002,
};

SEVENTY_API int seventy_abi_version(void);
SEVENTY_API const char *seventy_error_string(int code);

/*
 * RMS norm of each row of a contiguous FP16 matrix [rows, dim].
 * Without a residual: out = fp16(x * rsqrt(mean(x^2) + eps) * weight).
 * With a residual: s = fp16(x + residual) goes to residual_out, and out is the norm of s.
 * weight is FP32 [dim] (the 1 + w offset of zero-centered norms is already in it).
 * out may alias x, and residual_out may alias residual. dim must be even.
 */
SEVENTY_API int seventy_rms_norm(void *out, void *residual_out, const void *x, const void *residual,
                                 const float *weight, int64_t rows, int dim, float eps, cudaStream_t stream);

/*
 * The mixer of a loop adapter (csrc/norm.cu): stream_out = x * scale + gain * delta (FP32 math, rounded to FP16) and
 * out = its RMS norm with weight. FP16 x, out and stream_out [rows, dim]; FP32 scale, gain and weight [dim]; FP32
 * delta [rows, dim] with row stride delta_ld. stream_out may be x.
 */
SEVENTY_API int seventy_loop_mix_norm(void *out, void *stream_out, const void *x, const float *scale, const float *gain,
                                      const float *delta, int64_t delta_ld, const float *weight, int64_t rows, int dim,
                                      float eps, cudaStream_t stream);

/*
 * Dequantize an NVFP4 matrix [n, k] to FP16.
 * packed: uint8 [n, k / 2], two E2M1 values per byte, the even column in the low nibble.
 * scales: FP8 E4M3 bytes [n, k / 16], one scale for each group of 16 values along k.
 * value = e2m1 * (scale / global_scale). k must be a multiple of 16.
 */
SEVENTY_API int seventy_nvfp4_dequantize(void *out, const uint8_t *packed, const uint8_t *scales,
                                         float global_scale, int64_t n, int64_t k, cudaStream_t stream);

/*
 * Bytes of FP32 workspace that seventy_nvfp4_gemm needs for m rows, n_padded columns and `splits` k splits.
 */
SEVENTY_API int64_t seventy_nvfp4_gemm_workspace(int m, int n_padded, int splits);

/*
 * out[m, n] (FP16, row stride n) = alpha[n] * x[m, k] (FP16, row stride k) times the NVFP4 weight [n, k],
 * repacked by seventy.nvfp4.pack_for_gemm into wpk (16 bytes per lane, column and 32-wide k chunk) and wsc (the
 * E4M3 group scales, 4 per lane and 64-wide k block). alpha holds 2^7 / global_scale for each output column.
 * 1 <= m <= 64, n_padded is n rounded up to 32, k is a multiple of 64. splits >= 1 divides k between blocks;
 * with splits > 1 the workspace must hold seventy_nvfp4_gemm_workspace() bytes. warps (2, 4 or 8) is the number of
 * 32-column tiles per block.
 */
SEVENTY_API int seventy_nvfp4_gemm(void *out, const void *x, const void *wpk, const void *wsc, const float *alpha,
                                   int m, int n, int n_padded, int k, int splits, int warps, void *workspace,
                                   int64_t workspace_bytes, cudaStream_t stream);

/*
 * seventy_nvfp4_gemm in the row-invariant mode (at most 64 rows, no workspace): the same k ranges and order for every
 * batch, so a row gets the same bits in a call of any number of rows; share (1, 2 or 4) column tiles per block, the
 * same bits for each.
 */
SEVENTY_API int seventy_nvfp4_gemm_rows(void *out, const void *x, const void *wpk, const void *wsc, const float *alpha,
                                        int m, int n, int n_padded, int k, int share, cudaStream_t stream);

/*
 * The dense FP16 weight [n, k] of a weight repacked for seventy_nvfp4_gemm: e2m1 * e4m3 * alpha / 2^7, rounded once.
 */
SEVENTY_API int seventy_nvfp4_gemm_dequantize(void *out, const void *wpk, const void *wsc, const float *alpha, int n,
                                              int n_padded, int k, cudaStream_t stream);

/*
 * Gated DeltaNet for decode and verify steps, fused (see csrc/gdn.cu): convolution with the cached history, SiLU,
 * q/k L2 norms, gates, delta-rule update and output, gated RMS norm.
 * out: FP16 [T, hv * dv]. conv_state: FP16 [slots, conv_dim, taps - 1]. state: FP32 [slots, hv, dk, dv].
 * y: FP16 [T, ld], the in_proj output [q k v (conv_dim) | z (hv * dv) | b (hv) | a (hv)].
 * conv_w: FP32 [conv_dim, taps]. a_log, dt_bias: FP32 [hv]. norm_w: FP32 [dv].
 * query_start: int32 [num_seqs + 1], context_lens and state_slots: int32 [num_seqs], all on the device.
 * dk = dv = 128, 2 <= taps <= 4, hv a multiple of hk.
 * commit = 0 leaves the state and history unchanged (speculative verify). commit_lens (int32 [num_seqs], may be
 * null) limits each sequence to its first commit_lens[b] rows (the commit pass after acceptance; out may be null).
 * tiled > 0 (hv a multiple of it): value head h goes out at head position (h % tiled) * (hv / tiled) + h / tiled, the
 * input order of a GGUF output projection kept in its blocks; 0: in order. rows: the rows of y and out (T). split: the
 * value columns of a head in 1, 2 or 4 blocks (the same results; 0: chosen by the number of sequences and heads).
 */
SEVENTY_API int seventy_gdn_recurrent(void *out, void *conv_state, float *state, const void *y, int ld,
                                      const float *conv_w, const float *a_log, const float *dt_bias,
                                      const float *norm_w, const int *query_start, const int *context_lens,
                                      const int *state_slots, const int *commit_lens, int commit, int num_seqs,
                                      int hk, int hv, int dk, int dv, int taps, float eps, int sigmoid_gate,
                                      int tiled, int rows, int split, cudaStream_t stream);

/*
 * The commit pass of seventy_gdn_recurrent for `layers` layers in one launch. The arrays of layer l start at a fixed
 * stride (in elements) from those of layer 0: y at l * y_ls, conv_state at l * conv_ls, state at l * state_ls;
 * conv_w at l * conv_dim * taps, a_log and dt_bias at l * hv, norm_w at l * dv. The sequence arrays and commit_lens
 * are the same for all layers.
 */
SEVENTY_API int seventy_gdn_commit_layers(void *conv_state, float *state, const void *y, int ld, int64_t y_ls,
                                          int64_t conv_ls, int64_t state_ls, const float *conv_w, const float *a_log,
                                          const float *dt_bias, const float *norm_w, const int *query_start,
                                          const int *context_lens, const int *state_slots, const int *commit_lens,
                                          int num_seqs, int layers, int hk, int hv, int dk, int dv, int taps,
                                          float eps, int split, cudaStream_t stream);

/*
 * Attention prep for full-attention layers (head size 256), one launch per layer step: RMS norm of each query and
 * key head (weights with the 1 + w offset in them), multimodal rotary on the first rotary_dim values, queries to
 * q_out [T, hq, 256], keys and raw values to the paged caches [blocks, block_size, hkv, 256] at slots[t].
 * kv_type 0: FP16 caches. kv_type 1: int8 caches with FP32 scales [blocks, block_size, hkv] (k_scale, v_scale):
 * scale = max |x| / 127 over the head's 256 values, value = round(x / scale).
 * qkv: FP16 [T, ld] = [q_proj (per head: query 256 | gate 256) | k_proj | v_proj]. positions: int64 [3, T]
 * (row stride pos_stride). inv_freq: FP32 [rotary_dim / 2]. rope_scale multiplies cos and sin (YaRN's attention
 * factor; 1 otherwise). section1, section2: the height and width sections of the interleaved multimodal rotary.
 * A split KV cache (kv_split > 1): the rank keeps the keys and values of the slots s with s % kv_split == kv_part,
 * at row s / kv_split of caches [blocks, block_size / kv_split, hkv, 256] (the ranks that share a KV head each keep
 * one share of its tokens). kv_split 1: every slot, at row s.
 */
SEVENTY_API int seventy_attn_prep_split(void *q_out, void *k_cache, void *v_cache, float *k_scale, float *v_scale,
                                        int kv_type, const void *qkv, int ld, const float *q_norm,
                                        const float *k_norm, const int64_t *positions, int64_t pos_stride,
                                        const float *inv_freq, float rope_scale, int section1, int section2,
                                        int rotary_dim, const int *slots, int tokens, int hq, int hkv, int head_dim,
                                        float eps, int kv_split, int kv_part, cudaStream_t stream);

/*
 * seventy_attn_prep_split into INT8 caches with one scale per group of `group` values (32) of each head: BF16 scales
 * k_scale, v_scale [blocks, block_size / kv_split, hkv, 256 / group]; scale = max |x| / 127 over the group, rounded
 * to BF16 (to nearest even), value = round(x / scale) with the rounded scale, clamped to [-127, 127].
 */
SEVENTY_API int seventy_attn_prep_grouped(void *q_out, void *k_cache, void *v_cache, void *k_scale, void *v_scale,
                                          int group, const void *qkv, int ld, const float *q_norm,
                                          const float *k_norm, const int64_t *positions, int64_t pos_stride,
                                          const float *inv_freq, float rope_scale, int section1, int section2,
                                          int rotary_dim, const int *slots, int tokens, int hq, int hkv,
                                          int head_dim, float eps, int kv_split, int kv_part, cudaStream_t stream);

/*
 * The split attention parts of a KV head shared by kv_split ranks (each attends over its share of the tokens).
 * seventy_attention_partial: from the split workspace of seventy_qsa_attention, one part per (row, head) of the
 * rank's computed heads: part FP32 [tokens, hq, 260] = the output sums over the rank's tokens (256 values, relative
 * to the row maximum), the maximum and the sum of the exponentials, 2 unused values.
 * seventy_attention_merge: the output FP16 [tokens, own * 256] of the heads own0 .. own0 + own - 1 from the parts of
 * every rank of the group (parts FP32 [kv_split, tokens, hq, 260]), times sigmoid(gate) from qkv (rounding as
 * seventy_attention_combine).
 */
SEVENTY_API int seventy_attention_partial(float *part, const float *workspace, int tokens, int hq, int splits,
                                          cudaStream_t stream);
SEVENTY_API int seventy_attention_merge(void *out, const float *parts, int kv_split, const void *qkv, int ld,
                                        int tokens, int hq, int own0, int own, cudaStream_t stream);

SEVENTY_API int64_t seventy_decode_attention_workspace(int tokens, int hq, int splits);

/*
 * Causal attention for steps with few new tokens per sequence ((hq / hkv) * max_query_len <= 64), over the paged
 * caches (kv_type as in seventy_attn_prep_split), each sequence's cache split into `splits` equal ranges of blocks (so
 * the launch does not depend on context lengths and can be captured in a CUDA graph), then merged and
 * multiplied by sigmoid(gate) (the gate half of each query head in qkv). out: FP16 [T, hq * 256]. block_tables:
 * int32 [num_seqs, table_width].
 */
SEVENTY_API int seventy_decode_attention(void *out, const void *q, const void *k_cache, const void *v_cache,
                                         const float *k_scale, const float *v_scale, int kv_type, const void *qkv,
                                         int ld, const int *block_tables, int table_width,
                                         const int *query_start, const int *context_lens, int num_seqs, int tokens,
                                         int max_query_len, int block_size, int hq, int hkv, int head_dim, int splits,
                                         float scale, void *workspace, int64_t workspace_bytes, cudaStream_t stream);

/*
 * Gated DeltaNet prefill, sequential part (see csrc/gdn_chunk.cu): one block per (sequence, value head) walks the
 * sequence's chunks of 64 tokens with the FP32 state, from inputs prepared per chunk by seventy.ops.gdn_prefill.
 * out: FP16 [T, hv, 128]. state: FP32 [slots, hv, 128, 128]. w, u, gq: FP16 [hv, total_chunks, 64, 128];
 * p: FP16 [hv, total_chunks, 64, 64]; klt: FP16 [hv, total_chunks, 128, 64]; eg: FP32 [hv, total_chunks].
 * chunk_start: int32 [num_seqs], the index of each sequence's first chunk. Workspaces hs FP16
 * [hv, total_chunks, 128, 128] and vt FP16 [hv, total_chunks, 128, 64] (required): the state recurrence runs alone (4
 * blocks per value head) and the outputs of all chunks follow in parallel.
 */
SEVENTY_API int seventy_gdn_chunk_scan(void *out, float *state, const void *w, const void *u, const void *gq,
                                       const void *p, const void *klt, const float *eg, const int *chunk_start,
                                       const int *query_start, const int *context_lens, const int *state_slots,
                                       int num_seqs, int hv, int64_t total_chunks, void *hs, void *vt,
                                       cudaStream_t stream);

/*
 * Gated DeltaNet prefill, parallel part (see csrc/gdn_prepare.cu): the per-chunk inputs of seventy_gdn_chunk_scan
 * (outputs as listed there) from the convolution output qkv FP16 [T, ld] = [q (hk * 128) | k (hk * 128) |
 * v (hv * 128) | ...], g and beta FP32 [T, hv]. Chunk c covers rows chunk_row[c] .. + chunk_len[c] (1 to 64),
 * int32 [chunks] on the device. ld even, dk = dv = 128, hv a multiple of hk.
 */
SEVENTY_API int seventy_gdn_prepare(void *w, void *u, void *gq, void *p, void *klt, float *eg, const void *qkv,
                                    int ld, const float *g, const float *beta, const int *chunk_row,
                                    const int *chunk_len, int chunks, int hk, int hv, int dk, int dv,
                                    cudaStream_t stream);

/*
 * Gated DeltaNet prefill, element-wise parts (see csrc/gdn_glue.cu). seventy_gdn_conv: out FP16 [T, channels] =
 * silu(causal depthwise convolution of the first channels columns of y [T, ld] with conv_w FP32 [channels, taps]),
 * continuing each sequence from its history in conv_state FP16 [slots, channels, taps - 1] (none if its context
 * length is 0), which it then updates. seventy_gdn_gates: g and beta FP32 [T, hv] from the a and b columns of y
 * (offsets a_off, b_off). seventy_gated_rms_norm: out = rms_norm(x) * weight * silu(z) (sigmoid(z) with
 * sigmoid_gate) for x FP16 [T * hv, 128]
 * and z the columns z_off + h * 128 of y-like rows (row stride z_ld). Sequence arrays as in seventy_gdn_recurrent.
 */
SEVENTY_API int seventy_gdn_conv(void *out, void *conv_state, const void *y, int ld, const float *conv_w,
                                 const int *query_start, const int *context_lens, const int *state_slots,
                                 int num_seqs, int tokens, int channels, int taps, cudaStream_t stream);
SEVENTY_API int seventy_gdn_gates(float *g, float *beta, const void *y, int ld, int a_off, int b_off,
                                  const float *a_log, const float *dt_bias, int tokens, int hv, cudaStream_t stream);
SEVENTY_API int seventy_gated_rms_norm(void *out, const void *x, const void *z, int z_ld, int z_off,
                                       const float *weight, int tokens, int hv, int dv, float eps, int sigmoid_gate,
                                       cudaStream_t stream);

/*
 * Gated DeltaProduct (GDP, the linear attention of Mistral 5 Nano) for decode and verify steps, fused (see
 * csrc/gdp.cu; the definition is seventy/ops/gdp_reference.py): convolution with the cached history, SiLU, q/k L2
 * norms, gates, the nh delta-rule steps of each token, the output and the gated RMS norm rms_norm(o * silu(z)) * w.
 * y: FP16 [T, ld], the input projection output [q (H * 128) | k (H * nh * 128) | v (H * nh * 64) | z (H * 64) |
 * b (H * nh) | a (H)], k, v and b head-major (step j of head h at h * nh + j). out: FP16 [T, H * 64].
 * conv_state: FP16 [slots, conv, taps - 1] with conv = H * (128 + nh * 192), the channels in the column order of y.
 * state: FP32 [slots, H, 64, 128] (S [Dv, Dk] of each head), 16-byte aligned. conv_w: FP32 [conv, taps].
 * a_log, dt_bias: FP32 [H]. norm_w: FP32 [H * 64]. decay_min: the lower bound of the log decay (-inf for none).
 * dk = 128, dv = 64, 1 <= nh <= 3, 2 <= taps <= 4. The sequence arrays, commit and commit_lens are those of
 * seventy_gdn_recurrent: commit = 0 leaves the state and history unchanged (speculative verify); commit_lens (may be
 * null) limits each sequence to its first commit_lens[b] rows (the commit pass after acceptance; out may be null).
 * work (FP32, work_floats values, may be null): T * H * 68 values let each head split over 2 or 4 blocks (with the
 * counters: int32, num_seqs * H values, zero, left zero; may be null); T * H * 720 values (rows = T, the rows of y)
 * let many (sequence, head) pairs run as two kernels (the convolution, norms and gates, then the state steps).
 * splits: 0 = by the number of (sequence, head) pairs, 1, 2 or 4 blocks per head, -1 = the two kernels.
 */
SEVENTY_API int seventy_gdp_recurrent(void *out, void *conv_state, float *state, const void *y, int ld,
                                      const float *conv_w, const float *a_log, const float *dt_bias,
                                      const float *norm_w, const int *query_start, const int *context_lens,
                                      const int *state_slots, const int *commit_lens, int commit, int num_seqs,
                                      int heads, int dk, int dv, int nh, int taps, float eps, float decay_min,
                                      float *work, int64_t work_floats, int rows, int *counters, int splits,
                                      cudaStream_t stream);

/*
 * The commit pass of seventy_gdp_recurrent for `layers` layers in one launch. The arrays of layer l start at a fixed
 * stride (in elements) from those of layer 0: y at l * y_ls, conv_state at l * conv_ls, state at l * state_ls
 * (a multiple of 4); conv_w at l * conv * taps, a_log and dt_bias at l * H. counters: int32, layers * num_seqs * H
 * values (or null), as in seventy_gdp_recurrent.
 */
SEVENTY_API int seventy_gdp_commit_layers(void *conv_state, float *state, const void *y, int ld, int64_t y_ls,
                                          int64_t conv_ls, int64_t state_ls, const float *conv_w,
                                          const float *a_log, const float *dt_bias, const int *query_start,
                                          const int *context_lens, const int *state_slots, const int *commit_lens,
                                          int num_seqs, int layers, int heads, int dk, int dv, int nh, int taps,
                                          float decay_min, int *counters, int splits, cudaStream_t stream);

/*
 * GDP prefill, parallel part (see csrc/gdp_chunk.cu): per chunk of 16 tokens (48 steps) and head, from the q, k, v,
 * a and b columns of y (the convolution runs here, from the cached history at a sequence start; the history is not
 * updated): a1 FP16 [H, chunks, 64 * 128], u FP16 [H, chunks, 48, 64], pt FP16 [H, chunks, 16 * 48], a2 FP16
 * [H, chunks, 128 * 48] (a1, pt, a2 in the tiled layouts of csrc/gdp_chunk.cu, 16-byte aligned), eg FP32
 * [H, chunks]. chunk_meta: int32 [3, chunks] on the device: each chunk's first row, its length (1 to 16) and its
 * sequence. conv_w, conv_state and the sequence arrays as in seventy_gdp_recurrent. dk = 128, dv = 64, nh = 3,
 * 2 <= taps <= 4.
 */
SEVENTY_API int seventy_gdp_prepare(void *a1, void *u, void *pt, void *a2, float *eg, const void *y, int ld,
                                    const float *conv_w, const void *conv_state, const float *a_log,
                                    const float *dt_bias, float decay_min, const int *chunk_meta,
                                    const int *query_start, const int *context_lens, const int *state_slots,
                                    int chunks, int heads, int dk, int dv, int nh, int taps, cudaStream_t stream);

/*
 * GDP prefill, sequential part (see csrc/gdp_chunk.cu): the state recurrence over each sequence's chunks (4 blocks
 * per head) with the outputs o (before the gated norm) in out FP16 [T, H * 64]. state: FP32 [slots, H, 64, 128],
 * updated. chunk_start: int32 [num_seqs], the index of each sequence's first chunk; the inputs are those of
 * seventy_gdp_prepare.
 */
SEVENTY_API int seventy_gdp_chunk_scan(void *out, float *state, const void *a1, const void *u, const void *pt,
                                       const void *a2, const float *eg, const int *chunk_start,
                                       const int *query_start, const int *context_lens, const int *state_slots,
                                       int num_seqs, int heads, int64_t total_chunks, cudaStream_t stream);

/*
 * The end of a GDP prefill (see csrc/gdp_chunk.cu): out = rms_norm(out * silu(z)) * norm_w per token and head, in
 * place (z from y), and the new convolution history of every sequence (the last taps - 1 inputs).
 */
SEVENTY_API int seventy_gdp_finish(void *out, void *conv_state, const void *y, int ld, const float *norm_w, float eps,
                                   const int *query_start, const int *context_lens, const int *state_slots,
                                   int num_seqs, int tokens, int heads, int taps, cudaStream_t stream);

/*
 * Prefill attention (head size 256) over the paged caches (kv_type as in seventy_attn_prep_split), causal, with the
 * output gate (see csrc/flash_attention.cu). tiles: int32 [num_tiles, 2] = (sequence, first new token of a
 * 64-token query tile). out: FP16 [T, hq * 256].
 */
SEVENTY_API int seventy_flash_attention(void *out, const void *q, const void *k_cache, const void *v_cache,
                                        const float *k_scale, const float *v_scale, int kv_type, const void *qkv,
                                        int ld, const int *tiles, int num_tiles, const int *block_tables,
                                        int table_width, const int *query_start, const int *context_lens,
                                        int block_size, int hq, int hkv, int head_dim, float scale,
                                        cudaStream_t stream);

/*
 * Causal attention for speculative verify steps ((hq / hkv) * max_query_len <= 64) on tensor cores, with the same
 * arguments and result as seventy_decode_attention (see csrc/flash_attention.cu). Each sequence uses
 * min(splits, ceil(keys / min_split_keys)) of the `splits` blocks.
 */
SEVENTY_API int seventy_verify_attention(void *out, const void *q, const void *k_cache, const void *v_cache,
                                         const float *k_scale, const float *v_scale, int kv_type, const void *qkv,
                                         int ld, const int *block_tables, int table_width, const int *query_start,
                                         const int *context_lens, int num_seqs, int tokens, int max_query_len,
                                         int block_size, int hq, int hkv, int head_dim, int splits,
                                         int min_split_keys, float scale, void *workspace, int64_t workspace_bytes,
                                         cudaStream_t stream);

/*
 * Speculative verify attention over INT8 caches (csrc/flash_attention.cu): the sequences with at least split_context
 * cached keys run on the split-D kernel (3 warp pairs, tiles as for seventy_prefill_attention: one per sequence and
 * KV head, at most 48 rows; min_split_tiles and short_split_tiles as there), the others on the verify kernel
 * (min_split_keys as for seventy_verify_attention); both write parts for the same splits (at least 2), and one
 * combine merges them. All choices are taken on the GPU, so a fixed launch suits CUDA graphs. The workspace holds
 * tokens * hq * splits * 258 floats.
 */
SEVENTY_API int seventy_verify_attention_hybrid(void *out, const void *q, const void *k_cache, const void *v_cache,
                                                const float *k_scale, const float *v_scale, const void *qkv, int ld,
                                                const int *tiles, int num_tiles, const int *block_tables,
                                                int table_width, const int *query_start, const int *context_lens,
                                                int num_seqs, int tokens, int max_query_len, int block_size, int hq,
                                                int hkv, int splits, int min_split_tiles, int short_split_tiles,
                                                int min_split_keys, int split_context, float scale, void *workspace,
                                                int64_t workspace_bytes, cudaStream_t stream);

/*
 * The row-invariant decode and verify attention of seventy_verify_attention_canon for heads of 128 over INT8 caches
 * with blocks of a power of 2 tokens (at least 8), on verify_i8_hd's row-invariant mode (csrc/attention_hd_verify.cu),
 * times sigmoid(gate) when gated. The workspace holds tokens * hq * canon * 130 floats.
 */
SEVENTY_API int seventy_decode_attention_hd_canon(void *out, const void *q, const void *k_cache, const void *v_cache,
                                                  const float *k_scale, const float *v_scale, const void *qkv, int ld,
                                                  const int *block_tables, int table_width, const int *query_start,
                                                  const int *context_lens, int num_seqs, int tokens,
                                                  int max_query_len, int block_size, int hq, int hkv, int canon,
                                                  float scale, int gated, void *workspace, int64_t workspace_bytes,
                                                  cudaStream_t stream);

/*
 * Row-invariant decode and verify attention over INT8 caches (head size 256) on the verify kernel's row-invariant mode
 * (csrc/verify_int8.cu): each row's keys split into aligned ranges of its own (at most canon ranges per row), and a
 * combine merges the row's ranges in order, so a row gets the same bits in a step of any number of rows and sequences.
 * Sequence b (at most 48 rows per KV head) uses block-table row table_rows[b] (table_rows may be null: row b). The
 * workspace holds tokens * hq * canon * 258 floats.
 */
SEVENTY_API int seventy_verify_attention_canon(void *out, const void *q, const void *k_cache, const void *v_cache,
                                               const float *k_scale, const float *v_scale, const void *qkv, int ld,
                                               const int *block_tables, int table_width, const int *table_rows,
                                               const int *query_start, const int *context_lens, int num_seqs,
                                               int tokens, int max_query_len, int block_size, int hq, int hkv,
                                               int canon, float scale, void *workspace, int64_t workspace_bytes,
                                               cudaStream_t stream);

/*
 * Prefill attention over the INT8 caches on the verify kernel (csrc/verify_int8.cu): the new tokens of each
 * sequence are cut into groups of at most max_group_tokens (with (hq / hkv) * max_group_tokens <= 48), and every
 * group runs as a verify sequence of its own. Group g owns token rows [group_start[g], group_start[g + 1]), sees
 * group_context[g] cached keys before its first token, and reads block-table row group_rows[g]. Workspace and
 * result as in seventy_verify_attention (tokens = group_start[num_groups]).
 */
SEVENTY_API int seventy_grouped_attention(void *out, const void *q, const void *k_cache, const void *v_cache,
                                          const float *k_scale, const float *v_scale, const void *qkv, int ld,
                                          const int *block_tables, int table_width, const int *group_rows,
                                          const int *group_start, const int *group_context, int num_groups,
                                          int tokens, int max_group_tokens, int block_size, int hq, int hkv,
                                          int head_dim, int splits, int min_split_keys, float scale, void *workspace,
                                          int64_t workspace_bytes, cudaStream_t stream);

/*
 * Prefill attention over the INT8 caches (head_dim 256, power-of-two block_size) on the split-D kernel
 * (csrc/flash_attention.cu). tiles: int32 [num_tiles, 4], each {sequence, first token, first head h0, g << 8 | n}:
 * n tokens of the g heads h0 .. h0 + g - 1 (one KV head), n * g <= 64; together the tiles cover every new token of
 * every head once. tokens = query_start[num_seqs]. splits > 1 also divides the keys of every tile among up to
 * splits blocks, each with at least min_split_tiles tiles of 32 keys (short_split_tiles for tiles with at most 128
 * key tiles, if it is not 0; the count per tile is taken on the GPU from its context length, so a fixed grid suits
 * CUDA graphs); the workspace then holds tokens * hq * splits * 258 floats (null and 0 for splits = 1).
 * tile_rows: 64, or 48 when no tile has more than 48 rows (3 warp pairs instead of 4: the speculative verify steps,
 * 8 tokens x 6 heads per KV head).
 */
SEVENTY_API int seventy_prefill_attention(void *out, const void *q, const void *k_cache, const void *v_cache,
                                          const float *k_scale, const float *v_scale, const void *qkv, int ld,
                                          const int *tiles, int num_tiles, const int *block_tables, int table_width,
                                          const int *query_start, const int *context_lens, int tokens,
                                          int block_size, int hq, int hkv, int head_dim, int splits,
                                          int min_split_tiles, int short_split_tiles, int tile_rows, float scale,
                                          void *workspace, int64_t workspace_bytes, cudaStream_t stream);

/*
 * Inkling 2 attention (csrc/inkling.cu; head size 128, INT8 KV caches with one FP32 scale per token and KV head, or
 * FP16 KV caches: a call without the scales reads and writes FP16 caches).
 *
 * seventy_inkling_attn_prep: one launch per layer step. Queries q_out FP16 [T, hq, 128] = clip(q_raw * q_scale,
 * q_clip) * tau and relative states rel_out FP32 [T, hq, 16] = clip(r_raw * r_scale, r_clip) * tau, with
 * clip(x, c) = x * min(1, c / (|x| + 1e-6)) per head and tau = 1 + log_alpha * ln(max((p + 1) / log_floor, 1))
 * for the position p of the token (tau = 1 when log_floor is 0). q_raw, r_raw, k_in, v_in, k_taps and v_taps are FP16
 * rows with their row strides (q_ld even, q_raw 4-byte aligned). Keys and values: the short convolution of k_in and
 * v_in [T, hkv * 128] (k_conv, v_conv FP32 [hkv * 128, 4], column j for the input j steps back; with k_taps and
 * v_taps [T, hkv * 4] also the per-token taps of each KV head, and the divisor 3 instead of sqrt(5)), plus the input,
 * then the L2 clip of each key head (k_clip) and the RMS norm of each value head (v_eps), as INT8 with FP32 scales
 * at row kv_rows[t] of the caches [rows, hkv, 128] (scales [rows, hkv]; both scales null: FP16 caches); with kv_rows
 * null, at row
 * state_slots[b] * kv_ring + p % kv_ring of a ring (kv_ring > 0) or at row t (kv_ring 0, the chunk caches of a
 * prefill step). The convolution state k_state, v_state
 * FP16 [slots, hkv * 128, 3] (oldest first) of state_slots[b] gives the inputs before the sequence's first new token
 * (zero without context). per_sequence 1: one block per sequence walks its rows and, with commit, writes the new
 * state. per_sequence 0: one block per token, the state is not written (seventy_inkling_conv_commit writes it).
 *
 * seventy_inkling_attention: causal attention of q FP16 [T, hq, 128] (rows per sequence: (hq / hkv) times the new
 * tokens, at most 64) over the keys before and of the new tokens. Keys: the paged caches [blocks, block_size, hkv,
 * 128] with block_tables (row table_rows[b], or b when table_rows is null; block_size a power of two), or, with
 * block_tables null, a ring of ring_rows rows per state slot (row ring_slots[b] * ring_rows + p % ring_rows for
 * position p). With k_chunk, the positions from chunk_start[b] on are rows chunk_row[b] + p - chunk_start[b] of the
 * chunk caches [T, hkv, 128] (prefill of a windowed layer). k_scale and v_scale (and the chunk scales) null: FP16
 * caches and chunk caches. window > 0: the row at position p sees positions
 * p - window + 1 .. p. rel FP32 [T, hq, 16] and proj_t FP32 [extent, 16] (may be null): the score of distance
 * d < extent gets rel . proj_t[d]. sink FP16 (row stride sink_ld, column h; may be null): one more logit per row with
 * a zero value. gate FP16 (row stride gate_ld, columns h * 128 ..; may be null): out = fp16(o) * sigmoid(gate).
 * out FP16 [T, hq * 128]. Each sequence uses up to `splits` key splits of at least min_split_keys keys; splits > 1
 * needs seventy_inkling_attention_workspace(tokens, hq, splits) bytes of workspace. counters (int32, at least
 * num_seqs * hkv, zero, may be null): the last split of each sequence and KV head merges the splits and sets its
 * counter to zero again; without counters a second kernel merges them. splits is at most 128. heads_per_block: KV
 * heads per block, a divisor of hkv (0 or more than the kernel takes: the largest it takes; 8 up to 8 rows, else 2,
 * 1 above 32 rows). No host synchronization. canon > 0 (row-invariant mode; at most 32 rows per sequence and KV head,
 * heads_per_block 1, counters, not with chunk caches): each row's keys split into aligned ranges of its own (at most
 * canon ranges, see csrc/inkling.cu), so that a row gets the same bits in a step of any rows and sequences; splits
 * (at least 2 * (canon + 2), even) is then the number of partial outputs per row and query head that the workspace
 * holds.
 *
 * seventy_inkling_short_conv: out [T, channels] (FP32 with out_fp32, else FP16; row stride out_ld) =
 * (sum_j weight[c, j] x[t - j] + x[t]) / divisor (+ add, of the out type, may be null or alias out) for FP16 x (row
 * stride x_ld), FP32 weight [channels, 4] and the FP16 state [slots, channels, 3]; per_sequence and commit as in
 * seventy_inkling_attn_prep.
 *
 * seventy_inkling_conv_commit: for each entry {state, x, x row stride, channels} (int64 [num_entries, 4] on the
 * device) the state of each sequence after its first commit_lens[b] rows of x (all its rows when commit_lens is
 * null): the speculative verify commit, and the state update after a step with per_sequence 0.
 */
SEVENTY_API int seventy_inkling_attn_prep(
    void *q_out, float *rel_out, const void *q_raw, int q_ld, const void *r_raw, int r_ld, const void *k_in, int k_ld,
    const void *v_in, int v_ld, const void *k_taps, int k_taps_ld, const void *v_taps, int v_taps_ld,
    const float *q_scale, const float *r_scale, const float *k_conv, const float *v_conv, void *k_state,
    void *v_state, void *k_cache, void *v_cache, float *k_cache_scale, float *v_cache_scale, const int *kv_rows,
    int kv_ring, const int *query_start, const int *context_lens, const int *state_slots, int num_seqs, int tokens,
    int per_sequence, int commit, int hq, int hkv, float log_alpha, float log_floor, float q_clip, float r_clip,
    float k_clip, float v_eps, cudaStream_t stream);
SEVENTY_API int64_t seventy_inkling_attention_workspace(int tokens, int hq, int splits);
SEVENTY_API int seventy_inkling_attention(
    void *out, const void *q, const void *k_cache, const void *v_cache, const float *k_scale, const float *v_scale,
    const void *k_chunk, const void *v_chunk, const float *k_chunk_scale, const float *v_chunk_scale,
    const float *rel, const float *proj_t, int extent, const void *sink, int sink_ld, const void *gate, int gate_ld,
    const int *block_tables, int table_width, const int *table_rows, int block_size, const int *ring_slots,
    int ring_rows, const int *chunk_start, const int *chunk_row, const int *query_start, const int *context_lens,
    int num_seqs, int tokens, int max_query_len, int hq, int hkv, int window, float scale, int splits,
    int min_split_keys, int heads_per_block, int canon, int *counters, void *workspace, int64_t workspace_bytes,
    cudaStream_t stream);
SEVENTY_API int seventy_inkling_short_conv(void *out, int out_ld, int out_fp32, const void *add, int add_ld,
                                           const void *x, int x_ld, const float *weight, void *state,
                                           const int *query_start, const int *context_lens, const int *state_slots,
                                           int num_seqs, int tokens, int channels, int per_sequence, int commit,
                                           float divisor, cudaStream_t stream);
SEVENTY_API int seventy_inkling_conv_commit(const int64_t *entries, int num_entries, int max_channels,
                                            const int *query_start, const int *context_lens, const int *state_slots,
                                            const int *commit_lens, int num_seqs, cudaStream_t stream);

/*
 * Sampling penalties (repetition, frequency, presence; vLLM's definitions) on FP32 logits [rows, width] (row stride
 * ld) of a rank's vocabulary shard [vocab_lo, vocab_lo + width), in place (csrc/penalties.cu). counts int32 and
 * prompt uint8 [slots, counts_ld]: per state slot, the times each token of the shard is in the output and whether it
 * is in the prompt. slots int32 [rows / rows_per_seq]; tokens int64 [rows / rows_per_seq, rows_per_seq] (the verify
 * block: the newest token and the drafts) or null; presence, frequency, repetition FP32 [rows / rows_per_seq].
 * leaving int64 [rows / rows_per_seq, rows_per_seq] or null: per sequence with a penalty window, the tokens that
 * leave its window as the drafts join it (-1: none). force_off int32 [rows / rows_per_seq] or null: the row of each
 * verify block that takes close[b, 0] (forced tokens of the thinking budget; close int64 [rows / rows_per_seq,
 * close_ld], close_len int32 and think_end int64 [rows / rows_per_seq]). mask_row int32 [rows] or null: the row of
 * mask_bits (int32 [*, mask_ld], bit t % 32 of word t / 32 allows token t of the whole vocabulary) that each logits
 * row takes (-1: none; grammars of constrained decoding): the tokens that it refuses get -inf. bias_tok int64 and
 * bias_val FP32 [rows / rows_per_seq, bias_ld] (bias_ld <= 32) or null: logit bias slots of each sequence (-1: an
 * empty slot), added before the penalties on the rows without a forced token. ban int64 [rows / rows_per_seq, ban_ld]
 * and ban_rows int32 [rows / rows_per_seq] or null: min_tokens, the first ban_rows[b] rows of sequence b give -inf
 * to the tokens of ban[b] (-1: an empty slot) after the penalties, the masks and a forced token.
 */
SEVENTY_API int seventy_apply_penalties(float *logits, int64_t ld, int rows, int width, const int *counts,
                                        const uint8_t *prompt, int64_t counts_ld, const int *slots,
                                        const int64_t *tokens, int rows_per_seq, int64_t vocab_lo,
                                        const float *presence, const float *frequency, const float *repetition,
                                        const int64_t *leaving, const int *force_off, const int64_t *close,
                                        int close_ld, const int *close_len, const int64_t *think_end,
                                        const int *mask_bits, int64_t mask_ld, const int *mask_row,
                                        const int64_t *bias_tok, const float *bias_val, int bias_ld,
                                        const int64_t *ban, int ban_ld, const int *ban_rows, cudaStream_t stream);

/*
 * Grammar masks on whole FP32 logits rows [rows, width] (row stride ld), in place (csrc/penalties.cu): row r takes
 * the mask bits[mask_row[r], :] (int32 words of row stride bits_ld; bit t % 32 of word t / 32 allows token t) and its
 * refused tokens get -inf; mask_row -1: the row stays (constrained decoding outside the speculative graphs). bits and
 * mask_row may be in mapped host memory (page-locked; the kernel reads each word once).
 */
SEVENTY_API int seventy_apply_token_mask(float *logits, int64_t ld, int rows, int width, const int *bits,
                                         int64_t bits_ld, const int *mask_row, cudaStream_t stream);

/*
 * Wait on the stream until the host value *value (int64, mapped host memory) is at least *want (int64 on the device,
 * a graph input); *want <= 0: no wait (csrc/penalties.cu). One thread reads the value with system-scope acquire
 * loads, about every 0.3 us: what the host wrote before the value is then visible to the next kernels of the stream.
 * After timeout_ns it writes 1 to *abort (int32, mapped host memory) and the stream goes on; the host reads abort
 * after the step. The speculative graphs wait so for the grammar masks of their step, which the host computes while
 * the GPUs run the forward pass.
 */
SEVENTY_API int seventy_wait_host_value(const int64_t *value, int *abort, const int64_t *want, int64_t timeout_ns,
                                        cudaStream_t stream);

/*
 * The k <= 64 largest values of every row of x [rows, n] (FP32, row stride ld) and their ids, sorted by value
 * descending and then id ascending (csrc/topk.cu): values [rows, k], ids_out [rows, k] (int32). The id of element e
 * is ids[r * ids_ld + e] if ids is given (negative ids are skipped), else id_offset + e. Rows with fewer than k
 * elements are padded with -inf and id -1. Rows longer than 4096 need seventy_topk_workspace(rows, n, k) bytes of
 * workspace (else it may be null).
 */
SEVENTY_API int64_t seventy_topk_workspace(int rows, int n, int k);
SEVENTY_API int seventy_topk(float *values, int *ids_out, const float *x, int64_t ld, const int *ids, int64_t ids_ld,
                             int rows, int n, int k, int id_offset, void *workspace, int64_t workspace_bytes,
                             cudaStream_t stream);

/*
 * Sums for sampling from the whole vocabulary (csrc/vocab_sample.cu): sums FP32 [rows, chunks] (chunks = ceil(n /
 * chunk)) from FP32 logits x [rows, n] (row stride ld): per chunk, the sum of e = exp((x - top[r]) / temp[r]) over its
 * elements with e >= min_p[r]. top, temp, min_p FP32 [rows]; rows with temp <= 0 get zeros.
 */
SEVENTY_API int seventy_vocab_chunk_sums(float *sums, const float *x, int64_t ld, int rows, int n, int chunk,
                                         const float *top, const float *temp, const float *min_p,
                                         cudaStream_t stream);

/*
 * One radix pass of the top-p nucleus over the whole vocabulary (csrc/nucleus.cu): hist FP32 [rows, 256], for FP32
 * logits x [rows, n] (row stride ld), the sums of exp((x - top[r]) * inv[r]) by bits shift .. shift + 7 of the
 * order-preserving key of x, over the logits whose key bits above shift + 8 equal prefix[r] (int64 [rows]). shift is
 * 24, 16, 8 or 0; rows with active[r] == 0 (uint8 [rows]) get zeros.
 */
SEVENTY_API int seventy_vocab_radix_hist(float *hist, const float *x, int64_t ld, int rows, int n, const float *top,
                                         const float *inv, const int64_t *prefix, int shift, const uint8_t *active,
                                         cudaStream_t stream);

/*
 * The nucleus floor of seventy.engine.spec.nucleus_floor on one rank (csrc/nucleus.cu): floor FP32 [rows], for FP32
 * logits x [rows, n] (row stride ld) with top, temp, top_p FP32 [rows] and, optionally, the top kvals logits of each
 * row (vals, row stride vals_ld, descending): exp((tau - top) / temp) * (1 - margin) for the last logit tau of the
 * row's nucleus, 0 for rows with temp <= 0 or top_p >= 1.
 */
SEVENTY_API int seventy_nucleus_floor(float *floor, const float *x, int64_t ld, int rows, int n, const float *top,
                                      const float *temp, const float *top_p, const float *vals, int64_t vals_ld,
                                      int kvals, float margin, cudaStream_t stream);

/*
 * The nucleus floor on tensor-parallel ranks (csrc/nucleus.cu), around seventy_vocab_radix_hist and an all-gather of
 * its bins. seventy_nucleus_held: target = top_p * total (total: the weight of every token over all ranks), tau =
 * the last nucleus logit when the top kvals values (vals, descending, row stride vals_ld) hold the nucleus, and
 * active (uint8) = temp > 0, top_p < 1 and not held. seventy_nucleus_select: one radix pass's choice from hist FP32
 * [size, rows, 256] (every rank's bins): prefix (int64) and above (FP32) of the active rows move on; the pass of
 * shift 0 writes floor FP32 [rows] = exp((tau - top) / temp) * (1 - margin) (0 for rows with temp <= 0 or
 * top_p >= 1).
 */
SEVENTY_API int seventy_nucleus_held(float *target, float *tau, uint8_t *active, const float *total, const float *top,
                                     const float *temp, const float *top_p, const float *vals, int64_t vals_ld,
                                     int kvals, int rows, cudaStream_t stream);
SEVENTY_API int seventy_nucleus_select(int64_t *prefix, float *above, float *floor, const float *hist, int size,
                                       int rows, const float *target, const uint8_t *active, const float *tau,
                                       const float *top, const float *temp, const float *top_p, int shift,
                                       float margin, cudaStream_t stream);

/*
 * The steps of speculative acceptance over the whole vocabulary (csrc/vocab_sample.cu; reference: FullVocab and
 * full_vocab_accept in seventy/engine/spec.py). x: this rank's FP32 logits [rows * (k + 1), n] (row stride ld) of the
 * vocabulary from lo; sums [rows * (k + 1), chunks] from seventy_vocab_chunk_sums (chunk 1024); top, temp, min_p FP32
 * per logit row. vocab_row_stats: stats FP32 [rows * (k + 1), 2] = (sum of the chunk sums, kept weight of probe).
 * full_vocab_accept: from the stats summed over the ranks, n_out int64 [rows], totals FP32 [rows, 2] (this rank's
 * residual and plain sums), corr FP32 and corr_col int64 [rows, c]. full_vocab_pick: from every FP32 [size, rows, 2]
 * (the totals of every rank), pick int64 [rows] (this rank's token) and owner int64 [rows]. full_vocab_finish: for rows
 * with wide_temp > 0, writes the drafts, the token of the rank in owner (picks int64 [size, rows]) and the cut count
 * over n_io int64 [rows] and new_io int64 [rows, k + 1]. c <= 64; chunks <= 4096; size <= 8.
 */
SEVENTY_API int seventy_vocab_row_stats(float *stats, const float *sums, int chunks, const float *x, int64_t ld,
                                        int rows, int n, int64_t lo, const int64_t *probe, const float *top,
                                        const float *temp, const float *min_p, cudaStream_t stream);
SEVENTY_API int seventy_full_vocab_accept(int64_t *n_out, float *totals, float *corr, int64_t *corr_col,
                                          const float *stats, const float *sums, int chunks, const float *x,
                                          int64_t ld, int n, int64_t lo, const int64_t *drafts, int64_t drafts_ld,
                                          const float *q, const int64_t *cand, const float *u_accept,
                                          const float *top, const float *temp, const float *min_p, int rows, int k,
                                          int c, cudaStream_t stream);
SEVENTY_API int seventy_full_vocab_pick(int64_t *pick, int64_t *owner, const float *every, int size, int rank,
                                        const int64_t *n_in, const float *corr, const int64_t *corr_col,
                                        const float *sums, int chunks, const float *x, int64_t ld, int n, int64_t lo,
                                        const float *u_residual, const float *top, const float *temp,
                                        const float *min_p, int rows, int k, int c, cudaStream_t stream);
SEVENTY_API int seventy_full_vocab_finish(int64_t *n_io, int64_t *new_io, const int64_t *picks, const int64_t *owner,
                                          const int64_t *n_full, const int64_t *drafts, int64_t drafts_ld,
                                          const int64_t *stop, int stops, const int64_t *limit,
                                          const float *wide_temp, int rows, int k, cudaStream_t stream);

/*
 * Keyed sampling over this rank's vocabulary span (csrc/vocab_sample.cu; reference: keyed_vocab_best in
 * seventy/engine/spec.py). x: FP32 logits [rows, n] (row stride ld) of the vocabulary from lo; top, temp, min_p FP32
 * [rows] (the kept weights of FullVocab); keys int64 [rows, 3] = (keyed flag, key, position). For each keyed row with
 * temp > 0: best FP32 [rows] = the largest x / temp + Gumbel number (csrc/keyed.cuh) of the kept tokens and best_id
 * int64 [rows] its token (the smallest of equal values); other rows get (-inf, 2^62).
 */
SEVENTY_API int seventy_keyed_vocab_best(float *best, int64_t *best_id, const float *x, int64_t ld, int rows, int n,
                                         int64_t lo, const float *top, const float *temp, const float *min_p,
                                         const int64_t *keys, cudaStream_t stream);

/*
 * Speculative acceptance on the device (csrc/spec.cu): device_accept_top and cut_at_stops of seventy/engine/spec.py
 * in one kernel. pred int64 [rows, k + 1]; vals FP32 and idx int64 [rows, k + 1, top] (top = 64, descending);
 * drafts int64 [rows, k] (row stride drafts_ld); q FP32 and cand int64 [rows, k, c]; temp, top_p, min_p FP32 [rows];
 * top_k int64 [rows]; u_accept FP32 [rows, k]; u_residual FP32 [rows, k + 1]; stop int64 [rows, stops] (-1 pads);
 * limit int64 [rows]; keys int64 [rows, 3] = (keyed flag, key, position of the token of row 0) or null (no keyed
 * rows). Writes n_out int64 [rows] (accepted drafts after the cut) and new_out int64 [rows, k + 1]. k = 0 (a step
 * without drafts) samples each row's token; drafts, q, cand and u_accept may then be null.
 */
/*
 * Gumbel noise of a drafter's candidates after a speculative step (csrc/spec.cu; reference: draft_noise in
 * seventy/engine/noise.py): out FP32 and ids int64 [b, n, c]; keys int64 [b, 3]; accepted int64 [b]; u FP32 [b, *]
 * (row stride u_ld >= n * c).
 */
SEVENTY_API int seventy_draft_noise(float *out, const int64_t *ids, const int64_t *keys, const int64_t *accepted,
                                    const float *u, int64_t u_ld, int b, int n, int c, cudaStream_t stream);
SEVENTY_API int seventy_spec_accept(int64_t *n_out, int64_t *new_out, const int64_t *pred, const float *vals,
                                    const int64_t *idx, const int64_t *drafts, int64_t drafts_ld, const float *q,
                                    const int64_t *cand, const float *temp, const int64_t *top_k, const float *top_p,
                                    const float *min_p, const float *u_accept, const float *u_residual,
                                    const int64_t *keys, const int64_t *stop, int stops, const int64_t *limit,
                                    int rows, int k, int top, int c, cudaStream_t stream);

/*
 * The DFlash2 selector walk on the device (csrc/spec.cu): tokens int64 [rows, n] and probs FP32 [rows, n, k] from
 * anchors int64 [rows], candidate values FP32 [rows, n, k] and ids int64 [rows, n, k], the selector hidden states FP32
 * [rows, n, rank], the predecessor and successor codebooks FP16 [vocab, rank], temperatures FP32 [rows] (0 = greedy)
 * and optional Gumbel noise FP32 [rows, n, k]. k <= 32; rank a multiple of 32, at most 1024.
 */
SEVENTY_API int seventy_drafter_walk(int64_t *tokens, float *probs, const int64_t *anchors, const float *values,
                                     const int64_t *ids, const float *hid, const void *pred, const void *succ,
                                     const float *temps, const float *gumbel, int rows, int n, int k, int rank,
                                     cudaStream_t stream);

/*
 * The DSpark Markov walk on the device (csrc/dspark.cu): tokens int64 [rows, n] and probs FP32 [rows, n, k] from
 * anchors int64 [rows], the candidates' base logits FP32 [rows, n, k] and ids int64 [rows, n, k], the Markov tables
 * W1 and W2 FP16 [vocab, rank] (rank even, at most 256), temperatures FP32 [rows] (0: greedy) and optional Gumbel
 * noise FP32 [rows, n, k]. k <= 32. The workspace holds the edge scores: seventy_dspark_walk_workspace(rows, n) bytes.
 */
SEVENTY_API int64_t seventy_dspark_walk_workspace(int rows, int n);
SEVENTY_API int seventy_dspark_walk(int64_t *tokens, float *probs, const int64_t *anchors, const float *values,
                                    const int64_t *ids, const void *w1, const void *w2, const float *temps,
                                    const float *gumbel, void *workspace, int64_t workspace_bytes, int rows, int n,
                                    int k, int rank, cudaStream_t stream);

/*
 * Small-batch tensor-parallel all-reduce over peer GPU memory, fused with the residual add and RMS norm
 * (see csrc/allreduce.cu). seventy_ar_alloc allocates this rank's buffer for slots of slot_bytes bytes (a multiple
 * of 32), prepares it, and returns its 64-byte CUDA IPC handle;
 * seventy_ar_open maps a peer's handle; seventy_ar_context builds the per-rank context from all ranks' buffer pointers
 * (in rank order).
 * seventy_ar_norm: s = all-reduce of x [rows, dim] (FP16, FP32 sum rounded once). With weight: residual += s
 * (FP16), out = rms_norm(residual) * weight (residual may be null: out = rms_norm(s) * weight). Without weight:
 * out = s. rows * dim * 2 must fit in slot_bytes. Every rank must make the same calls in the same order.
 */
SEVENTY_API int seventy_ar_alloc(int world, int64_t slot_bytes, void **ptr, void *handle);
SEVENTY_API int seventy_ar_open(const void *handle, void **ptr);
SEVENTY_API int seventy_ar_context(int rank, int world, void *const *buffers, int64_t slot_bytes, void **ctx_out);
/*
 * Bounded waits of a context (csrc/allreduce.cu): every wait of its kernels gives up after timeout_ns (default 30 s)
 * or when another rank gave up. The first rank that gives up writes site << 8 | (rank + 1) into the first word of
 * host_page: 4096 bytes of page-aligned host memory that every rank maps (a shared file mapping), registered here.
 * host_page NULL keeps the current word and changes only the timeout. The settings live in device memory: they take
 * effect for every later launch and graph replay.
 */
SEVENTY_API int seventy_ar_guard(void *ctx, void *host_page, int64_t timeout_ns);
SEVENTY_API int seventy_ar_norm(void *ctx, void *out, void *residual, const void *x, const float *weight, int rows,
                                int dim, float eps, cudaStream_t stream);

/*
 * Two-shot all-reduce + residual add + RMS norm (csrc/allreduce.cu, ar_norm_push_all_kernel): rows <= 64 are split
 * into world contiguous shards; the home rank of each row reduces it and sends the sum to every rank, and every rank
 * adds its residual and norms (up to 8 rows every rank instead sums all ranks' rows itself, in the same order: one
 * NVLink write per call, bitwise the same output). out and residual are complete on every rank (gather_residual is
 * ignored). Without weight (may be null), out is the plain sum. Same context and limits as seventy_ar_norm.
 */
SEVENTY_API int seventy_ar_norm_2shot(void *ctx_ptr, void *out, void *residual, const void *x, const float *weight,
                                      int rows, int dim, float eps, int gather_residual, cudaStream_t stream);
SEVENTY_API int seventy_ar_sum_f32(void *ctx, float *out, const float *x, int rows, int dim, cudaStream_t stream);

/*
 * The split attention merge of the two ranks that share a KV head (see csrc/allreduce.cu): from this rank's
 * seventy_qsa_attention workspace over its share of the tokens (tokens rows, hq computed heads, splits), the output
 * FP16 [tokens, own * 256] of its heads own0 .. own0 + own - 1, times sigmoid(gate) from qkv. peer: the other rank,
 * whose own heads are peer_own0 .. peer_own0 + own - 1 of the same computed heads. Every rank of the pair calls it
 * with the same shapes.
 */
SEVENTY_API int seventy_ar_attn_merge(void *ctx, void *out, const float *workspace, const void *qkv, int ld,
                                      int tokens, int hq, int splits, int own0, int own, int peer, int peer_own0,
                                      cudaStream_t stream);

/*
 * FP16 weight GEMM for 1 to 64 rows (see csrc/dense_gemm.cu): out[m, n] = x[m, k] w[n, k]^T, FP32 accumulation,
 * FP32 output (out_fp32 = 1) or FP16. wpk: the weight repacked by seventy.ops.kernels.pack_dense.
 */
SEVENTY_API int64_t seventy_dense_gemm_workspace(int m, int n_padded, int splits);
SEVENTY_API int seventy_dense_gemm(void *out, int out_fp32, const void *x, const void *wpk, int m, int n, int n_padded,
                                   int k, int splits, int warps, void *workspace, int64_t workspace_bytes,
                                   const float *row_scale, int out_ld, cudaStream_t stream);

/*
 * The same GEMM on the warp-split kernel with up to three inputs (csrc/dense_gemm.cu): the 32-column tiles before
 * seg_end0 read x0, the tiles before seg_end1 read x1, the others x2 (each FP16 [m, k], 16-byte aligned). warps per
 * block: 2, 4 or 8; splits blocks per tile split k (with splits > 1: workspace of seventy_dense_gemm_wk_workspace
 * bytes and counters of n_padded / 32 int32 that are zero; each call leaves them at zero).
 */
SEVENTY_API int seventy_dense_gemm_wk_seg(void *out, int out_fp32, const void *x0, const void *x1, const void *x2,
                                          int seg_end0, int seg_end1, const void *wpk, int m, int n, int n_padded,
                                          int k, int splits, int warps, void *workspace, int64_t workspace_bytes,
                                          int *counters, const float *row_scale, int out_ld, cudaStream_t stream);

/*
 * Rows of an FP16 embedding table [rows, dim] for int64 token ids (csrc/embed_rows.cu): out[t] = table[ids[t] - v0]
 * for v0 <= ids[t] < v1, else that clamped row times 0 (signed zeros: the vocabulary-parallel gather before its
 * all-reduce). dim a multiple of 8, 16-byte aligned rows.
 */
/*
 * The device inputs of a step with `rows` consecutive rows per sequence from starts (csrc/step_rows.cu): kv slots
 * (int32 [b * rows], the scratch block past a table's width), positions (int64 [3, b * rows], plus delta), context
 * lengths and state slots (int32 [b]), logit rows (int64 [b * rows]) and query starts (int32 [b + 1]). tables: int32
 * [b, width].
 */
SEVENTY_API int seventy_step_rows(const int64_t *starts, const int64_t *delta, const int32_t *tables, int width,
                                  int block_size, int64_t scratch_block, const int64_t *slots, int b, int rows,
                                  int32_t *kv, int64_t *positions, int32_t *context_lens, int32_t *slots_out,
                                  int64_t *logit_rows, int32_t *query_start, cudaStream_t stream);

/*
 * out [m, n] (row stride ldo) = x FP16 [m, k] (row stride ldx) times w^T, w a row-major weight [n, k], with FP32 sums,
 * for 1 <= m <= 8 (csrc/dense_rows.cu): FP16 w and out, or with fp32 FP32 w and out. The order of each output's sums
 * follows k alone, so a row gets the same bits in a launch of any number of rows. k and ldx multiples of 8; x and w
 * 16-byte aligned.
 */
SEVENTY_API int seventy_dense_rows(void *out, int64_t ldo, const void *x, int64_t ldx, const void *w, int fp32, int m,
                                   int n, int k, cudaStream_t stream);

/*
 * The argmax of each row of FP16 x [rows, n] (row stride ld, 16-byte aligned rows, n % 8 == 0) in one launch
 * (csrc/argmax_rows.cu): out FP32 [rows, 2] = (the value in FP32, its id id_offset + column as int32 bits), in the
 * order of seventy_topk (value descending, then id ascending).
 */
SEVENTY_API int seventy_argmax_rows(float *out, const void *x, int64_t ld, int rows, int n, int id_offset,
                                    cudaStream_t stream);

/*
 * The top k of the vocabulary shards' candidates after their all-gather (csrc/top_merge.cu): parts FP32 [size, rows,
 * 2 k] (each rank's k values, then its k ids as int32 bits); values FP32 [rows, k], ids and argmax int64, in the
 * order of seventy_topk (value descending, then id ascending; negative ids skipped). size * k <= 256.
 */
SEVENTY_API int seventy_top_merge(int64_t *argmax, float *values, int64_t *ids, const float *parts, int size, int rows,
                                  int k, cudaStream_t stream);

SEVENTY_API int seventy_embed_rows(void *out, const int64_t *ids, const void *table, int64_t v0, int64_t v1, int tokens,
                                   int dim, cudaStream_t stream);

/*
 * The block Walsh-Hadamard transform of FP16 rows x [rows, width] (csrc/hadamard.cu), for GGUF weights that hold a
 * Hadamard rotation (prism.hadamard): on each run of block values v, out = H (s v) (after 0) or s (H v) (after 1), H
 * the normalized Sylvester-Walsh-Hadamard matrix of block values, s the FP16 signs [width] (null: all +1). block a
 * power of two from 256 to 8192, width a multiple of block; row strides x_ld and out_ld multiples of 8 (16-byte
 * aligned rows); out may be x.
 */
SEVENTY_API int seventy_hadamard_rows(void *out, int64_t out_ld, const void *x, int64_t x_ld, const void *signs,
                                      int64_t rows, int width, int block, int after, cudaStream_t stream);

/*
 * seventy_dense_gemm with rows of x that are x_ld values apart (x_ld >= k, a multiple of 8; rows 16-byte aligned):
 * for example a column slice of a wider activation, without a copy. The same bits as seventy_dense_gemm on the
 * contiguous rows.
 */
SEVENTY_API int seventy_dense_gemm_x(void *out, int out_fp32, const void *x, int x_ld, const void *wpk, int m, int n,
                                     int n_padded, int k, int splits, int warps, void *workspace,
                                     int64_t workspace_bytes, const float *row_scale, int out_ld,
                                     cudaStream_t stream);

/*
 * Up to four warp-split FP16 products of the same m rows in one launch (csrc/dense_gemm.cu): parts holds 12 int64 per
 * product (out, x, wpk, row_scale, workspace, counters, out_fp32, n, n_padded, k, splits, ld), the arguments of
 * seventy_dense_gemm_wk. Each product gives the same bits as its own seventy_dense_gemm_wk call with the same warps
 * and splits.
 */
SEVENTY_API int seventy_dense_gemm_wk_group(int count, const int64_t *parts, int m, int warps, cudaStream_t stream);

/*
 * seventy_fp8_block_gemm with staged 0 and an FP16 output that adds addend (FP16 [m, n]): out =
 * fp16(fp16(product) + addend), the same bits as the product in FP16 followed by the FP16 sum of the two tensors
 * (csrc/fp8_block.cu).
 */
SEVENTY_API int seventy_fp8_block_gemm_add(void *out, const void *addend, const void *x, const void *wpk,
                                           const void *wex, const float *col_scale, int m, int n, int n_padded, int k,
                                           int splits, int warps, int staged, void *workspace,
                                           int64_t workspace_bytes, int *counters, const float *row_scale, int act,
                                           float clamp, int fmt, cudaStream_t stream);

/*
 * Up to four FP8 block products (seventy_fp8_block_gemm with staged 0) of the same m rows (1 to 32), block format
 * fmt and warps in one launch (csrc/fp8_block.cu): parts holds 13 int64 per product (out, x, wpk, wex, col_scale,
 * row_scale, workspace, counters, out_fp32, n, n_padded, k, splits), acts and clamps one value per product. Each
 * product gives the same bits as its own call.
 */
SEVENTY_API int seventy_fp8_block_gemm_group(int count, const int64_t *parts, const int *acts, const float *clamps,
                                             int m, int warps, int fmt, cudaStream_t stream);

/*
 * The same GEMM with FP8 E4M3 weights (csrc/dense_gemm.cu, dense_gemm_fp8_kernel): wpk packed one byte per value
 * as [n_padded / 32, k / 64, 32 lanes, 64 bytes] (seventy.ops.kernels.DenseWeightFP8); col_scale FP32 [n_padded],
 * the per-column scale times 2^8. Same splits, warps, workspace and row_scale as seventy_dense_gemm.
 */
SEVENTY_API int seventy_dense_gemm_fp8(void *out, int out_fp32, const void *x, const void *wpk, const float *col_scale,
                                       int m, int n, int n_padded, int k, int splits, int warps, void *workspace,
                                       int64_t workspace_bytes, const float *row_scale, cudaStream_t stream);

/*
 * The FP8 GEMM on dense_gemm_fp8_wk_kernel (csrc/dense_gemm.cu): warps per block (2, 4 or 8) split each block's k
 * range, and splits blocks per 32-column tile split k. With splits > 1, workspace holds
 * seventy_dense_gemm_fp8_wk_workspace bytes and counters at least n_padded / 32 int32 that are zero before the first
 * call; each call leaves them at zero. Calls that share counters must not run at the same time.
 */
SEVENTY_API int64_t seventy_dense_gemm_fp8_wk_workspace(int m, int n_padded, int splits);
SEVENTY_API int seventy_dense_gemm_fp8_wk(void *out, int out_fp32, const void *x, const void *wpk,
                                          const float *col_scale, int m, int n, int n_padded, int k, int splits,
                                          int warps, void *workspace, int64_t workspace_bytes, int *counters,
                                          const float *row_scale, cudaStream_t stream);

/* DFlash2 drafter kernels (see csrc/drafter.cu; head size 128). */
SEVENTY_API int seventy_drafter_norm(void *out, float *residual_out, const void *x, int x_fp32,
                                     const float *residual_in, const float *weight, int rows, int dim, float eps,
                                     cudaStream_t stream);
SEVENTY_API int seventy_drafter_conv(void *out, int out_fp32, const void *x, int x_fp32, const float *base,
                                     const float *delta, int64_t delta_row_stride, int rows, int groups,
                                     int group_size, int block, cudaStream_t stream);
SEVENTY_API int seventy_drafter_qk(void *q_out, void *k_ring, void *v_ring, const float *q, int64_t q_row_stride,
                                   const float *kv, int64_t kv_row_stride, const float *q_norm, const float *k_norm,
                                   const int64_t *positions, const int64_t *slots, const float *inv_freq, int rows,
                                   int heads, int kv_heads, int head_dim, int ring, float eps, cudaStream_t stream);
SEVENTY_API int seventy_drafter_attention_groups(int heads, int kv_heads, int block);
SEVENTY_API int seventy_drafter_attention_splits(int seqs, int kv_heads, int block, int window);
SEVENTY_API int64_t seventy_drafter_attention_workspace(int seqs, int kv_heads, int splits);
SEVENTY_API int seventy_drafter_attention_step(void *out, const void *q, const void *k_ring, const void *v_ring,
                                               const int64_t *slots, const int64_t *starts, int seqs, int heads,
                                               int kv_heads, int head_dim, int block, int window, int ring,
                                               float scale, int row_step, void *workspace, int64_t workspace_bytes,
                                               cudaStream_t stream);
SEVENTY_API int seventy_silu_mul_scale(void *out, float *scale, const float *gate_up, int rows, int inter,
                                       cudaStream_t stream);

/* silu(gate) * up for FP16 gate_up [rows, 2 * inter] (csrc/activation.cu). */
SEVENTY_API int seventy_silu_mul(void *out, const void *gate_up, int64_t rows, int inter, cudaStream_t stream);

/*
 * y[t, cols[i] + c] += sum_j u[t, r0s[i] + j] b[i][j, c] for the parts i < parts (up to 8) of one projection's low-rank
 * terms (csrc/activation.cu): FP16 y and u with row strides y_ld and u_ld, b[i] FP16 [rs[i], ns[i]], up to 64 rows,
 * rs[i] a multiple of 16 up to 256, ns[i] and cols[i] even. The host arrays are read at the call.
 */
SEVENTY_API int seventy_lora_add(void *y, int64_t y_ld, const void *u, int64_t u_ld, const void *const *b,
                                 const int *cols, const int *ns, const int *r0s, const int *rs, int parts, int rows,
                                 cudaStream_t stream);

/*
 * seventy_lora_add with each b[i] in lane order (kernels.LoraParts): KS = seventy_lora_slices(rs, parts) (16, 4 or 1)
 * slices of L = rs[i] / KS ranks; b[i] uint4 [groups][L / 4][32], groups of 32 / KS column pairs (the last one padded
 * with zeros), lane l = KS c + s of group g holding ranks s L + 4 q .. + 3 of column pair (32 / KS) g + c at
 * (g L / 4 + q) 32 + l, each rank a pair of FP16 values. u 16-byte aligned, u_ld and r0s[i] multiples of 8. The same
 * sums as seventy_lora_add, bit for bit.
 */
SEVENTY_API int seventy_lora_slices(const int *rs, int parts);
SEVENTY_API int seventy_lora_add_lanes(void *y, int64_t y_ld, const void *u, int64_t u_ld, const void *const *b,
                                       const int *cols, const int *ns, const int *r0s, const int *rs, int parts,
                                       int rows, cudaStream_t stream);

/*
 * A part of the multi-adapter LoRA products (csrc/lora.cu), in device memory, 40 bytes: a FP16 [rank, k] (k: the
 * launch's input width; for gather: the vocabulary; 8-byte aligned), b FP16 [n, ld] with ld = rank rounded up to a
 * multiple of 4 (the extra ranks zero), rank 1 to 256, scale; the shrink writes u columns u_col .., the expand adds
 * scale times the sums into y columns y_col .. y_col + n - 1 (y_col and n even).
 * Tables of a launch: parts[index * parts_stride + p] for p < heads[index * heads_stride].x, heads int2 {parts, rank
 * groups (the sum of ceil(rank / 8) over the parts, at most 256)}; the step table steps (int4 per entry, 16-byte
 * aligned, at most 64: table index, first, end, unused) gives each mix its rows first .. end - 1 of the row lists src
 * (rows of x) and dst (rows of u and y). blocks: the one-dimensional grid is the blocks that fit on the device at once,
 * at most blocks when blocks > 0 (an upper bound of the step's items); each block takes every grid-th item.
 */
typedef struct SeventyLoraPart {
  const void *a;
  const void *b;
  float scale;
  int32_t rank;
  int32_t u_col;
  int32_t y_col;
  int32_t n;
  int32_t reserved;
} SeventyLoraPart;

/*
 * u[dst[t], u_col + j] = sum_k x[src[t], k] a[j, k] in FP32 for the parts of each step entry (csrc/lora.cu): x FP16
 * [.., x_ld] (x_ld and k multiples of 4), FP32 u [.., u_ld]. Sums over k in chunks of 1024 values, added in chunk
 * order: bit-identical for each row whatever the other rows, the grid and the form. ws: NULL (one block per unit), or
 * FP32 [ceil(k / 1024)][ws_rows][u_ld] for the split form (a block per unit and chunk; at most 64 rows per entry) with
 * tickets: int32 [64][8][256], zero before the first launch (the last block of each unit adds the chunk sums and sets
 * its ticket back to 0). The parts of an entry must not share u columns.
 */
SEVENTY_API int seventy_lora_shrink(const void *parts, int64_t parts_stride, const void *heads, int64_t heads_stride,
                                    const void *steps, int n_steps, const int *src, const int *dst, const void *x,
                                    int64_t x_ld, int k, void *u, int64_t u_ld, void *ws, int64_t ws_rows,
                                    int *tickets, int blocks, cudaStream_t stream);

/*
 * y[dst[t], y_col + c] += w * sum_p scale_p sum_j u[dst[t], u_col_p + j] b_p[c, j] for the parts of each step entry
 * (csrc/lora.cu): tensor cores with u split into two FP16 halves per row (FP32-level accuracy), FP32 sums, one rounding
 * into FP16 y or one add into FP32 y (y_fp32 1); y row stride y_ld even; w is row_weight[dst row], or 1 when
 * row_weight is NULL. cols: the width of y that parts reach (items: units x column tiles of 128); unit_rows: the rows
 * of a unit, 8 (less shared memory: more blocks at once, for steps of few rows) or 32 (B read once per 32 rows). Every
 * grid and both unit sizes give the same bits.
 */
SEVENTY_API int seventy_lora_expand(const void *parts, int64_t parts_stride, const void *heads, int64_t heads_stride,
                                    const void *steps, int n_steps, const int *dst, const void *u, int64_t u_ld,
                                    void *y, int64_t y_ld, int y_fp32, const float *row_weight, int cols,
                                    int unit_rows, int blocks, cudaStream_t stream);

/*
 * u[dst[t], u_col + j] = a[j, tokens[src[t]]] for the parts of each step entry of an embedding adapter (a FP16 [rank,
 * vocab]; csrc/lora.cu); a token outside 0 .. vocab - 1 gives 0.
 */
SEVENTY_API int seventy_lora_gather(const void *parts, int64_t parts_stride, const void *heads, int64_t heads_stride,
                                    const void *steps, int n_steps, const int *tokens, const int *src, const int *dst,
                                    int vocab, void *u, int64_t u_ld, int blocks, cudaStream_t stream);

/*
 * The terms of adapters on routed experts (csrc/lora.cu), on the step table of the step's token rows (rows: the token
 * row of each position). Entry s, position i and pick j < top_k give the pair p = t top_k + j of token t, its expert
 * ids[p] (pairs whose expert is outside [e0, e1) are skipped) and its output row prow[p] (p when prow is NULL; prow -1
 * skips the pair). The parts of an expert site hold every local expert: expert e uses a + (e - e0) rank k and
 * b + (e - e0) n ld. seventy_lora_moe_shrink: u[out row, u_col + j] = sum_k x[row, k] a_e[j, k] (FP32; row = t, or
 * the output row when x_pairs), the chunks of 1024 in the order of seventy_lora_shrink. seventy_lora_moe_expand: for
 * the parts of the pair's mix that hold column c, in table order, d = fma(scale, dot, d) from 0 with dot = fma(u_j,
 * b_e[c, j], dot) over j < rank in order (FP32); FP16 y: y = round(y + d); FP32 y: y + pair_weight[p] d (1 when
 * pair_weight is NULL). cols: the width of y.
 */
SEVENTY_API int seventy_lora_moe_shrink(const void *parts, int64_t parts_stride, const void *heads,
                                        int64_t heads_stride, const void *steps, int n_steps, const int *rows,
                                        const int *ids, int top_k, int e0, int e1, const int *prow, const void *x,
                                        int64_t x_ld, int x_pairs, int k, void *u, int64_t u_ld, int blocks,
                                        cudaStream_t stream);
SEVENTY_API int seventy_lora_moe_expand(const void *parts, int64_t parts_stride, const void *heads,
                                        int64_t heads_stride, const void *steps, int n_steps, const int *rows,
                                        const int *ids, int top_k, int e0, int e1, const int *prow, const void *u,
                                        int64_t u_ld, void *y, int64_t y_ld, int y_fp32, const float *pair_weight,
                                        int cols, int blocks, cudaStream_t stream);

/*
 * The LoRA shrink in an NVFP4 GEMM's own launch (seventy_nvfp4_gemm_lora; csrc/lora.cuh, csrc/nvfp4_gemm.cu), for steps
 * of up to 64 rows: the first shrink_blocks blocks (front blocks) run the split shrink of seventy_lora_shrink (the same
 * tables: parts, heads, steps, src, dst; x FP16 [.., x_ld] the LoRA input of k values, u, ws [ceil(k / 1024)][ws_rows]
 * [u_ld] with ws_rows at least m, tickets) and write the same u; the other blocks compute the product of
 * seventy_nvfp4_gemm (share 0) or seventy_nvfp4_gemm_rows (share 1, 2 or 4) with the same bits. seventy_lora_expand
 * after the launch adds the terms. Any shrink_blocks gives the same bits.
 */
typedef struct SeventyLoraGemm {
  const void *parts;
  int64_t parts_stride;
  const void *heads;
  int64_t heads_stride;
  const void *steps;
  const int *src;
  const int *dst;
  const void *x;
  int64_t x_ld;
  void *u;
  int64_t u_ld;
  void *ws;
  int64_t ws_rows;
  int *tickets;
  int32_t n_steps;
  int32_t k;
  int32_t shrink_blocks;
  int32_t reserved;
} SeventyLoraGemm;

SEVENTY_API int seventy_nvfp4_gemm_lora(void *out, const void *x, const void *wpk, const void *wsc, const float *alpha,
                                        int m, int n, int n_padded, int k, int share, const SeventyLoraGemm *lora,
                                        cudaStream_t stream);

/*
 * Routed experts in GGUF block formats (csrc/gguf.cu; type: the GGML type id: Q4_0 2, Q4_1 3, Q5_0 6, Q5_1 7,
 * Q8_0 8, Q2_K 10, Q3_K 11, Q4_K 12, Q5_K 13, Q6_K 14, IQ2_XXS 16, IQ2_XS 17, IQ3_XXS 18, IQ1_S 19, IQ4_NL 20,
 * IQ3_S 21, IQ2_S 22, IQ4_XS 23, IQ1_M 29, MXFP4 39, NVFP4 40, Q2_0 42).
 * seventy_gguf_row_bytes: bytes of a row of k values (-1: not whole blocks or an unknown type).
 * seventy_gguf_moe: for every pair of the plan (seventy_moe_plan, slots of up to 8 pairs): x[pair / row_div] (FP16
 * [*, k]) times its expert's weight rows (n rows of k values; expert e at wptrs[e], else wbase + e * w_stride):
 * FP16 out (row stride out_ld) or, with pair_weight, FP32 [pairs, n] times pair_weight[pair]; compact as in
 * seventy_moe_mma.
 * seventy_gguf_dequant: nrows rows of k values to FP16 [nrows, k].
 */
SEVENTY_API int64_t seventy_gguf_row_bytes(int type, int k);
SEVENTY_API int seventy_gguf_moe(void *out, int out_ld, const void *x, int row_div, int k, int n, int type,
                                 const void *wptrs, const void *wbase, int64_t w_stride, const int32_t *order,
                                 const int32_t *slot_expert, const int32_t *slot_start, const int32_t *slot_count,
                                 const int32_t *num_slots, int max_slots, const float *pair_weight, int compact,
                                 cudaStream_t stream);
SEVENTY_API int seventy_gguf_dequant(void *out, const void *rows, int64_t nrows, int k, int type,
                                     cudaStream_t stream);

/*
 * GGUF weights on the 4-way int8 dot product (csrc/gguf_mmvq.cu, llama.cpp's method; the types above but NVFP4).
 * seventy_gguf_q8_1: FP16 x [rows, k] (row stride x_ld) to Q8_1 blocks out [rows, k / 32] (36 bytes each).
 * seventy_gguf_mmvq: without a plan (order NULL): out FP16 [cols, n] (row stride out_ld) = the Q8_1 rows xq[0 ..
 * cols - 1] (cols 1 to 8) times the n weight rows at wbase; with a plan (seventy_moe_plan, slots of up to 8 pairs):
 * as seventy_gguf_moe, with the Q8_1 rows of x.
 */
SEVENTY_API int seventy_gguf_q8_1(void *out, const void *x, int64_t rows, int64_t x_ld, int k, cudaStream_t stream);
SEVENTY_API int seventy_gguf_mmvq(void *out, int out_ld, const void *xq, int row_div, int k, int n, int cols, int type,
                                  const void *wptrs, const void *wbase, int64_t w_stride, const int32_t *order,
                                  const int32_t *slot_expert, const int32_t *slot_start, const int32_t *slot_count,
                                  const int32_t *num_slots, int max_slots, const float *pair_weight, int compact,
                                  cudaStream_t stream);

/*
 * seventy_gguf_mmvq_rows: seventy_gguf_mmvq with whole warps per weight row (short rows keep every lane busy).
 * seventy_gguf_gate_up: the gate and up products of a plan's experts (gate rows at gptrs[e] or gbase + e * w_stride,
 * up rows likewise, both of type and k), SwiGLU and its Q8_1 blocks hq [pairs, inter / 32] (row = the pair) in one
 * launch, from the Q8_1 rows xq[pair / row_div].
 */
SEVENTY_API int seventy_gguf_mmvq_rows(void *out, int out_ld, const void *xq, int row_div, int k, int n, int cols,
                                       int type, const void *wptrs, const void *wbase, int64_t w_stride,
                                       const int32_t *order, const int32_t *slot_expert, const int32_t *slot_start,
                                       const int32_t *slot_count, const int32_t *num_slots, int max_slots,
                                       const float *pair_weight, int compact, cudaStream_t stream);
SEVENTY_API int seventy_gguf_gate_up(void *hq, const void *xq, int row_div, int k, int inter, int type,
                                     const void *gptrs, const void *gbase, const void *uptrs, const void *ubase,
                                     int64_t w_stride, const int32_t *order, const int32_t *slot_expert,
                                     const int32_t *slot_start, const int32_t *slot_count, const int32_t *num_slots,
                                     int max_slots, cudaStream_t stream);

/*
 * seventy_gguf_gate_up with the LoRA terms of the gate and up products (add: FP32 [pairs, 2 inter], gate columns
 * then up columns; a term that is not zero goes into the FP16 product with one rounding before SwiGLU) and the FP16
 * SwiGLU rows before their Q8_1 rounding (act: FP16 [pairs, inter], or null), for the terms of the down product.
 */
SEVENTY_API int seventy_gguf_gate_up_lora(void *hq, const void *xq, int row_div, int k, int inter, int type,
                                          const void *gptrs, const void *gbase, const void *uptrs, const void *ubase,
                                          int64_t w_stride, const int32_t *order, const int32_t *slot_expert,
                                          const int32_t *slot_start, const int32_t *slot_count,
                                          const int32_t *num_slots, int max_slots, const float *add, void *act,
                                          cudaStream_t stream);

/*
 * Exact GGUF products at memory speed (csrc/gguf_gemv.cu): the arguments of seventy_gguf_mmvq with FP16 activations x
 * [*, k] instead of Q8_1 blocks (FP32 sums of the decoded weights). seventy_gguf_gemv_type: 1 when the kernel takes
 * the type and k. compact >> 16 (with a plan of slots of up to 8 pairs): an int8 config, the products of the layouts
 * Q5_0, Q8_0P, Q4_KT, Q5_KT, Q6_KT and the i-quant tiles on int8 dot products with each run of 32 activations rounded
 * to Q8_1 (bit 1: the 8-row tile kernel, else one weight row per lane; bits 2 .. 3: log2 of its tiles or warps per
 * row group; bit 4: two units in flight); other layouts, and k or staged rows that do not fit, take the exact
 * products.
 */
SEVENTY_API int seventy_gguf_gemv_type(int type, int k);
SEVENTY_API int seventy_gguf_gemv(void *out, int out_ld, const void *x, int row_div, int k, int n, int cols, int type,
                                  const void *wptrs, const void *wbase, int64_t w_stride, const int32_t *order,
                                  const int32_t *slot_expert, const int32_t *slot_start, const int32_t *slot_count,
                                  const int32_t *num_slots, int max_slots, const float *pair_weight, int compact,
                                  cudaStream_t stream);

/*
 * seventy_gguf_gather: rows of a GGUF table (the PLE n-gram table): out FP16 [tokens, (h1 - h0) * dim] = the rows
 * ids[t][h] - row_base (ids int64 [tokens, ids_ld]) for heads h0 .. h1 - 1 of rows (dim values each, type), which
 * may be in mapped host memory.
 */
SEVENTY_API int seventy_gguf_gather(void *out, const int64_t *ids, int ids_ld, int h0, int h1, int tokens,
                                    const void *rows, int64_t row_base, int dim, int type, cudaStream_t stream);

/*
 * PLE n-gram tables that stay in their files (csrc/ple_stage.cu): a stager reads the step's rows into a pinned
 * staging buffer from a host function on the stream (mode 1: from the file mappings, mode 2: pread, no page cache),
 * so that the gather kernels read the staging buffer. Capturable in CUDA graphs. seventy_ple_stager_error: 1 and the
 * reason (at most len bytes with the zero) when a row was outside the table or a read failed since the last call;
 * seventy_ple_stager_exit_on_failure: end the process with code 70 at a failure instead.
 */
SEVENTY_API void *seventy_ple_stager_new(int mode, int nseg, const int64_t *first, const int64_t *rows,
                                         const uint64_t *maps, const int64_t *offsets, const char *paths,
                                         int64_t row_bytes);
SEVENTY_API int seventy_ple_stage(void *stager, const int64_t *ids, int64_t *ids_host, int ids_ld, int h0, int h1,
                                  int tokens, void *staging, int copy_ids, cudaStream_t stream);
SEVENTY_API int seventy_ple_stager_error(void *stager, char *reason, int len);
SEVENTY_API void seventy_ple_stager_exit_on_failure(void *stager, int on);
SEVENTY_API void seventy_ple_stager_free(void *stager);

/*
 * Expert disk tier (csrc/expert_disk.cu): offloaded experts that are not in host memory are read from the model files
 * into a pinned staging bank (the host banks of the expert products) by a host function on the stream, through a
 * host cache per layer. Capturable in CUDA graphs. Order: new, file (each model file), layer (each layer; put fills
 * its host cache), staging (the bank, at least each layer's offloaded experts per array), then fill or stage.
 * desc: per array (4) 16 int64: kind, bytes per expert, rows, row bytes, block bytes, planes, 4 (lo, hi) plane
 * ranges, file index, file offset of expert 0. ahead_*: the predicted experts of another layer (ahead_layer >= 0),
 * read into its host cache in the same parallel batch. stats: hits, misses, bytes read, read ns, filled steps,
 * experts read ahead, of them used.
 */
SEVENTY_API int seventy_expert_disk_transform(const int64_t *desc, const void *src, void *dst);
SEVENTY_API void *seventy_expert_disk_new(int threads, int direct, int exit_on_failure);
SEVENTY_API int seventy_expert_disk_file(void *tier, const char *path);
SEVENTY_API int seventy_expert_disk_staging(void *tier, const uint64_t *staging, const int64_t *staging_bytes);
SEVENTY_API int seventy_expert_disk_layer(void *tier, int experts, const int32_t *host_index, const int64_t *desc,
                                          int slots);
SEVENTY_API int seventy_expert_disk_put(void *tier, int layer, int expert, const uint64_t *src);
SEVENTY_API int seventy_expert_disk_fill(void *tier, int layer, const int32_t *ids, int pairs, int e0,
                                         const int32_t *slot_of, int ahead_layer, const int32_t *ahead_ids,
                                         int ahead_pairs, const int32_t *ahead_slot_of);
SEVENTY_API int seventy_expert_disk_stage(void *tier, int layer, const int32_t *ids, int32_t *ids_host, int pairs,
                                          int e0, const int32_t *slot_of, int32_t *slot_host, int ahead_layer,
                                          const int32_t *ahead_ids, int32_t *ahead_host, int ahead_pairs,
                                          const int32_t *ahead_slot_of, int32_t *ahead_slot_host,
                                          cudaStream_t stream);
SEVENTY_API int seventy_expert_disk_failed(void *tier, char *reason, int size);
SEVENTY_API void seventy_expert_disk_stats(void *tier, int64_t *out);
SEVENTY_API int seventy_expert_disk_cached(void *tier, int layer, int32_t *out);
SEVENTY_API void seventy_expert_disk_free(void *tier);

/*
 * Sigmoid-routed and latent mixture-of-experts layers (csrc/latent_moe.cu; Mistral 5 Nano, and the router of other
 * sigmoid-routed models).
 *
 * seventy_moe_route_sigmoid: for tokens rows of router logits (FP32, row stride ld): s = sigmoid(logit); the k
 * largest keys s + bias (bias_on_logits: logit + bias; bias may be NULL) in descending order, ties to the lower id,
 * into ids int32 [tokens, k]; weights FP32 [tokens, k] = s / (sum of the k s + eps) * scale (renorm), else s * scale.
 * k up to 32, experts up to 1024.
 *
 * seventy_relu2_clamp: out = relu(clamp * tanh(x / clamp))^2 for n FP16 values (n a multiple of 8; clamp <= 0: no
 * tanh), FP32 math, one rounding.
 *
 * seventy_moe_latent_norm: per token, the FP32 sum v of the y rows (FP32 [pairs or plan rows, dim]) of its picks of
 * the local experts [e0, e1) in pick order (y row rows[pair], or pair when rows is NULL); with y NULL, v = sums[t]
 * (FP32 [tokens, dim]). weight NULL: sums = v. Else out FP16 [tokens, dim] = v / sqrt(mean(v^2) + eps) * weight
 * (FP32 [dim]). dim up to 1024, k up to 32.
 */
SEVENTY_API int seventy_moe_route_sigmoid(const float *logits, int64_t ld, int tokens, int experts, int k,
                                          const float *bias, int bias_on_logits, int renorm, float eps, float scale,
                                          int32_t *ids, float *weights, cudaStream_t stream);
SEVENTY_API int seventy_relu2_clamp(void *out, const void *x, int64_t n, float clamp, cudaStream_t stream);

/*
 * seventy_moe_route_sigmoid_plan (csrc/moe.cu): seventy_moe_route_sigmoid and seventy_moe_plan (with the expert cache
 * when cache is given) in one launch of tokens blocks, with the same ids, weights and plan. counter: one zeroed int32
 * per call site (left at zero). tokens * k up to 4096, per up to 8.
 */
SEVENTY_API int seventy_moe_route_sigmoid_plan(const float *logits, int64_t ld, int tokens, int experts, int k,
                                               const float *bias, int bias_on_logits, int renorm, float eps,
                                               float scale, int32_t *ids, float *weights, int *counter, int e0,
                                               int e1, int per, int max_slots, int32_t *order, int32_t *slot_expert,
                                               int32_t *slot_start, int32_t *slot_count, int32_t *num_slots,
                                               const void *cache, int pool, cudaStream_t stream);
SEVENTY_API int seventy_moe_latent_norm(void *out, float *sums, const float *y, const int32_t *ids,
                                        const int32_t *rows, int tokens, int k, int e0, int e1, int dim,
                                        const float *weight, float eps, cudaStream_t stream);

/*
 * seventy_moe_mma_act: seventy_moe_mma (csrc/nvfp4_gemm.cu), then for act 1 the clamped squared ReLU of each output,
 * relu(clamp * tanh(v / clamp))^2 (clamp <= 0: relu(v)^2), before the pair weight and the rounding. act 3: act 1 with
 * the LoRA terms of each output in pair_weight (FP32 [rows of out, n], the plan's rows as out; a term that is not zero
 * is added to the product before the activation), FP16 out without pair weights. Slots of up to
 * 16 rows take the warp-split kernel (moe_mma_wk_kernel) from wk_steps 64-k steps (0: never); seventy_moe_mma uses 8.
 * scale_group 32: the scales hold one E4M3 byte per 32 values (MXFP4 experts), [tiles, k / 64, 32 lanes, 2 bytes] per
 * expert, s_stride still in 32-bit words; 16: the NVFP4 layout of seventy.nvfp4.pack_for_gemm.
 */
SEVENTY_API int seventy_moe_mma_act(void *out, const void *x, int row_div, const void *wpk, const void *wsc,
                                    const float *alpha, const void *wpk_ptrs, const void *wsc_ptrs, int64_t w_stride,
                                    int64_t s_stride, int n, int n_padded, int k, const int32_t *order,
                                    const int32_t *slot_expert, const int32_t *slot_start, const int32_t *slot_count,
                                    const int32_t *num_slots, int max_slots, int rows, int warps,
                                    const float *pair_weight, int compact, int act, float clamp, int wk_steps,
                                    int scale_group, cudaStream_t stream);

/*
 * seventy_moe_mma_situ: seventy_moe_mma (csrc/nvfp4_gemm.cu, the warp-split kernel; slots of 8 or 16 rows from
 * wk_steps 64-k steps) of experts whose gate and up rows alternate (row 2 i the gate row and row 2 i + 1 the up row
 * of output i), with the SiTU-GLU activation of each pair in the epilogue: out FP16 [pairs, n / 2] = gate_cap
 * tanh(g / gate_cap) sigmoid(g) up_cap tanh(u / up_cap), from the FP32 products (Inkling 2 experts).
 * seventy_moe_mma_situ_lora with add (FP32 [rows of out, n], the gate terms of output i at i, its up terms at
 * n / 2 + i): a term that is not zero is added to its FP32 product before the activation (null: seventy_moe_mma_situ).
 */
SEVENTY_API int seventy_moe_mma_situ_lora(void *out, const void *x, int row_div, const void *wpk, const void *wsc,
                                          const float *alpha, const void *wpk_ptrs, const void *wsc_ptrs,
                                          int64_t w_stride, int64_t s_stride, int n, int n_padded, int k,
                                          const int32_t *order, const int32_t *slot_expert,
                                          const int32_t *slot_start, const int32_t *slot_count,
                                          const int32_t *num_slots, int max_slots, int rows, int compact,
                                          float gate_cap, float up_cap, int wk_steps, int scale_group,
                                          const float *add, cudaStream_t stream);
SEVENTY_API int seventy_moe_mma_situ(void *out, const void *x, int row_div, const void *wpk, const void *wsc,
                                     const float *alpha, const void *wpk_ptrs, const void *wsc_ptrs,
                                     int64_t w_stride, int64_t s_stride, int n, int n_padded, int k,
                                     const int32_t *order, const int32_t *slot_expert, const int32_t *slot_start,
                                     const int32_t *slot_count, const int32_t *num_slots, int max_slots, int rows,
                                     int compact, float gate_cap, float up_cap, int wk_steps, int scale_group,
                                     cudaStream_t stream);

/*
 * FP8 E4M3 weights with a power-of-two scale per block of 32 input columns (csrc/fp8_block.cu), 1 to 64 rows:
 * out[m, n] = act(col_scale[n] * row_scale[m] * sum_k x[m, k] * e4m3[n, k] * 2^-8 * 2^(wex byte - 15)). wpk:
 * [n_padded / 32, k / 64, 32 lanes, 64 bytes] (seventy.ops.latent_moe.Fp8BlockWeight), wex: [n_padded / 32, k / 64,
 * 32 lanes, 2 bytes]. act 0: none; act 1: relu(clamp * tanh(v / clamp))^2. splits > 1: workspace of
 * seventy_fp8_block_gemm_workspace bytes and counters (n_padded / 32 int32, zero; left at zero). staged 1: blocks of
 * warps warps share the staged activations (17 to 64 rows), else each warp stages its own (k split over warps).
 * seventy_fp8_block_dequantize: out FP16 [n, k] = e4m3 * 2^-8 * 2^(wex byte - 15) (without col_scale).
 * fmt 1: int8 values and two FP16 block scales per lane and 64-k step in wex ([n_padded / 32, k / 64, 32, 2 halves]):
 * the weight is int8 * scale * col_scale (Q8_0 blocks).
 */
SEVENTY_API int64_t seventy_fp8_block_gemm_workspace(int m, int n_padded, int splits);
SEVENTY_API int seventy_fp8_block_gemm(void *out, int out_fp32, const void *x, const void *wpk, const void *wex,
                                       const float *col_scale, int m, int n, int n_padded, int k, int splits,
                                       int warps, int staged, void *workspace, int64_t workspace_bytes,
                                       int *counters, const float *row_scale, int act, float clamp, int fmt,
                                       cudaStream_t stream);
SEVENTY_API int seventy_fp8_block_dequantize(void *out, const void *wpk, const void *wex, int n, int n_padded, int k,
                                             int fmt, cudaStream_t stream);

/*
 * The residual streams of Mistral 5 Nano (csrc/nano_streams.cu): streams FP32 [rows, count, hidden] (count <= 4,
 * hidden <= 4096).
 * With update (FP16, row stride update_ld; NULL: none): streams[t, s] = retention[s] * streams[t, s] + write[s] *
 * update[t]. Then out1 FP16 [rows, hidden] = rms_norm(sum_s read1[s] * streams[t, s]) * norm1, and the same for
 * read2, norm2, out2 when read2 is not NULL. workspace (seventy_nano_streams_workspace bytes, zero before the first
 * call, left at zero; NULL: none): few rows split each row over several thread blocks.
 */
SEVENTY_API int seventy_nano_streams(float *streams, int rows, int count, int hidden, const void *update,
                                     int64_t update_ld, const float *retention, const float *write,
                                     const float *read1, const float *norm1, void *out1, const float *read2,
                                     const float *norm2, void *out2, float eps, void *workspace,
                                     cudaStream_t stream);
SEVENTY_API int64_t seventy_nano_streams_workspace(void);

/*
 * DSA, the sparse attention of Mistral 5 Nano (csrc/dsa.cu). Indexer key cache: E4M3 bytes idx_k (128 per slot; in
 * a cache block of block_size tokens, piece c of 16 bytes of token j at byte 16 (block_size c + j)) and one FP32
 * power-of-two scale idx_s [slots] per token. block_size: a power of 2.
 * seventy_dsa_index_prep: the indexer queries q_out FP16 [tokens, 4, 128] (E4M3 values), the head weights w_out FP32
 * [tokens, 4] (times the query scale and weight_scale), and the keys (LayerNorm k_norm_w, k_norm_b, eps) into the
 * cache at slots (negative: no write), from q_raw [tokens, 512], k_raw [tokens, 128] and w_raw [tokens, 4] (row
 * strides q_ld, k_ld, w_ld; FP16 if raw_half, else FP32).
 * seventy_dsa_kv_prep: the queries q_out FP16 [tokens, hq, 256] (a copy of q), and k and v (FP16, row stride ld)
 * into the paged cache at slots (INT8 with FP32 scales per token if kv_int8, else FP16).
 * seventy_dsa_select: the positions sel [rows, width] (ascending, -1: none) that the rows row0 .. row0 + rows - 1
 * of the step attend to: every visible position while there are at most top, else the top best by the indexer
 * score. scores FP32 [rows, ld] (ld >= the longest visible length); hist int32 [rows, 2048] and counts int32
 * [rows, 4], zero before the first call (each call leaves them zero); cand: cap (order key, position) pairs of
 * uint32 per row; bits and ties: uint32 [rows, bits_ld] (bits_ld * 32 >= ld); ties zero before the first call (each
 * call leaves it zero), bits needs no initial value.
 * max_rows_per_seq: the most rows of one sequence in the call (at most 512 groups of 8 rows); block_size: a power
 * of 2. score_blocks: score blocks per SM (0: as many as fit); collect_blocks: collect blocks per row.
 * seventy_dsa_combine: the output FP16 [rows, hq * 256] from the split workspace of seventy_qsa_attention, without
 * a gate.
 * seventy_dsa_attention: the output FP16 [rows, hq * 256] (hq <= 16) of the queries q FP16 [rows, hq, 256] over
 * their selected positions sel [rows, width] in the INT8 cache [blocks, block_size, 1, 256] with FP32 scales per
 * token (block_size a power of 2). A row's selection splits into `splits` parts of tiles_per_split * 64 entries;
 * with more than one, workspace holds rows * hq * splits * 258 floats.
 */
SEVENTY_API int seventy_dsa_index_prep(void *q_out, float *w_out, void *idx_k, float *idx_s, const void *q_raw,
                                       int64_t q_ld, const void *k_raw, int64_t k_ld, const void *w_raw, int64_t w_ld,
                                       int raw_half, const float *k_norm_w, const float *k_norm_b, const int *slots,
                                       int block_size, int tokens, float eps, float weight_scale,
                                       cudaStream_t stream);
SEVENTY_API int seventy_dsa_kv_prep(void *q_out, void *k_cache, void *v_cache, float *k_scale, float *v_scale,
                                    int kv_int8, const void *q, const void *k, const void *v, int64_t ld,
                                    const int *slots, int tokens, int hq, cudaStream_t stream);
SEVENTY_API int seventy_dsa_select(int *sel, int width, float *scores, int64_t ld, int *hist, int *counts, void *cand,
                                   int cap, uint32_t *bits, uint32_t *ties, int64_t bits_ld, const void *q,
                                   const float *w, const void *idx_k, const float *idx_s, const int *block_tables,
                                   int table_width, const int *query_start, const int *context_lens, int num_seqs,
                                   int max_rows_per_seq, int row0, int rows, int top, int block_size,
                                   int score_blocks, int collect_blocks, cudaStream_t stream);
SEVENTY_API int seventy_dsa_combine(void *out, const float *workspace, int rows, int hq, int splits,
                                    cudaStream_t stream);
SEVENTY_API int seventy_dsa_attention(void *out, float *workspace, const void *q, const void *k_cache,
                                      const void *v_cache, const float *k_scale, const float *v_scale, const int *sel,
                                      int width, const int *block_tables, int table_width, const int *query_start,
                                      int num_seqs, int row0, int rows, int block_size, int hq, int splits,
                                      int tiles_per_split, float scale, cudaStream_t stream);

/*
 * Attention for heads of 128 values (csrc/attention_hd.cu): the projection row is [per query head: query | gate]
 * [keys][values], or [queries][keys][values] with gated 0 (no gate); RoPE on the first rotary_dim values of queries and keys (rotate-half pairs, the temporal row of
 * positions int64 [3, tokens]); no query or key norm. seventy_attn_prep_hd writes the rotated queries to q_out
 * [tokens, hq, head_dim] and the keys and values to the caches at slots. seventy_decode_attention_hd takes steps of
 * up to 4096 query rows (group x new tokens) per sequence and KV head, the arguments and workspace of
 * seventy_decode_attention. On INT8 caches with blocks of a power of 2 tokens (8 or more), steps with more than 16
 * rows per KV head and verify_from > 0: sequences with fewer context keys than verify_from (INT_MAX: all) run on
 * per-token decode blocks with split_cap splits (at most splits), the others on the verify kernel with splits splits;
 * verify_from 0: all on the verify kernel. Other steps ignore split_cap and verify_from.
 * seventy_prefill_attention_hd takes the arguments of seventy_flash_attention.
 */
SEVENTY_API int seventy_attn_prep_hd(void *q_out, void *k_cache, void *v_cache, float *k_scale, float *v_scale,
                                     int kv_type, const void *qkv, int ld, const int64_t *positions,
                                     const float *inv_freq, float rope_scale, int rotary_dim, const int *slots,
                                     int tokens, int hq, int hkv, int head_dim, int gated, cudaStream_t stream);
SEVENTY_API int64_t seventy_decode_attention_hd_workspace(int tokens, int hq, int head_dim, int splits);
SEVENTY_API int seventy_decode_attention_hd(void *out, const void *q, const void *k_cache, const void *v_cache,
                                            const float *k_scale, const float *v_scale, int kv_type, const void *qkv,
                                            int ld, const int *block_tables, int table_width,
                                            const int *query_start, const int *context_lens, int num_seqs,
                                            int tokens, int max_query_len, int block_size, int hq, int hkv,
                                            int head_dim, int splits, int split_cap, int verify_from, float scale,
                                            int gated, void *workspace, int64_t workspace_bytes, cudaStream_t stream);
SEVENTY_API int seventy_prefill_attention_hd(void *out, const void *q, const void *k_cache, const void *v_cache,
                                             const float *k_scale, const float *v_scale, int kv_type, const void *qkv,
                                             int ld, const int *tiles, int num_tiles, const int *block_tables,
                                             int table_width, const int *query_start, const int *context_lens,
                                             int block_size, int hq, int hkv, int head_dim, float scale, int gated,
                                             cudaStream_t stream);

/*
 * Inkling 2 model kernels (csrc/inkling_model.cu; seventy/ops/inkling_model.py).
 *
 * seventy_inkling_mix: the block attention residual of tokens rows. The states are the normed block states (FP32
 * [num_blocks, tokens, dim], block stride block_ld; at most 7) and the RMS norm (mix_eps) of cur (FP32 [tokens, dim]).
 * For each query q of query (FP32 [num_queries, dim]): the softmax over the states of their dot products with the
 * query divided by sqrt(dim) mixes the states. mixed (may be null): FP32, row stride mixed_ld, query q at
 * q * mixed_q_ld. normed (may be null): FP16 rms(mix, norm_eps) * weight[q] (weight row stride weight_ld; 0 for one
 * weight), row stride normed_ld, query q at q * normed_q_ld. cur_normed (may be null): the normed cur, FP32
 * [tokens, dim].
 *
 * seventy_inkling_rms: RMS norms of FP32 rows x [tokens, dim] (row stride x_ld): out32 (FP32, may be null)
 * x * rsqrt(mean(x^2) + eps32) times w32 (may be null), out16 (FP16, may be null) the same with eps16 and w16. A row
 * gets the same bits in a launch of any number of rows.
 *
 * seventy_inkling_situ: FP16 [rows, inter] = gate_cap tanh(g / gate_cap) sigmoid(g) * up_cap tanh(u / up_cap) of
 * FP16 [rows, 2 * inter] = [g | u], in FP32.
 *
 * seventy_inkling_gate_prep and seventy_inkling_gate_out: the message gates of `gates` gates (gate g reads
 * x + g * x_gate_ld and m + g * m_gate_ld, FP32 rows of dim with row strides x_ld, m_ld). gate_prep writes
 * z FP32 [gates, tokens, 2 dim] = [rms(x); rms(m)] (eps, no weight). The caller computes fg = [F u | G u] (FP32
 * [gates, tokens, 2 dim]) with u = D z. gate_out writes FP16 rms((1 - tanh(F u)) x + tanh(G u) m) * weight_g (eps;
 * weight + g * weight_ld) to out + g * out_gate_ld (row stride out_ld).
 */
SEVENTY_API int seventy_inkling_mix(float *mixed, int64_t mixed_ld, int64_t mixed_q_ld, void *normed,
                                    int64_t normed_ld, int64_t normed_q_ld, float *cur_normed, const float *blocks,
                                    int64_t block_ld, int num_blocks,
                                    const float *cur, const float *query, int num_queries, const float *weight,
                                    int weight_ld, int tokens, int dim, float mix_eps, float norm_eps,
                                    cudaStream_t stream);
SEVENTY_API int seventy_inkling_rms(float *out32, void *out16, const float *x, int64_t x_ld, const float *w32,
                                    const float *w16, int tokens, int dim, float eps32, float eps16,
                                    cudaStream_t stream);
SEVENTY_API int seventy_inkling_situ(void *out, const void *gate_up, int64_t rows, int inter, float gate_cap,
                                     float up_cap, cudaStream_t stream);
SEVENTY_API int seventy_inkling_gate_prep(float *z, const float *x, int64_t x_ld, int64_t x_gate_ld, const float *m,
                                          int64_t m_ld, int64_t m_gate_ld, int gates, int tokens, int dim, float eps,
                                          cudaStream_t stream);
SEVENTY_API int seventy_inkling_gate_out(void *out, int64_t out_ld, int64_t out_gate_ld, const float *fg,
                                         const float *x, int64_t x_ld, int64_t x_gate_ld, const float *m,
                                         int64_t m_ld, int64_t m_gate_ld, const float *weight, int64_t weight_ld,
                                         int gates, int tokens, int dim, float eps, cudaStream_t stream);

/*
 * seventy_inkling_gates_fused: the message gates of seventy_inkling_gate_prep / _gate_out for steps of at most 16
 * tokens (with dim a multiple of 8 up to 2304 and 16-byte aligned rows: up to 256 / gates), in two launches and with
 * BF16 weights: down (BF16 bits [gates, rank, 2 dim]) and fg (BF16 bits
 * [gates, 2, dim, rank]: the forget rows, then the gain rows; 16-byte aligned, rank a multiple of 8). u (FP32
 * [gates, tokens, rank]), y (FP32 [gates, tokens, dim]) and ssq (FP32 [2, gates, tokens]) are workspace. out as
 * seventy_inkling_gate_out.
 */
SEVENTY_API int seventy_inkling_gates_fused(void *out, int64_t out_ld, int64_t out_gate_ld, float *u, float *y,
                                            float *ssq, const uint16_t *down, const uint16_t *fg, const float *x,
                                            int64_t x_ld, int64_t x_gate_ld, const float *m, int64_t m_ld,
                                            int64_t m_gate_ld, const float *weight, int64_t weight_ld, int gates,
                                            int tokens, int dim, int rank, float eps, cudaStream_t stream);

/*
 * seventy_layer_norm (csrc/layer_norm.cu): out[t] = (x[t] - mean) / sqrt(var + eps) * weight + bias for FP16 rows x
 * (row stride x_ld) with FP32 math and the biased variance, FP16 out (row stride out_ld); weight and bias FP32 [dim],
 * dim at most 4096.
 */
SEVENTY_API int seventy_layer_norm(void *out, int64_t out_ld, const void *x, int64_t x_ld, const float *weight,
                                   const float *bias, int rows, int dim, float eps, cudaStream_t stream);

/*
 * seventy_penalty_counts (csrc/penalty_counts.cu): the penalty token counts of a step (seventy/engine/penalties.py,
 * SlotPenalties.add). counts int32 [slots, counts_ld] (columns 0 .. width: this rank's vocabulary shard from lo, then
 * one column for other shards); slots int32 [batch]; tokens int64 [batch, k] (row stride tokens_ld); leaving int64
 * [batch, kl] (row stride leaving_ld; -1: none) or NULL with kl 0; count [batch] int32, or int64 with count_64. Adds 1
 * for tokens[b, j] and takes 1 away for leaving[b, j] >= 0, for j < count[b].
 */
SEVENTY_API int seventy_penalty_counts(int *counts, int64_t counts_ld, const int *slots, const int64_t *tokens,
                                       int64_t tokens_ld, int k, const int64_t *leaving, int64_t leaving_ld, int kl,
                                       const void *count, int count_64, int lo, int width, int batch,
                                       cudaStream_t stream);

/*
 * seventy_scale_act_f16 (csrc/scale_act.cu): out FP16 [rows, n] (contiguous) = act(y[r, c] * col_scale[c]) of FP32 y
 * (row stride y_ld, a multiple of 4; n a multiple of 4); col_scale FP32 [n] or NULL (1); act 0 none, 1 the clamped
 * squared ReLU relu(clamp * tanh(v / clamp))^2 (clamp <= 0: relu(v)^2); FP32 math, one rounding.
 */
SEVENTY_API int seventy_scale_act_f16(void *out, const float *y, int64_t rows, int n, int64_t y_ld,
                                      const float *col_scale, int act, float clamp, cudaStream_t stream);

/*
 * seventy_ar_nano_streams (csrc/allreduce.cu): the peer-to-peer all-reduce of FP16 partial sums x [rows, dim] (as
 * the push forms of seventy_ar_norm_2shot without a weight: one-shot up to 8 rows, else two-shot), then
 * seventy_nano_streams on the sum: streams FP32 [rows, count, dim] (count 3) updated with retention and write, and
 * the normed reads read1/norm1 -> out1 and, when read2 is not NULL, read2/norm2 -> out2 (FP16 [rows, dim]).
 */
SEVENTY_API int seventy_ar_nano_streams(void *ctx, const void *x, int rows, int dim, float *streams, int count,
                                        const float *retention, const float *write, const float *read1,
                                        const float *norm1, void *out1, const float *read2, const float *norm2,
                                        void *out2, float eps, cudaStream_t stream);

/*
 * seventy_ar_nano_streams_latent (csrc/allreduce.cu): seventy_ar_nano_streams with one read (read1/norm1 -> out1) and
 * the FP32 latent sums of the routed experts in the same rows: lat [rows, lw] (lw a multiple of 8, at most dim / 2)
 * summed over the ranks in rank order, then lat_out FP16 [rows, lw] = sum / sqrt(mean(sum^2) + lat_eps) * lat_w.
 */
SEVENTY_API int seventy_ar_nano_streams_latent(void *ctx, const void *x, int rows, int dim, float *streams, int count,
                                               const float *retention, const float *write, const float *read1,
                                               const float *norm1, void *out1, const float *lat, int lw,
                                               const float *lat_w, void *lat_out, float lat_eps, float eps,
                                               cudaStream_t stream);

/*
 * Dense attention for vision encoders (csrc/dense_attention.cu): q, k, v and out FP16 [heads, n, head_dim], head_dim
 * 64 or 128, no causal mask. With starts (device int32 [seqs + 1], 0 = starts[0] < ... < starts[seqs] = n) the
 * tokens of sequence i (starts[i] .. starts[i + 1]) attend to that sequence only; tiles = the sum over the sequences
 * of ceil(length / 128). With starts null all n tokens form one sequence and tiles = ceil(n / 128).
 */
SEVENTY_API int seventy_dense_attention(void *out, const void *q, const void *k, const void *v, const int *starts,
                                        int seqs, int tiles, int heads, int n, int head_dim, float scale,
                                        cudaStream_t stream);

/*
 * seventy_moe_mma_wide (csrc/moe_wide.cu): seventy_moe_mma_act for slots of up to 64 rows (prefill plans) with two
 * 32-column tiles per warp; bitwise equal to it. seventy_moe_mma_act takes it for rows 64.
 * out needs 8-byte alignment.
 */
SEVENTY_API int seventy_moe_mma_wide(void *out, const void *x, int row_div, const void *wpk, const void *wsc,
                                     const float *alpha, const void *wpk_ptrs, const void *wsc_ptrs,
                                     int64_t w_stride, int64_t s_stride, int n, int n_padded, int k,
                                     const int32_t *order, const int32_t *slot_expert, const int32_t *slot_start,
                                     const int32_t *slot_count, const int32_t *num_slots, int max_slots,
                                     const float *pair_weight, int compact, int act, float clamp, int scale_group,
                                     cudaStream_t stream);

/*
 * seventy_dsa_select_sampled (csrc/dsa_prefill.cu): the selection of seventy_dsa_select for long prefill steps,
 * without the scores of all keys: the scores of a 1/16 sample of the positions give each row a threshold, one pass
 * over all keys keeps the keys at or above it (at most cap per row, uint32 pairs (order key, position)), and the top
 * of those become the row. A row with fewer than top or more than cap candidates gets failed[row] = 1 (failed[rows]
 * counts them; the kernel zeroes failed first) and keeps its sel row: select it again with seventy_dsa_select.
 * sample_keys uint32 [rows, sample_ld] (sample_ld >= longest / 16 + 2), thr uint32 [rows], counts int32 [rows],
 * cand [rows, cap] pairs, failed int32 [rows + 1]; none needs an initial value. longest: the most keys that a row of
 * the call sees. The other arguments are those of seventy_dsa_select (max_rows_per_seq: any count of groups).
 */
SEVENTY_API int seventy_dsa_select_sampled(int *sel, int width, uint32_t *sample_keys, int64_t sample_ld,
                                           uint32_t *thr, int *counts, void *cand, int cap, int *failed,
                                           const void *q, const float *w, const void *idx_k, const float *idx_s,
                                           const int *block_tables, int table_width, const int *query_start,
                                           const int *context_lens, int num_seqs, int max_rows_per_seq, int longest,
                                           int row0, int rows, int top, int block_size, cudaStream_t stream);

/*
 * seventy_dsa_attention_narrow (csrc/dsa_prefill.cu): seventy_dsa_attention with one split per row for hq <= 8 query
 * heads (width <= 4096), bitwise the same output, with less shared memory and no work for empty heads.
 */
SEVENTY_API int seventy_dsa_attention_narrow(void *out, const void *q, const void *k_cache, const void *v_cache,
                                             const float *k_scale, const float *v_scale, const int *sel, int width,
                                             const int *block_tables, int table_width, const int *query_start,
                                             int num_seqs, int row0, int rows, int block_size, int hq, float scale,
                                             cudaStream_t stream);

/*
 * Prefill attention for heads of 128 values (csrc/attention_hd_prefill.cu): q FP16 [tokens, hq, 128], the paged
 * caches [blocks, block_size, hkv, 128] (kv_type 1: INT8 with FP32 scales [blocks, block_size, hkv]; 0: FP16), causal
 * over each sequence's context_lens[s] cached keys and its own new tokens. tiles: int32 [num_tiles, 2] = (sequence,
 * first new token) of every 128-token query tile. out FP16 [tokens, hq * 128] = attention, times sigmoid(gate) when
 * gate is not null (gate[t * gate_ld + h * gate_head_stride + d], FP16, even strides); sink (FP16
 * sink[t * sink_ld + h], or null) is one more logit per row with a zero value vector, not scaled. rel (FP32
 * [tokens, hq, 16], or null) and proj_t (FP32 [extent, 16]) add the relative bias rel[t, h] . proj_t[d] to the scaled
 * score of distance d = p_t - p_j < extent. splits > 1 splits the keys of each query tile and needs a workspace of
 * seventy_prefill_hd128_workspace bytes.
 */
SEVENTY_API int64_t seventy_prefill_hd128_workspace(int tokens, int hq, int splits);
SEVENTY_API int seventy_prefill_hd128(void *out, const void *q, const void *k_cache, const void *v_cache,
                                      const float *k_scale, const float *v_scale, int kv_type, const void *gate,
                                      int gate_ld, int gate_head_stride, const void *sink, int sink_ld,
                                      const int *tiles, int num_tiles, const int *block_tables, int table_width,
                                      const int *query_start, const int *context_lens, int tokens, int block_size,
                                      int hq, int hkv, float scale, const float *rel, const float *proj_t,
                                      int extent, int splits, void *workspace, int64_t workspace_bytes,
                                      cudaStream_t stream);

/*
 * seventy_ar_gather (csrc/allreduce.cu): the all-gather of bytes (a multiple of 4, at most
 * seventy_ar_gather_max_bytes()) of x from every rank into out [world * bytes], any bits, over the peer memory of an
 * all-reduce context. x is rows of row_bytes (a multiple of 4 that divides bytes); row r of rank p goes to
 * [(r * world + p) * row_bytes, + row_bytes) of out (row_bytes = bytes: rank order; less: a gather along the last
 * dimension). Every rank must make the same calls in the same order.
 */
SEVENTY_API int seventy_ar_gather(void *ctx, void *out, const void *x, int64_t bytes, int64_t row_bytes,
                                  cudaStream_t stream);
SEVENTY_API int64_t seventy_ar_gather_max_bytes(void);

/*
 * Element-wise parts of a pre-norm ViT block (csrc/vit_fused.cu). seventy_vit_residual_ln: on FP32 rows x (row stride
 * x_ld) adds y (FP32, row stride y_ld; or null), then bias (FP32 [dim], or null), stores x when it added anything, and
 * when out is not null writes FP16 out = LayerNorm(x) * weight + beta (FP32 math, biased variance; dim at most 2048).
 * seventy_vit_rope_qkv: the FP16 rows qkv [rows, 3 * heads * dim] (row stride qkv_ld) to q, k, v FP16
 * [heads, n, dim] at rows start .. start + rows, with the rotary embedding of the pair halves on q and k (cos, sin
 * FP32 [rows, dim], row stride cs_ld), rounded as PyTorch's separate FP32 operations.
 */
SEVENTY_API int seventy_vit_residual_ln(void *x, int64_t x_ld, const void *y, int64_t y_ld, const float *bias,
                                        const float *weight, const float *beta, void *out, int64_t out_ld, int rows,
                                        int dim, float eps, cudaStream_t stream);
SEVENTY_API int seventy_vit_rope_qkv(void *q, void *k, void *v, const void *qkv, int64_t qkv_ld, const float *cos,
                                     const float *sin, int64_t cs_ld, int rows, int heads, int dim, int64_t n,
                                     int64_t start, cudaStream_t stream);
