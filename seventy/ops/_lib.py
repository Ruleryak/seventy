"""Load libseventy_kernels.so and declare the C functions it exports (see csrc/seventy.h)."""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

ABI_VERSION = 5
LIB_NAME = "libseventy_kernels.so"

_P = ctypes.c_void_p
_I32 = ctypes.c_int
_I64 = ctypes.c_int64
_F32 = ctypes.c_float

SIGNATURES = {
    "seventy_abi_version": (_I32, []),
    "seventy_error_string": (ctypes.c_char_p, [_I32]),
    "seventy_rms_norm": (_I32, [_P, _P, _P, _P, _P, _I64, _I32, _F32, _P]),
    "seventy_loop_mix_norm": (_I32, [_P, _P, _P, _P, _P, _P, _I64, _P, _I64, _I32, _F32, _P]),
    "seventy_inkling_mix": (_I32, [_P, _I64, _I64, _P, _I64, _I64, _P, _P, _I64, _I32, _P, _P, _I32, _P, _I32, _I32,
                                   _I32, _F32, _F32, _P]),
    "seventy_inkling_rms": (_I32, [_P, _P, _P, _I64, _P, _P, _I32, _I32, _F32, _F32, _P]),
    "seventy_decode_attention_hd_canon": (_I32, [_P, _P, _P, _P, _P, _P, _P, _I32, _P, _I32, _P, _P, _I32, _I32,
                                                 _I32, _I32, _I32, _I32, _I32, _F32, _I32, _P, _I64, _P]),
    "seventy_verify_attention_canon": (_I32, [_P, _P, _P, _P, _P, _P, _P, _I32, _P, _I32, _P, _P, _P, _I32, _I32, _I32,
                                              _I32, _I32, _I32, _I32, _F32, _P, _I64, _P]),
    "seventy_inkling_situ": (_I32, [_P, _P, _I64, _I32, _F32, _F32, _P]),
    "seventy_inkling_gate_prep": (_I32, [_P, _P, _I64, _I64, _P, _I64, _I64, _I32, _I32, _I32, _F32, _P]),
    "seventy_inkling_gate_out": (_I32, [_P, _I64, _I64, _P, _P, _I64, _I64, _P, _I64, _I64, _P, _I64, _I32, _I32,
                                        _I32, _F32, _P]),
    "seventy_inkling_gates_fused": (_I32, [_P, _I64, _I64, _P, _P, _P, _P, _P, _P, _I64, _I64, _P, _I64, _I64,
                                           _P, _I64, _I32, _I32, _I32, _I32, _F32, _P]),
    "seventy_nvfp4_dequantize": (_I32, [_P, _P, _P, _F32, _I64, _I64, _P]),
    "seventy_nvfp4_gemm_workspace": (_I64, [_I32, _I32, _I32]),
    "seventy_nvfp4_gemm_dequantize": (_I32, [_P, _P, _P, _P, _I32, _I32, _I32, _P]),
    "seventy_attn_prep_split": (_I32, [_P, _P, _P, _P, _P, _I32, _P, _I32, _P, _P, _P, _I64, _P, _F32, _I32, _I32,
                                       _I32, _P, _I32, _I32, _I32, _I32, _F32, _I32, _I32, _P]),
    "seventy_attn_prep_grouped": (_I32, [_P, _P, _P, _P, _P, _I32, _P, _I32, _P, _P, _P, _I64, _P, _F32, _I32, _I32,
                                         _I32, _P, _I32, _I32, _I32, _I32, _F32, _I32, _I32, _P]),
    "seventy_attention_partial": (_I32, [_P, _P, _I32, _I32, _I32, _P]),
    "seventy_attention_merge": (_I32, [_P, _P, _I32, _P, _I32, _I32, _I32, _I32, _I32, _P]),
    "seventy_decode_attention_workspace": (_I64, [_I32, _I32, _I32]),
    "seventy_decode_attention": (_I32, [_P, _P, _P, _P, _P, _P, _I32, _P, _I32, _P, _I32, _P, _P, _I32, _I32, _I32,
                                        _I32, _I32, _I32, _I32, _I32, _F32, _P, _I64, _P]),
    "seventy_flash_attention": (_I32, [_P, _P, _P, _P, _P, _P, _I32, _P, _I32, _P, _I32, _P, _I32, _P, _P, _I32,
                                       _I32, _I32, _I32, _F32, _P]),
    "seventy_verify_attention": (_I32, [_P, _P, _P, _P, _P, _P, _I32, _P, _I32, _P, _I32, _P, _P, _I32, _I32, _I32,
                                        _I32, _I32, _I32, _I32, _I32, _I32, _F32, _P, _I64, _P]),
    "seventy_gdn_conv": (_I32, [_P, _P, _P, _I32, _P, _P, _P, _P, _I32, _I32, _I32, _I32, _P]),
    "seventy_gdn_gates": (_I32, [_P, _P, _P, _I32, _I32, _I32, _P, _P, _I32, _I32, _P]),
    "seventy_gated_rms_norm": (_I32, [_P, _P, _P, _I32, _I32, _P, _I32, _I32, _I32, _F32, _I32, _P]),
    "seventy_gdp_recurrent": (_I32, [_P, _P, _P, _P, _I32, _P, _P, _P, _P, _P, _P, _P, _P, _I32, _I32, _I32, _I32,
                                     _I32, _I32, _I32, _F32, _F32, _P, _I64, _I32, _P, _I32, _P]),
    "seventy_gdp_commit_layers": (_I32, [_P, _P, _P, _I32, _I64, _I64, _I64, _P, _P, _P, _P, _P, _P, _P, _I32, _I32,
                                         _I32, _I32, _I32, _I32, _I32, _F32, _P, _I32, _P]),
    "seventy_gdp_prepare": (_I32, [_P, _P, _P, _P, _P, _P, _I32, _P, _P, _P, _P, _F32, _P, _P, _P, _P, _I32, _I32,
                                   _I32, _I32, _I32, _I32, _P]),
    "seventy_gdp_chunk_scan": (_I32, [_P, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P, _I32, _I32, _I64, _P]),
    "seventy_gdp_finish": (_I32, [_P, _P, _P, _I32, _P, _F32, _P, _P, _P, _I32, _I32, _I32, _I32, _P]),
    "seventy_grouped_attention": (_I32, [_P, _P, _P, _P, _P, _P, _P, _I32, _P, _I32, _P, _P, _P, _I32, _I32, _I32,
                                         _I32, _I32, _I32, _I32, _I32, _I32, _F32, _P, _I64, _P]),
    "seventy_verify_attention_hybrid": (_I32, [_P, _P, _P, _P, _P, _P, _P, _I32, _P, _I32, _P, _I32, _P, _P,
                                               _I32, _I32, _I32, _I32, _I32, _I32, _I32, _I32, _I32, _I32,
                                               _I32, _F32, _P, _I64, _P]),
    "seventy_prefill_attention": (_I32, [_P, _P, _P, _P, _P, _P, _P, _I32, _P, _I32, _P, _I32, _P, _P, _I32, _I32,
                                         _I32, _I32, _I32, _I32, _I32, _I32, _I32, _F32, _P, _I64, _P]),
    "seventy_inkling_attn_prep": (_I32, [_P, _P, _P, _I32, _P, _I32, _P, _I32, _P, _I32, _P, _I32, _P, _I32, _P, _P,
                                         _P, _P, _P, _P, _P, _P, _P, _P, _P, _I32, _P, _P, _P, _I32, _I32, _I32,
                                         _I32, _I32, _I32, _F32, _F32, _F32, _F32, _F32, _F32, _P]),
    "seventy_inkling_attention_workspace": (_I64, [_I32, _I32, _I32]),
    "seventy_inkling_attention": (_I32, [_P, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P, _I32, _P, _I32, _P, _I32,
                                         _P, _I32, _P, _I32, _P, _I32, _P, _P, _P, _P, _I32, _I32, _I32, _I32, _I32,
                                         _I32, _F32, _I32, _I32, _I32, _I32, _P, _P, _I64, _P]),
    "seventy_inkling_short_conv": (_I32, [_P, _I32, _I32, _P, _I32, _P, _I32, _P, _P, _P, _P, _P, _I32, _I32, _I32,
                                          _I32, _I32, _F32, _P]),
    "seventy_inkling_conv_commit": (_I32, [_P, _I32, _I32, _P, _P, _P, _P, _I32, _P]),
    "seventy_attn_prep_hd": (_I32, [_P, _P, _P, _P, _P, _I32, _P, _I32, _P, _P, _F32, _I32, _P, _I32, _I32, _I32,
                                    _I32, _I32, _P]),
    "seventy_decode_attention_hd_workspace": (_I64, [_I32, _I32, _I32, _I32]),
    "seventy_decode_attention_hd": (_I32, [_P, _P, _P, _P, _P, _P, _I32, _P, _I32, _P, _I32, _P, _P, _I32, _I32,
                                           _I32, _I32, _I32, _I32, _I32, _I32, _I32, _I32, _F32, _I32, _P, _I64, _P]),
    "seventy_prefill_attention_hd": (_I32, [_P, _P, _P, _P, _P, _P, _I32, _P, _I32, _P, _I32, _P, _I32, _P, _P,
                                            _I32, _I32, _I32, _I32, _F32, _I32, _P]),
    "seventy_topk_workspace": (_I64, [_I32, _I32, _I32]),
    "seventy_topk": (_I32, [_P, _P, _P, _I64, _P, _I64, _I32, _I32, _I32, _I32, _P, _I64, _P]),
    "seventy_vocab_chunk_sums": (_I32, [_P, _P, _I64, _I32, _I32, _I32, _P, _P, _P, _P]),
    "seventy_vocab_row_stats": (_I32, [_P, _P, _I32, _P, _I64, _I32, _I32, _I64, _P, _P, _P, _P, _P]),
    "seventy_full_vocab_accept": (_I32, [_P, _P, _P, _P, _P, _P, _I32, _P, _I64, _I32, _I64, _P, _I64, _P, _P, _P, _P,
                                         _P, _P, _I32, _I32, _I32, _P]),
    "seventy_full_vocab_pick": (_I32, [_P, _P, _P, _I32, _I32, _P, _P, _P, _P, _I32, _P, _I64, _I32, _I64, _P, _P,
                                       _P, _P, _I32, _I32, _I32, _P]),
    "seventy_full_vocab_finish": (_I32, [_P, _P, _P, _P, _P, _P, _I64, _P, _I32, _P, _P, _I32, _I32, _P]),
    "seventy_spec_accept": (_I32, [_P, _P, _P, _P, _P, _P, _I64, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P, _I32, _P,
                                   _I32, _I32, _I32, _I32, _P]),
    "seventy_keyed_vocab_best": (_I32, [_P, _P, _P, _I64, _I32, _I32, _I64, _P, _P, _P, _P, _P]),
    "seventy_draft_noise": (_I32, [_P, _P, _P, _P, _P, _I64, _I32, _I32, _I32, _P]),
    "seventy_drafter_walk": (_I32, [_P, _P, _P, _P, _P, _P, _P, _P, _P, _P, _I32, _I32, _I32, _I32, _P]),
    "seventy_dspark_walk_workspace": (_I64, [_I32, _I32]),
    "seventy_dspark_walk": (_I32, [_P, _P, _P, _P, _P, _P, _P, _P, _P, _P, _I64, _I32, _I32, _I32, _I32, _P]),
    "seventy_apply_penalties": (_I32, [_P, _I64, _I32, _I32, _P, _P, _I64, _P, _P, _I32, _I64, _P, _P, _P, _P,
                                     _P, _P, _I32, _P, _P, _P, _I64, _P, _P, _P, _I32, _P, _I32, _P, _P]),
    "seventy_apply_token_mask": (_I32, [_P, _I64, _I32, _I32, _P, _I64, _P, _P]),
    "seventy_wait_host_value": (_I32, [_P, _P, _P, _I64, _P]),
    "seventy_ar_alloc": (_I32, [_I32, _I64, ctypes.POINTER(ctypes.c_void_p), _P]),
    "seventy_ar_open": (_I32, [_P, ctypes.POINTER(ctypes.c_void_p)]),
    "seventy_ar_context": (_I32, [_I32, _I32, _P, _I64, ctypes.POINTER(ctypes.c_void_p)]),
    "seventy_ar_guard": (_I32, [_P, _P, _I64]),
    "seventy_ar_sum_f32": (_I32, [_P, _P, _P, _I32, _I32, _P]),
    "seventy_ar_norm_2shot": (_I32, [_P, _P, _P, _P, _P, _I32, _I32, _F32, _I32, _P]),
    "seventy_ar_norm": (_I32, [_P, _P, _P, _P, _P, _I32, _I32, _F32, _P]),
    "seventy_ar_attn_merge": (_I32, [_P, _P, _P, _P, _I32, _I32, _I32, _I32, _I32, _I32, _I32, _I32, _P]),
    "seventy_dense_gemm_workspace": (_I64, [_I32, _I32, _I32]),
    "seventy_dense_gemm_fp8_wk_workspace": (_I64, [_I32, _I32, _I32]),
    "seventy_dense_gemm_fp8_wk": (_I32, [_P, _I32, _P, _P, _P, _I32, _I32, _I32, _I32, _I32, _I32, _P, _I64, _P, _P,
                                         _P]),
    "seventy_dense_gemm_fp8": (_I32, [_P, _I32, _P, _P, _P, _I32, _I32, _I32, _I32, _I32, _I32, _P, _I64, _P, _P]),
    "seventy_dense_gemm": (_I32, [_P, _I32, _P, _P, _I32, _I32, _I32, _I32, _I32, _I32, _P, _I64, _P, _I32, _P]),
    "seventy_dense_gemm_wk_workspace": (_I64, [_I32, _I32, _I32]),
    "seventy_dense_gemm_wk": (_I32, [_P, _I32, _P, _P, _I32, _I32, _I32, _I32, _I32, _I32, _P, _I64, _P, _P, _I32,
                                     _P]),
    "seventy_dense_gemm_wk_seg": (_I32, [_P, _I32, _P, _P, _P, _I32, _I32, _P, _I32, _I32, _I32, _I32, _I32, _I32,
                                         _P, _I64, _P, _P, _I32, _P]),
    "seventy_drafter_norm": (_I32, [_P, _P, _P, _I32, _P, _P, _I32, _I32, _F32, _P]),
    "seventy_drafter_conv": (_I32, [_P, _I32, _P, _I32, _P, _P, _I64, _I32, _I32, _I32, _I32, _P]),
    "seventy_drafter_qk": (_I32, [_P, _P, _P, _P, _I64, _P, _I64, _P, _P, _P, _P, _P, _I32, _I32, _I32, _I32, _I32,
                                  _F32, _P]),
    "seventy_drafter_attention_groups": (_I32, [_I32, _I32, _I32]),
    "seventy_drafter_attention_splits": (_I32, [_I32, _I32, _I32, _I32]),
    "seventy_drafter_attention_workspace": (_I64, [_I32, _I32, _I32]),
    "seventy_drafter_attention_step": (_I32, [_P, _P, _P, _P, _P, _P, _I32, _I32, _I32, _I32, _I32, _I32, _I32, _F32,
                                              _I32, _P, _I64, _P]),
    "seventy_silu_mul": (_I32, [_P, _P, _I64, _I32, _P]),
    "seventy_lora_add": (_I32, [_P, _I64, _P, _I64, _P, _P, _P, _P, _P, _I32, _I32, _P]),
    "seventy_lora_slices": (_I32, [_P, _I32]),
    "seventy_lora_add_lanes": (_I32, [_P, _I64, _P, _I64, _P, _P, _P, _P, _P, _I32, _I32, _P]),
    "seventy_lora_shrink": (_I32, [_P, _I64, _P, _I64, _P, _I32, _P, _P, _P, _I64, _I32, _P, _I64, _P, _I64, _P, _I32,
                                    _P]),
    "seventy_lora_expand": (_I32, [_P, _I64, _P, _I64, _P, _I32, _P, _P, _I64, _P, _I64, _I32, _P, _I32, _I32, _I32,
                                    _P]),
    "seventy_lora_gather": (_I32, [_P, _I64, _P, _I64, _P, _I32, _P, _P, _P, _I32, _P, _I64, _I32, _P]),
    "seventy_silu_mul_scale": (_I32, [_P, _P, _P, _I32, _I32, _P]),
    "seventy_gdn_prepare": (_I32, [_P, _P, _P, _P, _P, _P, _P, _I32, _P, _P, _P, _P, _I32, _I32, _I32, _I32, _I32, _P]),
    "seventy_gdn_chunk_scan": (_I32, [_P, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P, _I32, _I32, _I64, _P, _P, _P]),
    "seventy_gdn_commit_layers": (_I32, [_P, _P, _P, _I32, _I64, _I64, _I64, _P, _P, _P, _P, _P, _P, _P, _P,
                                         _I32, _I32, _I32, _I32, _I32, _I32, _I32, _F32, _I32, _P]),
    "seventy_gdn_recurrent": (_I32, [_P, _P, _P, _P, _I32, _P, _P, _P, _P, _P, _P, _P, _P, _I32, _I32, _I32, _I32,
                                     _I32, _I32, _I32, _F32, _I32, _I32, _I32, _I32, _P]),
    "seventy_nvfp4_gemm": (_I32, [_P, _P, _P, _P, _P, _I32, _I32, _I32, _I32, _I32, _I32, _P, _I64, _P]),
    "seventy_nvfp4_gemm_rows": (_I32, [_P, _P, _P, _P, _P, _I32, _I32, _I32, _I32, _I32, _P]),
    "seventy_nvfp4_gemm_lora": (_I32, [_P, _P, _P, _P, _P, _I32, _I32, _I32, _I32, _I32, _P, _P]),
    "seventy_lora_moe_shrink": (_I32, [_P, _I64, _P, _I64, _P, _I32, _P, _P, _I32, _I32, _I32, _P, _P, _I64, _I32,
                                       _I32, _P, _I64, _I32, _P]),
    "seventy_lora_moe_expand": (_I32, [_P, _I64, _P, _I64, _P, _I32, _P, _P, _I32, _I32, _I32, _P, _P, _I64, _P,
                                       _I64, _I32, _P, _I32, _I32, _P]),
    "seventy_lora_pool_shrink": (_I32, [_P, _I64, _P, _I64, _P, _I32, _P, _P, _I32, _I32, _I32, _P, _I64, _I32, _I32,
                                        _P, _I64, _I32, _P]),
    "seventy_lora_pool_expand": (_I32, [_P, _I64, _P, _I64, _P, _I32, _P, _P, _I32, _I32, _I32, _P, _I64, _P, _I64,
                                        _I32, _I32, _P, _I32, _P]),
    "seventy_lora_pool_dense": (_I32, [_P, _I32, _I32, _I32, _I32, _P, _I32, _P, _P, _I32, _P, _I64, _I32, _I32, _P,
                                       _I64, _I32, _P, _I64, _P, _I32, _P]),
    "seventy_attention_combine": (_I32, [_P, _P, _P, _I32, _I32, _I32, _I32, _P]),
    "seventy_qsa_pool": (_I32, [_P, _P, _P, _I32, _P, _P, _P, _I32, _P, _P, _I32, _I32, _P, _P, _F32, _I32, _I32,
                                _I32, _I32, _I32, _F32, _P]),
    "seventy_qsa_pool_rows": (_I32, [_P, _P, _P, _I32, _P, _P, _P, _I32, _P, _P, _I32, _I32, _P, _P, _P, _F32, _I32,
                                     _I32, _I32, _I32, _I32, _F32, _P]),
    "seventy_qsa_index_prep": (_I32, [_P, _P, _P, _I64, _P, _P, _P, _P, _I32, _I32, _I32, _I32, _F32, _F32, _P]),
    "seventy_rope_cos_sin": (_I32, [_P, _P, _P, _I64, _P, _P, _F32, _I32, _I32, _P]),
    "seventy_qsa_select_scores": (_I32, [_P, _I32, _P, _I32, _P, _P, _I32, _I32, _I32, _I32, _I32, _P]),
    "seventy_qsa_prefill_scores": (_I32, [_P, _I64, _P, _I32, _P, _I32, _I32, _F32, _P]),
    "seventy_qsa_select": (_I32, [_P, _I32, _P, _I32, _P, _I32, _P, _P, _I32, _P, _P, _I32, _I32, _I32, _I32, _I32,
                                  _I32, _P]),
    "seventy_qsa_attention": (_I32, [_P, _P, _P, _P, _P, _P, _P, _P, _I32, _P, _I32, _P, _I32, _I32, _I32, _I32,
                                     _I32, _I32, _I32, _F32, _I32, _I32, _P]),
    "seventy_qsa_attention_grouped": (_I32, [_P, _P, _P, _P, _P, _P, _P, _I32, _P, _I32, _P, _I32, _P, _I32, _I32,
                                             _I32, _I32, _I32, _I32, _I32, _F32, _I32, _I32, _P]),
    "seventy_dsa_index_prep": (_I32, [_P, _P, _P, _P, _P, _I64, _P, _I64, _P, _I64, _I32, _P, _P, _P, _I32, _I32,
                                      _F32, _F32, _P]),
    "seventy_dsa_kv_prep": (_I32, [_P, _P, _P, _P, _P, _I32, _P, _P, _P, _I64, _P, _I32, _I32, _P]),
    "seventy_dsa_select": (_I32, [_P, _I32, _P, _I64, _P, _P, _P, _I32, _P, _P, _I64, _P, _P, _P, _P, _P, _I32, _P,
                                  _P, _I32, _I32, _I32, _I32, _I32, _I32, _I32, _I32, _P]),
    "seventy_dsa_combine": (_I32, [_P, _P, _I32, _I32, _I32, _P]),
    "seventy_dsa_attention": (_I32, [_P, _P, _P, _P, _P, _P, _P, _P, _I32, _P, _I32, _P, _I32, _I32, _I32, _I32,
                                     _I32, _I32, _I32, _F32, _P]),
    "seventy_ple_ids": (_I32, [_P, _P, _P, _P, _P, _P, _I32, _I32, _I32, _I32, _P, _P, _P, _I64, _P]),
    "seventy_ple_gather": (_I32, [_P, _P, _I32, _I32, _I32, _I32, _P, _P, _I64, _I32, _F32, _P]),
    "seventy_ple_stager_new": (_P, [_I32, _I32, _P, _P, _P, _P, ctypes.c_char_p, _I64]),
    "seventy_ple_stage": (_I32, [_P, _P, _P, _I32, _I32, _I32, _I32, _P, _I32, _P]),
    "seventy_ple_stager_error": (_I32, [_P, ctypes.c_char_p, _I32]),
    "seventy_ple_stager_exit_on_failure": (None, [_P, _I32]),
    "seventy_ple_stager_free": (None, [_P]),
    "seventy_expert_disk_transform": (_I32, [_P, _P, _P]),
    "seventy_expert_disk_new": (_P, [_I32, _I32, _I32]),
    "seventy_expert_disk_file": (_I32, [_P, ctypes.c_char_p]),
    "seventy_expert_disk_staging": (_I32, [_P, _P, _P]),
    "seventy_expert_disk_layer": (_I32, [_P, _I32, _P, _P, _I32]),
    "seventy_expert_disk_sources": (_I32, [_P, _I32, _I32, _I32, _P, _P, _P, _P]),
    "seventy_expert_disk_put": (_I32, [_P, _I32, _I32, _P]),
    "seventy_expert_disk_fill": (_I32, [_P, _I32, _P, _I32, _I32, _P, _I32, _P, _I32, _P]),
    "seventy_expert_disk_stage": (_I32, [_P, _I32, _P, _P, _I32, _I32, _P, _P, _I32, _P, _P, _I32, _P, _P, _P]),
    "seventy_expert_disk_failed": (_I32, [_P, ctypes.c_char_p, _I32]),
    "seventy_expert_disk_stats": (None, [_P, _P]),
    "seventy_expert_disk_jobs": (_I64, [_P]),
    "seventy_expert_disk_cached": (_I32, [_P, _I32, _P]),
    "seventy_expert_disk_free": (None, [_P]),
    "seventy_ple_conv": (_I32, [_P, _P, _P, _P, _P, _P, _P, _P, _I32, _I32, _I32, _I32, _I32, _P]),
    "seventy_ple_gate": (_I32, [_P, _P, _P, _P, _P, _P, _P, _P, _I32, _I32, _I32, _F32, _P]),
    "seventy_ple_gate_parts": (_I32, [_P, _P, _P, _P, _P, _P, _P, _P, _P, _P, _I32, _I32, _I32, _F32, _P]),
    "seventy_ple_state": (_I32, [_P, _P, _P, _P, _P, _P, _P, _P, _I32, _I32, _I32, _I32, _I64, _P]),
    "seventy_hc_norm": (_I32, [_P, _P, _P, _I32, _I32, _I32, _F32, _P]),
    "seventy_hc_down": (_I32, [_P, _P, _P, _P, _P, _P, _I32, _I32, _I32, _I32, _I32, _I32, _F32, _P]),
    "seventy_hc_split_workspace": (_I64, [_I32, _I32]),
    "seventy_hc_down_split": (_I32, [_P, _P, _P, _P, _P, _P, _I32, _I32, _I32, _I32, _I32, _I32, _F32, _P, _I64, _P,
                                     _P]),
    "seventy_hc_up_combine": (_I32, [_P, _P, _P, _P, _P, _P, _I32, _I32, _I32, _I32, _P]),
    "seventy_hc_down_split_q8": (_I32, [_P, _P, _P, _P, _P, _P, _I64, _I32, _I32, _I32, _I32, _I32, _I32, _F32, _P,
                                        _I64, _P, _P]),
    "seventy_hc_up_combine_q8": (_I32, [_P, _P, _P, _I64, _P, _P, _P, _I32, _I32, _I32, _I32, _P]),
    "seventy_hc_q8_mma_workspace": (_I64, [_I32, _I32]),
    "seventy_hc_down_q8_mma": (_I32, [_P, _P, _P, _P, _I64, _I32, _I32, _I32, _I32, _I32, _P, _I64, _P]),
    "seventy_hc_up_q8_mma": (_I32, [_P, _P, _P, _I64, _P, _I32, _I32, _I32, _I32, _P]),
    "seventy_hc_q8_dequant": (_I32, [_P, _P, _I64, _I32, _I32, _I32, _P]),
    "seventy_hc_down_q8_rows_workspace": (_I64, [_I32, _I32, _I32, _I32, _I32, _I32, _I32]),
    "seventy_hc_down_q8_rows": (_I32, [_P, _P, _P, _P, _I64, _I32, _I32, _I32, _I32, _I32, _I32, _I32, _I32, _I32,
                                       _P, _I64, _P]),
    "seventy_hc_up_q8_rows": (_I32, [_P, _P, _P, _I64, _P, _I32, _I32, _I32, _I32, _I32, _P]),
    "seventy_hc_act": (_I32, [_P, _P, _P, _I32, _I32, _I32, _I32, _P]),
    "seventy_hc_combine": (_I32, [_P, _P, _P, _I32, _I32, _I32, _P]),
    "seventy_hc_inject": (_I32, [_P, _P, _P, _I32, _I32, _I32, _P]),
    "seventy_moe_route": (_I32, [_P, _I64, _I32, _I32, _I32, _I32, _P, _P, _P]),
    "seventy_moe_mma": (_I32, [_P, _P, _I32, _P, _P, _P, _P, _P, _I64, _I64, _I32, _I32, _I32, _P, _P, _P, _P, _P,
                               _I32, _I32, _I32, _P, _I32, _P]),
    "seventy_moe_mma_situ": (_I32, [_P, _P, _I32, _P, _P, _P, _P, _P, _I64, _I64, _I32, _I32, _I32, _P, _P, _P, _P,
                                    _P, _I32, _I32, _I32, _F32, _F32, _I32, _I32, _P]),
    "seventy_moe_mma_situ_lora": (_I32, [_P, _P, _I32, _P, _P, _P, _P, _P, _I64, _I64, _I32, _I32, _I32, _P, _P, _P,
                                         _P, _P, _I32, _I32, _I32, _F32, _F32, _I32, _I32, _P, _P]),
    "seventy_moe_finish": (_I32, [_P, _P, _P, _P, _I32, _I32, _I32, _I32, _P, _P, _I64, _I32, _P]),
    "seventy_moe_finish_norm": (_I32, [_P, _P, _P, _P, _P, _P, _I32, _I32, _I32, _I32, _P, _P, _I64, _I32, _P, _F32,
                                       _P]),
    "seventy_moe_route_plan": (_I32, [_P, _I64, _I32, _I32, _I32, _I32, _P, _P, _I32, _I32, _I32, _I32, _P, _P, _P,
                                      _P, _P, _P, _I32, _P]),
    "seventy_moe_plan": (_I32, [_P, _I32, _I32, _I32, _I32, _I32, _P, _P, _P, _P, _P, _P]),
    "seventy_expert_cache_bytes": (_I64, []),
    "seventy_expert_pool_bytes": (_I64, []),
    "seventy_expert_pool_classify": (_I32, [_P, _I32, _I32, _I32, _P, _P, _P, _P, _P, _I32, _I32, _P, _P, _P, _P, _P,
                                            _P]),
    "seventy_expert_pool_rows": (_I32, [_I32, _P, _P, _I32, _I32, _I32, _I64, _I32, _P, _I64, _I64, _I32, _P, _P, _P,
                                         _P, _P, _I32, _P, _P, _P, _I32, _P]),
    "seventy_expert_pool_gated": (_I32, [_P, _P, _P, _I32, _I32, _I32, _P, _P, _I32, _I32, _I32, _F32, _F32, _P, _P]),
    "seventy_expert_pool_relu2": (_I32, [_P, _P, _I32, _I32, _P, _I32, _F32, _F32, _I32, _P, _P]),
    "seventy_expert_pool_merge": (_I32, [_P, _P, _P, _I32, _I32, _P]),
    "seventy_copy_runs": (_I32, [_I32, _P, _P, _P, _I32, _P, _P, _P, _P]),
    "seventy_expert_pool_start": (_I32, [_I32, _P, _I32, _P, _P, _I32]),
    "seventy_expert_pool_sync": (_I32, []),
    "seventy_expert_pool_add_layer": (_I32, [_I32, _I64, _I64, _I64, _I64, _P, _I32, _P, _P, _P, _P, _I32, _P]),
    "seventy_expert_pool_set_held": (_I32, [_I32, _P, _I32]),
    "seventy_expert_pool_held": (_I32, [_P, _I32, _P]),
    "seventy_expert_pool_plan": (_I32, [_I32, _I32, _P, _P, _P, _I32, _I32, _P, _P, _P, _P, _P, _P, _P, _P, _P,
                                        _P]),
    "seventy_expert_pool_plan_get": (_I32, [_I32, _P]),
    "seventy_expert_pool_swap": (_I32, [_I32, _P, _P, _I32, _P, _P, _P, _P, _P, _P]),
    "seventy_expert_pool_barrier": (_I32, [_P, _P]),
    "seventy_expert_prefetch_request": (_I32, [_P, _P]),
    "seventy_expert_prefetch": (_I32, [_P, _I64, _I32, _I32, _I32, _I32, _I32, _I32, _P, _P]),
    "seventy_gguf_row_bytes": (_I64, [_I32, _I32]),
    "seventy_gguf_moe": (_I32, [_P, _I32, _P, _I32, _I32, _I32, _I32, _P, _P, _I64, _P, _P, _P, _P, _P, _I32, _P,
                                _I32, _P]),
    "seventy_gguf_dequant": (_I32, [_P, _P, _I64, _I32, _I32, _P]),
    "seventy_gguf_q8_1": (_I32, [_P, _P, _I64, _I64, _I32, _P]),
    "seventy_gguf_mmvq": (_I32, [_P, _I32, _P, _I32, _I32, _I32, _I32, _I32, _P, _P, _I64, _P, _P, _P, _P, _P, _I32,
                                 _P, _I32, _P]),
    "seventy_gguf_mmvq_rows": (_I32, [_P, _I32, _P, _I32, _I32, _I32, _I32, _I32, _P, _P, _I64, _P, _P, _P, _P, _P,
                                      _I32, _P, _I32, _P]),
    "seventy_gguf_gate_up": (_I32, [_P, _P, _I32, _I32, _I32, _I32, _P, _P, _P, _P, _I64, _P, _P, _P, _P, _P, _I32,
                                    _P]),
    "seventy_gguf_gate_up_lora": (_I32, [_P, _P, _I32, _I32, _I32, _I32, _P, _P, _P, _P, _I64, _P, _P, _P, _P, _P,
                                         _I32, _P, _P, _P]),
    "seventy_gguf_moe_gemm": (_I32, [_P, _I32, _P, _I32, _I32, _I32, _I32, _P, _P, _I64, _P, _P, _P, _P, _P, _I32, _P,
                                      _I32, _P]),
    "seventy_gguf_untile_k": (_I32, [_P, _P, _I64, _I32, _I32, _P]),
    "seventy_gguf_gemv_swiglu": (_I32, [_P, _I32, _P, _I32, _I32, _I32, _I32, _I32, _P, _P, _P, _P, _I64, _P, _P, _P,
                                         _P, _P, _I32, _I32, _P]),
    "seventy_gguf_gemv_swiglu_lora": (_I32, [_P, _I32, _P, _I32, _I32, _I32, _I32, _I32, _P, _P, _P, _P, _I64, _P, _P,
                                              _P, _P, _P, _I32, _I32, _P, _P]),
    "seventy_gguf_gemv_type": (_I32, [_I32, _I32]),
    "seventy_gguf_gemv": (_I32, [_P, _I32, _P, _I32, _I32, _I32, _I32, _I32, _P, _P, _I64, _P, _P, _P, _P, _P, _I32,
                                 _P, _I32, _P]),
    "seventy_gguf_gather": (_I32, [_P, _P, _I32, _I32, _I32, _I32, _P, _I64, _I32, _I32, _P]),
    "seventy_moe_plan_cached": (_I32, [_P, _I32, _I32, _I32, _I32, _I32, _P, _P, _P, _P, _P, _P, _I32, _P]),
    "seventy_moe_gemm": (_I32, [_P, _P, _I32, _P, _P, _P, _I32, _I32, _I32, _P, _P, _P, _P, _P, _I32, _I32, _P, _I32,
                                _P]),
    "seventy_moe_fp8": (_I32, [_P, _P, _I32, _P, _P, _P, _P, _I64, _I64, _I32, _I32, _I32, _I32, _P, _P, _P, _P, _P,
                               _I32, _I32, _P, _I32, _P]),
    "seventy_moe_fp8_dequant": (_I32, [_P, _P, _P, _I32, _I32, _I32, _I32, _P]),
    "seventy_moe_gemm_ptrs": (_I32, [_P, _P, _I32, _P, _P, _P, _I32, _I32, _I32, _P, _P, _P, _P, _P, _I32, _I32, _P,
                                     _I32, _P, _P]),
    "seventy_moe_route_sigmoid": (_I32, [_P, _I64, _I32, _I32, _I32, _P, _I32, _I32, _F32, _F32, _P, _P, _P]),
    "seventy_relu2_clamp": (_I32, [_P, _P, _I64, _F32, _P]),
    "seventy_moe_route_sigmoid_plan": (_I32, [_P, _I64, _I32, _I32, _I32, _P, _I32, _I32, _F32, _F32, _P, _P, _P,
                                              _I32, _I32, _I32, _I32, _P, _P, _P, _P, _P, _P, _I32, _P]),
    "seventy_moe_latent_norm": (_I32, [_P, _P, _P, _P, _P, _I32, _I32, _I32, _I32, _I32, _P, _F32, _P]),
    "seventy_moe_mma_act": (_I32, [_P, _P, _I32, _P, _P, _P, _P, _P, _I64, _I64, _I32, _I32, _I32, _P, _P, _P, _P,
                                   _P, _I32, _I32, _I32, _P, _I32, _I32, _F32, _I32, _I32, _P]),
    "seventy_moe_mma_wide": (_I32, [_P, _P, _I32, _P, _P, _P, _P, _P, _I64, _I64, _I32, _I32, _I32, _P, _P, _P, _P,
                                    _P, _I32, _P, _I32, _I32, _F32, _I32, _P]),
    "seventy_fp8_block_gemm_workspace": (_I64, [_I32, _I32, _I32]),
    "seventy_fp8_block_gemm": (_I32, [_P, _I32, _P, _P, _P, _P, _I32, _I32, _I32, _I32, _I32, _I32, _I32, _P, _I64,
                                      _P, _P, _I32, _F32, _I32, _P]),
    "seventy_fp8_block_dequantize": (_I32, [_P, _P, _P, _I32, _I32, _I32, _I32, _P]),
    "seventy_nano_streams": (_I32, [_P, _I32, _I32, _I32, _P, _I64, _P, _P, _P, _P, _P, _P, _P, _P, _F32, _P, _P]),
    "seventy_nano_streams_workspace": (_I64, []),
    "seventy_layer_norm": (_I32, [_P, _I64, _P, _I64, _P, _P, _I32, _I32, _F32, _P]),
    "seventy_penalty_counts": (_I32, [_P, _I64, _P, _P, _I64, _I32, _P, _I64, _I32, _P, _I32, _I32, _I32, _I32, _P]),
    "seventy_scale_act_f16": (_I32, [_P, _P, _I64, _I32, _I64, _P, _I32, _F32, _P]),
    "seventy_ar_nano_streams": (_I32, [_P, _P, _I32, _I32, _P, _I32, _P, _P, _P, _P, _P, _P, _P, _P, _F32, _P]),
    "seventy_ar_nano_streams_latent": (_I32, [_P, _P, _I32, _I32, _P, _I32, _P, _P, _P, _P, _P, _P, _I32, _P, _P,
                                              _F32, _F32, _P]),
    "seventy_vocab_radix_hist": (_I32, [_P, _P, _I64, _I32, _I32, _P, _P, _P, _I32, _P, _P]),
    "seventy_nucleus_floor": (_I32, [_P, _P, _I64, _I32, _I32, _P, _P, _P, _P, _I64, _I32, _F32, _P]),
    "seventy_nucleus_held": (_I32, [_P, _P, _P, _P, _P, _P, _P, _P, _I64, _I32, _I32, _P]),
    "seventy_nucleus_select": (_I32, [_P, _P, _P, _P, _I32, _I32, _P, _P, _P, _P, _P, _P, _I32, _F32, _P]),
    "seventy_dense_attention": (_I32, [_P, _P, _P, _P, _P, _I32, _I32, _I32, _I32, _I32, _F32, _P]),
    "seventy_embed_rows": (_I32, [_P, _P, _P, _I64, _I64, _I32, _I32, _P]),
    "seventy_hadamard_rows": (_I32, [_P, _I64, _P, _I64, _P, _I64, _I32, _I32, _I32, _P]),
    "seventy_top_merge": (_I32, [_P, _P, _P, _P, _I32, _I32, _I32, _P]),
    "seventy_argmax_rows": (_I32, [_P, _P, _I64, _I32, _I32, _I32, _P]),
    "seventy_dense_rows": (_I32, [_P, _I64, _P, _I64, _P, _I32, _I32, _I32, _I32, _P]),
    "seventy_step_rows": (_I32, [_P, _P, _P, _I32, _I32, _I64, _P, _I32, _I32, _P, _P, _P, _P, _P, _P, _P]),
    "seventy_dense_gemm_x": (_I32, [_P, _I32, _P, _I32, _P, _I32, _I32, _I32, _I32, _I32, _I32, _P, _I64, _P, _I32,
                                    _P]),
    "seventy_dense_gemm_wk_group": (_I32, [_I32, _P, _I32, _I32, _P]),
    "seventy_fp8_block_gemm_add": (_I32, [_P, _P, _P, _P, _P, _P, _I32, _I32, _I32, _I32, _I32, _I32, _I32, _P,
                                          _I64, _P, _P, _I32, _F32, _I32, _P]),
    "seventy_fp8_block_gemm_group": (_I32, [_I32, _P, _P, _P, _I32, _I32, _I32, _P]),
    "seventy_dsa_select_sampled": (_I32, [_P, _I32, _P, _I64, _P, _P, _P, _I32, _P, _P, _P, _P, _P, _P, _I32, _P,
                                          _P, _I32, _I32, _I32, _I32, _I32, _I32, _I32, _P]),
    "seventy_dsa_attention_narrow": (_I32, [_P, _P, _P, _P, _P, _P, _P, _I32, _P, _I32, _P, _I32, _I32, _I32, _I32,
                                            _I32, _F32, _P]),
    "seventy_prefill_hd128_workspace": (_I64, [_I32, _I32, _I32]),
    "seventy_prefill_hd128": (_I32, [_P, _P, _P, _P, _P, _P, _I32, _P, _I32, _I32, _P, _I32, _P, _I32, _P, _I32,
                                     _P, _P, _I32, _I32, _I32, _I32, _F32, _P, _P, _I32, _I32, _P, _I64, _P]),
    "seventy_ar_gather": (_I32, [_P, _P, _P, _I64, _I64, _P]),
    "seventy_ar_gather_max_bytes": (_I64, []),
    "seventy_vit_residual_ln": (_I32, [_P, _I64, _P, _I64, _P, _P, _P, _P, _I64, _I32, _I32, _F32, _P]),
    "seventy_vit_rope_qkv": (_I32, [_P, _P, _P, _P, _I64, _P, _P, _I64, _I32, _I32, _I32, _I64, _I64, _P]),
}


class KernelError(RuntimeError):
    pass


_lib: ctypes.CDLL | None = None
_path: Path | None = None
_error: KernelError | None = None


def candidates() -> list[Path]:
    """Places to look for the library, in order: SEVENTY_KERNELS_LIB, the package folder, then sys.path."""
    override = os.environ.get("SEVENTY_KERNELS_LIB")
    if override:
        return [Path(override)]
    found = [Path(__file__).resolve().parent.parent / "_lib" / LIB_NAME]
    found += [Path(entry) / "seventy" / "_lib" / LIB_NAME for entry in sys.path if entry]
    return found


def lib() -> ctypes.CDLL:
    global _lib, _path, _error
    if _lib is not None:
        return _lib
    if _error is not None:
        raise _error
    for path in candidates():
        if path.is_file():
            handle = ctypes.CDLL(str(path))
            missing = [name for name in SIGNATURES if not hasattr(handle, name)]
            if missing:
                _error = KernelError(f"{path} is from another version of seventy (it has no {missing[0]}); "
                                     "rebuild it or reinstall seventy")
                raise _error
            for name, (restype, argtypes) in SIGNATURES.items():
                fn = getattr(handle, name)
                fn.restype = restype
                fn.argtypes = argtypes
            version = handle.seventy_abi_version()
            if version != ABI_VERSION:
                _error = KernelError(f"{path} has kernel ABI {version}, this seventy needs {ABI_VERSION}; rebuild it")
                raise _error
            _lib, _path = handle, path
            return handle
    _error = KernelError(
        f"{LIB_NAME} not found (looked in: {', '.join(str(p.parent) for p in candidates()[:2])}). "
        "Install a seventy wheel, or build the kernels (see docs/DEVELOPING.md)."
    )
    raise _error


def available() -> bool:
    try:
        lib()
        return True
    except (KernelError, OSError):
        return False


def path() -> Path | None:
    return _path if available() else None


def check(name: str, code: int) -> None:
    if code:
        text = lib().seventy_error_string(code).decode()
        raise KernelError(f"{name} failed: {text} (code {code})")
