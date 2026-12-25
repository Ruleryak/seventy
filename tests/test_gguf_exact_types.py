"""Every GGUF block type that seventy reads has the exact kernel (csrc/gguf_gemv.cu: FP16 activations, FP32 sums), so
no layer of a GGUF model falls back to llama.cpp's int8 products (activations rounded to 8 bits) or, for routed
experts, to the slower FP32 kernel and FP16 weights in prompt steps. Q4_0, Q4_1 and Q5_1 had no exact kernel. Rows
that the kernel does not take (not a multiple of 64 values) are reported with their path (kernels.gguf_exact). NVFP4
blocks (Inkling 2 experts) load as NVFP4 stacks for the NVFP4 kernels. The types of gguf.TABLE_TYPES are not weights
(the reader refuses them outside their tables)."""

import pytest

from seventy import fallbacks, gguf
from seventy.ops import kernels_available

needs_lib = pytest.mark.skipif(not kernels_available(), reason="needs the kernel library (SEVENTY_KERNELS_LIB)")


@needs_lib
def test_every_block_type_has_the_exact_kernel():
    from seventy.ops import kernels

    blocks = [kind for kind in gguf.BLOCKS if kind not in gguf.FLOAT_TYPES + ("NVFP4", *gguf.TABLE_TYPES)]
    assert {"Q4_0", "Q4_1", "Q5_1", "Q5_0", "Q8_0", "Q4_K", "IQ1_S", "MXFP4"} <= set(blocks)
    for k in (64, 320, 4096):
        missing = [kind for kind in blocks if k % gguf.BLOCKS[kind][0] == 0 and not kernels.gguf_gemv_fits(kind, k)]
        assert missing == [], k


@needs_lib
def test_rows_the_exact_kernel_does_not_take_are_reported(capsys):
    from seventy.ops import kernels

    fallbacks.taken()
    assert kernels.gguf_exact("Q4_0", 4096, "routed experts", "the slower path")
    assert not kernels.gguf_exact("Q4_0", 4128, "routed experts", "the slower path")
    assert fallbacks.taken() == ["routed experts in GGUF Q4_0: rows of 4128 values (the exact kernel takes multiples "
                                 "of 64); the slower path"]
