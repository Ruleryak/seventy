"""Layers that cannot take their kernel on a GPU say so at load (seventy.fallbacks: the load, the profile run and the
graph captures run every path) instead of running PyTorch operations without a message: SwiGLU inputs of any shape take
the kernel (an odd number of gate values is reported); Mistral 5 Nano's DSA layers report an indexer of another shape
than the DSA kernels take; the whole-vocabulary sampling steps and the drafter walks report the shapes and types that
their kernels do not take. On the CPU with stand-ins: a tensor that says it is on a GPU and a recording kernel."""

import torch

from seventy import fallbacks, ops


class OnGpu(torch.Tensor):
    """A CPU tensor that says it is on a GPU (the dispatch of seventy.ops reads is_cuda)."""

    @property
    def is_cuda(self):
        return True


def test_swiglu_inputs_of_any_shape_take_the_kernel_and_an_odd_width_is_reported(monkeypatch):
    calls = []

    def kernel(gate_up):
        calls.append((tuple(gate_up.shape), gate_up.is_contiguous()))
        return ops.reference.silu_mul(torch.Tensor(gate_up))

    monkeypatch.setattr(ops.kernels, "silu_mul", kernel)
    monkeypatch.setattr(ops, "kernels_available", lambda: True)
    fallbacks.taken()
    x = (torch.randn(3, 5, 128) * 4).half()
    got = ops.silu_mul(x.as_subclass(OnGpu))
    assert calls == [((15, 128), True)]
    assert torch.equal(torch.Tensor(got), ops.reference.silu_mul(x)) and tuple(got.shape) == (3, 5, 64)
    wide = (torch.randn(7, 136) * 4).half()[:, 8:]
    ops.silu_mul(wide.as_subclass(OnGpu))
    assert calls[-1] == ((7, 128), True)
    assert fallbacks.taken() == []
    odd = (torch.randn(4, 66) * 4).half()
    assert torch.equal(torch.Tensor(ops.silu_mul(odd.as_subclass(OnGpu))), ops.reference.silu_mul(odd))
    assert len(calls) == 2
    assert fallbacks.taken() == ["SwiGLU layers of 33 gate values (an odd number; the kernel takes even numbers) use "
                                 "PyTorch operations, which are slower"]


def test_a_dsa_indexer_of_another_shape_is_reported(monkeypatch):
    from seventy.model import nemochonk

    fallbacks.taken()
    nemochonk.dsa_path_note(4, 128)
    assert fallbacks.taken() == []
    nemochonk.dsa_path_note(8, 128)
    assert fallbacks.taken() == ["the DSA layers have an indexer of 8 heads of 128 values, and the DSA kernels take 4 "
                                 "heads of 128: these layers use PyTorch operations, which are much slower"]
    monkeypatch.setattr(nemochonk, "DSA_KERNELS", False)
    nemochonk.dsa_path_note(4, 128)
    assert fallbacks.taken() == ["SEVENTY_NANO_DSA=0: the DSA layers use PyTorch operations, which are much slower"]


def test_whole_vocabulary_steps_report_what_the_kernels_do_not_take(monkeypatch):
    from seventy.engine import spec

    monkeypatch.setattr(ops, "kernels_available", lambda: True)
    fallbacks.taken()
    logits = torch.zeros(2, 5000).as_subclass(OnGpu)
    assert spec.vocab_kernels(logits) and spec.vocab_kernels(logits, 64)
    assert fallbacks.taken() == []
    assert not spec.vocab_kernels(torch.zeros(2, 5000).half().as_subclass(OnGpu))
    assert not spec.vocab_kernels(torch.zeros(5000, 2).t().as_subclass(OnGpu))
    assert not spec.vocab_kernels(logits, 65)
    assert not spec.vocab_kernels(torch.zeros(1, 4096 * 1024 + 1).as_subclass(OnGpu))
    assert not spec.vocab_kernels(torch.zeros(2, 5000))
    monkeypatch.setattr(spec, "FULL_KERNELS", False)
    assert not spec.vocab_kernels(logits)
    lead = "whole-vocabulary sampling steps with "
    tail = " use PyTorch operations, which are slower"
    assert fallbacks.taken() == [
        lead + "logits in torch.float16 with stride 1 (the kernels take FP32 with stride 1)" + tail,
        lead + "logits in torch.float32 with stride 2 (the kernels take FP32 with stride 1)" + tail,
        lead + "65 candidates per draft position (the kernels take up to 64)" + tail,
        lead + "a vocabulary shard of 4194305 tokens (the kernels take up to 4194304)" + tail,
        lead + "SEVENTY_SPEC_FULL_VOCAB_KERNELS=0" + tail]


def test_drafter_walks_report_what_their_kernels_do_not_take(monkeypatch):
    from seventy.model.dflash2 import walk_on_kernel

    fallbacks.taken()
    assert walk_on_kernel("DFlash2", 32, torch.float16, 1024, 32, 1024)
    assert walk_on_kernel("DSpark", 8, torch.float16, 256, 2, 256)
    assert fallbacks.taken() == []
    assert not walk_on_kernel("DFlash2", 33, torch.float16, 512, 32, 1024)
    assert not walk_on_kernel("DFlash2", 8, torch.float32, 512, 32, 1024)
    assert not walk_on_kernel("DFlash2", 8, torch.float16, 1056, 32, 1024)
    assert not walk_on_kernel("DSpark", 8, torch.float16, 255, 2, 256)
    monkeypatch.setenv("SEVENTY_DRAFTER_WALK", "torch")
    assert not walk_on_kernel("DSpark", 8, torch.float16, 256, 2, 256)
    tail = " uses PyTorch operations, which are slower"
    assert fallbacks.taken() == [
        "the DFlash2 drafter's walk with 33 candidates per draft position (the kernel takes up to 32)" + tail,
        "the DFlash2 drafter's walk with factors in torch.float32 (the kernel takes FP16)" + tail,
        "the DFlash2 drafter's walk with factors of rank 1056 (the kernel takes multiples of 32 up to 1024)" + tail,
        "the DSpark drafter's walk with factors of rank 255 (the kernel takes multiples of 2 up to 256)" + tail,
        "the DSpark drafter's walk with SEVENTY_DRAFTER_WALK=torch" + tail]


def test_without_the_kernel_library_the_gpu_paths_take_pytorch(monkeypatch):
    """A CUDA tensor on a host whose kernel library did not load: SwiGLU and the whole-vocabulary steps take the
    PyTorch operations (as before), not a kernel call that fails."""
    from seventy.engine import spec

    def no_kernel(*a, **k):
        raise AssertionError("a kernel was called without the kernel library")

    monkeypatch.setattr(ops, "kernels_available", lambda: False)
    monkeypatch.setattr(ops.kernels, "silu_mul", no_kernel)
    x = (torch.randn(3, 128) * 4).half()
    assert torch.equal(torch.Tensor(ops.silu_mul(x.as_subclass(OnGpu))), ops.reference.silu_mul(x))
    logits = torch.randn(2, 4096).as_subclass(OnGpu)
    assert spec.vocab_kernels(logits) is False
