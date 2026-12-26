"""A Qwen4-Exp model keeps no tensor of a step after the step: Qwen4ExpTextModel.forward passes its captured tensors
to the layer loop only. Before, the model kept the dict of the last step's captured tensors (_tap_into), so on one GPU
with the MTP drafter the step's FP32 streams (335,544,320 bytes for Qwen3.8 Flash-Next at 8192 rows) stayed allocated
until the next prompt step: through the MTP layer's pass of the step and in the memory that the engine's profile
keeps (profile_kept)."""

import gc
import weakref
from types import SimpleNamespace

import torch

from seventy.model import qwen4_exp
from seventy.model.qwen4_exp import STREAMS, Qwen4ExpTextModel


def _model(hidden: int, hc: int, layers: int) -> Qwen4ExpTextModel:
    """A model with stand-ins for its parts (embedding, layers, final mix, head) on the CPU: forward runs its own
    code between them."""
    model = object.__new__(Qwen4ExpTextModel)
    model.cfg = SimpleNamespace(exp=SimpleNamespace(hc_count=hc), mrope_section=None)
    model.inv_freq = torch.ones(2)
    model.rope_scale = 1.0
    model.loop = None
    model.tap = False
    model.gdn_params = None
    model.layers = [SimpleNamespace() for _ in range(layers)]
    model.dtype = torch.float32
    model.embed_tokens = lambda ids: torch.ones(ids.shape[0], hidden)
    model._exp_layer = lambda i, ci, h, *run: h + 1.0
    model.mixer = lambda h: (h[:, :hidden], None)
    model.logits = lambda x, host=False: x
    return model


def test_a_step_leaves_no_captured_tensor_on_the_model(monkeypatch):
    """After forward with the MTP drafter's capture (STREAMS) on the replicated path, the model holds no reference to
    the step's captured dict: once the caller drops the returned dict, its streams are freed."""
    monkeypatch.setattr(qwen4_exp.ops, "rotary_cos_sin", lambda positions, inv_freq, section: (torch.ones(1),
                                                                                                 torch.ones(1)))
    monkeypatch.setattr(qwen4_exp.ops, "kv_slots", lambda *a: torch.zeros(4, dtype=torch.long))
    model = _model(hidden=8, hc=2, layers=3)
    step = SimpleNamespace(token_ids=torch.zeros(4, dtype=torch.long), embeds={}, positions=torch.zeros(3, 4),
                           query_start=[0, 4], context_lens=[0], block_tables=None, block_size=16,
                           logit_rows=torch.arange(4), all_logits=False)
    cache = SimpleNamespace(positions=torch.zeros(16, 3))
    logits, captured = model.forward(step, cache, capture=(STREAMS,))
    assert STREAMS in captured and logits.shape == (4, 8)
    streams = weakref.ref(captured[STREAMS])
    del captured
    gc.collect()
    assert streams() is None
    assert getattr(model, "_tap_into", None) is None
