"""MXFP8 weights that the FP8 block GEMM does not take (latent_moe.block_linear: a row whose nonzero blocks are more
than 14 binades apart) load in FP16 and say so with the module (seventy.fallbacks); values that FP16 does not hold
are reported too. The shipped Mistral 5 Nano checkpoint has no such module (112 MXFP8 modules, rows at most 7 binades
apart). On the CPU with a stand-in checkpoint."""

import torch

from seventy import fallbacks
from seventy.model import latent_moe


class MxCheckpoint:
    """One "mxfp8" module: E4M3 codes 1.0 everywhere with one exponent byte per block of 32 values."""

    def __init__(self, exponents: torch.Tensor):
        self.exponents = exponents.to(torch.uint8)

    def kind(self, module):
        return "mxfp8"

    def mxfp8_blocks(self, module, rows=None, cols=None):
        n, blocks = self.exponents.shape
        codes = torch.ones(n, 32 * blocks).to(torch.float8_e4m3fn).view(torch.uint8)
        return codes, self.exponents

    def linear_part(self, module, rows=None, cols=None):
        codes, exps = self.mxfp8_blocks(module)
        values = codes.view(torch.float8_e4m3fn).float()
        return (values.view(values.shape[0], -1, 32) * torch.exp2(exps.float() - 127)[..., None]).view(values.shape)


def test_a_row_of_wide_spread_blocks_loads_in_fp16_and_says_so():
    fallbacks.taken()
    fits = torch.full((32, 2), 127)
    fits[:, 1] = 127 - 14
    assert latent_moe.block_linear(MxCheckpoint(fits), "layers.0.shared.w1", "cpu").weight is not None
    assert fallbacks.taken() == []
    wide = fits.clone()
    wide[3, 1] = 127 - 15
    lin = latent_moe.block_linear(MxCheckpoint(wide), "layers.0.shared.w1", "cpu")
    assert isinstance(lin.weight, latent_moe.DenseFP16)
    assert fallbacks.taken() == [latent_moe.MXFP8_IN_FP16 + ": layers.0.shared.w1"]
    tiny = fits.clone()
    tiny[0, 1] = 127 - 30
    tiny[:, 0] = 127 - 10
    latent_moe.block_linear(MxCheckpoint(tiny), "layers.1.shared.w2", "cpu")
    assert fallbacks.taken() == [latent_moe.MXFP8_IN_FP16 + ": layers.1.shared.w2",
                                 latent_moe.FP16_ROUNDS + ": layers.1.shared.w2"]
