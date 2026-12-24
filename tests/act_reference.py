"""The gated expert activations of csrc/cpu/act_math.h (SwiGLU, SiTU-GLU with their exp and tanh) in NumPy float32,
operation by operation, as the reference bits of the CPU kernels and the GPU expert pool. NumPy's float32 products,
quotients and sums round once, as the C and CUDA code; fma rounds the exact a b + c once (fma32)."""

import numpy as np

F32 = np.float32


def _c(text: str) -> np.float32:
    """A float32 constant of act_math.h, written as a hexadecimal float."""
    return F32(float.fromhex(text))


def fma32(a, b, c) -> np.ndarray:
    """a b + c of float32 values, rounded once to float32 (to nearest, ties to even): the exact product in float64,
    the sum as float64 value plus error (two-sum), and the tie of a float64 value halfway between two float32 values
    broken by the error's sign."""
    a64, b64, c64 = (np.asarray(v, dtype=F32).astype(np.float64) for v in (a, b, c))
    s = a64 * b64
    hi = s + c64
    bb = hi - s
    lo = (s - (hi - bb)) + (c64 - bb)
    r = hi.astype(F32)
    diff = hi - r.astype(np.float64)
    other = np.nextafter(r, np.where(diff > 0, F32(np.inf), F32(-np.inf)).astype(F32))
    gap = np.abs(other.astype(np.float64) - r.astype(np.float64))
    beyond = (diff != 0) & (2 * np.abs(diff) == gap) & (lo != 0) & (np.sign(lo) == np.sign(diff))
    return np.where(beyond, other, r).astype(F32)


def _pow2(e: np.ndarray) -> np.ndarray:
    return ((np.clip(e, -126, 127) + 127).astype(np.uint32) << 23).view(F32)


def exp(x: np.ndarray) -> np.ndarray:
    """seventy_act::exp."""
    x = np.asarray(x, dtype=F32)
    k = (fma32(x, _c("0x1.715476p+0"), _c("0x1.8p+23")) - _c("0x1.8p+23")).astype(F32)
    r = fma32(k, -_c("0x1.62e400p-1"), x)
    r = fma32(k, -_c("0x1.7f7d1cp-20"), r)
    p = np.full_like(x, _c("0x1.a01a02p-13"))
    for c in ("0x1.6c16c2p-10", "0x1.111112p-7", "0x1.555556p-5", "0x1.555556p-3", "0x1.0p-1", "0x1.0p+0",
              "0x1.0p+0"):
        p = fma32(p, r, _c(c))
    e = np.clip(np.nan_to_num(k), -1000, 1000).astype(np.int32)
    h = np.trunc(e / 2).astype(np.int32)
    split = (e < -126) | (e > 127)
    out = np.where(split, (p * _pow2(h)) * _pow2(e - h), p * _pow2(e))
    out = np.where(x > _c("0x1.62e430p+6"), F32(np.inf), out)
    out = np.where(x < -_c("0x1.9fe368p+6"), F32(0.0), out)
    return np.where(np.isnan(x), x, out).astype(F32)


def tanh(x: np.ndarray) -> np.ndarray:
    """seventy_act::tanh."""
    x = np.asarray(x, dtype=F32)
    a = np.abs(x)
    a2 = a * a
    p = np.full_like(x, -_c("0x1.f57d78p-13"))
    for c in ("0x1.355824p-11", "-0x1.7da364p-10", "0x1.d6d3d0p-9", "-0x1.226e36p-7", "0x1.664f48p-6",
              "-0x1.ba1ba2p-5", "0x1.111112p-3", "-0x1.555556p-2"):
        p = fma32(p, a2, F32(float.fromhex(c)))
    small = fma32(p * a2, a, a)
    big = F32(1.0) - F32(2.0) / (exp(a + a) + F32(1.0))
    return np.copysign(np.where(a < F32(0.6), small, big), x).astype(F32)


def gated(g, u, scale, act: int, mode: int, gate_cap: float = 1.0, up_cap: float = 1.0) -> np.ndarray:
    """The FP16 bits (uint16) of the hidden values of gated_value (csrc/cpu/cpu_experts.cpp) for float32 gate and up
    products g, u and scale factors: act 1 SwiGLU, 2 SiTU-GLU; mode 0 rounds the scaled products to FP16 first. A NaN
    result is the quiet NaN 0x7FC00000 (FP16 0x7E00)."""
    with np.errstate(all="ignore"):
        g, u, scale = (np.asarray(v, dtype=F32) for v in (g, u, scale))
        gs, us = g * scale, u * scale
        if mode == 0:
            gs, us = gs.astype(np.float16).astype(F32), us.astype(np.float16).astype(F32)
        if act == 1:
            v = (gs / (F32(1.0) + exp(-gs))) * us
        else:
            gc, uc = F32(gate_cap), F32(up_cap)
            v = ((gc * tanh(gs / gc)) / (F32(1.0) + exp(-gs))) * uc * tanh(us / uc)
        v = np.where(np.isnan(v), np.array([0x7FC00000], dtype=np.uint32).view(F32)[0], v)
        return v.astype(F32).astype(np.float16).view(np.uint16)


def gated_inputs(mode: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(g, u, scale) float32: every finite FP16 value as g (mode 0) or random FP32 products of up to 2^7 (mode 1),
    random u of the same kind, the scale factor 1 for the first half and random factors in [0.25, 4) after it."""
    rng = np.random.default_rng(seed)
    if mode == 0:
        bits = np.arange(65536, dtype=np.uint16)
        g = bits.view(np.float16)[np.isfinite(bits.view(np.float16))].astype(F32)
        u = rng.permutation(g)
    else:
        n = 65536
        g = (rng.standard_normal(n) * np.exp2(rng.integers(-12, 7, n))).astype(F32)
        u = (rng.standard_normal(n) * np.exp2(rng.integers(-12, 7, n))).astype(F32)
    scale = np.ones_like(g)
    half = g.size // 2
    scale[half:] = rng.uniform(0.25, 4.0, g.size - half).astype(F32)
    return g, u, scale
