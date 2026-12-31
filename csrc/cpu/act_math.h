/*
 * The activations of the gated experts (SwiGLU, SiTU-GLU) with the same bits on the host (csrc/cpu/cpu_experts.cpp)
 * and on the GPU (the expert pool, csrc/expert_pool.cu). Both compile this one source: IEEE single-precision
 * operations in a fixed order, each product, quotient and sum rounded on its own (mul, div and add: the compilers do
 * not fuse them into other operations), and fused multiply-adds only where fma is written.
 *
 * exp(x): x = k ln2 + r with k = round(x / ln2) and |r| <= ln2 / 2 (ln2 in a high and a low part), the Taylor
 * polynomial of degree 7 of e^r (Horner), times 2^k (in two steps when 2^k is not a normal value). tanh(x): of
 * a = |x|, for a < 0.6 the odd Taylor polynomial of degree 19, else 1 - 2 / (exp(2 a) + 1); then the sign of x
 * (tanh(-0) = -0). Measured against FP64: exp within 0.91 and tanh within 1.37 units in the last place; NaN gives
 * NaN. The activations give every NaN as the quiet NaN 0x7FC00000 (FP16 0x7E00 on both sides): the hardware's NaN
 * of an invalid operation (0 inf) differs between x86 and the GPU.
 */
#pragma once

#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#define SEVENTY_ACT __host__ __device__ __forceinline__
#else
#define SEVENTY_ACT inline
#endif

namespace seventy_act {

SEVENTY_ACT float mul(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fmul_rn(a, b);
#else
    float v = a * b;
    __asm__("" : "+x"(v));
    return v;
#endif
}

SEVENTY_ACT float div(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fdiv_rn(a, b);
#else
    float v = a / b;
    __asm__("" : "+x"(v));
    return v;
#endif
}

SEVENTY_ACT float add(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fadd_rn(a, b);
#else
    float v = a + b;
    __asm__("" : "+x"(v));
    return v;
#endif
}

SEVENTY_ACT float fma(float a, float b, float c) {
#if defined(__CUDA_ARCH__)
    return __fmaf_rn(a, b, c);
#else
    return __builtin_fmaf(a, b, c);
#endif
}

SEVENTY_ACT float from_bits(uint32_t b) {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(b);
#else
    float v;
    std::memcpy(&v, &b, sizeof(v));
    return v;
#endif
}

SEVENTY_ACT uint32_t to_bits(float v) {
#if defined(__CUDA_ARCH__)
    return __float_as_uint(v);
#else
    uint32_t b;
    std::memcpy(&b, &v, sizeof(b));
    return b;
#endif
}

/* 2^e for e in [-126, 127]. */
SEVENTY_ACT float pow2i(int e) { return from_bits(static_cast<uint32_t>(e + 127) << 23); }

SEVENTY_ACT float exp(float x) {
    if (x != x) return x;
    if (x > 0x1.62e430p+6f) return from_bits(0x7f800000u);
    if (x < -0x1.9fe368p+6f) return 0.0f;
    const float k = add(fma(x, 0x1.715476p+0f, 0x1.8p+23f), -0x1.8p+23f);
    float r = fma(k, -0x1.62e400p-1f, x);
    r = fma(k, -0x1.7f7d1cp-20f, r);
    float p = 0x1.a01a02p-13f;
    p = fma(p, r, 0x1.6c16c2p-10f);
    p = fma(p, r, 0x1.111112p-7f);
    p = fma(p, r, 0x1.555556p-5f);
    p = fma(p, r, 0x1.555556p-3f);
    p = fma(p, r, 0.5f);
    p = fma(p, r, 1.0f);
    p = fma(p, r, 1.0f);
    const int e = static_cast<int>(k);
    if (e < -126 || e > 127) {
        const int h = e / 2;
        return mul(mul(p, pow2i(h)), pow2i(e - h));
    }
    return mul(p, pow2i(e));
}

SEVENTY_ACT float tanh(float x) {
    const uint32_t sign = to_bits(x) & 0x80000000u;
    const float a = from_bits(to_bits(x) & 0x7fffffffu);
    float t;
    if (a < 0.6f) {
        const float a2 = mul(a, a);
        float p = -0x1.f57d78p-13f;
        p = fma(p, a2, 0x1.355824p-11f);
        p = fma(p, a2, -0x1.7da364p-10f);
        p = fma(p, a2, 0x1.d6d3d0p-9f);
        p = fma(p, a2, -0x1.226e36p-7f);
        p = fma(p, a2, 0x1.664f48p-6f);
        p = fma(p, a2, -0x1.ba1ba2p-5f);
        p = fma(p, a2, 0x1.111112p-3f);
        p = fma(p, a2, -0x1.555556p-2f);
        t = fma(mul(p, a2), a, a);
    } else {
        t = add(1.0f, -div(2.0f, add(exp(add(a, a)), 1.0f)));
    }
    return from_bits(to_bits(t) | sign);
}

/* The clamped squared ReLU of the latent MoE (Nano): relu(clamp tanh(v / clamp))^2, or relu(v)^2 without a clamp
   (clamp 0; inv_clamp: the host's 1 / clamp). The tanh is the formula of the GPU path's tanh_fast (csrc/common.cuh)
   with the exp above: for |u| < 1/4 the odd polynomial of degree 7 (fused multiply-adds), else
   1 - 2 / (exp(2 |u|) + 1) with the sign of u. NaN gives 0. */
SEVENTY_ACT float relu2_clamp(float v, float clamp, float inv_clamp) {
    float c = v;
    if (clamp > 0.0f) {
        const float u = mul(v, inv_clamp);
        const float a = from_bits(to_bits(u) & 0x7fffffffu);
        float t;
        if (a < 0.25f) {
            const float u2 = mul(u, u);
            t = mul(u, fma(u2, fma(u2, fma(u2, -0.053968254f, 0.133333333f), -0.333333333f), 1.0f));
        } else {
            t = from_bits(to_bits(add(1.0f, -div(2.0f, add(exp(add(a, a)), 1.0f)))) | (to_bits(u) & 0x80000000u));
        }
        c = mul(clamp, t);
    }
    const float r = c > 0.0f ? c : 0.0f;
    return mul(r, r);
}

/* The sum of the 16 lane sums v of a LoRA shrink (u_j = x A_j: lane l adds x_i a_ji for i = l mod 16 in the order of
   i with fused multiply-adds), in the order of the host (csrc/cpu/cpu_experts.cpp) and of the GPU expert pool
   (csrc/lora_pool.cu): v[l] + v[l + s] for s = 8, 4, 2, 1. Changes v. */
SEVENTY_ACT float lane_sum16(float *v) {
    for (int s = 8; s > 0; s >>= 1)
        for (int l = 0; l < s; l++) v[l] = add(v[l], v[l + s]);
    return v[0];
}

/* v, with any NaN as the quiet NaN 0x7FC00000. */
SEVENTY_ACT float canonical_nan(float v) { return v != v ? from_bits(0x7fc00000u) : v; }

/* SwiGLU: silu(g) u = g / (1 + exp(-g)) u. */
SEVENTY_ACT float swiglu(float g, float u) { return canonical_nan(mul(div(g, add(1.0f, exp(-g))), u)); }

/* SiTU-GLU: gate_cap tanh(g / gate_cap) / (1 + exp(-g)) up_cap tanh(u / up_cap), from left to right. */
SEVENTY_ACT float situ(float g, float u, float gate_cap, float up_cap) {
    const float a = div(mul(gate_cap, tanh(div(g, gate_cap))), add(1.0f, exp(-g)));
    return canonical_nan(mul(mul(a, up_cap), tanh(div(u, up_cap))));
}

}  // namespace seventy_act
