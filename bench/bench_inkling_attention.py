"""Time the Inkling 2 attention kernels (seventy.ops.inkling) at the shapes of Inkling-2-Mini on one GPU (24 query
heads, 8 KV heads of 128, INT8 KV), and the Qwen verify attention (24 query heads, 4 KV heads of 256: about the same
KV bytes per token) at the same contexts. Each time is the mean of CUDA-graph replays of 20 calls.

Usage: python bench/bench_inkling_attention.py [--contexts 2048,32768,131072] [--seqs 1,4,8] [--prefill]
"""

from __future__ import annotations

import argparse
import math

import torch

from seventy.ops import inkling as K
from seventy.ops import kernels

HQ, HKV, D, REL, BS = 24, 8, 128, 16, 16
QWEN_HKV, QWEN_D = 4, 256
WINDOW, RING = 1024, 1088


def graph_time(fn, calls: int = 20, replays: int = 10) -> float:
    """Microseconds per call of fn, from CUDA-graph replays of `calls` calls."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(calls):
            fn()
    graph.replay()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(replays):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000 / (replays * calls)


def kv_bytes(tokens: int, hkv: int, d: int) -> int:
    """Bytes of keys, values and their scales for tokens tokens."""
    return tokens * hkv * (2 * d + 8)


def paged(seqs: int, ctx: int, hkv: int, d: int):
    per = -(-ctx // BS)
    blocks = per * seqs + 1
    k = torch.randint(-127, 127, (blocks, BS, hkv, d), dtype=torch.int8, device="cuda")
    v = torch.randint(-127, 127, (blocks, BS, hkv, d), dtype=torch.int8, device="cuda")
    ks = torch.rand(blocks, BS, hkv, device="cuda") * 0.1
    vs = torch.rand(blocks, BS, hkv, device="cuda") * 0.02
    tables = torch.arange(per * seqs, dtype=torch.int32, device="cuda").view(seqs, per)
    return k, v, ks, vs, tables


def inkling_inputs(seqs: int, tokens: int):
    t = seqs * tokens
    q = (torch.randn(t, HQ, D, device="cuda") * 1.5).half()
    rel = torch.randn(t, HQ, REL, device="cuda")
    proj_t = torch.randn(WINDOW, REL, device="cuda") * 0.3
    side = torch.randn(t, HQ * D + HQ, device="cuda").half()
    qs = torch.arange(seqs + 1, dtype=torch.int32, device="cuda") * tokens
    return q, rel, proj_t, side[:, : HQ * D], side[:, HQ * D :], qs


def bench_attention(contexts: list[int], seq_counts: list[int]) -> None:
    print("attention, one layer: microseconds, and GB/s of KV read (keys, values, scales)")
    print(f"{'kind':8s} {'tokens':>6s} {'seqs':>4s} {'ctx':>7s} | {'inkling global':>18s} | {'qwen verify':>18s} | "
          f"{'inkling local':>18s}")
    for tokens in (1, 8):
        for seqs in seq_counts:
            for ctx in contexts:
                total = ctx + tokens
                q, rel, proj_t, gate, sink, qs = inkling_inputs(seqs, tokens)
                cl = torch.full((seqs,), ctx, dtype=torch.int32, device="cuda")
                k, v, ks, vs, tables = paged(seqs, total, HKV, D)
                scale = 1 / math.sqrt(D)
                us_g = graph_time(lambda: K.attention(q, k, v, ks, vs, qs, cl, tokens, scale, rel, proj_t, sink, gate,
                                                      0, block_tables=tables))
                gb_g = seqs * kv_bytes(total, HKV, D) / us_g / 1e3
                del k, v, ks, vs
                k, v, ks, vs, tables = paged(seqs, total, QWEN_HKV, QWEN_D)
                qq = torch.randn(seqs * tokens, HQ, QWEN_D, device="cuda").half()
                qkv = torch.randn(seqs * tokens, 2 * HQ * QWEN_D + 2 * QWEN_HKV * QWEN_D, device="cuda").half()
                us_q = graph_time(lambda: kernels.verify_attention(qq, qkv, k, v, tables, qs, cl, tokens,
                                                                   1 / math.sqrt(QWEN_D), ks, vs))
                gb_q = seqs * kv_bytes(total, QWEN_HKV, QWEN_D) / us_q / 1e3
                del k, v, ks, vs, qq, qkv
                rk = torch.randint(-127, 127, (seqs + 1, RING, HKV, D), dtype=torch.int8, device="cuda")
                rv = torch.randint(-127, 127, (seqs + 1, RING, HKV, D), dtype=torch.int8, device="cuda")
                rks = torch.rand(seqs + 1, RING, HKV, device="cuda") * 0.1
                rvs = torch.rand(seqs + 1, RING, HKV, device="cuda") * 0.02
                slots = torch.arange(seqs, dtype=torch.int32, device="cuda")
                us_l = graph_time(lambda: K.attention(q, rk, rv, rks, rvs, qs, cl, tokens, scale, rel, proj_t, sink,
                                                      gate, WINDOW, ring_slots=slots))
                gb_l = seqs * kv_bytes(min(total, WINDOW + tokens - 1), HKV, D) / us_l / 1e3
                print(f"{'decode' if tokens == 1 else 'verify':8s} {tokens:6d} {seqs:4d} {ctx:7d} | "
                      f"{us_g:8.1f} {gb_g:6.0f} GB/s | {us_q:8.1f} {gb_q:6.0f} GB/s | {us_l:8.1f} {gb_l:6.0f} GB/s",
                      flush=True)
                del rk, rv, rks, rvs


def bench_prep(seq_counts: list[int]) -> None:
    print("prep (q, rel, K/V short convs, INT8 store) and hidden short conv: microseconds")
    for tokens in (1, 8):
        for seqs in seq_counts:
            t = seqs * tokens
            q_out = torch.randn(t, HQ * D + HQ * REL, device="cuda").half()
            kv = torch.randn(t, 2 * HKV * D + 2 * HKV * 4, device="cuda").half()
            c = HKV * D
            states = [torch.zeros(seqs + 1, c, 3, dtype=torch.float16, device="cuda") for _ in range(2)]
            k = torch.zeros(seqs + 1, RING, HKV, D, dtype=torch.int8, device="cuda")
            v = torch.zeros_like(k)
            ks, vs = torch.zeros(seqs + 1, RING, HKV, device="cuda"), torch.zeros(seqs + 1, RING, HKV, device="cuda")
            qs = torch.arange(seqs + 1, dtype=torch.int32, device="cuda") * tokens
            cl = torch.full((seqs,), 5000, dtype=torch.int32, device="cuda")
            sl = torch.arange(seqs, dtype=torch.int32, device="cuda")
            ones = torch.ones(HQ, D, device="cuda")
            us = graph_time(lambda: K.attn_prep(q_out[:, : HQ * D], q_out[:, HQ * D :], kv[:, :c], kv[:, c : 2 * c],
                                                ones, ones[:, :REL], torch.ones(c, 4, device="cuda"),
                                                torch.ones(c, 4, device="cuda"), *states, k, v, ks, vs, qs, cl, sl,
                                                tokens, ring=RING, k_taps=kv[:, 2 * c : 2 * c + 32],
                                                v_taps=kv[:, 2 * c + 32 :], log_scaling=(0.1, 8192)))
            x = torch.randn(t, 2304, device="cuda").half()
            st = torch.zeros(seqs + 1, 2304, 3, dtype=torch.float16, device="cuda")
            w = torch.ones(2304, 4, device="cuda")
            us_c = graph_time(lambda: K.short_conv(x, w, st, qs, cl, sl, tokens))
            print(f"tokens {tokens} seqs {seqs}: prep {us:6.1f}  short conv {us_c:6.1f}", flush=True)


def bench_prefill(contexts: list[int], chunk: int) -> None:
    print(f"prefill of {chunk} tokens of one sequence, one layer: milliseconds")
    for ctx in contexts:
        total = ctx + chunk
        q, rel, proj_t, gate, sink, _ = inkling_inputs(1, chunk)
        k, v, ks, vs, tables = paged(1, total, HKV, D)
        groups = K.prefill_groups([0, chunk], [ctx], K.MAX_ROWS // (HQ // HKV), "cuda", [0])
        scale = 1 / math.sqrt(D)
        n = K.MAX_ROWS // (HQ // HKV)
        us_g = graph_time(lambda: K.attention(q, k, v, ks, vs, groups["query_start"], groups["context_lens"], n, scale,
                                              rel, proj_t, sink, gate, 0, block_tables=tables,
                                              table_rows=groups["table_rows"]), calls=2, replays=3)
        del k, v, ks, vs
        rk = torch.randint(-127, 127, (2, RING, HKV, D), dtype=torch.int8, device="cuda")
        rv = torch.randint(-127, 127, (2, RING, HKV, D), dtype=torch.int8, device="cuda")
        rks, rvs = torch.rand(2, RING, HKV, device="cuda") * 0.1, torch.rand(2, RING, HKV, device="cuda") * 0.02
        ck = torch.randint(-127, 127, (chunk, HKV, D), dtype=torch.int8, device="cuda")
        cv = torch.randint(-127, 127, (chunk, HKV, D), dtype=torch.int8, device="cuda")
        cks, cvs = torch.rand(chunk, HKV, device="cuda") * 0.1, torch.rand(chunk, HKV, device="cuda") * 0.02
        chunk_args = (ck, cv, cks, cvs, groups["chunk_start"], groups["chunk_row"])
        us_l = graph_time(lambda: K.attention(q, rk, rv, rks, rvs, groups["query_start"], groups["context_lens"], n,
                                              scale, rel, proj_t, sink, gate, WINDOW, ring_slots=groups["ring_slots"],
                                              chunk=chunk_args), calls=2, replays=3)
        keys = sum(min(WINDOW, ctx + i + 1) for i in range(chunk))
        flop_l = 4 * keys * HQ * D
        flop_g = 4 * sum(ctx + i + 1 for i in range(chunk)) * HQ * D
        print(f"ctx {ctx:7d}: global {us_g / 1000:8.2f} ms ({flop_g / us_g / 1e6:5.1f} TFLOPS)   "
              f"local {us_l / 1000:8.2f} ms ({flop_l / us_l / 1e6:5.1f} TFLOPS)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--contexts", default="2048,32768,131072")
    parser.add_argument("--seqs", default="1,4,8")
    parser.add_argument("--prefill", action="store_true", help="time prefill chunks instead of decode and verify")
    parser.add_argument("--chunk", type=int, default=8192)
    args = parser.parse_args()
    contexts = [int(x) for x in args.contexts.split(",")]
    seqs = [int(x) for x in args.seqs.split(",")]
    if args.prefill:
        bench_prefill(contexts, args.chunk)
        return
    bench_attention(contexts, seqs)
    bench_prep(seqs)


if __name__ == "__main__":
    main()
