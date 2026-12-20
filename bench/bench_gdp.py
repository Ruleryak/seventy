"""Time one Gated DeltaProduct layer (Mistral 5 Nano: 24 heads, or 24 / tp per GPU) for 1, 4, 8 and 64 sequences:
decode (1 row per sequence), verify (4 rows, no commit), commit (4 rows, 2 accepted) and chunked prefill, next to the
Gated DeltaNet kernels with the same state bytes (12 value heads of 128 x 128 per 24 GDP heads of 64 x 128).

Decode, verify and commit run as CUDA graphs of 20 launches, as in the engine. The bandwidth column counts the
state read and written, the convolution history read and written, and the y rows read.

Run: python bench/bench_gdp.py [--tp N] [--prefill]
"""

import argparse

import torch

from seventy.ops import gdn_prefill, kernels
from seventy.ops import gdp as G
from seventy.ops.gdp_reference import GdpLayout

REPEAT = 20


def graph_time(fn) -> float:
    """Microseconds per call of fn, replayed as a CUDA graph of REPEAT calls."""
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(REPEAT):
            fn()
    graph.replay()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(10):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000 / (10 * REPEAT)


def eager_time(fn, iters=10) -> float:
    """Microseconds per call of fn, eager."""
    fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000 / iters


def i32(xs):
    return torch.tensor(xs, dtype=torch.int32, device="cuda")


def gdp_case(heads: int, seqs: int, rows: int):
    """Tensors of one GDP layer step with `rows` rows per sequence."""
    lo = GdpLayout(heads)
    t = seqs * rows
    return {
        "lo": lo,
        "y": (torch.randn(t, lo.width, device="cuda") * 0.5).half(),
        "conv_w": torch.randn(lo.conv, 4, device="cuda") * 0.3,
        "conv": (torch.randn(seqs, lo.conv, 3, device="cuda") * 0.5).half(),
        "state": torch.randn(seqs, heads, lo.dv, lo.dk, device="cuda") * 0.05,
        "a_log": torch.randn(heads, device="cuda") * 0.5,
        "dt_bias": torch.randn(heads, device="cuda") * 0.5,
        "norm": torch.ones(heads * lo.dv, device="cuda"),
        "qs": i32([b * rows for b in range(seqs + 1)]),
        "qs_list": [b * rows for b in range(seqs + 1)],
        "ctx": i32([100] * seqs),
        "slots": i32(list(range(seqs))),
    }


def gdn_case(hv: int, seqs: int, rows: int):
    """Tensors of one Gated DeltaNet layer step (hk = hv / 3 key heads, as Qwen3.8) with the same state bytes."""
    hk, d = max(1, hv // 3), 128
    conv_dim = 2 * hk * d + hv * d
    width = (conv_dim + hv * d + 2 * hv + 7) // 8 * 8
    t = seqs * rows
    return {
        "hk": hk, "hv": hv, "conv_dim": conv_dim,
        "y": (torch.randn(t, width, device="cuda") * 0.5).half(),
        "conv_w": torch.randn(conv_dim, 4, device="cuda") * 0.3,
        "conv": (torch.randn(seqs, conv_dim, 3, device="cuda") * 0.5).half(),
        "state": torch.randn(seqs, hv, d, d, device="cuda") * 0.05,
        "a_log": torch.randn(hv, device="cuda") * 0.5,
        "dt_bias": torch.randn(hv, device="cuda") * 0.5,
        "norm": torch.ones(d, device="cuda"),
        "qs": i32([b * rows for b in range(seqs + 1)]),
        "qs_list": [b * rows for b in range(seqs + 1)],
        "ctx": i32([100] * seqs),
        "slots": i32(list(range(seqs))),
    }


def gdp_bytes(c, rows: int, seqs: int, write: bool) -> int:
    """Bytes a GDP step moves: state, convolution history, y rows."""
    lo = c["lo"]
    state = seqs * lo.heads * lo.dv * lo.dk * 4
    conv = seqs * lo.conv * 3 * 2
    return state * (2 if write else 1) + conv * (2 if write else 1) + seqs * rows * lo.width * 2


def gdn_bytes(c, rows: int, seqs: int, write: bool) -> int:
    """Bytes a GDN step moves: state, convolution history, y rows."""
    state = seqs * c["hv"] * 128 * 128 * 4
    conv = seqs * c["conv_dim"] * 3 * 2
    return state * (2 if write else 1) + conv * (2 if write else 1) + seqs * rows * c["y"].shape[1] * 2


def gdp_step(c, commit=True, commit_lens=None):
    return lambda: G.gdp_recurrent(c["y"], c["lo"], c["conv_w"], c["conv"], c["state"], c["a_log"], c["dt_bias"],
                                   c["norm"], c["qs"], c["ctx"], c["slots"], 1e-5, commit=commit,
                                   commit_lens=commit_lens)


def gdn_step(c, commit=True, commit_lens=None):
    return lambda: kernels.gdn_recurrent(c["y"], c["conv_w"], c["conv"], c["state"], c["a_log"], c["dt_bias"],
                                         c["norm"], c["qs"], c["ctx"], c["slots"], c["hk"], c["hv"], 1e-6,
                                         commit=commit, commit_lens=commit_lens)


def recurrent_table(heads: int) -> None:
    hv = heads // 2
    print(f"GDP {heads} heads (state {heads * 32} KiB per sequence) vs GDN {hv} value heads ({hv * 64} KiB)")
    print(f"{'seqs':>4} {'mode':>7} | {'GDP us':>8} {'GB/s':>6} | {'GDN us':>8} {'GB/s':>6}")
    for seqs in (1, 4, 8, 64):
        for mode, rows in (("decode", 1), ("verify", 4), ("commit", 4)):
            p, n = gdp_case(heads, seqs, rows), gdn_case(hv, seqs, rows)
            lens = i32([2] * seqs)
            if mode == "decode":
                fp, fn, wr = gdp_step(p), gdn_step(n), True
            elif mode == "verify":
                fp, fn, wr = gdp_step(p, commit=False), gdn_step(n, commit=False), False
            else:
                fp, fn, wr = gdp_step(p, commit_lens=lens), gdn_step(n, commit_lens=lens), True
            tp_, tn = graph_time(fp), graph_time(fn)
            bp, bn = gdp_bytes(p, rows, seqs, wr), gdn_bytes(n, rows, seqs, wr)
            print(f"{seqs:>4} {mode:>7} | {tp_:8.1f} {bp / tp_ / 1e3:6.0f} | {tn:8.1f} {bn / tn / 1e3:6.0f}")


def prefill_table(heads: int) -> None:
    hv = heads // 2
    print(f"Prefill, GDP {heads} heads vs GDN {hv} value heads (ms per layer, conv included)")
    for seqs, length in ((1, 2048), (1, 8192), (4, 2048), (8, 1024), (1, 32768)):
        p, n = gdp_case(heads, seqs, length), gdn_case(hv, seqs, length)
        t = seqs * length

        def run_gdp():
            return G.gdp_prefill(p["y"], p["lo"], p["conv_w"], p["conv"], p["state"], p["a_log"], p["dt_bias"],
                                 p["norm"], p["qs_list"], p["qs"], p["ctx"], p["slots"], 1e-5)

        def run_gdn():
            x = kernels.gdn_conv(n["y"], n["conv_dim"], n["conv_w"], n["conv"], n["qs"], n["ctx"], n["slots"])
            key = n["hk"] * 128
            q = x[:, :key].view(t, n["hk"], 128)
            k = x[:, key : 2 * key].view(t, n["hk"], 128)
            v = x[:, 2 * key :].view(t, n["hv"], 128)
            g, beta = kernels.gdn_gates(n["y"], n["conv_dim"] + n["hv"] * 128 + n["hv"], n["conv_dim"] + n["hv"] * 128,
                                        n["hv"], n["a_log"], n["dt_bias"])
            o = gdn_prefill.gated_delta_rule(q, k, v, g, beta, n["state"], n["qs_list"], n["qs"], n["ctx"],
                                             n["slots"])
            return kernels.gated_rms_norm(o, n["y"], n["conv_dim"], n["norm"], 1e-6)

        tp_, tn = eager_time(run_gdp, 5), eager_time(run_gdn, 5)
        print(f"{seqs:>2} x {length:>5}: GDP {tp_ / 1e3:7.3f} ms ({tp_ * 1e3 / t:6.1f} ns/token) | "
              f"GDN {tn / 1e3:7.3f} ms ({tn * 1e3 / t:6.1f} ns/token)")
        del p, n
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--prefill", action="store_true")
    parser.add_argument("--decode", action="store_true")
    args = parser.parse_args()
    heads = 24 // args.tp
    torch.manual_seed(0)
    if args.decode or not args.prefill:
        recurrent_table(heads)
    if args.prefill or not args.decode:
        prefill_table(heads)


if __name__ == "__main__":
    main()
