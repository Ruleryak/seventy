"""Gated DeltaProduct (Mistral 5 Nano): the reference against an independent form, and the kernels against the
reference."""

import pytest
import torch

from seventy.ops import gdp as G
from seventy.ops import gdp_reference as R
from seventy.ops import reference as GDN

gpu = pytest.mark.gpu


def starts_of(lengths):
    """Cumulative row offsets of sequences with these lengths."""
    out = [0]
    for n in lengths:
        out.append(out[-1] + n)
    return out


def make_layer(heads, taps, slots, seed, scale=0.5):
    """Random layer parameters and caches (CPU) for `heads` local heads."""
    torch.manual_seed(seed)
    lo = R.GdpLayout(heads)
    params = {
        "conv_weight": torch.randn(lo.conv, taps) * 0.3,
        "a_log": torch.randn(heads) * 0.5,
        "dt_bias": torch.randn(heads) * 0.5,
        "norm_weight": 1.0 + torch.randn(heads * lo.dv) * 0.1,
    }
    conv_state = (torch.randn(slots, lo.conv, taps - 1) * scale).half()
    state = torch.randn(slots, heads, lo.dv, lo.dk) * 0.05
    return lo, params, conv_state, state


def test_reference_equals_householder_steps_of_the_gated_delta_rule():
    """Each token as nh steps of the gated delta rule (the decay on the first, q read on the last), as Mistral's
    vLLM prefill and llama.cpp run it, with seventy's Gated DeltaNet reference (state [Dk, Dv])."""
    torch.manual_seed(3)
    h, nh, dk, dv = 3, 3, 128, 64
    lengths, ctx, slots = [5, 1, 7], [2, 0, 4], [1, 0, 2]
    t = sum(lengths)
    starts = starts_of(lengths)
    q, k, v = torch.randn(t, h, dk), torch.randn(t, h, nh, dk), torch.randn(t, h, nh, dv)
    g, beta = -torch.rand(t, h), torch.rand(t, h, nh)
    state = torch.randn(3, h, dv, dk) * 0.1
    ref_state = state.clone()
    out = R.gated_delta_product(q, k, v, g, beta, ref_state, starts, ctx, slots)
    qe = torch.zeros(t, nh, h, dk)
    qe[:, -1] = q
    ge = torch.zeros(t, nh, h)
    ge[:, 0] = g
    sub = [s * nh for s in starts]
    gdn_state = state.transpose(-1, -2).contiguous()
    o = GDN.gated_delta_rule_recurrent(qe.flatten(0, 1), k.transpose(1, 2).flatten(0, 1),
                                       v.transpose(1, 2).flatten(0, 1), ge.flatten(0, 1),
                                       beta.transpose(1, 2).flatten(0, 1), gdn_state, sub, ctx, slots)
    torch.testing.assert_close(out, o.view(t, nh, h, dv)[:, -1], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(ref_state, gdn_state.transpose(-1, -2), rtol=1e-4, atol=1e-5)


def test_layout_columns():
    lo = R.GdpLayout(24)
    assert (lo.k_off, lo.v_off, lo.conv) == (3072, 3072 + 9216, 3072 + 9216 + 4608)
    assert (lo.z_off, lo.b_off, lo.a_off, lo.width) == (16896, 16896 + 1536, 16896 + 1536 + 72, 18528)


def to_dev(x):
    return x.to("cuda")


def i32(xs):
    return torch.tensor(xs, dtype=torch.int32, device="cuda")


def run_reference(y, lo, p, conv_state, state, lengths, ctx, slots, eps, decay_min=None):
    conv_state, state = conv_state.clone(), state.clone()
    out = R.gdp_layer(y, lo, p["conv_weight"], conv_state, state, p["a_log"], p["dt_bias"], p["norm_weight"],
                      starts_of(lengths), ctx, slots, eps, decay_min)
    return out, conv_state, state


@gpu
@pytest.mark.parametrize("lengths, ctx, taps", [([1, 1, 1], [5, 0, 9], 4), ([4, 4], [3, 0], 4),
                                               ([20, 3], [2, 0], 4), ([9, 2], [4, 0], 3), ([5, 1], [1, 6], 2)])
@pytest.mark.parametrize("splits", [1, 2, 4, -1])
def test_gdp_recurrent_matches_reference(lengths, ctx, taps, splits):
    heads, eps = 3, 1e-5
    lo, p, conv_state, state = make_layer(heads, taps, 4, sum(lengths) + sum(ctx))
    slots = [2, 0, 3][: len(lengths)]
    y = (torch.randn(sum(lengths), lo.width) * 0.5).half()
    ref, ref_conv, ref_state = run_reference(y, lo, p, conv_state, state, lengths, ctx, slots, eps)
    k_conv, k_state = to_dev(conv_state), to_dev(state)
    out = G.gdp_recurrent(to_dev(y), lo, to_dev(p["conv_weight"]), k_conv, k_state, to_dev(p["a_log"]),
                          to_dev(p["dt_bias"]), to_dev(p["norm_weight"]), i32(starts_of(lengths)), i32(ctx),
                          i32(slots), eps, splits=splits)
    err = (out.cpu().float() - ref.float()).abs()
    print(f"\nmax |out diff| {err.max().item():.2e}, mean {err.mean().item():.2e}, "
          f"mean |out| {ref.float().abs().mean().item():.2e}")
    torch.testing.assert_close(out.cpu().float(), ref.float(), rtol=2e-2, atol=2e-2)
    used = sorted(set(slots))
    torch.testing.assert_close(k_state.cpu()[used], ref_state[used], rtol=2e-3, atol=2e-4)
    torch.testing.assert_close(k_conv.cpu()[used].float(), ref_conv[used].float(), rtol=0, atol=0)


@gpu
def test_gdp_recurrent_decay_bound():
    heads, eps, lengths, ctx, slots = 2, 1e-5, [3, 2], [4, 1], [0, 1]
    lo, p, conv_state, state = make_layer(heads, 4, 2, 11)
    p["dt_bias"] = p["dt_bias"] + 4.0
    y = (torch.randn(5, lo.width) * 0.5).half()
    ref, _, ref_state = run_reference(y, lo, p, conv_state, state, lengths, ctx, slots, eps, decay_min=-0.5)
    free, _, free_state = run_reference(y, lo, p, conv_state, state, lengths, ctx, slots, eps)
    assert (free_state - ref_state).abs().max() > 1e-3
    k_state = to_dev(state)
    out = G.gdp_recurrent(to_dev(y), lo, to_dev(p["conv_weight"]), to_dev(conv_state), k_state, to_dev(p["a_log"]),
                          to_dev(p["dt_bias"]), to_dev(p["norm_weight"]), i32(starts_of(lengths)), i32(ctx),
                          i32(slots), eps, decay_min=-0.5)
    torch.testing.assert_close(out.cpu().float(), ref.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(k_state.cpu(), ref_state, rtol=2e-3, atol=2e-4)


@gpu
@pytest.mark.parametrize("splits", [1, 2, 4, -1])
def test_gdp_verify_then_commit_equals_running_accepted_rows(splits):
    heads, eps = 3, 1e-5
    lengths, ctx, accepted = [4, 4, 4], [10, 3, 0], [1, 4, 2]
    lo, p, conv_state, state = make_layer(heads, 4, 3, 9)
    starts = starts_of(lengths)
    y = (torch.randn(12, lo.width) * 0.5).half()
    d = {k: to_dev(v) for k, v in p.items()}
    cs, st = to_dev(conv_state), to_dev(state)
    common = (d["a_log"], d["dt_bias"], d["norm_weight"])
    full = G.gdp_recurrent(to_dev(y), lo, d["conv_weight"], cs, st, *common, i32(starts), i32(ctx), i32([0, 1, 2]),
                           eps, commit=False, splits=splits)
    assert torch.equal(cs.cpu(), conv_state) and torch.equal(st.cpu(), state)
    G.gdp_recurrent(to_dev(y), lo, d["conv_weight"], cs, st, *common, i32(starts), i32(ctx), i32([0, 1, 2]), eps,
                    commit_lens=i32(accepted), splits=splits)
    rows = torch.cat([y[s : s + n] for s, n in zip(starts, accepted)])
    cs2, st2 = to_dev(conv_state), to_dev(state)
    part = G.gdp_recurrent(to_dev(rows), lo, d["conv_weight"], cs2, st2, *common, i32(starts_of(accepted)),
                           i32(ctx), i32([0, 1, 2]), eps, splits=splits)
    assert torch.equal(st.cpu(), st2.cpu()) and torch.equal(cs.cpu(), cs2.cpu())
    want = torch.cat([full[s : s + n] for s, n in zip(starts, accepted)])
    assert torch.equal(part, want)


@gpu
@pytest.mark.parametrize("splits", [1, 2, 4])
def test_gdp_commit_layers_equals_one_layer_at_a_time(splits):
    heads, layers, eps = 2, 3, 1e-5
    lengths, ctx, accepted, slots = [4, 4], [6, 0], [3, 1], [1, 0]
    lo = R.GdpLayout(heads)
    made = [make_layer(heads, 4, 2, 20 + i) for i in range(layers)]
    y_all = (torch.randn(layers, 8, lo.width) * 0.5).half().cuda()
    conv_all = torch.stack([m[2] for m in made]).cuda()
    state_all = torch.stack([m[3] for m in made]).cuda()
    stack = {k: torch.stack([m[1][k] for m in made]).cuda() for k in ("conv_weight", "a_log", "dt_bias")}
    conv_one, state_one = conv_all.clone(), state_all.clone()
    G.gdp_commit_layers(y_all, lo, conv_all, state_all, stack["conv_weight"], stack["a_log"], stack["dt_bias"],
                        i32(starts_of(lengths)), i32(ctx), i32(slots), i32(accepted), splits=splits)
    for i in range(layers):
        G.gdp_recurrent(y_all[i], lo, stack["conv_weight"][i], conv_one[i], state_one[i], stack["a_log"][i],
                        stack["dt_bias"][i], None, i32(starts_of(lengths)), i32(ctx), i32(slots), eps,
                        commit_lens=i32(accepted), splits=1)
    assert torch.equal(conv_all, conv_one) and torch.equal(state_all, state_one)


@gpu
@pytest.mark.parametrize("splits", [1, 4, -1])
def test_gdp_recurrent_in_a_cuda_graph(splits):
    heads, eps, batch = 4, 1e-5, 8
    lo, p, conv_state, state = make_layer(heads, 4, batch, 5)
    d = {k: to_dev(v) for k, v in p.items()}
    y = (torch.randn(batch, lo.width) * 0.5).half().cuda()
    qs, ctx, slots = i32(list(range(batch + 1))), i32([3] * batch), i32(list(range(batch))[::-1])
    cs, st = to_dev(conv_state), to_dev(state)
    out = torch.empty(batch, heads * lo.dv, dtype=torch.float16, device="cuda")
    args = (y, lo, d["conv_weight"], cs, st, d["a_log"], d["dt_bias"], d["norm_weight"], qs, ctx, slots, eps)
    G.gdp_recurrent(*args, out=out, splits=splits)
    torch.cuda.synchronize()
    cs.copy_(to_dev(conv_state))
    st.copy_(to_dev(state))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        G.gdp_recurrent(*args, out=out, splits=splits)
    cs.copy_(to_dev(conv_state))
    st.copy_(to_dev(state))
    eager_cs, eager_st = to_dev(conv_state), to_dev(state)
    eager = G.gdp_recurrent(y, lo, d["conv_weight"], eager_cs, eager_st, d["a_log"], d["dt_bias"], d["norm_weight"],
                            qs, ctx, slots, eps, splits=splits)
    graph.replay()
    graph.replay()
    cs.copy_(to_dev(conv_state))
    st.copy_(to_dev(state))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager) and torch.equal(st, eager_st) and torch.equal(cs, eager_cs)


@gpu
@pytest.mark.parametrize("lengths, ctx", [([37], [0]), ([16, 5, 70], [4, 0, 9]), ([1, 33, 17, 64], [0, 2, 0, 5])])
def test_gdp_prefill_matches_reference(lengths, ctx):
    heads, eps = 3, 1e-5
    lo, p, conv_state, state = make_layer(heads, 4, 5, sum(lengths))
    slots = [3, 1, 4, 0][: len(lengths)]
    y = (torch.randn(sum(lengths), lo.width) * 0.5).half()
    ref, ref_conv, ref_state = run_reference(y, lo, p, conv_state, state, lengths, ctx, slots, eps)
    d = {k: to_dev(v) for k, v in p.items()}
    k_conv, k_state = to_dev(conv_state), to_dev(state)
    starts = starts_of(lengths)
    out = G.gdp_prefill(to_dev(y), lo, d["conv_weight"], k_conv, k_state, d["a_log"], d["dt_bias"],
                        d["norm_weight"], starts, i32(starts), i32(ctx), i32(slots), eps)
    err = (out.cpu().float() - ref.float()).abs()
    serr = (k_state.cpu()[slots] - ref_state[slots]).abs()
    print(f"\nmax |out diff| {err.max().item():.2e}, mean {err.mean().item():.2e}; max |state diff| "
          f"{serr.max().item():.2e}, max |state| {ref_state[slots].abs().max().item():.2e}")
    torch.testing.assert_close(out.cpu().float(), ref.float(), rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(k_state.cpu()[slots], ref_state[slots], rtol=1e-2, atol=2e-3)
    torch.testing.assert_close(k_conv.cpu()[slots].float(), ref_conv[slots].float(), rtol=0, atol=0)


@gpu
def test_gdp_rows_do_not_depend_on_the_batch_in_row_invariant_mode(monkeypatch):
    """With kernels.ROW_INVARIANT, a sequence's outputs of gdp_recurrent (decode and verify) get the same bits alone and
    in a batch of other sequences: the split count no longer follows the number of (sequence, head) pairs (the blocks
    of a head add their parts of the output norm), and many sequences do not take the two-kernel path. Without the
    mode, a sequence alone and in a batch of 9 sequences take other split counts at 8 heads. The bits are those of the
    sequence alone at the default settings (the split count of one sequence)."""
    from seventy.ops import kernels

    monkeypatch.setattr(kernels, "ROW_INVARIANT", True)
    heads, eps = 8, 1e-5
    for n in (1, 4):
        seqs = 9
        lengths, ctx = [n] * seqs, [5 + 3 * b for b in range(seqs)]
        lo, p, conv_state, state = make_layer(heads, 4, seqs, 20 + n)
        y = (torch.randn(n * seqs, lo.width) * 0.5).half()
        d = {k: to_dev(v) for k, v in p.items()}
        common = (d["a_log"], d["dt_bias"], d["norm_weight"])
        full = G.gdp_recurrent(to_dev(y), lo, d["conv_weight"], to_dev(conv_state), to_dev(state), *common,
                               i32(starts_of(lengths)), i32(ctx), i32(list(range(seqs))), eps, commit=False)
        for b in (0, 4, 8):
            alone = G.gdp_recurrent(to_dev(y[b * n : (b + 1) * n]), lo, d["conv_weight"], to_dev(conv_state),
                                    to_dev(state), *common, i32([0, n]), i32([ctx[b]]), i32([b]), eps, commit=False)
            assert torch.equal(alone, full[b * n : (b + 1) * n]), f"{n} rows, sequence {b}"
            monkeypatch.setattr(kernels, "ROW_INVARIANT", False)
            default = G.gdp_recurrent(to_dev(y[b * n : (b + 1) * n]), lo, d["conv_weight"], to_dev(conv_state),
                                      to_dev(state), *common, i32([0, n]), i32([ctx[b]]), i32([b]), eps, commit=False)
            monkeypatch.setattr(kernels, "ROW_INVARIANT", True)
            assert torch.equal(alone, default), f"{n} rows, sequence {b}: default settings"
