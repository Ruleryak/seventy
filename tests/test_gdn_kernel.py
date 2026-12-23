import pytest
import torch

from seventy.ops import kernels
from seventy.ops import reference as R

pytestmark = pytest.mark.gpu


def reference_layer(y, conv_w, conv_state, state, a_log, dt_bias, norm_w, starts, ctx, slots, hk, hv, eps,
                    sigmoid_gate=False):
    """The same computation with the reference operations, as the model's GatedDeltaNetLayer does it."""
    d = 128
    key, val = hk * d, hv * d
    conv_dim = 2 * key + val
    t = y.shape[0]
    qkv = R.causal_conv1d(y[:, :conv_dim].contiguous(), conv_w, conv_state, starts, ctx, slots)
    z = y[:, conv_dim : conv_dim + val]
    b = y[:, conv_dim + val : conv_dim + val + hv]
    a = y[:, conv_dim + val + hv :]
    q = qkv[:, :key].view(t, hk, d)
    k = qkv[:, key : 2 * key].view(t, hk, d)
    v = qkv[:, 2 * key :].view(t, hv, d)
    g, beta = R.gdn_gates(a, b, a_log, dt_bias)
    o = R.gated_delta_rule(q, k, v, g, beta, state, starts, ctx, slots)
    return R.gated_rms_norm(o.reshape(t * hv, d), z.reshape(t * hv, d), norm_w, eps, sigmoid_gate).view(t, val)


@pytest.mark.parametrize("lengths, ctx, taps", [([1, 1, 1], [5, 0, 9], 4), ([20, 3], [2, 0], 4), ([9, 2], [4, 0], 3),
                                               ([5, 1], [1, 6], 2)])
@pytest.mark.parametrize("sigmoid_gate", [False, True])
def test_gdn_recurrent_matches_reference(lengths, ctx, taps, sigmoid_gate):
    torch.manual_seed(sum(lengths) + sum(ctx))
    hk, hv, d, eps = 2, 6, 128, 1e-6
    conv_dim = 2 * hk * d + hv * d
    width = conv_dim + hv * d + 2 * hv
    t = sum(lengths)
    starts = [0]
    for n in lengths:
        starts.append(starts[-1] + n)
    slots = [2, 0, 3][: len(lengths)]
    y = (torch.randn(t, width) * 0.5).half()
    conv_w = torch.randn(conv_dim, taps) * 0.3
    a_log = torch.randn(hv) * 0.5
    dt_bias = torch.randn(hv) * 0.5
    norm_w = 1.0 + torch.randn(d) * 0.1
    conv_state = (torch.randn(4, conv_dim, taps - 1) * 0.5).half()
    state = torch.randn(4, hv, d, d) * 0.05
    ref_conv, ref_state = conv_state.clone(), state.clone()
    ref = reference_layer(y, conv_w, ref_conv, ref_state, a_log, dt_bias, norm_w, starts, ctx, slots, hk, hv, eps,
                          sigmoid_gate)
    dev = "cuda"
    k_conv, k_state = conv_state.to(dev), state.to(dev)
    i32 = lambda xs: torch.tensor(xs, dtype=torch.int32, device=dev)
    out = kernels.gdn_recurrent(y.to(dev), conv_w.to(dev), k_conv, k_state, a_log.to(dev), dt_bias.to(dev),
                                norm_w.to(dev), i32(starts), i32(ctx), i32(slots), hk, hv, eps,
                                sigmoid_gate=sigmoid_gate)
    err = (out.cpu().float() - ref.float()).abs()
    print(f"\nmax |out diff| {err.max().item():.2e}, mean {err.mean().item():.2e}, "
          f"max |ref| {ref.float().abs().max().item():.2f}")
    torch.testing.assert_close(out.cpu().float(), ref.float(), rtol=2e-2, atol=2e-2)
    used = sorted(set(slots))
    torch.testing.assert_close(k_state.cpu()[used], ref_state[used], rtol=2e-3, atol=2e-4)
    torch.testing.assert_close(k_conv.cpu()[used].float(), ref_conv[used].float(), rtol=0, atol=0)


@pytest.mark.parametrize("tiled", [2, 3])
def test_gdn_recurrent_tiled_output_is_the_head_permutation(tiled):
    """tiled: value head h at (h % tiled) * (hv / tiled) + h / tiled, as GatedDeltaNetLayer._owned reorders it."""
    torch.manual_seed(tiled)
    hk, hv, d, taps, eps = 2, 6, 128, 4, 1e-6
    conv_dim = 2 * hk * d + hv * d
    width = conv_dim + hv * d + 2 * hv
    dev = "cuda"
    i32 = lambda xs: torch.tensor(xs, dtype=torch.int32, device=dev)
    y = (torch.randn(5, width) * 0.5).half().to(dev)
    conv_w, a_log, dt_bias = torch.randn(conv_dim, taps, device=dev) * 0.3, torch.randn(hv, device=dev) * 0.5, \
        torch.randn(hv, device=dev) * 0.5
    norm_w = 1.0 + torch.randn(d, device=dev) * 0.1
    conv_state = (torch.randn(2, conv_dim, taps - 1, device=dev) * 0.5).half()
    state = torch.randn(2, hv, d, d, device=dev) * 0.05
    outs = []
    for t in (0, tiled):
        outs.append(kernels.gdn_recurrent(y, conv_w, conv_state.clone(), state.clone(), a_log, dt_bias, norm_w,
                                          i32([0, 2, 5]), i32([4, 0]), i32([1, 0]), hk, hv, eps, commit=False,
                                          tiled=t))
    want = outs[0].reshape(5, -1, tiled, d).transpose(1, 2).reshape(5, -1)
    assert torch.equal(outs[1], want)


def test_verify_then_commit_equals_running_accepted_rows():
    torch.manual_seed(9)
    hk, hv, d, taps, eps = 2, 6, 128, 4, 1e-6
    conv_dim = 2 * hk * d + hv * d
    width = conv_dim + hv * d + 2 * hv
    lengths, ctx, accepted = [8, 8, 8], [10, 3, 0], [3, 8, 1]
    starts = [0, 8, 16, 24]
    y = (torch.randn(24, width) * 0.5).half()
    conv_w = torch.randn(conv_dim, taps) * 0.3
    a_log, dt_bias = torch.randn(hv) * 0.5, torch.randn(hv) * 0.5
    norm_w = 1.0 + torch.randn(d) * 0.1
    conv_state = (torch.randn(3, conv_dim, taps - 1) * 0.5).half()
    state = torch.randn(3, hv, d, d) * 0.05
    dev = "cuda"
    i32 = lambda xs: torch.tensor(xs, dtype=torch.int32, device=dev)
    args = (conv_w.to(dev), None, None, a_log.to(dev), dt_bias.to(dev), norm_w.to(dev))
    cs, st = conv_state.to(dev), state.to(dev)
    full = kernels.gdn_recurrent(y.to(dev), conv_w.to(dev), cs, st, a_log.to(dev), dt_bias.to(dev), norm_w.to(dev),
                                 i32(starts), i32(ctx), i32([0, 1, 2]), hk, hv, eps, commit=False)
    assert torch.equal(cs.cpu(), conv_state) and torch.equal(st.cpu(), state)
    kernels.gdn_recurrent(y.to(dev), conv_w.to(dev), cs, st, a_log.to(dev), dt_bias.to(dev), norm_w.to(dev),
                          i32(starts), i32(ctx), i32([0, 1, 2]), hk, hv, eps, commit_lens=i32(accepted))
    rows = torch.cat([y[s : s + n] for s, n in zip(starts, accepted)])
    acc_starts = [0]
    for n in accepted:
        acc_starts.append(acc_starts[-1] + n)
    cs2, st2 = conv_state.to(dev), state.to(dev)
    ref = kernels.gdn_recurrent(rows.to(dev), conv_w.to(dev), cs2, st2, a_log.to(dev), dt_bias.to(dev),
                                norm_w.to(dev), i32(acc_starts), i32(ctx), i32([0, 1, 2]), hk, hv, eps)
    assert torch.equal(st.cpu(), st2.cpu()) and torch.equal(cs.cpu(), cs2.cpu())
    for s, a, n in zip(starts, acc_starts, accepted):
        assert torch.equal(full[s : s + n].cpu(), ref[a : a + n].cpu())


@pytest.mark.parametrize("taps", [4, 2])
def test_commit_layers_equals_commit_per_layer(taps):
    """One gdn_commit_layers launch writes the same state and convolution history, bit for bit, as one commit pass
    per layer."""
    torch.manual_seed(31 + taps)
    layers, hk, hv, d, eps = 3, 2, 6, 128, 1e-6
    conv_dim = 2 * hk * d + hv * d
    width = conv_dim + hv * d + 2 * hv
    starts, ctx, accepted, slots = [0, 8, 16], [10, 0], [3, 8], [1, 0]
    dev = "cuda"
    i32 = lambda xs: torch.tensor(xs, dtype=torch.int32, device=dev)
    y_all = (torch.randn(layers, 16, width, device=dev) * 0.5).half()
    conv_w = torch.randn(layers, conv_dim, taps, device=dev) * 0.3
    a_log, dt_bias = torch.randn(layers, hv, device=dev) * 0.5, torch.randn(layers, hv, device=dev) * 0.5
    norm_w = 1.0 + torch.randn(layers, d, device=dev) * 0.1
    conv0 = (torch.randn(layers, 3, conv_dim, taps - 1, device=dev) * 0.5).half()
    state0 = torch.randn(layers, 3, hv, d, d, device=dev) * 0.05
    cs, st = conv0.clone(), state0.clone()
    for i in range(layers):
        kernels.gdn_recurrent(y_all[i], conv_w[i], cs[i], st[i], a_log[i], dt_bias[i], norm_w[i], i32(starts),
                              i32(ctx), i32(slots), hk, hv, eps, commit_lens=i32(accepted))
    cs2, st2 = conv0.clone(), state0.clone()
    kernels.gdn_commit_layers(y_all, cs2, st2, conv_w, a_log, dt_bias, norm_w, i32(starts), i32(ctx), i32(slots),
                              i32(accepted), hk, hv, eps)
    assert not torch.equal(st, state0)
    assert torch.equal(st2, st) and torch.equal(cs2, cs)


def test_commit_with_more_blocks_than_the_gpu_holds():
    """24 sequences x 6 value heads: more blocks than one wave. Value heads that share a key head read its q and k
    convolution history; the history the commit writes must still be the one from the old history and the
    committed rows, whatever the order the blocks run in."""
    torch.manual_seed(77)
    hk, hv, d, taps, eps = 2, 6, 128, 4, 1e-6
    conv_dim = 2 * hk * d + hv * d
    width = conv_dim + hv * d + 2 * hv
    n = 24
    lengths = [8] * n
    ctx = [5 + i for i in range(n)]
    starts = [8 * i for i in range(n + 1)]
    accepted = [1 + (i * 5) % 8 for i in range(n)]
    slots = list(range(n))
    y = (torch.randn(8 * n, width) * 0.5).half()
    conv_w = torch.randn(conv_dim, taps) * 0.3
    a_log, dt_bias = torch.randn(hv) * 0.5, torch.randn(hv) * 0.5
    norm_w = 1.0 + torch.randn(d) * 0.1
    conv_state = (torch.randn(n, conv_dim, taps - 1) * 0.5).half()
    state = torch.randn(n, hv, d, d) * 0.05
    rows = torch.cat([y[s : s + a] for s, a in zip(starts, accepted)])
    acc_starts = [0]
    for a in accepted:
        acc_starts.append(acc_starts[-1] + a)
    ref_conv, ref_state = conv_state.clone(), state.clone()
    reference_layer(rows, conv_w, ref_conv, ref_state, a_log, dt_bias, norm_w, acc_starts, ctx, slots, hk, hv, eps)
    dev = "cuda"
    i32 = lambda xs: torch.tensor(xs, dtype=torch.int32, device=dev)
    cs, st = conv_state.to(dev), state.to(dev)
    kernels.gdn_recurrent(y.to(dev), conv_w.to(dev), cs, st, a_log.to(dev), dt_bias.to(dev), norm_w.to(dev),
                          i32(starts), i32(ctx), i32(slots), hk, hv, eps, commit_lens=i32(accepted))
    assert torch.equal(cs.cpu(), ref_conv)
    torch.testing.assert_close(st.cpu(), ref_state, rtol=2e-3, atol=2e-4)


@pytest.mark.parametrize("taps", [4, 3, 2])
@pytest.mark.parametrize("sigmoid_gate, tiled", [(False, 0), (True, 3)])
def test_column_split_keeps_every_bit(taps, sigmoid_gate, tiled):
    """split 2 and 4 (the value columns of a head in 2 or 4 blocks, gdn_cols_kernel + gdn_out_norm_kernel) give the
    bits of split 1 (gdn_recurrent_kernel): verify outputs (rows past the sequences untouched), the state and history
    after a commit of the first rows, fresh and running sequences, runs longer than a chunk; and the multi-layer
    commit."""
    torch.manual_seed(taps)
    hk, hv, d, eps = 2, 6, 128, 1e-6
    conv_dim = 2 * hk * d + hv * d
    width = conv_dim + hv * d + 2 * hv
    dev = "cuda"
    i32 = lambda xs: torch.tensor(xs, dtype=torch.int32, device=dev)
    lengths, ctx, slots = [1, 20, 5, 9], [5, 0, 3, 0], [2, 0, 4, 1]
    starts = [0]
    for n in lengths:
        starts.append(starts[-1] + n)
    y = (torch.randn(starts[-1] + 3, width, device=dev) * 0.5).half()
    conv_w = torch.randn(conv_dim, taps, device=dev) * 0.3
    a_log, dt_bias = torch.randn(hv, device=dev) * 0.5, torch.randn(hv, device=dev) * 0.5
    norm_w = 1.0 + torch.randn(d, device=dev) * 0.1
    conv0 = (torch.randn(5, conv_dim, taps - 1, device=dev) * 0.5).half()
    state0 = torch.randn(5, hv, d, d, device=dev) * 0.05
    commit = i32([1, 13, 2, 9])
    got = []
    for split in (1, 2, 4):
        conv, state = conv0.clone(), state0.clone()
        out = torch.zeros(y.shape[0], hv * d, dtype=torch.float16, device=dev)
        kernels.gdn_recurrent(y, conv_w, conv, state, a_log, dt_bias, norm_w, i32(starts), i32(ctx), i32(slots), hk,
                              hv, eps, out=out, commit=False, sigmoid_gate=sigmoid_gate, tiled=tiled, split=split)
        kernels.gdn_recurrent(y, conv_w, conv, state, a_log, dt_bias, norm_w, i32(starts), i32(ctx), i32(slots), hk,
                              hv, eps, commit_lens=commit, split=split)
        got.append((out, conv, state))
    assert not got[0][0][starts[-1]:].any()
    for out, conv, state in got[1:]:
        assert torch.equal(out, got[0][0])
        assert torch.equal(conv, got[0][1])
        assert torch.equal(state, got[0][2])
    layers = 3
    y_all = (torch.randn(layers, starts[-1], width, device=dev) * 0.5).half()
    conv_all0 = (torch.randn(layers, 5, conv_dim, taps - 1, device=dev) * 0.5).half()
    state_all0 = torch.randn(layers, 5, hv, d, d, device=dev) * 0.05
    w_all = torch.randn(layers, conv_dim, taps, device=dev) * 0.3
    al, db = torch.randn(layers, hv, device=dev) * 0.5, torch.randn(layers, hv, device=dev) * 0.5
    nw = 1.0 + torch.randn(layers, d, device=dev) * 0.1
    res = []
    for split in (1, 2, 4):
        conv_all, state_all = conv_all0.clone(), state_all0.clone()
        kernels.gdn_commit_layers(y_all, conv_all, state_all, w_all, al, db, nw, i32(starts), i32(ctx), i32(slots),
                                  commit, hk, hv, eps, split=split)
        res.append((conv_all, state_all))
    for conv_all, state_all in res[1:]:
        assert torch.equal(conv_all, res[0][0])
        assert torch.equal(state_all, res[0][1])
