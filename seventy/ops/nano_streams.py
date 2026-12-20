"""The residual-stream operation of Mistral 5 Nano (csrc/nano_streams.cu), with its PyTorch reference: the write of a
branch output into the streams and the normed reads of the next branches, in one launch."""

from __future__ import annotations

import torch

from ._lib import check, lib
from .kernels import _expect, _stream


_WORKSPACES: dict = {}


def _workspace(device: torch.device) -> torch.Tensor:
    """The zeroed workspace of seventy_nano_streams on a device (made once, outside CUDA graph capture: the first
    call on a device must not be in a capture)."""
    key = torch.device(device).index
    ws = _WORKSPACES.get(key)
    if ws is None:
        ws = torch.zeros(int(lib().seventy_nano_streams_workspace()), dtype=torch.uint8, device=device)
        _WORKSPACES[key] = ws
    return ws


def nano_streams_reference(streams: torch.Tensor, update: torch.Tensor | None, retention: torch.Tensor | None,
                           write: torch.Tensor | None, reads: list[tuple[torch.Tensor, torch.Tensor]], eps: float,
                           dtype: torch.dtype = torch.float16) -> list[torch.Tensor]:
    """nano_streams in PyTorch: streams FP32 [rows, count, hidden] updated in place; the normed reads in dtype."""
    if update is not None:
        streams.mul_(retention[None, :, None]).add_(write[None, :, None] * update.float()[:, None, :])
    outs = []
    for factors, norm in reads:
        mix = torch.einsum("s,tsh->th", factors, streams)
        outs.append((mix * torch.rsqrt(mix.pow(2).mean(-1, keepdim=True) + eps) * norm).to(dtype))
    return outs


def nano_streams(streams: torch.Tensor, update: torch.Tensor | None, retention: torch.Tensor | None,
                 write: torch.Tensor | None, reads: list[tuple[torch.Tensor, torch.Tensor]], eps: float,
                 dtype: torch.dtype = torch.float16) -> list[torch.Tensor]:
    """With update (FP16 [rows, hidden]): streams[t, s] = retention[s] streams[t, s] + write[s] update[t], in place.
    Then for each of the one or two reads (factors FP32 [count], norm FP32 [hidden]): rms_norm(sum_s factors[s]
    streams[t, s]) * norm, in dtype [rows, hidden]. streams: FP32 [rows, count, hidden], contiguous. The CPU and other
    dtypes than FP16 run the reference."""
    if not streams.is_cuda or dtype != torch.float16:
        return nano_streams_reference(streams, update, retention, write, reads, eps, dtype)
    _expect(streams, "streams", torch.float32)
    if not streams.is_contiguous() or not 1 <= len(reads) <= 2:
        raise ValueError("streams must be contiguous, with one or two reads")
    rows, count, hidden = streams.shape
    outs = [torch.empty(rows, hidden, dtype=torch.float16, device=streams.device) for _ in reads]
    if update is not None:
        _expect(update, "update", torch.float16)
        if update.stride(1) != 1:
            update = update.contiguous()
    r2 = reads[1] if len(reads) > 1 else (None, None)
    ws = _workspace(streams.device)
    check("nano_streams", lib().seventy_nano_streams(
        streams.data_ptr(), rows, count, hidden, update.data_ptr() if update is not None else None,
        update.stride(0) if update is not None else 0, retention.data_ptr() if update is not None else None,
        write.data_ptr() if update is not None else None, reads[0][0].data_ptr(), reads[0][1].data_ptr(),
        outs[0].data_ptr(), r2[0].data_ptr() if r2[0] is not None else None,
        r2[1].data_ptr() if r2[1] is not None else None, outs[1].data_ptr() if len(outs) > 1 else None, eps,
        ws.data_ptr(), _stream(streams)))
    return outs
