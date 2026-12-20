"""The penalty count kernel (csrc/penalty_counts.cu) against SlotPenalties.add in PyTorch (on the CPU)."""

import pytest
import torch

from seventy.engine.penalties import SlotPenalties

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("batch,k,kl,count_dtype", [(1, 1, 1, torch.int64), (8, 1, 0, torch.int64),
                                                     (5, 4, 4, torch.int32), (3, 5, 5, torch.int64)])
def test_penalty_counts_match_pytorch(batch, k, kl, count_dtype):
    g = torch.Generator().manual_seed(batch * 10 + k)
    lo, hi = 1000, 1500
    cpu = SlotPenalties(10, (lo, hi), torch.device("cpu"))
    cpu.counts.copy_(torch.randint(0, 4, cpu.counts.shape, generator=g, dtype=torch.int32))
    gpu = SlotPenalties(10, (lo, hi), torch.device("cuda"))
    gpu.counts.copy_(cpu.counts)
    slots = torch.randperm(10, generator=g)[:batch].int()
    tokens = torch.randint(800, 1700, (batch, k), generator=g)
    count = torch.randint(0, k + 1, (batch,), generator=g).to(count_dtype)
    leaving = None
    if kl:
        leaving = torch.randint(800, 1700, (batch, kl), generator=g)
        leaving[torch.rand(batch, kl, generator=g) < 0.3] = -1
    cpu.add(slots, tokens, count, leaving)
    gpu.add(slots.cuda(), tokens.cuda(), count.cuda(), leaving.cuda() if leaving is not None else None)
    assert torch.equal(gpu.counts.cpu(), cpu.counts)


def test_penalty_counts_in_a_cuda_graph():
    state = SlotPenalties(4, (0, 300), torch.device("cuda"))
    slots = torch.tensor([2, 0], dtype=torch.int32, device="cuda")
    tokens = torch.tensor([[5], [299]], device="cuda")
    ones = torch.ones(2, dtype=torch.long, device="cuda")
    leaving = torch.tensor([[-1], [5]], device="cuda")
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        state.add(slots, tokens, ones, leaving)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        state.add(slots, tokens, ones, leaving)
    graph.replay()
    graph.replay()
    torch.cuda.synchronize()
    counts = state.counts.cpu()
    assert counts[2, 5].item() == 3 and counts[0, 299].item() == 3 and counts[0, 5].item() == -3
    assert counts.sum().item() == 3
