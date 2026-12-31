"""LoRA terms of the routed experts that the CPU computes (--expert-compute cpu), on one rank.

The MoE layers with a CPU expert store (seventy.ops.cpu_experts.CpuExpertLayer, the attribute `cpu` of moe.MoE,
moe.Inkling2MoE and latent_moe.LatentMoE) compute the terms of their host picks in the CPU kernels: each adapter's parts
of those layers (the GPU parts of the expert sites, lora_mix.LinearPart) get host copies (A FP16 [local experts, rank,
k], B transposed FP16 [local experts, rank, n]), each mix slot's parts go into the layer's slot table when the slot is
written, and a LoRA step copies its step table to pinned memory once (cpu_experts.LoraStepBuffers). The GPU expert
pool's picks (seventy.ops.expert_pool) read the GPU parts with the CPU's sum order (csrc/lora_pool.cu), so a step does
not depend on what the pool holds.

seventy.lora_runtime.LoraRuntime calls add, write, drop and begin; the layers' CPU steps call step_buffers.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .ops import cpu_experts


class HostExperts:
    """The CPU expert layers of a LoRA runtime (lora_runtime.LoraRuntime) and their adapter copies."""

    def __init__(self, runtime):
        self.runtime = runtime
        self.sites: dict[int, tuple] = {}
        """Site index -> (CPU expert layer, target: 0 the gate/up product, 1 the down product)."""
        self.by_moe: dict[int, list[int]] = {}
        """id of a MoE layer with a CPU store -> the indices of its expert sites."""
        self.site_of: dict[tuple[int, int], object] = {}
        """(id of a MoE layer with a CPU store, target) -> its expert site (lora_mix.Site)."""
        for site in runtime.layout.sites:
            moe = getattr(site.linear, "moe", None)
            cpu = getattr(moe, "cpu", None)
            if cpu is None or not hasattr(cpu, "set_lora_slot"):
                continue
            target = 0 if site.linear.proj == "gate_up" else 1
            self.sites[site.index] = (cpu, target)
            self.by_moe.setdefault(id(moe), []).append(site.index)
            self.site_of[(id(moe), target)] = site
        self.copies: dict[str, dict[int, list]] = {}
        """Adapter name -> {site index: [(A, B transposed) in host memory per part]}."""
        self.buffers: cpu_experts.LoraStepBuffers | None = (cpu_experts.LoraStepBuffers()
                                                            if self.sites and runtime.device.type == "cuda" else None)

    def add(self, res) -> None:
        """Make the host copies of an adapter's parts on the CPU layers (res: lora_runtime.Resident). A part whose A is
        in host memory already (a pinned copy of --lora-memory) is read from there."""
        by_site = {}
        for index in self.sites:
            parts = res.parts.get(index)
            if not parts:
                continue
            by_site[index] = [(p.a if p.a.device.type == "cpu" else p.a.cpu(),
                               p.b_rows[:, :, :p.rank].transpose(1, 2).contiguous().cpu()) for p in parts]
        if by_site:
            self.copies[res.name] = by_site

    def write(self, slot: int, mix: tuple) -> None:
        """Write the parts of mix (adapter names and weights in stack order) into slot of every CPU layer: per target,
        the parts of each adapter in stack order (then the site's part order), with the factor of the GPU table
        (scale times weight in FP32) and consecutive u columns. Waits for the device first, so that no step that
        reads the slot runs."""
        if not self.sites:
            return
        self._idle()
        for indices in self.by_moe.values():
            cpu = self.sites[indices[0]][0]
            parts, cols = [], [0, 0]
            for name, weight in mix:
                for index in indices:
                    target = self.sites[index][1]
                    gpu = self.runtime.adapters[name].parts.get(index, ())
                    for p, (a, bt) in zip(gpu, self.copies.get(name, {}).get(index, ())):
                        parts.append(cpu_experts.LoraPart(a.data_ptr(), bt.data_ptr(), p.scale * float(weight), target,
                                                          p.y_col, p.n, p.rank, cols[target]))
                        cols[target] += p.rank
            cpu.set_lora_slot(slot, parts)

    def drop(self, slot: int) -> None:
        """Clear slot in every CPU layer (after the device is done with it)."""
        if not self.sites:
            return
        self._idle()
        for indices in self.by_moe.values():
            self.sites[indices[0]][0].set_lora_slot(slot, [])

    def _idle(self) -> None:
        """Wait until the runtime's device has done all its work (the steps that read the slot tables)."""
        if self.runtime.device.type == "cuda":
            torch.cuda.synchronize(self.runtime.device)

    def begin(self, step) -> None:
        """A LoRA step starts (step: lora_runtime.StepTables), or ends (None)."""
        if self.buffers is None:
            return
        if step is None:
            self.buffers.end()
        else:
            self.buffers.begin(step.entries, step.rows, step.n, step.total)

    def step_buffers(self, moe) -> cpu_experts.LoraStepBuffers | None:
        """The LoRA inputs for the CPU expert step of moe: the step's buffers when the step that runs now is a LoRA step
        and a loaded adapter has terms on moe's experts, else None (the CPU step then runs without LoRA inputs)."""
        indices = self.by_moe.get(id(moe))
        if not indices or self.runtime.step is None or self.buffers is None or self.buffers.src is None:
            return None
        if not any(self.runtime.site_groups.get(i, 0) for i in indices):
            return None
        return self.buffers

    def pool(self, moe, weight: torch.Tensor) -> PoolTerms | None:
        """The LoRA terms of the GPU expert pool's picks of moe in the step that runs now (weight: the routing weights
        FP32 [pairs] of the down terms), or None when the step adds no terms on moe's experts (step_buffers)."""
        return PoolTerms(self, moe, weight) if self.step_buffers(moe) is not None else None

    def pool_terms(self, moe, target: int, x: torch.Tensor, ids: torch.Tensor, cols: int,
                   y: torch.Tensor | None = None, weight: torch.Tensor | None = None) -> torch.Tensor | None:
        """The LoRA terms of the GPU expert pool's picks of moe (ids: int32 [pairs], the pool picks' global expert ids,
        -1 elsewhere) in the CPU kernels' order (kernels.lora_pool_shrink / lora_pool_expand): target 0, the W1 terms
        of the token rows x (FP16 [step rows, dim]) as FP32 [pairs, cols] (-0.0 where no part holds an output; for
        expert_pool's pool_gated and pool_relu2 kernels), or None when the step has no adapter terms on the layer;
        target 1, the down terms of the hidden rows x (FP16 [pairs, width]) added to y (FP32 [pairs, cols]) with the
        routing weights weight (FP32 [pairs]), returns y. The grids hold every item of a step of the step's rows."""
        from .lora_mix import LORA_U_COLS
        from .ops import kernels

        rt, st = self.runtime, self.runtime.step
        site = self.site_of.get((id(moe), target))
        if site is None or st is None or not rt.site_groups.get(site.index):
            return y
        pairs = ids.numel()
        u = torch.empty(pairs, LORA_U_COLS, dtype=torch.float32, device=x.device)
        picks = st.total * moe.top_k
        args = (rt.parts, site.offset, rt.layout.stride, rt.heads, site.index, len(rt.layout.sites), st.entries, st.n,
                st.rows, ids, moe.top_k, moe.e0, moe.e1)
        kernels.lora_pool_shrink(*args, x, target == 1, u, max(1, min(-(-picks * rt.site_groups[site.index] // 4),
                                                                       65535)))
        if y is None:
            y = torch.full((pairs, cols), -0.0, dtype=torch.float32, device=x.device)
        kernels.lora_pool_expand(*args, u, y, weight if target == 1 else None,
                                 max(1, min(-(-picks * -(-cols // 32) // 4), 65535)))
        return y


@dataclass
class PoolTerms:
    """The LoRA terms of one MoE layer's GPU expert pool picks in a step (seventy.ops.expert_pool.ExpertPool.gated_rows,
    relu2_rows): the runtime's host side, the layer and the routing weights FP32 [pairs] of the down terms."""

    host: HostExperts
    moe: object
    weight: torch.Tensor

    def w1(self, x: torch.Tensor, pool_ids: torch.Tensor, cols: int) -> torch.Tensor | None:
        """The W1 terms of the pool picks (FP32 [pairs, cols], -0.0 where none) of the token rows x."""
        return self.host.pool_terms(self.moe, 0, x, pool_ids, cols)

    def down(self, h: torch.Tensor, pool_ids: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        """out (FP32 [pairs, dim]) with the down terms of the pool picks of the hidden rows h added."""
        return self.host.pool_terms(self.moe, 1, h, pool_ids, out.shape[1], out, self.weight)
