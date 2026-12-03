# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Experimental SM90 KDA CP wrapper for equally sized contiguous token slabs and preprocessed gates."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field

import torch
import torch.distributed as dist

from cudnn.linear_attention import ops


@dataclass(frozen=True)
class Span:
    document: int
    start: int
    stop: int


@dataclass(frozen=True)
class Layout:
    offsets: tuple
    first: Span
    last: Span
    preceding: range
    following: range

    @property
    def reusable_span(self):
        return bool(self.preceding and self.following) and self.first == self.last

    @classmethod
    def from_bounds(cls, bounds, size, rank):
        if not 0 <= rank < size or len(bounds) < 2 or bounds[0] != 0 or any(a >= b for a, b in zip(bounds, bounds[1:])):
            raise ValueError("expected strictly increasing packed boundaries starting at zero and a valid rank")
        slab, remainder = divmod(bounds[-1], size)
        if not slab or remainder:
            raise ValueError("packed stream must divide into nonempty equal slabs")
        lo, hi = rank * slab, (rank + 1) * slab
        first, last = bisect_right(bounds, lo) - 1, bisect_left(bounds, hi) - 1
        offsets = (0, *(x - lo for x in bounds[first + 1 : last + 1]), slab)
        return cls(
            offsets,
            Span(first, lo, min(hi, bounds[first + 1])),
            Span(last, max(lo, bounds[last]), hi),
            range(bounds[first] // slab, rank),
            range(rank + 1, (bounds[last + 1] - 1) // slab + 1),
        )


@dataclass
class Plan:
    layout: Layout
    group: object
    ranks: tuple
    cu: torch.Tensor
    tail_cu: torch.Tensor
    reuse_transition: bool
    ready: torch.cuda.Event
    inboxes: dict = field(default_factory=dict)


def prepare_kda_cp(bounds, group, *, reuse_transition=False):
    """Collectively prepare one immutable layout on the current device; issue calls in matching rank order."""
    size = dist.get_world_size(group)
    layout = Layout.from_bounds(bounds, size, dist.get_rank(group))
    ranks = tuple(dist.get_global_rank(group, i) for i in range(size))
    cu = torch.tensor(layout.offsets, device="cuda", dtype=torch.int32)
    tail_cu = cu[-2:] - layout.offsets[-2]
    dist.barrier(group=group, device_ids=[cu.device.index])
    return Plan(layout, group, ranks, cu, tail_cu, reuse_transition, torch.cuda.current_stream().record_event())


def exchange(plan, local, reverse, shapes):
    send, recv = plan.layout.following, plan.layout.preceding
    if reverse:
        send, recv = recv, send
    key = (reverse, shapes, torch.cuda.current_stream(plan.cu.device).cuda_stream)
    if key not in plan.inboxes:
        plan.inboxes[key] = tuple(torch.empty((len(recv), *shape), device=plan.cu.device, dtype=torch.float32) for shape in shapes)
    buffers = plan.inboxes[key]
    p2p = [dist.P2POp(dist.irecv, buf[slot], plan.ranks[peer], plan.group) for slot, peer in enumerate(recv) for buf in buffers]
    p2p.extend(dist.P2POp(dist.isend, src, plan.ranks[peer], plan.group) for peer in send for src in local)
    if p2p:
        for work in dist.batch_isend_irecv(p2p):
            work.wait()
    return buffers


def fold(rows, transitions, reverse, nseq):
    table = rows.new_zeros((nseq, *rows.shape[1:]))
    if len(rows):
        indices = reversed(range(len(rows))) if reverse else iter(range(len(rows)))
        state = rows[next(indices)]
        for i in indices:
            state = torch.baddbmm(rows[i], state, transitions[i])
        table[-1 if reverse else 0].copy_(state)
    return table


@dataclass
class Saved:
    inputs: tuple
    plan: Plan
    seed: torch.Tensor
    transition: torch.Tensor | None
    scale: float
    stream: torch.cuda.Stream


def scan_eligible(q, k, v, g, beta, dout, cu):
    """Eligibility of the one-span, unseeded #2787 request with no context or checkpoints."""
    return (
        q.ndim == 3
        and q.shape[-1] == 128
        and 0 < q.shape[1] <= 65535
        and q.shape == k.shape == v.shape == g.shape == dout.shape
        and beta.shape == q.shape[:2]
        and q.dtype == k.dtype == v.dtype == dout.dtype == torch.bfloat16
        and g.dtype == beta.dtype == torch.float32
        and cu.dtype == torch.int32
        and all(x.is_contiguous() for x in (q, k, g, beta, dout, cu))
    )


@torch.no_grad()
def kda_cp_forward(q, k, v, g, beta, *, plan, scale=None):
    """Compute local output and retain this invocation's transition only when both boundaries use it."""
    stream = torch.cuda.current_stream(plan.cu.device)
    stream.wait_event(plan.ready)
    layout = plan.layout
    xs = (q, k, v, g, beta)
    if any(x.shape[0] != layout.offsets[-1] or x.device != plan.cu.device for x in xs) or torch.backends.cuda.matmul.allow_tf32:
        raise ValueError("expected local slab and device with TF32 disabled for the boundary fold")
    scale = k.shape[-1] ** -0.5 if scale is None else scale
    shapes = ((g.shape[1], v.shape[-1], k.shape[-1]), (g.shape[1], k.shape[-1], k.shape[-1]))
    local = ()
    transition = None
    if layout.following:
        tail = slice(layout.offsets[-2], None)
        h, m = ops.kimi_delta_attention_summary(k[tail], v[tail], g[tail], beta[tail], plan.tail_cu, plan_name="kda_summary_hopper_cuda")
        local = (h[0], m[0])
        if plan.reuse_transition and layout.reusable_span:
            transition = m[0]
    rows, matrices = exchange(plan, local, False, shapes)
    seed = fold(rows, matrices, False, len(layout.offsets) - 1)
    out, _ = ops.kimi_delta_attention(*xs, plan.cu, scale, initial_state=seed, plan_name="kda_hopper_cuda")
    return out, Saved(xs, plan, seed, transition, scale, stream)


@torch.no_grad()
def kda_cp_backward(dout, saved):
    """Compute the five local gradients with the same FP32 two-tensor P2P payload in both modes."""
    plan, layout = saved.plan, saved.plan.layout
    q, k, v, g, beta = saved.inputs
    current = torch.cuda.current_stream(plan.cu.device)
    if current != saved.stream:
        current.wait_stream(saved.stream)
        for tensor in (*saved.inputs, saved.seed, saved.transition):
            if tensor is not None:
                tensor.record_stream(current)
    if dout.device != q.device or dout.shape != (q.shape[0], g.shape[1], v.shape[-1]):
        raise ValueError("upstream gradient must match the local output")
    shapes = ((g.shape[1], v.shape[-1], k.shape[-1]), (g.shape[1], k.shape[-1], k.shape[-1]))
    local = ()
    if layout.preceding:
        head = slice(0, layout.offsets[1])
        cu = plan.cu[:2]
        args = (q[head], k[head], g[head], beta[head], dout[head], cu)
        if saved.transition is not None and scan_eligible(q[head], k[head], v[head], g[head], beta[head], dout[head], cu):
            grad = ops.kimi_delta_attention_summary_bwd(*args, scale=saved.scale, output_transition=False, batch_invariant=True)
            local = (grad[0], saved.transition.transpose(-1, -2).contiguous())
        else:
            grad, t = ops.kimi_delta_attention_summary_bwd(*args, scale=saved.scale, output_transition=True, plan_name="kda_summary_hopper_cuda")
            local = (grad[0], t[0])
    rows, matrices = exchange(plan, local, True, shapes)
    dlast = fold(rows, matrices, True, len(layout.offsets) - 1)
    return torch.ops.cudnn.kimi_delta_attention_bwd(
        dout, *saved.inputs, plan.cu, saved.scale, initial_state=saved.seed, d_final_state=dlast, plan_name="kda_hopper_cuda"
    )[:5]
