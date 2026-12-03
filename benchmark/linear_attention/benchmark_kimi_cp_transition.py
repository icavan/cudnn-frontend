# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare full reverse summaries with forward-transition reuse under the same NCCL P2P schedule."""

import argparse
from contextlib import ExitStack
from itertools import accumulate
import json
import os
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist

import kimi_cp_transition as cp
from cudnn.linear_attention.hopper import summary_engine


def documents(layout, size):
    if layout == "sample":
        return [700, 1700, 100, 500, 1096]
    if layout == "packed":
        return [1024] * 20 + [120832] * 2
    if layout == "aligned":
        return [262144 // size] * size
    return [262144]


def inputs(n, h, rank):
    gen = torch.Generator(device="cuda").manual_seed(7391 + rank)

    def randn():
        return torch.randn(n, h, 128, device="cuda", generator=gen)

    q, k = [torch.nn.functional.normalize(randn(), dim=-1).bfloat16() for _ in range(2)]
    v, do = [(randn() * 0.25).bfloat16() for _ in range(2)]
    g = torch.empty_like(q, dtype=torch.float32).uniform_(0.98, 1, generator=gen).log_()
    beta = torch.rand(n, h, device="cuda", generator=gen)
    return (q, k, v, g, beta), do


def verify_whole(dout, outputs, bounds, rank, size, h):
    from cudnn.linear_attention.ops import kimi_delta_attention

    slab = len(dout)
    copies = [inputs(slab, h, r) for r in range(size)]
    leaves = [torch.cat([x[0][i] for x in copies]).requires_grad_() for i in range(5)]
    dy = torch.cat([x[1] for x in copies])
    ref = kimi_delta_attention(*leaves, bounds.cuda())[0]
    grads = torch.autograd.grad(ref, leaves, dy)
    errors = []
    for i, (value, expected) in enumerate(zip(outputs, (ref, *grads), strict=True)):
        expected = expected[rank * slab : (rank + 1) * slab].float()
        err = (value.float() - expected).norm() / expected.norm().clamp_min(1e-16)
        errors.append(err.item())
        if not err.item() < (0.02 if i == 0 else 0.05):
            raise AssertionError(f"rank {rank} output {i}: relative RMS {err.item()}")
    return errors


def observe(plan, xs, dout):
    """Audit actual plan launches, wire payload and both boundary folds outside timing."""
    launches, seeds, traffic = [], [], []

    def record_launch(original):
        def wrapped(self, *args):
            launches.append((self.is_bwd, self.plan_name))
            return original(self, *args)

        return wrapped

    exchange = cp.exchange

    def record_exchange(plan, local, reverse, shapes):
        result = exchange(plan, local, reverse, shapes)
        destinations = plan.layout.preceding if reverse else plan.layout.following
        traffic.append((sum(x.nbytes for x in local) * len(destinations), sum(x.nbytes for x in result)))
        return result

    fold = cp.fold

    def record_fold(rows, matrices, reverse, nseq):
        result = fold(rows, matrices, reverse, nseq)
        state = result[-1 if reverse else 0]
        oracle = torch.zeros_like(state, dtype=torch.float64)
        for i in reversed(range(len(rows))) if reverse else range(len(rows)):
            oracle = oracle @ matrices[i].double() + rows[i].double()
        error = (state.double() - oracle).norm(dim=(-1, -2)) / oracle.norm(dim=(-1, -2)).clamp_min(1e-12)
        assert (error < 1e-5).all().item(), error.max().item()
        seeds.append(state.clone())
        return result

    with ExitStack() as stack:
        for cls in (summary_engine.KdaSummaryHopperPlan, summary_engine.KdaSummaryHopperScanPlan):
            stack.enter_context(patch.object(cls, "_launch", record_launch(cls._launch)))
        stack.enter_context(patch.object(cp, "fold", record_fold))
        stack.enter_context(patch.object(cp, "exchange", record_exchange))
        out, saved = cp.kda_cp_forward(*xs, plan=plan)
        grads = cp.kda_cp_backward(dout, saved)
    return (out, *grads, *seeds), launches, traffic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", choices=["sample", "packed", "aligned", "long"], default="packed")
    parser.add_argument("--heads", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--reference", action="store_true", help="compare both variants against unsplit autograd on a small layout")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.heads < 1 or args.steps < 1 or args.repeats < 1 or args.warmup < 0:
        parser.error("heads, steps and repeats must be positive and warmup must be nonnegative")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    torch.backends.cuda.matmul.allow_tf32 = False
    dist.init_process_group("nccl")
    rank, size = dist.get_rank(), dist.get_world_size()
    bounds = [0, *accumulate(documents(args.layout, size))]
    plans = [cp.prepare_kda_cp(bounds, dist.group.WORLD, reuse_transition=reuse) for reuse in (False, True)]
    xs, dout = inputs(bounds[-1] // size, args.heads, rank)
    audits = []
    reference = None
    for plan in plans:
        values, launches, traffic = observe(plan, xs, dout)
        scan = (True, "kda_summary_hopper_scan")
        layout = plan.layout
        hit = plan.reuse_transition and bool(layout.preceding and layout.following) and layout.first == layout.last
        assert launches.count(scan) == int(hit)
        assert len(launches) == int(bool(layout.preceding)) + int(bool(layout.following))
        if reference is None:
            reference = values
            posted = traffic
        assert traffic == posted
        errors = []
        for idx, (x, ref) in enumerate(zip(values, reference, strict=True)):
            diff = (x.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-12)
            errors.append(diff.item())
            if idx in (0, 6):
                assert torch.equal(x.view(torch.uint8), ref.view(torch.uint8))
            elif not errors[-1] < 0.05:
                raise AssertionError(f"rank {rank}, value {idx}, relative RMS {errors[-1]}")
        whole = verify_whole(dout, values[:6], torch.tensor(bounds, dtype=torch.int32), rank, size, args.heads) if args.reference else None
        audits.append(dict(launches=launches, reuse_hits=launches.count(scan), traffic=traffic, relative_rms=errors, unsplit_relative_rms=whole))
    del reference, values, x, ref
    audits_by_rank = [None] * size
    dist.all_gather_object(audits_by_rank, audits)
    slab = bounds[-1] // size
    spans = [(hi - 1) // slab - lo // slab + 1 for lo, hi in zip(bounds[:-1], bounds[1:])]
    group_bytes = sum(n * (n - 1) // 2 for n in spans) * 2 * args.heads * 128 * 128 * 4
    for variant in range(2):
        for direction in range(2):
            for counter in range(2):
                assert sum(pair[variant]["traffic"][direction][counter] for pair in audits_by_rank) == group_bytes
    # Both variants use the same scratch inbox allocation on each rank.
    plans[1].inboxes = plans[0].inboxes
    records = []
    for rep in range(args.repeats):
        for idx in (0, 1) if rep % 2 == 0 else (1, 0):
            plan = plans[idx]

            def step():
                _, saved = cp.kda_cp_forward(*xs, plan=plan)
                cp.kda_cp_backward(dout, saved)

            for _ in range(args.warmup):
                step()
            torch.cuda.synchronize()
            dist.barrier(device_ids=[dout.device.index])
            torch.cuda.reset_peak_memory_stats()
            events = [[torch.cuda.Event(enable_timing=True) for _ in range(3)] for _ in range(args.steps)]
            for start, mid, end in events:
                start.record()
                out, saved = cp.kda_cp_forward(*xs, plan=plan)
                mid.record()
                grads = cp.kda_cp_backward(dout, saved)
                end.record()
                del out, saved, grads
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated()
            times = torch.tensor([[a.elapsed_time(c), a.elapsed_time(b), b.elapsed_time(c)] for a, b, c in events], device="cuda")
            per_rank = [torch.empty_like(times) for _ in range(size)]
            dist.all_gather(per_rank, times)
            per_rank = torch.stack(per_rank)
            times = per_rank.amax(dim=0)
            rank_medians = per_rank.quantile(0.5, dim=1).tolist()
            peaks = [None] * size
            dist.all_gather_object(peaks, peak)
            record = dict(
                repeat=rep,
                reuse=plan.reuse_transition,
                p50_ms=times[:, 0].quantile(0.5).item(),
                p95_ms=times[:, 0].quantile(0.95).item(),
                fwd_p50_ms=times[:, 1].median().item(),
                bwd_p50_ms=times[:, 2].median().item(),
                peak_bytes=peaks,
                rank_p50_step_fwd_bwd_ms=rank_medians,
            )
            records.append(record)
            if rank == 0:
                print(record, flush=True)
                if args.output:
                    args.output.write_text(json.dumps(dict(config=vars(args) | {"output": str(args.output)}, ranks=audits_by_rank, timings=records), indent=2))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
