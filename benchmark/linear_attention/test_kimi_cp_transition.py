# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from itertools import accumulate

import pytest
import torch

import kimi_cp_transition as cp
from kimi_cp_transition import Layout, Span, scan_eligible


def test_cp16_boundaries():
    bounds = [0, *accumulate([1024] * 20 + [120832] * 2)]
    layouts = [Layout.from_bounds(bounds, 16, rank) for rank in range(16)]
    assert [rank for rank, layout in enumerate(layouts) if layout.reusable_span] == [*range(2, 8), *range(9, 15)]
    assert layouts[8].first == Span(20, 131072, 141312)
    assert layouts[8].last == Span(21, 141312, 147456)
    assert layouts[8].preceding and layouts[8].following
    assert not layouts[8].reusable_span


def test_no_cached_transition_at_document_or_rank_end():
    assert not any(Layout.from_bounds([0, 16, 32], 2, rank).reusable_span for rank in range(2))
    assert [Layout.from_bounds([0, 48], 3, rank).reusable_span for rank in range(3)] == [False, True, False]


@pytest.mark.parametrize("change", ["none", "offsets64", "padded_do", "unequal_heads", "fp16", "width64"])
def test_scan_layout_gate(change):
    h, d = 2, 64 if change == "width64" else 128
    q = torch.empty(8, h, d, dtype=torch.float16 if change == "fp16" else torch.bfloat16)
    k = q[:, :1] if change == "unequal_heads" else q
    g = torch.empty_like(q, dtype=torch.float32)
    beta = torch.empty(8, h)
    dout = torch.empty(8, 2 * h, d, dtype=q.dtype)[:, :h] if change == "padded_do" else q
    cu = torch.tensor([0, 8], dtype=torch.int64 if change == "offsets64" else torch.int32)
    assert scan_eligible(q, k, q, g, beta, dout, cu) == (change == "none")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA tensors and streams")
def test_interleaved_forwards_and_padded_gradient(monkeypatch, request):
    # Isolate the wrapper's ownership, routing and wire orientation from NCCL.
    device = torch.device("cuda", torch.cuda.current_device())
    layout = Layout.from_bounds([0, 24], 3, 1)
    cu = torch.tensor(layout.offsets, device=device, dtype=torch.int32)
    plan = cp.Plan(layout, None, (), cu, cu, True, torch.cuda.current_stream().record_event())
    original_tf32 = torch.backends.cuda.matmul.allow_tf32
    request.addfinalizer(lambda: setattr(torch.backends.cuda.matmul, "allow_tf32", original_tf32))
    torch.backends.cuda.matmul.allow_tf32 = False
    q = torch.zeros(8, 1, 128, dtype=torch.bfloat16, device=device)
    g = q.float()
    beta = torch.ones(8, 1, device=device)
    matrix = torch.arange(128**2, device=device, dtype=torch.float32).reshape(1, 1, 128, 128)
    matrices = [matrix, matrix + 1]
    produced = iter(matrices)
    monkeypatch.setattr(cp.ops, "kimi_delta_attention_summary", lambda *a, **kw: (matrix, next(produced)))
    monkeypatch.setattr(cp.ops, "kimi_delta_attention", lambda *a, **kw: (q, None))
    monkeypatch.setattr(torch.ops.cudnn, "kimi_delta_attention_bwd", lambda *a, **kw: (q,) * 5)
    reverse_requests = []

    def reverse(*args, output_transition, **kwargs):
        reverse_requests.append(output_transition)
        return (matrix, -matrix) if output_transition else matrix

    monkeypatch.setattr(cp.ops, "kimi_delta_attention_summary_bwd", reverse)

    sent = []

    def exchange(plan, local, reverse, shapes):
        if reverse:
            assert local[1].is_contiguous()
            sent.append(local[1].clone())
        return tuple(torch.empty((0, *shape), device=device) for shape in shapes)

    monkeypatch.setattr(cp, "exchange", exchange)
    _, a = cp.kda_cp_forward(q, q, q, g, beta, plan=plan)
    _, b = cp.kda_cp_forward(q, q, q, g, beta, plan=plan)
    cp.kda_cp_backward(q, b)
    cp.kda_cp_backward(q, a)
    padded = q.new_empty((8, 2, 128))[:, :1]
    cp.kda_cp_backward(padded, a)
    assert reverse_requests == [False, False, True]
    for actual, expected in zip(sent, (matrices[1][0].mT, matrices[0][0].mT, -matrix[0]), strict=True):
        assert torch.equal(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="requires SM90 KDA summary plans")
def test_transition_transpose_matches_full_reverse():
    from benchmark_kimi_cp_transition import inputs

    # At this length the transition has not decayed to zero. A wrong orientation
    # must be distinguishable even if a long-context gradient check passes.
    (q, k, v, g, beta), dout = inputs(97, 2, 0)
    cu = torch.tensor([0, len(q)], device=q.device, dtype=torch.int32)
    _, m = cp.ops.kimi_delta_attention_summary(k, v, g, beta, cu, plan_name="kda_summary_hopper_cuda")
    _, t = cp.ops.kimi_delta_attention_summary_bwd(q, k, g, beta, dout, cu, output_transition=True, plan_name="kda_summary_hopper_cuda")
    assert (m - t).norm() > 0.01 * t.norm()
    torch.testing.assert_close(m.mT, t, atol=1e-5, rtol=1e-4)
