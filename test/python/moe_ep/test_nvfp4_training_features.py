# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for essential NVFP4 MoE-EP training features:
- In-place FP32 wgrad accumulation (accumulate_wgrad=True, unit & non-unit norms)
- 2D 16x16 weight quantization factory (from_master_2d, bitwise W/W^T consistency)
- Hardware Blackwell Stochastic Rounding (stochastic_rounding=True)
- Symmetric 16-pt RHT on wgrad (rht_wgrad=True)
- FC1 Activation Recomputation (recompute_fc1=True, fused & non-fused)
- PyTorch autograd.Function drop-in wrapper (nvfp4_moe_ep_apply)
"""

from dataclasses import fields
import pytest
import torch

from cudnn.moe_ep import (
    MoeEp,
    MoeEpConfig,
    MoeEpDataPathConfig,
    MoeEpModelConfig,
    MoeEpNvfp4ForwardWeights,
    MoeEpNvfp4FusedForwardWeights,
    MoeEpParallelConfig,
    MoeEpTrainingBackwardOutputs,
    MoeEpTrainingForwardOutputs,
    MoeFormat,
    nvfp4_moe_ep_apply,
)


def _require_sm100():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    major, _ = torch.cuda.get_device_capability()
    if major < 10:
        pytest.skip(f"SM100+ required, got SM{major}")


def _alloc(reqs, cls, device):
    return cls(**{f.name: torch.empty(reqs[f.name][0], dtype=reqs[f.name][2], device=device) for f in fields(cls) if f.name in reqs})


def _make_inputs(t=64, h=256, i=256, e=4, k=2, seed=7):
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((t, h), dtype=torch.bfloat16, device=device, generator=gen)
    dy = torch.randn((t, h), dtype=torch.bfloat16, device=device, generator=gen)
    ids = torch.randint(0, e, (t, k), dtype=torch.int32, device=device, generator=gen)
    # Ensure distinct experts per token for clean routing.
    ids[:, 1] = (ids[:, 0] + 1) % e
    prob = torch.rand((t, k), dtype=torch.float32, device=device, generator=gen)
    w1 = torch.randn((e, 2 * i, h), dtype=torch.bfloat16, device=device, generator=gen) * 0.2
    w2 = torch.randn((e, h, i), dtype=torch.bfloat16, device=device, generator=gen) * 0.2
    return x, dy, ids, prob, w1, w2


@pytest.mark.parametrize("nonunit", [False, True])
def test_accumulate_wgrad_and_2d_weights(nonunit):
    _require_sm100()
    t, h, i, e, k = 64, 256, 256, 4, 2
    x1, dy1, ids1, p1, w1, w2 = _make_inputs(t, h, i, e, k, seed=11)
    x2, dy2, ids2, p2, _, _ = _make_inputs(t, h, i, e, k, seed=29)
    device = x1.device

    fw, bw = MoeEpNvfp4ForwardWeights.from_master_2d(w1, w2, w1_norm=1.5 if nonunit else 1.0, w2_norm=2.0 if nonunit else 1.0)
    fused_fw = MoeEpNvfp4FusedForwardWeights.from_logical(fw)

    path = MoeEpDataPathConfig(
        compute_format=MoeFormat.NVFP4,
        gate_up_clamp=7.0,
        nvfp4_fused_forward=True,
        dy_norm=2.5 if nonunit else 1.0,
        dgu_norm=3.0 if nonunit else 1.0,
        x_wgrad_norm=1.5 if nonunit else 1.0,
        a_wgrad_norm=2.0 if nonunit else 1.0,
    )
    cfg = MoeEpConfig(
        model=MoeEpModelConfig(num_experts=e, hidden_size=h, intermediate_size=i, top_k=k),
        parallel=MoeEpParallelConfig(ep_group=None, max_tokens_per_rank=t),
        data_path=path,
        validation_mode="trusted",
    )
    with MoeEp(cfg) as op:
        reqs = op.prepare_training(device=device)
        rec = _alloc(reqs, MoeEpTrainingForwardOutputs, device)
        out = _alloc(reqs, MoeEpTrainingBackwardOutputs, device)

        # Separate runs for microbatch 1 and 2
        dw1_1, dw2_1 = torch.empty((e, 2 * i, h), dtype=torch.float32, device=device), torch.empty((e, h, i), dtype=torch.float32, device=device)
        dw1_2, dw2_2 = torch.empty_like(dw1_1), torch.empty_like(dw2_1)
        op.training_forward(x1, ids1, p1, weights=fused_fw, out=rec)
        op.training_backward(dy1, ids1, p1, weights=bw, forward_record=rec, out=out, dw1=dw1_1, dw2=dw2_1)
        op.training_forward(x2, ids2, p2, weights=fused_fw, out=rec)
        op.training_backward(dy2, ids2, p2, weights=bw, forward_record=rec, out=out, dw1=dw1_2, dw2=dw2_2)

        # In-place TMA accumulated run across both microbatches
        dw1_acc, dw2_acc = torch.zeros_like(dw1_1), torch.zeros_like(dw2_1)
        op.training_forward(x1, ids1, p1, weights=fused_fw, out=rec)
        op.training_backward(dy1, ids1, p1, weights=bw, forward_record=rec, out=out, dw1=dw1_acc, dw2=dw2_acc, accumulate_wgrad=True)
        op.training_forward(x2, ids2, p2, weights=fused_fw, out=rec)
        op.training_backward(dy2, ids2, p2, weights=bw, forward_record=rec, out=out, dw1=dw1_acc, dw2=dw2_acc, accumulate_wgrad=True)

        torch.testing.assert_close(dw1_acc, dw1_1 + dw1_2, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(dw2_acc, dw2_1 + dw2_2, rtol=1e-4, atol=1e-4)


def test_stochastic_rounding_and_rht_wgrad():
    _require_sm100()
    t, h, i, e, k = 64, 256, 256, 4, 2
    x, dy, ids, p, w1, w2 = _make_inputs(t, h, i, e, k, seed=17)
    device = x.device
    fw, bw = MoeEpNvfp4ForwardWeights.from_master_2d(w1, w2, fused_forward=True)

    # Reference RNE without RHT
    base_cfg = MoeEpConfig(
        model=MoeEpModelConfig(num_experts=e, hidden_size=h, intermediate_size=i, top_k=k),
        parallel=MoeEpParallelConfig(ep_group=None, max_tokens_per_rank=t),
        data_path=MoeEpDataPathConfig(compute_format=MoeFormat.NVFP4, gate_up_clamp=7.0, nvfp4_fused_forward=True),
        validation_mode="trusted",
    )
    sr_rht_cfg = MoeEpConfig(
        model=MoeEpModelConfig(num_experts=e, hidden_size=h, intermediate_size=i, top_k=k),
        parallel=MoeEpParallelConfig(ep_group=None, max_tokens_per_rank=t),
        data_path=MoeEpDataPathConfig(
            compute_format=MoeFormat.NVFP4,
            gate_up_clamp=7.0,
            nvfp4_fused_forward=True,
            stochastic_rounding=True,
            rht_wgrad=True,
        ),
        validation_mode="trusted",
    )
    with MoeEp(base_cfg) as op_ref, MoeEp(sr_rht_cfg) as op_sr:
        req_r = op_ref.prepare_training(device=device)
        rec_r, out_r = _alloc(req_r, MoeEpTrainingForwardOutputs, device), _alloc(req_r, MoeEpTrainingBackwardOutputs, device)
        dw1_r, dw2_r = torch.empty((e, 2 * i, h), dtype=torch.float32, device=device), torch.empty((e, h, i), dtype=torch.float32, device=device)
        op_ref.training_forward(x, ids, p, weights=fw, out=rec_r)
        dx_r, dp_r, _ = op_ref.training_backward(dy, ids, p, weights=bw, forward_record=rec_r, out=out_r, dw1=dw1_r, dw2=dw2_r)

        req_s = op_sr.prepare_training(device=device)
        rec_s, out_s = _alloc(req_s, MoeEpTrainingForwardOutputs, device), _alloc(req_s, MoeEpTrainingBackwardOutputs, device)
        dw1_s1, dw2_s1 = torch.empty_like(dw1_r), torch.empty_like(dw2_r)
        dw1_s2, dw2_s2 = torch.empty_like(dw1_r), torch.empty_like(dw2_r)
        dw1_s3, dw2_s3 = torch.empty_like(dw1_r), torch.empty_like(dw2_r)
        op_sr.training_forward(x, ids, p, weights=fw, out=rec_s)
        dx_1, dp_1, _ = op_sr.training_backward(dy, ids, p, weights=bw, forward_record=rec_s, out=out_s, dw1=dw1_s1, dw2=dw2_s1, rng_seed=77, rng_offset=1)
        dx_2, dp_2, _ = op_sr.training_backward(dy, ids, p, weights=bw, forward_record=rec_s, out=out_s, dw1=dw1_s2, dw2=dw2_s2, rng_seed=77, rng_offset=1)
        dx_3, dp_3, _ = op_sr.training_backward(dy, ids, p, weights=bw, forward_record=rec_s, out=out_s, dw1=dw1_s3, dw2=dw2_s3, rng_seed=77, rng_offset=9)

        # Same (seed, offset) is bitwise deterministic; different offset produces distinct SR draws.
        assert torch.equal(dx_1.view(torch.uint8), dx_2.view(torch.uint8))
        assert torch.equal(dw1_s1.view(torch.uint8), dw1_s2.view(torch.uint8))
        assert not torch.equal(dw1_s1.view(torch.uint8), dw1_s3.view(torch.uint8))
        # Single-draw SR variance across two cascaded 4-bit GEMMs is ~20-25%; average across 16 draws
        # reduces variance cleanly relative to RNE and stays well within 4-bit quantization noise.
        err_dx_1 = ((dx_1.float() - dx_r.float()).norm() / dx_r.float().norm()).item()
        err_dw1_1 = ((dw1_s1 - dw1_r).norm() / dw1_r.norm()).item()
        err_dw2_1 = ((dw2_s1 - dw2_r).norm() / dw2_r.norm()).item()
        assert err_dx_1 < 0.30 and err_dw1_1 < 0.35 and err_dw2_1 < 0.30
        dx_avg = torch.zeros_like(dx_r, dtype=torch.float32)
        dw1_avg = torch.zeros_like(dw1_r)
        dw2_avg = torch.zeros_like(dw2_r)
        for off in range(16):
            dxi, _, _ = op_sr.training_backward(dy, ids, p, weights=bw, forward_record=rec_s, out=out_s, dw1=dw1_s3, dw2=dw2_s3, rng_seed=77, rng_offset=off)
            dx_avg += dxi.float()
            dw1_avg += dw1_s3
            dw2_avg += dw2_s3
        err_dx_16 = ((dx_avg / 16.0 - dx_r.float()).norm() / dx_r.float().norm()).item()
        err_dw1_16 = ((dw1_avg / 16.0 - dw1_r).norm() / dw1_r.norm()).item()
        err_dw2_16 = ((dw2_avg / 16.0 - dw2_r).norm() / dw2_r.norm()).item()
        assert err_dx_16 < err_dx_1 * 0.75 and err_dx_16 < 0.18
        assert err_dw1_16 < err_dw1_1 * 0.85 and err_dw1_16 < 0.22
        assert err_dw2_16 < err_dw2_1 * 0.80 and err_dw2_16 < 0.18


def test_recompute_fc1_fused_forward_and_backward():
    _require_sm100()
    t, h, i, e, k = 64, 256, 256, 4, 2
    x, dy, ids, p, w1, w2 = _make_inputs(t, h, i, e, k, seed=23)
    device = x.device
    fw_log, bw = MoeEpNvfp4ForwardWeights.from_master_2d(w1, w2, fused_forward=False)
    fw_fused = MoeEpNvfp4FusedForwardWeights.from_logical(fw_log)

    cfg_full = MoeEpConfig(
        model=MoeEpModelConfig(num_experts=e, hidden_size=h, intermediate_size=i, top_k=k),
        parallel=MoeEpParallelConfig(ep_group=None, max_tokens_per_rank=t),
        data_path=MoeEpDataPathConfig(compute_format=MoeFormat.NVFP4, gate_up_clamp=7.0, nvfp4_fused_forward=True, recompute_fc1=False),
        validation_mode="trusted",
    )
    cfg_recomp = MoeEpConfig(
        model=MoeEpModelConfig(num_experts=e, hidden_size=h, intermediate_size=i, top_k=k),
        parallel=MoeEpParallelConfig(ep_group=None, max_tokens_per_rank=t),
        data_path=MoeEpDataPathConfig(compute_format=MoeFormat.NVFP4, gate_up_clamp=7.0, nvfp4_fused_forward=True, recompute_fc1=True),
        validation_mode="trusted",
    )
    with MoeEp(cfg_full) as op_f, MoeEp(cfg_recomp) as op_r:
        req_f = op_f.prepare_training(device=device)
        req_r = op_r.prepare_training(device=device)
        # Recompute must omit fc1_preact, saved_a, saved_sfa from requirements!
        for omitted in ("fc1_preact", "saved_a", "saved_sfa"):
            assert omitted in req_f and omitted not in req_r

        rec_f, out_f = _alloc(req_f, MoeEpTrainingForwardOutputs, device), _alloc(req_f, MoeEpTrainingBackwardOutputs, device)
        rec_r, out_r = _alloc(req_r, MoeEpTrainingForwardOutputs, device), _alloc(req_r, MoeEpTrainingBackwardOutputs, device)
        dw1_f, dw2_f = torch.empty((e, 2 * i, h), dtype=torch.float32, device=device), torch.empty((e, h, i), dtype=torch.float32, device=device)
        dw1_r, dw2_r = torch.empty_like(dw1_f), torch.empty_like(dw2_f)

        y_f = op_f.training_forward(x, ids, p, weights=fw_fused, out=rec_f)
        dx_f, dp_f, _ = op_f.training_backward(dy, ids, p, weights=bw, forward_record=rec_f, out=out_f, dw1=dw1_f, dw2=dw2_f)

        y_r = op_r.training_forward(x, ids, p, weights=fw_fused, out=rec_r)
        dx_r, dp_r, _ = op_r.training_backward(dy, ids, p, weights=bw, forward_record=rec_r, out=out_r, dw1=dw1_r, dw2=dw2_r, forward_weights=fw_fused)

        # Forward outputs match bitwise (same MegaMoE math!).
        assert torch.equal(y_f.view(torch.uint8), y_r.view(torch.uint8))
        # Backward dx, dp, dw1 match tightly; dw2 matches within FP4 single-vs-double quant tolerance.
        torch.testing.assert_close(dx_r, dx_f, rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(dp_r, dp_f, rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(dw1_r, dw1_f, rtol=1e-3, atol=1e-3)
        assert (dw2_r - dw2_f).norm() / dw2_f.norm() < 0.15


def test_pytorch_autograd_wrapper():
    _require_sm100()
    t, h, i, e, k = 64, 256, 256, 4, 2
    x0, dy, ids, p0, w10, w20 = _make_inputs(t, h, i, e, k, seed=31)
    device = x0.device

    cfg = MoeEpConfig(
        model=MoeEpModelConfig(num_experts=e, hidden_size=h, intermediate_size=i, top_k=k),
        parallel=MoeEpParallelConfig(ep_group=None, max_tokens_per_rank=t),
        data_path=MoeEpDataPathConfig(
            compute_format=MoeFormat.NVFP4,
            gate_up_clamp=7.0,
            nvfp4_fused_forward=True,
            recompute_fc1=True,
            rht_wgrad=True,
            stochastic_rounding=True,
        ),
        validation_mode="trusted",
    )
    with MoeEp(cfg) as op:
        op.prepare_training(device=device)
        x = x0.clone().requires_grad_(True)
        p = p0.clone().requires_grad_(True)
        w1 = w10.clone().requires_grad_(True)
        w2 = w20.clone().requires_grad_(True)
        main_g1 = torch.zeros((e, 2 * i, h), dtype=torch.float32, device=device)
        main_g2 = torch.zeros((e, h, i), dtype=torch.float32, device=device)

        y = nvfp4_moe_ep_apply(x, p, w1, w2, ids, op, accumulate_wgrad=True, w1_main_grad=main_g1, w2_main_grad=main_g2, rng_seed=5, rng_offset=1)
        loss = (y.float() * dy.float()).sum()
        loss.backward()

        assert x.grad is not None and x.grad.shape == x.shape and torch.isfinite(x.grad).all()
        assert p.grad is not None and p.grad.shape == p.shape and torch.isfinite(p.grad).all()
        assert main_g1.abs().sum() > 0 and torch.isfinite(main_g1).all()
        assert main_g2.abs().sum() > 0 and torch.isfinite(main_g2).all()


def test_recompute_fc1_odd_tile_and_inplace_weight_update():
    """Verify recompute_fc1 odd-tile _tile_run fallback, compact_training_record, and in-place weight mutations."""
    _require_sm100()
    t, h, i, e, k = 64, 256, 256, 4, 2
    x, dy, ids, p, w1_a, w2_a = _make_inputs(t, h, i, e, k, seed=41)
    _, _, _, _, w1_b, w2_b = _make_inputs(t, h, i, e, k, seed=43)
    device = x.device
    # Route exclusively to experts 0, 1, 2 (3 active tiles -> odd live_tiles exercises _tile_run!).
    ids_odd = torch.stack([torch.arange(t, device=device, dtype=torch.int32) % 3, (torch.arange(t, device=device, dtype=torch.int32) + 1) % 3], dim=-1)

    fw_a, bw_a = MoeEpNvfp4ForwardWeights.from_master_2d(w1_a, w2_a, fused_forward=True)
    fw_b, bw_b = MoeEpNvfp4ForwardWeights.from_master_2d(w1_b, w2_b, fused_forward=True)

    with pytest.raises(ValueError, match="recompute_fc1 requires nvfp4_fused_forward"):
        MoeEpDataPathConfig(compute_format=MoeFormat.NVFP4, nvfp4_fused_forward=False, recompute_fc1=True)

    cfg = MoeEpConfig(
        model=MoeEpModelConfig(num_experts=e, hidden_size=h, intermediate_size=i, top_k=k),
        parallel=MoeEpParallelConfig(ep_group=None, max_tokens_per_rank=t),
        data_path=MoeEpDataPathConfig(compute_format=MoeFormat.NVFP4, gate_up_clamp=7.0, nvfp4_fused_forward=True, recompute_fc1=True),
        validation_mode="trusted",
    )
    with MoeEp(cfg) as op:
        req = op.prepare_training(device=device)
        rec, out = _alloc(req, MoeEpTrainingForwardOutputs, device), _alloc(req, MoeEpTrainingBackwardOutputs, device)
        dw1_a, dw2_a = torch.empty((e, 2 * i, h), dtype=torch.float32, device=device), torch.empty((e, h, i), dtype=torch.float32, device=device)
        dw1_b, dw2_b = torch.empty_like(dw1_a), torch.empty_like(dw2_a)

        op.training_forward(x, ids_odd, p, weights=fw_a, out=rec)
        assert int(rec.expert_offsets[-1].item()) == 3 * 256
        compact = op.compact_training_record(rec)
        dx_a, dp_a, _ = op.training_backward(dy, ids_odd, p, weights=bw_a, forward_record=compact, out=out, dw1=dw1_a, dw2=dw2_a, forward_weights=fw_a)
        dx_a = dx_a.clone()
        assert torch.isfinite(dx_a).all() and torch.isfinite(dw1_a).all() and torch.isfinite(dw2_a).all()

        # Mutate fw_a IN-PLACE to fw_b's values (same data_ptr!) and verify recompute observes the new weights.
        fw_a.fc1_weight.copy_(fw_b.fc1_weight)
        fw_a.fc1_weight_sf.copy_(fw_b.fc1_weight_sf)
        fw_a.fc2_weight.copy_(fw_b.fc2_weight)
        fw_a.fc2_weight_sf.copy_(fw_b.fc2_weight_sf)
        fw_a.fc31_alpha.copy_(fw_b.fc31_alpha)
        fw_a.fc2_alpha.copy_(fw_b.fc2_alpha)
        op.training_forward(x, ids_odd, p, weights=fw_a, out=rec)
        dx_b1, _, _ = op.training_backward(dy, ids_odd, p, weights=bw_b, forward_record=rec, out=out, dw1=dw1_b, dw2=dw2_b, forward_weights=fw_a)

        dw1_ref, dw2_ref = torch.empty_like(dw1_a), torch.empty_like(dw2_a)
        dx_b2, _, _ = op.training_backward(dy, ids_odd, p, weights=bw_b, forward_record=rec, out=out, dw1=dw1_ref, dw2=dw2_ref, forward_weights=fw_b)
        assert torch.equal(dx_b1.view(torch.uint8), dx_b2.view(torch.uint8))
        assert torch.equal(dw1_b.view(torch.uint8), dw1_ref.view(torch.uint8))
        assert torch.equal(dw2_b.view(torch.uint8), dw2_ref.view(torch.uint8))
        assert not torch.equal(dx_a.view(torch.uint8), dx_b1.view(torch.uint8))
