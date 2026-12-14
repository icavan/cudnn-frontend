# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for Blackwell NVFP4 training quantizers: hardware SR, 2D weight scaling, RHT, dual row+col, fused RMSNorm+RHT."""

import math
import pytest
import torch

import cudnn


def _require_sm100():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    major, _ = torch.cuda.get_device_capability()
    if major < 10:
        pytest.skip(f"SM100+ required, got SM{major}")


_E2M1_LUT = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


def _unswizzle_f8_128x4(scale_swz: torch.Tensor, rows: int, groups: int) -> torch.Tensor:
    raw = scale_swz.view(torch.uint8)
    row_tiles = (rows + 127) // 128
    col_tiles = (groups + 3) // 4
    prefix = raw.shape[:-2]
    t = raw.reshape(*prefix, row_tiles, col_tiles, 32, 4, 4).permute(*range(len(prefix)), -5, -2, -3, -4, -1)
    t = t.reshape(*prefix, row_tiles * 128, col_tiles * 4)[..., :rows, :groups]
    return t.contiguous().view(torch.float8_e4m3fn)


def _dequant_nvfp4(packed: torch.Tensor, scale: torch.Tensor, decode_scale: torch.Tensor, *, swizzled: bool) -> torch.Tensor:
    raw = packed.view(torch.uint8)
    *prefix, m, k_half = raw.shape
    k = k_half * 2
    groups = k // 16
    sf = _unswizzle_f8_128x4(scale, m, groups) if swizzled else scale
    lut = torch.tensor(_E2M1_LUT, dtype=torch.float32, device=raw.device)
    lo = lut[(raw & 0x0F).to(torch.int64)]
    hi = lut[((raw >> 4) & 0x0F).to(torch.int64)]
    vals = torch.stack((lo, hi), dim=-1).reshape(*prefix, m, groups, 16)
    out = vals * sf.to(torch.float32).unsqueeze(-1) * decode_scale.to(torch.float32)
    return out.reshape(*prefix, m, k)


def _ref_rht16(x: torch.Tensor, sign_mask: int = 0xB4D2) -> torch.Tensor:
    # Build orthogonal Q = (1/4) * H_16 * diag(s)
    h = torch.tensor([[1.0]], dtype=torch.float32, device=x.device)
    for _ in range(4):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    signs = torch.tensor([-1.0 if ((sign_mask >> i) & 1) else 1.0 for i in range(16)], dtype=torch.float32, device=x.device)
    q = (h * signs.unsqueeze(0)) * 0.25
    orig = x.shape
    return (x.float().reshape(-1, 16) @ q.T).reshape(orig)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("swizzle", [False, True])
def test_nvfp4_quantize_arbitrary_shape_and_dtype(dtype, swizzle):
    _require_sm100()
    torch.manual_seed(42)
    x = torch.randn((137, 256), dtype=dtype, device="cuda") * 2.0
    res = cudnn.ops.nvfp4_quantize(x, swizzle_scales=swizzle)
    dq = _dequant_nvfp4(res["packed_tensor"], res["scale_tensor"], res["decode_scale"], swizzled=swizzle)
    rel_err = (dq - x.float()).norm() / x.float().norm()
    assert rel_err < 0.14, f"rel_err={rel_err:.4f}"


def test_nvfp4_quantize_stochastic_rounding_unbiased():
    _require_sm100()
    # Anchor each 16-element block's amax at 6.0 so E4M3 block scale is exact 1.0.
    # Remaining 15 elements are 1.25 (exact midpoint between 1.0 and 1.5) and 2.25 (1/4 between 2.0 and 3.0).
    x = torch.cat([torch.full((64, 128), 1.25), torch.full((64, 128), 2.25)], dim=0).to(device="cuda", dtype=torch.float32)
    x[:, ::16] = 6.0
    enc = torch.tensor([1.0], dtype=torch.float32, device="cuda")
    # Check deterministic reproducibility for same (seed, offset).
    r_a = cudnn.ops.nvfp4_quantize(x, enc, stochastic_rounding=True, rng_seed=1234, rng_offset=7, swizzle_scales=False)
    r_b = cudnn.ops.nvfp4_quantize(x, enc, stochastic_rounding=True, rng_seed=1234, rng_offset=7, swizzle_scales=False)
    assert torch.equal(r_a["packed_tensor"].view(torch.uint8), r_b["packed_tensor"].view(torch.uint8))

    # Deterministic RNE has systematic bias (-0.25 on 1.25 -> 1.0, -0.25 on 2.25 -> 2.0).
    r_rn = cudnn.ops.nvfp4_quantize(x, enc, stochastic_rounding=False, swizzle_scales=False)
    dq_rn = _dequant_nvfp4(r_rn["packed_tensor"], r_rn["scale_tensor"], r_rn["decode_scale"], swizzled=False)
    non_anchor = torch.ones(128, dtype=torch.bool, device="cuda")
    non_anchor[::16] = False
    assert abs(dq_rn[:64, non_anchor].mean().item() - 1.0) < 1e-6

    # Average across 64 independent SR offsets -> unbiased expectation matches exact values!
    acc = torch.zeros_like(x)
    for off in range(64):
        r = cudnn.ops.nvfp4_quantize(x, enc, stochastic_rounding=True, rng_seed=99, rng_offset=off, swizzle_scales=False)
        acc += _dequant_nvfp4(r["packed_tensor"], r["scale_tensor"], r["decode_scale"], swizzled=False)
    mean_sr = acc / 64.0
    assert abs(mean_sr[:64, non_anchor].mean().item() - 1.25) < 0.015
    assert abs(mean_sr[64:, non_anchor].mean().item() - 2.25) < 0.02


def test_nvfp4_quantize_dual_row_col_and_rht_orthogonality():
    _require_sm100()
    torch.manual_seed(7)
    a = torch.randn((256, 512), dtype=torch.bfloat16, device="cuda")
    b = torch.randn((256, 512), dtype=torch.bfloat16, device="cuda")
    # Inject strong outlier column to verify RHT disperses it and preserves A @ B^T.
    a[:, 0] *= 15.0
    b[:, 0] *= 15.0
    qa = cudnn.ops.nvfp4_quantize(a, rht=True, return_colwise=True, swizzle_scales=True)
    qb = cudnn.ops.nvfp4_quantize(b, rht=True, return_colwise=True, swizzle_scales=True)

    dqa_row = _dequant_nvfp4(qa["packed_tensor"], qa["scale_tensor"], qa["decode_scale"], swizzled=True)
    dqb_row = _dequant_nvfp4(qb["packed_tensor"], qb["scale_tensor"], qb["decode_scale"], swizzled=True)
    ref_mm = a.float() @ b.float().T
    rht_mm = dqa_row @ dqb_row.T
    rel_err = (rht_mm - ref_mm).norm() / ref_mm.norm()
    assert rel_err < 0.12, f"RHT GEMM rel_err={rel_err:.4f}"

    # Verify colwise output matches rowwise quantization of a.T (with RHT along M).
    dqa_col = _dequant_nvfp4(qa["colwise_packed_tensor"], qa["colwise_scale_tensor"], qa["decode_scale"], swizzled=True)
    ref_col = _ref_rht16(a.T.contiguous())
    col_err = (dqa_col - ref_col).norm() / ref_col.norm()
    assert col_err < 0.14, f"colwise RHT rel_err={col_err:.4f}"


@pytest.mark.parametrize("swizzle", [False, True])
def test_nvfp4_quantize_weight_2d_transpose_identity(swizzle):
    _require_sm100()
    torch.manual_seed(11)
    w = torch.randn((4, 256, 512), dtype=torch.bfloat16, device="cuda")
    res = cudnn.ops.nvfp4_quantize_weight_2d(w, return_transpose=True, swizzle_scales=swizzle)
    dq_w = _dequant_nvfp4(res["packed_tensor"], res["scale_tensor"], res["decode_scale"], swizzled=swizzle)
    dq_wt = _dequant_nvfp4(res["transposed_packed_tensor"], res["transposed_scale_tensor"], res["decode_scale"], swizzled=swizzle)
    # 2D 16x16 scaling guarantees W and W^T are BITWISE IDENTICAL after transpose!
    assert torch.equal(dq_w.transpose(-1, -2), dq_wt), "2D weight W and W^T must be bitwise identical!"
    # Also verify each 16x16 block shares one scale factor across its 16 rows.
    sf = _unswizzle_f8_128x4(res["scale_tensor"], 256, 32) if swizzle else res["scale_tensor"]
    sf_blocks = sf.view(4, 16, 16, 32).view(torch.uint8)
    assert (sf_blocks == sf_blocks[:, :, :1, :]).all()


def test_rmsnorm_rht_nvfp4_quant():
    _require_sm100()
    torch.manual_seed(19)
    x = torch.randn((320, 1024), dtype=torch.bfloat16, device="cuda") * 3.0
    w = torch.randn((1024,), dtype=torch.bfloat16, device="cuda")
    eps = 1e-5
    res = cudnn.ops.rmsnorm_rht_nvfp4_quant(x, w, eps=eps, rht=True, swizzle_scales=True)
    dq = _dequant_nvfp4(res["packed_tensor"], res["scale_tensor"], res["decode_scale"], swizzled=True)
    rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + eps)
    ref = _ref_rht16((x.float() * rms) * w.float())
    rel_err = (dq - ref).norm() / ref.norm()
    assert rel_err < 0.14, f"rmsnorm_rht_nvfp4 rel_err={rel_err:.4f}"


def test_from_master_2d_fused_forward_bitwise_matches_from_logical():
    _require_sm100()
    from cudnn.moe_ep import MoeEpNvfp4ForwardWeights, MoeEpNvfp4FusedForwardWeights

    torch.manual_seed(31)
    e, h, i = 4, 256, 128
    w1 = torch.randn((e, 2 * i, h), dtype=torch.bfloat16, device="cuda")
    w2 = torch.randn((e, h, i), dtype=torch.bfloat16, device="cuda")

    fw_log, bw_log = MoeEpNvfp4ForwardWeights.from_master_2d(w1, w2, w1_norm=12.5, w2_norm=8.0, fused_forward=False)
    ref_fused = MoeEpNvfp4FusedForwardWeights.from_logical(fw_log)
    dir_fused, bw_dir = MoeEpNvfp4ForwardWeights.from_master_2d(w1, w2, w1_norm=12.5, w2_norm=8.0, fused_forward=True)

    assert torch.equal(dir_fused.fc1_weight.view(torch.uint8), ref_fused.fc1_weight.view(torch.uint8))
    assert torch.equal(dir_fused.fc1_weight_sf.view(torch.uint8), ref_fused.fc1_weight_sf.view(torch.uint8))
    assert torch.equal(dir_fused.fc2_weight.view(torch.uint8), ref_fused.fc2_weight.view(torch.uint8))
    assert torch.equal(dir_fused.fc2_weight_sf.view(torch.uint8), ref_fused.fc2_weight_sf.view(torch.uint8))
    assert torch.equal(bw_dir.w1_transpose.data, bw_log.w1_transpose.data)
    assert torch.equal(bw_dir.w1_transpose.scale.view(torch.uint8), bw_log.w1_transpose.scale.view(torch.uint8))
    assert torch.equal(bw_dir.w2_transpose.data, bw_log.w2_transpose.data)
    assert torch.equal(bw_dir.w2_transpose.scale.view(torch.uint8), bw_log.w2_transpose.scale.view(torch.uint8))
    torch.testing.assert_close(dir_fused.fc31_alpha, ref_fused.fc31_alpha)
    torch.testing.assert_close(dir_fused.fc2_alpha, ref_fused.fc2_alpha)


@pytest.mark.parametrize("gate_up_interleave", [False, True])
def test_nvfp4_adamw_step_matches_torch_and_weight_2d(gate_up_interleave):
    _require_sm100()
    torch.manual_seed(53)
    e, n, k = 4, 256, 256
    w0 = torch.randn((e, n, k), dtype=torch.float32, device="cuda") * 0.5
    g = torch.randn((e, n, k), dtype=torch.float32, device="cuda") * 0.1
    m0 = torch.randn((e, n, k), dtype=torch.float32, device="cuda") * 0.05
    v0 = torch.rand((e, n, k), dtype=torch.float32, device="cuda") * 0.01 + 1e-4

    # Reference PyTorch AdamW math (step=3)
    lr, beta1, beta2, eps, wd, step = 1e-3, 0.9, 0.999, 1e-8, 0.01, 3
    m_ref = beta1 * m0 + (1.0 - beta1) * g
    v_ref = beta2 * v0 + (1.0 - beta2) * (g * g)
    w_ref = w0 * (1.0 - lr * wd) - (lr / (1.0 - beta1**step)) * (m_ref / ((v_ref / (1.0 - beta2**step)).sqrt() + eps))

    w = w0.clone()
    m = m0.clone()
    v = v0.clone()
    enc = torch.tensor([100.0], dtype=torch.float32, device="cuda")
    res = cudnn.ops.nvfp4_adamw_step(
        w,
        g,
        m,
        v,
        enc,
        lr=lr,
        beta1=beta1,
        beta2=beta2,
        eps=eps,
        weight_decay=wd,
        step=step,
        return_transpose=True,
        swizzle_scales=True,
        swizzle_transpose_scales=False,
        gate_up_interleave=gate_up_interleave,
        collect_amax=True,
    )
    torch.testing.assert_close(w, w_ref, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(m, m_ref, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(v, v_ref, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(res["next_amax"], w.abs().amax().reshape(1), rtol=0.0, atol=0.0)

    # Quantized W & W^T must match standalone nvfp4_quantize_weight_2d on updated w BITWISE!
    ref_q = cudnn.ops.nvfp4_quantize_weight_2d(
        w, enc, return_transpose=True, swizzle_scales=True, swizzle_transpose_scales=False, gate_up_interleave=gate_up_interleave
    )
    assert torch.equal(res["packed_tensor"].view(torch.uint8), ref_q["packed_tensor"].view(torch.uint8))
    assert torch.equal(res["scale_tensor"].view(torch.uint8), ref_q["scale_tensor"].view(torch.uint8))
    assert torch.equal(res["transposed_packed_tensor"].view(torch.uint8), ref_q["transposed_packed_tensor"].view(torch.uint8))
    assert torch.equal(res["transposed_scale_tensor"].view(torch.uint8), ref_q["transposed_scale_tensor"].view(torch.uint8))


def test_rmsnorm_dual_residual_and_rstd():
    _require_sm100()
    torch.manual_seed(61)
    x = torch.randn((192, 512), dtype=torch.bfloat16, device="cuda") * 2.0
    res_in = torch.randn((192, 512), dtype=torch.bfloat16, device="cuda") * 0.5
    w = torch.randn((512,), dtype=torch.bfloat16, device="cuda")
    eps = 1e-5

    out = cudnn.ops.rmsnorm_rht_nvfp4_quant(
        x,
        w,
        eps=eps,
        rht_row=False,
        rht_col=True,
        return_colwise=True,
        return_rstd=True,
        residual=res_in,
        swizzle_scales=True,
    )
    x_plus = (x.float() + res_in.float()).to(torch.bfloat16)
    torch.testing.assert_close(out["residual_output"], x_plus, rtol=1e-2, atol=1e-2)
    rstd_ref = torch.rsqrt(x_plus.float().pow(2).mean(dim=-1) + eps)
    torch.testing.assert_close(out["rstd"], rstd_ref, rtol=1e-4, atol=1e-4)

    y_ref = (x_plus.float() * rstd_ref.unsqueeze(-1)) * w.float()
    dq_row = _dequant_nvfp4(out["packed_tensor"], out["scale_tensor"], out["decode_scale"], swizzled=True)
    dq_col = _dequant_nvfp4(out["colwise_packed_tensor"], out["colwise_scale_tensor"], out["decode_scale"], swizzled=True)
    assert (dq_row - y_ref).norm() / y_ref.norm() < 0.14
    col_ref = _ref_rht16(y_ref.T.contiguous())
    assert (dq_col - col_ref).norm() / col_ref.norm() < 0.14


def test_swiglu_fwd_and_bwd_nvfp4_quant():
    _require_sm100()
    torch.manual_seed(73)
    m, inner = 192, 256
    gu = torch.randn((m, 2 * inner), dtype=torch.bfloat16, device="cuda") * 1.5
    da = torch.randn((m, inner), dtype=torch.bfloat16, device="cuda")

    # Forward SwiGLU -> dual NVFP4
    fwd = cudnn.ops.swiglu_nvfp4_quant(gu, clamp_limit=7.0, rht_row=False, rht_col=True, return_colwise=True, swizzle_scales=True)
    g = gu[:, :inner].float().clamp(max=7.0)
    u = gu[:, inner:].float().clamp(-7.0, 7.0)
    act_ref = torch.nn.functional.silu(g) * u
    dq_row = _dequant_nvfp4(fwd["packed_tensor"], fwd["scale_tensor"], fwd["decode_scale"], swizzled=True)
    dq_col = _dequant_nvfp4(fwd["colwise_packed_tensor"], fwd["colwise_scale_tensor"], fwd["decode_scale"], swizzled=True)
    assert (dq_row - act_ref).norm() / act_ref.norm() < 0.14
    col_ref = _ref_rht16(act_ref.T.contiguous())
    assert (dq_col - col_ref).norm() / col_ref.norm() < 0.14

    # Backward SwiGLU -> dual NVFP4 with SR + RHT on colwise
    bwd = cudnn.ops.swiglu_bwd_nvfp4_quant(
        gu, da, clamp_limit=7.0, stochastic_rounding=False, rht_row=False, rht_col=True, return_colwise=True, swizzle_scales=True
    )
    gu_req = gu.float().detach().requires_grad_(True)
    g_r = gu_req[:, :inner].clamp(max=7.0)
    u_r = gu_req[:, inner:].clamp(-7.0, 7.0)
    (torch.nn.functional.silu(g_r) * u_r * da.float()).sum().backward()
    dgu_ref = gu_req.grad
    dq_bwd_row = _dequant_nvfp4(bwd["packed_tensor"], bwd["scale_tensor"], bwd["decode_scale"], swizzled=True)
    dq_bwd_col = _dequant_nvfp4(bwd["colwise_packed_tensor"], bwd["colwise_scale_tensor"], bwd["decode_scale"], swizzled=True)
    assert (dq_bwd_row - dgu_ref).norm() / dgu_ref.norm() < 0.14
    col_bwd_ref = _ref_rht16(dgu_ref.T.contiguous())
    assert (dq_bwd_col - col_bwd_ref).norm() / col_bwd_ref.norm() < 0.14


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_nvfp4_quantize_boundary_tiles_and_cuda_graph_amax_replay(dtype):
    _require_sm100()
    torch.manual_seed(97)

    # Non-128-multiple shapes exercise both 128x128 interior and partial boundary tiles.
    w = torch.randn((144, 176), dtype=dtype, device="cuda") * 2.5
    for swz in (True, False):
        out_w = cudnn.ops.nvfp4_quantize_weight_2d(w, return_transpose=True, swizzle_scales=swz)
        dq_w = _dequant_nvfp4(out_w["packed_tensor"], out_w["scale_tensor"], out_w["decode_scale"], swizzled=swz)
        dq_wt = _dequant_nvfp4(out_w["transposed_packed_tensor"], out_w["transposed_scale_tensor"], out_w["decode_scale"], swizzled=swz)
        assert torch.equal(dq_w.T, dq_wt), f"2D W/W^T transpose mismatch for {dtype}, swizzle={swz}"
        assert (dq_w - w.float()).norm() / w.float().norm() < 0.14

    x = torch.randn((137, 144), dtype=dtype, device="cuda") * 1.5
    out_d = cudnn.ops.nvfp4_quantize(x, return_colwise=True, swizzle_scales=True)
    dq_row = _dequant_nvfp4(out_d["packed_tensor"], out_d["scale_tensor"], out_d["decode_scale"], swizzled=True)
    dq_col = _dequant_nvfp4(out_d["colwise_packed_tensor"], out_d["colwise_scale_tensor"], out_d["decode_scale"], swizzled=True)[:144, :137]
    assert (dq_row - x.float()).norm() / x.float().norm() < 0.14
    assert (dq_col - x.float().T).norm() / x.float().T.norm() < 0.14

    # Explicit non-default CUDA stream path.
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        out_s = cudnn.ops.nvfp4_quantize_weight_2d(w, return_transpose=True, stream=s)
    s.synchronize()
    dq_ws = _dequant_nvfp4(out_s["packed_tensor"], out_s["scale_tensor"], out_s["decode_scale"], swizzled=True)
    assert (dq_ws - w.float()).norm() / w.float().norm() < 0.14

    # CUDA Graph replay must self-reset amax scratch so a smaller input produces a larger encode_scale.
    if dtype == torch.bfloat16:
        buf = torch.randn((256, 256), dtype=dtype, device="cuda") * 4.0
        cudnn.ops.nvfp4_quantize(buf)
        cudnn.ops.nvfp4_quantize(buf, return_colwise=True)
        cudnn.ops.nvfp4_quantize_weight_2d(buf, return_transpose=True)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            r_row = cudnn.ops.nvfp4_quantize(buf)
            r_dual = cudnn.ops.nvfp4_quantize(buf, return_colwise=True)
            r_w2d = cudnn.ops.nvfp4_quantize_weight_2d(buf, return_transpose=True)
        g.replay()
        torch.cuda.synchronize()
        enc_hi = r_w2d["encode_scale"].item()
        expected_hi = 2688.0 / buf.abs().amax().float().item()
        assert abs(enc_hi - expected_hi) / expected_hi < 1e-4

        buf.mul_(0.1)
        g.replay()
        torch.cuda.synchronize()
        expected_lo = 2688.0 / buf.abs().amax().float().item()
        for res in (r_row, r_dual, r_w2d):
            got = res["encode_scale"].item()
            assert abs(got - expected_lo) / expected_lo < 1e-4, f"CUDA Graph amax scratch did not reset: got={got}, expected={expected_lo}"
