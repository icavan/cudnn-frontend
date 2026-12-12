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
