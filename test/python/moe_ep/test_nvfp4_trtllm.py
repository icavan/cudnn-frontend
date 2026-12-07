# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Set TRTLLM_MEGAMOE_KERNELS to the pinned checkout's _torch/moe/kernels directory."""

import hashlib
import os
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from test_nvfp4_training import (
    fixture,
    buffers,
    reference_forward_pack,
    unpack_ref,
    physical_scales,
    MoeEp,
    MoeEpConfig,
    MoeEpDataPathConfig,
    MoeEpModelConfig,
    MoeEpParallelConfig,
    MoeEpTrainingForwardOutputs,
    MoeEpNvfp4ForwardWeights,
    MoeFormat,
)

from nvfp4_test_support import nvfp4_gpu

pytestmark = pytest.mark.L0


def assert_combined_output(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0.01, atol=0.005)
    target = expected.float()
    relative = (actual.float() - target).norm(dim=1) / target.norm(dim=1).clamp_min(1e-12)
    assert torch.quantile(relative, 0.99) < 0.03 and relative.max() < 0.05


@pytest.mark.usefixtures("nvfp4_gpu")
def test_pinned_bf16_input_quantization():
    """Frozen cvt_warp_fp16_to_fp4<__nv_bfloat16, 16, false> outputs from the pinned CUDA source."""
    from cudnn.moe_ep._nvfp4_pack import PackTile

    with np.load(Path(__file__).with_name("data") / "trtllm_933366a_input.npz", allow_pickle=False) as frozen:
        rows = torch.from_numpy(frozen["x"]).cuda().view(torch.bfloat16)
        active, width = rows.shape
        x = torch.zeros((256, width), device=rows.device, dtype=rows.dtype)
        x[:active].copy_(rows)
        pack = PackTile(width, torch.bfloat16, False, False, forward=True)
        data = torch.empty((256, width // 2), device=rows.device, dtype=torch.uint8)
        sf = torch.empty((256, width // 16), device=rows.device, dtype=torch.float8_e4m3fn)
        for j, norm in enumerate(frozen["norms"]):
            pack.run(x, torch.tensor([norm], device=rows.device), data, sf)
            expected = torch.from_numpy(frozen[f"payload{j}"]).cuda()
            expected_sf = torch.from_numpy(frozen[f"sf{j}"]).cuda()
            ref, ref_sf, _ = reference_forward_pack(rows, norm, bf16_input=True)
            assert torch.equal(ref, expected)
            assert torch.equal(ref_sf.view(torch.uint8), expected_sf)
            assert torch.equal(data[:active], expected)
            assert torch.equal(sf[:active].view(torch.uint8), expected_sf)


@pytest.mark.usefixtures("nvfp4_gpu")
@pytest.mark.parametrize("sample", ["trtllm_933366a_nvfp4.npz", "trtllm_933366a_nvfp4_routed.npz"])
def test_frozen_blackwell_forward(sample):
    """Replay the operands and workspace outputs of the pinned TRT-LLM device kernel."""
    device = torch.device("cuda", torch.cuda.current_device())
    with np.load(Path(__file__).with_name("data") / sample, allow_pickle=False) as frozen:
        tensors = {key: torch.from_numpy(frozen[key]).to(device) for key in frozen.files}
    fw = MoeEpNvfp4ForwardWeights.from_trtllm(SimpleNamespace(**tensors), tensors["input_norm"], input_channel_scale=None)
    if sample.endswith("_routed.npz"):
        for alpha in (fw.fc31_alpha, fw.fc2_alpha):
            assert alpha.unique().numel() == fw.fc1.shape[0]
            assert torch.any(torch.frexp(alpha).mantissa != 0.5)
    x = tensors["x"].view(torch.bfloat16)
    ids, p = tensors["ids"], tensors["p"]
    t, h = x.shape
    e, _, i = fw.fc2.shape
    op = MoeEp(
        MoeEpConfig(
            model=MoeEpModelConfig(num_experts=e, hidden_size=h, intermediate_size=i, top_k=ids.shape[1]),
            parallel=MoeEpParallelConfig(max_tokens_per_rank=t),
            data_path=MoeEpDataPathConfig(compute_format=MoeFormat.NVFP4, gate_up_clamp=2.0),
        )
    )
    rec = buffers(op.prepare_training(device=device), MoeEpTrainingForwardOutputs, device)
    y = op.training_forward(x, ids, p, weights=fw, out=rec)
    assert_combined_output(y, tensors["y"].view(torch.bfloat16))
    valid = rec.route_slots >= 0
    slots = rec.route_slots[valid]
    assert torch.equal(slots.sort().values, torch.arange(ids.numel(), device=device))
    tokens, topks = slots // ids.shape[1], slots % ids.shape[1]
    assert torch.equal(rec.fc1_a[valid], tensors["input_payload"][tokens])
    assert torch.equal(rec.fc1_sfa[valid].view(torch.uint8), tensors["input_sf"][tokens])
    for name, saved in (("a_payload", rec.saved_a), ("a_sf", rec.saved_sfa)):
        expected = tensors[name]
        expected = expected[ids[tokens, topks].long()] if expected.ndim == 2 else expected[tokens, topks]
        assert torch.equal(saved[valid].view(torch.uint8), expected)
    for slot in range(ids.shape[1]):
        isolated = torch.zeros_like(p)
        isolated[:, slot] = p[:, slot]
        route = op.training_forward(x, ids, isolated, weights=fw, out=rec)
        torch.testing.assert_close(route, tensors["route_y"].view(torch.bfloat16)[:, slot], rtol=0.01, atol=0.005)
    op.close()


@pytest.mark.usefixtures("nvfp4_gpu")
def test_pinned_blackwell_forward():
    root = os.environ.get("TRTLLM_MEGAMOE_KERNELS")
    if not root:
        pytest.skip("set TRTLLM_MEGAMOE_KERNELS for the optional pinned forward comparison")
    validate_pinned_sources(root)
    # Isolate modules and compiled DSL objects from the pytest process. The
    # child stages verified .py files, also for explicit fixture regeneration.
    subprocess.run([sys.executable, str(Path(__file__).resolve()), root, str(torch.cuda.current_device())], check=True)


def stage_pinned_sources(package, destination):
    staged = Path(destination) / "cutedsl_megamoe"
    for source in package.rglob("*.py"):
        target = staged / source.relative_to(package)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
    validate_pinned_sources(destination)


def validate_pinned_sources(root):
    manifest = json.loads((Path(__file__).with_name("data") / "trtllm_933366a_sources.json").read_text())
    package = Path(root).resolve() / "cutedsl_megamoe"
    expected = manifest["sha256"]
    actual = {str(path.relative_to(package)): path for path in package.rglob("*.py")}
    assert actual.keys() == expected.keys(), f"TRT-LLM {manifest['revision']} source file set differs"
    for name, digest in expected.items():
        assert hashlib.sha256(actual[name].read_bytes()).hexdigest() == digest, f"TRT-LLM pinned source differs: {name}"
    return package


def _run_pinned_blackwell_forward(root, device_index, freeze_path=None):
    torch.cuda.set_device(device_index)
    package = validate_pinned_sources(root)
    sys.path.insert(0, str(package.parent))
    import cutlass
    import cutlass.cute as cute
    import cutlass.torch as ct
    from cutlass.cute.nvgpu import OperandMajorMode
    from cuda.bindings import driver as cuda
    from cutedsl_megamoe.api import ProblemDesc, ImplDesc
    from cutedsl_megamoe.quant_def import CombineFormat
    from cutedsl_megamoe.communication.nvlink_domain.symmetric_buffer import SymmetricBufferHost
    from cutedsl_megamoe.kernel_src.blackwell.inference.mega.block_scaled_swap_ab_mega_moe_kernel import BlockScaledSwapAbMegaMoeKernel

    e, h, i, t, k = 4, 256, 256, 257, 2
    device = torch.device("cuda", torch.cuda.current_device())
    fw, _, _, _ = fixture(e, h, i, device)

    def native(data, interleave):
        def order(v):
            return v.reshape(e, 2, -1, 16, v.shape[-1]).transpose(1, 2).reshape_as(v) if interleave else v

        return order(data.data), torch.stack([physical_scales(v).flatten() for v in order(data.scale.view(torch.uint8))])

    w1, sf1 = native(fw.fc1, True)
    w2, sf2 = native(fw.fc2, False)
    fw = MoeEpNvfp4ForwardWeights.from_trtllm(
        SimpleNamespace(
            fc1_weight=w1,
            fc1_weight_sf=sf1.view(torch.uint8),
            fc2_weight=w2,
            fc2_weight_sf=sf2.view(torch.uint8),
            fc31_alpha=fw.fc31_alpha,
            fc2_alpha=fw.fc2_alpha,
            fc1_norm_const=fw.fc1_norm_const,
        ),
        fw.input_norm,
        input_channel_scale=None,
    )
    path = MoeEpDataPathConfig(compute_format=MoeFormat.NVFP4, gate_up_clamp=2.0)
    op = MoeEp(
        MoeEpConfig(
            model=MoeEpModelConfig(num_experts=e, hidden_size=h, intermediate_size=i, top_k=k),
            parallel=MoeEpParallelConfig(max_tokens_per_rank=t),
            data_path=path,
        )
    )
    rec = buffers(op.prepare_training(device=device), MoeEpTrainingForwardOutputs, device)
    # CPU input draws keep token identities independent of GPU SM count.
    generator = torch.Generator().manual_seed(1701)
    x = (torch.randint(-24, 25, (t, h), generator=generator).float() / 16).to(device=device, dtype=torch.bfloat16)
    row = torch.arange(t, device=device)
    ids = torch.stack((torch.zeros_like(row), 1 + row % (e - 1)), dim=1).int()
    ids[1::2] = ids[1::2].flip(1)
    p = (((row[:, None] * 7 + torch.arange(k, device=device) * 3) % 17).float() / 16).contiguous()
    y = op.training_forward(x, ids, p, weights=fw, out=rec)
    xp, sfx, _ = reference_forward_pack(x, fw.input_norm, bf16_input=True)
    if hasattr(torch.ops.trtllm, "fp4_quantize"):
        trt_x, trt_sf = torch.ops.trtllm.fp4_quantize(x, fw.input_norm, 16, False, False)
        assert torch.equal(xp, trt_x.view(torch.uint8))
        assert torch.equal(sfx.view(torch.uint8), trt_sf.view(torch.uint8).reshape_as(sfx))

    problem = ProblemDesc(
        dict(
            expert_count=e,
            intermediate_gateup_size=2 * i,
            hidden_size=h,
            quant_kind="nvfp4",
            a_major_mode=OperandMajorMode.K,
            b_major_mode=OperandMajorMode.K,
            combine_format=CombineFormat.parse("bf16"),
            gate_up_clamp=2.0,
            world_size=1,
            topk=k,
            topk_index_dtype=cutlass.Int64,
            max_tokens_per_rank=t,
            apply_topk_at_fc1=True,
        )
    )
    impl = ImplDesc(
        dict(
            mma_tiler_mnk=(256, 128, 256),
            cluster_shape_mn=(2, 1),
            use_2cta_instrs=True,
            schedule_policy=("grouped", 512),
            token_padding_block=128,
            sf_padding_block=128,
            work_id_mode="grid_stride",
            fc2_use_bulk=True,
            epi_flag_batches=(1, 1),
            launch_cluster_count=8,
            token_in_flag_batch=1,
            token_back_mode="epi_warps",
            reduce_topk_in_kernel=False,
        )
    )
    kernel = BlockScaledSwapAbMegaMoeKernel(problem, impl)
    local, shared = [torch.zeros(n, device=device, dtype=torch.uint8) for n in kernel.get_workspace_sizes()]
    target = torch.empty_like(x)
    fp4 = torch.float4_e2m1fn_x2
    # Keep every allocation alive until the launch has completed (including converted indices).
    args = dict(
        activation=xp.view(fp4),
        activation_sf=sfx,
        fc1_weight=w1.view(fp4).transpose(1, 2),
        fc2_weight=w2.view(fp4).transpose(1, 2),
        fc1_weight_sf=sf1,
        fc2_weight_sf=sf2,
        fc1_alpha=fw.fc31_alpha,
        fc2_alpha=fw.fc2_alpha,
        fc1_norm_const=fw.fc1_norm_const,
        output_activation=target,
        topk_indices=ids.long(),
        topk_scores=p,
    )
    runtime = {
        n: ct.from_dlpack(v, assumed_align=4 if n in ("fc1_alpha", "fc2_alpha", "fc1_norm_const") else 16).mark_layout_dynamic(
            leading_dim=ct.get_leading_dim(v)
        )
        for n, v in args.items()
    }
    ptr = lambda v: cute.runtime.make_ptr(cutlass.Uint8, v.data_ptr(), cute.AddressSpace.gmem, assumed_align=128)
    runtime.update(
        local_workspace=ptr(local),
        shared_workspace=ptr(shared),
        peer_rank_ptr_mapper_host=SymmetricBufferHost(base_address=xp.data_ptr(), offsets=(0,), rank=0, max_ranks=1),
        stream=cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )
    kernel(**runtime)
    torch.cuda.synchronize()
    ws = kernel._device_workspace

    def region(heap, name, dtype):
        off = ws.offset(name)
        return heap[off : off + ws.nbytes(name)].view(dtype)

    partial = region(shared, kernel.token_comm.pre_reduced_activation_region, torch.bfloat16).reshape(t, k, h)
    output = region(local, kernel.fc1_output_region, torch.uint8).view(-1, i // 2)
    sfout = region(local, kernel.fc1_output_sf_region, torch.uint8)
    blocked = sfout.view(-1, (i // 16) // 4, 32, 4, 4).permute(0, 3, 2, 1, 4).reshape(-1, i // 16)
    metadata = region(shared, "nvlink.token_comm.token_src_metadata", torch.int64)
    bases = region(local, "nvlink.token_comm.pool_expert_base", torch.int32)
    route_a = torch.empty((t * k, i // 2), device=device, dtype=torch.uint8)
    route_sf = torch.empty((t * k, i // 16), device=device, dtype=torch.uint8)
    seen = torch.zeros(t * k, device=device, dtype=torch.int32)
    # TRT's router can choose a different row order and pads to 128, while FE
    # pads to 256. Compare by the published original token/slot, never row order.
    for ex in range(e):
        start, count = int(bases[ex]), int((ids == ex).sum())
        native = slice(start, start + count)
        packed = metadata[native]
        tokens, topks = packed & 0xFFFF, (packed >> 16) & 0xFF
        assert torch.all(((packed >> 24) & 0xFF) == 0)
        assert torch.all(ids[tokens, topks] == ex)
        slots = tokens * k + topks
        seen.scatter_add_(0, slots, torch.ones_like(slots, dtype=seen.dtype))
        route_a[slots], route_sf[slots] = output[native], blocked[native]
        dense_a = unpack_ref(output[native], blocked[native].view(torch.float8_e4m3fn))
        dense_w = unpack_ref(fw.fc2.data[ex], fw.fc2.scale[ex])
        torch.testing.assert_close(partial[tokens, topks], ((dense_a @ dense_w.T) * fw.fc2_alpha[ex]).bfloat16(), rtol=0.01, atol=0.005)
    assert torch.all(seen == 1)
    valid = rec.route_slots >= 0
    slots = rec.route_slots[valid]
    assert torch.equal(slots.sort().values, torch.arange(ids.numel(), device=device))
    assert torch.equal(xp[slots // k], rec.fc1_a[valid])
    assert torch.equal(sfx.view(torch.uint8)[slots // k], rec.fc1_sfa[valid].view(torch.uint8))
    assert torch.equal(route_a[slots], rec.saved_a[valid])
    assert torch.equal(route_sf[slots], rec.saved_sfa[valid].view(torch.uint8))
    assert_combined_output(y, target)
    if freeze_path is not None:
        values = dict(
            fc1_weight=w1,
            fc1_weight_sf=sf1.view(torch.uint8),
            fc2_weight=w2,
            fc2_weight_sf=sf2.view(torch.uint8),
            fc31_alpha=fw.fc31_alpha,
            fc2_alpha=fw.fc2_alpha,
            fc1_norm_const=fw.fc1_norm_const,
            input_norm=fw.input_norm,
            x=x.view(torch.uint16),
            ids=ids,
            p=p,
            input_payload=xp,
            input_sf=sfx.view(torch.uint8),
            a_payload=route_a.view(t, k, -1),
            a_sf=route_sf.view(t, k, -1),
            route_y=partial.view(torch.uint16),
            y=target.view(torch.uint16),
        )
        np.savez_compressed(freeze_path, **{name: value.cpu().numpy() for name, value in values.items()})
    op.close()
    # Include dependencies loaded lazily by compilation, including epilogues.
    for name, module in tuple(sys.modules.items()):
        if name == "cutedsl_megamoe" or name.startswith("cutedsl_megamoe."):
            assert Path(module.__file__).resolve().is_relative_to(package), f"foreign TRT-LLM module: {name}"
    validate_pinned_sources(root)


def test_pinned_source_validation_rejects_changed_dependency(tmp_path, monkeypatch):
    package = tmp_path / "cutedsl_megamoe"
    package.mkdir()
    source = package / "epilogue.py"
    source.write_text("original")
    manifest = {"revision": "test", "sha256": {"epilogue.py": hashlib.sha256(b"original").hexdigest()}}
    monkeypatch.setattr(json, "loads", lambda _: manifest)
    validate_pinned_sources(tmp_path)
    cache = package / "__pycache__"
    cache.mkdir()
    (cache / "epilogue.pyc").write_bytes(b"unverified bytecode")
    staged = tmp_path / "staged"
    stage_pinned_sources(package, staged)
    assert not list(staged.rglob("*.pyc"))
    assert (staged / "cutedsl_megamoe/epilogue.py").read_text() == "original"
    source.write_text("changed")
    with pytest.raises(AssertionError, match="epilogue.py"):
        validate_pinned_sources(tmp_path)
    source.write_text("original")
    (package / "extra.py").write_text("")
    with pytest.raises(AssertionError, match="file set"):
        validate_pinned_sources(tmp_path)


if __name__ == "__main__":
    # Timestamp-valid .pyc files must never substitute an unverified vendor
    # implementation, whether running pytest or regenerating a frozen sample.
    package = validate_pinned_sources(sys.argv[1])
    with tempfile.TemporaryDirectory(prefix="nvfp4-trtllm-") as staging:
        stage_pinned_sources(package, staging)
        _run_pinned_blackwell_forward(staging, int(sys.argv[2]), sys.argv[3] if len(sys.argv) == 4 else None)
