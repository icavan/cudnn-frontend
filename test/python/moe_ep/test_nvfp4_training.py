# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TRT-LLM 933366ab65d4e75085dd8d1c11b1898cdbadf286 forward and STE backward oracles."""

from dataclasses import fields, replace
from functools import lru_cache
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from cudnn.moe_ep import (
    BlockScaledTensor,
    MoeEp,
    MoeEpConfig,
    MoeEpDataPathConfig,
    MoeEpModelConfig,
    MoeEpParallelConfig,
    MoeFormat,
    MoeEpNvfp4ForwardWeights,
    MoeEpNvfp4BackwardWeights,
    MoeEpTrainingForwardOutputs,
    MoeEpTuningConfig,
    MoeEpTrainingBackwardOutputs,
)
from cudnn.moe_ep._nvfp4 import pack
from nvfp4_test_support import nvfp4_gpu, owned_graph, require_nvfp4_devices

pytestmark = pytest.mark.L0


def test_nvfp4_training_tuning_contract():
    model = MoeEpModelConfig(num_experts=2, hidden_size=32, intermediate_size=32, top_k=1)
    transport = MoeEpTuningConfig(token_back_mode="standalone_warps")
    config = MoeEpConfig(
        model=model,
        parallel=MoeEpParallelConfig(max_tokens_per_rank=1),
        data_path=MoeEpDataPathConfig(compute_format=MoeFormat.NVFP4),
        inference_tuning=transport,
    )
    for phase, tuning in (
        ("training_forward_tuning", transport),
        ("training_backward_tuning", MoeEpTuningConfig(dgrad_optimization="rolling")),
        ("training_backward_tuning", MoeEpTuningConfig(dgrad_optimization="ds3_ep4_v1")),
        ("training_backward_tuning", MoeEpTuningConfig(group_hint=64)),
    ):
        with pytest.raises(ValueError, match=f"NVFP4.*{phase}"):
            replace(config, **{phase: tuning})

    with MoeEp(config) as op:
        x = torch.zeros((1, 32), dtype=torch.bfloat16)
        ids = torch.zeros((1, 1), dtype=torch.int32)
        prob = torch.ones((1, 1))
        kwargs = dict(forward_weights=object(), candidates=[MoeEpTuningConfig()])
        with pytest.raises(ValueError, match="NVFP4.*autotune_training_forward"):
            op.autotune_training_forward(x, ids, prob, **kwargs)
        with pytest.raises(ValueError, match="NVFP4.*autotune_training_backward"):
            op.autotune_training_backward(x, x, ids, prob, backward_weights=object(), **kwargs)


def reference_e2m1(scaled):
    # Independent nearest-neighbor table, with the even code considered first on ties.
    levels = scaled.new_tensor([0, 1, 2, 4, 0.5, 1.5, 3, 6])
    codes = torch.tensor([0, 2, 4, 6, 1, 3, 5, 7], device=scaled.device, dtype=torch.uint8)
    nearest = (scaled.abs().clamp_max(6)[..., None] - levels).abs().argmin(-1)
    code = (codes[nearest] | (torch.signbit(scaled).byte() << 3)).flatten(-2)
    return code[..., ::2] | (code[..., 1::2] << 4), torch.copysign(levels[nearest], scaled)


def reference_pack(x, norm, *, raw=False):
    blocks = x.float().unflatten(-1, (-1, 16))
    norm = torch.as_tensor(norm, dtype=torch.float32, device=x.device)
    # Round each FP32 division independently of the production CUDA path.
    sf = ((norm * blocks.abs().amax(-1)).double() / 6).float().clamp(max=448).to(torch.float8_e4m3fn)
    quotient = norm.double() / torch.where(sf.float() > 0, sf.double(), 1)
    # Preserve FP32 subnormal rounding. Above FLT_MAX, round the significand
    # after an exact binary shift; expanding it in FP64 avoids overflow.
    inverse = torch.where(quotient > torch.finfo(torch.float32).max, (quotient / 512).float().double() * 512, quotient.float().double())
    scaled = (blocks.double() * torch.where(sf.float() > 0, inverse, 0)[..., None]).float()
    payload, values = reference_e2m1(scaled)
    dense = values * sf.float()[..., None]
    if not raw:
        dense = (dense.double() / norm.double()).float()
    return payload, sf, dense.flatten(-2)


@lru_cache(maxsize=1)
def reference_rcp_kernel():
    from torch.cuda.jiterator import _create_jit_fn

    return _create_jit_fn(
        """template <typename T> T moe_rcp(T x) {
            float r;
            asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
            return r;
        }"""
    )


def reference_forward_pack(x, norm, *, bf16_input):
    """TRT-LLM uses distinct FP32 reciprocal sequences at the two checkpoint boundaries."""
    blocks = x.float().unflatten(-1, (-1, 16))
    maximum = blocks.abs().amax(-1)
    norm = torch.as_tensor(norm, dtype=torch.float32, device=x.device)
    rcp = reference_rcp_kernel()
    scaled_max = norm * (maximum * rcp(norm.new_tensor(6.0))) if bf16_input else (maximum * (1.0 / 6.0)) * norm
    sf = scaled_max.clamp(max=448).to(torch.float8_e4m3fn)
    if bf16_input:
        inv = torch.where(maximum != 0, rcp(sf.float() * rcp(norm)), 0.0)
    else:
        inv = torch.where(sf.float() != 0, (norm * rcp(sf.float())).clamp_max(torch.finfo(torch.float32).max), 0.0)
    scaled = blocks * inv[..., None]
    # A nonzero BF16 block can round its scale to zero. PTX saturates 0 * inf (NaN) to positive E2M1 maximum.
    payload, values = reference_e2m1(torch.where(torch.isnan(scaled), 6.0, scaled))
    return payload, sf, (values * sf.float()[..., None]).flatten(-2)


@pytest.mark.usefixtures("nvfp4_gpu")
def test_forward_reciprocal_boundaries():
    from cudnn.moe_ep._nvfp4_pack import PackTile

    device = torch.device("cuda", torch.cuda.current_device())
    # Values from EP8 rank 1, expert 2, tile 76. RN division flips the low nibble at the FC2 boundary.
    for dtype, values, norm, byte, scale in (
        (torch.float32, [1.0208332538604736, 0.5853404998779297, 1.75], 6.0, 0x46, 1.75),
        (torch.bfloat16, [1e-10, -1e-10, 0.0, -0.0], 1.0, 0xF7, 0.0),
    ):
        x = torch.zeros((256, 32), dtype=dtype, device=device)
        x[0, : len(values)] = x.new_tensor(values)
        encode = torch.tensor([norm], dtype=torch.float32, device=device)
        payload, sf, _ = reference_forward_pack(x, encode, bf16_input=dtype == torch.bfloat16)
        assert payload[0, 0].item() == byte and sf[0, 0].float().item() == scale
        if dtype == torch.float32:
            assert reference_pack(x[:1], encode, raw=True)[0][0, 0].item() == 0x45
        else:
            assert payload[0, 1].item() == 0x77
        actual, actual_sf = torch.empty_like(payload), torch.empty_like(sf)
        PackTile(32, dtype, False, False, forward=True).run(x, encode, actual, actual_sf)
        assert torch.equal(actual, payload)
        assert torch.equal(actual_sf.view(torch.uint8), sf.view(torch.uint8))


def physical_scales(sf):
    """Map [rows,K/16] into the SM100 128x4 scale atom in memory order."""
    rows, cols = sf.shape
    padded = F.pad(sf.view(torch.uint8), (0, -cols % 4, 0, -rows % 128))
    return padded.reshape(-1, 4, 32, padded.shape[1] // 4, 4).permute(0, 3, 2, 1, 4).contiguous().unsqueeze(0).view(torch.float8_e4m3fn)


def test_packing_boundaries():
    x = torch.tensor([[0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5, 6, -0.0, -0.75, 0, 0, 0, 0, 0, 0], [0] * 16, [9000] * 16, [2.0**40, -(2.0**40)] * 8])
    data, sf = pack(x, 1.0)
    assert data[0, :4].tolist() == [0x20, 0x42, 0x64, 0x76]
    assert data[0, 4] == 0xA8
    assert data[3].tolist() == [0xF7] * 8
    assert sf.float().flatten().tolist() == [1, 0, 448, 448]
    expected, expected_sf, dense = reference_pack(x, 1.0)
    torch.testing.assert_close(data, expected)
    torch.testing.assert_close(sf.float(), expected_sf.float())
    torch.testing.assert_close(BlockScaledTensor(data, sf, MoeFormat.NVFP4, x.shape).dequantize(), dense)


@pytest.mark.usefixtures("nvfp4_gpu")
@pytest.mark.parametrize("hidden", [160, 1056, 2080])
def test_peer_publish_divides_before_reduction(hidden):
    from cuda.bindings import driver as cuda
    from cudnn.moe_ep._nvfp4_peer import PeerKernels, TileExchange

    device = torch.device("cuda", torch.cuda.current_device())
    state = SimpleNamespace(max_tokens=2, h=hidden, k=2, topology=SimpleNamespace(ep_size=1), device=device, rows=256)
    exchange = TileExchange(state)
    # Any stream from the torch pool can become the parent of a conditional graph.
    parent_handles = {torch.cuda.Stream(device=device).cuda_stream for _ in range(64)}
    assert parent_handles.isdisjoint((exchange.get_stream.cuda_stream, exchange.put_stream.cuda_stream))
    _, publish = exchange.compile_transfer(PeerKernels(2, hidden, 2), 256, scale_dx=True)
    slots = torch.full((256,), -1, dtype=torch.int64, device=device)
    slots[:4] = torch.tensor([2, 1, 3, 0], device=device)
    dx = torch.randn((256, hidden), generator=torch.Generator(device=device).manual_seed(47), device=device)
    dp = torch.arange(256, device=device, dtype=torch.float32)
    denom = torch.tensor([3.7], device=device)
    with owned_graph() as graph:
        with torch.cuda.graph(graph):
            exchange.flags.zero_()
            if exchange.drain is not None:
                exchange.done.zero_()
            publish(exchange.ptrs, slots, dx, dp, exchange.gen, denom, cuda.CUstream(torch.cuda.current_stream().cuda_stream))
            exchange.combine_ready(torch.cuda.current_stream())
        for norm in (3.7, 1.0):
            denom.fill_(norm)
            exchange.dx.fill_(float("nan"))
            exchange.combined.fill_(float("nan"))
            graph.replay()
            expected = dx[:4] / denom
            assert torch.equal(exchange.dx[slots[:4]].view(torch.uint8), expected.view(torch.uint8))
            assert torch.equal(exchange.dp.view(-1)[slots[:4]], dp[:4])
            combined = torch.stack((expected[3] + expected[1], expected[0] + expected[2])).bfloat16()
            assert torch.equal(exchange.combined.view(torch.uint8), combined.view(torch.uint8))


@pytest.mark.usefixtures("nvfp4_gpu")
def test_peer_dgrad_store_replay():
    from cuda.bindings import driver as cuda
    from cudnn.moe_ep._nvfp4 import TileGemm, mma_operand
    from cudnn.moe_ep._nvfp4_peer import PeerDgradStore

    device = torch.device("cuda", torch.cuda.current_device())
    tiles, rows, hidden, inner = 2, 512, 1024, 512
    rng = torch.Generator(device=device).manual_seed(179)
    op = TileGemm(256, hidden, inner, device)
    op.prepare_dgrad(2, hidden, inner, device)
    local = op.compile_dgrad(2, hidden, inner, tiles, live=True)
    remote = op.compile_dgrad(2, hidden, inner, tiles, live=True, peer_store=PeerDgradStore(2, rows // 2, hidden))
    values = mma_operand(torch.randint(256, (rows, inner // 2), device=device, dtype=torch.uint8, generator=rng))
    bank = torch.randint(256, (2, hidden, inner // 2), device=device, dtype=torch.uint8, generator=rng).view(torch.float4_e2m1fn_x2).permute(1, 2, 0)
    sf = torch.ones((1, rows // 128, *op.blocked_a.shape[2:]), device=device).to(torch.float8_e4m3fn)
    op.expert_sf.fill_(1.0)
    layout = torch.empty((1, rows, hidden), dtype=torch.float32, device=device).permute(1, 2, 0)
    reference = torch.empty_like(layout)
    planes = torch.empty((2, rows // 2, hidden), dtype=torch.float32, device=device)
    peers = torch.tensor([plane.data_ptr() for plane in planes], device=device)
    owners = torch.tensor([1, 0], device=device)
    bounds = torch.tensor([0, 2], device=device)
    slots = torch.empty(rows, device=device, dtype=torch.int64)
    divisor = torch.ones(1, device=device)
    with owned_graph() as graph:
        with torch.cuda.graph(graph):
            stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
            local(values, bank, sf, op.expert_sf, reference, op.amax, stream, owners, bounds, 0)
            remote(values, bank, sf, op.expert_sf, layout, op.amax, stream, owners, bounds, 0, (peers, slots, divisor))
        for live, scale in ((2, 1.0), (1, 3.7), (0, 2.0), (2, 4.3)):
            slots.copy_(torch.randperm(rows, device=device, generator=rng))
            slots[::7] = -1
            bounds[1].fill_(live)
            divisor.fill_(scale)
            planes.fill_(12345.0)
            layout.fill_(-17.0)
            graph.replay()
            expected = torch.full_like(planes.view(rows, hidden), 12345.0)
            active_slots = slots[: live * 256]
            valid = active_slots >= 0
            expected[active_slots[valid]] = reference[: live * 256, :, 0][valid] / divisor
            assert torch.equal(planes.view(torch.uint8).reshape(rows, -1), expected.view(torch.uint8))
            assert (layout == -17.0).all()


@pytest.mark.usefixtures("nvfp4_gpu")
def test_peer_drain_crosses_int32_element_offset():
    from cudnn.moe_ep._nvfp4_peer import PeerKernels, TileExchange

    h, k = 8192, 8
    tokens = 2**31 // (h * k) + 1
    device = torch.device("cuda", torch.cuda.current_device())
    kernel = PeerKernels(tokens, h, k)
    if torch.cuda.mem_get_info(device)[0] < kernel.nbytes + 2**30:
        pytest.skip("the FP32 route plane crosses the 8 GiB boundary")
    state = SimpleNamespace(max_tokens=tokens, h=h, k=k, topology=SimpleNamespace(ep_size=1), device=device, rows=256)
    try:
        exchange = TileExchange(state)
    except torch.OutOfMemoryError:
        pytest.skip("insufficient memory for the 8 GiB route-offset probe")
    exchange.flags[-2 * kernel.chunks :].fill_(k)
    last = exchange.dx[-2 * k :].view(2, k, h)
    slots = torch.arange(2 * k, dtype=torch.float32, device=device).view(2, k, 1)
    with owned_graph() as graph:
        with torch.cuda.graph(graph):
            exchange.done.zero_()
            exchange.combine_ready(torch.cuda.current_stream())
        for bias in (1, 17):
            last.copy_(slots + bias)
            exchange.combined[-2:].fill_(float("nan"))
            graph.replay()
            assert torch.equal(exchange.combined[-2:], last.sum(1).bfloat16())


@pytest.mark.usefixtures("nvfp4_gpu")
@pytest.mark.parametrize("limit", [None, 2.0])
def test_fused_swiglu_packs_and_dp(limit):
    from cudnn.moe_ep._nvfp4_pack import DualPack, SwiGLUBackward

    # Nine chunks exercise the ordered reduction across multiple warp groups.
    rows, width = 256, 9 * 256
    device = torch.device("cuda", torch.cuda.current_device())
    rng = torch.Generator(device=device).manual_seed(17)
    pre = torch.randn((2 * rows, 2 * width), device=device, generator=rng)
    pre[rows:, :2] = 2.0
    pre[rows:, width : width + 2] = -2.0
    pre_ptr = torch.tensor([pre.data_ptr()], device=device)
    da = torch.randn((rows, width), device=device, generator=rng)
    prob = torch.rand(rows, device=device, generator=rng)
    prob[::3] = 0
    divisor = torch.tensor([3.7], device=device)
    norm = torch.tensor([2.3], device=device)
    base = torch.zeros(1, dtype=torch.int64, device=device)
    args = (2 * width, rows, torch.float32, device, SimpleNamespace(names=("data", "sf"), count=2), "data", "sf")
    split = DualPack(*args)
    fused = DualPack(*args, activation=(limit, 0, 1))
    outputs = []
    for kernel in (split, fused):
        # The first tile is a canary for pointer-table base/offset addressing.
        data = torch.full((2, 2 * width, rows // 2), 0x5A, dtype=torch.uint8, device=device)
        sf = torch.full((2, 2 * width, rows // 16), 0xA5, dtype=torch.uint8, device=device)
        ptr = torch.tensor([data.data_ptr(), sf.data_ptr()], device=device)
        dp = torch.empty_like(prob)
        if kernel is split:
            gate = SwiGLUBackward(width, limit, device, rows, record_field=0, fields=1)
            gu = gate.run(pre_ptr, da, prob, dp, base, 1, divisor)
            kernel.run(gu, norm, ptr, base, 1)
        else:
            kernel.run_swiglu(pre_ptr, da, prob, divisor, norm, ptr, base, 1, dp)
        assert torch.all(data[0] == 0x5A)
        assert torch.all(sf[0] == 0xA5)
        outputs.append((kernel.payload, kernel.sf, data, sf, dp))
    for actual, expected in zip(outputs[1], outputs[0]):
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.usefixtures("nvfp4_gpu")
def test_partial_window_replay():
    from cuda.bindings import driver as cuda
    from cudnn.moe_ep._nvfp4_schedule import WindowRoutes

    device = torch.device("cuda", torch.cuda.current_device())
    routes = WindowRoutes(SimpleNamespace(names=("unused", "route_slots"), count=2))
    saved = torch.arange(3 * 256, device=device)
    table = torch.tensor([0, saved.data_ptr()], device=device)
    owners = torch.tensor([7, 5, 3], device=device)
    bounds = torch.tensor([1, 3], device=device)
    slots = torch.empty(4 * 256, device=device, dtype=torch.int64)
    experts = torch.empty(4, device=device, dtype=torch.int64)
    with owned_graph() as graph:
        with torch.cuda.graph(graph):
            routes.fn(table, owners, bounds, slots, experts, 4, cuda.CUstream(torch.cuda.current_stream().cuda_stream))
        for begin, end in ((0, 3), (2, 3), (3, 3), (0, 1)):
            bounds.copy_(bounds.new_tensor([begin, end]))
            graph.replay()
            live = end - begin
            assert torch.equal(slots[: live * 256], saved[begin * 256 : end * 256])
            assert torch.equal(experts[:live], owners[begin:end])
            assert (slots[live * 256 :] == -1).all()
            assert (experts[live:] == 0).all()


@pytest.mark.usefixtures("nvfp4_gpu")
def test_swiglu_clamp_boundaries():
    from cudnn.moe_ep._nvfp4_pack import SwiGLUBackward

    device = torch.device("cuda", torch.cuda.current_device())
    kernel = SwiGLUBackward(32, 1.0, device)
    gate = torch.tensor([1.0, 0.0], device=device).repeat(256, 16)
    up = torch.tensor([-1.0, 1.0], device=device).repeat(256, 16)
    p = torch.ones(256, device=device)
    p[1] = 0
    da = torch.ones_like(gate)
    dp = torch.empty_like(p)
    dgu = kernel.run(torch.cat((gate, up), -1), da, p, dp)
    dg, du = dgu.chunk(2, -1)
    assert torch.count_nonzero(dg[:, ::2]) == 0
    assert torch.count_nonzero(du) == 0
    assert torch.count_nonzero(dg[1]) == 0
    torch.testing.assert_close(dp, (F.silu(gate) * up).sum(-1))


def unpack_ref(data, sf):
    levels = sf.new_tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32)
    codes = torch.stack((data & 15, data >> 4), dim=-1).flatten(-2)
    magnitude = levels[(codes & 7).long()]
    values = torch.where(codes < 8, magnitude, -magnitude)
    return (values.unflatten(-1, (-1, 16)) * sf.float().unsqueeze(-1)).flatten(-2)


def oracle(x, dy, ids, p, master1, master2, fw, path, *, check_operands=None):
    e, _, h = master1.shape
    i = master2.shape[-1]
    route_y = torch.zeros((*p.shape, h), device=x.device)
    route_x = torch.zeros_like(route_y)
    dp = torch.zeros_like(p)
    dw1, dw2 = torch.zeros_like(master1), torch.zeros_like(master2)
    saved = []

    def backward_gemm(a, b, divisor):
        # The GEMM consumes raw block-scaled operands. Restore both global
        # multipliers after the FP32 accumulation, as the training contract specifies.
        return ((a @ b.T).double() / x.new_tensor(divisor, dtype=torch.float32).double()).float()

    # The production SwiGLU uses Blackwell's approximate sigmoid. A single
    # FP32 ulp at an E2M1 midpoint can change an entire subsequent dX row.
    # Reproduce just the scalar PTX operations independently of FE kernels.
    from torch.cuda.jiterator import _create_jit_fn

    sigmoid_ref = _create_jit_fn(
        """template <typename T> T moe_sigmoid(T g) {
            float e, s;
            asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(g * -1.4426950408889634f));
            asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(s) : "f"(1.0f + e));
            return s;
        }"""
    )

    for expert in range(e):
        tokens, slots = (ids == expert).nonzero(as_tuple=True)
        if not len(tokens):
            continue
        raw_w1 = unpack_ref(fw.fc1.data[expert], fw.fc1.scale[expert])
        raw_w2 = unpack_ref(fw.fc2.data[expert], fw.fc2.scale[expert])
        a_norm = fw.fc1_norm_const[expert]
        for begin in range(0, len(tokens), 256):
            t, k = tokens[begin : begin + 256], slots[begin : begin + 256]

            def pad(value):
                return F.pad(value, (0, 0, 0, 256 - len(t))).float()

            xp = reference_forward_pack(pad(x[t]), fw.input_norm, bf16_input=True)
            # Both checkpoint alphas apply to the raw FP32 accumulator.
            pre = (xp[2] @ raw_w1.T) * fw.fc31_alpha[expert]
            decoded_x = (xp[2].double() / fw.input_norm.double()).float()
            g, u = pre.chunk(2, -1)
            limit = path.gate_up_clamp
            gc, uc = (g, u) if limit is None else (g.clamp(max=limit), u.clamp(-limit, limit))
            sig = sigmoid_ref(gc)
            s = (uc * gc) * sig
            prob = pad(p[t, k, None])
            raw_ap = reference_forward_pack(prob * s, a_norm, bf16_input=False)
            ap = (*raw_ap[:2], (raw_ap[2].double() / a_norm.double()).float())
            # TRT-LLM restores checkpoint alpha after raw FP32 MMA. Dividing
            # A first changes rounding for non-power-of-two expert scales and
            # can flip the final BF16 result despite identical FP4 operands.
            y = (raw_ap[2] @ raw_w2.T) * fw.fc2_alpha[expert]
            route_y[t, k] = y[: len(t)].bfloat16().float()
            yt = pad(dy[t])
            da = backward_gemm(reference_pack(yt, path.dy_norm, raw=True)[2], reference_pack(master2[expert].T, 2.0, raw=True)[2], path.dy_norm * 2.0)
            dp[t, k] = (da * s).sum(1)[: len(t)]
            if check_operands is None:
                with torch.enable_grad():
                    gv, uv = gc.detach().requires_grad_(), uc.detach().requires_grad_()
                    dg, du = torch.autograd.grad(F.silu(gv) * uv, (gv, uv), grad_outputs=prob * da)
            else:
                silu = gc * sig
                dg = ((prob * da) * uc) * torch.addcmul(sig, silu, 1.0 - sig)
                du = (prob * da) * silu
            if limit is not None:
                dg, du = torch.where(g < limit, dg, 0.0), torch.where(u.abs() < limit, du, 0.0)
            dgu = torch.cat((dg, du), 1)
            route_x[t, k] = backward_gemm(
                reference_pack(dgu, path.dgu_norm, raw=True)[2], reference_pack(master1[expert].T, 4.0, raw=True)[2], path.dgu_norm * 4.0
            )[: len(t)]
            gu_k, x_k, dy_k, a_k = (
                reference_pack(v.T, norm, raw=True)
                for v, norm in ((dgu, path.dgu_norm), (decoded_x, path.x_wgrad_norm), (yt, path.dy_norm), (ap[2], path.a_wgrad_norm))
            )
            dw1[expert] += gu_k[2] @ x_k[2].T
            dw2[expert] += dy_k[2] @ a_k[2].T
            if check_operands is not None:
                check_operands(expert, begin, gu_k, x_k, dy_k, a_k)
            saved.append((t * ids.shape[1] + k, xp, ap, pre))
    dw1 = (dw1.double() / x.new_tensor(path.dgu_norm * path.x_wgrad_norm, dtype=torch.float32).double()).float()
    dw2 = (dw2.double() / x.new_tensor(path.dy_norm * path.a_wgrad_norm, dtype=torch.float32).double()).float()
    # The source combines dX in slot order. A parallel torch.sum can put a
    # value on the other side of a BF16 midpoint for top-k greater than two.
    y = route_y[:, 0].clone()
    dx = torch.zeros_like(route_x[:, 0])
    for slot in range(ids.shape[1]):
        if slot:
            y.add_(route_y[:, slot])
        dx.add_(route_x[:, slot])
    return y.bfloat16(), dx.bfloat16(), dp, dw1, dw2, saved


def bf16_reference_swiglu(g, u, limit):
    if limit is not None:
        # PyTorch clamp differentiates through equality; training uses open bounds.
        g = torch.where(g < limit, g, limit)
        u = torch.where(u.abs() < limit, u, u.clamp(-limit, limit).detach())
    return F.silu(g) * u


def test_bf16_reference_clamp_gradient_at_equality():
    g = torch.tensor([2.0, 1.0, 1.0, 1.0], requires_grad=True)
    u = torch.tensor([1.0, -2.0, 2.0, 1.0], requires_grad=True)
    dg, du = torch.autograd.grad(bf16_reference_swiglu(g, u, 2.0).sum(), (g, u))
    assert dg[0] == 0 and torch.all(du[1:3] == 0)
    assert dg[-1] > 0 and du[-1] > 0


def buffers(req, cls, device):
    return cls(**{f.name: torch.empty(req[f.name][0], device=device, dtype=req[f.name][2]) for f in fields(cls)})


def fixture(e, h, i, device, *, expert_offset=0):
    gen = torch.Generator(device=device).manual_seed(123 + expert_offset)
    w1, w2 = [torch.randn(shape, generator=gen, device=device) / 8 for shape in ((e, 2 * i, h), (e, h, i))]

    def weight(value, norm):
        data, sf, _ = reference_pack(value, norm, raw=True)
        return BlockScaledTensor(data, sf, MoeFormat.NVFP4, tuple(value.shape))

    expert = torch.arange(expert_offset, expert_offset + e, device=device, dtype=torch.float32)
    w1_norm = 8 + expert.remainder(5)
    input_norm = expert.new_tensor(4.0)
    a_norm = (expert + 1) * 2
    fw = MoeEpNvfp4ForwardWeights(weight(w1, w1_norm[:, None, None]), weight(w2, 4), input_norm, a_norm, 1 / (input_norm * w1_norm), 1 / (4 * a_norm))
    bw = MoeEpNvfp4BackwardWeights.from_master(w1, w2, w1_norm=4.0, w2_norm=2.0)
    return fw, bw, w1, w2


def test_trtllm_weight_view():
    fw, *_ = fixture(2, 64, 64, "cpu")

    def native(matrix, interleave):
        def reorder(x):
            return x.reshape(2, 2, -1, 16, x.shape[-1]).transpose(1, 2).reshape_as(x) if interleave else x

        return reorder(matrix.data), torch.stack([physical_scales(x).view(torch.uint8).flatten() for x in reorder(matrix.scale.view(torch.uint8))])

    data1, sf1 = native(fw.fc1, True)
    data2, sf2 = native(fw.fc2, False)
    view = SimpleNamespace(
        fc1_weight=data1,
        fc1_weight_sf=sf1,
        fc2_weight=data2,
        fc2_weight_sf=sf2,
        fc31_alpha=fw.fc31_alpha,
        fc2_alpha=fw.fc2_alpha,
        fc1_norm_const=fw.fc1_norm_const,
    )
    for malformed in (sf1.float(), sf1.reshape(4, -1), sf1[:, :-1]):
        with pytest.raises(ValueError, match="E4M3 scale carrier per expert"):
            MoeEpNvfp4ForwardWeights.from_trtllm(SimpleNamespace(**{**vars(view), "fc1_weight_sf": malformed}), fw.input_norm, input_channel_scale=None)
    actual = MoeEpNvfp4ForwardWeights.from_trtllm(view, fw.input_norm, input_channel_scale=None)
    for a, b in ((actual.fc1, fw.fc1), (actual.fc2, fw.fc2)):
        assert torch.equal(a.data, b.data) and torch.equal(a.scale.view(torch.uint8), b.scale.view(torch.uint8))
    with pytest.raises(ValueError, match="channel scale"):
        MoeEpNvfp4ForwardWeights.from_trtllm(view, fw.input_norm, input_channel_scale=torch.ones(64))


@pytest.mark.usefixtures("nvfp4_gpu")
@pytest.mark.parametrize("count,h,i", [(n, 128, 128) for n in (15, 16, 17, 255, 256, 257)] + [(17, 32, 32), (17, 160, 288)])
def test_training(count, h, i, record_property):
    e = 3
    device = torch.device("cuda", torch.cuda.current_device())
    path = MoeEpDataPathConfig(compute_format=MoeFormat.NVFP4, gate_up_clamp=2.0, dy_norm=4.0, dgu_norm=8.0, x_wgrad_norm=2.0, a_wgrad_norm=4.0)
    if count == 16:
        path = replace(path, dy_norm=3.0, dgu_norm=5.0, x_wgrad_norm=1.25, a_wgrad_norm=7.0)
    op = MoeEp(
        MoeEpConfig(
            model=MoeEpModelConfig(num_experts=e, top_k=2, hidden_size=h, intermediate_size=i),
            parallel=MoeEpParallelConfig(max_tokens_per_rank=count),
            data_path=path,
        )
    )
    req = op.prepare_training(device=device)
    rec = buffers(req, MoeEpTrainingForwardOutputs, device)
    out = buffers(req, MoeEpTrainingBackwardOutputs, device)
    fw, bw, w1, w2 = fixture(e, h, i, device)
    gen = torch.Generator(device=device).manual_seed(456)
    x, dy = [torch.randn((count, h), device=device, dtype=torch.bfloat16, generator=gen) for _ in range(2)]
    ids = torch.tensor([0, 1], device=device, dtype=torch.int32).expand(count, -1).contiguous()
    ids[0] = 0
    ids[-1] = 1
    p = torch.rand((count, 2), device=device, generator=gen)
    p[0] = torch.tensor([0.0, 1.0], device=device)
    if (count, h) == (17, 128):
        rec.activation_norms.fill_(2.0)
        for name in ("fc31_alpha", "fc2_alpha", "fc1_norm_const", "input_norm"):
            scale = rec.activation_norms[0, 0] if name == "input_norm" else rec.activation_norms[:, 0]
            with pytest.raises(ValueError, match=f"{name} must not alias"):
                op.training_forward(x, ids, p, weights=replace(fw, **{name: scale}), out=rec)
        assert torch.all(rec.activation_norms == 2.0)
        shared = torch.ones(1, device=device).expand(e)
        op.training_forward(x, ids, p, weights=replace(fw, fc31_alpha=shared, fc2_alpha=shared, input_norm=shared[0]), out=rec)
        # Checkpoint scales can occupy a column of a larger tensor or be broadcast.
        norm = torch.stack((shared, fw.fc1_norm_const), dim=1)[:, 1]
        alpha2 = torch.stack((fw.fc2_alpha, shared), dim=1)[:, 0]
        fw = replace(fw, fc1_norm_const=norm, fc2_alpha=alpha2)
    y = op.training_forward(x, ids, p, weights=fw, out=rec)
    if count == 257:
        other = buffers(req, MoeEpTrainingForwardOutputs, device)
        op.training_forward(-x, (ids + 1) % e, p * 0.5, weights=fw, out=other)
    dx, dp, operands = op.training_backward(dy, ids, p, weights=bw, forward_record=rec, out=out)
    dw1, dw2 = torch.empty_like(w1), torch.empty_like(w2)
    op.training_wgrad(operands, dw1=dw1, dw2=dw2)
    expected = oracle(x, dy, ids, p, w1, w2, fw, path)
    for a, b in zip((y, dx, dp, dw1, dw2), expected[:5]):
        torch.testing.assert_close(a, b, rtol=3e-5, atol=3e-5)
    for tile, (idx, xp, ap, pre) in enumerate(expected[-1]):
        row = slice(tile * 256, tile * 256 + len(idx))
        assert torch.equal(rec.route_slots[row], idx)
        torch.testing.assert_close(rec.fc1_preact[row], pre[: len(idx)], rtol=3e-6, atol=3e-6)
        for buf, val in ((rec.fc1_a, xp[0]), (rec.fc1_sfa, xp[1]), (rec.saved_a, ap[0]), (rec.saved_sfa, ap[1])):
            assert torch.equal(buf[row].view(torch.uint8), val[: len(idx)].view(torch.uint8))
    if (count, h) == (17, 128):
        for name, weight in (("dw1", dw1), ("dw2", dw2)):
            shifted = weight.new_empty(weight.numel() + 1)[1:].view_as(weight)
            grads = {"dw1": dw1, "dw2": dw2, name: shifted}
            with pytest.raises(ValueError, match="16-byte aligned"):
                op.training_wgrad(operands, **grads)
            with pytest.raises(ValueError, match="16-byte aligned"):
                op.training_backward(dy, ids, p, weights=bw, forward_record=rec, out=out, **grads)
        compact = op.compact_training_record(rec)
        assert compact.route_slots.numel() == int(rec.expert_offsets[-1]) < rec.route_slots.numel()
        assert all(getattr(compact, field.name).data_ptr() != getattr(rec, field.name).data_ptr() for field in fields(rec))
        for field in fields(rec):
            getattr(rec, field.name).zero_()
        with owned_graph() as snapshot_graph:
            with torch.cuda.graph(snapshot_graph):
                op.training_backward(dy, ids, p, weights=bw, forward_record=compact, out=out, dw1=dw1, dw2=dw2)
            for value in (dx, dp, dw1, dw2):
                value.fill_(float("nan"))
            snapshot_graph.replay()
            for result, reference in zip((compact.output, dx, dp, dw1, dw2), expected[:5]):
                torch.testing.assert_close(result, reference, rtol=3e-5, atol=3e-5)
        op.training_forward(x, ids, p, weights=fw, out=rec)
        # A contiguous view may start one byte into its allocation. Both this
        # bank and a strided bank must remain readable on every captured replay.
        left, right = bw.w1_transpose.data, bw.w2_transpose.data
        unaligned = left.new_empty(left.numel() + 1)[1:].view_as(left)
        strided = right.new_empty((*right.shape, 2))[..., 0]
        unaligned.copy_(left)
        strided.copy_(right)
        left_sf, right_sf = bw.w1_transpose.scale, bw.w2_transpose.scale
        offset_sf = left_sf.new_empty(left_sf.numel() + 1)[1:].view_as(left_sf)
        strided_sf = right_sf.new_empty((*right_sf.shape, 2))[..., 1]
        offset_sf.copy_(left_sf)
        strided_sf.copy_(right_sf)
        views = replace(
            bw, w1_transpose=replace(bw.w1_transpose, data=unaligned, scale=offset_sf), w2_transpose=replace(bw.w2_transpose, data=strided, scale=strided_sf)
        )
        with owned_graph() as graph:
            with torch.cuda.graph(graph):
                op.training_backward(dy, ids, p, weights=views, forward_record=rec, out=out, dw1=dw1, dw2=dw2)
            graph.replay()
            for result, reference in zip((dx, dp, dw1, dw2), expected[1:5]):
                torch.testing.assert_close(result, reference, rtol=3e-5, atol=3e-5)
            offset_sf.zero_()
            graph.replay()
            assert torch.count_nonzero(dx) == 0
            offset_sf.copy_(left_sf)
            unaligned.zero_()
            graph.replay()
            assert torch.count_nonzero(dx) == 0
            unaligned.copy_(left)
            for carrier, original in ((strided, right), (strided_sf, right_sf)):
                carrier.zero_()
                for value in (dx, dp, dw1, dw2):
                    value.fill_(float("nan"))
                graph.replay()
                assert torch.count_nonzero(dx) == 0
                assert torch.count_nonzero(dp) == 0
                assert torch.count_nonzero(dw1) == 0
                torch.testing.assert_close(dw2, expected[4], rtol=3e-5, atol=3e-5)
                carrier.copy_(original)
                graph.replay()
                for value, reference in zip((dx, dp, dw1, dw2), expected[1:5]):
                    torch.testing.assert_close(value, reference, rtol=3e-5, atol=3e-5)
    if count == 17:
        # Cover both forward implementations. A padding row that borrows
        # slot zero's negative probability would encode negative zero nibbles.
        p[0, 0] = -1.0
        op.training_forward(x, ids, p, weights=fw, out=rec)
        end = int(rec.expert_offsets[-1])
        padding = rec.route_slots[:end] < 0
        assert padding.any()
        assert not torch.count_nonzero(rec.saved_a[:end][padding])
        assert not torch.count_nonzero(rec.saved_sfa[:end].view(torch.uint8)[padding])
    if count == 257:
        # BF16 matmuls, FP32 gate and routing math; compare the quantization loss
        # separately from the implementation-vs-W4A4 oracle checks above.
        xb = x.detach().requires_grad_()
        mb1, mb2 = [w.bfloat16().requires_grad_() for w in (w1, w2)]
        probs = p.detach().requires_grad_()
        y_ref = torch.zeros_like(x, dtype=torch.float32)
        for expert in range(e):
            tokens, slots = (ids == expert).nonzero(as_tuple=True)
            g, u = F.linear(xb[tokens], mb1[expert]).float().chunk(2, -1)
            s = bf16_reference_swiglu(g, u, path.gate_up_clamp)
            z = F.linear((s * probs[tokens, slots, None]).bfloat16(), mb2[expert])
            y_ref.index_add_(0, tokens, z.float())
        grads = torch.autograd.grad(y_ref, (xb, probs, mb1, mb2), dy.float())
        for name, value, baseline in zip(("dx", "dp", "dw1", "dw2"), (dx, dp, dw1, dw2), grads):
            relative = ((value.float() - baseline.float()).norm() / baseline.float().norm()).item()
            record_property(f"bf16_relative_l2_{name}", relative)
    op.close()


@pytest.mark.usefixtures("nvfp4_gpu")
def test_deferred_wgrad_survives_forward_reuse():
    device = torch.device("cuda", torch.cuda.current_device())
    e, h, i, count = 2, 128, 128, 17
    path = MoeEpDataPathConfig(compute_format=MoeFormat.NVFP4)
    op = MoeEp(
        MoeEpConfig(
            model=MoeEpModelConfig(num_experts=e, hidden_size=h, intermediate_size=i, top_k=1),
            parallel=MoeEpParallelConfig(max_tokens_per_rank=count),
            data_path=path,
        )
    )
    req = op.prepare_training(device=device)
    rec = buffers(req, MoeEpTrainingForwardOutputs, device)
    out = buffers(req, MoeEpTrainingBackwardOutputs, device)
    fw, bw, w1, w2 = fixture(e, h, i, device)
    gen = torch.Generator(device=device).manual_seed(17)
    x, dy = [torch.randn((count, h), device=device, dtype=torch.bfloat16, generator=gen) for _ in range(2)]
    ids = torch.zeros((count, 1), dtype=torch.int32, device=device)
    p = torch.rand((count, 1), generator=gen, device=device)
    dw1, dw2 = torch.empty_like(w1), torch.empty_like(w2)
    kwargs = dict(weights=bw, forward_record=rec)

    def forward(expert):
        ids.fill_(expert)
        op.training_forward(x, ids, p, weights=fw, out=rec)

    forward(0)
    for bad, message in (
        (replace(out, wgrad_expert_offsets=rec.expert_offsets), "must not alias"),
        (replace(out, wgrad_valid_route_counts=None), "supply both"),
        (replace(out, wgrad_expert_offsets=out.wgrad_expert_offsets.int()), "dtype"),
    ):
        with pytest.raises(ValueError, match=message):
            op.training_backward(dy, ids, p, out=bad, **kwargs)

    expected = []
    for expert in range(e):
        forward(expert)
        _, _, operands = op.training_backward(dy, ids, p, out=out, dw1=dw1, dw2=dw2, **kwargs)
        assert torch.count_nonzero(dw1[expert]) and torch.count_nonzero(dw2[expert])
        ref = oracle(x, dy, ids, p, w1, w2, fw, path)
        for value, reference in zip((out.grad_activation, out.dprob, dw1, dw2), ref[1:5]):
            torch.testing.assert_close(value, reference, rtol=3e-5, atol=3e-5)
        expected.append((dw1.clone(), dw2.clone()))
        forward(1 - expert)
        dw1.fill_(float("nan"))
        dw2.fill_(float("nan"))
        op.training_wgrad(operands, dw1=dw1, dw2=dw2)
        for result, reference in zip((dw1, dw2), expected[-1]):
            torch.testing.assert_close(result, reference, rtol=0, atol=0)

    other = buffers(req, MoeEpTrainingBackwardOutputs, device)
    for dest in (out, replace(out, wgrad_expert_offsets=None, wgrad_valid_route_counts=None)):
        with owned_graph() as graph:
            with torch.cuda.graph(graph):
                _, _, operands = op.training_backward(dy, ids, p, out=dest, **kwargs)
            for expert in (0, 1, 0):
                forward(expert)
                graph.replay()
                forward(1 - expert)
                op.training_backward(dy, ids, p, out=other, **kwargs)
                assert operands.valid_route_counts.tolist() == ([count, 0] if expert == 0 else [0, count])
                dw1.fill_(float("nan"))
                dw2.fill_(float("nan"))
                op.training_wgrad(operands, dw1=dw1, dw2=dw2)
                for result, reference in zip((dw1, dw2), expected[expert]):
                    torch.testing.assert_close(result, reference, rtol=0, atol=0)
    op.close()


@pytest.mark.usefixtures("nvfp4_gpu")
@pytest.mark.parametrize("norm", [1.0, 3.0, 7.0])
def test_master_weight_encoding_matches_device_midpoints(norm):
    from cudnn.moe_ep._nvfp4_pack import PackTile

    device = torch.device("cuda", torch.cuda.current_device())
    sf = torch.arange(127, dtype=torch.uint8, device=device).view(torch.float8_e4m3fn).float()
    mids = sf.new_tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    w = torch.zeros((256, 64), device=device)
    blocks = w.reshape(-1, 16)
    for offset, s in enumerate((sf[1:], (sf[:-1] + sf[1:]) / 2)):
        centers = torch.cat((s[:, None] * mids, (s * 6)[:, None]), dim=1) / norm
        for direction, x in enumerate(
            (torch.nextafter(centers, centers.new_tensor(-float("inf"))), centers, torch.nextafter(centers, centers.new_tensor(float("inf"))))
        ):
            start = (3 * offset + direction) * len(s)
            blocks[start : start + len(s)] = torch.cat((x, -x), dim=1)
    # Both public master weights are strided views; the reduction axis changes.
    transpose2 = w.flatten()[: 32 * 256].reshape(32, 256)
    bw = MoeEpNvfp4BackwardWeights.from_master(w.T[None], transpose2.T[None], w1_norm=norm, w2_norm=norm)
    for value, matrix in ((w, bw.w1_transpose), (transpose2, bw.w2_transpose)):
        expected, scale, _ = reference_pack(value, norm)
        assert torch.equal(matrix.data[0], expected)
        assert torch.equal(matrix.scale[0].view(torch.uint8), scale.view(torch.uint8))
        padded = F.pad(value, (0, 0, 0, 256 - len(value)))
        data = torch.empty((256, value.shape[1] // 2), dtype=torch.uint8, device=device)
        sf = torch.empty((256, value.shape[1] // 16), dtype=torch.float8_e4m3fn, device=device)
        PackTile(value.shape[1], torch.float32, False, False).run(padded, w.new_tensor([norm]), data, sf)
        assert torch.equal(data[: len(value)], expected)
        assert torch.equal(sf[: len(value)].view(torch.uint8), scale.view(torch.uint8))


@pytest.mark.usefixtures("nvfp4_gpu")
def test_singleton_expert_views_and_wgrad_division():
    device = torch.device("cuda", torch.cuda.current_device())
    path = MoeEpDataPathConfig(compute_format=MoeFormat.NVFP4, dgu_norm=3.0, dy_norm=3.0)
    model = MoeEpModelConfig(num_experts=1, hidden_size=128, intermediate_size=128, top_k=1)
    op = MoeEp(MoeEpConfig(model=model, parallel=MoeEpParallelConfig(max_tokens_per_rank=5), data_path=path))
    req = op.prepare_training(device=device)
    rec, out = (buffers(req, cls, device) for cls in (MoeEpTrainingForwardOutputs, MoeEpTrainingBackwardOutputs))
    fw, bw, w1, w2 = fixture(1, 128, 128, device)
    x = torch.randn(5, 128, device=device, dtype=torch.bfloat16)
    dy = torch.ones_like(x)
    ids = torch.zeros(5, 1, device=device, dtype=torch.int32)
    prob = torch.ones(5, 1, device=device)

    def run(fw, bw):
        y = op.training_forward(x, ids, prob, weights=fw, out=rec)
        dx, dp, operands = op.training_backward(dy, ids, prob, weights=bw, forward_record=rec, out=out, dw1=w1, dw2=w2)
        return (y, dx, dp, w1, w2), operands

    def odd_stride(matrix):
        def view(t):
            return t.as_strided(t.shape, (1, *t.stride()[1:]))

        return replace(matrix, data=view(matrix.data), scale=view(matrix.scale))

    expected = [v.clone() for v in run(fw, bw)[0]]
    fw = replace(fw, fc1=odd_stride(fw.fc1), fc2=odd_stride(fw.fc2))
    bw = replace(bw, w1_transpose=odd_stride(bw.w1_transpose), w2_transpose=odd_stride(bw.w2_transpose))
    with owned_graph() as graph:
        with torch.cuda.graph(graph):
            values, operands = run(fw, bw)
        for value in values:
            value.fill_(float("nan"))
        graph.replay()
        for value, reference in zip(values, expected):
            torch.testing.assert_close(value, reference, rtol=0, atol=0)

    # Five products of exactly one distinguish RN(5/3) from 5 * RN(1/3).
    for data, sf in (
        (operands.fc1_a, operands.fc1_sfa),
        (operands.fc1_b, operands.fc1_sfb),
        (operands.fc2_a, operands.fc2_sfa),
        (operands.fc2_b, operands.fc2_sfb),
    ):
        data.zero_()
        data[..., :2] = 0x22
        data[..., 2] = 0x02
        sf.fill_(1.0)
    op.training_wgrad(operands, dw1=w1, dw2=w2)
    for w in (w1, w2):
        assert torch.equal(w, torch.full_like(w, 5.0 / 3.0))
    with pytest.raises(ValueError, match="FC1 dgrad divisor"):
        run(fw, replace(bw, w1_norm=3e38))
    op.close()


@pytest.mark.parametrize("invalid", [1e-60, 1e80])
def test_encoding_norm_must_be_representable_in_fp32(invalid):
    with pytest.raises(ValueError, match="FP32"):
        MoeEpDataPathConfig(compute_format=MoeFormat.NVFP4, dy_norm=invalid)
    with pytest.raises(ValueError, match="w1_norm"):
        MoeEpNvfp4BackwardWeights.from_master(torch.empty(1, 64, 32), torch.empty(1, 32, 32), w1_norm=invalid)


@pytest.mark.usefixtures("nvfp4_gpu")
def test_large_encoding_norm_preserves_zero_and_subnormal_inputs():
    from cudnn.moe_ep._nvfp4_pack import DualPack, PackTile

    device = torch.device("cuda", torch.cuda.current_device())
    x = torch.zeros((256, 32), device=device)
    x[:, :8] = x.new_tensor([1e-39, -1e-39, 5e-40, -5e-40, 2.5e-40, -2.5e-40, 0.0, -0.0])
    # SF is 9/512, the magnitudes round to 6, 3, 1.5 and signed zero.
    expected = torch.zeros((256, 16), dtype=torch.uint8, device=device)
    expected[:, :4] = expected.new_tensor([0xF7, 0xD5, 0xB3, 0x80])
    expected_sf = x.new_tensor([9 / 512, 0]).expand(256, 2)
    master, master_sf = pack(x, 1e38)
    data, sf = torch.empty_like(master), torch.empty_like(master_sf)
    PackTile(32, torch.float32, False, False).run(x, x.new_tensor([1e38]), data, sf)
    norm = x.new_tensor([1e38])
    dual = DualPack(32, 256, torch.float32, device, SimpleNamespace(names=("data", "sf"), count=2), "data", "sf")
    token_data = torch.empty((32, 128), device=device, dtype=torch.uint8)
    token_sf = torch.empty((32, 16), device=device, dtype=torch.float8_e4m3fn)
    ptrs = torch.tensor([token_data.data_ptr(), token_sf.data_ptr()], device=device)
    dual.run(x, norm, ptrs, torch.zeros(1, dtype=torch.int64, device=device), 0)
    assert torch.equal(dual.payload, expected)
    assert torch.equal(dual.sf.view(torch.uint8), physical_scales(expected_sf.to(torch.float8_e4m3fn)).view(torch.uint8))
    with owned_graph() as graph:
        with torch.cuda.graph(graph):
            captured, captured_sf = pack(x.T, norm)
        for scale in (1.0, 1e38):
            norm.fill_(scale)
            graph.replay()
            expected_token, expected_token_sf = pack(x.T, scale)
            assert torch.equal(captured, expected_token) and torch.equal(captured_sf.float(), expected_token_sf.float())
        assert torch.equal(token_data, captured) and torch.equal(token_sf.float(), captured_sf.float())
        ref, ref_sf, _ = reference_pack(x, 1e38)
        for payload, scales in ((master, master_sf), (data, sf), (ref, ref_sf)):
            assert torch.equal(payload, expected)
            assert torch.equal(scales.float(), expected_sf)


@pytest.mark.usefixtures("nvfp4_gpu")
def test_saved_activation_decode_before_token_axis_repack():
    from cudnn.moe_ep._nvfp4_pack import PackTile, RepackSaved

    device = torch.device("cuda", torch.cuda.current_device())
    data = torch.zeros((256, 16), dtype=torch.uint8, device=device)
    scales = torch.zeros((256, 2), dtype=torch.float8_e4m3fn, device=device)
    data[0].fill_(0x55)  # Two E2M1 threes per byte.
    data[1].fill_(0x77)
    scales[0].fill_(0.8125)
    scales[1].fill_(448)
    norms = torch.tensor([[7.0, 7.0]], device=device)
    encode = torch.tensor([321.6410217285156], device=device)
    owners = torch.zeros(1, device=device, dtype=torch.int64)
    live = torch.ones_like(owners)
    token = torch.empty((32, 128), dtype=torch.uint8, device=device)
    sf = torch.empty((32, 16), dtype=scales.dtype, device=device)
    # RN((3 * 0.8125) / 7) crosses the E2M1 midpoint after encoding.
    # Multiplying 3 by RN(0.8125 / 7) instead lands exactly on the tie.
    decoded = BlockScaledTensor(data, scales, MoeFormat.NVFP4, (256, 32)).dequantize()
    expected, expected_sf, _ = reference_pack((decoded.double() / 7).float().T, encode)
    assert torch.all(expected[:, 0] == 0x71)
    repack = RepackSaved(32, 1)
    scalar = PackTile(32, torch.uint8, True, True)
    for batched in (True, False):
        if batched:
            repack.run(data, scales, token, sf, norms, owners, encode, live)
        else:
            scalar.run(data, encode, token, sf, source_sf=scales, source_norm=norms[:, 0])
        assert torch.equal(token, expected)
        assert torch.equal(sf.view(torch.uint8), expected_sf.view(torch.uint8))

    # Sweep every finite positive E4M3 scale and all 16 payload nibbles,
    # including negative zero, in the fast path and near FP32 underflow.
    scale_bytes = scales.view(torch.uint8)
    positions = torch.arange(256, dtype=torch.int32, device=device)[:, None]
    nibbles = torch.arange(16, dtype=torch.uint8, device=device)
    data.copy_((nibbles | ((15 - nibbles) << 4)).expand_as(data))
    for source in (1.1, 7.0, 2.0**-110, 2.0**110, 2.0**126):
        norms.fill_(source)
        encode.fill_(source)
        scale_bytes.copy_((positions % 127).expand_as(scale_bytes))
        decoded = BlockScaledTensor(data, scales, MoeFormat.NVFP4, (256, 32)).dequantize()
        expected, expected_sf, _ = reference_pack((decoded.double() / norms[0, 1].double()).float().T, encode)
        repack.run(data, scales, token, sf, norms, owners, encode, live)
        assert torch.equal(token, expected)
        assert torch.equal(sf.view(torch.uint8), expected_sf.view(torch.uint8))


@pytest.mark.usefixtures("nvfp4_gpu")
def test_two_cta_grouped_wgrad_reuses_tmem_across_expert_boundaries():
    from cudnn.moe_ep._nvfp4_wgrad import GroupedWgrad

    device = torch.device("cuda", torch.cuda.current_device())
    dim, tiles = 1024, 3
    ends = torch.zeros(2, device=device, dtype=torch.int32)
    owners = torch.zeros(tiles, device=device, dtype=torch.int64)
    op = GroupedWgrad(dim, dim, tiles * 256, 2, ends, device, expected_routes=1024, norm=1.0)
    rng = torch.Generator(device=device).manual_seed(53)

    def operand():
        data = torch.randint(256, (tiles, dim, 128), device=device, dtype=torch.uint8, generator=rng)
        sf = torch.randint(1, 4, (tiles, dim, 16), device=device, generator=rng).to(torch.float8_e4m3fn)
        dense = BlockScaledTensor(data, sf, MoeFormat.NVFP4, (tiles, dim, 256)).dequantize().transpose(0, 1).reshape(dim, -1)
        return data, sf, dense

    a, sa, x = operand()
    b, sb, y = operand()
    grad = torch.empty((2, dim, dim), device=device)
    with owned_graph() as graph:
        with torch.cuda.graph(graph):
            op.b.bind(b, sb, owners, ends)
            op.run(grad, a, sa, owners, ends)
        for first_end in (256, 0, tiles * 256):
            ends.copy_(ends.new_tensor([first_end, tiles * 256]))
            owners.copy_((torch.arange(tiles, device=device) >= first_end // 256).long())
            grad.fill_(float("nan"))
            graph.replay()
            for expert, (start, stop) in enumerate(((0, first_end), (first_end, tiles * 256))):
                # Small dyadic operands make this entire FP32 dot product exact.
                torch.testing.assert_close(grad[expert], x[:, start:stop] @ y[:, start:stop].T, rtol=0, atol=0)


@pytest.mark.usefixtures("nvfp4_gpu")
def test_prepare_on_two_devices(monkeypatch):
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two visible devices")
    require_nvfp4_devices((0, 1))
    config = MoeEpConfig(
        model=MoeEpModelConfig(num_experts=1, hidden_size=32, intermediate_size=32, top_k=1),
        parallel=MoeEpParallelConfig(max_tokens_per_rank=1),
        data_path=MoeEpDataPathConfig(compute_format=MoeFormat.NVFP4),
    )
    original_graph = torch.cuda.graph
    captures = []

    def implicit_capture(*args, **kwargs):
        captures.append(torch.cuda.current_device())
        return original_graph(*args, **kwargs)

    monkeypatch.setattr(torch.cuda, "graph", implicit_capture)
    for index in (0, 1):
        with torch.cuda.device(index), MoeEp(config) as op:
            device = torch.device("cuda", index)
            req = op.prepare_training(device=device)
            rec = buffers(req, MoeEpTrainingForwardOutputs, device)
            out = buffers(req, MoeEpTrainingBackwardOutputs, device)
            fw, bw, w1, w2 = fixture(1, 32, 32, device)
            x = torch.ones(1, 32, device=device, dtype=torch.bfloat16)
            ids = torch.zeros(1, 1, device=device, dtype=torch.int32)
            prob = torch.ones(1, 1, device=device)
            op.training_forward(x, ids, prob, weights=fw, out=rec)
            actual = op.training_backward(x, ids, prob, weights=bw, forward_record=rec, out=out, dw1=w1, dw2=w2)
            assert all(torch.isfinite(v).all() for v in (*actual[:2], w1, w2))
    assert not captures, "internal preparation used the device-synchronizing graph context manager"


@pytest.mark.usefixtures("nvfp4_gpu")
@pytest.mark.parametrize("padding,capacity", [(128, None), (384, None), (512, None), (128, 768)])
def test_resolved_receive_capacity(padding, capacity):
    config = MoeEpConfig(
        model=MoeEpModelConfig(num_experts=1, hidden_size=32, intermediate_size=32, top_k=1),
        parallel=MoeEpParallelConfig(max_tokens_per_rank=1, token_padding_size=padding, physical_recv_pool_rows=capacity),
        data_path=MoeEpDataPathConfig(compute_format=MoeFormat.NVFP4),
    )
    with MoeEp(config) as op:
        req = op.prepare_training()
        expected = capacity or ((max(256, padding) + 255) // 256 * 256)
        assert op.physical_recv_pool_rows == expected
        assert req["route_slots"][0] == (expected,)


@pytest.mark.usefixtures("nvfp4_gpu")
def test_strict_route_validation_does_not_sync():
    from cudnn.moe_ep._validation import validate_training_input

    with MoeEp(
        MoeEpConfig(
            model=MoeEpModelConfig(num_experts=2, hidden_size=32, intermediate_size=32, top_k=1),
            parallel=MoeEpParallelConfig(max_tokens_per_rank=2),
            data_path=MoeEpDataPathConfig(compute_format=MoeFormat.NVFP4),
        )
    ) as op:
        ids = torch.tensor([[0], [1]], device="cuda", dtype=torch.int32)
        x = torch.zeros((2, 32), device=ids.device, dtype=torch.bfloat16)
        prob = torch.ones((2, 1), device=ids.device)
        mode = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        try:
            validate_training_input(op._execution_state.resolved_config, "activation", x, ids, prob, device=x.device)
        finally:
            torch.cuda.set_sync_debug_mode(mode)


@pytest.mark.usefixtures("nvfp4_gpu")
@pytest.mark.parametrize("width", [32, 128])
def test_checkpoint_negative_views_follow_graph_replay(width):
    device = torch.device("cuda", torch.cuda.current_device())
    config = MoeEpConfig(
        model=MoeEpModelConfig(num_experts=2, hidden_size=width, intermediate_size=width, top_k=2),
        parallel=MoeEpParallelConfig(max_tokens_per_rank=8),
        data_path=MoeEpDataPathConfig(compute_format=MoeFormat.NVFP4, gate_up_clamp=2.0),
    )
    with MoeEp(config) as op:
        req = op.prepare_training(device=device)
        actual, expected = [buffers(req, MoeEpTrainingForwardOutputs, device) for _ in range(2)]
        fw, _, _, _ = fixture(2, width, width, device)
        scales = {}
        for name in ("input_norm", "fc1_norm_const", "fc31_alpha", "fc2_alpha"):
            scale = getattr(fw, name)
            scales[name] = torch.complex(torch.zeros_like(scale), -scale).conj().imag
            assert scales[name].is_neg()
        lazy = replace(fw, **scales)
        x = torch.arange(8 * width, device=device).remainder(7).to(torch.bfloat16).reshape(8, width)
        ids = torch.tensor([0, 1], device=device, dtype=torch.int32).repeat(8, 1)
        p = torch.tensor([0.25, 0.75], device=device).repeat(8, 1)
        op.training_forward(x, ids, p, weights=lazy, out=actual)
        with owned_graph() as graph:
            with torch.cuda.graph(graph):
                y = op.training_forward(x, ids, p, weights=lazy, out=actual)
            for factor in (1.0, 0.75):
                for scale in scales.values():
                    scale.mul_(factor)
                graph.replay()
                materialized = replace(fw, **{name: scale.resolve_neg() for name, scale in scales.items()})
                y_ref = op.training_forward(x, ids, p, weights=materialized, out=expected)
                assert torch.equal(y, y_ref)
                active = expected.route_slots >= 0
                assert torch.equal(actual.route_slots, expected.route_slots)
                assert torch.equal(actual.activation_norms, expected.activation_norms)
                for name in ("fc1_a", "fc1_sfa", "fc1_preact", "saved_a", "saved_sfa"):
                    lhs, rhs = getattr(actual, name), getattr(expected, name)
                    assert torch.equal(lhs.view(torch.uint8)[active], rhs.view(torch.uint8)[active]), name


@pytest.mark.usefixtures("nvfp4_gpu")
def test_small_forward_reads_expert_bank(monkeypatch):
    from cudnn.gemm.cutedsl.dense.amax.api import GemmAmaxSm100

    monkeypatch.setattr(GemmAmaxSm100, "compile", lambda *args, **kwargs: pytest.fail("unexpected standalone amax GEMM compilation"))
    config = MoeEpConfig(
        model=MoeEpModelConfig(num_experts=2, hidden_size=32, intermediate_size=32, top_k=2),
        parallel=MoeEpParallelConfig(max_tokens_per_rank=257),
        data_path=MoeEpDataPathConfig(compute_format=MoeFormat.NVFP4),
    )
    device = torch.device("cuda", torch.cuda.current_device())
    with MoeEp(config) as op:
        rec = buffers(op.prepare_training(device=device), MoeEpTrainingForwardOutputs, device)
        fw, _, w1, w2 = fixture(2, 32, 32, device)
        x = torch.ones(257, 32, device=device, dtype=torch.bfloat16)
        ids = torch.tensor([0, 1], device=device, dtype=torch.int32).repeat(257, 1)
        prob = torch.full((257, 2), 0.375, device=device)
        original = torch.index_select

        def reject_weight_gather(value, *args, **kwargs):
            assert value.ndim != 3, "per-tile expert bank gather"
            return original(value, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(torch, "index_select", reject_weight_gather)
            y = op.training_forward(x, ids, prob, weights=fw, out=rec)
        ref = oracle(x, x, ids, prob, w1, w2, fw, config.data_path)
        torch.testing.assert_close(y, ref[0], rtol=3e-5, atol=3e-5)


@pytest.mark.usefixtures("nvfp4_gpu")
def test_bounded_scheduler_visits_each_live_tile_once():
    from cuda.bindings import driver as cuda
    from cudnn.moe_ep._nvfp4_schedule import RouteConditions, WindowRoutes
    from cudnn.moe_ep._nvfp4_training import Nvfp4Training

    device = torch.device("cuda", torch.cuda.current_device())
    capacity, window, group = 128, 64, 32
    saved = torch.arange(capacity * 256, device=device)
    pointers = torch.tensor([saved.data_ptr()], device=device)
    bindings = SimpleNamespace(names=("route_slots",), count=1, external=pointers)
    bounds = torch.zeros(2, dtype=torch.int64, device=device)
    slots = torch.empty(window * 256, dtype=torch.int64, device=device)
    experts = torch.empty(window, dtype=torch.int64, device=device)
    seen = torch.zeros(capacity * 256, dtype=torch.int32, device=device)
    bad_padding = torch.zeros((), dtype=torch.int32, device=device)
    indices = torch.arange(window * 256, device=device)
    # The conditional body runs on a driver-owned stream. Allocations in this
    # fake consumer would leave allocator entries tied to that stream after
    # conditions.close(), poisoning a later empty_cache()/graph capture.
    absolute, expected, safe = (torch.empty_like(indices) for _ in range(3))
    live_mask, mismatch = (torch.empty_like(indices, dtype=torch.bool) for _ in range(2))
    updates = torch.empty_like(indices, dtype=torch.int32)
    zero_indices = torch.zeros_like(indices)
    invalid_indices = torch.full_like(indices, -1)
    base, limit = (torch.empty((), device=device, dtype=torch.int64) for _ in range(2))

    class Recorder:
        def run(self, state, record, divisors, banks, overlap, owners, width):
            rows = slice(0, width * 256)
            actual = record.route_slots[rows]
            torch.mul(state.run_base, 256, out=base)
            torch.mul(state.live_tiles, 256, out=limit)
            torch.add(base, indices[rows], out=absolute[rows])
            torch.lt(absolute[rows], limit, out=live_mask[rows])
            torch.where(live_mask[rows], absolute[rows], invalid_indices[rows], out=expected[rows])
            torch.ne(actual, expected[rows], out=mismatch[rows])
            updates[rows].copy_(mismatch[rows])
            bad_padding.view(1).scatter_add_(0, zero_indices[rows], updates[rows])
            torch.clamp(actual, min=0, max=seen.numel() - 1, out=safe[rows])
            updates[rows].copy_(live_mask[rows])
            seen.scatter_add_(0, safe[rows], updates[rows])

    conditions = RouteConditions(device)
    state = SimpleNamespace(
        window_inputs={"route_slots": slots, "fc1_preact": torch.empty((window * 256, 0), device=device)},
        window_outputs={},
        buffers={"grad_activation": None},
        run_base=bounds[0],
        live_tiles=bounds[1],
        bounds=bounds,
        bounded_groups=True,
        group_tiles=group,
        window_widths=(window, group),
        remaining_tiles=torch.zeros((), dtype=torch.int64, device=device),
        more_tiles=torch.zeros((), dtype=torch.bool, device=device),
        conditions=conditions,
        routes=WindowRoutes(bindings),
        read_window=bindings,
        tile_experts=torch.arange(capacity, device=device),
        window_experts=experts,
        batches={window: Recorder(), group: Recorder()},
        dgrad_divisors=None,
    )
    try:
        with owned_graph() as graph:
            with torch.cuda.graph(graph):
                allocations = torch.cuda.memory_stats()["allocation.all.allocated"]
                Nvfp4Training._live_windows(state, (), True)
                assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocations
            for live in (32, 33, 64, 65, 96, 97, 128):
                bounds[1].fill_(live)
                seen.zero_()
                bad_padding.zero_()
                slots.fill_(-99)
                graph.replay()
                assert torch.all(seen[: live * 256] == 1)
                assert torch.count_nonzero(seen[live * 256 :]) == 0
                assert bad_padding.item() == 0
    finally:
        conditions.close()
    # Exercise the next caller's allocator cleanup while this test still owns
    # the failure, rather than letting it surface in an unrelated graph test.
    torch.cuda.empty_cache()


@pytest.mark.parametrize(
    "installed,error,cuda_available,capability,reason",
    [
        (False, None, True, (10, 0), "require nvidia-cutlass-dsl"),
        (True, "requires CuTeDSL >=4.7.0", True, (10, 0), "requires CuTeDSL"),
        (True, None, False, None, "require CUDA"),
        (True, None, True, (9, 0), "require Blackwell"),
    ],
)
def test_gpu_environment_gate_skips_before_kernel_import(monkeypatch, installed, error, cuda_available, capability, reason):
    from cudnn.frost import buffers as device_buffers

    monkeypatch.setattr(device_buffers, "cutedsl_state", lambda: (installed, None))
    monkeypatch.setattr(device_buffers, "cutedsl_requirement_error", lambda _: error)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_available)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: capability)
    with pytest.raises(pytest.skip.Exception, match=reason):
        nvfp4_gpu.__wrapped__()


@pytest.mark.usefixtures("nvfp4_gpu")
@pytest.mark.parametrize("invalid", [-1, 2])
def test_strict_cuda_route_validation_rejects_invalid_ids(invalid):
    # A device assertion poisons its context; never issue one in the pytest process.
    import subprocess
    import sys

    script = f"""
import torch
from cudnn.moe_ep import MoeEp, MoeEpConfig, MoeEpDataPathConfig, MoeEpModelConfig, MoeEpParallelConfig, MoeFormat
from cudnn.moe_ep._validation import validate_forward, validate_training_input
torch.cuda.set_device({torch.cuda.current_device()})
def config(fmt):
    op = MoeEp(MoeEpConfig(model=MoeEpModelConfig(num_experts=2, hidden_size=32, intermediate_size=32, top_k=1),
        parallel=MoeEpParallelConfig(max_tokens_per_rank=2), data_path=MoeEpDataPathConfig(compute_format=fmt)))
    return op._execution_state.resolved_config
mx = config(MoeFormat.MXFP8)
nv = config(MoeFormat.NVFP4)
x = torch.zeros((2, 32), device="cuda", dtype=torch.bfloat16)
ids = torch.tensor([[0], [{invalid}]], device=x.device, dtype=torch.int32)
p = torch.ones((2, 1), device=x.device)
w1, w2 = [x.new_empty(shape) for shape in ((2, 32, 64), (2, 32, 32))]
for validate in (lambda: validate_forward(mx, x, w1, w2, ids, p),
                 lambda: validate_training_input(mx, "activation", x, ids, p, device=x.device)):
    try:
        validate()
    except ValueError as exc:
        assert "valid global expert id" in str(exc)
    else:
        raise AssertionError("strict eager validation returned for an invalid expert id")
    torch.cuda.synchronize()
print("recoverable route validation passed", flush=True)
validate_training_input(nv, "activation", x, ids, p, device=x.device)
torch.cuda.synchronize()
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert "recoverable route validation passed" in result.stdout, result.stderr
    assert result.returncode != 0
    assert "valid global expert id" in result.stderr and "device-side assert" in result.stderr


@pytest.mark.parametrize("token_axis", [False, True])
def test_deepgemm_baseline_empty_operand(monkeypatch, token_axis):
    # The operand preparation has no DeepGEMM calls; exercise the real benchmark
    # helper even on CPU-only installations without that optional dependency.
    import importlib.util
    from pathlib import Path
    import sys
    from types import ModuleType

    root = Path(__file__).resolve().parents[3] / "benchmark"
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.setitem(sys.modules, "deep_gemm", ModuleType("deep_gemm"))
    spec = importlib.util.spec_from_file_location("nvfp4_baseline_test", root / "bench_deepgemm_bf16_moe_ep.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    payload, scales = module.fp8_operand.__wrapped__(torch.empty(0, 256), token_axis)
    assert payload.shape == (0, 256) and scales.shape == ((0, 256) if token_axis else (0, 2))


def test_two_device_gate_checks_second_device(monkeypatch):
    checked = []

    def capability(index):
        checked.append(index)
        return (10, 0) if index == 0 else (9, 0)

    monkeypatch.setattr(torch.cuda, "get_device_capability", capability)
    with pytest.raises(pytest.skip.Exception, match="cuda:1"):
        require_nvfp4_devices((0, 1))
    assert checked == [0, 1]


def test_prepare_rejects_sm120_before_allocating(monkeypatch):
    from contextlib import nullcontext

    config = MoeEpConfig(
        model=MoeEpModelConfig(num_experts=1, hidden_size=32, intermediate_size=32, top_k=1),
        parallel=MoeEpParallelConfig(max_tokens_per_rank=1),
        data_path=MoeEpDataPathConfig(compute_format=MoeFormat.NVFP4),
    )
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (12, 0))
    with MoeEp(config) as op, pytest.raises(ValueError, match="SM100 or SM103.*rank 0 has SM120"):
        op.prepare_training(device=0)


@pytest.mark.usefixtures("nvfp4_gpu")
def test_prepare_rejects_capture_before_allocating(monkeypatch):
    from cudnn.moe_ep import _nvfp4_training

    config = MoeEpConfig(
        model=MoeEpModelConfig(num_experts=1, hidden_size=32, intermediate_size=32, top_k=1),
        parallel=MoeEpParallelConfig(max_tokens_per_rank=1),
        data_path=MoeEpDataPathConfig(compute_format=MoeFormat.NVFP4),
    )

    def unexpected_prepare(*args, **kwargs):
        raise AssertionError("entered allocating preparation during capture")

    monkeypatch.setattr(_nvfp4_training, "Nvfp4Training", unexpected_prepare)
    value = torch.zeros(1, device="cuda")
    with MoeEp(config) as op, owned_graph() as graph:
        with torch.cuda.graph(graph):
            with pytest.raises(RuntimeError, match="before CUDA Graph capture"):
                op.prepare_training()
            value.add_(1)
        graph.replay()
        assert value.item() == 1
