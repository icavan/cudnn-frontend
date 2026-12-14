# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit NVFP4 block-scale conversion operations.

These operations materialize the packed E2M1 data and E4M3 scale tensors.  The
result can be reused by FROST block-scale GEMM or by any other consumer that
implements the same F8_128x4 scale layout; conversion is not coupled to a GEMM
plan or hidden inside a graph-pattern matcher.
"""

from __future__ import annotations

import threading
from typing import Any

import cutlass
from cuda.bindings import driver as cuda

from cudnn.api_base import APIBase, TensorDesc, TupleDict
from cudnn.tensor_adapter import detect_framework, get_device, get_shape

from cudnn.frost.buffers import cutedsl_requirement_error

_dsl_error = cutedsl_requirement_error("NVFP4 block-scale conversion")
if _dsl_error is not None:
    raise ImportError(_dsl_error)

from ._nvfp4_block_scale_kernels import (
    BLOCK_SIZE,
    MAX_GROUPS_PER_ROW,
    compile_nvfp4_block_scale_dequantize,
    compile_nvfp4_block_scale_quantize,
)


def _contiguous_stride(shape: tuple[int, ...]) -> tuple[int, ...]:
    return TensorDesc._compute_contiguous_stride(shape)


def _check_single_cuda_device(api: APIBase, *descs: TensorDesc) -> None:
    devices = {desc.device for desc in descs}
    api._value_error_if(
        len(devices) != 1 or next(iter(devices)).type != "cuda",
        f"all tensors must be on one CUDA device; got {sorted(str(device) for device in devices)}",
    )


def _check_sm100_or_newer(api: APIBase, device: Any) -> None:
    """Gate by capability class, not one hard-coded device minor."""

    import torch

    api._runtime_error_if(not torch.cuda.is_available(), "CUDA is not available")
    major, minor = torch.cuda.get_device_capability(device)
    api._not_implemented_error_if(
        major < 10,
        f"NVFP4 block-scale conversion requires SM100+; found SM{major}{minor}",
    )


def _check_problem_shape(api: APIBase, shape: tuple[int, ...]) -> tuple[int, int]:
    api._value_error_if(len(shape) != 3 or shape[0] != 1, f"input must have shape [1,M,K]; got {shape}")
    _, m, k = shape
    api._value_error_if(m <= 0 or m % 128, f"M must be positive and divisible by 128; got {m}")
    api._value_error_if(k <= 0 or k % 64, f"K must be positive and divisible by 64; got {k}")
    api._value_error_if(
        k // BLOCK_SIZE > MAX_GROUPS_PER_ROW,
        f"K/{BLOCK_SIZE} must be <= {MAX_GROUPS_PER_ROW}; got {k // BLOCK_SIZE}",
    )
    return m, k


def _check_desc_contiguous(api: APIBase, name: str, desc: TensorDesc) -> None:
    expected = _contiguous_stride(desc.shape)
    api._value_error_if(desc.stride != expected, f"{name} must be C-contiguous; got shape {desc.shape}, stride {desc.stride}")


def _as_custream(stream: Any, device: Any) -> cuda.CUstream:
    import torch

    if stream is None:
        return cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)
    if isinstance(stream, cuda.CUstream):
        return stream
    if hasattr(stream, "cuda_stream"):
        stream = stream.cuda_stream
    return cuda.CUstream(int(stream))


def _packed_carrier(tensor):
    """Return a metadata-only int8 view accepted by the TVM-FFI kernel ABI."""

    import torch

    if tensor.dtype != torch.int8:
        return tensor.view(torch.int8)
    return tensor


def _runtime_tensor_meta(tensor, *, name: str):
    import torch

    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor; got {type(tensor).__name__}")
    return tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype, tensor.device


def _require_torch_sample(tensor, *, name: str) -> None:
    if detect_framework(tensor) != "torch":
        raise TypeError(f"{name} must be a torch.Tensor")


def _require_runtime_tensor(
    tensor,
    *,
    name: str,
    shape: tuple[int, ...],
    dtypes: tuple[Any, ...],
    device: Any,
    alignment: int,
) -> None:
    actual_shape, stride, dtype, actual_device = _runtime_tensor_meta(tensor, name=name)
    if actual_shape != shape or stride != _contiguous_stride(shape) or dtype not in dtypes or actual_device != device:
        expected_dtypes = ", ".join(str(item) for item in dtypes)
        raise ValueError(
            f"{name} must have shape {shape}, contiguous stride {_contiguous_stride(shape)}, "
            f"dtype one of ({expected_dtypes}), and device {device}; got shape {actual_shape}, "
            f"stride {stride}, dtype {dtype}, device {actual_device}"
        )
    if tensor.data_ptr() % alignment:
        raise ValueError(f"{name} pointer must be {alignment}-byte aligned; got 0x{tensor.data_ptr():x}")


class Nvfp4BlockScaleQuantizer(APIBase):
    """Prepared BF16 to packed-E2M1 + E4M3/F8_128x4 conversion plan.

    ``M`` is symbolic in the compiled kernel.  One plan can therefore execute
    any positive ``M`` divisible by 128 while ``K`` remains the plan-time
    specialization.
    """

    def __init__(self, sample_input, sample_encode_scale, sample_packed, sample_scales):
        super().__init__()
        self._warn_experimental_api()
        for name, tensor in (
            ("sample_input", sample_input),
            ("sample_encode_scale", sample_encode_scale),
            ("sample_packed", sample_packed),
            ("sample_scales", sample_scales),
        ):
            _require_torch_sample(tensor, name=name)
        self.input_desc = self._make_tensor_desc(sample_input, name="input", canonical=True)
        self.encode_desc = self._make_tensor_desc(sample_encode_scale, name="encode_scale", canonical=True)
        self.packed_desc = self._make_tensor_desc(
            sample_packed,
            name="packed",
            interpret_uint8_as_fp4x2=True,
            canonical=True,
        )
        self.scales_desc = self._make_tensor_desc(sample_scales, name="scales", canonical=True)
        self.k = self.input_desc.shape[-1]

    def check_support(self) -> bool:
        self._check_dtype(self.input_desc, cutlass.BFloat16, "input")
        self._check_dtype(self.encode_desc, cutlass.Float32, "encode_scale")
        self._check_dtype(self.packed_desc, [cutlass.Float4E2M1FN, cutlass.Uint8], "packed")
        self._check_dtype(self.scales_desc, cutlass.Float8E4M3FN, "scales")
        m, k = _check_problem_shape(self, self.input_desc.shape)
        self._check_tensor_shape(self.encode_desc, (1, 1, 1), "encode_scale")
        self._check_tensor_shape(self.packed_desc, (1, m, k), "packed")
        self._check_tensor_shape(self.scales_desc, (1, m, k // BLOCK_SIZE), "scales")
        for name, desc in (
            ("input", self.input_desc),
            ("encode_scale", self.encode_desc),
            ("packed", self.packed_desc),
            ("scales", self.scales_desc),
        ):
            _check_desc_contiguous(self, name, desc)
        _check_single_cuda_device(self, self.input_desc, self.encode_desc, self.packed_desc, self.scales_desc)
        _check_sm100_or_newer(self, self.input_desc.device)
        self._is_supported = True
        return True

    def compile(self) -> None:
        import torch

        self._ensure_support_checked()
        if self._compiled_kernel is None:
            with torch.cuda.device(self.input_desc.device):
                self._compiled_kernel = compile_nvfp4_block_scale_quantize(k=self.k)

    def execute(
        self,
        input_tensor,
        encode_scale,
        packed_tensor,
        scale_tensor,
        current_stream: cuda.CUstream | None = None,
    ) -> None:
        import torch

        self._runtime_error_if(self._compiled_kernel is None, "Nvfp4BlockScaleQuantizer is not compiled")
        shape, _, _, device = _runtime_tensor_meta(input_tensor, name="input")
        m, k = _check_problem_shape(self, shape)
        self._value_error_if(k != self.k, f"runtime K must equal compiled K={self.k}; got {k}")
        self._value_error_if(device != self.input_desc.device, f"runtime device must equal compiled device {self.input_desc.device}; got {device}")
        fp4_dtype = getattr(torch, "float4_e2m1fn_x2", None)
        packed_dtypes = tuple(dtype for dtype in (fp4_dtype, torch.uint8) if dtype is not None)
        _require_runtime_tensor(input_tensor, name="input", shape=(1, m, k), dtypes=(torch.bfloat16,), device=device, alignment=16)
        _require_runtime_tensor(encode_scale, name="encode_scale", shape=(1, 1, 1), dtypes=(torch.float32,), device=device, alignment=4)
        _require_runtime_tensor(packed_tensor, name="packed", shape=(1, m, k // 2), dtypes=packed_dtypes, device=device, alignment=16)
        _require_runtime_tensor(
            scale_tensor,
            name="scales",
            shape=(1, m, k // BLOCK_SIZE),
            dtypes=(torch.float8_e4m3fn,),
            device=device,
            alignment=16,
        )
        with torch.cuda.device(device):
            self._compiled_kernel(
                input_tensor,
                encode_scale,
                _packed_carrier(packed_tensor),
                scale_tensor,
                _as_custream(current_stream, device),
            )


class Nvfp4BlockScaleDequantizer(APIBase):
    """Prepared packed-E2M1 + E4M3/F8_128x4 to BF16 conversion plan."""

    def __init__(self, sample_packed, sample_scales, sample_decode_scale, sample_output):
        super().__init__()
        self._warn_experimental_api()
        for name, tensor in (
            ("sample_packed", sample_packed),
            ("sample_scales", sample_scales),
            ("sample_decode_scale", sample_decode_scale),
            ("sample_output", sample_output),
        ):
            _require_torch_sample(tensor, name=name)
        self.packed_desc = self._make_tensor_desc(
            sample_packed,
            name="packed",
            interpret_uint8_as_fp4x2=True,
            canonical=True,
        )
        self.scales_desc = self._make_tensor_desc(sample_scales, name="scales", canonical=True)
        self.decode_desc = self._make_tensor_desc(sample_decode_scale, name="decode_scale", canonical=True)
        self.output_desc = self._make_tensor_desc(sample_output, name="output", canonical=True)
        self.k = self.output_desc.shape[-1]

    def check_support(self) -> bool:
        self._check_dtype(self.packed_desc, [cutlass.Float4E2M1FN, cutlass.Uint8], "packed")
        self._check_dtype(self.scales_desc, cutlass.Float8E4M3FN, "scales")
        self._check_dtype(self.decode_desc, cutlass.Float32, "decode_scale")
        self._check_dtype(self.output_desc, cutlass.BFloat16, "output")
        m, k = _check_problem_shape(self, self.output_desc.shape)
        self._check_tensor_shape(self.packed_desc, (1, m, k), "packed")
        self._check_tensor_shape(self.scales_desc, (1, m, k // BLOCK_SIZE), "scales")
        self._check_tensor_shape(self.decode_desc, (1, 1, 1), "decode_scale")
        for name, desc in (
            ("packed", self.packed_desc),
            ("scales", self.scales_desc),
            ("decode_scale", self.decode_desc),
            ("output", self.output_desc),
        ):
            _check_desc_contiguous(self, name, desc)
        _check_single_cuda_device(self, self.packed_desc, self.scales_desc, self.decode_desc, self.output_desc)
        _check_sm100_or_newer(self, self.output_desc.device)
        self._is_supported = True
        return True

    def compile(self) -> None:
        import torch

        self._ensure_support_checked()
        if self._compiled_kernel is None:
            with torch.cuda.device(self.output_desc.device):
                self._compiled_kernel = compile_nvfp4_block_scale_dequantize(k=self.k)

    def execute(
        self,
        packed_tensor,
        scale_tensor,
        decode_scale,
        output_tensor,
        current_stream: cuda.CUstream | None = None,
    ) -> None:
        import torch

        self._runtime_error_if(self._compiled_kernel is None, "Nvfp4BlockScaleDequantizer is not compiled")
        output_shape, _, _, device = _runtime_tensor_meta(output_tensor, name="output")
        m, k = _check_problem_shape(self, output_shape)
        self._value_error_if(k != self.k, f"runtime K must equal compiled K={self.k}; got {k}")
        self._value_error_if(device != self.output_desc.device, f"runtime device must equal compiled device {self.output_desc.device}; got {device}")
        fp4_dtype = getattr(torch, "float4_e2m1fn_x2", None)
        packed_dtypes = tuple(dtype for dtype in (fp4_dtype, torch.uint8) if dtype is not None)
        _require_runtime_tensor(packed_tensor, name="packed", shape=(1, m, k // 2), dtypes=packed_dtypes, device=device, alignment=16)
        _require_runtime_tensor(
            scale_tensor,
            name="scales",
            shape=(1, m, k // BLOCK_SIZE),
            dtypes=(torch.float8_e4m3fn,),
            device=device,
            alignment=16,
        )
        _require_runtime_tensor(decode_scale, name="decode_scale", shape=(1, 1, 1), dtypes=(torch.float32,), device=device, alignment=4)
        _require_runtime_tensor(output_tensor, name="output", shape=(1, m, k), dtypes=(torch.bfloat16,), device=device, alignment=16)
        with torch.cuda.device(device):
            self._compiled_kernel(
                _packed_carrier(packed_tensor),
                scale_tensor,
                decode_scale,
                output_tensor,
                _as_custream(current_stream, device),
            )


_QUANTIZER_CACHE: dict[tuple[int, int], Nvfp4BlockScaleQuantizer] = {}
_DEQUANTIZER_CACHE: dict[tuple[int, int], Nvfp4BlockScaleDequantizer] = {}
_CACHE_LOCK = threading.Lock()


_TORCH: Any = None
_FP4_DTYPE_UNSET = object()
_FP4_DTYPE: Any = _FP4_DTYPE_UNSET
_TRAINING_KERNELS_MOD: Any = None


def _torch():
    global _TORCH, _FP4_DTYPE
    if _TORCH is None:
        import torch

        _TORCH = torch
        _FP4_DTYPE = getattr(torch, "float4_e2m1fn_x2", None)
    return _TORCH


def _training_kernels():
    global _TRAINING_KERNELS_MOD
    if _TRAINING_KERNELS_MOD is None:
        from . import _nvfp4_training_kernels as mod

        _TRAINING_KERNELS_MOD = mod
    return _TRAINING_KERNELS_MOD


def _allocate_packed(shape, *, device):
    torch = _torch()
    carrier = torch.empty(shape, device=device, dtype=torch.uint8)
    return carrier.view(_FP4_DTYPE) if _FP4_DTYPE is not None else carrier


def _view_packed_from_i64(buf_i64, shape):
    if _FP4_DTYPE is not None:
        return buf_i64.view(_FP4_DTYPE).view(shape)
    return buf_i64.view(_TORCH.uint8).view(shape)


def nvfp4_block_scale_quantize(input_tensor, encode_scale) -> TupleDict:
    """Quantize contiguous BF16 ``[1,M,K]`` into reusable NVFP4 tensors.

    ``encode_scale`` is a CUDA FP32 tensor of shape ``[1,1,1]``.  The returned
    ``packed_tensor`` has physical shape ``[1,M,K/2]`` and the returned E4M3
    ``scale_tensor`` has shape ``[1,M,K/16]`` in F8_128x4 physical order.
    """

    import torch

    if detect_framework(input_tensor) != "torch":
        raise TypeError("nvfp4_block_scale_quantize currently accepts torch tensors")
    shape = get_shape(input_tensor)
    if len(shape) != 3:
        raise ValueError(f"input must have shape [1,M,K]; got {shape}")
    batch, m, k = shape
    if batch != 1 or m <= 0 or m % 128 or k <= 0 or k % 64 or k // BLOCK_SIZE > MAX_GROUPS_PER_ROW:
        raise ValueError(
            "input must have shape [1,M,K] with positive M divisible by 128 and "
            f"positive K divisible by 64 with K/{BLOCK_SIZE} <= {MAX_GROUPS_PER_ROW}; got {shape}"
        )
    device = get_device(input_tensor)
    packed_tensor = _allocate_packed((1, m, k // 2), device=device)
    scale_tensor = torch.empty((1, m, k // BLOCK_SIZE), device=device, dtype=torch.float8_e4m3fn)
    key = (device.index, k)
    with torch.cuda.device(device):
        with _CACHE_LOCK:
            plan = _QUANTIZER_CACHE.get(key)
            if plan is None:
                plan = Nvfp4BlockScaleQuantizer(input_tensor, encode_scale, packed_tensor, scale_tensor)
                plan.check_support()
                plan.compile()
                _QUANTIZER_CACHE[key] = plan
        plan.execute(input_tensor, encode_scale, packed_tensor, scale_tensor)
    return TupleDict(packed_tensor=packed_tensor, scale_tensor=scale_tensor)


def nvfp4_block_scale_dequantize(packed_tensor, scale_tensor, decode_scale):
    """Dequantize reusable NVFP4 tensors to contiguous BF16 ``[1,M,K]``.

    ``decode_scale`` is multiplied after the per-block E4M3 scale.  Pass a CUDA
    FP32 ``[1,1,1]`` tensor containing one when no global rescale is required.
    """

    import torch

    if detect_framework(packed_tensor) != "torch":
        raise TypeError("nvfp4_block_scale_dequantize currently accepts torch tensors")
    packed_shape = get_shape(packed_tensor)
    if len(packed_shape) != 3:
        raise ValueError(f"packed_tensor must have physical shape [1,M,K/2]; got {packed_shape}")
    batch, m, packed_k = packed_shape
    k = packed_k * 2
    if batch != 1 or m <= 0 or m % 128 or k <= 0 or k % 64 or k // BLOCK_SIZE > MAX_GROUPS_PER_ROW:
        raise ValueError(
            "packed_tensor must have physical shape [1,M,K/2] with positive M divisible by 128 and "
            f"positive K divisible by 64 with K/{BLOCK_SIZE} <= {MAX_GROUPS_PER_ROW}; got {packed_shape}"
        )
    device = get_device(packed_tensor)
    output_tensor = torch.empty((batch, m, k), device=device, dtype=torch.bfloat16)
    key = (device.index, k)
    with torch.cuda.device(device):
        with _CACHE_LOCK:
            plan = _DEQUANTIZER_CACHE.get(key)
            if plan is None:
                plan = Nvfp4BlockScaleDequantizer(packed_tensor, scale_tensor, decode_scale, output_tensor)
                plan.check_support()
                plan.compile()
                _DEQUANTIZER_CACHE[key] = plan
        plan.execute(packed_tensor, scale_tensor, decode_scale, output_tensor)
    return output_tensor


_AMAX_SCRATCH: dict[tuple[int, int], Any] = {}
_AMAX_SCRATCH_DEV: dict[int, Any] = {}


def _get_amax_scratch(device, custream):
    dev_idx = device.index
    if custream is None:
        scratch = _AMAX_SCRATCH_DEV.get(dev_idx)
        if scratch is None:
            scratch = _torch().zeros((2,), dtype=_TORCH.int32, device=device)
            _AMAX_SCRATCH_DEV[dev_idx] = scratch
        return scratch
    skey = (dev_idx, int(custream))
    scratch = _AMAX_SCRATCH.get(skey)
    if scratch is None:
        scratch = _torch().zeros((2,), dtype=_TORCH.int32, device=device)
        _AMAX_SCRATCH[skey] = scratch
    return scratch


def _auto_encode_decode_scales(tensor, custream):
    """Derive [encode_scale, decode_scale] in a single zero-memset hardware BF16x2/FP16x2 CuTeDSL kernel."""
    torch = _torch()

    n_groups = tensor.numel() // 16
    device = tensor.device
    if n_groups > 0 and tensor.data_ptr() % 16 == 0:
        scratch = _get_amax_scratch(device, custream)
        out = torch.empty((2,), dtype=torch.float32, device=device)
        grid_x = min(640, max(1, (n_groups * 2 + 255) // 256))
        use_env = custream is None
        fn = _training_kernels().compile_amax_scale(torch_dtype=tensor.dtype, use_env_stream=use_env)
        if device.index == torch.cuda.current_device():
            if use_env:
                fn(tensor.view(-1), scratch, out, n_groups, grid_x)
            else:
                fn(tensor.view(-1), scratch, out, n_groups, grid_x, custream)
        else:
            with torch.cuda.device(device):
                if use_env:
                    fn(tensor.view(-1), scratch, out, n_groups, grid_x)
                else:
                    fn(tensor.view(-1), scratch, out, n_groups, grid_x, custream)
        return out[:1], out[1:]
    amax = torch.linalg.vector_norm(tensor, ord=float("inf")).to(torch.float32).clamp_min(1e-12)
    enc = ((6.0 * 448.0) / amax).reshape(1)
    return enc, enc.reciprocal()


def _round_up(x: int, align: int) -> int:
    return ((x + align - 1) // align) * align


def nvfp4_quantize(
    input_tensor,
    encode_scale=None,
    *,
    stochastic_rounding: bool = False,
    rht: bool = False,
    rht_row: bool | None = None,
    rht_col: bool | None = None,
    rht_sign_mask: int = 0xB4D2,
    return_colwise: bool = False,
    rng_seed: int = 0,
    rng_offset: int = 0,
    swizzle_scales: bool = True,
    stream=None,
):
    """General SM100+ NVFP4 training quantizer (BF16/FP16/FP32, arbitrary M, optional SR, RHT, dual row+col).

    Supports 2D ``[M, K]`` or 3D ``[B, M, K]`` contiguous CUDA tensors with ``K % 16 == 0``.
    When ``encode_scale`` is None, derives the global FP32 encode scale on device from ``input_tensor`` amax.
    When ``return_colwise=True``, executes a single-pass 16x128 SMEM-tiled kernel emitting both
    rowwise ``[M, K/2]`` and colwise transposed ``[K, ceil(M/16)*8]`` NVFP4 tensors.
    """
    torch = _torch()

    if not isinstance(input_tensor, torch.Tensor) or input_tensor.device.type != "cuda":
        raise TypeError("nvfp4_quantize requires a CUDA torch.Tensor")
    if input_tensor.ndim not in (2, 3):
        raise ValueError(f"expected 2D [M,K] or 3D [B,M,K] tensor; got shape {tuple(input_tensor.shape)}")
    x = input_tensor if input_tensor.is_contiguous() else input_tensor.contiguous()
    orig_prefix = x.shape[:-1]
    k = x.shape[-1]
    m = x.numel() // k
    if m <= 0 or k <= 0 or k % 16 != 0:
        raise ValueError(f"nvfp4_quantize requires M > 0 and K divisible by 16; got M={m}, K={k}")
    if return_colwise and x.ndim != 2:
        raise ValueError("return_colwise=True requires a 2D [M, K] tensor")

    device = x.device
    same_dev = device.index == torch.cuda.current_device()
    use_env = stream is None
    custream = None if use_env else _as_custream(stream, device)

    k_groups = k // 16
    m_pad = _round_up(m, 128) if swizzle_scales else m
    k_groups_pad = _round_up(k_groups, 4) if swizzle_scales else k_groups
    total_groups = m * k_groups
    fused_auto = encode_scale is None and (x.data_ptr() % 16 == 0)

    packed_i64 = torch.empty((total_groups,), device=device, dtype=torch.int64)
    sf_shape = (m_pad, k_groups_pad) if swizzle_scales else (*orig_prefix, k_groups)
    sf_numel = m_pad * k_groups_pad if swizzle_scales else total_groups
    alloc_sf = torch.empty if (not swizzle_scales or (m_pad == m and k_groups_pad == k_groups)) else torch.zeros
    scale_flat = alloc_sf((sf_numel,), device=device, dtype=torch.float8_e4m3fn)

    seed_u32 = int(rng_seed) & 0xFFFFFFFF
    off_u32 = int(rng_offset) & 0xFFFFFFFF
    tk = _training_kernels()

    if not return_colwise:
        use_rht = rht if rht_row is None else rht_row
        grid_x = min(4096, max(1, (total_groups + 255) // 256))
        if fused_auto:
            scratch = _get_amax_scratch(device, custream)
            scales_out = torch.empty((2,), dtype=torch.float32, device=device)
            amax_gx = min(640, max(1, (total_groups * 2 + 255) // 256))
            fn = tk.compile_auto_rowwise_quant(
                torch_dtype=x.dtype,
                stochastic_rounding=stochastic_rounding,
                rht=use_rht,
                rht_sign_mask=rht_sign_mask,
                swizzle_scales=swizzle_scales,
                use_env_stream=use_env,
            )
            if same_dev:
                if use_env:
                    fn(x.view(-1), scratch, scales_out, packed_i64, scale_flat, total_groups, amax_gx, m, k_groups, k_groups_pad, seed_u32, off_u32, grid_x)
                else:
                    fn(
                        x.view(-1),
                        scratch,
                        scales_out,
                        packed_i64,
                        scale_flat,
                        total_groups,
                        amax_gx,
                        m,
                        k_groups,
                        k_groups_pad,
                        seed_u32,
                        off_u32,
                        grid_x,
                        custream,
                    )
            else:
                with torch.cuda.device(device):
                    if use_env:
                        fn(x.view(-1), scratch, scales_out, packed_i64, scale_flat, total_groups, amax_gx, m, k_groups, k_groups_pad, seed_u32, off_u32, grid_x)
                    else:
                        fn(
                            x.view(-1),
                            scratch,
                            scales_out,
                            packed_i64,
                            scale_flat,
                            total_groups,
                            amax_gx,
                            m,
                            k_groups,
                            k_groups_pad,
                            seed_u32,
                            off_u32,
                            grid_x,
                            custream,
                        )
            enc, dec = scales_out[:1], scales_out[1:]
        else:
            if encode_scale is None:
                enc, dec = _auto_encode_decode_scales(x, custream)
            else:
                enc = encode_scale.to(device=device, dtype=torch.float32).reshape(1).contiguous()
                dec = enc.reciprocal()
            fn = tk.compile_rowwise_quant(
                torch_dtype=x.dtype,
                stochastic_rounding=stochastic_rounding,
                rht=use_rht,
                rht_sign_mask=rht_sign_mask,
                swizzle_scales=swizzle_scales,
                use_env_stream=use_env,
            )
            if same_dev:
                if use_env:
                    fn(x.view(-1), enc, packed_i64, scale_flat, m, k_groups, k_groups_pad, seed_u32, off_u32, grid_x)
                else:
                    fn(x.view(-1), enc, packed_i64, scale_flat, m, k_groups, k_groups_pad, seed_u32, off_u32, grid_x, custream)
            else:
                with torch.cuda.device(device):
                    if use_env:
                        fn(x.view(-1), enc, packed_i64, scale_flat, m, k_groups, k_groups_pad, seed_u32, off_u32, grid_x)
                    else:
                        fn(x.view(-1), enc, packed_i64, scale_flat, m, k_groups, k_groups_pad, seed_u32, off_u32, grid_x, custream)
        return TupleDict(
            packed_tensor=_view_packed_from_i64(packed_i64, (*orig_prefix, k // 2)),
            scale_tensor=scale_flat.view(sf_shape),
            encode_scale=enc,
            decode_scale=dec,
        )

    use_rht_row = rht if rht_row is None else rht_row
    use_rht_col = rht if rht_col is None else rht_col
    m_groups = (m + 15) // 16
    k_pad = _round_up(k, 128) if swizzle_scales else k
    m_groups_pad = _round_up(m_groups, 4) if swizzle_scales else m_groups
    col_i64 = torch.empty((k * m_groups,), device=device, dtype=torch.int64)
    csf_shape = (k_pad, m_groups_pad) if swizzle_scales else (k, m_groups)
    alloc_csf = torch.empty if (not swizzle_scales or (k_pad == k and m_groups_pad == m_groups)) else torch.zeros
    col_sf_flat = alloc_csf((csf_shape[0] * csf_shape[1],), device=device, dtype=torch.float8_e4m3fn)
    gx, gy = (m + 127) // 128, (k + 127) // 128

    if fused_auto:
        scratch = _get_amax_scratch(device, custream)
        scales_out = torch.empty((2,), dtype=torch.float32, device=device)
        amax_gx = min(640, max(1, (total_groups * 2 + 255) // 256))
        fn = tk.compile_auto_dual_quant(
            torch_dtype=x.dtype,
            stochastic_rounding=stochastic_rounding,
            rht_row=use_rht_row,
            rht_col=use_rht_col,
            rht_sign_mask=rht_sign_mask,
            swizzle_scales=swizzle_scales,
            use_env_stream=use_env,
        )
        if same_dev:
            if use_env:
                fn(
                    x.view(-1),
                    scratch,
                    scales_out,
                    packed_i64,
                    scale_flat,
                    col_i64,
                    col_sf_flat,
                    total_groups,
                    amax_gx,
                    m,
                    k,
                    m_groups_pad,
                    k_groups_pad,
                    seed_u32,
                    off_u32,
                    gx,
                    gy,
                )
            else:
                fn(
                    x.view(-1),
                    scratch,
                    scales_out,
                    packed_i64,
                    scale_flat,
                    col_i64,
                    col_sf_flat,
                    total_groups,
                    amax_gx,
                    m,
                    k,
                    m_groups_pad,
                    k_groups_pad,
                    seed_u32,
                    off_u32,
                    gx,
                    gy,
                    custream,
                )
        else:
            with torch.cuda.device(device):
                if use_env:
                    fn(
                        x.view(-1),
                        scratch,
                        scales_out,
                        packed_i64,
                        scale_flat,
                        col_i64,
                        col_sf_flat,
                        total_groups,
                        amax_gx,
                        m,
                        k,
                        m_groups_pad,
                        k_groups_pad,
                        seed_u32,
                        off_u32,
                        gx,
                        gy,
                    )
                else:
                    fn(
                        x.view(-1),
                        scratch,
                        scales_out,
                        packed_i64,
                        scale_flat,
                        col_i64,
                        col_sf_flat,
                        total_groups,
                        amax_gx,
                        m,
                        k,
                        m_groups_pad,
                        k_groups_pad,
                        seed_u32,
                        off_u32,
                        gx,
                        gy,
                        custream,
                    )
        enc, dec = scales_out[:1], scales_out[1:]
    else:
        if encode_scale is None:
            enc, dec = _auto_encode_decode_scales(x, custream)
        else:
            enc = encode_scale.to(device=device, dtype=torch.float32).reshape(1).contiguous()
            dec = enc.reciprocal()
        fn = tk.compile_dual_quant(
            torch_dtype=x.dtype,
            stochastic_rounding=stochastic_rounding,
            rht_row=use_rht_row,
            rht_col=use_rht_col,
            rht_sign_mask=rht_sign_mask,
            swizzle_scales=swizzle_scales,
            use_env_stream=use_env,
        )
        if same_dev:
            if use_env:
                fn(x.view(-1), enc, packed_i64, scale_flat, col_i64, col_sf_flat, m, k, m_groups_pad, k_groups_pad, seed_u32, off_u32, gx, gy)
            else:
                fn(x.view(-1), enc, packed_i64, scale_flat, col_i64, col_sf_flat, m, k, m_groups_pad, k_groups_pad, seed_u32, off_u32, gx, gy, custream)
        else:
            with torch.cuda.device(device):
                if use_env:
                    fn(x.view(-1), enc, packed_i64, scale_flat, col_i64, col_sf_flat, m, k, m_groups_pad, k_groups_pad, seed_u32, off_u32, gx, gy)
                else:
                    fn(x.view(-1), enc, packed_i64, scale_flat, col_i64, col_sf_flat, m, k, m_groups_pad, k_groups_pad, seed_u32, off_u32, gx, gy, custream)
    return TupleDict(
        packed_tensor=_view_packed_from_i64(packed_i64, (*orig_prefix, k // 2)),
        scale_tensor=scale_flat.view(sf_shape),
        colwise_packed_tensor=_view_packed_from_i64(col_i64, (k, m_groups * 8)),
        colwise_scale_tensor=col_sf_flat.view(csf_shape),
        encode_scale=enc,
        decode_scale=dec,
    )


def nvfp4_quantize_weight_2d(
    weight,
    encode_scale=None,
    *,
    return_transpose: bool = True,
    swizzle_scales: bool = True,
    stream=None,
    swizzle_transpose_scales: bool | None = None,
    gate_up_interleave: bool = False,
):
    """2D 16x16 block-scaled NVFP4 weight quantizer emitting bitwise-consistent W and W^T.

    Accepts 2D ``[N, K]`` or 3D ``[E, N, K]`` contiguous BF16/FP16/FP32 CUDA weights with
    ``N % 16 == 0`` and ``K % 16 == 0``. Every 16x16 tile shares one E4M3 scale factor,
    guaranteeing ``dequant(W).transpose(-1, -2) == dequant(W^T)`` bitwise. When
    ``gate_up_interleave=True`` (requires ``N % 32 == 0``), forward ``W`` and its scales are
    emitted directly in TRT-native 16-row interleaved gate/up layout while ``W^T`` remains logical.
    """
    torch = _torch()

    if not isinstance(weight, torch.Tensor) or weight.device.type != "cuda":
        raise TypeError("nvfp4_quantize_weight_2d requires a CUDA torch.Tensor")
    if weight.ndim not in (2, 3):
        raise ValueError(f"expected 2D [N,K] or 3D [E,N,K] weight; got shape {tuple(weight.shape)}")
    is_2d = weight.ndim == 2
    w = weight if weight.is_contiguous() else weight.contiguous()
    if is_2d:
        e = 1
        n, k = w.shape
    else:
        e, n, k = w.shape
    if n <= 0 or k <= 0 or n % 16 != 0 or k % 16 != 0:
        raise ValueError(f"nvfp4_quantize_weight_2d requires N, K divisible by 16; got {(e, n, k)}")
    if gate_up_interleave and n % 32 != 0:
        raise ValueError(f"gate_up_interleave=True requires N divisible by 32; got N={n}")

    swz_wt = swizzle_scales if swizzle_transpose_scales is None else bool(swizzle_transpose_scales)
    device = w.device
    same_dev = device.index == torch.cuda.current_device()
    use_env = stream is None
    custream = None if use_env else _as_custream(stream, device)

    n_groups = n // 16
    k_groups = k // 16
    n_pad = _round_up(n, 128) if swizzle_scales else n
    k_groups_pad = _round_up(k_groups, 4) if swizzle_scales else k_groups
    k_pad = _round_up(k, 128) if swz_wt else k
    n_groups_pad = _round_up(n_groups, 4) if swz_wt else n_groups
    total_groups = e * n * k_groups
    fused_auto = encode_scale is None and (w.data_ptr() % 16 == 0)

    w_sf_stride_e = (n_pad * k_groups_pad) if swizzle_scales else (n * k_groups)
    wt_sf_stride_e = ((k_pad * n_groups_pad) if swz_wt else (k * n_groups)) if return_transpose else 0

    w_i64 = torch.empty((total_groups,), device=device, dtype=torch.int64)
    alloc_w = torch.empty if (not swizzle_scales or (n_pad == n and k_groups_pad == k_groups)) else torch.zeros
    w_sf_flat = alloc_w((e * w_sf_stride_e,), device=device, dtype=torch.float8_e4m3fn)

    wt_i64 = None
    wt_sf_flat = None
    if return_transpose:
        wt_i64 = torch.empty((e * k * n_groups,), device=device, dtype=torch.int64)
        alloc_wt = torch.empty if (not swz_wt or (k_pad == k and n_groups_pad == n_groups)) else torch.zeros
        wt_sf_flat = alloc_wt((e * wt_sf_stride_e,), device=device, dtype=torch.float8_e4m3fn)

    gx, gy = (n + 127) // 128, (k + 127) // 128
    tk = _training_kernels()

    if fused_auto:
        scratch = _get_amax_scratch(device, custream)
        scales_out = torch.empty((2,), dtype=torch.float32, device=device)
        amax_gx = min(640, max(1, (total_groups * 2 + 255) // 256))
        fn = tk.compile_auto_weight_2d_quant(
            torch_dtype=w.dtype,
            return_transpose=return_transpose,
            swizzle_scales=swizzle_scales,
            swizzle_transpose_scales=swz_wt,
            gate_up_interleave=gate_up_interleave,
            use_env_stream=use_env,
        )
        if same_dev:
            if use_env:
                fn(
                    w.view(-1),
                    scratch,
                    scales_out,
                    w_i64,
                    w_sf_flat,
                    wt_i64,
                    wt_sf_flat,
                    total_groups,
                    amax_gx,
                    n,
                    k,
                    n_groups_pad,
                    k_groups_pad,
                    w_sf_stride_e,
                    wt_sf_stride_e,
                    gx,
                    gy,
                    e,
                )
            else:
                fn(
                    w.view(-1),
                    scratch,
                    scales_out,
                    w_i64,
                    w_sf_flat,
                    wt_i64,
                    wt_sf_flat,
                    total_groups,
                    amax_gx,
                    n,
                    k,
                    n_groups_pad,
                    k_groups_pad,
                    w_sf_stride_e,
                    wt_sf_stride_e,
                    gx,
                    gy,
                    e,
                    custream,
                )
        else:
            with torch.cuda.device(device):
                if use_env:
                    fn(
                        w.view(-1),
                        scratch,
                        scales_out,
                        w_i64,
                        w_sf_flat,
                        wt_i64,
                        wt_sf_flat,
                        total_groups,
                        amax_gx,
                        n,
                        k,
                        n_groups_pad,
                        k_groups_pad,
                        w_sf_stride_e,
                        wt_sf_stride_e,
                        gx,
                        gy,
                        e,
                    )
                else:
                    fn(
                        w.view(-1),
                        scratch,
                        scales_out,
                        w_i64,
                        w_sf_flat,
                        wt_i64,
                        wt_sf_flat,
                        total_groups,
                        amax_gx,
                        n,
                        k,
                        n_groups_pad,
                        k_groups_pad,
                        w_sf_stride_e,
                        wt_sf_stride_e,
                        gx,
                        gy,
                        e,
                        custream,
                    )
        enc, dec = scales_out[:1], scales_out[1:]
    else:
        if encode_scale is None:
            enc, dec = _auto_encode_decode_scales(w, custream)
        else:
            enc = encode_scale.to(device=device, dtype=torch.float32).reshape(1).contiguous()
            dec = enc.reciprocal()
        fn = tk.compile_weight_2d_quant(
            torch_dtype=w.dtype,
            return_transpose=return_transpose,
            swizzle_scales=swizzle_scales,
            swizzle_transpose_scales=swz_wt,
            gate_up_interleave=gate_up_interleave,
            use_env_stream=use_env,
        )
        if same_dev:
            if use_env:
                fn(w.view(-1), enc, w_i64, w_sf_flat, wt_i64, wt_sf_flat, n, k, n_groups_pad, k_groups_pad, w_sf_stride_e, wt_sf_stride_e, gx, gy, e)
            else:
                fn(w.view(-1), enc, w_i64, w_sf_flat, wt_i64, wt_sf_flat, n, k, n_groups_pad, k_groups_pad, w_sf_stride_e, wt_sf_stride_e, gx, gy, e, custream)
        else:
            with torch.cuda.device(device):
                if use_env:
                    fn(w.view(-1), enc, w_i64, w_sf_flat, wt_i64, wt_sf_flat, n, k, n_groups_pad, k_groups_pad, w_sf_stride_e, wt_sf_stride_e, gx, gy, e)
                else:
                    fn(
                        w.view(-1),
                        enc,
                        w_i64,
                        w_sf_flat,
                        wt_i64,
                        wt_sf_flat,
                        n,
                        k,
                        n_groups_pad,
                        k_groups_pad,
                        w_sf_stride_e,
                        wt_sf_stride_e,
                        gx,
                        gy,
                        e,
                        custream,
                    )

    w_sf_shape = ((n_pad, k_groups_pad) if swizzle_scales else (n, k_groups)) if is_2d else ((e, n_pad, k_groups_pad) if swizzle_scales else (e, n, k_groups))
    w_packed = _view_packed_from_i64(w_i64, (n, k // 2) if is_2d else (e, n, k // 2))
    w_scale = w_sf_flat.view(w_sf_shape)
    if return_transpose:
        wt_sf_shape = ((k_pad, n_groups_pad) if swz_wt else (k, n_groups)) if is_2d else ((e, k_pad, n_groups_pad) if swz_wt else (e, k, n_groups))
        return TupleDict(
            packed_tensor=w_packed,
            scale_tensor=w_scale,
            transposed_packed_tensor=_view_packed_from_i64(wt_i64, (k, n // 2) if is_2d else (e, k, n // 2)),
            transposed_scale_tensor=wt_sf_flat.view(wt_sf_shape),
            encode_scale=enc,
            decode_scale=dec,
        )
    return TupleDict(packed_tensor=w_packed, scale_tensor=w_scale, encode_scale=enc, decode_scale=dec)


def rmsnorm_rht_nvfp4_quant(
    input_tensor,
    weight,
    encode_scale=None,
    *,
    eps: float = 1e-5,
    rht: bool = True,
    rht_sign_mask: int = 0xB4D2,
    stochastic_rounding: bool = False,
    rng_seed: int = 0,
    rng_offset: int = 0,
    swizzle_scales: bool = True,
    stream=None,
    return_colwise: bool = False,
    return_rstd: bool = False,
    rht_row: bool | None = None,
    rht_col: bool | None = None,
    residual=None,
):
    """Fused RMSNorm (+ optional residual add + rstd save) + optional 16-pt RHT + rowwise/dual NVFP4 quantization."""
    import torch
    from ._nvfp4_training_kernels import compile_rmsnorm_dual_nvfp4, compile_rmsnorm_rht_nvfp4

    if not isinstance(input_tensor, torch.Tensor) or input_tensor.device.type != "cuda":
        raise TypeError("rmsnorm_rht_nvfp4_quant requires a CUDA torch.Tensor")
    if input_tensor.ndim != 2:
        raise ValueError(f"expected 2D [M, K] input; got {tuple(input_tensor.shape)}")
    x = input_tensor if input_tensor.is_contiguous() else input_tensor.contiguous()
    w = weight if (weight.is_contiguous() and weight.dtype == x.dtype) else weight.to(dtype=x.dtype).contiguous()
    m, k = x.shape
    if w.shape != (k,) or k % 16 != 0 or m <= 0:
        raise ValueError(f"expected weight shape ({k},) with K % 16 == 0 and M > 0; got x={x.shape}, w={w.shape}")

    has_residual = residual is not None
    res_in = None
    out_res = None
    if has_residual:
        if not isinstance(residual, torch.Tensor) or residual.shape != x.shape or residual.device != x.device:
            raise ValueError(f"residual must match input shape {tuple(x.shape)} on {x.device}")
        res_in = residual if (residual.is_contiguous() and residual.dtype == x.dtype) else residual.to(dtype=x.dtype).contiguous()
        out_res = torch.empty_like(x)

    device = x.device
    enc = (
        torch.ones((1,), dtype=torch.float32, device=device)
        if encode_scale is None
        else encode_scale.to(device=device, dtype=torch.float32).reshape(1).contiguous()
    )
    dec = enc.reciprocal()
    k_groups = k // 16
    m_pad = _round_up(m, 128) if swizzle_scales else m
    k_groups_pad = _round_up(k_groups, 4) if swizzle_scales else k_groups

    packed_tensor = _allocate_packed((m, k // 2), device=device)
    if swizzle_scales:
        alloc_sf = torch.empty if (m_pad == m and k_groups_pad == k_groups) else torch.zeros
        scale_tensor = alloc_sf((m_pad, k_groups_pad), device=device, dtype=torch.float8_e4m3fn)
    else:
        scale_tensor = torch.empty((m, k_groups), device=device, dtype=torch.float8_e4m3fn)

    rstd_out = torch.empty((m,), device=device, dtype=torch.float32) if return_rstd else None
    custream = _as_custream(stream, device)
    seed_u32 = int(rng_seed) & 0xFFFFFFFF
    off_u32 = int(rng_offset) & 0xFFFFFFFF

    if not return_colwise:
        use_rht = rht if rht_row is None else bool(rht_row)
        with torch.cuda.device(device):
            fn = compile_rmsnorm_rht_nvfp4(
                torch_dtype=x.dtype,
                rht=use_rht,
                rht_sign_mask=rht_sign_mask,
                stochastic_rounding=stochastic_rounding,
                swizzle_scales=swizzle_scales,
                has_residual=has_residual,
                return_rstd=return_rstd,
            )
            fn(
                x.view(-1),
                w.view(-1),
                enc,
                packed_tensor.view(torch.int64).view(-1),
                scale_tensor.view(-1),
                res_in.view(-1) if has_residual else None,
                out_res.view(-1) if has_residual else None,
                rstd_out,
                m,
                k,
                k_groups_pad,
                float(eps),
                seed_u32,
                off_u32,
                min(4096, m),
                custream,
            )
        out = TupleDict(packed_tensor=packed_tensor, scale_tensor=scale_tensor, encode_scale=enc, decode_scale=dec)
        if return_rstd:
            out["rstd"] = rstd_out
        if has_residual:
            out["residual_output"] = out_res
        return out

    use_rht_row = rht if rht_row is None else bool(rht_row)
    use_rht_col = rht if rht_col is None else bool(rht_col)
    m_groups = (m + 15) // 16
    k_pad = _round_up(k, 128) if swizzle_scales else k
    m_groups_pad = _round_up(m_groups, 4) if swizzle_scales else m_groups
    col_packed = _allocate_packed((k, m_groups * 8), device=device)
    if swizzle_scales:
        alloc_csf = torch.empty if (k_pad == k and m_groups_pad == m_groups) else torch.zeros
        col_scale = alloc_csf((k_pad, m_groups_pad), device=device, dtype=torch.float8_e4m3fn)
    else:
        col_scale = torch.empty((k, m_groups), device=device, dtype=torch.float8_e4m3fn)

    rstd_buf = rstd_out if return_rstd else torch.empty((m,), device=device, dtype=torch.float32)
    with torch.cuda.device(device):
        fn = compile_rmsnorm_dual_nvfp4(
            torch_dtype=x.dtype,
            rht_row=use_rht_row,
            rht_col=use_rht_col,
            rht_sign_mask=rht_sign_mask,
            stochastic_rounding=stochastic_rounding,
            swizzle_scales=swizzle_scales,
            has_residual=has_residual,
        )
        fn(
            x.view(-1),
            w.view(-1),
            enc,
            packed_tensor.view(torch.int64).view(-1),
            scale_tensor.view(-1),
            col_packed.view(torch.int64).view(-1),
            col_scale.view(-1),
            res_in.view(-1) if has_residual else None,
            out_res.view(-1) if has_residual else None,
            rstd_buf,
            m,
            k,
            m_groups_pad,
            k_groups_pad,
            float(eps),
            seed_u32,
            off_u32,
            min(4096, m),
            (m + 63) // 64,
            (k + 63) // 64,
            custream,
        )
    out = TupleDict(
        packed_tensor=packed_tensor,
        scale_tensor=scale_tensor,
        colwise_packed_tensor=col_packed,
        colwise_scale_tensor=col_scale,
        encode_scale=enc,
        decode_scale=dec,
    )
    if return_rstd:
        out["rstd"] = rstd_out
    if has_residual:
        out["residual_output"] = out_res
    return out


def nvfp4_adamw_step(
    weight,
    grad,
    exp_avg,
    exp_avg_sq,
    encode_scale,
    *,
    lr: float = 1e-4,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float = 0.01,
    step: int = 1,
    grad_scale: float = 1.0,
    return_transpose: bool = True,
    swizzle_scales: bool = True,
    swizzle_transpose_scales: bool | None = None,
    gate_up_interleave: bool = False,
    collect_amax: bool = True,
    out_w_packed=None,
    out_w_scales=None,
    out_wt_packed=None,
    out_wt_scales=None,
    out_amax=None,
    stream=None,
):
    """Single-pass fused FP32 AdamW update + 2D 16x16 NVFP4 weight quantization (W + W^T + next_amax).

    Updates ``weight``, ``exp_avg``, and ``exp_avg_sq`` in-place and emits bitwise-consistent 2D 16x16
    block-scaled NVFP4 ``W`` (logical or TRT-native 16-row gate/up interleaved) and ``W^T`` in one HBM
    pass, eliminating the separate multi-GB weight read pass of weight quantization each optimizer step.
    Optionally writes into caller-provided pre-allocated ``out_*`` buffers for zero-allocation CUDA Graph
    execution and collects ``next_amax`` via relaxed global atomicMax for delayed scaling.
    """
    import torch
    from ._nvfp4_training_kernels import compile_fused_adamw_weight_2d

    for name, t in (("weight", weight), ("exp_avg", exp_avg), ("exp_avg_sq", exp_avg_sq)):
        if not isinstance(t, torch.Tensor) or t.device.type != "cuda" or t.dtype != torch.float32 or not t.is_contiguous():
            raise ValueError(f"{name} must be a contiguous FP32 CUDA tensor")
    if not isinstance(grad, torch.Tensor) or grad.device != weight.device or grad.shape != weight.shape:
        raise ValueError(f"grad must match weight shape {tuple(weight.shape)} on {weight.device}")
    if exp_avg.shape != weight.shape or exp_avg_sq.shape != weight.shape:
        raise ValueError("exp_avg and exp_avg_sq must match weight shape")
    if weight.ndim not in (2, 3):
        raise ValueError(f"expected 2D [N,K] or 3D [E,N,K] weight; got shape {tuple(weight.shape)}")
    if step < 1:
        raise ValueError(f"step must be >= 1; got {step}")

    is_2d = weight.ndim == 2
    g = grad if grad.is_contiguous() else grad.contiguous()
    w3 = weight.unsqueeze(0) if is_2d else weight
    e, n, k = w3.shape
    if n <= 0 or k <= 0 or n % 16 != 0 or k % 16 != 0:
        raise ValueError(f"nvfp4_adamw_step requires N, K divisible by 16; got {(e, n, k)}")
    if gate_up_interleave and n % 32 != 0:
        raise ValueError(f"gate_up_interleave=True requires N divisible by 32; got N={n}")

    swz_wt = swizzle_scales if swizzle_transpose_scales is None else bool(swizzle_transpose_scales)
    device = weight.device
    enc = encode_scale.to(device=device, dtype=torch.float32).reshape(1).contiguous()
    dec = enc.reciprocal()

    n_groups = n // 16
    k_groups = k // 16
    n_pad = _round_up(n, 128) if swizzle_scales else n
    k_groups_pad = _round_up(k_groups, 4) if swizzle_scales else k_groups
    k_pad = _round_up(k, 128) if swz_wt else k
    n_groups_pad = _round_up(n_groups, 4) if swz_wt else n_groups

    if out_w_packed is None:
        w_packed = _allocate_packed((e, n, k // 2), device=device)
    else:
        w_packed = out_w_packed.unsqueeze(0) if (is_2d and out_w_packed.ndim == 2) else out_w_packed
    if out_w_scales is None:
        alloc_w = torch.empty if (not swizzle_scales or (n_pad == n and k_groups_pad == k_groups)) else torch.zeros
        w_scale = alloc_w((e, n_pad, k_groups_pad), device=device, dtype=torch.float8_e4m3fn)
    else:
        w_scale = out_w_scales.view(e, n_pad, k_groups_pad)

    wt_packed = None
    wt_scale = None
    if return_transpose:
        if out_wt_packed is None:
            wt_packed = _allocate_packed((e, k, n // 2), device=device)
        else:
            wt_packed = out_wt_packed.unsqueeze(0) if (is_2d and out_wt_packed.ndim == 2) else out_wt_packed
        if out_wt_scales is None:
            alloc_wt = torch.empty if (not swz_wt or (k_pad == k and n_groups_pad == n_groups)) else torch.zeros
            wt_scale = alloc_wt((e, k_pad, n_groups_pad), device=device, dtype=torch.float8_e4m3fn)
        else:
            wt_scale = out_wt_scales.view(e, k_pad, n_groups_pad)

    amax_buf = None
    if collect_amax:
        if out_amax is None:
            amax_buf = torch.zeros((1,), dtype=torch.float32, device=device)
        else:
            amax_buf = out_amax.reshape(1)
            amax_buf.zero_()

    w_sf_stride_e = w_scale.shape[1] * w_scale.shape[2]
    wt_sf_stride_e = (wt_scale.shape[1] * wt_scale.shape[2]) if return_transpose else 0

    bc1 = 1.0 - (beta1**step)
    bc2 = 1.0 - (beta2**step)
    step_size = float(lr) / bc1
    bc2_inv = 1.0 / bc2
    wd_factor = 1.0 - float(lr) * float(weight_decay)

    custream = _as_custream(stream, device)
    with torch.cuda.device(device):
        fn = compile_fused_adamw_weight_2d(
            grad_torch_dtype=g.dtype,
            return_transpose=return_transpose,
            swizzle_w_scales=swizzle_scales,
            swizzle_wt_scales=swz_wt,
            gate_up_interleave=gate_up_interleave,
            collect_amax=collect_amax,
        )
        fn(
            weight.view(-1),
            g.view(-1),
            exp_avg.view(-1),
            exp_avg_sq.view(-1),
            enc,
            w_packed.view(torch.int64).view(-1),
            w_scale.view(torch.float8_e4m3fn).view(-1),
            wt_packed.view(torch.int64).view(-1) if return_transpose else None,
            wt_scale.view(torch.float8_e4m3fn).view(-1) if return_transpose else None,
            amax_buf,
            n,
            k,
            n_groups_pad,
            k_groups_pad,
            w_sf_stride_e,
            wt_sf_stride_e,
            float(beta1),
            float(1.0 - beta1),
            float(beta2),
            float(1.0 - beta2),
            float(step_size),
            float(bc2_inv),
            float(wd_factor),
            float(eps),
            float(grad_scale),
            (n + 63) // 64,
            (k + 63) // 64,
            e,
            custream,
        )

    if is_2d:
        w_packed = w_packed.squeeze(0)
        w_scale = w_scale.squeeze(0)
        if return_transpose:
            wt_packed = wt_packed.squeeze(0)
            wt_scale = wt_scale.squeeze(0)

    res = TupleDict(packed_tensor=w_packed, scale_tensor=w_scale, encode_scale=enc, decode_scale=dec)
    if return_transpose:
        res["transposed_packed_tensor"] = wt_packed
        res["transposed_scale_tensor"] = wt_scale
    if collect_amax:
        res["next_amax"] = amax_buf
    return res


def swiglu_nvfp4_quant(
    gate_up,
    encode_scale=None,
    *,
    clamp_limit: float | None = None,
    rht: bool = False,
    rht_row: bool | None = None,
    rht_col: bool | None = None,
    rht_sign_mask: int = 0xB4D2,
    return_colwise: bool = False,
    swizzle_scales: bool = True,
    stream=None,
):
    """Fused SwiGLU forward ``[M, 2I] -> [M, I]`` directly into rowwise (+ optional colwise) NVFP4."""
    import torch
    from ._nvfp4_training_kernels import compile_swiglu_nvfp4

    if not isinstance(gate_up, torch.Tensor) or gate_up.device.type != "cuda" or gate_up.ndim != 2:
        raise ValueError("swiglu_nvfp4_quant requires a 2D [M, 2I] CUDA torch.Tensor")
    x = gate_up if gate_up.is_contiguous() else gate_up.contiguous()
    m, two_i = x.shape
    if m <= 0 or two_i <= 0 or two_i % 32 != 0:
        raise ValueError(f"swiglu_nvfp4_quant requires M > 0 and 2I divisible by 32; got {tuple(x.shape)}")
    inner = two_i // 2

    device = x.device
    enc = (
        torch.ones((1,), dtype=torch.float32, device=device)
        if encode_scale is None
        else encode_scale.to(device=device, dtype=torch.float32).reshape(1).contiguous()
    )
    dec = enc.reciprocal()

    i_groups = inner // 16
    m_pad = _round_up(m, 128) if swizzle_scales else m
    i_groups_pad = _round_up(i_groups, 4) if swizzle_scales else i_groups
    row_packed = _allocate_packed((m, inner // 2), device=device)
    if swizzle_scales:
        alloc_sf = torch.empty if (m_pad == m and i_groups_pad == i_groups) else torch.zeros
        row_scale = alloc_sf((m_pad, i_groups_pad), device=device, dtype=torch.float8_e4m3fn)
    else:
        row_scale = torch.empty((m, i_groups), device=device, dtype=torch.float8_e4m3fn)

    m_groups = (m + 15) // 16
    i_pad = _round_up(inner, 128) if swizzle_scales else inner
    m_groups_pad = _round_up(m_groups, 4) if swizzle_scales else m_groups
    col_packed = None
    col_scale = None
    if return_colwise:
        col_packed = _allocate_packed((inner, m_groups * 8), device=device)
        if swizzle_scales:
            alloc_csf = torch.empty if (i_pad == inner and m_groups_pad == m_groups) else torch.zeros
            col_scale = alloc_csf((i_pad, m_groups_pad), device=device, dtype=torch.float8_e4m3fn)
        else:
            col_scale = torch.empty((inner, m_groups), device=device, dtype=torch.float8_e4m3fn)

    use_rht_row = rht if rht_row is None else bool(rht_row)
    use_rht_col = rht if rht_col is None else bool(rht_col)
    custream = _as_custream(stream, device)
    with torch.cuda.device(device):
        fn = compile_swiglu_nvfp4(
            torch_dtype=x.dtype,
            clamp_limit=clamp_limit,
            rht_row=use_rht_row,
            rht_col=use_rht_col,
            rht_sign_mask=rht_sign_mask,
            return_colwise=return_colwise,
            swizzle_scales=swizzle_scales,
        )
        fn(
            x.view(-1),
            enc,
            row_packed.view(torch.int64).view(-1),
            row_scale.view(-1),
            col_packed.view(torch.int64).view(-1) if return_colwise else None,
            col_scale.view(-1) if return_colwise else None,
            m,
            inner,
            m_groups_pad,
            i_groups_pad,
            m_groups,
            (inner + 127) // 128,
            custream,
        )
    out = TupleDict(packed_tensor=row_packed, scale_tensor=row_scale, encode_scale=enc, decode_scale=dec)
    if return_colwise:
        out["colwise_packed_tensor"] = col_packed
        out["colwise_scale_tensor"] = col_scale
    return out


def swiglu_bwd_nvfp4_quant(
    gate_up,
    grad_act,
    encode_scale=None,
    *,
    clamp_limit: float | None = None,
    stochastic_rounding: bool = False,
    rht: bool = False,
    rht_row: bool | None = None,
    rht_col: bool | None = None,
    rht_sign_mask: int = 0xB4D2,
    return_colwise: bool = True,
    rng_seed: int = 0,
    rng_offset: int = 0,
    swizzle_scales: bool = True,
    stream=None,
):
    """Fused SwiGLU backward ``([M, 2I], [M, I]) -> dGU [M, 2I]`` directly into rowwise (+ colwise) NVFP4 with SR & RHT."""
    import torch
    from ._nvfp4_training_kernels import compile_swiglu_bwd_nvfp4

    if not isinstance(gate_up, torch.Tensor) or gate_up.device.type != "cuda" or gate_up.ndim != 2:
        raise ValueError("swiglu_bwd_nvfp4_quant requires a 2D [M, 2I] CUDA gate_up tensor")
    x = gate_up if gate_up.is_contiguous() else gate_up.contiguous()
    m, two_i = x.shape
    if m <= 0 or two_i <= 0 or two_i % 32 != 0:
        raise ValueError(f"swiglu_bwd_nvfp4_quant requires M > 0 and 2I divisible by 32; got {tuple(x.shape)}")
    inner = two_i // 2
    if not isinstance(grad_act, torch.Tensor) or grad_act.device != x.device or grad_act.shape != (m, inner):
        raise ValueError(f"grad_act must have shape ({m}, {inner}) on {x.device}")
    da = grad_act if (grad_act.is_contiguous() and grad_act.dtype == x.dtype) else grad_act.to(dtype=x.dtype).contiguous()

    device = x.device
    enc = (
        torch.ones((1,), dtype=torch.float32, device=device)
        if encode_scale is None
        else encode_scale.to(device=device, dtype=torch.float32).reshape(1).contiguous()
    )
    dec = enc.reciprocal()

    dgu_groups = two_i // 16
    m_pad = _round_up(m, 128) if swizzle_scales else m
    dgu_groups_pad = _round_up(dgu_groups, 4) if swizzle_scales else dgu_groups
    row_packed = _allocate_packed((m, two_i // 2), device=device)
    if swizzle_scales:
        alloc_sf = torch.empty if (m_pad == m and dgu_groups_pad == dgu_groups) else torch.zeros
        row_scale = alloc_sf((m_pad, dgu_groups_pad), device=device, dtype=torch.float8_e4m3fn)
    else:
        row_scale = torch.empty((m, dgu_groups), device=device, dtype=torch.float8_e4m3fn)

    m_groups = (m + 15) // 16
    two_i_pad = _round_up(two_i, 128) if swizzle_scales else two_i
    m_groups_pad = _round_up(m_groups, 4) if swizzle_scales else m_groups
    col_packed = None
    col_scale = None
    if return_colwise:
        col_packed = _allocate_packed((two_i, m_groups * 8), device=device)
        if swizzle_scales:
            alloc_csf = torch.empty if (two_i_pad == two_i and m_groups_pad == m_groups) else torch.zeros
            col_scale = alloc_csf((two_i_pad, m_groups_pad), device=device, dtype=torch.float8_e4m3fn)
        else:
            col_scale = torch.empty((two_i, m_groups), device=device, dtype=torch.float8_e4m3fn)

    use_rht_row = rht if rht_row is None else bool(rht_row)
    use_rht_col = rht if rht_col is None else bool(rht_col)
    custream = _as_custream(stream, device)
    with torch.cuda.device(device):
        fn = compile_swiglu_bwd_nvfp4(
            torch_dtype=x.dtype,
            clamp_limit=clamp_limit,
            stochastic_rounding=stochastic_rounding,
            rht_row=use_rht_row,
            rht_col=use_rht_col,
            rht_sign_mask=rht_sign_mask,
            return_colwise=return_colwise,
            swizzle_scales=swizzle_scales,
        )
        fn(
            x.view(-1),
            da.view(-1),
            enc,
            row_packed.view(torch.int64).view(-1),
            row_scale.view(-1),
            col_packed.view(torch.int64).view(-1) if return_colwise else None,
            col_scale.view(-1) if return_colwise else None,
            m,
            inner,
            m_groups_pad,
            dgu_groups_pad,
            int(rng_seed) & 0xFFFFFFFF,
            int(rng_offset) & 0xFFFFFFFF,
            m_groups,
            (inner + 127) // 128,
            custream,
        )
    out = TupleDict(packed_tensor=row_packed, scale_tensor=row_scale, encode_scale=enc, decode_scale=dec)
    if return_colwise:
        out["colwise_packed_tensor"] = col_packed
        out["colwise_scale_tensor"] = col_scale
    return out


__all__ = [
    "Nvfp4BlockScaleDequantizer",
    "Nvfp4BlockScaleQuantizer",
    "nvfp4_block_scale_dequantize",
    "nvfp4_block_scale_quantize",
    "nvfp4_quantize",
    "nvfp4_quantize_weight_2d",
    "rmsnorm_rht_nvfp4_quant",
    "nvfp4_adamw_step",
    "swiglu_nvfp4_quant",
    "swiglu_bwd_nvfp4_quant",
]
