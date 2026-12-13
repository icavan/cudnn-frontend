# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CuTeDSL kernels for Blackwell NVFP4 training quantization:
- General rowwise & dual (rowwise + colwise transposed) quantizer with hardware SR & 16-pt RHT
- 2D 16x16 block-scaled weight quantizer with bitwise-consistent W / W^T dual output
- Fused RMSNorm + 16-pt RHT + NVFP4 quantizer (zero BF16 round-trip)
"""

from __future__ import annotations

import cutlass
from cuda.bindings import driver as cuda
from cutlass import cute
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
from cutlass.cutlass_dsl import Float32, Int32, Int64, Uint8, Uint32

from ._nvfp4_training_primitives import (
    DEFAULT_RHT_SIGN_MASK,
    pack_e2m1_16_rn,
    pack_e2m1_16_sr,
    philox4x32_7,
    rht16_inplace,
    scale_index_f8_128x4,
)

BLOCK_SIZE = 16


def _flat_fake(dtype, length, align=16):
    return make_fake_compact_tensor(dtype, (length,), stride_order=(0,), assumed_align=align)


def _cutlass_in_dtype(torch_dtype):
    import torch

    if torch_dtype == torch.bfloat16:
        return cutlass.BFloat16
    if torch_dtype == torch.float16:
        return cutlass.Float16
    if torch_dtype == torch.float32:
        return cutlass.Float32
    raise ValueError(f"Unsupported input dtype for NVFP4 quantization: {torch_dtype}")


@cute.jit
def _compute_scale_and_inv(amax: Float32, encode: Float32):
    """Compute E4M3 block scale and matching FP32 reciprocal for NVFP4 (max=6.0)."""
    scaled = (amax * encode) * cute.arch.rcp_approx(Float32(6.0))
    scale_e4m3 = cute.math.min(scaled, Float32(448.0)).to(cutlass.Float8E4M3FN)
    widened = scale_e4m3.to(Float32)
    inv = Float32(0.0)
    if widened > Float32(0.0):
        inv = cute.math.min(encode * cute.arch.rcp_approx(widened), Float32(3.402823466e38))
    return scale_e4m3, inv


class _Nvfp4RowwiseQuantKernel:
    """High-bandwidth 1D rowwise NVFP4 quantizer with optional RHT16, hardware SR, and F8_128x4 swizzle."""

    def __init__(
        self,
        *,
        in_dtype,
        stochastic_rounding: bool,
        rht: bool,
        rht_sign_mask: int,
        swizzle_scales: bool,
    ):
        self.in_dtype = in_dtype
        self.sr = stochastic_rounding
        self.rht = rht
        self.rht_sign_mask = rht_sign_mask
        self.swizzle_scales = swizzle_scales

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        encode_scale: cute.Tensor,
        packed: cute.Tensor,
        scales: cute.Tensor,
        m_rows: Int32,
        k_groups: Int32,
        k_groups_pad: Int32,
        rng_seed: Uint32,
        rng_offset: Uint32,
    ):
        gid = Int64(cute.arch.block_idx()[0]) * Int64(256) + Int64(cute.arch.thread_idx()[0])
        total = Int64(m_rows) * Int64(k_groups)
        step = Int64(cute.arch.grid_dim()[0]) * Int64(256)
        encode = encode_scale[0]
        k_g64 = Int64(k_groups)
        k_gp64 = Int64(k_groups_pad)

        while gid < total:
            row = gid // k_g64
            grp = gid - row * k_g64
            src_off = gid * Int64(16)
            src_ptr = (x.iterator + src_off).align(16)
            raw = cute.make_rmem_tensor((16,), self.in_dtype)
            cute.autovec_copy(cute.make_tensor(src_ptr, cute.make_layout(16)), raw)
            vals = cute.make_rmem_tensor((16,), Float32)
            vals.store(raw.load().to(Float32))

            if cutlass.const_expr(self.rht):
                rht16_inplace(vals, self.rht_sign_mask)

            amax = cute.math.abs(vals.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0)
            scale_e4m3, inv = _compute_scale_and_inv(amax, encode)

            if cutlass.const_expr(self.sr):
                c0 = (gid & Int64(0xFFFFFFFF)).to(Uint32)
                c1 = (gid >> Int64(32)).to(Uint32)
                r0, r1, r2, r3 = philox4x32_7(c0, c1, rng_offset, Uint32(0), rng_seed, 0xA5A55A5A)
                word = pack_e2m1_16_sr(vals, inv, r0, r1, r2, r3)
            else:
                word = pack_e2m1_16_rn(vals, inv)

            packed[gid] = word
            if cutlass.const_expr(self.swizzle_scales):
                s_idx = scale_index_f8_128x4(row, grp, k_gp64)
            else:
                s_idx = gid
            scales[s_idx] = scale_e4m3
            gid += step

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        encode_scale: cute.Tensor,
        packed: cute.Tensor,
        scales: cute.Tensor,
        m_rows: Int32,
        k_groups: Int32,
        k_groups_pad: Int32,
        rng_seed: Uint32,
        rng_offset: Uint32,
        grid_x: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(x, encode_scale, packed, scales, m_rows, k_groups, k_groups_pad, rng_seed, rng_offset).launch(
            grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream
        )


class _Nvfp4DualQuantKernel:
    """Single-pass 64x64 SMEM-tiled dual (rowwise + colwise transposed) NVFP4 quantizer with coalesced 32B stores."""

    def __init__(
        self,
        *,
        in_dtype,
        stochastic_rounding: bool,
        rht_row: bool,
        rht_col: bool,
        rht_sign_mask: int,
        swizzle_scales: bool,
    ):
        self.in_dtype = in_dtype
        self.sr = stochastic_rounding
        self.rht_row = rht_row
        self.rht_col = rht_col
        self.rht_sign_mask = rht_sign_mask
        self.swizzle_scales = swizzle_scales

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        encode_scale: cute.Tensor,
        row_packed: cute.Tensor,
        row_scales: cute.Tensor,
        col_packed: cute.Tensor,
        col_scales: cute.Tensor,
        m_rows: Int32,
        k_cols: Int32,
        m_groups_pad: Int32,
        k_groups_pad: Int32,
        rng_seed: Uint32,
        rng_offset: Uint32,
    ):
        # 256 threads/CTA process one [64 rows x 64 cols] macro-tile = 4x4 blocks of 16x16.
        # Adjacent 4 threads share a row/col and write 4 contiguous Int64 words (32B = 1 full L2 sector).
        tid = cute.arch.thread_idx()[0]
        rb = cute.arch.block_idx()[0]  # 0 .. ceil(M/64)-1
        cb = cute.arch.block_idx()[1]  # 0 .. ceil(K/64)-1
        # Pad row stride by +8 elements (72) for 16-byte alignment and zero SMEM bank conflicts on transpose read.
        sm = cutlass.memory.SmemAllocator().allocate_tensor(self.in_dtype, cute.make_layout(64 * 72), byte_alignment=16)

        encode = encode_scale[0]
        local_r = tid // 4  # 0..63
        local_g = tid % 4  # 0..3
        row = Int64(rb) * Int64(64) + Int64(local_r)
        grp_k = Int64(cb) * Int64(4) + Int64(local_g)
        k_groups = Int64(k_cols) >> Int64(4)
        m_groups = (Int64(m_rows) + Int64(15)) >> Int64(4)

        raw = cute.make_rmem_tensor((16,), self.in_dtype)
        in_row_bounds = row < Int64(m_rows) and grp_k < k_groups
        if in_row_bounds:
            src_off = row * Int64(k_cols) + grp_k * Int64(16)
            cute.autovec_copy(cute.make_tensor((x.iterator + src_off).align(16), cute.make_layout(16)), raw)
        else:
            raw.fill(0)

        # Stage raw (pre-row-RHT) input values into SMEM using vectorized copy.
        sm_base = local_r * 72 + local_g * 16
        cute.autovec_copy(raw, cute.make_tensor((sm.iterator + sm_base).align(16), cute.make_layout(16)))

        # 1) Emit rowwise NVFP4 block.
        if in_row_bounds:
            vals = cute.make_rmem_tensor((16,), Float32)
            vals.store(raw.load().to(Float32))
            if cutlass.const_expr(self.rht_row):
                rht16_inplace(vals, self.rht_sign_mask)
            amax_r = cute.math.abs(vals.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0)
            scale_r, inv_r = _compute_scale_and_inv(amax_r, encode)
            if cutlass.const_expr(self.sr):
                gid_r = row * k_groups + grp_k
                r0, r1, r2, r3 = philox4x32_7(
                    (gid_r & Int64(0xFFFFFFFF)).to(Uint32),
                    (gid_r >> Int64(32)).to(Uint32),
                    rng_offset,
                    Uint32(0),
                    rng_seed,
                    0x13579BDF,
                )
                word_r = pack_e2m1_16_sr(vals, inv_r, r0, r1, r2, r3)
            else:
                word_r = pack_e2m1_16_rn(vals, inv_r)
            out_r_idx = row * k_groups + grp_k
            row_packed[out_r_idx] = word_r
            if cutlass.const_expr(self.swizzle_scales):
                sr_idx = scale_index_f8_128x4(row, grp_k, Int64(k_groups_pad))
            else:
                sr_idx = out_r_idx
            row_scales[sr_idx] = scale_r

        cute.arch.sync_threads()

        # 2) Emit colwise (transposed [K, ceil(M/16)*16]) NVFP4 block with 32B-coalesced writes.
        local_c = tid // 4  # 0..63
        local_rg = tid % 4  # 0..3
        col = Int64(cb) * Int64(64) + Int64(local_c)
        grp_m = Int64(rb) * Int64(4) + Int64(local_rg)
        if col < Int64(k_cols) and grp_m < m_groups:
            cvals = cute.make_rmem_tensor((16,), Float32)
            r0_sm = local_rg * 16
            for j in cutlass.range_constexpr(16):
                cvals[j] = sm[(r0_sm + j) * 72 + local_c].to(Float32)
            if cutlass.const_expr(self.rht_col):
                rht16_inplace(cvals, self.rht_sign_mask)
            amax_c = cute.math.abs(cvals.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0)
            scale_c, inv_c = _compute_scale_and_inv(amax_c, encode)
            if cutlass.const_expr(self.sr):
                gid_c = col * m_groups + grp_m
                r0, r1, r2, r3 = philox4x32_7(
                    (gid_c & Int64(0xFFFFFFFF)).to(Uint32),
                    (gid_c >> Int64(32)).to(Uint32),
                    rng_offset,
                    Uint32(1),
                    rng_seed,
                    0x2468ACE0,
                )
                word_c = pack_e2m1_16_sr(cvals, inv_c, r0, r1, r2, r3)
            else:
                word_c = pack_e2m1_16_rn(cvals, inv_c)
            out_c_idx = col * m_groups + grp_m
            col_packed[out_c_idx] = word_c
            if cutlass.const_expr(self.swizzle_scales):
                sc_idx = scale_index_f8_128x4(col, grp_m, Int64(m_groups_pad))
            else:
                sc_idx = out_c_idx
            col_scales[sc_idx] = scale_c

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        encode_scale: cute.Tensor,
        row_packed: cute.Tensor,
        row_scales: cute.Tensor,
        col_packed: cute.Tensor,
        col_scales: cute.Tensor,
        m_rows: Int32,
        k_cols: Int32,
        m_groups_pad: Int32,
        k_groups_pad: Int32,
        rng_seed: Uint32,
        rng_offset: Uint32,
        grid_x: Int32,
        grid_y: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(x, encode_scale, row_packed, row_scales, col_packed, col_scales, m_rows, k_cols, m_groups_pad, k_groups_pad, rng_seed, rng_offset).launch(
            grid=(grid_x, grid_y, 1), block=(256, 1, 1), stream=stream
        )


class _Nvfp4Weight2DQuantKernel:
    """Single-pass 64x64 SMEM-tiled 2D 16x16 weight quantizer with coalesced 32B stores for W and W^T."""

    def __init__(self, *, in_dtype, return_transpose: bool, swizzle_scales: bool):
        self.in_dtype = in_dtype
        self.return_transpose = return_transpose
        self.swizzle_scales = swizzle_scales

    @cute.kernel
    def kernel(
        self,
        w: cute.Tensor,
        encode_scale: cute.Tensor,
        w_packed: cute.Tensor,
        w_scales: cute.Tensor,
        wt_packed,
        wt_scales,
        n_rows: Int32,
        k_cols: Int32,
        n_groups_pad: Int32,
        k_groups_pad: Int32,
        w_sf_stride_e: Int64,
        wt_sf_stride_e: Int64,
    ):
        # 256 threads/CTA process one [64 rows x 64 cols] macro-tile (= 4x4 blocks of 16x16) for expert e.
        tid = cute.arch.thread_idx()[0]
        nb = cute.arch.block_idx()[0]  # 0 .. ceil(N/64)-1
        kb = cute.arch.block_idx()[1]  # 0 .. ceil(K/64)-1
        ex = Int64(cute.arch.block_idx()[2])  # 0 .. E - 1

        alloc = cutlass.memory.SmemAllocator()
        sm = alloc.allocate_tensor(self.in_dtype, cute.make_layout(64 * 72), byte_alignment=16) if cutlass.const_expr(self.return_transpose) else None
        sm_amax = alloc.allocate_tensor(Float32, cute.make_layout(16 * 16), byte_alignment=16)

        encode = encode_scale[0]
        local_r = tid // 4  # 0..63
        local_g = tid % 4  # 0..3
        row = Int64(nb) * Int64(64) + Int64(local_r)
        grp_k = Int64(kb) * Int64(4) + Int64(local_g)
        k_groups = Int64(k_cols) >> Int64(4)
        n_groups = Int64(n_rows) >> Int64(4)

        raw = cute.make_rmem_tensor((16,), self.in_dtype)
        vals = cute.make_rmem_tensor((16,), Float32)
        row_amax = Float32(0.0)
        in_bounds = row < Int64(n_rows) and grp_k < k_groups
        if in_bounds:
            src_off = (ex * Int64(n_rows) + row) * Int64(k_cols) + grp_k * Int64(16)
            cute.autovec_copy(cute.make_tensor((w.iterator + src_off).align(16), cute.make_layout(16)), raw)
            vals.store(raw.load().to(Float32))
            row_amax = cute.math.abs(vals.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0)
        else:
            raw.fill(0)

        blk_r = local_r // 16  # 0..3
        r_in_blk = local_r % 16  # 0..15
        blk_id = blk_r * 4 + local_g  # 0..15
        sm_amax[blk_id * 16 + r_in_blk] = row_amax
        if cutlass.const_expr(self.return_transpose):
            sm_base = local_r * 72 + local_g * 16
            cute.autovec_copy(raw, cute.make_tensor((sm.iterator + sm_base).align(16), cute.make_layout(16)))
        cute.arch.sync_threads()

        # Reduce 16 row amaxes -> ONE shared 2D (16x16) block amax & E4M3 scale!
        block_amax = sm_amax[blk_id * 16]
        for r_idx in cutlass.range_constexpr(1, 16):
            block_amax = cute.math.max(block_amax, sm_amax[blk_id * 16 + r_idx])
        scale_2d, inv_2d = _compute_scale_and_inv(block_amax, encode)

        # Store forward W [E, N, K/2] & W_scale (32B-coalesced).
        if in_bounds:
            word_w = pack_e2m1_16_rn(vals, inv_2d)
            out_w_idx = (ex * Int64(n_rows) + row) * k_groups + grp_k
            w_packed[out_w_idx] = word_w
            if cutlass.const_expr(self.swizzle_scales):
                sw_idx = ex * w_sf_stride_e + scale_index_f8_128x4(row, grp_k, Int64(k_groups_pad))
            else:
                sw_idx = out_w_idx
            w_scales[sw_idx] = scale_2d

        # Store transpose-consistent backward W^T [E, K, N/2] & WT_scale using IDENTICAL 2D scale (32B-coalesced!).
        if cutlass.const_expr(self.return_transpose):
            local_c = tid // 4  # 0..63
            local_rg = tid % 4  # 0..3
            col = Int64(kb) * Int64(64) + Int64(local_c)
            grp_n = Int64(nb) * Int64(4) + Int64(local_rg)
            if col < Int64(k_cols) and grp_n < n_groups:
                t_blk_id = local_rg * 4 + (local_c // 16)
                col_amax = sm_amax[t_blk_id * 16]
                for r_idx in cutlass.range_constexpr(1, 16):
                    col_amax = cute.math.max(col_amax, sm_amax[t_blk_id * 16 + r_idx])
                scale_t, inv_t = _compute_scale_and_inv(col_amax, encode)
                cvals = cute.make_rmem_tensor((16,), Float32)
                r0_sm = local_rg * 16
                for j in cutlass.range_constexpr(16):
                    cvals[j] = sm[(r0_sm + j) * 72 + local_c].to(Float32)
                word_wt = pack_e2m1_16_rn(cvals, inv_t)
                out_wt_idx = (ex * Int64(k_cols) + col) * n_groups + grp_n
                wt_packed[out_wt_idx] = word_wt
                if cutlass.const_expr(self.swizzle_scales):
                    swt_idx = ex * wt_sf_stride_e + scale_index_f8_128x4(col, grp_n, Int64(n_groups_pad))
                else:
                    swt_idx = out_wt_idx
                wt_scales[swt_idx] = scale_t

    @cute.jit
    def __call__(
        self,
        w: cute.Tensor,
        encode_scale: cute.Tensor,
        w_packed: cute.Tensor,
        w_scales: cute.Tensor,
        wt_packed,
        wt_scales,
        n_rows: Int32,
        k_cols: Int32,
        n_groups_pad: Int32,
        k_groups_pad: Int32,
        w_sf_stride_e: Int64,
        wt_sf_stride_e: Int64,
        grid_x: Int32,
        grid_y: Int32,
        grid_z: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            w,
            encode_scale,
            w_packed,
            w_scales,
            wt_packed,
            wt_scales,
            n_rows,
            k_cols,
            n_groups_pad,
            k_groups_pad,
            w_sf_stride_e,
            wt_sf_stride_e,
        ).launch(grid=(grid_x, grid_y, grid_z), block=(256, 1, 1), stream=stream)


class _RmsNormRhtNvfp4QuantKernel:
    """Single-read fused RMSNorm + optional 16-pt RHT + NVFP4 quantize (zero BF16 round-trip, SMEM row cache)."""

    THREADS = 256
    WARPS = 8
    SMEM_CAP = 8192

    def __init__(
        self,
        *,
        in_dtype,
        rht: bool,
        rht_sign_mask: int,
        stochastic_rounding: bool,
        swizzle_scales: bool,
    ):
        self.in_dtype = in_dtype
        self.rht = rht
        self.rht_sign_mask = rht_sign_mask
        self.sr = stochastic_rounding
        self.swizzle_scales = swizzle_scales

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        encode_scale: cute.Tensor,
        packed: cute.Tensor,
        scales: cute.Tensor,
        m_rows: Int32,
        k_cols: Int32,
        k_groups_pad: Int32,
        eps: Float32,
        rng_seed: Uint32,
        rng_offset: Uint32,
    ):
        tid = cute.arch.thread_idx()[0]
        lane = tid & 31
        warp = tid >> 5
        row = Int64(cute.arch.block_idx()[0])
        k_groups = Int64(k_cols) >> Int64(4)
        k_gp64 = Int64(k_groups_pad)
        encode = encode_scale[0]
        inv_k = Float32(1.0) / k_cols.to(Float32)
        cache_in_smem = k_cols <= Int32(self.SMEM_CAP)

        alloc = cutlass.memory.SmemAllocator()
        sm_sum = alloc.allocate_tensor(Float32, cute.make_layout(self.WARPS), byte_alignment=16)
        sm_x = alloc.allocate_tensor(self.in_dtype, cute.make_layout(self.SMEM_CAP), byte_alignment=16)

        while row < Int64(m_rows):
            # Pass 1: Compute sum(x^2) across row; cache row in SMEM when K <= 8192 for single HBM read.
            sq = Float32(0.0)
            g = Int64(tid)
            while g < k_groups:
                src_off = row * Int64(k_cols) + g * Int64(16)
                raw = cute.make_rmem_tensor((16,), self.in_dtype)
                cute.autovec_copy(cute.make_tensor((x.iterator + src_off).align(16), cute.make_layout(16)), raw)
                if cache_in_smem:
                    cute.autovec_copy(raw, cute.make_tensor((sm_x.iterator + g * Int64(16)).align(16), cute.make_layout(16)))
                vals = cute.make_rmem_tensor((16,), Float32)
                vals.store(raw.load().to(Float32))
                for j in cutlass.range_constexpr(16):
                    sq = sq + vals[j] * vals[j]
                g += Int64(self.THREADS)

            sq = cute.arch.warp_reduction_sum(sq)
            if lane == 0:
                sm_sum[warp] = sq
            cute.arch.sync_threads()
            total_sq = Float32(0.0)
            if warp == 0:
                v = sm_sum[lane] if lane < self.WARPS else Float32(0.0)
                total_sq = cute.arch.warp_reduction_sum(v)
                if lane == 0:
                    sm_sum[0] = cute.math.rsqrt(total_sq * inv_k + eps)
            cute.arch.sync_threads()
            rstd = sm_sum[0]

            # Pass 2: RMSNorm * weight -> optional RHT16 -> NVFP4 pack (SR or RNE).
            g = Int64(tid)
            while g < k_groups:
                raw_x = cute.make_rmem_tensor((16,), self.in_dtype)
                raw_w = cute.make_rmem_tensor((16,), self.in_dtype)
                if cache_in_smem:
                    cute.autovec_copy(cute.make_tensor((sm_x.iterator + g * Int64(16)).align(16), cute.make_layout(16)), raw_x)
                else:
                    src_off = row * Int64(k_cols) + g * Int64(16)
                    cute.autovec_copy(cute.make_tensor((x.iterator + src_off).align(16), cute.make_layout(16)), raw_x)
                cute.autovec_copy(cute.make_tensor((weight.iterator + g * Int64(16)).align(16), cute.make_layout(16)), raw_w)
                vals = cute.make_rmem_tensor((16,), Float32)
                vals.store((raw_x.load().to(Float32) * rstd) * raw_w.load().to(Float32))

                if cutlass.const_expr(self.rht):
                    rht16_inplace(vals, self.rht_sign_mask)

                amax = cute.math.abs(vals.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0)
                scale_e4m3, inv = _compute_scale_and_inv(amax, encode)
                gid = row * k_groups + g
                if cutlass.const_expr(self.sr):
                    r0, r1, r2, r3 = philox4x32_7(
                        (gid & Int64(0xFFFFFFFF)).to(Uint32),
                        (gid >> Int64(32)).to(Uint32),
                        rng_offset,
                        Uint32(2),
                        rng_seed,
                        0x5A5AA5A5,
                    )
                    word = pack_e2m1_16_sr(vals, inv, r0, r1, r2, r3)
                else:
                    word = pack_e2m1_16_rn(vals, inv)
                packed[gid] = word
                if cutlass.const_expr(self.swizzle_scales):
                    s_idx = scale_index_f8_128x4(row, g, k_gp64)
                else:
                    s_idx = gid
                scales[s_idx] = scale_e4m3
                g += Int64(self.THREADS)
            row += Int64(cute.arch.grid_dim()[0])

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        encode_scale: cute.Tensor,
        packed: cute.Tensor,
        scales: cute.Tensor,
        m_rows: Int32,
        k_cols: Int32,
        k_groups_pad: Int32,
        eps: Float32,
        rng_seed: Uint32,
        rng_offset: Uint32,
        grid_x: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(x, weight, encode_scale, packed, scales, m_rows, k_cols, k_groups_pad, eps, rng_seed, rng_offset).launch(
            grid=(grid_x, 1, 1), block=(self.THREADS, 1, 1), stream=stream
        )


@cute.jit
def _warp_max_f32(val: Float32) -> Float32:
    for step in cutlass.range_constexpr(5):
        other = cute.arch.shuffle_sync_bfly(val, offset=16 >> step, mask=-1, mask_and_clamp=31)
        val = cute.math.max(val, other)
    return val


class _FastAmaxScaleKernel:
    """Two-stage vectorized amax -> [encode_scale, decode_scale] replacing 5 PyTorch ops."""

    THREADS = 256
    WARPS = 8

    def __init__(self, *, in_dtype):
        self.in_dtype = in_dtype

    @cute.kernel
    def part_kernel(self, x: cute.Tensor, partials: cute.Tensor, n_groups: Int64):
        tid = cute.arch.thread_idx()[0]
        bid = cute.arch.block_idx()[0]
        lane = tid & 31
        warp = tid >> 5
        sm = cutlass.memory.SmemAllocator().allocate_tensor(Float32, cute.make_layout(self.WARPS), byte_alignment=16)

        best = Float32(0.0)
        g = Int64(bid) * Int64(self.THREADS) + Int64(tid)
        step = Int64(cute.arch.grid_dim()[0]) * Int64(self.THREADS)
        while g < n_groups:
            raw = cute.make_rmem_tensor((16,), self.in_dtype)
            cute.autovec_copy(cute.make_tensor((x.iterator + g * Int64(16)).align(16), cute.make_layout(16)), raw)
            vals = cute.make_rmem_tensor((16,), Float32)
            vals.store(raw.load().to(Float32))
            v_max = cute.math.abs(vals.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0)
            best = cute.math.max(best, v_max)
            g += step

        best = _warp_max_f32(best)
        if lane == 0:
            sm[warp] = best
        cute.arch.sync_threads()
        if warp == 0:
            v = sm[lane] if lane < self.WARPS else Float32(0.0)
            v = _warp_max_f32(v)
            if lane == 0:
                partials[bid] = v

    @cute.kernel
    def final_kernel(self, partials: cute.Tensor, scales_out: cute.Tensor, n_parts: Int32):
        tid = cute.arch.thread_idx()[0]
        lane = tid & 31
        warp = tid >> 5
        sm = cutlass.memory.SmemAllocator().allocate_tensor(Float32, cute.make_layout(self.WARPS), byte_alignment=16)
        best = partials[tid] if tid < n_parts else Float32(0.0)
        best = _warp_max_f32(best)
        if lane == 0:
            sm[warp] = best
        cute.arch.sync_threads()
        if warp == 0:
            v = sm[lane] if lane < self.WARPS else Float32(0.0)
            v = _warp_max_f32(v)
            if lane == 0:
                amax = cute.math.max(v, Float32(1e-12))
                scales_out[0] = Float32(2688.0) / amax
                scales_out[1] = amax / Float32(2688.0)

    @cute.jit
    def __call__(self, x: cute.Tensor, partials: cute.Tensor, scales_out: cute.Tensor, n_groups: Int64, grid_x: Int32, stream: cuda.CUstream):
        self.part_kernel(x, partials, n_groups).launch(grid=(grid_x, 1, 1), block=(self.THREADS, 1, 1), stream=stream)
        self.final_kernel(partials, scales_out, grid_x).launch(grid=(1, 1, 1), block=(self.THREADS, 1, 1), stream=stream)


_COMPILE_CACHE = {}


def compile_amax_scale(*, torch_dtype):
    key = ("amax_scale", torch_dtype)
    fn = _COMPILE_CACHE.get(key)
    if fn is None:
        in_dt = _cutlass_in_dtype(torch_dtype)
        kern = _FastAmaxScaleKernel(in_dtype=in_dt)
        fn = cute.compile(
            kern,
            _flat_fake(in_dt, cute.sym_int64(), align=16),
            _flat_fake(Float32, 256, align=16),
            _flat_fake(Float32, 2, align=8),
            Int64(0),
            Int32(1),
            make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )
        _COMPILE_CACHE[key] = fn
    return fn


def compile_rowwise_quant(*, torch_dtype, stochastic_rounding: bool, rht: bool, rht_sign_mask: int, swizzle_scales: bool):
    key = ("rowwise", torch_dtype, stochastic_rounding, rht, rht_sign_mask, swizzle_scales)
    fn = _COMPILE_CACHE.get(key)
    if fn is None:
        in_dt = _cutlass_in_dtype(torch_dtype)
        kern = _Nvfp4RowwiseQuantKernel(
            in_dtype=in_dt,
            stochastic_rounding=stochastic_rounding,
            rht=rht,
            rht_sign_mask=rht_sign_mask,
            swizzle_scales=swizzle_scales,
        )
        fn = cute.compile(
            kern,
            _flat_fake(in_dt, cute.sym_int64(), align=16),
            _flat_fake(Float32, 1, align=4),
            _flat_fake(Int64, cute.sym_int64(), align=16),
            _flat_fake(cutlass.Float8E4M3FN, cute.sym_int64(), align=16),
            Int32(0),
            Int32(0),
            Int32(0),
            Uint32(0),
            Uint32(0),
            Int32(1),
            make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )
        _COMPILE_CACHE[key] = fn
    return fn


def compile_dual_quant(*, torch_dtype, stochastic_rounding: bool, rht_row: bool, rht_col: bool, rht_sign_mask: int, swizzle_scales: bool):
    key = ("dual", torch_dtype, stochastic_rounding, rht_row, rht_col, rht_sign_mask, swizzle_scales)
    fn = _COMPILE_CACHE.get(key)
    if fn is None:
        in_dt = _cutlass_in_dtype(torch_dtype)
        kern = _Nvfp4DualQuantKernel(
            in_dtype=in_dt,
            stochastic_rounding=stochastic_rounding,
            rht_row=rht_row,
            rht_col=rht_col,
            rht_sign_mask=rht_sign_mask,
            swizzle_scales=swizzle_scales,
        )
        fn = cute.compile(
            kern,
            _flat_fake(in_dt, cute.sym_int64(), align=16),
            _flat_fake(Float32, 1, align=4),
            _flat_fake(Int64, cute.sym_int64(), align=16),
            _flat_fake(cutlass.Float8E4M3FN, cute.sym_int64(), align=16),
            _flat_fake(Int64, cute.sym_int64(), align=16),
            _flat_fake(cutlass.Float8E4M3FN, cute.sym_int64(), align=16),
            Int32(0),
            Int32(0),
            Int32(0),
            Int32(0),
            Uint32(0),
            Uint32(0),
            Int32(1),
            Int32(1),
            make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )
        _COMPILE_CACHE[key] = fn
    return fn


def compile_weight_2d_quant(*, torch_dtype, return_transpose: bool, swizzle_scales: bool):
    key = ("weight2d", torch_dtype, return_transpose, swizzle_scales)
    fn = _COMPILE_CACHE.get(key)
    if fn is None:
        in_dt = _cutlass_in_dtype(torch_dtype)
        kern = _Nvfp4Weight2DQuantKernel(
            in_dtype=in_dt,
            return_transpose=return_transpose,
            swizzle_scales=swizzle_scales,
        )
        fn = cute.compile(
            kern,
            _flat_fake(in_dt, cute.sym_int64(), align=16),
            _flat_fake(Float32, 1, align=4),
            _flat_fake(Int64, cute.sym_int64(), align=16),
            _flat_fake(cutlass.Float8E4M3FN, cute.sym_int64(), align=16),
            _flat_fake(Int64, cute.sym_int64(), align=16) if return_transpose else None,
            _flat_fake(cutlass.Float8E4M3FN, cute.sym_int64(), align=16) if return_transpose else None,
            Int32(0),
            Int32(0),
            Int32(0),
            Int32(0),
            Int64(0),
            Int64(0),
            Int32(1),
            Int32(1),
            Int32(1),
            make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )
        _COMPILE_CACHE[key] = fn
    return fn


def compile_rmsnorm_rht_nvfp4(*, torch_dtype, rht: bool, rht_sign_mask: int, stochastic_rounding: bool, swizzle_scales: bool):
    key = ("rmsnorm_rht_nvfp4", torch_dtype, rht, rht_sign_mask, stochastic_rounding, swizzle_scales)
    fn = _COMPILE_CACHE.get(key)
    if fn is None:
        in_dt = _cutlass_in_dtype(torch_dtype)
        kern = _RmsNormRhtNvfp4QuantKernel(
            in_dtype=in_dt,
            rht=rht,
            rht_sign_mask=rht_sign_mask,
            stochastic_rounding=stochastic_rounding,
            swizzle_scales=swizzle_scales,
        )
        fn = cute.compile(
            kern,
            _flat_fake(in_dt, cute.sym_int64(), align=16),
            _flat_fake(in_dt, cute.sym_int64(), align=16),
            _flat_fake(Float32, 1, align=4),
            _flat_fake(Int64, cute.sym_int64(), align=16),
            _flat_fake(cutlass.Float8E4M3FN, cute.sym_int64(), align=16),
            Int32(0),
            Int32(0),
            Int32(0),
            Float32(1e-5),
            Uint32(0),
            Uint32(0),
            Int32(1),
            make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )
        _COMPILE_CACHE[key] = fn
    return fn
