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
    atomic_add_u32_acq_rel_addr,
    atomic_max_u32_addr,
    bf16x2_abs_max_to_f32,
    f16x2_abs_max_to_f32,
    ld_u32_relaxed_gpu_addr,
    max_abs_bf16x2,
    max_abs_f16x2,
    pack_e2m1_16_rn,
    pack_e2m1_16_sr,
    philox4x32_7,
    raw_amax_16,
    redux_max_u32,
    rht16_inplace,
    scale_index_f8_128x4,
    st_global_u32,
    st_global_v4_u32,
    st_u32_relaxed_gpu_addr,
    swiglu_bwd_scalar,
    swiglu_fwd_scalar,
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
        tid = cute.arch.thread_idx()[0]
        gid = Int64(cute.arch.block_idx()[0]) * Int64(256) + Int64(tid)
        total = Int64(m_rows) * Int64(k_groups)
        step = Int64(cute.arch.grid_dim()[0]) * Int64(256)
        encode = encode_scale[0]
        k_g64 = Int64(k_groups)
        k_gp64 = Int64(k_groups_pad)

        step_q = step // k_g64
        step_r = step - step_q * k_g64
        row = gid // k_g64
        grp = gid - row * k_g64

        while gid < total:
            src_off = gid * Int64(16)
            src_ptr = (x.iterator + src_off).align(16)
            raw = cute.make_rmem_tensor((16,), self.in_dtype)
            cute.autovec_copy(cute.make_tensor(src_ptr, cute.make_layout(16)), raw)
            vals = cute.make_rmem_tensor((16,), Float32)
            vals.store(raw.load().to(Float32))

            if cutlass.const_expr(self.rht):
                rht16_inplace(vals, self.rht_sign_mask)
                amax = cute.math.abs(vals.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0)
            else:
                amax = raw_amax_16(raw, self.in_dtype)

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
            row += step_q
            grp += step_r
            if grp >= k_g64:
                grp -= k_g64
                row += Int64(1)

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
    """Single-pass 128x128 XOR-swizzled SMEM dual (rowwise + colwise transposed) NVFP4 quantizer."""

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
        # 256 threads/CTA process one [128 rows x 128 cols] macro-tile (= 8x8 blocks of 16x16).
        # 8 adjacent threads share a row/col -> 256B coalesced loads, 64B coalesced packed stores,
        # XOR-swizzled 32KB SMEM (zero bank conflicts on transpose), and warp-packed 4B scale stores.
        tid = cute.arch.thread_idx()[0]
        rb = Int64(cute.arch.block_idx()[0])  # 0 .. ceil(M/128)-1
        cb = Int64(cute.arch.block_idx()[1])  # 0 .. ceil(K/128)-1
        sm = cutlass.memory.SmemAllocator().allocate_tensor(self.in_dtype, cute.make_layout(128 * 128), byte_alignment=16)

        encode = encode_scale[0]
        local_r_base = tid >> 3  # 0..31
        local_g = tid & 7  # 0..7
        k_groups = Int64(k_cols) >> Int64(4)
        m_groups = (Int64(m_rows) + Int64(15)) >> Int64(4)
        grp_k = cb * Int64(8) + Int64(local_g)

        # 1) Load 128x128 tile into XOR-swizzled SMEM and emit rowwise NVFP4.
        for ri in cutlass.range_constexpr(4):
            local_r = ri * 32 + local_r_base  # 0..127
            r_blk = local_r >> 4  # 0..7
            row = rb * Int64(128) + Int64(local_r)
            in_row_bounds = row < Int64(m_rows) and grp_k < k_groups

            if cutlass.const_expr(self.in_dtype != cutlass.Float32):
                c8_0 = (local_g << 1) ^ r_blk
                c8_1 = ((local_g << 1) | 1) ^ r_blk
                raw_lo = cute.make_rmem_tensor((8,), self.in_dtype)
                raw_hi = cute.make_rmem_tensor((8,), self.in_dtype)
                if in_row_bounds:
                    src_off = row * Int64(k_cols) + grp_k * Int64(16)
                    cute.autovec_copy(cute.make_tensor((x.iterator + src_off).align(16), cute.make_layout(8)), raw_lo)
                    cute.autovec_copy(cute.make_tensor((x.iterator + src_off + Int64(8)).align(16), cute.make_layout(8)), raw_hi)
                else:
                    raw_lo.fill(0)
                    raw_hi.fill(0)
                cute.autovec_copy(raw_lo, cute.make_tensor((sm.iterator + local_r * 128 + c8_0 * 8).align(16), cute.make_layout(8)))
                cute.autovec_copy(raw_hi, cute.make_tensor((sm.iterator + local_r * 128 + c8_1 * 8).align(16), cute.make_layout(8)))
                if in_row_bounds:
                    vals = cute.make_rmem_tensor((16,), Float32)
                    f_lo = raw_lo.load().to(Float32)
                    f_hi = raw_hi.load().to(Float32)
                    for j in cutlass.range_constexpr(8):
                        vals[j] = f_lo[j]
                        vals[j + 8] = f_hi[j]
                    if cutlass.const_expr(self.rht_row):
                        rht16_inplace(vals, self.rht_sign_mask)
                        amax_r = cute.math.abs(vals.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0)
                    elif cutlass.const_expr(self.in_dtype == cutlass.BFloat16):
                        ulo = cute.recast_tensor(raw_lo, Uint32)
                        uhi = cute.recast_tensor(raw_hi, Uint32)
                        a0 = max_abs_bf16x2(ulo[0], ulo[1])
                        a1 = max_abs_bf16x2(ulo[2], ulo[3])
                        a2 = max_abs_bf16x2(uhi[0], uhi[1])
                        a3 = max_abs_bf16x2(uhi[2], uhi[3])
                        amax_r = bf16x2_abs_max_to_f32(max_abs_bf16x2(max_abs_bf16x2(a0, a1), max_abs_bf16x2(a2, a3)))
                    else:
                        ulo = cute.recast_tensor(raw_lo, Uint32)
                        uhi = cute.recast_tensor(raw_hi, Uint32)
                        a0 = max_abs_f16x2(ulo[0], ulo[1])
                        a1 = max_abs_f16x2(ulo[2], ulo[3])
                        a2 = max_abs_f16x2(uhi[0], uhi[1])
                        a3 = max_abs_f16x2(uhi[2], uhi[3])
                        amax_r = f16x2_abs_max_to_f32(max_abs_f16x2(max_abs_f16x2(a0, a1), max_abs_f16x2(a2, a3)))
                    scale_r, inv_r = _compute_scale_and_inv(amax_r, encode)
                    out_r_idx = row * k_groups + grp_k
                    if cutlass.const_expr(self.sr):
                        r0, r1, r2, r3 = philox4x32_7(
                            (out_r_idx & Int64(0xFFFFFFFF)).to(Uint32),
                            (out_r_idx >> Int64(32)).to(Uint32),
                            rng_offset,
                            Uint32(0),
                            rng_seed,
                            0x13579BDF,
                        )
                        word_r = pack_e2m1_16_sr(vals, inv_r, r0, r1, r2, r3)
                    else:
                        word_r = pack_e2m1_16_rn(vals, inv_r)
                    row_packed[out_r_idx] = word_r
                    if cutlass.const_expr(self.swizzle_scales):
                        sr_idx = scale_index_f8_128x4(row, grp_k, Int64(k_groups_pad))
                    else:
                        sr_idx = out_r_idx
                    row_scales[sr_idx] = scale_r
            else:
                vals = cute.make_rmem_tensor((16,), Float32)
                if in_row_bounds:
                    src_off = row * Int64(k_cols) + grp_k * Int64(16)
                    cute.autovec_copy(cute.make_tensor((x.iterator + src_off).align(16), cute.make_layout(16)), vals)
                else:
                    vals.fill(0.0)
                for q in cutlass.range_constexpr(4):
                    c4 = (local_g * 4 + q) ^ r_blk
                    raw_q = cute.make_rmem_tensor((4,), Float32)
                    for j in cutlass.range_constexpr(4):
                        raw_q[j] = vals[q * 4 + j]
                    cute.autovec_copy(raw_q, cute.make_tensor((sm.iterator + local_r * 128 + c4 * 4).align(16), cute.make_layout(4)))
                if in_row_bounds:
                    if cutlass.const_expr(self.rht_row):
                        rht16_inplace(vals, self.rht_sign_mask)
                    amax_r = cute.math.abs(vals.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0)
                    scale_r, inv_r = _compute_scale_and_inv(amax_r, encode)
                    out_r_idx = row * k_groups + grp_k
                    if cutlass.const_expr(self.sr):
                        r0, r1, r2, r3 = philox4x32_7(
                            (out_r_idx & Int64(0xFFFFFFFF)).to(Uint32),
                            (out_r_idx >> Int64(32)).to(Uint32),
                            rng_offset,
                            Uint32(0),
                            rng_seed,
                            0x13579BDF,
                        )
                        word_r = pack_e2m1_16_sr(vals, inv_r, r0, r1, r2, r3)
                    else:
                        word_r = pack_e2m1_16_rn(vals, inv_r)
                    row_packed[out_r_idx] = word_r
                    if cutlass.const_expr(self.swizzle_scales):
                        sr_idx = scale_index_f8_128x4(row, grp_k, Int64(k_groups_pad))
                    else:
                        sr_idx = out_r_idx
                    row_scales[sr_idx] = scale_r

        cute.arch.sync_threads()

        # 2) Emit colwise (transposed [K, ceil(M/16)*16]) NVFP4 with zero-bank-conflict SMEM reads & 64B stores.
        local_c_base = tid >> 3  # 0..31
        local_rg = tid & 7  # 0..7
        grp_m = rb * Int64(8) + Int64(local_rg)
        r0_sm = local_rg * 16

        for ci in cutlass.range_constexpr(4):
            local_c = ci * 32 + local_c_base  # 0..127
            col = cb * Int64(128) + Int64(local_c)
            if col < Int64(k_cols) and grp_m < m_groups:
                raw_c = cute.make_rmem_tensor((16,), self.in_dtype)
                if cutlass.const_expr(self.in_dtype != cutlass.Float32):
                    swz_c = ((local_c >> 3) ^ local_rg) * 8 + (local_c & 7)
                else:
                    swz_c = ((local_c >> 2) ^ local_rg) * 4 + (local_c & 3)
                for j in cutlass.range_constexpr(16):
                    raw_c[j] = sm[(r0_sm + j) * 128 + swz_c]

                cvals = cute.make_rmem_tensor((16,), Float32)
                cvals.store(raw_c.load().to(Float32))
                if cutlass.const_expr(self.rht_col):
                    rht16_inplace(cvals, self.rht_sign_mask)
                    amax_c = cute.math.abs(cvals.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0)
                else:
                    amax_c = raw_amax_16(raw_c, self.in_dtype)
                scale_c, inv_c = _compute_scale_and_inv(amax_c, encode)
                out_c_idx = col * m_groups + grp_m
                if cutlass.const_expr(self.sr):
                    r0, r1, r2, r3 = philox4x32_7(
                        (out_c_idx & Int64(0xFFFFFFFF)).to(Uint32),
                        (out_c_idx >> Int64(32)).to(Uint32),
                        rng_offset,
                        Uint32(1),
                        rng_seed,
                        0x2468ACE0,
                    )
                    word_c = pack_e2m1_16_sr(cvals, inv_c, r0, r1, r2, r3)
                else:
                    word_c = pack_e2m1_16_rn(cvals, inv_c)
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
    """Single-barrier 128x128 XOR-swizzled 2D 16x16 weight quantizer with 64B packed stores and 16B scale bursts."""

    def __init__(
        self,
        *,
        in_dtype,
        return_transpose: bool,
        swizzle_w_scales: bool,
        swizzle_wt_scales: bool,
        gate_up_interleave: bool = False,
    ):
        self.in_dtype = in_dtype
        self.return_transpose = return_transpose
        self.swizzle_w_scales = swizzle_w_scales
        self.swizzle_wt_scales = swizzle_wt_scales
        self.gate_up_interleave = gate_up_interleave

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
        # 256 threads (8 warps) process one [128 rows x 128 cols] tile (= 8x8 blocks of 16x16) for expert ex.
        # Phase 1: Each warp loads 16 rows x 128 cols (256B coalesced per row) into XOR-swizzled SMEM
        #          while computing all 8 16x16 block amaxes in registers with 2 warp shuffles (ZERO sm_amax!).
        # Single sync_threads() makes both SMEM data and all 64 (scale, inv) pairs visible for W and W^T!
        tid = cute.arch.thread_idx()[0]
        warp = tid >> 5  # 0..7 -> 16-row band blk_r
        lane = tid & 31
        sub_r = lane >> 4  # 0 or 1
        c8 = lane & 15  # 0..15 -> 8-elem chunk (16B for BF16/FP16)

        nb = Int64(cute.arch.block_idx()[0])  # 0 .. ceil(N/128)-1
        kb = Int64(cute.arch.block_idx()[1])  # 0 .. ceil(K/128)-1
        ex = Int64(cute.arch.block_idx()[2])  # 0 .. E - 1

        alloc = cutlass.memory.SmemAllocator()
        sm = alloc.allocate_tensor(self.in_dtype, cute.make_layout(128 * 128), byte_alignment=16)
        sm_scale = alloc.allocate_tensor(cutlass.Float8E4M3FN, cute.make_layout(64), byte_alignment=16)
        sm_inv = alloc.allocate_tensor(Float32, cute.make_layout(64), byte_alignment=16)

        encode = encode_scale[0]
        k_groups = Int64(k_cols) >> Int64(4)
        n_groups = Int64(n_rows) >> Int64(4)
        col_load = kb * Int64(128) + Int64(c8 * 8)
        col_in = col_load < Int64(k_cols)

        # Phase 1: Coalesced 256B/row load + XOR-swizzled SMEM store + in-warp 2D 16x16 amax reduction.
        amax_val = Float32(0.0)
        if cutlass.const_expr(self.in_dtype == cutlass.BFloat16):
            acc0 = Uint32(0)
            acc1 = Uint32(0)
            acc2 = Uint32(0)
            acc3 = Uint32(0)
            swz_c8 = (c8 ^ warp) * 8
            for it in cutlass.range_constexpr(8):
                r_local = warp * 16 + it * 2 + sub_r
                row = nb * Int64(128) + Int64(r_local)
                raw8 = cute.make_rmem_tensor((8,), self.in_dtype)
                if row < Int64(n_rows) and col_in:
                    src_off = (ex * Int64(n_rows) + row) * Int64(k_cols) + col_load
                    cute.autovec_copy(cute.make_tensor((w.iterator + src_off).align(16), cute.make_layout(8)), raw8)
                else:
                    raw8.fill(0)
                cute.autovec_copy(raw8, cute.make_tensor((sm.iterator + r_local * 128 + swz_c8).align(16), cute.make_layout(8)))
                u = cute.recast_tensor(raw8, Uint32)
                acc0 = max_abs_bf16x2(acc0, u[0])
                acc1 = max_abs_bf16x2(acc1, u[1])
                acc2 = max_abs_bf16x2(acc2, u[2])
                acc3 = max_abs_bf16x2(acc3, u[3])
            amax_val = bf16x2_abs_max_to_f32(max_abs_bf16x2(max_abs_bf16x2(acc0, acc1), max_abs_bf16x2(acc2, acc3)))
        elif cutlass.const_expr(self.in_dtype == cutlass.Float16):
            acc0 = Uint32(0)
            acc1 = Uint32(0)
            acc2 = Uint32(0)
            acc3 = Uint32(0)
            swz_c8 = (c8 ^ warp) * 8
            for it in cutlass.range_constexpr(8):
                r_local = warp * 16 + it * 2 + sub_r
                row = nb * Int64(128) + Int64(r_local)
                raw8 = cute.make_rmem_tensor((8,), self.in_dtype)
                if row < Int64(n_rows) and col_in:
                    src_off = (ex * Int64(n_rows) + row) * Int64(k_cols) + col_load
                    cute.autovec_copy(cute.make_tensor((w.iterator + src_off).align(16), cute.make_layout(8)), raw8)
                else:
                    raw8.fill(0)
                cute.autovec_copy(raw8, cute.make_tensor((sm.iterator + r_local * 128 + swz_c8).align(16), cute.make_layout(8)))
                u = cute.recast_tensor(raw8, Uint32)
                acc0 = max_abs_f16x2(acc0, u[0])
                acc1 = max_abs_f16x2(acc1, u[1])
                acc2 = max_abs_f16x2(acc2, u[2])
                acc3 = max_abs_f16x2(acc3, u[3])
            amax_val = f16x2_abs_max_to_f32(max_abs_f16x2(max_abs_f16x2(acc0, acc1), max_abs_f16x2(acc2, acc3)))
        else:
            swz_c4_0 = ((c8 * 2) ^ warp) * 4
            swz_c4_1 = ((c8 * 2 + 1) ^ warp) * 4
            for it in cutlass.range_constexpr(8):
                r_local = warp * 16 + it * 2 + sub_r
                row = nb * Int64(128) + Int64(r_local)
                raw4_0 = cute.make_rmem_tensor((4,), Float32)
                raw4_1 = cute.make_rmem_tensor((4,), Float32)
                if row < Int64(n_rows) and col_in:
                    src_off = (ex * Int64(n_rows) + row) * Int64(k_cols) + col_load
                    cute.autovec_copy(cute.make_tensor((w.iterator + src_off).align(16), cute.make_layout(4)), raw4_0)
                    cute.autovec_copy(cute.make_tensor((w.iterator + src_off + Int64(4)).align(16), cute.make_layout(4)), raw4_1)
                else:
                    raw4_0.fill(0.0)
                    raw4_1.fill(0.0)
                cute.autovec_copy(raw4_0, cute.make_tensor((sm.iterator + r_local * 128 + swz_c4_0).align(16), cute.make_layout(4)))
                cute.autovec_copy(raw4_1, cute.make_tensor((sm.iterator + r_local * 128 + swz_c4_1).align(16), cute.make_layout(4)))
                m0 = cute.math.abs(raw4_0.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0)
                m1 = cute.math.abs(raw4_1.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0)
                amax_val = cute.math.max(amax_val, cute.math.max(m0, m1))

        # 2 warp shuffles combine (c8 even/odd -> 16 cols) and (sub_r 0/1 -> 16 rows) = exact 16x16 amax.
        amax_val = cute.math.max(amax_val, cute.arch.shuffle_sync_bfly(amax_val, offset=1, mask=-1, mask_and_clamp=31))
        amax_val = cute.math.max(amax_val, cute.arch.shuffle_sync_bfly(amax_val, offset=16, mask=-1, mask_and_clamp=31))
        if sub_r == 0 and (c8 & 1) == 0:
            blk_id = warp * 8 + (c8 >> 1)
            s2d, inv2d = _compute_scale_and_inv(amax_val, encode)
            sm_scale[blk_id] = s2d
            sm_inv[blk_id] = inv2d
        cute.arch.sync_threads()

        # Phase 2: Store forward W [E, N, K/2] (64B coalesced per row) & W scales (16B STG.E.128 bursts).
        local_r_base = tid >> 3  # 0..31
        local_g = tid & 7  # 0..7
        grp_k = kb * Int64(8) + Int64(local_g)
        half_n = Int64(n_rows) >> Int64(1)

        for ri in cutlass.range_constexpr(4):
            local_r = ri * 32 + local_r_base
            r_blk = local_r >> 4
            row = nb * Int64(128) + Int64(local_r)
            if row < Int64(n_rows) and grp_k < k_groups:
                vals = cute.make_rmem_tensor((16,), Float32)
                if cutlass.const_expr(self.in_dtype != cutlass.Float32):
                    c8_0 = (local_g << 1) ^ r_blk
                    c8_1 = ((local_g << 1) | 1) ^ r_blk
                    raw_lo = cute.make_rmem_tensor((8,), self.in_dtype)
                    raw_hi = cute.make_rmem_tensor((8,), self.in_dtype)
                    cute.autovec_copy(cute.make_tensor((sm.iterator + local_r * 128 + c8_0 * 8).align(16), cute.make_layout(8)), raw_lo)
                    cute.autovec_copy(cute.make_tensor((sm.iterator + local_r * 128 + c8_1 * 8).align(16), cute.make_layout(8)), raw_hi)
                    f_lo = raw_lo.load().to(Float32)
                    f_hi = raw_hi.load().to(Float32)
                    for j in cutlass.range_constexpr(8):
                        vals[j] = f_lo[j]
                        vals[j + 8] = f_hi[j]
                else:
                    for q in cutlass.range_constexpr(4):
                        c4 = (local_g * 4 + q) ^ r_blk
                        raw_q = cute.make_rmem_tensor((4,), Float32)
                        cute.autovec_copy(cute.make_tensor((sm.iterator + local_r * 128 + c4 * 4).align(16), cute.make_layout(4)), raw_q)
                        for j in cutlass.range_constexpr(4):
                            vals[q * 4 + j] = raw_q[j]
                inv_2d = sm_inv[r_blk * 8 + local_g]
                word_w = pack_e2m1_16_rn(vals, inv_2d)
                if cutlass.const_expr(self.gate_up_interleave):
                    g_or_u = row // half_n
                    r_in_half = row - g_or_u * half_n
                    dst_row = (((r_in_half >> Int64(4)) << Int64(1)) + g_or_u) * Int64(16) + (r_in_half & Int64(15))
                else:
                    dst_row = row
                w_packed[(ex * Int64(n_rows) + dst_row) * k_groups + grp_k] = word_w

        # Emit W scales: 64-thread 16B STG.E.128 bursts on aligned F8_128x4 interior tiles.
        w_scales_addr = w_scales.iterator.toint()
        sm_scale_u32 = cute.recast_tensor(sm_scale, Uint32)
        full_tile = (nb * Int64(128) + Int64(128) <= Int64(n_rows)) and (kb * Int64(128) + Int64(128) <= Int64(k_cols))

        if cutlass.const_expr(self.swizzle_w_scales and not self.gate_up_interleave):
            if full_tile:
                if tid < 64:
                    gb = tid >> 5  # 0 or 1
                    r32 = tid & 31  # 0..31
                    br_off = r32 >> 4  # 0 or 1
                    u0 = sm_scale_u32[(0 + br_off) * 2 + gb]
                    u1 = sm_scale_u32[(2 + br_off) * 2 + gb]
                    u2 = sm_scale_u32[(4 + br_off) * 2 + gb]
                    u3 = sm_scale_u32[(6 + br_off) * 2 + gb]
                    scale_block = nb * (Int64(k_groups_pad) >> Int64(2)) + kb * Int64(2) + Int64(gb)
                    byte_off = ex * w_sf_stride_e + scale_block * Int64(512) + Int64(r32 * 16)
                    st_global_v4_u32(w_scales_addr + byte_off, u0, u1, u2, u3)
            else:
                for ri in cutlass.range_constexpr(4):
                    local_r = ri * 32 + local_r_base
                    row = nb * Int64(128) + Int64(local_r)
                    if row < Int64(n_rows) and grp_k < k_groups:
                        sw_idx = ex * w_sf_stride_e + scale_index_f8_128x4(row, grp_k, Int64(k_groups_pad))
                        w_scales[sw_idx] = sm_scale[(local_r >> 4) * 8 + local_g]
        elif cutlass.const_expr(self.swizzle_w_scales and self.gate_up_interleave):
            lr_s = tid >> 1  # 0..127
            gb_s = tid & 1  # 0..1
            row_s = nb * Int64(128) + Int64(lr_s)
            grp_k0 = kb * Int64(8) + Int64(gb_s * 4)
            if row_s < Int64(n_rows):
                g_or_u = row_s // half_n
                r_in_half = row_s - g_or_u * half_n
                dst_row_s = (((r_in_half >> Int64(4)) << Int64(1)) + g_or_u) * Int64(16) + (r_in_half & Int64(15))
                if grp_k0 + Int64(4) <= k_groups:
                    sw_idx = ex * w_sf_stride_e + scale_index_f8_128x4(dst_row_s, grp_k0, Int64(k_groups_pad))
                    st_global_u32(w_scales_addr + sw_idx, sm_scale_u32[(lr_s >> 4) * 2 + gb_s])
                else:
                    for jj in cutlass.range_constexpr(4):
                        gk = grp_k0 + Int64(jj)
                        if gk < k_groups:
                            sw_idx = ex * w_sf_stride_e + scale_index_f8_128x4(dst_row_s, gk, Int64(k_groups_pad))
                            w_scales[sw_idx] = sm_scale[(lr_s >> 4) * 8 + gb_s * 4 + jj]
        else:
            lr_s = tid >> 1  # 0..127
            gb_s = tid & 1  # 0..1
            row_s = nb * Int64(128) + Int64(lr_s)
            grp_k0 = kb * Int64(8) + Int64(gb_s * 4)
            if row_s < Int64(n_rows):
                if cutlass.const_expr(self.gate_up_interleave):
                    g_or_u = row_s // half_n
                    r_in_half = row_s - g_or_u * half_n
                    dst_row_s = (((r_in_half >> Int64(4)) << Int64(1)) + g_or_u) * Int64(16) + (r_in_half & Int64(15))
                else:
                    dst_row_s = row_s
                base_s = (ex * Int64(n_rows) + dst_row_s) * k_groups + grp_k0
                if grp_k0 + Int64(4) <= k_groups and ((base_s & Int64(3)) == Int64(0)):
                    st_global_u32(w_scales_addr + base_s, sm_scale_u32[(lr_s >> 4) * 2 + gb_s])
                else:
                    for jj in cutlass.range_constexpr(4):
                        gk = grp_k0 + Int64(jj)
                        if gk < k_groups:
                            w_scales[base_s + Int64(jj)] = sm_scale[(lr_s >> 4) * 8 + gb_s * 4 + jj]

        # Phase 3: Store transpose-consistent backward W^T [E, K, N/2] (64B coalesced) & WT scales (16B bursts).
        if cutlass.const_expr(self.return_transpose):
            local_c_base = tid >> 3  # 0..31
            local_rg = tid & 7  # 0..7
            grp_n = nb * Int64(8) + Int64(local_rg)
            r0_sm = local_rg * 16

            for ci in cutlass.range_constexpr(4):
                local_c = ci * 32 + local_c_base  # 0..127
                col = kb * Int64(128) + Int64(local_c)
                if col < Int64(k_cols) and grp_n < n_groups:
                    inv_t = sm_inv[local_rg * 8 + (local_c >> 4)]
                    raw_c = cute.make_rmem_tensor((16,), self.in_dtype)
                    if cutlass.const_expr(self.in_dtype != cutlass.Float32):
                        swz_c = ((local_c >> 3) ^ local_rg) * 8 + (local_c & 7)
                    else:
                        swz_c = ((local_c >> 2) ^ local_rg) * 4 + (local_c & 3)
                    for j in cutlass.range_constexpr(16):
                        raw_c[j] = sm[(r0_sm + j) * 128 + swz_c]
                    cvals = cute.make_rmem_tensor((16,), Float32)
                    cvals.store(raw_c.load().to(Float32))
                    word_wt = pack_e2m1_16_rn(cvals, inv_t)
                    wt_packed[(ex * Int64(k_cols) + col) * n_groups + grp_n] = word_wt

            wt_scales_addr = wt_scales.iterator.toint()
            if cutlass.const_expr(self.swizzle_wt_scales):
                if full_tile:
                    if tid < 64:
                        gb = tid >> 5  # 0 or 1
                        c32 = tid & 31  # 0..31
                        bc_off = c32 >> 4  # 0 or 1
                        t4 = cute.make_rmem_tensor((4,), cutlass.Float8E4M3FN)
                        u_arr = cute.make_rmem_tensor((4,), Uint32)
                        for kk in cutlass.range_constexpr(4):
                            bc = kk * 2 + bc_off
                            for jj in cutlass.range_constexpr(4):
                                t4[jj] = sm_scale[(gb * 4 + jj) * 8 + bc]
                            u_arr[kk] = cute.recast_tensor(t4, Uint32)[0]
                        scale_block = kb * (Int64(n_groups_pad) >> Int64(2)) + nb * Int64(2) + Int64(gb)
                        byte_off = ex * wt_sf_stride_e + scale_block * Int64(512) + Int64(c32 * 16)
                        st_global_v4_u32(wt_scales_addr + byte_off, u_arr[0], u_arr[1], u_arr[2], u_arr[3])
                else:
                    for ci in cutlass.range_constexpr(4):
                        local_c = ci * 32 + local_c_base
                        col = kb * Int64(128) + Int64(local_c)
                        if col < Int64(k_cols) and grp_n < n_groups:
                            swt_idx = ex * wt_sf_stride_e + scale_index_f8_128x4(col, grp_n, Int64(n_groups_pad))
                            wt_scales[swt_idx] = sm_scale[local_rg * 8 + (local_c >> 4)]
            else:
                lc_s = tid >> 1  # 0..127
                gb_s = tid & 1  # 0..1
                col_s = kb * Int64(128) + Int64(lc_s)
                grp_n0 = nb * Int64(8) + Int64(gb_s * 4)
                if col_s < Int64(k_cols):
                    base_s = (ex * Int64(k_cols) + col_s) * n_groups + grp_n0
                    bc_s = lc_s >> 4
                    if grp_n0 + Int64(4) <= n_groups and ((base_s & Int64(3)) == Int64(0)):
                        t4 = cute.make_rmem_tensor((4,), cutlass.Float8E4M3FN)
                        for jj in cutlass.range_constexpr(4):
                            t4[jj] = sm_scale[(gb_s * 4 + jj) * 8 + bc_s]
                        st_global_u32(wt_scales_addr + base_s, cute.recast_tensor(t4, Uint32)[0])
                    else:
                        for jj in cutlass.range_constexpr(4):
                            gn = grp_n0 + Int64(jj)
                            if gn < n_groups:
                                wt_scales[base_s + Int64(jj)] = sm_scale[(gb_s * 4 + jj) * 8 + bc_s]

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
    """Single-read fused RMSNorm (+ optional residual add + rstd save) + optional 16-pt RHT + NVFP4 quantize."""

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
        has_residual: bool = False,
        return_rstd: bool = False,
    ):
        self.in_dtype = in_dtype
        self.rht = rht
        self.rht_sign_mask = rht_sign_mask
        self.sr = stochastic_rounding
        self.swizzle_scales = swizzle_scales
        self.has_residual = has_residual
        self.return_rstd = return_rstd

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        encode_scale: cute.Tensor,
        packed: cute.Tensor,
        scales: cute.Tensor,
        residual,
        out_residual,
        rstd_out,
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
                vals = cute.make_rmem_tensor((16,), Float32)
                vals.store(raw.load().to(Float32))
                if cutlass.const_expr(self.has_residual):
                    raw_r = cute.make_rmem_tensor((16,), self.in_dtype)
                    cute.autovec_copy(cute.make_tensor((residual.iterator + src_off).align(16), cute.make_layout(16)), raw_r)
                    vals.store(vals.load() + raw_r.load().to(Float32))
                    raw.store(vals.load().to(self.in_dtype))
                    cute.autovec_copy(raw, cute.make_tensor((out_residual.iterator + src_off).align(16), cute.make_layout(16)))
                    vals.store(raw.load().to(Float32))
                if cache_in_smem:
                    cute.autovec_copy(raw, cute.make_tensor((sm_x.iterator + g * Int64(16)).align(16), cute.make_layout(16)))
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
                    rstd_val = cute.math.rsqrt(total_sq * inv_k + eps)
                    sm_sum[0] = rstd_val
                    if cutlass.const_expr(self.return_rstd):
                        rstd_out[row] = rstd_val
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
                    if cutlass.const_expr(self.has_residual):
                        cute.autovec_copy(cute.make_tensor((out_residual.iterator + src_off).align(16), cute.make_layout(16)), raw_x)
                    else:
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
        residual,
        out_residual,
        rstd_out,
        m_rows: Int32,
        k_cols: Int32,
        k_groups_pad: Int32,
        eps: Float32,
        rng_seed: Uint32,
        rng_offset: Uint32,
        grid_x: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            x,
            weight,
            encode_scale,
            packed,
            scales,
            residual,
            out_residual,
            rstd_out,
            m_rows,
            k_cols,
            k_groups_pad,
            eps,
            rng_seed,
            rng_offset,
        ).launch(grid=(grid_x, 1, 1), block=(self.THREADS, 1, 1), stream=stream)


class _RmsNormDualNvfp4QuantKernel:
    """Two-stage fused RMSNorm (+ optional residual + rstd) -> 2D 64x64 32B-coalesced dual rowwise + colwise NVFP4."""

    THREADS = 256
    WARPS = 8

    def __init__(
        self,
        *,
        in_dtype,
        rht_row: bool,
        rht_col: bool,
        rht_sign_mask: int,
        stochastic_rounding: bool,
        swizzle_scales: bool,
        has_residual: bool,
    ):
        self.in_dtype = in_dtype
        self.rht_row = rht_row
        self.rht_col = rht_col
        self.rht_sign_mask = rht_sign_mask
        self.sr = stochastic_rounding
        self.swizzle_scales = swizzle_scales
        self.has_residual = has_residual

    @cute.kernel
    def rstd_kernel(
        self,
        x: cute.Tensor,
        residual,
        out_residual,
        rstd_out: cute.Tensor,
        m_rows: Int32,
        k_cols: Int32,
        eps: Float32,
    ):
        tid = cute.arch.thread_idx()[0]
        lane = tid & 31
        warp = tid >> 5
        row = Int64(cute.arch.block_idx()[0])
        k_groups = Int64(k_cols) >> Int64(4)
        inv_k = Float32(1.0) / k_cols.to(Float32)
        sm_sum = cutlass.memory.SmemAllocator().allocate_tensor(Float32, cute.make_layout(self.WARPS), byte_alignment=16)

        while row < Int64(m_rows):
            sq = Float32(0.0)
            g = Int64(tid)
            while g < k_groups:
                src_off = row * Int64(k_cols) + g * Int64(16)
                raw = cute.make_rmem_tensor((16,), self.in_dtype)
                cute.autovec_copy(cute.make_tensor((x.iterator + src_off).align(16), cute.make_layout(16)), raw)
                vals = cute.make_rmem_tensor((16,), Float32)
                vals.store(raw.load().to(Float32))
                if cutlass.const_expr(self.has_residual):
                    raw_r = cute.make_rmem_tensor((16,), self.in_dtype)
                    cute.autovec_copy(cute.make_tensor((residual.iterator + src_off).align(16), cute.make_layout(16)), raw_r)
                    vals.store(vals.load() + raw_r.load().to(Float32))
                    raw.store(vals.load().to(self.in_dtype))
                    cute.autovec_copy(raw, cute.make_tensor((out_residual.iterator + src_off).align(16), cute.make_layout(16)))
                    vals.store(raw.load().to(Float32))
                for j in cutlass.range_constexpr(16):
                    sq = sq + vals[j] * vals[j]
                g += Int64(self.THREADS)
            sq = cute.arch.warp_reduction_sum(sq)
            if lane == 0:
                sm_sum[warp] = sq
            cute.arch.sync_threads()
            if warp == 0:
                v = sm_sum[lane] if lane < self.WARPS else Float32(0.0)
                total_sq = cute.arch.warp_reduction_sum(v)
                if lane == 0:
                    rstd_out[row] = cute.math.rsqrt(total_sq * inv_k + eps)
            cute.arch.sync_threads()
            row += Int64(cute.arch.grid_dim()[0])

    @cute.kernel
    def tile_kernel(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        rstd_in: cute.Tensor,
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
        # 2D [64 rows x 64 cols] macro-tile saturating all SMs with 32B-coalesced row & col NVFP4 stores.
        tid = cute.arch.thread_idx()[0]
        mb64 = Int64(cute.arch.block_idx()[0])
        kb = Int64(cute.arch.block_idx()[1])
        k_groups = Int64(k_cols) >> Int64(4)
        m_groups = (Int64(m_rows) + Int64(15)) >> Int64(4)
        encode = encode_scale[0]

        sm = cutlass.memory.SmemAllocator().allocate_tensor(Float32, cute.make_layout(64 * 72), byte_alignment=16)

        local_r = tid // 4  # 0..63
        local_g = tid % 4  # 0..3
        row = mb64 * Int64(64) + Int64(local_r)
        g = kb * Int64(4) + Int64(local_g)
        vals = cute.make_rmem_tensor((16,), Float32)
        in_bounds = row < Int64(m_rows) and g < k_groups
        if in_bounds:
            src_off = row * Int64(k_cols) + g * Int64(16)
            raw_x = cute.make_rmem_tensor((16,), self.in_dtype)
            raw_w = cute.make_rmem_tensor((16,), self.in_dtype)
            cute.autovec_copy(cute.make_tensor((x.iterator + src_off).align(16), cute.make_layout(16)), raw_x)
            cute.autovec_copy(cute.make_tensor((weight.iterator + g * Int64(16)).align(16), cute.make_layout(16)), raw_w)
            rstd_r = rstd_in[row]
            vals.store((raw_x.load().to(Float32) * rstd_r) * raw_w.load().to(Float32))
        else:
            vals.fill(0.0)

        cute.autovec_copy(vals, cute.make_tensor((sm.iterator + local_r * 72 + local_g * 16).align(16), cute.make_layout(16)))

        if in_bounds:
            if cutlass.const_expr(self.rht_row):
                rht16_inplace(vals, self.rht_sign_mask)
            amax_r = cute.math.abs(vals.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0)
            scale_r, inv_r = _compute_scale_and_inv(amax_r, encode)
            gid = row * k_groups + g
            if cutlass.const_expr(self.sr):
                r0_rng, r1_rng, r2_rng, r3_rng = philox4x32_7(
                    (gid & Int64(0xFFFFFFFF)).to(Uint32),
                    (gid >> Int64(32)).to(Uint32),
                    rng_offset,
                    Uint32(2),
                    rng_seed,
                    0x5A5AA5A5,
                )
                word_r = pack_e2m1_16_sr(vals, inv_r, r0_rng, r1_rng, r2_rng, r3_rng)
            else:
                word_r = pack_e2m1_16_rn(vals, inv_r)
            row_packed[gid] = word_r
            if cutlass.const_expr(self.swizzle_scales):
                sr_idx = scale_index_f8_128x4(row, g, Int64(k_groups_pad))
            else:
                sr_idx = gid
            row_scales[sr_idx] = scale_r
        cute.arch.sync_threads()

        local_c = tid // 4  # 0..63
        local_rg = tid % 4  # 0..3
        col = kb * Int64(64) + Int64(local_c)
        grp_m = mb64 * Int64(4) + Int64(local_rg)
        if col < Int64(k_cols) and grp_m < m_groups:
            cvals = cute.make_rmem_tensor((16,), Float32)
            r0_sm = local_rg * 16
            for j in cutlass.range_constexpr(16):
                cvals[j] = sm[(r0_sm + j) * 72 + local_c]
            if cutlass.const_expr(self.rht_col):
                rht16_inplace(cvals, self.rht_sign_mask)
            amax_c = cute.math.abs(cvals.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0)
            scale_c, inv_c = _compute_scale_and_inv(amax_c, encode)
            out_c_idx = col * m_groups + grp_m
            if cutlass.const_expr(self.sr):
                r0_rng, r1_rng, r2_rng, r3_rng = philox4x32_7(
                    (out_c_idx & Int64(0xFFFFFFFF)).to(Uint32),
                    (out_c_idx >> Int64(32)).to(Uint32),
                    rng_offset,
                    Uint32(3),
                    rng_seed,
                    0x2468ACE0,
                )
                word_c = pack_e2m1_16_sr(cvals, inv_c, r0_rng, r1_rng, r2_rng, r3_rng)
            else:
                word_c = pack_e2m1_16_rn(cvals, inv_c)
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
        weight: cute.Tensor,
        encode_scale: cute.Tensor,
        row_packed: cute.Tensor,
        row_scales: cute.Tensor,
        col_packed: cute.Tensor,
        col_scales: cute.Tensor,
        residual,
        out_residual,
        rstd_buf: cute.Tensor,
        m_rows: Int32,
        k_cols: Int32,
        m_groups_pad: Int32,
        k_groups_pad: Int32,
        eps: Float32,
        rng_seed: Uint32,
        rng_offset: Uint32,
        rstd_grid: Int32,
        tile_grid_x: Int32,
        tile_grid_y: Int32,
        stream: cuda.CUstream,
    ):
        self.rstd_kernel(x, residual, out_residual, rstd_buf, m_rows, k_cols, eps).launch(grid=(rstd_grid, 1, 1), block=(self.THREADS, 1, 1), stream=stream)
        src_x = out_residual if cutlass.const_expr(self.has_residual) else x
        self.tile_kernel(
            src_x,
            weight,
            rstd_buf,
            encode_scale,
            row_packed,
            row_scales,
            col_packed,
            col_scales,
            m_rows,
            k_cols,
            m_groups_pad,
            k_groups_pad,
            rng_seed,
            rng_offset,
        ).launch(grid=(tile_grid_x, tile_grid_y, 1), block=(self.THREADS, 1, 1), stream=stream)


class _FusedAdamWNvfp4Weight2DKernel:
    """Single-pass fused FP32 AdamW + 2D 16x16 NVFP4 weight quantizer (W + W^T + TRT gate/up interleave + next_amax)."""

    def __init__(
        self,
        *,
        grad_dtype,
        return_transpose: bool,
        swizzle_w_scales: bool,
        swizzle_wt_scales: bool,
        gate_up_interleave: bool,
        collect_amax: bool,
    ):
        self.grad_dtype = grad_dtype
        self.return_transpose = return_transpose
        self.swizzle_w_scales = swizzle_w_scales
        self.swizzle_wt_scales = swizzle_wt_scales
        self.gate_up_interleave = gate_up_interleave
        self.collect_amax = collect_amax

    @cute.kernel
    def kernel(
        self,
        w: cute.Tensor,
        grad: cute.Tensor,
        exp_avg: cute.Tensor,
        exp_avg_sq: cute.Tensor,
        encode_scale: cute.Tensor,
        w_packed: cute.Tensor,
        w_scales: cute.Tensor,
        wt_packed,
        wt_scales,
        out_amax,
        n_rows: Int32,
        k_cols: Int32,
        n_groups_pad: Int32,
        k_groups_pad: Int32,
        w_sf_stride_e: Int64,
        wt_sf_stride_e: Int64,
        beta1: Float32,
        one_minus_beta1: Float32,
        beta2: Float32,
        one_minus_beta2: Float32,
        step_size: Float32,
        bc2_inv: Float32,
        wd_factor: Float32,
        eps: Float32,
        grad_scale: Float32,
    ):
        tid = cute.arch.thread_idx()[0]
        nb = cute.arch.block_idx()[0]
        kb = cute.arch.block_idx()[1]
        ex = Int64(cute.arch.block_idx()[2])

        alloc = cutlass.memory.SmemAllocator()
        sm = alloc.allocate_tensor(Float32, cute.make_layout(64 * 72), byte_alignment=16)
        sm_amax = alloc.allocate_tensor(Float32, cute.make_layout(16 * 17), byte_alignment=16)
        sm_blk_amax = alloc.allocate_tensor(Float32, cute.make_layout(16), byte_alignment=16) if cutlass.const_expr(self.collect_amax) else None
        sm_scale = alloc.allocate_tensor(cutlass.Float8E4M3FN, cute.make_layout(16), byte_alignment=16)
        sm_inv = alloc.allocate_tensor(Float32, cute.make_layout(16), byte_alignment=16)

        encode = encode_scale[0]
        k_groups = Int64(k_cols) >> Int64(4)
        n_groups = Int64(n_rows) >> Int64(4)

        # Phase 0: 100%-coalesced 128B AdamW update (16 threads/row x float4 = 256B contiguous per half-warp, 4x16 rows).
        row_in_16 = tid // 16  # 0..15
        col4 = tid % 16  # 0..15
        g_align = 16 if cutlass.const_expr(self.grad_dtype == Float32) else 8
        for blk_r in cutlass.range_constexpr(4):
            lr = blk_r * 16 + row_in_16
            r64 = Int64(nb) * Int64(64) + Int64(lr)
            c64 = Int64(kb) * Int64(64) + Int64(col4 * 4)
            w4 = cute.make_rmem_tensor((4,), Float32)
            a4 = Float32(0.0)
            if r64 < Int64(n_rows) and c64 < Int64(k_cols):
                off = (ex * Int64(n_rows) + r64) * Int64(k_cols) + c64
                m4 = cute.make_rmem_tensor((4,), Float32)
                v4 = cute.make_rmem_tensor((4,), Float32)
                g4 = cute.make_rmem_tensor((4,), self.grad_dtype)
                cute.autovec_copy(cute.make_tensor((w.iterator + off).align(16), cute.make_layout(4)), w4)
                cute.autovec_copy(cute.make_tensor((exp_avg.iterator + off).align(16), cute.make_layout(4)), m4)
                cute.autovec_copy(cute.make_tensor((exp_avg_sq.iterator + off).align(16), cute.make_layout(4)), v4)
                cute.autovec_copy(cute.make_tensor((grad.iterator + off).align(g_align), cute.make_layout(4)), g4)
                for j in cutlass.range_constexpr(4):
                    gj = g4[j].to(Float32) * grad_scale
                    mj = beta1 * m4[j] + one_minus_beta1 * gj
                    vj = beta2 * v4[j] + one_minus_beta2 * (gj * gj)
                    denom = cute.math.sqrt(vj * bc2_inv) + eps
                    wj = w4[j] * wd_factor - step_size * (mj / denom)
                    w4[j] = wj
                    m4[j] = mj
                    v4[j] = vj
                    a4 = cute.math.max(a4, cute.math.abs(wj))
                cute.autovec_copy(w4, cute.make_tensor((w.iterator + off).align(16), cute.make_layout(4)))
                cute.autovec_copy(m4, cute.make_tensor((exp_avg.iterator + off).align(16), cute.make_layout(4)))
                cute.autovec_copy(v4, cute.make_tensor((exp_avg_sq.iterator + off).align(16), cute.make_layout(4)))
            else:
                w4.fill(0.0)
            cute.autovec_copy(w4, cute.make_tensor((sm.iterator + lr * 72 + col4 * 4).align(16), cute.make_layout(4)))
            # Reduce row amax across the 4 consecutive lanes owning one 16-element group.
            a4 = cute.math.max(a4, cute.arch.shuffle_sync_bfly(a4, offset=1, mask=-1, mask_and_clamp=31))
            a4 = cute.math.max(a4, cute.arch.shuffle_sync_bfly(a4, offset=2, mask=-1, mask_and_clamp=31))
            if (col4 & 3) == 0:
                sm_amax[row_in_16 * 17 + (blk_r * 4 + (col4 >> 2))] = a4
        cute.arch.sync_threads()

        if tid < 16:
            block_amax = sm_amax[tid]
            for r_idx in cutlass.range_constexpr(1, 16):
                block_amax = cute.math.max(block_amax, sm_amax[r_idx * 17 + tid])
            s2d, inv2d = _compute_scale_and_inv(block_amax, encode)
            sm_scale[tid] = s2d
            sm_inv[tid] = inv2d
            if cutlass.const_expr(self.collect_amax):
                sm_blk_amax[tid] = block_amax
        cute.arch.sync_threads()

        if cutlass.const_expr(self.collect_amax):
            if tid == 0:
                cta_amax = sm_blk_amax[0]
                for b_idx in cutlass.range_constexpr(1, 16):
                    cta_amax = cute.math.max(cta_amax, sm_blk_amax[b_idx])
                atomic_max_u32_addr(out_amax.iterator.toint(), cta_amax.bitcast(Uint32))

        local_r = tid // 4  # 0..63
        local_g = tid % 4  # 0..3
        row = Int64(nb) * Int64(64) + Int64(local_r)
        grp_k = Int64(kb) * Int64(4) + Int64(local_g)
        if row < Int64(n_rows) and grp_k < k_groups:
            blk_id = (local_r // 16) * 4 + local_g
            scale_2d = sm_scale[blk_id]
            inv_2d = sm_inv[blk_id]
            vals = cute.make_rmem_tensor((16,), Float32)
            cute.autovec_copy(cute.make_tensor((sm.iterator + local_r * 72 + local_g * 16).align(16), cute.make_layout(16)), vals)
            word_w = pack_e2m1_16_rn(vals, inv_2d)
            if cutlass.const_expr(self.gate_up_interleave):
                half_n = Int64(n_rows) >> Int64(1)
                g_or_u = row // half_n
                r_in_half = row - g_or_u * half_n
                dst_row = (((r_in_half >> Int64(4)) << Int64(1)) + g_or_u) * Int64(16) + (r_in_half & Int64(15))
            else:
                dst_row = row
            out_w_idx = (ex * Int64(n_rows) + dst_row) * k_groups + grp_k
            w_packed[out_w_idx] = word_w
            if cutlass.const_expr(self.swizzle_w_scales):
                sw_idx = ex * w_sf_stride_e + scale_index_f8_128x4(dst_row, grp_k, Int64(k_groups_pad))
            else:
                sw_idx = out_w_idx
            w_scales[sw_idx] = scale_2d

        if cutlass.const_expr(self.return_transpose):
            local_c = tid // 4
            local_rg = tid % 4
            col = Int64(kb) * Int64(64) + Int64(local_c)
            grp_n = Int64(nb) * Int64(4) + Int64(local_rg)
            if col < Int64(k_cols) and grp_n < n_groups:
                t_blk_id = local_rg * 4 + (local_c // 16)
                scale_t = sm_scale[t_blk_id]
                inv_t = sm_inv[t_blk_id]
                cvals = cute.make_rmem_tensor((16,), Float32)
                r0_sm = local_rg * 16
                for j in cutlass.range_constexpr(16):
                    cvals[j] = sm[(r0_sm + j) * 72 + local_c]
                word_wt = pack_e2m1_16_rn(cvals, inv_t)
                out_wt_idx = (ex * Int64(k_cols) + col) * n_groups + grp_n
                wt_packed[out_wt_idx] = word_wt
                if cutlass.const_expr(self.swizzle_wt_scales):
                    swt_idx = ex * wt_sf_stride_e + scale_index_f8_128x4(col, grp_n, Int64(n_groups_pad))
                else:
                    swt_idx = out_wt_idx
                wt_scales[swt_idx] = scale_t

    @cute.jit
    def __call__(
        self,
        w: cute.Tensor,
        grad: cute.Tensor,
        exp_avg: cute.Tensor,
        exp_avg_sq: cute.Tensor,
        encode_scale: cute.Tensor,
        w_packed: cute.Tensor,
        w_scales: cute.Tensor,
        wt_packed,
        wt_scales,
        out_amax,
        n_rows: Int32,
        k_cols: Int32,
        n_groups_pad: Int32,
        k_groups_pad: Int32,
        w_sf_stride_e: Int64,
        wt_sf_stride_e: Int64,
        beta1: Float32,
        one_minus_beta1: Float32,
        beta2: Float32,
        one_minus_beta2: Float32,
        step_size: Float32,
        bc2_inv: Float32,
        wd_factor: Float32,
        eps: Float32,
        grad_scale: Float32,
        grid_x: Int32,
        grid_y: Int32,
        grid_z: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            w,
            grad,
            exp_avg,
            exp_avg_sq,
            encode_scale,
            w_packed,
            w_scales,
            wt_packed,
            wt_scales,
            out_amax,
            n_rows,
            k_cols,
            n_groups_pad,
            k_groups_pad,
            w_sf_stride_e,
            wt_sf_stride_e,
            beta1,
            one_minus_beta1,
            beta2,
            one_minus_beta2,
            step_size,
            bc2_inv,
            wd_factor,
            eps,
            grad_scale,
        ).launch(grid=(grid_x, grid_y, grid_z), block=(256, 1, 1), stream=stream)


class _SwiGLUNvfp4QuantKernel:
    """Single-pass fused SwiGLU forward -> rowwise (+ optional colwise) NVFP4 quantizer (zero BF16 round-trip)."""

    def __init__(
        self,
        *,
        in_dtype,
        clamp_limit,
        rht_row: bool,
        rht_col: bool,
        rht_sign_mask: int,
        return_colwise: bool,
        swizzle_scales: bool,
    ):
        self.in_dtype = in_dtype
        self.clamp_limit = clamp_limit
        self.rht_row = rht_row
        self.rht_col = rht_col
        self.rht_sign_mask = rht_sign_mask
        self.return_colwise = return_colwise
        self.swizzle_scales = swizzle_scales

    @cute.kernel
    def kernel(
        self,
        gate_up: cute.Tensor,
        encode_scale: cute.Tensor,
        row_packed: cute.Tensor,
        row_scales: cute.Tensor,
        col_packed,
        col_scales,
        m_rows: Int32,
        inner: Int32,
        m_groups_pad: Int32,
        i_groups_pad: Int32,
    ):
        # 128 threads/CTA process [16 rows x 128 inner cols] -> 16x128 SwiGLU activation tile.
        tid = cute.arch.thread_idx()[0]
        mb = Int64(cute.arch.block_idx()[0])
        ib = Int64(cute.arch.block_idx()[1])
        local_r = tid // 8  # 0..15
        local_g = tid % 8  # 0..7
        row = mb * Int64(16) + Int64(local_r)
        grp_i = ib * Int64(8) + Int64(local_g)
        i_groups = Int64(inner) >> Int64(4)
        m_groups = (Int64(m_rows) + Int64(15)) >> Int64(4)
        encode = encode_scale[0]

        alloc = cutlass.memory.SmemAllocator()
        sm = alloc.allocate_tensor(Float32, cute.make_layout(16 * 132), byte_alignment=16) if cutlass.const_expr(self.return_colwise) else None

        av = cute.make_rmem_tensor((16,), Float32)
        in_bounds = row < Int64(m_rows) and grp_i < i_groups
        if in_bounds:
            row_off = row * (Int64(inner) << Int64(1))
            col_off = grp_i * Int64(16)
            raw_g = cute.make_rmem_tensor((16,), self.in_dtype)
            raw_u = cute.make_rmem_tensor((16,), self.in_dtype)
            cute.autovec_copy(cute.make_tensor((gate_up.iterator + row_off + col_off).align(16), cute.make_layout(16)), raw_g)
            cute.autovec_copy(cute.make_tensor((gate_up.iterator + row_off + Int64(inner) + col_off).align(16), cute.make_layout(16)), raw_u)
            gf = cute.make_rmem_tensor((16,), Float32)
            uf = cute.make_rmem_tensor((16,), Float32)
            gf.store(raw_g.load().to(Float32))
            uf.store(raw_u.load().to(Float32))
            for j in cutlass.range_constexpr(16):
                av[j] = swiglu_fwd_scalar(gf[j], uf[j], self.clamp_limit)
        else:
            av.fill(0.0)

        if cutlass.const_expr(self.return_colwise):
            cute.autovec_copy(av, cute.make_tensor((sm.iterator + local_r * 132 + local_g * 16).align(16), cute.make_layout(16)))

        if in_bounds:
            if cutlass.const_expr(self.rht_row):
                rht16_inplace(av, self.rht_sign_mask)
            amax_r = cute.math.abs(av.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0)
            scale_r, inv_r = _compute_scale_and_inv(amax_r, encode)
            out_idx = row * i_groups + grp_i
            row_packed[out_idx] = pack_e2m1_16_rn(av, inv_r)
            if cutlass.const_expr(self.swizzle_scales):
                sr_idx = scale_index_f8_128x4(row, grp_i, Int64(i_groups_pad))
            else:
                sr_idx = out_idx
            row_scales[sr_idx] = scale_r

        if cutlass.const_expr(self.return_colwise):
            cute.arch.sync_threads()
            col = ib * Int64(128) + Int64(tid)
            if col < Int64(inner):
                cvals = cute.make_rmem_tensor((16,), Float32)
                for j in cutlass.range_constexpr(16):
                    cvals[j] = sm[j * 132 + tid]
                if cutlass.const_expr(self.rht_col):
                    rht16_inplace(cvals, self.rht_sign_mask)
                amax_c = cute.math.abs(cvals.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0)
                scale_c, inv_c = _compute_scale_and_inv(amax_c, encode)
                out_c = col * m_groups + mb
                col_packed[out_c] = pack_e2m1_16_rn(cvals, inv_c)
                if cutlass.const_expr(self.swizzle_scales):
                    sc_idx = scale_index_f8_128x4(col, mb, Int64(m_groups_pad))
                else:
                    sc_idx = out_c
                col_scales[sc_idx] = scale_c

    @cute.jit
    def __call__(
        self,
        gate_up: cute.Tensor,
        encode_scale: cute.Tensor,
        row_packed: cute.Tensor,
        row_scales: cute.Tensor,
        col_packed,
        col_scales,
        m_rows: Int32,
        inner: Int32,
        m_groups_pad: Int32,
        i_groups_pad: Int32,
        grid_x: Int32,
        grid_y: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(gate_up, encode_scale, row_packed, row_scales, col_packed, col_scales, m_rows, inner, m_groups_pad, i_groups_pad).launch(
            grid=(grid_x, grid_y, 1), block=(128, 1, 1), stream=stream
        )


class _SwiGLUBwdNvfp4QuantKernel:
    """Single-pass fused SwiGLU backward -> rowwise (+ optional colwise) NVFP4 dGU quantizer with SR & RHT."""

    def __init__(
        self,
        *,
        in_dtype,
        clamp_limit,
        stochastic_rounding: bool,
        rht_row: bool,
        rht_col: bool,
        rht_sign_mask: int,
        return_colwise: bool,
        swizzle_scales: bool,
    ):
        self.in_dtype = in_dtype
        self.clamp_limit = clamp_limit
        self.sr = stochastic_rounding
        self.rht_row = rht_row
        self.rht_col = rht_col
        self.rht_sign_mask = rht_sign_mask
        self.return_colwise = return_colwise
        self.swizzle_scales = swizzle_scales

    @cute.kernel
    def kernel(
        self,
        gate_up: cute.Tensor,
        grad_act: cute.Tensor,
        encode_scale: cute.Tensor,
        row_packed: cute.Tensor,
        row_scales: cute.Tensor,
        col_packed,
        col_scales,
        m_rows: Int32,
        inner: Int32,
        m_groups_pad: Int32,
        dgu_groups_pad: Int32,
        rng_seed: Uint32,
        rng_offset: Uint32,
    ):
        # 128 threads/CTA process [16 rows x 128 inner cols] -> [16 x 256] dGU tile.
        tid = cute.arch.thread_idx()[0]
        mb = Int64(cute.arch.block_idx()[0])
        ib = Int64(cute.arch.block_idx()[1])
        local_r = tid // 8
        local_g = tid % 8
        row = mb * Int64(16) + Int64(local_r)
        grp_i = ib * Int64(8) + Int64(local_g)
        i_groups = Int64(inner) >> Int64(4)
        dgu_groups = i_groups << Int64(1)
        m_groups = (Int64(m_rows) + Int64(15)) >> Int64(4)
        encode = encode_scale[0]

        alloc = cutlass.memory.SmemAllocator()
        sm_dg = alloc.allocate_tensor(Float32, cute.make_layout(16 * 132), byte_alignment=16) if cutlass.const_expr(self.return_colwise) else None
        sm_du = alloc.allocate_tensor(Float32, cute.make_layout(16 * 132), byte_alignment=16) if cutlass.const_expr(self.return_colwise) else None

        dgv = cute.make_rmem_tensor((16,), Float32)
        duv = cute.make_rmem_tensor((16,), Float32)
        in_bounds = row < Int64(m_rows) and grp_i < i_groups
        if in_bounds:
            gu_off = row * (Int64(inner) << Int64(1))
            da_off = row * Int64(inner)
            col_off = grp_i * Int64(16)
            raw_g = cute.make_rmem_tensor((16,), self.in_dtype)
            raw_u = cute.make_rmem_tensor((16,), self.in_dtype)
            raw_da = cute.make_rmem_tensor((16,), self.in_dtype)
            cute.autovec_copy(cute.make_tensor((gate_up.iterator + gu_off + col_off).align(16), cute.make_layout(16)), raw_g)
            cute.autovec_copy(cute.make_tensor((gate_up.iterator + gu_off + Int64(inner) + col_off).align(16), cute.make_layout(16)), raw_u)
            cute.autovec_copy(cute.make_tensor((grad_act.iterator + da_off + col_off).align(16), cute.make_layout(16)), raw_da)
            gf = cute.make_rmem_tensor((16,), Float32)
            uf = cute.make_rmem_tensor((16,), Float32)
            daf = cute.make_rmem_tensor((16,), Float32)
            gf.store(raw_g.load().to(Float32))
            uf.store(raw_u.load().to(Float32))
            daf.store(raw_da.load().to(Float32))
            for j in cutlass.range_constexpr(16):
                dg, du = swiglu_bwd_scalar(gf[j], uf[j], daf[j], self.clamp_limit)
                dgv[j] = dg
                duv[j] = du
        else:
            dgv.fill(0.0)
            duv.fill(0.0)

        if cutlass.const_expr(self.return_colwise):
            sm_off = local_r * 132 + local_g * 16
            cute.autovec_copy(dgv, cute.make_tensor((sm_dg.iterator + sm_off).align(16), cute.make_layout(16)))
            cute.autovec_copy(duv, cute.make_tensor((sm_du.iterator + sm_off).align(16), cute.make_layout(16)))

        if in_bounds:
            # Pack dG rowwise
            if cutlass.const_expr(self.rht_row):
                rht16_inplace(dgv, self.rht_sign_mask)
                rht16_inplace(duv, self.rht_sign_mask)
            amax_g = cute.math.abs(dgv.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0)
            scale_g, inv_g = _compute_scale_and_inv(amax_g, encode)
            idx_g = row * dgu_groups + grp_i
            if cutlass.const_expr(self.sr):
                r0, r1, r2, r3 = philox4x32_7(
                    (idx_g & Int64(0xFFFFFFFF)).to(Uint32),
                    (idx_g >> Int64(32)).to(Uint32),
                    rng_offset,
                    Uint32(4),
                    rng_seed,
                    0x13579BDF,
                )
                word_g = pack_e2m1_16_sr(dgv, inv_g, r0, r1, r2, r3)
            else:
                word_g = pack_e2m1_16_rn(dgv, inv_g)
            row_packed[idx_g] = word_g
            if cutlass.const_expr(self.swizzle_scales):
                sg_idx = scale_index_f8_128x4(row, grp_i, Int64(dgu_groups_pad))
            else:
                sg_idx = idx_g
            row_scales[sg_idx] = scale_g

            # Pack dU rowwise
            amax_u = cute.math.abs(duv.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0)
            scale_u, inv_u = _compute_scale_and_inv(amax_u, encode)
            grp_u = i_groups + grp_i
            idx_u = row * dgu_groups + grp_u
            if cutlass.const_expr(self.sr):
                r0, r1, r2, r3 = philox4x32_7(
                    (idx_u & Int64(0xFFFFFFFF)).to(Uint32),
                    (idx_u >> Int64(32)).to(Uint32),
                    rng_offset,
                    Uint32(4),
                    rng_seed,
                    0x13579BDF,
                )
                word_u = pack_e2m1_16_sr(duv, inv_u, r0, r1, r2, r3)
            else:
                word_u = pack_e2m1_16_rn(duv, inv_u)
            row_packed[idx_u] = word_u
            if cutlass.const_expr(self.swizzle_scales):
                su_idx = scale_index_f8_128x4(row, grp_u, Int64(dgu_groups_pad))
            else:
                su_idx = idx_u
            row_scales[su_idx] = scale_u

        if cutlass.const_expr(self.return_colwise):
            cute.arch.sync_threads()
            col = ib * Int64(128) + Int64(tid)
            if col < Int64(inner):
                cg = cute.make_rmem_tensor((16,), Float32)
                cu = cute.make_rmem_tensor((16,), Float32)
                for j in cutlass.range_constexpr(16):
                    cg[j] = sm_dg[j * 132 + tid]
                    cu[j] = sm_du[j * 132 + tid]
                if cutlass.const_expr(self.rht_col):
                    rht16_inplace(cg, self.rht_sign_mask)
                    rht16_inplace(cu, self.rht_sign_mask)
                amax_cg = cute.math.abs(cg.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0)
                scale_cg, inv_cg = _compute_scale_and_inv(amax_cg, encode)
                out_cg = col * m_groups + mb
                if cutlass.const_expr(self.sr):
                    r0, r1, r2, r3 = philox4x32_7(
                        (out_cg & Int64(0xFFFFFFFF)).to(Uint32),
                        (out_cg >> Int64(32)).to(Uint32),
                        rng_offset,
                        Uint32(5),
                        rng_seed,
                        0x2468ACE0,
                    )
                    word_cg = pack_e2m1_16_sr(cg, inv_cg, r0, r1, r2, r3)
                else:
                    word_cg = pack_e2m1_16_rn(cg, inv_cg)
                col_packed[out_cg] = word_cg
                if cutlass.const_expr(self.swizzle_scales):
                    scg_idx = scale_index_f8_128x4(col, mb, Int64(m_groups_pad))
                else:
                    scg_idx = out_cg
                col_scales[scg_idx] = scale_cg

                col_u = Int64(inner) + col
                amax_cu = cute.math.abs(cu.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0)
                scale_cu, inv_cu = _compute_scale_and_inv(amax_cu, encode)
                out_cu = col_u * m_groups + mb
                if cutlass.const_expr(self.sr):
                    r0, r1, r2, r3 = philox4x32_7(
                        (out_cu & Int64(0xFFFFFFFF)).to(Uint32),
                        (out_cu >> Int64(32)).to(Uint32),
                        rng_offset,
                        Uint32(5),
                        rng_seed,
                        0x2468ACE0,
                    )
                    word_cu = pack_e2m1_16_sr(cu, inv_cu, r0, r1, r2, r3)
                else:
                    word_cu = pack_e2m1_16_rn(cu, inv_cu)
                col_packed[out_cu] = word_cu
                if cutlass.const_expr(self.swizzle_scales):
                    scu_idx = scale_index_f8_128x4(col_u, mb, Int64(m_groups_pad))
                else:
                    scu_idx = out_cu
                col_scales[scu_idx] = scale_cu

    @cute.jit
    def __call__(
        self,
        gate_up: cute.Tensor,
        grad_act: cute.Tensor,
        encode_scale: cute.Tensor,
        row_packed: cute.Tensor,
        row_scales: cute.Tensor,
        col_packed,
        col_scales,
        m_rows: Int32,
        inner: Int32,
        m_groups_pad: Int32,
        dgu_groups_pad: Int32,
        rng_seed: Uint32,
        rng_offset: Uint32,
        grid_x: Int32,
        grid_y: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            gate_up,
            grad_act,
            encode_scale,
            row_packed,
            row_scales,
            col_packed,
            col_scales,
            m_rows,
            inner,
            m_groups_pad,
            dgu_groups_pad,
            rng_seed,
            rng_offset,
        ).launch(grid=(grid_x, grid_y, 1), block=(128, 1, 1), stream=stream)


@cute.jit
def _warp_max_f32(val: Float32) -> Float32:
    for step in cutlass.range_constexpr(5):
        other = cute.arch.shuffle_sync_bfly(val, offset=16 >> step, mask=-1, mask_and_clamp=31)
        val = cute.math.max(val, other)
    return val


class _FastAmaxScaleKernel:
    """Single-kernel zero-memset 4x-unrolled hardware BF16x2/FP16x2 amax -> [encode_scale, decode_scale]."""

    THREADS = 256
    WARPS = 8

    def __init__(self, *, in_dtype):
        self.in_dtype = in_dtype

    @cute.kernel
    def kernel(self, x: cute.Tensor, scratch: cute.Tensor, scales_out: cute.Tensor, n_groups: Int64):
        tid = cute.arch.thread_idx()[0]
        bid = cute.arch.block_idx()[0]
        lane = tid & 31
        warp = tid >> 5
        sm = cutlass.memory.SmemAllocator().allocate_tensor(Uint32, cute.make_layout(self.WARPS), byte_alignment=16)

        best_f32 = Float32(0.0)
        step = Int64(cute.arch.grid_dim()[0]) * Int64(self.THREADS)
        step2 = step + step
        step3 = step2 + step
        step4 = step2 + step2

        if cutlass.const_expr(self.in_dtype == cutlass.BFloat16):
            n_vec8 = n_groups << Int64(1)
            idx = Int64(bid) * Int64(self.THREADS) + Int64(tid)
            limit4 = n_vec8 - step3
            acc0 = Uint32(0)
            acc1 = Uint32(0)
            acc2 = Uint32(0)
            acc3 = Uint32(0)
            while idx < limit4:
                r0 = cute.make_rmem_tensor((8,), self.in_dtype)
                r1 = cute.make_rmem_tensor((8,), self.in_dtype)
                r2 = cute.make_rmem_tensor((8,), self.in_dtype)
                r3 = cute.make_rmem_tensor((8,), self.in_dtype)
                cute.autovec_copy(cute.make_tensor((x.iterator + idx * Int64(8)).align(16), cute.make_layout(8)), r0)
                cute.autovec_copy(cute.make_tensor((x.iterator + (idx + step) * Int64(8)).align(16), cute.make_layout(8)), r1)
                cute.autovec_copy(cute.make_tensor((x.iterator + (idx + step2) * Int64(8)).align(16), cute.make_layout(8)), r2)
                cute.autovec_copy(cute.make_tensor((x.iterator + (idx + step3) * Int64(8)).align(16), cute.make_layout(8)), r3)
                u0 = cute.recast_tensor(r0, Uint32)
                u1 = cute.recast_tensor(r1, Uint32)
                u2 = cute.recast_tensor(r2, Uint32)
                u3 = cute.recast_tensor(r3, Uint32)
                acc0 = max_abs_bf16x2(acc0, u0[0])
                acc1 = max_abs_bf16x2(acc1, u0[1])
                acc2 = max_abs_bf16x2(acc2, u0[2])
                acc3 = max_abs_bf16x2(acc3, u0[3])
                acc0 = max_abs_bf16x2(acc0, u1[0])
                acc1 = max_abs_bf16x2(acc1, u1[1])
                acc2 = max_abs_bf16x2(acc2, u1[2])
                acc3 = max_abs_bf16x2(acc3, u1[3])
                acc0 = max_abs_bf16x2(acc0, u2[0])
                acc1 = max_abs_bf16x2(acc1, u2[1])
                acc2 = max_abs_bf16x2(acc2, u2[2])
                acc3 = max_abs_bf16x2(acc3, u2[3])
                acc0 = max_abs_bf16x2(acc0, u3[0])
                acc1 = max_abs_bf16x2(acc1, u3[1])
                acc2 = max_abs_bf16x2(acc2, u3[2])
                acc3 = max_abs_bf16x2(acc3, u3[3])
                idx += step4
            while idx < n_vec8:
                r0 = cute.make_rmem_tensor((8,), self.in_dtype)
                cute.autovec_copy(cute.make_tensor((x.iterator + idx * Int64(8)).align(16), cute.make_layout(8)), r0)
                u0 = cute.recast_tensor(r0, Uint32)
                acc0 = max_abs_bf16x2(acc0, u0[0])
                acc1 = max_abs_bf16x2(acc1, u0[1])
                acc2 = max_abs_bf16x2(acc2, u0[2])
                acc3 = max_abs_bf16x2(acc3, u0[3])
                idx += step
            best_f32 = bf16x2_abs_max_to_f32(max_abs_bf16x2(max_abs_bf16x2(acc0, acc1), max_abs_bf16x2(acc2, acc3)))
        elif cutlass.const_expr(self.in_dtype == cutlass.Float16):
            n_vec8 = n_groups << Int64(1)
            idx = Int64(bid) * Int64(self.THREADS) + Int64(tid)
            limit4 = n_vec8 - step3
            acc0 = Uint32(0)
            acc1 = Uint32(0)
            acc2 = Uint32(0)
            acc3 = Uint32(0)
            while idx < limit4:
                r0 = cute.make_rmem_tensor((8,), self.in_dtype)
                r1 = cute.make_rmem_tensor((8,), self.in_dtype)
                r2 = cute.make_rmem_tensor((8,), self.in_dtype)
                r3 = cute.make_rmem_tensor((8,), self.in_dtype)
                cute.autovec_copy(cute.make_tensor((x.iterator + idx * Int64(8)).align(16), cute.make_layout(8)), r0)
                cute.autovec_copy(cute.make_tensor((x.iterator + (idx + step) * Int64(8)).align(16), cute.make_layout(8)), r1)
                cute.autovec_copy(cute.make_tensor((x.iterator + (idx + step2) * Int64(8)).align(16), cute.make_layout(8)), r2)
                cute.autovec_copy(cute.make_tensor((x.iterator + (idx + step3) * Int64(8)).align(16), cute.make_layout(8)), r3)
                u0 = cute.recast_tensor(r0, Uint32)
                u1 = cute.recast_tensor(r1, Uint32)
                u2 = cute.recast_tensor(r2, Uint32)
                u3 = cute.recast_tensor(r3, Uint32)
                acc0 = max_abs_f16x2(acc0, u0[0])
                acc1 = max_abs_f16x2(acc1, u0[1])
                acc2 = max_abs_f16x2(acc2, u0[2])
                acc3 = max_abs_f16x2(acc3, u0[3])
                acc0 = max_abs_f16x2(acc0, u1[0])
                acc1 = max_abs_f16x2(acc1, u1[1])
                acc2 = max_abs_f16x2(acc2, u1[2])
                acc3 = max_abs_f16x2(acc3, u1[3])
                acc0 = max_abs_f16x2(acc0, u2[0])
                acc1 = max_abs_f16x2(acc1, u2[1])
                acc2 = max_abs_f16x2(acc2, u2[2])
                acc3 = max_abs_f16x2(acc3, u2[3])
                acc0 = max_abs_f16x2(acc0, u3[0])
                acc1 = max_abs_f16x2(acc1, u3[1])
                acc2 = max_abs_f16x2(acc2, u3[2])
                acc3 = max_abs_f16x2(acc3, u3[3])
                idx += step4
            while idx < n_vec8:
                r0 = cute.make_rmem_tensor((8,), self.in_dtype)
                cute.autovec_copy(cute.make_tensor((x.iterator + idx * Int64(8)).align(16), cute.make_layout(8)), r0)
                u0 = cute.recast_tensor(r0, Uint32)
                acc0 = max_abs_f16x2(acc0, u0[0])
                acc1 = max_abs_f16x2(acc1, u0[1])
                acc2 = max_abs_f16x2(acc2, u0[2])
                acc3 = max_abs_f16x2(acc3, u0[3])
                idx += step
            best_f32 = f16x2_abs_max_to_f32(max_abs_f16x2(max_abs_f16x2(acc0, acc1), max_abs_f16x2(acc2, acc3)))
        else:
            n_vec4 = n_groups << Int64(2)
            idx = Int64(bid) * Int64(self.THREADS) + Int64(tid)
            limit4 = n_vec4 - step3
            b0 = Float32(0.0)
            b1 = Float32(0.0)
            b2 = Float32(0.0)
            b3 = Float32(0.0)
            while idx < limit4:
                r0 = cute.make_rmem_tensor((4,), Float32)
                r1 = cute.make_rmem_tensor((4,), Float32)
                r2 = cute.make_rmem_tensor((4,), Float32)
                r3 = cute.make_rmem_tensor((4,), Float32)
                cute.autovec_copy(cute.make_tensor((x.iterator + idx * Int64(4)).align(16), cute.make_layout(4)), r0)
                cute.autovec_copy(cute.make_tensor((x.iterator + (idx + step) * Int64(4)).align(16), cute.make_layout(4)), r1)
                cute.autovec_copy(cute.make_tensor((x.iterator + (idx + step2) * Int64(4)).align(16), cute.make_layout(4)), r2)
                cute.autovec_copy(cute.make_tensor((x.iterator + (idx + step3) * Int64(4)).align(16), cute.make_layout(4)), r3)
                b0 = cute.math.max(b0, cute.math.abs(r0.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0))
                b1 = cute.math.max(b1, cute.math.abs(r1.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0))
                b2 = cute.math.max(b2, cute.math.abs(r2.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0))
                b3 = cute.math.max(b3, cute.math.abs(r3.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0))
                idx += step4
            while idx < n_vec4:
                r0 = cute.make_rmem_tensor((4,), Float32)
                cute.autovec_copy(cute.make_tensor((x.iterator + idx * Int64(4)).align(16), cute.make_layout(4)), r0)
                b0 = cute.math.max(b0, cute.math.abs(r0.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0))
                idx += step
            best_f32 = cute.math.max(cute.math.max(b0, b1), cute.math.max(b2, b3))

        w_u32 = redux_max_u32(best_f32.bitcast(Uint32))
        if lane == 0:
            sm[warp] = w_u32
        cute.arch.sync_threads()
        if warp == 0:
            v = sm[lane] if lane < self.WARPS else Uint32(0)
            cta_u32 = redux_max_u32(v)
            if lane == 0:
                scratch_addr = scratch.iterator.toint()
                atomic_max_u32_addr(scratch_addr, cta_u32)
                prior = atomic_add_u32_acq_rel_addr(scratch_addr + Int64(4), Uint32(1))
                if prior == Uint32(cute.arch.grid_dim()[0] - 1):
                    final_u32 = ld_u32_relaxed_gpu_addr(scratch_addr)
                    final_amax = cute.math.max(final_u32.bitcast(Float32), Float32(1e-12))
                    scales_out[0] = Float32(2688.0) / final_amax
                    scales_out[1] = final_amax / Float32(2688.0)
                    st_u32_relaxed_gpu_addr(scratch_addr, Uint32(0))
                    st_u32_relaxed_gpu_addr(scratch_addr + Int64(4), Uint32(0))

    @cute.jit
    def __call__(self, x: cute.Tensor, scratch: cute.Tensor, scales_out: cute.Tensor, n_groups: Int64, grid_x: Int32, stream: cuda.CUstream):
        self.kernel(x, scratch, scales_out, n_groups).launch(grid=(grid_x, 1, 1), block=(self.THREADS, 1, 1), stream=stream)


class _AutoRowwiseQuantLaunch:
    """Single-call fused launcher: hardware BF16x2/FP16x2 amax -> rowwise NVFP4 quantize."""

    def __init__(self, *, in_dtype, stochastic_rounding: bool, rht: bool, rht_sign_mask: int, swizzle_scales: bool):
        self.amax = _FastAmaxScaleKernel(in_dtype=in_dtype)
        self.quant = _Nvfp4RowwiseQuantKernel(
            in_dtype=in_dtype,
            stochastic_rounding=stochastic_rounding,
            rht=rht,
            rht_sign_mask=rht_sign_mask,
            swizzle_scales=swizzle_scales,
        )

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        scratch: cute.Tensor,
        scales_out: cute.Tensor,
        packed: cute.Tensor,
        scales: cute.Tensor,
        n_groups: Int64,
        amax_grid_x: Int32,
        m_rows: Int32,
        k_groups: Int32,
        k_groups_pad: Int32,
        rng_seed: Uint32,
        rng_offset: Uint32,
        quant_grid_x: Int32,
        stream: cuda.CUstream,
    ):
        self.amax.kernel(x, scratch, scales_out, n_groups).launch(grid=(amax_grid_x, 1, 1), block=(self.amax.THREADS, 1, 1), stream=stream)
        self.quant.kernel(x, scales_out, packed, scales, m_rows, k_groups, k_groups_pad, rng_seed, rng_offset).launch(
            grid=(quant_grid_x, 1, 1), block=(256, 1, 1), stream=stream
        )


class _AutoDualQuantLaunch:
    """Single-call fused launcher: hardware BF16x2/FP16x2 amax -> 128x128 dual row+col NVFP4 quantize."""

    def __init__(self, *, in_dtype, stochastic_rounding: bool, rht_row: bool, rht_col: bool, rht_sign_mask: int, swizzle_scales: bool):
        self.amax = _FastAmaxScaleKernel(in_dtype=in_dtype)
        self.quant = _Nvfp4DualQuantKernel(
            in_dtype=in_dtype,
            stochastic_rounding=stochastic_rounding,
            rht_row=rht_row,
            rht_col=rht_col,
            rht_sign_mask=rht_sign_mask,
            swizzle_scales=swizzle_scales,
        )

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        scratch: cute.Tensor,
        scales_out: cute.Tensor,
        row_packed: cute.Tensor,
        row_scales: cute.Tensor,
        col_packed: cute.Tensor,
        col_scales: cute.Tensor,
        n_groups: Int64,
        amax_grid_x: Int32,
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
        self.amax.kernel(x, scratch, scales_out, n_groups).launch(grid=(amax_grid_x, 1, 1), block=(self.amax.THREADS, 1, 1), stream=stream)
        self.quant.kernel(
            x, scales_out, row_packed, row_scales, col_packed, col_scales, m_rows, k_cols, m_groups_pad, k_groups_pad, rng_seed, rng_offset
        ).launch(grid=(grid_x, grid_y, 1), block=(256, 1, 1), stream=stream)


class _AutoWeight2DQuantLaunch:
    """Single-call fused launcher: hardware BF16x2/FP16x2 amax -> 128x128 2D W/W^T NVFP4 quantize."""

    def __init__(
        self,
        *,
        in_dtype,
        return_transpose: bool,
        swizzle_w_scales: bool,
        swizzle_wt_scales: bool,
        gate_up_interleave: bool = False,
    ):
        self.amax = _FastAmaxScaleKernel(in_dtype=in_dtype)
        self.quant = _Nvfp4Weight2DQuantKernel(
            in_dtype=in_dtype,
            return_transpose=return_transpose,
            swizzle_w_scales=swizzle_w_scales,
            swizzle_wt_scales=swizzle_wt_scales,
            gate_up_interleave=gate_up_interleave,
        )

    @cute.jit
    def __call__(
        self,
        w: cute.Tensor,
        scratch: cute.Tensor,
        scales_out: cute.Tensor,
        w_packed: cute.Tensor,
        w_scales: cute.Tensor,
        wt_packed,
        wt_scales,
        n_groups: Int64,
        amax_grid_x: Int32,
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
        self.amax.kernel(w, scratch, scales_out, n_groups).launch(grid=(amax_grid_x, 1, 1), block=(self.amax.THREADS, 1, 1), stream=stream)
        self.quant.kernel(
            w, scales_out, w_packed, w_scales, wt_packed, wt_scales, n_rows, k_cols, n_groups_pad, k_groups_pad, w_sf_stride_e, wt_sf_stride_e
        ).launch(grid=(grid_x, grid_y, grid_z), block=(256, 1, 1), stream=stream)


_COMPILE_CACHE = {}


def compile_amax_scale(*, torch_dtype, use_env_stream: bool = False):
    key = ("amax_scale", torch_dtype, use_env_stream)
    fn = _COMPILE_CACHE.get(key)
    if fn is None:
        in_dt = _cutlass_in_dtype(torch_dtype)
        kern = _FastAmaxScaleKernel(in_dtype=in_dt)
        fn = cute.compile(
            kern,
            _flat_fake(in_dt, cute.sym_int64(), align=16),
            _flat_fake(Int32, 2, align=8),
            _flat_fake(Float32, 2, align=8),
            Int64(0),
            Int32(1),
            make_fake_stream(use_tvm_ffi_env_stream=use_env_stream),
            options="--enable-tvm-ffi",
        )
        _COMPILE_CACHE[key] = fn
    return fn


def compile_rowwise_quant(*, torch_dtype, stochastic_rounding: bool, rht: bool, rht_sign_mask: int, swizzle_scales: bool, use_env_stream: bool = False):
    key = ("rowwise", torch_dtype, stochastic_rounding, rht, rht_sign_mask, swizzle_scales, use_env_stream)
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
            make_fake_stream(use_tvm_ffi_env_stream=use_env_stream),
            options="--enable-tvm-ffi",
        )
        _COMPILE_CACHE[key] = fn
    return fn


def compile_auto_rowwise_quant(*, torch_dtype, stochastic_rounding: bool, rht: bool, rht_sign_mask: int, swizzle_scales: bool, use_env_stream: bool = False):
    key = ("auto_rowwise", torch_dtype, stochastic_rounding, rht, rht_sign_mask, swizzle_scales, use_env_stream)
    fn = _COMPILE_CACHE.get(key)
    if fn is None:
        in_dt = _cutlass_in_dtype(torch_dtype)
        kern = _AutoRowwiseQuantLaunch(
            in_dtype=in_dt,
            stochastic_rounding=stochastic_rounding,
            rht=rht,
            rht_sign_mask=rht_sign_mask,
            swizzle_scales=swizzle_scales,
        )
        fn = cute.compile(
            kern,
            _flat_fake(in_dt, cute.sym_int64(), align=16),
            _flat_fake(Int32, 2, align=8),
            _flat_fake(Float32, 2, align=8),
            _flat_fake(Int64, cute.sym_int64(), align=16),
            _flat_fake(cutlass.Float8E4M3FN, cute.sym_int64(), align=16),
            Int64(0),
            Int32(1),
            Int32(0),
            Int32(0),
            Int32(0),
            Uint32(0),
            Uint32(0),
            Int32(1),
            make_fake_stream(use_tvm_ffi_env_stream=use_env_stream),
            options="--enable-tvm-ffi",
        )
        _COMPILE_CACHE[key] = fn
    return fn


def compile_dual_quant(
    *, torch_dtype, stochastic_rounding: bool, rht_row: bool, rht_col: bool, rht_sign_mask: int, swizzle_scales: bool, use_env_stream: bool = False
):
    key = ("dual", torch_dtype, stochastic_rounding, rht_row, rht_col, rht_sign_mask, swizzle_scales, use_env_stream)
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
            make_fake_stream(use_tvm_ffi_env_stream=use_env_stream),
            options="--enable-tvm-ffi",
        )
        _COMPILE_CACHE[key] = fn
    return fn


def compile_auto_dual_quant(
    *, torch_dtype, stochastic_rounding: bool, rht_row: bool, rht_col: bool, rht_sign_mask: int, swizzle_scales: bool, use_env_stream: bool = False
):
    key = ("auto_dual", torch_dtype, stochastic_rounding, rht_row, rht_col, rht_sign_mask, swizzle_scales, use_env_stream)
    fn = _COMPILE_CACHE.get(key)
    if fn is None:
        in_dt = _cutlass_in_dtype(torch_dtype)
        kern = _AutoDualQuantLaunch(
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
            _flat_fake(Int32, 2, align=8),
            _flat_fake(Float32, 2, align=8),
            _flat_fake(Int64, cute.sym_int64(), align=16),
            _flat_fake(cutlass.Float8E4M3FN, cute.sym_int64(), align=16),
            _flat_fake(Int64, cute.sym_int64(), align=16),
            _flat_fake(cutlass.Float8E4M3FN, cute.sym_int64(), align=16),
            Int64(0),
            Int32(1),
            Int32(0),
            Int32(0),
            Int32(0),
            Int32(0),
            Uint32(0),
            Uint32(0),
            Int32(1),
            Int32(1),
            make_fake_stream(use_tvm_ffi_env_stream=use_env_stream),
            options="--enable-tvm-ffi",
        )
        _COMPILE_CACHE[key] = fn
    return fn


def compile_weight_2d_quant(
    *,
    torch_dtype,
    return_transpose: bool,
    swizzle_scales: bool,
    swizzle_transpose_scales: bool | None = None,
    gate_up_interleave: bool = False,
    use_env_stream: bool = False,
):
    swz_wt = swizzle_scales if swizzle_transpose_scales is None else bool(swizzle_transpose_scales)
    key = ("weight2d", torch_dtype, return_transpose, swizzle_scales, swz_wt, gate_up_interleave, use_env_stream)
    fn = _COMPILE_CACHE.get(key)
    if fn is None:
        in_dt = _cutlass_in_dtype(torch_dtype)
        kern = _Nvfp4Weight2DQuantKernel(
            in_dtype=in_dt,
            return_transpose=return_transpose,
            swizzle_w_scales=swizzle_scales,
            swizzle_wt_scales=swz_wt,
            gate_up_interleave=gate_up_interleave,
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
            make_fake_stream(use_tvm_ffi_env_stream=use_env_stream),
            options="--enable-tvm-ffi",
        )
        _COMPILE_CACHE[key] = fn
    return fn


def compile_auto_weight_2d_quant(
    *,
    torch_dtype,
    return_transpose: bool,
    swizzle_scales: bool,
    swizzle_transpose_scales: bool | None = None,
    gate_up_interleave: bool = False,
    use_env_stream: bool = False,
):
    swz_wt = swizzle_scales if swizzle_transpose_scales is None else bool(swizzle_transpose_scales)
    key = ("auto_weight2d", torch_dtype, return_transpose, swizzle_scales, swz_wt, gate_up_interleave, use_env_stream)
    fn = _COMPILE_CACHE.get(key)
    if fn is None:
        in_dt = _cutlass_in_dtype(torch_dtype)
        kern = _AutoWeight2DQuantLaunch(
            in_dtype=in_dt,
            return_transpose=return_transpose,
            swizzle_w_scales=swizzle_scales,
            swizzle_wt_scales=swz_wt,
            gate_up_interleave=gate_up_interleave,
        )
        fn = cute.compile(
            kern,
            _flat_fake(in_dt, cute.sym_int64(), align=16),
            _flat_fake(Int32, 2, align=8),
            _flat_fake(Float32, 2, align=8),
            _flat_fake(Int64, cute.sym_int64(), align=16),
            _flat_fake(cutlass.Float8E4M3FN, cute.sym_int64(), align=16),
            _flat_fake(Int64, cute.sym_int64(), align=16) if return_transpose else None,
            _flat_fake(cutlass.Float8E4M3FN, cute.sym_int64(), align=16) if return_transpose else None,
            Int64(0),
            Int32(1),
            Int32(0),
            Int32(0),
            Int32(0),
            Int32(0),
            Int64(0),
            Int64(0),
            Int32(1),
            Int32(1),
            Int32(1),
            make_fake_stream(use_tvm_ffi_env_stream=use_env_stream),
            options="--enable-tvm-ffi",
        )
        _COMPILE_CACHE[key] = fn
    return fn


def compile_rmsnorm_rht_nvfp4(
    *,
    torch_dtype,
    rht: bool,
    rht_sign_mask: int,
    stochastic_rounding: bool,
    swizzle_scales: bool,
    has_residual: bool = False,
    return_rstd: bool = False,
):
    key = ("rmsnorm_rht_nvfp4", torch_dtype, rht, rht_sign_mask, stochastic_rounding, swizzle_scales, has_residual, return_rstd)
    fn = _COMPILE_CACHE.get(key)
    if fn is None:
        in_dt = _cutlass_in_dtype(torch_dtype)
        kern = _RmsNormRhtNvfp4QuantKernel(
            in_dtype=in_dt,
            rht=rht,
            rht_sign_mask=rht_sign_mask,
            stochastic_rounding=stochastic_rounding,
            swizzle_scales=swizzle_scales,
            has_residual=has_residual,
            return_rstd=return_rstd,
        )
        fn = cute.compile(
            kern,
            _flat_fake(in_dt, cute.sym_int64(), align=16),
            _flat_fake(in_dt, cute.sym_int64(), align=16),
            _flat_fake(Float32, 1, align=4),
            _flat_fake(Int64, cute.sym_int64(), align=16),
            _flat_fake(cutlass.Float8E4M3FN, cute.sym_int64(), align=16),
            _flat_fake(in_dt, cute.sym_int64(), align=16) if has_residual else None,
            _flat_fake(in_dt, cute.sym_int64(), align=16) if has_residual else None,
            _flat_fake(Float32, cute.sym_int64(), align=4) if return_rstd else None,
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


def compile_rmsnorm_dual_nvfp4(
    *,
    torch_dtype,
    rht_row: bool,
    rht_col: bool,
    rht_sign_mask: int,
    stochastic_rounding: bool,
    swizzle_scales: bool,
    has_residual: bool,
):
    key = ("rmsnorm_dual_nvfp4", torch_dtype, rht_row, rht_col, rht_sign_mask, stochastic_rounding, swizzle_scales, has_residual)
    fn = _COMPILE_CACHE.get(key)
    if fn is None:
        in_dt = _cutlass_in_dtype(torch_dtype)
        kern = _RmsNormDualNvfp4QuantKernel(
            in_dtype=in_dt,
            rht_row=rht_row,
            rht_col=rht_col,
            rht_sign_mask=rht_sign_mask,
            stochastic_rounding=stochastic_rounding,
            swizzle_scales=swizzle_scales,
            has_residual=has_residual,
        )
        fn = cute.compile(
            kern,
            _flat_fake(in_dt, cute.sym_int64(), align=16),
            _flat_fake(in_dt, cute.sym_int64(), align=16),
            _flat_fake(Float32, 1, align=4),
            _flat_fake(Int64, cute.sym_int64(), align=16),
            _flat_fake(cutlass.Float8E4M3FN, cute.sym_int64(), align=16),
            _flat_fake(Int64, cute.sym_int64(), align=16),
            _flat_fake(cutlass.Float8E4M3FN, cute.sym_int64(), align=16),
            _flat_fake(in_dt, cute.sym_int64(), align=16) if has_residual else None,
            _flat_fake(in_dt, cute.sym_int64(), align=16) if has_residual else None,
            _flat_fake(Float32, cute.sym_int64(), align=4),
            Int32(0),
            Int32(0),
            Int32(0),
            Int32(0),
            Float32(1e-5),
            Uint32(0),
            Uint32(0),
            Int32(1),
            Int32(1),
            Int32(1),
            make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )
        _COMPILE_CACHE[key] = fn
    return fn


def compile_fused_adamw_weight_2d(
    *,
    grad_torch_dtype,
    return_transpose: bool,
    swizzle_w_scales: bool,
    swizzle_wt_scales: bool,
    gate_up_interleave: bool,
    collect_amax: bool,
):
    key = ("adamw_w2d", grad_torch_dtype, return_transpose, swizzle_w_scales, swizzle_wt_scales, gate_up_interleave, collect_amax)
    fn = _COMPILE_CACHE.get(key)
    if fn is None:
        g_dt = _cutlass_in_dtype(grad_torch_dtype)
        kern = _FusedAdamWNvfp4Weight2DKernel(
            grad_dtype=g_dt,
            return_transpose=return_transpose,
            swizzle_w_scales=swizzle_w_scales,
            swizzle_wt_scales=swizzle_wt_scales,
            gate_up_interleave=gate_up_interleave,
            collect_amax=collect_amax,
        )
        fn = cute.compile(
            kern,
            _flat_fake(Float32, cute.sym_int64(), align=16),
            _flat_fake(g_dt, cute.sym_int64(), align=8),
            _flat_fake(Float32, cute.sym_int64(), align=16),
            _flat_fake(Float32, cute.sym_int64(), align=16),
            _flat_fake(Float32, 1, align=4),
            _flat_fake(Int64, cute.sym_int64(), align=16),
            _flat_fake(cutlass.Float8E4M3FN, cute.sym_int64(), align=16),
            _flat_fake(Int64, cute.sym_int64(), align=16) if return_transpose else None,
            _flat_fake(cutlass.Float8E4M3FN, cute.sym_int64(), align=16) if return_transpose else None,
            _flat_fake(Float32, 1, align=4) if collect_amax else None,
            Int32(0),
            Int32(0),
            Int32(0),
            Int32(0),
            Int64(0),
            Int64(0),
            Float32(0.9),
            Float32(0.1),
            Float32(0.999),
            Float32(0.001),
            Float32(1e-4),
            Float32(1.0),
            Float32(1.0),
            Float32(1e-8),
            Float32(1.0),
            Int32(1),
            Int32(1),
            Int32(1),
            make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )
        _COMPILE_CACHE[key] = fn
    return fn


def compile_swiglu_nvfp4(
    *,
    torch_dtype,
    clamp_limit,
    rht_row: bool,
    rht_col: bool,
    rht_sign_mask: int,
    return_colwise: bool,
    swizzle_scales: bool,
):
    key = ("swiglu_nvfp4", torch_dtype, clamp_limit, rht_row, rht_col, rht_sign_mask, return_colwise, swizzle_scales)
    fn = _COMPILE_CACHE.get(key)
    if fn is None:
        in_dt = _cutlass_in_dtype(torch_dtype)
        kern = _SwiGLUNvfp4QuantKernel(
            in_dtype=in_dt,
            clamp_limit=clamp_limit,
            rht_row=rht_row,
            rht_col=rht_col,
            rht_sign_mask=rht_sign_mask,
            return_colwise=return_colwise,
            swizzle_scales=swizzle_scales,
        )
        fn = cute.compile(
            kern,
            _flat_fake(in_dt, cute.sym_int64(), align=16),
            _flat_fake(Float32, 1, align=4),
            _flat_fake(Int64, cute.sym_int64(), align=16),
            _flat_fake(cutlass.Float8E4M3FN, cute.sym_int64(), align=16),
            _flat_fake(Int64, cute.sym_int64(), align=16) if return_colwise else None,
            _flat_fake(cutlass.Float8E4M3FN, cute.sym_int64(), align=16) if return_colwise else None,
            Int32(0),
            Int32(0),
            Int32(0),
            Int32(0),
            Int32(1),
            Int32(1),
            make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )
        _COMPILE_CACHE[key] = fn
    return fn


def compile_swiglu_bwd_nvfp4(
    *,
    torch_dtype,
    clamp_limit,
    stochastic_rounding: bool,
    rht_row: bool,
    rht_col: bool,
    rht_sign_mask: int,
    return_colwise: bool,
    swizzle_scales: bool,
):
    key = ("swiglu_bwd_nvfp4", torch_dtype, clamp_limit, stochastic_rounding, rht_row, rht_col, rht_sign_mask, return_colwise, swizzle_scales)
    fn = _COMPILE_CACHE.get(key)
    if fn is None:
        in_dt = _cutlass_in_dtype(torch_dtype)
        kern = _SwiGLUBwdNvfp4QuantKernel(
            in_dtype=in_dt,
            clamp_limit=clamp_limit,
            stochastic_rounding=stochastic_rounding,
            rht_row=rht_row,
            rht_col=rht_col,
            rht_sign_mask=rht_sign_mask,
            return_colwise=return_colwise,
            swizzle_scales=swizzle_scales,
        )
        fn = cute.compile(
            kern,
            _flat_fake(in_dt, cute.sym_int64(), align=16),
            _flat_fake(in_dt, cute.sym_int64(), align=16),
            _flat_fake(Float32, 1, align=4),
            _flat_fake(Int64, cute.sym_int64(), align=16),
            _flat_fake(cutlass.Float8E4M3FN, cute.sym_int64(), align=16),
            _flat_fake(Int64, cute.sym_int64(), align=16) if return_colwise else None,
            _flat_fake(cutlass.Float8E4M3FN, cute.sym_int64(), align=16) if return_colwise else None,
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
