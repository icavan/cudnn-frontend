# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate both native W4A8 orientations directly from one master-weight tile."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint8, Uint16
from cutlass.cute.arch.nvvm_wrappers import inline_ptx


@cute.jit
def _scale(amax: Float32):
    # Match MXFP4's upward E8M0 rounding, including code 0 (2**-127).
    raw = amax * Float32(1.0 / 6.0)
    bits = inline_ptx("cvt.rp.satfinite.ue8m0x2.f32 $0, $1, $1;", write_only_types=[Uint16], read_only_args=[raw])
    exponent = Int32(bits) & 255
    reciprocal = ((254 - exponent) << 23).bitcast(Float32)
    if exponent == 254:
        reciprocal = Int32(0x00400000).bitcast(Float32)
    return exponent.to(Uint8), reciprocal


@cute.jit
def _pack4(a: Float32, b: Float32, c: Float32, d: Float32):
    return inline_ptx(
        "{ .reg .b8 x, y; cvt.rn.satfinite.e2m1x2.f32 x, $2, $1; cvt.rn.satfinite.e2m1x2.f32 y, $4, $3; mov.b16 $0, {x, y}; }",
        write_only_types=[Uint16],
        read_only_args=[a, b, c, d],
    )


@cute.jit
def _sf_offset(channel, block, width):
    # Native [N/128, K/128, 32, 4, 4] scale atom, K in logical elements.
    atom = Int64(channel // 128) * (width // 128) + block // 4
    return atom * 512 + (channel % 32) * 16 + (channel % 128) // 32 * 4 + block % 4


class W4A8QuantizeKernel:
    """One warp per 32x32 tile. Each lane owns eight rows by four columns."""

    def __init__(self, interleave: bool):
        self.interleave = interleave

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        w: cute.Pointer,
        sf: cute.Pointer,
        wt: cute.Pointer,
        sft: cute.Pointer,
        experts: Int32,
        rows: Int32,
        cols: Int32,
        stream: cuda.CUstream,
    ):
        self._kernel(x, w, sf, wt, sft, rows, cols).launch(grid=[cols // 128, rows // 32, experts], block=[128, 1, 1], stream=stream)

    @cute.kernel
    def _kernel(self, x: cute.Pointer, w: cute.Pointer, sf: cute.Pointer, wt: cute.Pointer, sft: cute.Pointer, rows: Int32, cols: Int32):
        bx, by, expert = cute.arch.block_idx()
        tid = cute.arch.thread_idx()[0]
        lane = tid % 32
        col_block = bx * 4 + tid // 32
        col = col_block * 32 + lane % 8 * 4
        row = by * 32 + lane // 8 * 8
        dest_block = by
        if cutlass.const_expr(self.interleave):
            # Logical [gate | up] -> alternating 32-channel strips.
            half = rows // 64
            dest_block = by % half * 2 + by // half
        dest_row = dest_block * 32 + lane // 8 * 8
        base = Int64(expert) * rows * cols
        values = cute.make_rmem_tensor((8, 4), Float32)
        for i in cutlass.range_constexpr(8):
            vec = cute.make_tensor(x + (base + Int64(row + i) * cols + col), cute.make_layout(4))
            for j in cutlass.range_constexpr(4):
                values[i, j] = Float32(vec[j])

        for i in cutlass.range_constexpr(8):
            amax = Float32(0)
            for j in cutlass.range_constexpr(4):
                v = values[i, j]
                amax = cute.arch.fmax(amax, cute.arch.fmax(v, -v))
            amax = cute.arch.warp_reduction_max(amax, threads_in_group=8)
            scale, inv = _scale(amax)
            if lane % 8 == 0:
                (sf + base // 32 + _sf_offset(dest_row + i, col_block, cols)).store(scale)
            packed = _pack4(values[i, 0] * inv, values[i, 1] * inv, values[i, 2] * inv, values[i, 3] * inv)
            (w + base // 4 + Int64(dest_row + i) * (cols // 4) + col // 4).store(packed)

        # Independent column maxima from the same unrounded values. Lanes
        # separated by 8 and 16 hold the other rows for these four columns.
        for j in cutlass.range_constexpr(4):
            amax = Float32(0)
            for i in cutlass.range_constexpr(8):
                v = values[i, j]
                amax = cute.arch.fmax(amax, cute.arch.fmax(v, -v))
            for delta in cutlass.range_constexpr(2):
                amax = cute.arch.fmax(amax, cute.arch.shuffle_sync(amax, lane ^ (8 << delta)))
            scale, inv = _scale(amax)
            if lane < 8:
                (sft + base // 32 + _sf_offset(col + j, dest_block, rows)).store(scale)
            for part in cutlass.range_constexpr(2):
                start = part * 4
                packed = _pack4(values[start, j] * inv, values[start + 1, j] * inv, values[start + 2, j] * inv, values[start + 3, j] * inv)
                (wt + base // 4 + Int64(col + j) * (rows // 4) + dest_row // 4 + part).store(packed)
