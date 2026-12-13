# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared SM100 CuTeDSL primitives for NVFP4 training (hardware SR, Philox RNG, 16-pt RHT)."""

from __future__ import annotations

import cutlass
from cutlass import cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Float32, Int64, T, Uint16, Uint32, Uint64, dsl_user_op

DEFAULT_RHT_SIGN_MASK = 0xB4D2


@dsl_user_op
def cvt_rs_e2m1x4(v3, v2, v1, v0, rbits, *, loc=None, ip=None) -> Uint16:
    """SM100 hardware stochastic-rounding FP32x4 -> packed E2M1x4 (16 bits).

    PTX places the 4th float operand (`v0`) in the lowest nibble [3:0] and the
    1st float operand (`v3`) in the highest nibble [15:12], so passing
    ``(v3, v2, v1, v0)`` yields sequential little-endian memory order.
    """
    res = llvm.inline_asm(
        T.i16(),
        [
            Float32(v3).ir_value(loc=loc, ip=ip),
            Float32(v2).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
            Float32(v0).ir_value(loc=loc, ip=ip),
            Uint32(rbits).ir_value(loc=loc, ip=ip),
        ],
        "cvt.rs.satfinite.e2m1x4.f32 $0, {$1, $2, $3, $4}, $5;",
        "=h,f,f,f,f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return Uint16(res)


@dsl_user_op
def mulhi_u32(a, b, *, loc=None, ip=None) -> Uint32:
    """Unsigned 32x32 -> high 32 bits (`mul.hi.u32`)."""
    res = llvm.inline_asm(
        T.i32(),
        [Uint32(a).ir_value(loc=loc, ip=ip), Uint32(b).ir_value(loc=loc, ip=ip)],
        "mul.hi.u32 $0, $1, $2;",
        "=r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return Uint32(res)


@cute.jit
def philox4x32_7(c0: Uint32, c1: Uint32, c2: Uint32, c3: Uint32, k0: Uint32, k1_const: cutlass.Constexpr):
    """7-round Philox4x32 counter-based PRNG returning 4 independent Uint32 words (128 bits)."""
    M0 = Uint32(0xD2511F53)
    M1 = Uint32(0xCD9E8D57)
    x0, x1, x2, x3 = c0, c1, c2, c3
    for r_idx in cutlass.range_constexpr(7):
        hi0 = mulhi_u32(M0, x0)
        lo0 = M0 * x0
        hi1 = mulhi_u32(M1, x2)
        lo1 = M1 * x2
        nx0 = hi1 ^ x1 ^ (k0 + Uint32((r_idx * 0x9E3779B9) & 0xFFFFFFFF))
        nx1 = lo1
        nx2 = hi0 ^ x3 ^ Uint32((k1_const + r_idx * 0xBB67AE85) & 0xFFFFFFFF)
        nx3 = lo0
        x0, x1, x2, x3 = nx0, nx1, nx2, nx3
    return x0, x1, x2, x3


@cute.jit
def pack_e2m1_16_sr(values, inv: Float32, r0: Uint32, r1: Uint32, r2: Uint32, r3: Uint32) -> Int64:
    """Scale 16 FP32 values by `inv` and stochastically round to one Int64 packed E2M1x16 word."""
    s = cute.make_rmem_tensor((16,), Float32)
    for i in cutlass.range_constexpr(0, 16, 2):
        s[i], s[i + 1] = cute.arch.mul_packed_f32x2((values[i], values[i + 1]), (inv, inv), rnd="rn", ftz=False)
    h0 = cvt_rs_e2m1x4(s[3], s[2], s[1], s[0], r0).to(Uint64)
    h1 = cvt_rs_e2m1x4(s[7], s[6], s[5], s[4], r1).to(Uint64)
    h2 = cvt_rs_e2m1x4(s[11], s[10], s[9], s[8], r2).to(Uint64)
    h3 = cvt_rs_e2m1x4(s[15], s[14], s[13], s[12], r3).to(Uint64)
    word = h0 | (h1 << Uint64(16)) | (h2 << Uint64(32)) | (h3 << Uint64(48))
    return word.bitcast(Int64)


@cute.jit
def pack_e2m1_16_rn(values, inv: Float32) -> Int64:
    """Scale 16 FP32 values by `inv` and round-to-nearest-even to one Int64 packed E2M1x16 word."""
    s = cute.make_rmem_tensor((16,), Float32)
    for i in cutlass.range_constexpr(0, 16, 2):
        s[i], s[i + 1] = cute.arch.mul_packed_f32x2((values[i], values[i + 1]), (inv, inv), rnd="rn", ftz=False)
    packed = cute.make_rmem_tensor((16,), cutlass.Float4E2M1FN)
    packed.store(s.load().to(cutlass.Float4E2M1FN))
    return cute.recast_tensor(packed, Int64)[0]


@cute.jit
def rht16_inplace(values, sign_mask: cutlass.Constexpr):
    """In-register orthogonal 16-point Random Hadamard Transform: v <- (1/4) * H_16 * diag(s) * v.

    Since Q = (1/4) * H_16 * diag(s) is orthogonal (Q^T Q = Q Q^T = I_16),
    applying this identically to both GEMM reduction operands preserves inner products:
    (A Q^T)(B Q^T)^T = A B^T.
    """
    for i in cutlass.range_constexpr(16):
        if cutlass.const_expr((sign_mask >> i) & 1):
            values[i] = -values[i]
    # Stage 1 (stride 1)
    for base in cutlass.range_constexpr(0, 16, 2):
        a, b = values[base], values[base + 1]
        values[base] = a + b
        values[base + 1] = a - b
    # Stage 2 (stride 2)
    for base in cutlass.range_constexpr(0, 16, 4):
        for j in cutlass.range_constexpr(2):
            a, b = values[base + j], values[base + j + 2]
            values[base + j] = a + b
            values[base + j + 2] = a - b
    # Stage 3 (stride 4)
    for base in cutlass.range_constexpr(0, 16, 8):
        for j in cutlass.range_constexpr(4):
            a, b = values[base + j], values[base + j + 4]
            values[base + j] = a + b
            values[base + j + 4] = a - b
    # Stage 4 (stride 8) + 1/sqrt(16) = 0.25 normalization
    quarter = Float32(0.25)
    for j in cutlass.range_constexpr(8):
        a, b = values[j], values[j + 8]
        values[j] = (a + b) * quarter
        values[j + 8] = (a - b) * quarter


@cute.jit
def scale_index_f8_128x4(row: Int64, group: Int64, groups_per_row_padded: Int64) -> Int64:
    """F8_128x4 swizzled byte offset for logical [row, group]."""
    scale_block = (row >> Int64(7)) * (groups_per_row_padded >> Int64(2)) + (group >> Int64(2))
    return scale_block * Int64(512) + (row & Int64(31)) * Int64(16) + ((row & Int64(127)) >> Int64(5)) * Int64(4) + (group & Int64(3))


@dsl_user_op
def atomic_max_u32_addr(addr_i64, val, *, loc=None, ip=None) -> None:
    """Global-memory relaxed unsigned 32-bit atomic max (exact for non-negative IEEE-754 FP32 bit patterns)."""
    llvm.inline_asm(
        None,
        [Int64(addr_i64).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 %old; atom.relaxed.gpu.global.max.u32 %old, [$0], $1; }",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@cute.jit
def swiglu_fwd_scalar(g: Float32, u: Float32, limit: cutlass.Constexpr) -> Float32:
    """SwiGLU forward: silu(g) * u with optional symmetric clamp."""
    if cutlass.const_expr(limit is not None):
        g = cute.math.min(g, Float32(limit))
        u = cute.math.max(cute.math.min(u, Float32(limit)), Float32(-limit))
    sig = cute.arch.rcp_approx(Float32(1.0) + cute.math.exp2(g * Float32(-1.4426950408889634), fastmath=True))
    return (u * g) * sig


@cute.jit
def swiglu_bwd_scalar(g: Float32, u: Float32, da: Float32, limit: cutlass.Constexpr):
    """SwiGLU backward: returns (dG, dU) with optional symmetric clamp."""
    gc = g
    uc = u
    if cutlass.const_expr(limit is not None):
        gc = cute.math.min(g, Float32(limit))
        uc = cute.math.max(cute.math.min(u, Float32(limit)), Float32(-limit))
    sig = cute.arch.rcp_approx(Float32(1.0) + cute.math.exp2(gc * Float32(-1.4426950408889634), fastmath=True))
    silu = gc * sig
    dg = (da * uc) * (sig + silu * (Float32(1.0) - sig))
    du = da * silu
    if cutlass.const_expr(limit is not None):
        if g >= Float32(limit):
            dg = Float32(0.0)
        if cute.math.abs(u) >= Float32(limit):
            du = Float32(0.0)
    return dg, du
