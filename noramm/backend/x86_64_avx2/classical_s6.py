"""
Self-Contained Dual-ABI (Win64 & Linux SysV) AVX2+FMA3 S6 Classical Non-Restoring Kernel Pool.

Ports all 8 S6 classical-structure non-restoring assembly emitters cleanly with:
  - ZERO external dependencies outside noramm/
  - Dual win64 / sysv ABI compliance via abi.py (NO xmm6..15 saves on SysV, .rodata/.type/.size/.note.GNU-stack)
  - Arbitrary 2D matrix shape (orig_m, orig_n) via clean auto-padding + metadata tracking
  - Batched execution support (batch >= 1) via shared zero-duplicate-weight {symbol}_batch(X, Y, batch) entry point
  - Unaligned-safe vmovups user I/O loads/stores
  - Strict non-restoring audit compliance (0 .incbin, 0 malloc/memcpy, vzeroupper before ret)

Kernels (8):
  1. e6_algebraic_compose       (Low-rank & Logic x Logic algebraic contraction)
  2. e4_dynamic_sparse_outlier  (Block-sparse F16C + sparse direct immediate FMA + dynamic input skip)
  3. n23_bi_yssr_ssm            (xmm8-pinned zero-STLF bidirectional state-space + lossless 8x8 diag)
  4. n21_sr_smc                 (1-line systolic vpalignr shift-ring diagonal cascade)
  5. n01_pm_alias_col2          (Zero-unpack 2B BF16 phantom-mantissa aliasing)
  6. n08_hkls_korobov           (Carry-split 4D Korobov lattice, 128-col tiled stack <= 448 B)
  7. n11_gcpa8_closure          (Crossed-product graded SIMD algebra G4/G8 + Logic x Logic closure)
  8. n12_t4_core_closure        (4th-order Kronecker-subspace core + diag bypass + Logic x Logic closure)
"""

from __future__ import annotations

import struct
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from ...core.primitives import pad_dim, pad_matrix_2d
from .abi import (
    emit_epilogue,
    emit_file_footer,
    emit_func_start,
    emit_prologue,
    emit_rodata_section,
)

CLASSICAL_S6_KERNELS = (
    "e6_algebraic_compose",
    "e4_dynamic_sparse_outlier",
    "n23_bi_yssr_ssm",
    "n21_sr_smc",
    "n01_pm_alias_col2",
    "n08_hkls_korobov",
    "n11_gcpa8_closure",
    "n12_t4_core_closure",
)


# ==============================================================================
# Shared Data Emission & Batch Wrapper Helpers
# ==============================================================================
def _f32_bits(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def _emit_f32_array(lines: list[str], arr: np.ndarray, per_line: int = 8) -> None:
    flat = np.ascontiguousarray(arr, dtype=np.float32).ravel()
    raw = flat.view(np.uint32)
    for i in range(0, len(raw), per_line):
        chunk = ", ".join(f"0x{int(v):08x}" for v in raw[i : i + per_line])
        lines.append(f"    .long {chunk}")


def _emit_u32_array(lines: list[str], arr: np.ndarray, per_line: int = 8) -> None:
    flat = np.ascontiguousarray(arr, dtype=np.uint32).ravel()
    for i in range(0, len(flat), per_line):
        chunk = ", ".join(f"0x{int(v):08x}" for v in flat[i : i + per_line])
        lines.append(f"    .long {chunk}")


def _emit_i32_array(lines: list[str], arr: np.ndarray, per_line: int = 8) -> None:
    flat = np.ascontiguousarray(arr, dtype=np.int32).ravel()
    raw = flat.view(np.uint32)
    for i in range(0, len(raw), per_line):
        chunk = ", ".join(f"0x{int(v):08x}" for v in raw[i : i + per_line])
        lines.append(f"    .long {chunk}")


def _emit_u16_array(lines: list[str], arr: np.ndarray, per_line: int = 16) -> None:
    flat = np.ascontiguousarray(arr, dtype=np.uint16).ravel()
    for i in range(0, len(flat), per_line):
        chunk = ", ".join(f"0x{int(v):04x}" for v in flat[i : i + per_line])
        lines.append(f"    .short {chunk}")


def _emit_bytes(lines: list[str], data: bytes, per_line: int = 16) -> None:
    for i in range(0, len(data), per_line):
        chunk = ", ".join(f"0x{b:02x}" for b in data[i : i + per_line])
        lines.append(f"    .byte {chunk}")


def _emit_batch_wrapper(
    lines: list[str],
    symbol: str,
    pad_m: int,
    pad_n: int,
    abi: str,
) -> None:
    """
    Emit zero-duplicate-weight batched entry point:
      void {symbol}_batch(const float *X, float *Y, uint32_t batch);
    Calls {symbol}(&X[b * pad_n], &Y[b * pad_m]) for b = 0..batch-1.
    """
    bsym = f"{symbol}_batch"
    lbl = f".L_{bsym}"
    x_stride = pad_n * 4
    y_stride = pad_m * 4

    lines.append("")
    emit_func_start(lines, bsym, abi, p2align=4)
    if abi == "win64":
        # 3 pushes (24 B) + 8 B ret = 32 B (16B aligned) + 32 B shadow space = 64 B (16B aligned)
        lines.extend([
            "    push        rbx",
            "    push        rsi",
            "    push        rdi",
            "    sub         rsp, 32",
            "    mov         rsi, rcx",
            "    mov         rdi, rdx",
            "    mov         ebx, r8d",
            "    test        ebx, ebx",
            f"    jz          {lbl}_done",
            ".p2align 4",
            f"{lbl}_loop:",
            "    mov         rcx, rsi",
            "    mov         rdx, rdi",
            f"    call        {symbol}",
            f"    add         rsi, {x_stride}",
            f"    add         rdi, {y_stride}",
            "    dec         ebx",
            f"    jnz         {lbl}_loop",
            f"{lbl}_done:",
            "    add         rsp, 32",
            "    vzeroupper",
            "    pop         rdi",
            "    pop         rsi",
            "    pop         rbx",
            "    ret",
        ])
    else:
        # SysV: rdi=X, rsi=Y, edx=batch; 3 pushes (24 B) + 8 B ret = 32 B (16B aligned)
        lines.extend([
            "    push        rbx",
            "    push        r12",
            "    push        r13",
            "    mov         r12, rdi",
            "    mov         r13, rsi",
            "    mov         ebx, edx",
            "    test        ebx, ebx",
            f"    jz          {lbl}_done",
            ".p2align 4",
            f"{lbl}_loop:",
            "    mov         rdi, r12",
            "    mov         rsi, r13",
            f"    call        {symbol}",
            f"    add         r12, {x_stride}",
            f"    add         r13, {y_stride}",
            "    dec         ebx",
            f"    jnz         {lbl}_loop",
            f"{lbl}_done:",
            "    vzeroupper",
            "    pop         r13",
            "    pop         r12",
            "    pop         rbx",
            "    ret",
            f".size {bsym}, .-{bsym}",
        ])


def _pad_square(W: np.ndarray, align: int, min_size: int = 16) -> tuple[np.ndarray, dict[str, int]]:
    W32 = np.ascontiguousarray(W, dtype=np.float32)
    orig_m, orig_n = int(W32.shape[0]), int(W32.shape[1])
    S = max(min_size, pad_dim(max(orig_m, orig_n), align))
    meta = {"orig_m": orig_m, "orig_n": orig_n, "pad_m": S, "pad_n": S}
    if orig_m == S and orig_n == S:
        return W32, meta
    out = np.zeros((S, S), dtype=np.float32)
    out[:orig_m, :orig_n] = W32
    return out, meta


# ==============================================================================
# 1. e6_algebraic_compose — Low-Rank & Logic x Logic Algebraic Composition
# ==============================================================================
E6_MAX_RANK = 32


def _e6_pack_factor(F: np.ndarray) -> np.ndarray:
    """Pack (D, r) with D%8==0, r%4==0 into sequential 8-col + optional 4-col YMM strips."""
    D, r = F.shape
    F32 = np.ascontiguousarray(F, dtype=np.float32)
    chunks: list[np.ndarray] = []
    n8 = r // 8
    for g in range(n8):
        sub = F32[:, g * 8 : (g + 1) * 8]
        packed = np.ascontiguousarray(sub.reshape(D // 8, 8, 8).transpose(0, 2, 1))
        chunks.append(packed.ravel())
    if r % 8 == 4:
        sub = F32[:, n8 * 8 : n8 * 8 + 4]
        packed = np.ascontiguousarray(sub.reshape(D // 8, 8, 4).transpose(0, 2, 1))
        chunks.append(packed.ravel())
    return np.concatenate(chunks, axis=0)


def _e6_emit_rank_r_stage(
    lines: list[str],
    M_out: int,
    N_in: int,
    r: int,
    in_reg: str,
    out_reg: str,
    vt_lbl: str,
    u_lbl: str,
    spfx: str,
    z_off: int,
) -> None:
    assert M_out % 8 == 0 and N_in % 16 == 0 and r % 4 == 0 and 4 <= r <= E6_MAX_RANK
    n8 = r // 8
    has4 = (r % 8) == 4

    # Sub-Pass 1: z = V^T @ x -> [rsp + z_off]
    lines.extend([
        f"    lea         r8, [rip + {vt_lbl}]",
        f"    lea         r9, [rsp + {z_off}]",
    ])
    if n8 > 0:
        if n8 > 1:
            lines.extend([f"    mov         ebx, {n8}", ".p2align 4", f"{spfx}_v8_outer:"])
        lines.extend([
            "    vxorps      ymm0, ymm0, ymm0",
            "    vxorps      ymm1, ymm1, ymm1",
            "    vxorps      ymm2, ymm2, ymm2",
            "    vxorps      ymm3, ymm3, ymm3",
            "    vxorps      ymm4, ymm4, ymm4",
            "    vxorps      ymm5, ymm5, ymm5",
            "    vxorps      ymm6, ymm6, ymm6",
            "    vxorps      ymm7, ymm7, ymm7",
            "    xor         eax, eax",
            ".p2align 4",
            f"{spfx}_v8_inner:",
            f"    vmovups     ymm8, YMMWORD PTR [{in_reg} + rax]",
            "    vfmadd231ps ymm0, ymm8, YMMWORD PTR [r8]",
            "    vfmadd231ps ymm1, ymm8, YMMWORD PTR [r8 + 32]",
            "    vfmadd231ps ymm2, ymm8, YMMWORD PTR [r8 + 64]",
            "    vfmadd231ps ymm3, ymm8, YMMWORD PTR [r8 + 96]",
            "    vfmadd231ps ymm4, ymm8, YMMWORD PTR [r8 + 128]",
            "    vfmadd231ps ymm5, ymm8, YMMWORD PTR [r8 + 160]",
            "    vfmadd231ps ymm6, ymm8, YMMWORD PTR [r8 + 192]",
            "    vfmadd231ps ymm7, ymm8, YMMWORD PTR [r8 + 224]",
            "    add         r8, 256",
            "    add         rax, 32",
            f"    cmp         rax, {N_in * 4}",
            f"    jb          {spfx}_v8_inner",
            "    vhaddps     ymm0, ymm0, ymm1",
            "    vhaddps     ymm2, ymm2, ymm3",
            "    vhaddps     ymm0, ymm0, ymm2",
            "    vextractf128 xmm1, ymm0, 1",
            "    vaddps      xmm0, xmm0, xmm1",
            "    vmovups     XMMWORD PTR [r9], xmm0",
            "    vhaddps     ymm4, ymm4, ymm5",
            "    vhaddps     ymm6, ymm6, ymm7",
            "    vhaddps     ymm4, ymm4, ymm6",
            "    vextractf128 xmm5, ymm4, 1",
            "    vaddps      xmm4, xmm4, xmm5",
            "    vmovups     XMMWORD PTR [r9 + 16], xmm4",
            "    add         r9, 32",
        ])
        if n8 > 1:
            lines.extend(["    dec         ebx", f"    jnz         {spfx}_v8_outer"])

    if has4:
        lines.extend([
            "    vxorps      ymm0, ymm0, ymm0",
            "    vxorps      ymm1, ymm1, ymm1",
            "    vxorps      ymm2, ymm2, ymm2",
            "    vxorps      ymm3, ymm3, ymm3",
            "    vxorps      ymm4, ymm4, ymm4",
            "    vxorps      ymm5, ymm5, ymm5",
            "    vxorps      ymm6, ymm6, ymm6",
            "    vxorps      ymm7, ymm7, ymm7",
            "    xor         eax, eax",
            ".p2align 4",
            f"{spfx}_v4_inner:",
            f"    vmovups     ymm8, YMMWORD PTR [{in_reg} + rax]",
            f"    vmovups     ymm9, YMMWORD PTR [{in_reg} + rax + 32]",
            "    vfmadd231ps ymm0, ymm8, YMMWORD PTR [r8]",
            "    vfmadd231ps ymm1, ymm8, YMMWORD PTR [r8 + 32]",
            "    vfmadd231ps ymm2, ymm8, YMMWORD PTR [r8 + 64]",
            "    vfmadd231ps ymm3, ymm8, YMMWORD PTR [r8 + 96]",
            "    vfmadd231ps ymm4, ymm9, YMMWORD PTR [r8 + 128]",
            "    vfmadd231ps ymm5, ymm9, YMMWORD PTR [r8 + 160]",
            "    vfmadd231ps ymm6, ymm9, YMMWORD PTR [r8 + 192]",
            "    vfmadd231ps ymm7, ymm9, YMMWORD PTR [r8 + 224]",
            "    add         r8, 256",
            "    add         rax, 64",
            f"    cmp         rax, {N_in * 4}",
            f"    jb          {spfx}_v4_inner",
            "    vaddps      ymm0, ymm0, ymm4",
            "    vaddps      ymm1, ymm1, ymm5",
            "    vaddps      ymm2, ymm2, ymm6",
            "    vaddps      ymm3, ymm3, ymm7",
            "    vhaddps     ymm0, ymm0, ymm1",
            "    vhaddps     ymm2, ymm2, ymm3",
            "    vhaddps     ymm0, ymm0, ymm2",
            "    vextractf128 xmm1, ymm0, 1",
            "    vaddps      xmm0, xmm0, xmm1",
            "    vmovups     XMMWORD PTR [r9], xmm0",
        ])

    # Sub-Pass 2: y = U @ z
    lines.extend([
        f"    lea         r8, [rip + {u_lbl}]",
        f"    lea         r9, [rsp + {z_off}]",
    ])
    if n8 > 0:
        lines.extend([
            "    vbroadcastss ymm8,  DWORD PTR [r9]",
            "    vbroadcastss ymm9,  DWORD PTR [r9 + 4]",
            "    vbroadcastss ymm10, DWORD PTR [r9 + 8]",
            "    vbroadcastss ymm11, DWORD PTR [r9 + 12]",
            "    vbroadcastss ymm12, DWORD PTR [r9 + 16]",
            "    vbroadcastss ymm13, DWORD PTR [r9 + 20]",
            "    vbroadcastss ymm14, DWORD PTR [r9 + 24]",
            "    vbroadcastss ymm15, DWORD PTR [r9 + 28]",
            "    add         r9, 32",
            "    xor         eax, eax",
            ".p2align 4",
            f"{spfx}_u8_first:",
            "    vmulps      ymm0, ymm8,  YMMWORD PTR [r8]",
            "    vmulps      ymm1, ymm9,  YMMWORD PTR [r8 + 32]",
            "    vmulps      ymm2, ymm10, YMMWORD PTR [r8 + 64]",
            "    vmulps      ymm3, ymm11, YMMWORD PTR [r8 + 96]",
            "    vfmadd231ps ymm0, ymm12, YMMWORD PTR [r8 + 128]",
            "    vfmadd231ps ymm1, ymm13, YMMWORD PTR [r8 + 160]",
            "    vfmadd231ps ymm2, ymm14, YMMWORD PTR [r8 + 192]",
            "    vfmadd231ps ymm3, ymm15, YMMWORD PTR [r8 + 224]",
            "    vaddps      ymm0, ymm0, ymm1",
            "    vaddps      ymm2, ymm2, ymm3",
            "    vaddps      ymm0, ymm0, ymm2",
            f"    vmovups     YMMWORD PTR [{out_reg} + rax], ymm0",
            "    add         r8, 256",
            "    add         rax, 32",
            f"    cmp         rax, {M_out * 4}",
            f"    jb          {spfx}_u8_first",
        ])
        if n8 > 1:
            lines.extend([
                f"    mov         ebx, {n8 - 1}",
                ".p2align 4",
                f"{spfx}_u8_outer:",
                "    vbroadcastss ymm8,  DWORD PTR [r9]",
                "    vbroadcastss ymm9,  DWORD PTR [r9 + 4]",
                "    vbroadcastss ymm10, DWORD PTR [r9 + 8]",
                "    vbroadcastss ymm11, DWORD PTR [r9 + 12]",
                "    vbroadcastss ymm12, DWORD PTR [r9 + 16]",
                "    vbroadcastss ymm13, DWORD PTR [r9 + 20]",
                "    vbroadcastss ymm14, DWORD PTR [r9 + 24]",
                "    vbroadcastss ymm15, DWORD PTR [r9 + 28]",
                "    add         r9, 32",
                "    xor         eax, eax",
                ".p2align 4",
                f"{spfx}_u8_acc:",
                f"    vmovups     ymm0, YMMWORD PTR [{out_reg} + rax]",
                "    vfmadd231ps ymm0, ymm8,  YMMWORD PTR [r8]",
                "    vmulps      ymm1, ymm9,  YMMWORD PTR [r8 + 32]",
                "    vmulps      ymm2, ymm10, YMMWORD PTR [r8 + 64]",
                "    vmulps      ymm3, ymm11, YMMWORD PTR [r8 + 96]",
                "    vfmadd231ps ymm0, ymm12, YMMWORD PTR [r8 + 128]",
                "    vfmadd231ps ymm1, ymm13, YMMWORD PTR [r8 + 160]",
                "    vfmadd231ps ymm2, ymm14, YMMWORD PTR [r8 + 192]",
                "    vfmadd231ps ymm3, ymm15, YMMWORD PTR [r8 + 224]",
                "    vaddps      ymm0, ymm0, ymm1",
                "    vaddps      ymm2, ymm2, ymm3",
                "    vaddps      ymm0, ymm0, ymm2",
                f"    vmovups     YMMWORD PTR [{out_reg} + rax], ymm0",
                "    add         r8, 256",
                "    add         rax, 32",
                f"    cmp         rax, {M_out * 4}",
                f"    jb          {spfx}_u8_acc",
                "    dec         ebx",
                f"    jnz         {spfx}_u8_outer",
            ])

    if has4:
        lines.extend([
            "    vbroadcastss ymm8,  DWORD PTR [r9]",
            "    vbroadcastss ymm9,  DWORD PTR [r9 + 4]",
            "    vbroadcastss ymm10, DWORD PTR [r9 + 8]",
            "    vbroadcastss ymm11, DWORD PTR [r9 + 12]",
            "    xor         eax, eax",
            ".p2align 4",
            f"{spfx}_u4_loop:",
        ])
        if n8 == 0:
            lines.extend([
                "    vmulps      ymm0, ymm8,  YMMWORD PTR [r8]",
                "    vmulps      ymm1, ymm9,  YMMWORD PTR [r8 + 32]",
                "    vmulps      ymm2, ymm10, YMMWORD PTR [r8 + 64]",
                "    vmulps      ymm3, ymm11, YMMWORD PTR [r8 + 96]",
                "    vaddps      ymm0, ymm0, ymm1",
                "    vaddps      ymm2, ymm2, ymm3",
                "    vaddps      ymm0, ymm0, ymm2",
                f"    vmovups     YMMWORD PTR [{out_reg} + rax], ymm0",
            ])
        else:
            lines.extend([
                f"    vmovups     ymm0, YMMWORD PTR [{out_reg} + rax]",
                "    vfmadd231ps ymm0, ymm8,  YMMWORD PTR [r8]",
                "    vmulps      ymm1, ymm9,  YMMWORD PTR [r8 + 32]",
                "    vmulps      ymm2, ymm10, YMMWORD PTR [r8 + 64]",
                "    vmulps      ymm3, ymm11, YMMWORD PTR [r8 + 96]",
                "    vaddps      ymm0, ymm0, ymm1",
                "    vaddps      ymm2, ymm2, ymm3",
                "    vaddps      ymm0, ymm0, ymm2",
                f"    vmovups     YMMWORD PTR [{out_reg} + rax], ymm0",
            ])
        lines.extend([
            "    add         r8, 128",
            "    add         rax, 32",
            f"    cmp         rax, {M_out * 4}",
            f"    jb          {spfx}_u4_loop",
        ])


def emit_e6_algebraic_compose(
    W: np.ndarray,
    symbol: str = "nr_s6_e6_algebraic_compose",
    abi: str = "win64",
    rank: int | None = None,
) -> tuple[str, dict[str, Any]]:
    W_pad, sm = pad_matrix_2d(W, align_m=8, align_n=16)
    M, N = sm["pad_m"], sm["pad_n"]
    pfx = f".L_{symbol}"

    U_full, s, Vt_full = np.linalg.svd(W_pad.astype(np.float64), full_matrices=False)
    min_dim = min(M, N)
    if rank is not None:
        r = max(4, min(E6_MAX_RANK, pad_dim(int(rank), 4), pad_dim(min_dim, 4)))
    else:
        r_cap = max(4, min(E6_MAX_RANK, ((min(24, max(4, min_dim // 4))) // 4) * 4))
        s0 = float(s[0]) + 1e-12
        r = r_cap
        for cand in range(4, r_cap + 1, 4):
            if cand >= len(s) or float(s[cand]) <= 0.05 * s0:
                r = cand
                break

    r_eff = min(r, len(s))
    U_fused = np.zeros((M, r), dtype=np.float64)
    V_fused = np.zeros((N, r), dtype=np.float64)
    U_fused[:, :r_eff] = U_full[:, :r_eff] * s[:r_eff]
    V_fused[:, :r_eff] = Vt_full[:r_eff, :].T

    V_pack = _e6_pack_factor(V_fused)
    U_pack = _e6_pack_factor(U_fused)

    lines: list[str] = []
    layout = emit_prologue(lines, symbol, abi=abi, save_gprs=("rbx",), save_xmms=tuple(range(6, 16)), local_bytes=128, n_args=2)
    _e6_emit_rank_r_stage(lines, M, N, r, "rcx", "rdx", f"{pfx}_Vf", f"{pfx}_Uf", f"{pfx}_sgl", layout.local_base)
    emit_epilogue(lines, layout, symbol, uses_ymm=True)
    _emit_batch_wrapper(lines, symbol, M, N, abi)
    emit_rodata_section(lines, abi)
    lines.extend([".balign 32", f"{pfx}_Vf:"])
    _emit_f32_array(lines, V_pack)
    lines.extend([".balign 32", f"{pfx}_Uf:"])
    _emit_f32_array(lines, U_pack)
    emit_file_footer(lines, abi)

    meta = {
        "method_id": "e6_algebraic_compose",
        "abi": abi,
        **sm,
        "rank": r,
        "runtime_flops": (M + N) * r,
    }
    return "\n".join(lines), meta


# ==============================================================================
# 2. e4_dynamic_sparse_outlier — Block-Sparse F16C + Direct Immediate FMA
# ==============================================================================
def emit_e4_dynamic_sparse_outlier(
    W: np.ndarray,
    symbol: str = "nr_s6_e4_dynamic_sparse_outlier",
    abi: str = "win64",
    tau_blk: float = 0.0025,
    tau_elem: float = 0.0015,
    sparse_nnz_max: int = 8,
    rel_skip_eps: float = 1e-4,
) -> tuple[str, dict[str, Any]]:
    W_pad, sm = pad_matrix_2d(W, align_m=8, align_n=16)
    M, N = sm["pad_m"], sm["pad_n"]
    nb_m, nb_n = M // 8, N // 8
    pfx = f".L_{symbol}"

    blocks = W_pad.reshape(nb_m, 8, nb_n, 8).transpose(0, 2, 1, 3)
    blk_max = np.max(np.abs(blocks), axis=(2, 3))
    blk_nnz = np.sum(np.abs(blocks) > tau_elem, axis=(2, 3))

    cgrp_meta: list[tuple[int, int]] = []
    dense_row_offs: list[int] = []
    dense_w16_chunks: list[np.ndarray] = []
    sparse_by_col: dict[int, dict[int, list[tuple[int, float]]]] = {}

    n_dead = n_sparse = n_dense = n_sp_entries = 0
    for bj in range(nb_n):
        col_dense = 0
        for bi in range(nb_m):
            if blk_max[bi, bj] <= tau_blk:
                n_dead += 1
                continue
            blk = blocks[bi, bj]
            if int(blk_nnz[bi, bj]) <= sparse_nnz_max:
                n_sparse += 1
                rs, cs = np.nonzero(np.abs(blk) > tau_elem)
                if len(rs) > 0:
                    row_map = sparse_by_col.setdefault(bj, {})
                    for lr, lc in zip(rs, cs):
                        gr = bi * 8 + int(lr)
                        gc = bj * 8 + int(lc)
                        row_map.setdefault(gr, []).append((gc, float(blk[lr, lc])))
                        n_sp_entries += 1
            else:
                n_dense += 1
                col_dense += 1
                dense_row_offs.append(bi * 32)
                dense_w16_chunks.append(np.ascontiguousarray(blk.T, dtype=np.float16).view(np.uint16))
        if col_dense > 0:
            cgrp_meta.append((bj * 32, col_dense))

    lines: list[str] = []
    layout = emit_prologue(lines, symbol, abi=abi, save_gprs=("rbx", "rsi", "rdi"), save_xmms=tuple(range(6, 16)), local_bytes=0, n_args=2)

    lines.extend([
        # Zero y[0..M-1]
        "    vxorps      ymm5, ymm5, ymm5",
        "    xor         eax, eax",
        ".p2align 4",
        f"{pfx}_zero_y:",
        "    vmovups     YMMWORD PTR [rdx + rax], ymm5",
        "    add         rax, 32",
        f"    cmp         rax, {M * 4}",
        f"    jb          {pfx}_zero_y",
        # Compute ||x||_inf -> ymm7 = rel_skip_eps * ||x||_inf
        f"    vbroadcastss ymm6, DWORD PTR [rip + {pfx}_absmask]",
        "    vxorps      ymm0, ymm0, ymm0",
        "    vxorps      ymm1, ymm1, ymm1",
        "    xor         eax, eax",
        ".p2align 4",
        f"{pfx}_norm_x:",
        "    vandps      ymm2, ymm6, YMMWORD PTR [rcx + rax]",
        "    vandps      ymm3, ymm6, YMMWORD PTR [rcx + rax + 32]",
        "    vmaxps      ymm0, ymm0, ymm2",
        "    vmaxps      ymm1, ymm1, ymm3",
        "    add         rax, 64",
        f"    cmp         rax, {N * 4}",
        f"    jb          {pfx}_norm_x",
        "    vmaxps      ymm0, ymm0, ymm1",
        "    vextractf128 xmm1, ymm0, 1",
        "    vmaxps      xmm0, xmm0, xmm1",
        "    vpermilps   xmm1, xmm0, 0x4e",
        "    vmaxps      xmm0, xmm0, xmm1",
        "    vpermilps   xmm1, xmm0, 0xb1",
        "    vmaxps      xmm0, xmm0, xmm1",
        "    vbroadcastss ymm7, xmm0",
        f"    vbroadcastss ymm2, DWORD PTR [rip + {pfx}_releps]",
        "    vmulps      ymm7, ymm7, ymm2",
        "",
    ])

    if cgrp_meta:
        lines.extend([
            f"    lea         r9, [rip + {pfx}_cgrp]",
            f"    lea         r11, [rip + {pfx}_roff]",
            f"    lea         r8, [rip + {pfx}_w16]",
            f"    mov         ebx, {len(cgrp_meta)}",
            ".p2align 4",
            f"{pfx}_col_loop:",
            "    mov         eax, DWORD PTR [r9]",
            "    mov         r10d, DWORD PTR [r9 + 4]",
            "    add         r9, 8",
            "    vmovups     ymm0, YMMWORD PTR [rcx + rax]",
            "    vandps      ymm1, ymm0, ymm6",
            "    vcmpps      ymm2, ymm1, ymm7, 14",
            "    vmovmskps   edi, ymm2",
            "    test        edi, edi",
            f"    jz          {pfx}_skip_col",
            "    vbroadcastss ymm8,  DWORD PTR [rcx + rax]",
            "    vbroadcastss ymm9,  DWORD PTR [rcx + rax + 4]",
            "    vbroadcastss ymm10, DWORD PTR [rcx + rax + 8]",
            "    vbroadcastss ymm11, DWORD PTR [rcx + rax + 12]",
            "    vbroadcastss ymm12, DWORD PTR [rcx + rax + 16]",
            "    vbroadcastss ymm13, DWORD PTR [rcx + rax + 20]",
            "    vbroadcastss ymm14, DWORD PTR [rcx + rax + 24]",
            "    vbroadcastss ymm15, DWORD PTR [rcx + rax + 28]",
            ".p2align 4",
            f"{pfx}_blk_loop:",
            "    mov         esi, DWORD PTR [r11]",
            "    add         r11, 4",
            "    vmovups     ymm0, YMMWORD PTR [rdx + rsi]",
            "    vcvtph2ps   ymm4, XMMWORD PTR [r8]",
            "    vcvtph2ps   ymm5, XMMWORD PTR [r8 + 16]",
            "    vfmadd231ps ymm0, ymm8, ymm4",
            "    vmulps      ymm1, ymm9, ymm5",
            "    vcvtph2ps   ymm4, XMMWORD PTR [r8 + 32]",
            "    vcvtph2ps   ymm5, XMMWORD PTR [r8 + 48]",
            "    vmulps      ymm2, ymm10, ymm4",
            "    vmulps      ymm3, ymm11, ymm5",
            "    vcvtph2ps   ymm4, XMMWORD PTR [r8 + 64]",
            "    vcvtph2ps   ymm5, XMMWORD PTR [r8 + 80]",
            "    vfmadd231ps ymm0, ymm12, ymm4",
            "    vfmadd231ps ymm1, ymm13, ymm5",
            "    vcvtph2ps   ymm4, XMMWORD PTR [r8 + 96]",
            "    vcvtph2ps   ymm5, XMMWORD PTR [r8 + 112]",
            "    vfmadd231ps ymm2, ymm14, ymm4",
            "    vfmadd231ps ymm3, ymm15, ymm5",
            "    vaddps      ymm0, ymm0, ymm1",
            "    vaddps      ymm2, ymm2, ymm3",
            "    vaddps      ymm0, ymm0, ymm2",
            "    vmovups     YMMWORD PTR [rdx + rsi], ymm0",
            "    add         r8, 128",
            "    dec         r10d",
            f"    jnz         {pfx}_blk_loop",
            f"    jmp         {pfx}_next_col",
            f"{pfx}_skip_col:",
            "    lea         r11, [r11 + r10*4]",
            "    shl         r10, 7",
            "    add         r8, r10",
            f"{pfx}_next_col:",
            "    dec         ebx",
            f"    jnz         {pfx}_col_loop",
            "",
        ])

    for bj in sorted(sparse_by_col.keys()):
        row_map = sparse_by_col[bj]
        col_off = bj * 32
        lines.extend([
            f"    vmovups     ymm0, YMMWORD PTR [rcx + {col_off}]",
            "    vandps      ymm1, ymm0, ymm6",
            "    vcmpps      ymm2, ymm1, ymm7, 14",
            "    vmovmskps   edi, ymm2",
            "    test        edi, edi",
            f"    jz          {pfx}_sp_skip_{bj}",
        ])
        for gr in sorted(row_map.keys()):
            lines.append(f"    vmovss      xmm0, DWORD PTR [rdx + {gr * 4}]")
            for gc, wval in row_map[gr]:
                lines.extend([
                    f"    mov         eax, 0x{_f32_bits(wval):08x}",
                    "    vmovd       xmm1, eax",
                    f"    vfmadd231ss xmm0, xmm1, DWORD PTR [rcx + {gc * 4}]",
                ])
            lines.append(f"    vmovss      DWORD PTR [rdx + {gr * 4}], xmm0")
        lines.append(f"{pfx}_sp_skip_{bj}:")

    emit_epilogue(lines, layout, symbol, uses_ymm=True)
    _emit_batch_wrapper(lines, symbol, M, N, abi)
    emit_rodata_section(lines, abi)
    lines.extend([
        ".balign 32",
        f"{pfx}_absmask:",
        "    .long 0x7fffffff",
        f"{pfx}_releps:",
        f"    .long 0x{_f32_bits(rel_skip_eps):08x}",
    ])
    if cgrp_meta:
        lines.extend([".balign 4", f"{pfx}_cgrp:"])
        _emit_u32_array(lines, np.array(cgrp_meta, dtype=np.uint32).ravel())
        lines.extend([".balign 4", f"{pfx}_roff:"])
        _emit_u32_array(lines, np.array(dense_row_offs, dtype=np.uint32))
        lines.extend([".balign 32", f"{pfx}_w16:"])
        _emit_u16_array(lines, np.concatenate(dense_w16_chunks, axis=0))
    emit_file_footer(lines, abi)

    meta = {
        "method_id": "e4_dynamic_sparse_outlier",
        "abi": abi,
        **sm,
        "dead_blocks": n_dead,
        "sparse_blocks": n_sparse,
        "sparse_entries": n_sp_entries,
        "dense_blocks": n_dense,
    }
    return "\n".join(lines), meta


# ==============================================================================
# 3. n23_bi_yssr_ssm — Bidirectional State-Space + Lossless 8x8 Block-Diagonal
# ==============================================================================
def _fit_sss_lower(W64: np.ndarray, r: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    chunk = 8
    N = W64.shape[0]
    K = N // chunk
    A = np.zeros((K, r, r), dtype=np.float64)
    B = np.zeros((K, r, chunk), dtype=np.float64)
    C = np.zeros((K, chunk, r), dtype=np.float64)

    H0 = W64[chunk:, :chunk]
    U, s, Vt = np.linalg.svd(H0, full_matrices=False)
    rr = min(r, len(s))
    M = np.zeros((N - chunk, r), dtype=np.float64)
    sig = np.zeros(r, dtype=np.float64)
    M[:, :rr] = U[:, :rr]
    sig[:rr] = s[:rr]
    B[0, :rr, :] = Vt[:rr, :]

    for k in range(1, K - 1):
        C[k] = M[:chunk, :] * sig[None, :]
        M_bot = M[chunk:, :] * sig[None, :]
        G = np.hstack([M_bot, W64[chunk * (k + 1) :, chunk * k : chunk * (k + 1)]])
        U, s, Vt = np.linalg.svd(G, full_matrices=False)
        rr = min(r, len(s))
        M = np.zeros((N - chunk * (k + 1), r), dtype=np.float64)
        sig = np.zeros(r, dtype=np.float64)
        M[:, :rr] = U[:, :rr]
        sig[:rr] = s[:rr]
        A[k, :rr, :] = Vt[:rr, :r]
        B[k, :rr, :] = Vt[:rr, r : r + chunk]

    C[K - 1] = M * sig[None, :]
    S_prev = B[0]
    for k in range(1, K):
        C[k] = W64[chunk * k : chunk * (k + 1), : chunk * k] @ S_prev.T
        if k < K - 1:
            S_prev = np.hstack([A[k] @ S_prev, B[k]])
    return A, B, C


def emit_n23_bi_yssr_ssm(
    W: np.ndarray,
    symbol: str = "nr_s6_n23_bi_yssr_ssm",
    abi: str = "win64",
) -> tuple[str, dict[str, Any]]:
    W_sq, sm = _pad_square(W, align=8, min_size=16)
    N = sm["pad_m"]
    K = N // 8
    W64 = W_sq.astype(np.float64)

    D = np.stack([W64[8 * k : 8 * (k + 1), 8 * k : 8 * (k + 1)] for k in range(K)], axis=0).astype(np.float32)
    Af, Bf, Cf = _fit_sss_lower(W64, 4)
    rev_idx = np.concatenate([np.arange(8 * (K - 1 - k), 8 * (K - k)) for k in range(K)])
    W_rev = W64[np.ix_(rev_idx, rev_idx)]
    Ab_r, Bb_r, Cb_r = _fit_sss_lower(W_rev, 4)
    Ab = Ab_r[::-1].astype(np.float32)
    Bb = Bb_r[::-1].astype(np.float32)
    Cb = Cb_r[::-1].astype(np.float32)
    Af, Bf, Cf = Af.astype(np.float32), Bf.astype(np.float32), Cf.astype(np.float32)

    lbl = f".L_{symbol}"
    lines: list[str] = []
    layout = emit_prologue(lines, symbol, abi=abi, save_gprs=("rsi", "rdi"), save_xmms=tuple(range(6, 12)), local_bytes=0, n_args=2)

    lines.extend([
        "    mov         rsi, rcx",
        "    mov         rdi, rdx",
        f"    lea         r8, [rip + {lbl}_fwd]",
        f"    mov         eax, {K}",
        "    vxorps      xmm8, xmm8, xmm8",
        ".p2align 4",
        f"{lbl}_fwd_loop:",
        "    vinsertf128 ymm8, ymm8, xmm8, 1",
        "    vpermilps   ymm0, ymm8, 0x00",
        "    vpermilps   ymm1, ymm8, 0x55",
        "    vpermilps   ymm2, ymm8, 0xAA",
        "    vpermilps   ymm3, ymm8, 0xFF",
        "    vmulps      ymm4, ymm0, YMMWORD PTR [r8]",
        "    vfmadd231ps ymm4, ymm1, YMMWORD PTR [r8 + 32]",
        "    vfmadd231ps ymm4, ymm2, YMMWORD PTR [r8 + 64]",
        "    vfmadd231ps ymm4, ymm3, YMMWORD PTR [r8 + 96]",
        "    vmovups     YMMWORD PTR [rdi], ymm4",
        "    vmovups     ymm5, YMMWORD PTR [rsi]",
        "    vmulps      ymm4, ymm5, YMMWORD PTR [r8 + 128]",
        "    vmulps      ymm6, ymm5, YMMWORD PTR [r8 + 160]",
        "    vmulps      ymm7, ymm5, YMMWORD PTR [r8 + 192]",
        "    vmulps      ymm5, ymm5, YMMWORD PTR [r8 + 224]",
        "    vhaddps     ymm4, ymm4, ymm6",
        "    vhaddps     ymm7, ymm7, ymm5",
        "    vhaddps     ymm4, ymm4, ymm7",
        "    vextractf128 xmm5, ymm4, 1",
        "    vaddps      xmm8, xmm4, xmm5",
        "    vfmadd231ps xmm8, xmm0, XMMWORD PTR [r8 + 256]",
        "    vfmadd231ps xmm8, xmm1, XMMWORD PTR [r8 + 272]",
        "    vfmadd231ps xmm8, xmm2, XMMWORD PTR [r8 + 288]",
        "    vfmadd231ps xmm8, xmm3, XMMWORD PTR [r8 + 304]",
        "    add         rsi, 32",
        "    add         rdi, 32",
        "    add         r8, 320",
        "    dec         eax",
        f"    jnz         {lbl}_fwd_loop",
        "",
        "    sub         rsi, 32",
        "    sub         rdi, 32",
        f"    lea         r9, [rip + {lbl}_bwd]",
        f"    mov         eax, {K}",
        "    vxorps      xmm8, xmm8, xmm8",
        ".p2align 4",
        f"{lbl}_bwd_loop:",
        "    vinsertf128 ymm8, ymm8, xmm8, 1",
        "    vpermilps   ymm0, ymm8, 0x00",
        "    vpermilps   ymm1, ymm8, 0x55",
        "    vpermilps   ymm2, ymm8, 0xAA",
        "    vpermilps   ymm3, ymm8, 0xFF",
        "    vmovups     ymm10, YMMWORD PTR [rdi]",
        "    vfmadd231ps ymm10, ymm0, YMMWORD PTR [r9]",
        "    vmulps      ymm11, ymm1, YMMWORD PTR [r9 + 32]",
        "    vfmadd231ps ymm10, ymm2, YMMWORD PTR [r9 + 64]",
        "    vfmadd231ps ymm11, ymm3, YMMWORD PTR [r9 + 96]",
        "    vbroadcastss ymm4, DWORD PTR [rsi + 0]",
        "    vfmadd231ps ymm10, ymm4, YMMWORD PTR [r9 + 128]",
        "    vbroadcastss ymm5, DWORD PTR [rsi + 4]",
        "    vfmadd231ps ymm11, ymm5, YMMWORD PTR [r9 + 160]",
        "    vbroadcastss ymm4, DWORD PTR [rsi + 8]",
        "    vfmadd231ps ymm10, ymm4, YMMWORD PTR [r9 + 192]",
        "    vbroadcastss ymm5, DWORD PTR [rsi + 12]",
        "    vfmadd231ps ymm11, ymm5, YMMWORD PTR [r9 + 224]",
        "    vbroadcastss ymm4, DWORD PTR [rsi + 16]",
        "    vfmadd231ps ymm10, ymm4, YMMWORD PTR [r9 + 256]",
        "    vbroadcastss ymm5, DWORD PTR [rsi + 20]",
        "    vfmadd231ps ymm11, ymm5, YMMWORD PTR [r9 + 288]",
        "    vbroadcastss ymm4, DWORD PTR [rsi + 24]",
        "    vfmadd231ps ymm10, ymm4, YMMWORD PTR [r9 + 320]",
        "    vbroadcastss ymm5, DWORD PTR [rsi + 28]",
        "    vfmadd231ps ymm11, ymm5, YMMWORD PTR [r9 + 352]",
        "    vaddps      ymm10, ymm10, ymm11",
        "    vmovups     YMMWORD PTR [rdi], ymm10",
        "    vmovups     ymm5, YMMWORD PTR [rsi]",
        "    vmulps      ymm4, ymm5, YMMWORD PTR [r9 + 384]",
        "    vmulps      ymm6, ymm5, YMMWORD PTR [r9 + 416]",
        "    vmulps      ymm7, ymm5, YMMWORD PTR [r9 + 448]",
        "    vmulps      ymm5, ymm5, YMMWORD PTR [r9 + 480]",
        "    vhaddps     ymm4, ymm4, ymm6",
        "    vhaddps     ymm7, ymm7, ymm5",
        "    vhaddps     ymm4, ymm4, ymm7",
        "    vextractf128 xmm5, ymm4, 1",
        "    vaddps      xmm8, xmm4, xmm5",
        "    vfmadd231ps xmm8, xmm0, XMMWORD PTR [r9 + 512]",
        "    vfmadd231ps xmm8, xmm1, XMMWORD PTR [r9 + 528]",
        "    vfmadd231ps xmm8, xmm2, XMMWORD PTR [r9 + 544]",
        "    vfmadd231ps xmm8, xmm3, XMMWORD PTR [r9 + 560]",
        "    sub         rsi, 32",
        "    sub         rdi, 32",
        "    add         r9, 576",
        "    dec         eax",
        f"    jnz         {lbl}_bwd_loop",
    ])

    emit_epilogue(lines, layout, symbol, uses_ymm=True)
    _emit_batch_wrapper(lines, symbol, N, N, abi)
    emit_rodata_section(lines, abi)
    lines.extend([".balign 32", f"{lbl}_fwd:"])
    for k in range(K):
        _emit_f32_array(lines, Cf[k].T)
        _emit_f32_array(lines, Bf[k])
        _emit_f32_array(lines, Af[k].T)
    lines.extend([".balign 32", f"{lbl}_bwd:"])
    for k in range(K - 1, -1, -1):
        _emit_f32_array(lines, Cb[k].T)
        _emit_f32_array(lines, D[k].T)
        _emit_f32_array(lines, Bb[k])
        _emit_f32_array(lines, Ab[k].T)
    emit_file_footer(lines, abi)

    meta = {"method_id": "n23_bi_yssr_ssm", "abi": abi, **sm, "K": K, "state_dim": 4}
    return "\n".join(lines), meta


# ==============================================================================
# 4. n21_sr_smc — 1-Line Systolic vpalignr Shift-Ring Diagonal Cascade
# ==============================================================================
def _sr_toeplitz_reconstruct(d0: np.ndarray, blocks: list[tuple[int, np.ndarray]]) -> np.ndarray:
    N = len(d0)
    T = np.diag(d0.astype(np.float64))
    for k, blk in blocks:
        for m in range(8):
            s = 8 * k + m
            if s == 0:
                continue
            cs = float(blk[m])
            if cs == 0.0:
                continue
            if s > 0 and s < N:
                np.fill_diagonal(T[:, s:], cs)
            elif s < 0 and (-s) < N:
                np.fill_diagonal(T[-s:, :], cs)
    return T


def _sr_fit_toeplitz_lr(W64: np.ndarray, hb: int, r: int, iters: int = 25) -> dict[str, Any]:
    N = W64.shape[0]
    B = min(N - 1, hb * 8)
    LR = np.zeros_like(W64)
    rng = np.random.default_rng(777 + N * 13 + r)
    Q = None
    c = np.zeros(2 * hb * 8, dtype=np.float64)
    d0 = np.zeros(N, dtype=np.float64)
    U_out = np.zeros((N, r), dtype=np.float64)
    Vt_out = np.zeros((r, N), dtype=np.float64)

    for it in range(iters):
        R1 = W64 - LR
        d0 = np.diag(R1).copy()
        T = np.diag(d0)
        for s in range(-B, B):
            if s == 0 or abs(s) >= N:
                continue
            cs = float(np.mean(np.diagonal(R1, offset=s)))
            c[s + hb * 8] = cs
            if s > 0:
                np.fill_diagonal(T[:, s:], cs)
            else:
                np.fill_diagonal(T[-s:, :], cs)
        if r > 0:
            Res = W64 - T
            if Q is None:
                Q, _ = np.linalg.qr(Res @ rng.standard_normal((N, min(r + 4, N))))
            Z, _ = np.linalg.qr(Res.T @ Q)
            Q, _ = np.linalg.qr(Res @ Z)
            um, sm, vtm = np.linalg.svd(Q.T @ Res, full_matrices=False)
            rr = min(r, len(sm))
            U_out = np.zeros((N, r), dtype=np.float64)
            Vt_out = np.zeros((r, N), dtype=np.float64)
            U_out[:, :rr] = (Q @ um)[:, :rr] * sm[:rr]
            Vt_out[:rr, :] = vtm[:rr, :]
            LR_new = U_out @ Vt_out
            LR = (LR + 1.5 * (LR_new - LR)) if (2 <= it < iters - 4) else LR_new
            Q = Q @ um[:, : Q.shape[1]]

    LR = U_out @ Vt_out if r > 0 else np.zeros_like(W64)
    R1 = W64 - LR
    d0 = np.diag(R1).copy()
    for s in range(-B, B):
        if s != 0 and abs(s) < N:
            c[s + hb * 8] = float(np.mean(np.diagonal(R1, offset=s)))

    w_rms = float(np.sqrt(np.mean(W64 * W64))) + 1e-12
    thresh = max(2e-4, 0.008 * w_rms)
    eff_hb = 0
    for h in range(1, hb + 1):
        blk_lo = c[(hb - h) * 8 : (hb - h + 1) * 8]
        blk_hi = c[(hb + h - 1) * 8 : (hb + h) * 8].copy()
        if h == 1:
            blk_hi[0] = 0.0
        if max(float(np.max(np.abs(blk_lo))), float(np.max(np.abs(blk_hi)))) > thresh:
            eff_hb = h

    blocks: list[tuple[int, np.ndarray]] = []
    if eff_hb > 0:
        for k in range(-eff_hb, eff_hb):
            blk = c[(k + hb) * 8 : (k + hb + 1) * 8].copy()
            if k == 0:
                blk[0] = 0.0
            blocks.append((k, blk))

    W_hat = _sr_toeplitz_reconstruct(d0, blocks) + LR
    return {
        "N": N,
        "d0": d0,
        "eff_hb": eff_hb,
        "blocks": blocks,
        "U": U_out,
        "Vt": Vt_out,
        "r": r,
        "frob_err": float(np.linalg.norm(W_hat - W64)),
    }


def _emit_hsum_ymm_to_bcast(lines: list[str], reg_idx: int, tmp_idx: int) -> None:
    r, t = reg_idx, tmp_idx
    lines.extend([
        f"    vextractf128 xmm{t}, ymm{r}, 1",
        f"    vaddps      xmm{r}, xmm{r}, xmm{t}",
        f"    vmovshdup   xmm{t}, xmm{r}",
        f"    vaddps      xmm{r}, xmm{r}, xmm{t}",
        f"    vmovhlps    xmm{t}, xmm{t}, xmm{r}",
        f"    vaddss      xmm{r}, xmm{r}, xmm{t}",
        f"    vbroadcastss ymm{r}, xmm{r}",
    ])


def emit_n21_sr_smc(
    W: np.ndarray,
    symbol: str = "nr_s6_n21_sr_smc",
    abi: str = "win64",
) -> tuple[str, dict[str, Any]]:
    t0 = time.perf_counter()
    W_sq, sm = _pad_square(W, align=8, min_size=16)
    N = sm["pad_m"]
    M = N // 8
    hb = {64: 3, 256: 10, 512: 20}.get(N, max(1, min(20, M // 3)))
    r = min(2, max(1, M // 2))
    model = _sr_fit_toeplitz_lr(W_sq.astype(np.float64), hb=hb, r=r, iters=25)
    eff_hb = model["eff_hb"]
    blocks = model["blocks"]

    d0_f32 = model["d0"].astype(np.float32)
    U_f32 = model["U"].astype(np.float32)
    Vt_f32 = model["Vt"].astype(np.float32)
    Vt_pack = Vt_f32.reshape(r, M, 8).transpose(1, 0, 2).copy()
    DU_pack = np.empty((M, 1 + r, 8), dtype=np.float32)
    DU_pack[:, 0, :] = d0_f32.reshape(M, 8)
    for j in range(r):
        DU_pack[:, 1 + j, :] = U_f32[:, j].reshape(M, 8)

    if eff_hb > 0:
        blk_map = {k: blk for k, blk in blocks}
        c_rev = np.empty((2 * eff_hb, 8), dtype=np.float32)
        for idx_c in range(2 * eff_hb):
            c_rev[idx_c] = blk_map[(eff_hb - 1) - idx_c].astype(np.float32)
        jmeta = np.empty((M, 3), dtype=np.int32)
        for j_idx, j in enumerate(range(-1, M - 1)):
            i_start = max(0, j - eff_hb + 1)
            i_end = min(M - 1, j + eff_hb)
            jmeta[j_idx] = [32 * i_start, 32 * ((eff_hb - 1) - (j - i_start)), i_end - i_start + 1]
        tail_i_start = max(0, (M - 1) - eff_hb + 1)
        tail_cnt = (M - 1) - tail_i_start + 1
        tail_y_off = 32 * tail_i_start
        tail_c_off = 32 * ((eff_hb - 1) - ((M - 1) - tail_i_start))
    else:
        c_rev = np.zeros((0,), dtype=np.float32)
        jmeta = np.zeros((0,), dtype=np.int32)
        tail_cnt = tail_y_off = tail_c_off = 0

    pfx = f".L_{symbol}"
    save_xmms = tuple(range(6, 16)) if eff_hb > 0 else tuple(range(8, 8 + r))

    lines: list[str] = []
    layout = emit_prologue(
        lines, symbol, abi=abi, save_gprs=("rbp", "rbx", "rsi", "rdi", "r12"),
        save_xmms=save_xmms, local_bytes=0, n_args=2, align32=True,
    )

    for j in range(r):
        lines.append(f"    vxorps      ymm{8 + j}, ymm{8 + j}, ymm{8 + j}")
    lines.extend([
        "    mov         rsi, rcx",
        f"    lea         r8, [rip + {pfx}_Vt]",
        f"    mov         eax, {M}",
        ".p2align 4",
        f"{pfx}_vt_loop:",
        "    vmovups     ymm0, YMMWORD PTR [rsi]",
    ])
    for j in range(r):
        lines.append(f"    vfmadd231ps ymm{8 + j}, ymm0, YMMWORD PTR [r8 + {j * 32}]")
    lines.extend([
        "    add         rsi, 32",
        f"    add         r8, {r * 32}",
        "    dec         eax",
        f"    jnz         {pfx}_vt_loop",
    ])
    for j in range(r):
        _emit_hsum_ymm_to_bcast(lines, 8 + j, 0)

    lines.extend([
        "    mov         rsi, rcx",
        "    mov         rdi, rdx",
        f"    lea         r8, [rip + {pfx}_DU]",
        f"    mov         eax, {M}",
        ".p2align 4",
        f"{pfx}_du_loop:",
        "    vmovups     ymm0, YMMWORD PTR [rsi]",
        "    vmulps      ymm4, ymm0, YMMWORD PTR [r8]",
    ])
    if r >= 2:
        lines.append("    vmulps      ymm5, ymm8, YMMWORD PTR [r8 + 32]")
        for j in range(1, r):
            acc = 4 if (j % 2 == 1) else 5
            lines.append(f"    vfmadd231ps ymm{acc}, ymm{8 + j}, YMMWORD PTR [r8 + {(1 + j) * 32}]")
        lines.append("    vaddps      ymm4, ymm4, ymm5")
    else:
        lines.append("    vfmadd231ps ymm4, ymm8, YMMWORD PTR [r8 + 32]")
    lines.extend([
        "    vmovups     YMMWORD PTR [rdi], ymm4",
        "    add         rsi, 32",
        "    add         rdi, 32",
        f"    add         r8, {(1 + r) * 32}",
        "    dec         eax",
        f"    jnz         {pfx}_du_loop",
    ])

    def _preshift() -> None:
        lines.extend([
            "    vmovaps     ymm8, ymm0",
            "    vperm2f128  ymm12, ymm0, ymm1, 0x21",
            "    vpalignr    ymm9, ymm12, ymm0, 4",
            "    vpalignr    ymm10, ymm12, ymm0, 8",
            "    vpalignr    ymm11, ymm12, ymm0, 12",
            "    vpalignr    ymm13, ymm1, ymm12, 4",
            "    vpalignr    ymm14, ymm1, ymm12, 8",
            "    vpalignr    ymm15, ymm1, ymm12, 12",
        ])

    def _bcast_fma(lbl_in: str) -> None:
        lines.extend([
            ".p2align 4",
            f"{lbl_in}:",
            "    vmovups     ymm4, YMMWORD PTR [rdi]",
            "    vbroadcastss ymm0, DWORD PTR [r11]",
            "    vfmadd231ps ymm4, ymm0, ymm8",
            "    vbroadcastss ymm2, DWORD PTR [r11 + 4]",
            "    vmulps      ymm5, ymm2, ymm9",
            "    vbroadcastss ymm3, DWORD PTR [r11 + 8]",
            "    vmulps      ymm6, ymm3, ymm10",
            "    vbroadcastss ymm0, DWORD PTR [r11 + 12]",
            "    vmulps      ymm7, ymm0, ymm11",
            "    vbroadcastss ymm2, DWORD PTR [r11 + 16]",
            "    vfmadd231ps ymm4, ymm2, ymm12",
            "    vbroadcastss ymm3, DWORD PTR [r11 + 20]",
            "    vfmadd231ps ymm5, ymm3, ymm13",
            "    vbroadcastss ymm0, DWORD PTR [r11 + 24]",
            "    vfmadd231ps ymm6, ymm0, ymm14",
            "    vbroadcastss ymm2, DWORD PTR [r11 + 28]",
            "    vfmadd231ps ymm7, ymm2, ymm15",
            "    vaddps      ymm4, ymm4, ymm5",
            "    vaddps      ymm6, ymm6, ymm7",
            "    vaddps      ymm4, ymm4, ymm6",
            "    vmovups     YMMWORD PTR [rdi], ymm4",
            "    add         rdi, 32",
            "    add         r11, 32",
            "    dec         ebx",
            f"    jnz         {lbl_in}",
        ])

    if eff_hb > 0:
        lines.extend([
            "    vxorps      ymm0, ymm0, ymm0",
            "    mov         rsi, rcx",
            f"    lea         r9, [rip + {pfx}_crev]",
            f"    lea         r10, [rip + {pfx}_jmeta]",
            f"    mov         r12d, {M}",
            ".p2align 4",
            f"{pfx}_j_outer:",
            "    vmovups     ymm1, YMMWORD PTR [rsi]",
            "    add         rsi, 32",
        ])
        _preshift()
        lines.extend([
            "    mov         eax, DWORD PTR [r10]",
            "    lea         rdi, [rdx + rax]",
            "    mov         eax, DWORD PTR [r10 + 4]",
            "    lea         r11, [r9 + rax]",
            "    mov         ebx, DWORD PTR [r10 + 8]",
        ])
        _bcast_fma(f"{pfx}_j_inner")
        lines.extend([
            "    vmovaps     ymm0, ymm1",
            "    add         r10, 12",
            "    dec         r12d",
            f"    jnz         {pfx}_j_outer",
            "    vxorps      ymm1, ymm1, ymm1",
        ])
        _preshift()
        lines.extend([
            f"    lea         rdi, [rdx + {tail_y_off}]",
            f"    lea         r11, [r9 + {tail_c_off}]",
            f"    mov         ebx, {tail_cnt}",
        ])
        _bcast_fma(f"{pfx}_tail_inner")

    emit_epilogue(lines, layout, symbol, uses_ymm=True)
    _emit_batch_wrapper(lines, symbol, N, N, abi)
    emit_rodata_section(lines, abi)
    lines.extend([".balign 32", f"{pfx}_Vt:"])
    _emit_f32_array(lines, Vt_pack)
    lines.extend([".balign 32", f"{pfx}_DU:"])
    _emit_f32_array(lines, DU_pack)
    if eff_hb > 0:
        lines.extend([".balign 32", f"{pfx}_crev:"])
        _emit_f32_array(lines, c_rev)
        lines.extend([".balign 16", f"{pfx}_jmeta:"])
        _emit_i32_array(lines, jmeta)
    emit_file_footer(lines, abi)

    meta = {
        "method_id": "n21_sr_smc",
        "abi": abi,
        **sm,
        "eff_hb": eff_hb,
        "rank": r,
        "offline_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
    return "\n".join(lines), meta


# ==============================================================================
# 5. n01_pm_alias_col2 — Zero-Unpack 2B BF16 Phantom-Mantissa Aliasing
# ==============================================================================
_PM_EMIN = 50
_PM_EMAX = 254
_PM_ZERO_MAG16 = _PM_EMIN << 7
_PM_MAX_MAG16 = (_PM_EMAX << 7) | 0x7F


def _u32_to_f32(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def _encode_error_coupled_u16(W_seq: np.ndarray) -> np.ndarray:
    seq = np.ascontiguousarray(W_seq, dtype=np.float32)
    M = seq.shape[0]
    u32_arr = seq.view(np.uint32).tolist()
    U = [0] * (M + 1)
    lo = 0
    for t in range(M):
        u32 = u32_arr[t]
        sign16 = (u32 >> 16) & 0x8000
        mag32 = u32 & 0x7FFFFFFF
        base_mag = mag32 >> 16
        if base_mag < _PM_ZERO_MAG16:
            hi = _PM_ZERO_MAG16
        else:
            if base_mag > _PM_MAX_MAG16:
                base_mag = _PM_MAX_MAG16
            t_lo = mag32 & 0xFFFF
            if lo <= t_lo:
                m0 = base_mag
                m1 = base_mag + 1 if base_mag < _PM_MAX_MAG16 else _PM_MAX_MAG16
                if m0 == m1:
                    best_mag = m0
                elif (m0 >> 7) == (m1 >> 7):
                    best_mag = m1 if (t_lo - lo) > 0x8000 else m0
                else:
                    vt = _u32_to_f32(mag32)
                    best_mag = m1 if abs(_u32_to_f32((m1 << 16) | lo) - vt) < abs(_u32_to_f32((m0 << 16) | lo) - vt) else m0
            else:
                m0 = base_mag - 1 if base_mag > _PM_ZERO_MAG16 else _PM_ZERO_MAG16
                m1 = base_mag
                if m0 == m1:
                    best_mag = m1
                elif (m0 >> 7) == (m1 >> 7):
                    best_mag = m0 if (lo - t_lo) > 0x8000 else m1
                else:
                    vt = _u32_to_f32(mag32)
                    best_mag = m0 if abs(_u32_to_f32((m0 << 16) | lo) - vt) < abs(_u32_to_f32((m1 << 16) | lo) - vt) else m1
            hi = sign16 | best_mag
        U[t + 1] = hi
        lo = hi
    return np.array(U, dtype=np.uint16)


def emit_n01_pm_alias_col2(
    W: np.ndarray,
    symbol: str = "nr_s6_n01_pm_alias_col2",
    abi: str = "win64",
) -> tuple[str, dict[str, Any]]:
    W_pad, sm = pad_matrix_2d(W, align_m=32, align_n=2)
    M, N = sm["pad_m"], sm["pad_n"]
    use_64 = (M % 64 == 0)
    panel_rows = 64 if use_64 else 32
    n_panels = M // panel_rows
    n_col_pairs = N // 2

    W_seq = W_pad.reshape(n_panels, panel_rows, n_col_pairs, 2).transpose(0, 2, 1, 3).ravel()
    U = _encode_error_coupled_u16(W_seq)

    pfx = f".L_{symbol}"
    lines: list[str] = []
    if use_64:
        layout = emit_prologue(lines, symbol, abi=abi, save_gprs=(), save_xmms=tuple(range(6, 10)), local_bytes=0, n_args=2)
        lines.extend([
            f"    lea         r9, [rip + {pfx}_W]",
            "    add         r9, 128",
        ])
        if n_panels > 1:
            lines.extend([f"    mov         r10d, {n_panels}", ".p2align 4", f"{pfx}_panel:"])
        lines.extend([
            "    vxorps      ymm0, ymm0, ymm0",
            "    vxorps      ymm1, ymm1, ymm1",
            "    vxorps      ymm2, ymm2, ymm2",
            "    vxorps      ymm3, ymm3, ymm3",
            "    vxorps      ymm6, ymm6, ymm6",
            "    vxorps      ymm7, ymm7, ymm7",
            "    vxorps      ymm8, ymm8, ymm8",
            "    vxorps      ymm9, ymm9, ymm9",
            "    mov         r8, rcx",
            f"    mov         eax, {n_col_pairs}",
            ".p2align 4",
            f"{pfx}_col:",
            "    vbroadcastss ymm4, DWORD PTR [r8]",
            "    vbroadcastss ymm5, DWORD PTR [r8 + 4]",
            "    vfmadd231ps ymm0, ymm4, YMMWORD PTR [r9 - 128]",
            "    vfmadd231ps ymm1, ymm4, YMMWORD PTR [r9 - 96]",
            "    vfmadd231ps ymm2, ymm4, YMMWORD PTR [r9 - 64]",
            "    vfmadd231ps ymm3, ymm4, YMMWORD PTR [r9 - 32]",
            "    vfmadd231ps ymm6, ymm4, YMMWORD PTR [r9]",
            "    vfmadd231ps ymm7, ymm4, YMMWORD PTR [r9 + 32]",
            "    vfmadd231ps ymm8, ymm4, YMMWORD PTR [r9 + 64]",
            "    vfmadd231ps ymm9, ymm4, YMMWORD PTR [r9 + 96]",
            "    vfmadd231ps ymm0, ymm5, YMMWORD PTR [r9 - 126]",
            "    vfmadd231ps ymm1, ymm5, YMMWORD PTR [r9 - 94]",
            "    vfmadd231ps ymm2, ymm5, YMMWORD PTR [r9 - 62]",
            "    vfmadd231ps ymm3, ymm5, YMMWORD PTR [r9 - 30]",
            "    vfmadd231ps ymm6, ymm5, YMMWORD PTR [r9 + 2]",
            "    vfmadd231ps ymm7, ymm5, YMMWORD PTR [r9 + 34]",
            "    vfmadd231ps ymm8, ymm5, YMMWORD PTR [r9 + 66]",
            "    vfmadd231ps ymm9, ymm5, YMMWORD PTR [r9 + 98]",
            "    add         r8, 8",
            "    add         r9, 256",
            "    dec         eax",
            f"    jnz         {pfx}_col",
            "    vmovups     YMMWORD PTR [rdx], ymm0",
            "    vmovups     YMMWORD PTR [rdx + 32], ymm1",
            "    vmovups     YMMWORD PTR [rdx + 64], ymm2",
            "    vmovups     YMMWORD PTR [rdx + 96], ymm3",
            "    vmovups     YMMWORD PTR [rdx + 128], ymm6",
            "    vmovups     YMMWORD PTR [rdx + 160], ymm7",
            "    vmovups     YMMWORD PTR [rdx + 192], ymm8",
            "    vmovups     YMMWORD PTR [rdx + 224], ymm9",
        ])
        if n_panels > 1:
            lines.extend(["    add         rdx, 256", "    dec         r10d", f"    jnz         {pfx}_panel"])
    else:
        layout = emit_prologue(lines, symbol, abi=abi, save_gprs=(), save_xmms=(), local_bytes=0, n_args=2)
        lines.extend([
            f"    lea         r9, [rip + {pfx}_W]",
            f"    mov         r10d, {n_panels}",
            ".p2align 4",
            f"{pfx}_panel:",
            "    vxorps      ymm0, ymm0, ymm0",
            "    vxorps      ymm1, ymm1, ymm1",
            "    vxorps      ymm2, ymm2, ymm2",
            "    vxorps      ymm3, ymm3, ymm3",
            "    mov         r8, rcx",
            f"    mov         eax, {n_col_pairs}",
            ".p2align 4",
            f"{pfx}_col:",
            "    vbroadcastss ymm4, DWORD PTR [r8]",
            "    vbroadcastss ymm5, DWORD PTR [r8 + 4]",
            "    vfmadd231ps ymm0, ymm4, YMMWORD PTR [r9]",
            "    vfmadd231ps ymm1, ymm4, YMMWORD PTR [r9 + 32]",
            "    vfmadd231ps ymm2, ymm4, YMMWORD PTR [r9 + 64]",
            "    vfmadd231ps ymm3, ymm4, YMMWORD PTR [r9 + 96]",
            "    vfmadd231ps ymm0, ymm5, YMMWORD PTR [r9 + 2]",
            "    vfmadd231ps ymm1, ymm5, YMMWORD PTR [r9 + 34]",
            "    vfmadd231ps ymm2, ymm5, YMMWORD PTR [r9 + 66]",
            "    vfmadd231ps ymm3, ymm5, YMMWORD PTR [r9 + 98]",
            "    add         r8, 8",
            "    add         r9, 128",
            "    dec         eax",
            f"    jnz         {pfx}_col",
            "    vmovups     YMMWORD PTR [rdx], ymm0",
            "    vmovups     YMMWORD PTR [rdx + 32], ymm1",
            "    vmovups     YMMWORD PTR [rdx + 64], ymm2",
            "    vmovups     YMMWORD PTR [rdx + 96], ymm3",
            "    add         rdx, 128",
            "    dec         r10d",
            f"    jnz         {pfx}_panel",
        ])

    emit_epilogue(lines, layout, symbol, uses_ymm=True)
    _emit_batch_wrapper(lines, symbol, M, N, abi)
    emit_rodata_section(lines, abi)
    lines.extend([".balign 32", f"{pfx}_W:"])
    _emit_u16_array(lines, U)
    emit_file_footer(lines, abi)

    meta = {"method_id": "n01_pm_alias_col2", "abi": abi, **sm, "panel_rows": panel_rows}
    return "\n".join(lines), meta


# ==============================================================================
# 6. n08_hkls_korobov — Carry-Split 4D Korobov Lattice (128-col tiled, <=448 B)
# ==============================================================================
_HKLS_Q = (3, 7, 11, 14)
_HKLS_B = tuple(1 + (1 << q) for q in _HKLS_Q)
_HKLS_INV_B0 = pow(_HKLS_B[0], -1, 65536)
_HKLS_WMAX = 29500.0
_HKLS_XQ_MAX = 8191.0


def _lll_reduce(B: np.ndarray, delta: float = 0.99) -> np.ndarray:
    B = B.astype(np.float64).copy()
    n = B.shape[0]

    def gs(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Q = np.zeros_like(mat)
        mu = np.eye(n)
        for i in range(n):
            v = mat[i].copy()
            for j in range(i):
                mu[i, j] = np.dot(mat[i], Q[j]) / (np.dot(Q[j], Q[j]) + 1e-30)
                v = v - mu[i, j] * Q[j]
            Q[i] = v
        return Q, mu

    Q, mu = gs(B)
    k = 1
    while k < n:
        for j in range(k - 1, -1, -1):
            if abs(mu[k, j]) > 0.5:
                B[k] -= round(mu[k, j]) * B[j]
                Q, mu = gs(B)
        if np.dot(Q[k], Q[k]) >= (delta - mu[k, k - 1] ** 2) * np.dot(Q[k - 1], Q[k - 1]):
            k += 1
        else:
            B[[k, k - 1]] = B[[k - 1, k]]
            Q, mu = gs(B)
            k = max(k - 1, 1)
    return np.rint(B).astype(np.int64)


_HKLS_GN = tuple((b * _HKLS_INV_B0) % 65536 for b in _HKLS_B)
_HKLS_BRED = _lll_reduce(
    np.array([[1, _HKLS_GN[1], _HKLS_GN[2], _HKLS_GN[3]], [0, 65536, 0, 0], [0, 0, 65536, 0], [0, 0, 0, 65536]], dtype=np.int64)
)
_HKLS_BRED_INV = np.linalg.inv(_HKLS_BRED.astype(np.float64))
_HKLS_D81_Z = (
    np.array(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1], [-1, 0, 1])).T.reshape(-1, 4).astype(np.int64)
    @ _HKLS_BRED
).astype(np.int64)


def _hkls_cvp_batch(targets: np.ndarray, offset: np.ndarray | None = None) -> np.ndarray:
    K = targets.shape[0]
    adj_t = targets if offset is None else (((targets - offset.astype(np.float64) + 32768.0) % 65536.0) - 32768.0)
    seeds = np.empty(K, dtype=np.uint16)
    for start in range(0, K, 4096):
        end = min(K, start + 4096)
        k0 = np.rint(adj_t[start:end] @ _HKLS_BRED_INV).astype(np.int64)
        cand_z = (k0 @ _HKLS_BRED)[:, None, :] + _HKLS_D81_Z[None, :, :]
        z_tot = cand_z if offset is None else (cand_z + offset[start:end][:, None, :])
        z16 = ((z_tot + 32768) & 0xFFFF) - 32768
        diff = z16.astype(np.float64) - targets[start:end][:, None, :]
        best_idx = np.argmin(np.einsum("ijk,ijk->ij", diff, diff), axis=1)
        best_z0 = cand_z[np.arange(end - start), best_idx, 0]
        seeds[start:end] = ((best_z0 * _HKLS_INV_B0) & 0xFFFF).astype(np.uint16)
    return seeds


def _hkls_encode_tile_blocks(W_tile: np.ndarray) -> bytes:
    """Encode (M, 64*tb) into (M//4, tb, 136 B) Korobov records."""
    M, Nt = W_tile.shape
    n_rg, n_blks = M // 4, Nt // 64
    W64 = W_tile.astype(np.float64).reshape(n_rg, 4, n_blks, 64)
    amax = np.max(np.abs(W64), axis=-1)
    raw_sc = np.where(amax > 1e-30, amax / _HKLS_WMAX, 0.0)
    scales_u16 = np.zeros((n_rg, 4, n_blks), dtype=np.uint16)
    scales_f64 = np.zeros((n_rg, 4, n_blks), dtype=np.float64)
    f_raw, f_u16, f_f64 = raw_sc.ravel(), scales_u16.ravel(), scales_f64.ravel()
    for i in range(len(f_raw)):
        v = float(f_raw[i])
        if v > 0.0:
            u32 = struct.unpack("<I", struct.pack("<f", v))[0]
            u = ((u32 + 0x7FFF + ((u32 >> 16) & 1)) >> 16) & 0xFFFF
            f = struct.unpack("<f", struct.pack("<I", u << 16))[0]
            if f < v:
                u = (u + 1) & 0xFFFF
                f = struct.unpack("<f", struct.pack("<I", u << 16))[0]
            f_u16[i], f_f64[i] = u, f

    inv_sc = np.where(scales_f64 > 0.0, 1.0 / np.where(scales_f64 > 0.0, scales_f64, 1.0), 0.0)
    T16 = (W64 * inv_sc[..., None]).transpose(0, 2, 1, 3).reshape(n_rg, n_blks, 4, 4, 16).transpose(0, 1, 3, 2, 4).reshape(-1, 16)
    K = T16.shape[0]
    s_lo = _hkls_cvp_batch(np.vstack([T16[:, [0, 4, 8, 12]], T16[:, [2, 6, 10, 14]]]))
    s_lo_u64 = s_lo.astype(np.uint64)
    carries = np.column_stack([(((s_lo_u64 + (s_lo_u64 << q)) >> 16) & 0xFFFF).astype(np.int64) for q in _HKLS_Q])
    s_hi = _hkls_cvp_batch(np.vstack([T16[:, [1, 5, 9, 13]], T16[:, [3, 7, 11, 15]]]), offset=carries)

    S0 = s_lo[:K].astype(np.uint32) | (s_hi[:K].astype(np.uint32) << 16)
    S1 = s_lo[K:].astype(np.uint32) | (s_hi[K:].astype(np.uint32) << 16)
    S_pair = (S0.astype(np.uint64) | (S1.astype(np.uint64) << 32)).reshape(n_rg, n_blks, 4, 4)

    blob = bytearray(n_rg * n_blks * 136)
    pos = 0
    sv = scales_u16.transpose(0, 2, 1)
    for rg in range(n_rg):
        for blk in range(n_blks):
            blob[pos : pos + 8] = sv[rg, blk].tobytes()
            for st in range(4):
                blob[pos + 8 + st * 32 : pos + 8 + (st + 1) * 32] = S_pair[rg, blk, st].tobytes()
            pos += 136
    return bytes(blob)


def _hkls_emit_subtile_16(lines: list[str], x_off: int, s_off: int, is_first: bool) -> None:
    x_mem = f"YMMWORD PTR [rsi + {x_off}]" if x_off > 0 else "YMMWORD PTR [rsi]"
    lines.extend([
        f"    vmovdqa     ymm10, {x_mem}",
        f"    vpbroadcastq ymm11, QWORD PTR [r8 + {s_off}]",
        f"    vpbroadcastq ymm12, QWORD PTR [r8 + {s_off + 8}]",
        f"    vpbroadcastq ymm13, QWORD PTR [r8 + {s_off + 16}]",
        f"    vpbroadcastq ymm14, QWORD PTR [r8 + {s_off + 24}]",
        "    vpsllvd     ymm8, ymm11, ymm9",
        "    vpaddd      ymm11, ymm11, ymm8",
        "    vpsllvd     ymm8, ymm12, ymm9",
        "    vpaddd      ymm12, ymm12, ymm8",
    ])
    if is_first:
        lines.extend([
            "    vpmaddwd    ymm4, ymm11, ymm10",
            "    vpmaddwd    ymm5, ymm12, ymm10",
            "    vpsllvd     ymm8, ymm13, ymm9",
            "    vpaddd      ymm13, ymm13, ymm8",
            "    vpsllvd     ymm8, ymm14, ymm9",
            "    vpaddd      ymm14, ymm14, ymm8",
            "    vpmaddwd    ymm6, ymm13, ymm10",
            "    vpmaddwd    ymm7, ymm14, ymm10",
        ])
    else:
        lines.extend([
            "    vpmaddwd    ymm11, ymm11, ymm10",
            "    vpmaddwd    ymm12, ymm12, ymm10",
            "    vpaddd      ymm4, ymm4, ymm11",
            "    vpaddd      ymm5, ymm5, ymm12",
            "    vpsllvd     ymm8, ymm13, ymm9",
            "    vpaddd      ymm13, ymm13, ymm8",
            "    vpsllvd     ymm8, ymm14, ymm9",
            "    vpaddd      ymm14, ymm14, ymm8",
            "    vpmaddwd    ymm13, ymm13, ymm10",
            "    vpmaddwd    ymm14, ymm14, ymm10",
            "    vpaddd      ymm6, ymm6, ymm13",
            "    vpaddd      ymm7, ymm7, ymm14",
        ])


def emit_n08_hkls_korobov(
    W: np.ndarray,
    symbol: str = "nr_s6_n08_hkls_korobov",
    abi: str = "win64",
) -> tuple[str, dict[str, Any]]:
    """
    Emit Carry-Split 4D Korobov lattice kernel for ANY (M, N), tiled in 64-col blocks so
    stack frame is ALWAYS <= 320 B (Win64) / <= 160 B (SysV) — strictly <= 504 B for ANY N!
    """
    W_pad, sm = pad_matrix_2d(W, align_m=4, align_n=64)
    M, N = sm["pad_m"], sm["pad_n"]
    n_rg = M // 4
    n_blks = N // 64
    # Pack block-major: for each 64-col block b, store all n_rg 4-row groups (136 B each)
    blobs = [_hkls_encode_tile_blocks(W_pad[:, b * 64 : (b + 1) * 64]) for b in range(n_blks)]
    blob_all = b"".join(blobs)

    L = f".L_{symbol}"
    q_vals = ", ".join(str(x) for x in (_HKLS_Q[0], _HKLS_Q[0], _HKLS_Q[1], _HKLS_Q[1], _HKLS_Q[2], _HKLS_Q[2], _HKLS_Q[3], _HKLS_Q[3]))

    lines: list[str] = []
    # Local buffer: 128 B x_q[64] (32B aligned) + 32 B locals (inv_x_scale broadcast, etc.) = 160 B
    # Total Win64 stack: 160 (xmm6..15) + 160 (locals) = 320 B <= 504 B ALWAYS!
    layout = emit_prologue(
        lines, symbol, abi=abi, save_gprs=("rbp", "rbx", "rsi", "rdi", "r12", "r13"),
        save_xmms=tuple(range(6, 16)), local_bytes=160, n_args=2, align32=True,
    )
    xq_off = layout.local_base
    inv_sc_off = xq_off + 128

    lines.extend([
        f"    vmovdqa     ymm7, YMMWORD PTR [rip + {L}_abs_mask]",
        "    vxorps      ymm0, ymm0, ymm0",
        "    xor         eax, eax",
        ".p2align 4",
        f"{L}_max_loop:",
        "    vpand       ymm1, ymm7, YMMWORD PTR [rcx + rax]",
        "    vmaxps      ymm0, ymm0, ymm1",
        "    add         rax, 32",
        f"    cmp         rax, {N * 4}",
        f"    jb          {L}_max_loop",
        "    vextractf128 xmm1, ymm0, 1",
        "    vmaxps      xmm0, xmm0, xmm1",
        "    vpermilps   xmm1, xmm0, 0x4E",
        "    vmaxps      xmm0, xmm0, xmm1",
        "    vpermilps   xmm1, xmm0, 0xB1",
        "    vmaxps      xmm0, xmm0, xmm1",
        "    vmovd       eax, xmm0",
        "    cmp         eax, 0x0D800000",
        f"    jb          {L}_zero_out",
        f"    vmovss      xmm1, DWORD PTR [rip + {L}_xq_max_f]",
        "    vdivss      xmm2, xmm1, xmm0",
        f"    vmovss      DWORD PTR [rsp + {inv_sc_off}], xmm2",
        f"    vmulss      xmm15, xmm0, DWORD PTR [rip + {L}_inv_xq_max_f]",
        "    vbroadcastss ymm15, xmm15",
        "",
        f"    vmovdqa     ymm9, YMMWORD PTR [rip + {L}_q_shifts]",
        f"    lea         r8, [rip + {L}_data]",
        "    mov         r12, rcx",
        f"    xor         r13d, r13d",
        ".p2align 4",
        f"{L}_blk_outer:",
        # Quantize 64 inputs [r12 .. r12+255] -> int16[64] at [rsp + xq_off]
        f"    vbroadcastss ymm2, DWORD PTR [rsp + {inv_sc_off}]",
        f"    vmovdqa     ymm6, YMMWORD PTR [rip + {L}_clamp_pos]",
        f"    vmovdqa     ymm5, YMMWORD PTR [rip + {L}_clamp_neg]",
        "    xor         eax, eax",
        f"    lea         rdi, [rsp + {xq_off}]",
        ".p2align 4",
        f"{L}_quant_loop:",
        "    vmulps      ymm0, ymm2, YMMWORD PTR [r12 + rax]",
        "    vcvtps2dq   ymm0, ymm0",
        "    vmulps      ymm1, ymm2, YMMWORD PTR [r12 + rax + 32]",
        "    vcvtps2dq   ymm1, ymm1",
        "    vpackssdw   ymm0, ymm0, ymm1",
        "    vpermq      ymm0, ymm0, 0xD8",
        "    vpminsw     ymm0, ymm0, ymm6",
        "    vpmaxsw     ymm0, ymm0, ymm5",
        "    vmovdqa     YMMWORD PTR [rdi], ymm0",
        "    add         rax, 64",
        "    add         rdi, 32",
        "    cmp         rax, 256",
        f"    jb          {L}_quant_loop",
        "",
        "    mov         r10, rdx",
        f"    mov         ebx, {n_rg}",
        f"    lea         rsi, [rsp + {xq_off}]",
        ".p2align 4",
        f"{L}_row_loop:",
    ])
    for st in range(4):
        _hkls_emit_subtile_16(lines, st * 32, 8 + st * 32, is_first=(st == 0))
    lines.extend([
        "    vpmovzxwd   xmm11, QWORD PTR [r8]",
        "    vpslld      xmm11, xmm11, 16",
        "    vmulps      xmm11, xmm11, xmm15",
        "    vcvtdq2ps   ymm0, ymm4",
        "    vcvtdq2ps   ymm1, ymm5",
        "    vcvtdq2ps   ymm2, ymm6",
        "    vcvtdq2ps   ymm3, ymm7",
        "    vhaddps     ymm0, ymm0, ymm1",
        "    vhaddps     ymm2, ymm2, ymm3",
        "    vhaddps     ymm0, ymm0, ymm2",
        "    vextractf128 xmm4, ymm0, 1",
        "    vaddps      xmm0, xmm0, xmm4",
        "    vmulps      xmm0, xmm0, xmm11",
        "    test        r13d, r13d",
        f"    jz          {L}_row_first",
        "    vaddps      xmm0, xmm0, XMMWORD PTR [r10]",
        f"{L}_row_first:",
        "    vmovups     XMMWORD PTR [r10], xmm0",
        "    add         r8, 136",
        "    add         r10, 16",
        "    dec         ebx",
        f"    jnz         {L}_row_loop",
        "    add         r12, 256",
        "    inc         r13d",
        f"    cmp         r13d, {n_blks}",
        f"    jb          {L}_blk_outer",
        f"    jmp         {L}_epilogue",
        "",
        ".p2align 4",
        f"{L}_zero_out:",
        "    vxorps      xmm0, xmm0, xmm0",
        "    xor         eax, eax",
        f"{L}_zero_loop:",
        "    vmovups     XMMWORD PTR [rdx + rax], xmm0",
        "    add         rax, 16",
        f"    cmp         rax, {M * 4}",
        f"    jb          {L}_zero_loop",
        "",
        f"{L}_epilogue:",
    ])

    emit_epilogue(lines, layout, symbol, uses_ymm=True)
    _emit_batch_wrapper(lines, symbol, M, N, abi)
    emit_rodata_section(lines, abi)
    lines.extend([
        ".balign 32",
        f"{L}_abs_mask:",
        "    .long 0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff",
        f"{L}_clamp_pos:",
        "    .word 8191, 8191, 8191, 8191, 8191, 8191, 8191, 8191, 8191, 8191, 8191, 8191, 8191, 8191, 8191, 8191",
        f"{L}_clamp_neg:",
        "    .word -8191, -8191, -8191, -8191, -8191, -8191, -8191, -8191, -8191, -8191, -8191, -8191, -8191, -8191, -8191, -8191",
        f"{L}_q_shifts:",
        f"    .long {q_vals}",
        f"{L}_xq_max_f:",
        f"    .long 0x{_f32_bits(_HKLS_XQ_MAX):08x}",
        f"{L}_inv_xq_max_f:",
        f"    .long 0x{_f32_bits(1.0 / _HKLS_XQ_MAX):08x}",
        ".balign 32",
        f"{L}_data:",
    ])
    _emit_bytes(lines, blob_all)
    emit_file_footer(lines, abi)

    meta = {"method_id": "n08_hkls_korobov", "abi": abi, **sm, "n_blks": n_blks, "blob_bytes": len(blob_all)}
    return "\n".join(lines), meta


# ==============================================================================
# 7. n11_gcpa8_closure — Crossed-Product Graded SIMD Algebra G4/G8 Closure
# ==============================================================================
_GCPA_IMM = {0: 0xE4, 1: 0xB1, 2: 0x4E, 3: 0x1B}


def emit_n11_gcpa8_closure(
    W: np.ndarray,
    symbol: str = "nr_s6_n11_gcpa8_closure",
    abi: str = "win64",
) -> tuple[str, dict[str, Any]]:
    W_pad, sm = pad_matrix_2d(W, align_m=32, align_n=8)
    M, N = sm["pad_m"], sm["pad_n"]
    nb_m, nb_n = M // 8, N // 8
    blks = W_pad.astype(np.float64).reshape(nb_m, 8, nb_n, 8).transpose(0, 2, 1, 3)
    idx_i = np.arange(8)
    all_c = np.stack([blks[:, :, idx_i, idx_i ^ g] for g in range(8)], axis=2)  # (nb_m, nb_n, 8, 8)
    total_e = float(np.sum(all_c * all_c))

    blk_e = np.sum(all_c * all_c, axis=(2, 3))
    g_e = np.sum(all_c * all_c, axis=(0, 1, 3)) / (total_e + 1e-30)
    g4_frac = float(np.sum(g_e[:4]))
    flat_e = blk_e.ravel()
    order = np.argsort(flat_e)[::-1]
    cum = np.cumsum(flat_e[order]) / (total_e + 1e-30)
    n_keep999 = int(np.searchsorted(cum, 0.999)) + 1
    total_blks = nb_m * nb_n

    pfx = f".L_{symbol}"
    lines: list[str] = []

    if total_e < 1e-24 or n_keep999 / total_blks <= 0.35 or g4_frac >= 0.65:
        # Sparse block-CSR G8 or G4 path
        if total_e < 1e-24:
            grades = (0, 1, 2, 3)
            row_blocks: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(nb_m)]
            policy = "zero_empty"
        elif n_keep999 / total_blks <= 0.35:
            grades = (0, 1, 2, 3, 4, 5, 6, 7)
            mask = np.zeros(total_blks, dtype=bool)
            mask[order[: min(n_keep999, total_blks)]] = True
            mask = mask.reshape(nb_m, nb_n)
            row_blocks = [[(bj, all_c[bi, bj, :, :].astype(np.float32)) for bj in range(nb_n) if mask[bi, bj]] for bi in range(nb_m)]
            policy = "sparse_g8"
        else:
            grades = (0, 1, 2, 3)
            c_g4 = all_c[:, :, 0:4, :]
            fg4 = np.sum(c_g4 * c_g4, axis=(2, 3)).ravel()
            og4 = np.argsort(fg4)[::-1]
            cg4 = np.cumsum(fg4[og4]) / (float(np.sum(fg4)) + 1e-30)
            if g4_frac >= 0.99:
                keep_n = min(int(np.searchsorted(cg4, 0.999999)) + 1, total_blks)
            else:
                keep_n = min(int(np.searchsorted(cg4, 0.96)) + 1, max(nb_m, total_blks // 2))
            mask = np.zeros(total_blks, dtype=bool)
            mask[og4[:keep_n]] = True
            mask = mask.reshape(nb_m, nb_n)
            row_blocks = [[(bj, c_g4[bi, bj, :, :].astype(np.float32)) for bj in range(nb_n) if mask[bi, bj]] for bi in range(nb_m)]
            policy = "sparse_g4"

        K = len(grades)
        row_counts = np.array([len(r) for r in row_blocks], dtype=np.uint32)
        bj_offs = [bj * 32 for row in row_blocks for bj, _ in row]
        coeff_chunks = [np.ascontiguousarray(arr, dtype=np.float32) for row in row_blocks for _, arr in row]
        in_lane = [(idx, g) for idx, g in enumerate(grades) if g < 4]
        cross_lane = [(idx, g) for idx, g in enumerate(grades) if g >= 4]

        layout = emit_prologue(lines, symbol, abi=abi, save_gprs=("rbx",), save_xmms=(), local_bytes=0, n_args=2)
        lines.extend([
            f"    lea         r8, [rip + {pfx}_W]",
            f"    lea         r9, [rip + {pfx}_rowcnt]",
            f"    lea         r10, [rip + {pfx}_bjoff]",
            f"    mov         ebx, {nb_m}",
            ".p2align 4",
            f"{pfx}_row:",
            "    vxorps      ymm0, ymm0, ymm0",
            "    mov         r11d, DWORD PTR [r9]",
            "    add         r9, 4",
            "    test        r11d, r11d",
            f"    jz          {pfx}_store_y",
            "    vxorps      ymm1, ymm1, ymm1",
            "    vxorps      ymm2, ymm2, ymm2",
            "    vxorps      ymm3, ymm3, ymm3",
            ".p2align 4",
            f"{pfx}_blk:",
            "    mov         eax, DWORD PTR [r10]",
            "    add         r10, 4",
            "    vmovups     ymm4, YMMWORD PTR [rcx + rax]",
        ])
        acc_i = 0
        for k_idx, g in in_lane:
            disp = f" + {k_idx * 32}" if k_idx > 0 else ""
            if g == 0:
                lines.append(f"    vfmadd231ps ymm{acc_i & 3}, ymm4, YMMWORD PTR [r8{disp}]")
            else:
                lines.append(f"    vpermilps   ymm5, ymm4, 0x{_GCPA_IMM[g]:02x}")
                lines.append(f"    vfmadd231ps ymm{acc_i & 3}, ymm5, YMMWORD PTR [r8{disp}]")
            acc_i += 1
        if cross_lane:
            lines.append("    vperm2f128  ymm4, ymm4, ymm4, 0x01")
            for k_idx, g in cross_lane:
                disp = f" + {k_idx * 32}" if k_idx > 0 else ""
                sg = g & 3
                if sg == 0:
                    lines.append(f"    vfmadd231ps ymm{acc_i & 3}, ymm4, YMMWORD PTR [r8{disp}]")
                else:
                    lines.append(f"    vpermilps   ymm5, ymm4, 0x{_GCPA_IMM[sg]:02x}")
                    lines.append(f"    vfmadd231ps ymm{acc_i & 3}, ymm5, YMMWORD PTR [r8{disp}]")
                acc_i += 1
        lines.extend([
            f"    add         r8, {K * 32}",
            "    dec         r11d",
            f"    jnz         {pfx}_blk",
            "    vaddps      ymm0, ymm0, ymm1",
            "    vaddps      ymm2, ymm2, ymm3",
            "    vaddps      ymm0, ymm0, ymm2",
            f"{pfx}_store_y:",
            "    vmovups     YMMWORD PTR [rdx], ymm0",
            "    add         rdx, 32",
            "    dec         ebx",
            f"    jnz         {pfx}_row",
        ])
        emit_epilogue(lines, layout, symbol, uses_ymm=True)
        _emit_batch_wrapper(lines, symbol, M, N, abi)
        emit_rodata_section(lines, abi)
        lines.extend([".balign 32", f"{pfx}_W:"])
        if coeff_chunks:
            _emit_f32_array(lines, np.concatenate(coeff_chunks, axis=0))
        else:
            lines.append("    .long 0x00000000")
        lines.extend([".balign 4", f"{pfx}_rowcnt:"])
        _emit_u32_array(lines, row_counts)
        lines.extend([".balign 4", f"{pfx}_bjoff:"])
        if bj_offs:
            _emit_u32_array(lines, np.array(bj_offs, dtype=np.uint32))
        else:
            lines.append("    .long 0x00000000")
        emit_file_footer(lines, abi)
    else:
        # Dense 4-block-row unrolled G2 in-lane path (0 stack, 0 XMM saves)
        grades = tuple(sorted(int(x) for x in np.argsort(g_e[:4])[::-1][:2]))
        K = len(grades)
        dense_c = np.ascontiguousarray(all_c[:, :, list(grades), :], dtype=np.float32)
        packed = np.ascontiguousarray(dense_c.reshape(nb_m // 4, 4, nb_n, K, 8).transpose(0, 2, 3, 1, 4), dtype=np.float32)
        policy = "dense_g2"

        layout = emit_prologue(lines, symbol, abi=abi, save_gprs=(), save_xmms=(), local_bytes=0, n_args=2)
        lines.extend([
            f"    lea         r8, [rip + {pfx}_W]",
            f"    mov         r11d, {nb_m // 4}",
            ".p2align 4",
            f"{pfx}_bi_loop:",
            "    vxorps      ymm0, ymm0, ymm0",
            "    vxorps      ymm1, ymm1, ymm1",
            "    vxorps      ymm2, ymm2, ymm2",
            "    vxorps      ymm3, ymm3, ymm3",
            "    mov         r9, rcx",
            f"    mov         r10d, {nb_n}",
            ".p2align 4",
            f"{pfx}_bj_loop:",
            "    vmovups     ymm4, YMMWORD PTR [r9]",
        ])
        for k_idx, g in enumerate(grades):
            base_off = k_idx * 128
            if g == 0:
                src_reg = "ymm4"
            else:
                lines.append(f"    vpermilps   ymm5, ymm4, 0x{_GCPA_IMM[g]:02x}")
                src_reg = "ymm5"
            for ri in range(4):
                off = base_off + ri * 32
                disp = f" + {off}" if off > 0 else ""
                lines.append(f"    vfmadd231ps ymm{ri}, {src_reg}, YMMWORD PTR [r8{disp}]")
        lines.extend([
            f"    add         r8, {K * 128}",
            "    add         r9, 32",
            "    dec         r10d",
            f"    jnz         {pfx}_bj_loop",
            "    vmovups     YMMWORD PTR [rdx], ymm0",
            "    vmovups     YMMWORD PTR [rdx + 32], ymm1",
            "    vmovups     YMMWORD PTR [rdx + 64], ymm2",
            "    vmovups     YMMWORD PTR [rdx + 96], ymm3",
            "    add         rdx, 128",
            "    dec         r11d",
            f"    jnz         {pfx}_bi_loop",
        ])
        emit_epilogue(lines, layout, symbol, uses_ymm=True)
        _emit_batch_wrapper(lines, symbol, M, N, abi)
        emit_rodata_section(lines, abi)
        lines.extend([".balign 32", f"{pfx}_W:"])
        _emit_f32_array(lines, packed)
        emit_file_footer(lines, abi)

    meta = {"method_id": "n11_gcpa8_closure", "abi": abi, **sm, "policy": policy, "grades": list(grades)}
    return "\n".join(lines), meta


# ==============================================================================
# 8. n12_t4_core_closure — 4th-Order Kronecker-Subspace Core + Diagonal Bypass
# ==============================================================================
@dataclass
class _T4Op:
    n: int
    P: int
    Q: int
    r1: int
    r2: int
    U1: np.ndarray
    U2: np.ndarray
    V1: np.ndarray
    V2: np.ndarray
    G: np.ndarray
    D: np.ndarray
    has_diag: bool


def _t4_config(n: int) -> tuple[int, int, int, int]:
    presets = {64: (8, 8, 4, 4), 128: (8, 16, 4, 4), 256: (16, 16, 8, 8), 512: (16, 32, 8, 8)}
    if n in presets:
        return presets[n]
    Q = 32 if n >= 256 else 8
    P = n // Q
    r1 = min(8, max(2, P))
    r2 = 8 if Q >= 16 else 4
    while (r1 * r2) % 8 != 0 and r1 > 1:
        r1 -= 1
    return P, Q, r1, r2


def _fit_t4_core(W: np.ndarray) -> _T4Op:
    W64 = np.ascontiguousarray(W, dtype=np.float64)
    N = W64.shape[0]
    P, Q, r1, r2 = _t4_config(N)
    total_e = float(np.sum(W64 * W64))
    if total_e < 1e-24:
        return _T4Op(N, P, Q, r1, r2, np.zeros((P, r1)), np.zeros((Q, r2)), np.zeros((P, r1)), np.zeros((Q, r2)), np.zeros((r1 * r2, r1 * r2)), np.zeros(N), False)

    D = np.zeros(N, dtype=np.float64)
    has_diag = False
    U1 = np.zeros((P, r1), dtype=np.float64)
    U2 = np.zeros((Q, r2), dtype=np.float64)
    V1 = np.zeros((P, r1), dtype=np.float64)
    V2 = np.zeros((Q, r2), dtype=np.float64)
    G_mat = np.zeros((r1 * r2, r1 * r2), dtype=np.float64)

    for outer in range(2):
        R_mat = W64 - np.diag(D) if has_diag else W64
        T = R_mat.reshape(P, Q, P, Q)
        if outer == 0:
            U1 = np.linalg.svd(T.reshape(P, -1), full_matrices=False)[0][:, :r1]
            U2 = np.linalg.svd(T.transpose(1, 0, 2, 3).reshape(Q, -1), full_matrices=False)[0][:, :r2]
            V1 = np.linalg.svd(T.transpose(2, 0, 1, 3).reshape(P, -1), full_matrices=False)[0][:, :r1]
            V2 = np.linalg.svd(T.transpose(3, 0, 1, 2).reshape(Q, -1), full_matrices=False)[0][:, :r2]
        for _ in range(2):
            Tv = np.tensordot(np.tensordot(T, V2, axes=([3], [0])), V1, axes=([2], [0]))
            U1 = np.linalg.svd(np.tensordot(Tv, U2, axes=([1], [0])).reshape(P, -1), full_matrices=False)[0][:, :r1]
            U2 = np.linalg.svd(np.tensordot(Tv, U1, axes=([0], [0])).reshape(Q, -1), full_matrices=False)[0][:, :r2]
            Tu = np.tensordot(np.tensordot(T, U2, axes=([1], [0])), U1, axes=([0], [0]))
            V1 = np.linalg.svd(np.tensordot(Tu, V2, axes=([1], [0])).reshape(P, -1), full_matrices=False)[0][:, :r1]
            V2 = np.linalg.svd(np.tensordot(Tu, V1, axes=([0], [0])).reshape(Q, -1), full_matrices=False)[0][:, :r2]

        C_t = np.tensordot(np.tensordot(np.tensordot(T, U1, axes=([0], [0])), U2, axes=([0], [0])), V1, axes=([0], [0]))
        G_t = np.tensordot(C_t, V2, axes=([0], [0]))
        G_mat = G_t.reshape(r1 * r2, r1 * r2)
        Wr = np.tensordot(np.tensordot(np.tensordot(np.tensordot(G_t, U1, axes=([0], [1])), U2, axes=([0], [1])), V1, axes=([0], [1])), V2, axes=([0], [1]))
        D_new = np.diag(W64 - Wr.reshape(N, N))
        if float(np.sum(D_new * D_new)) > max(0.01, 2.5 / N) * total_e:
            D, has_diag = D_new, True
        else:
            D, has_diag = np.zeros(N, dtype=np.float64), False
            break
    return _T4Op(N, P, Q, r1, r2, U1, U2, V1, V2, G_mat, D, has_diag)


def emit_n12_t4_core_closure(
    W: np.ndarray,
    symbol: str = "nr_s6_n12_t4_core_closure",
    abi: str = "win64",
) -> tuple[str, dict[str, Any]]:
    W_sq, sm = _pad_square(W, align=64, min_size=64)
    op = _fit_t4_core(W_sq)
    P, Q, r1, r2 = op.P, op.Q, op.r1, op.r2
    R = r1 * r2
    Q_vec, R_vec = Q // 8, R // 8
    buf_t2_bytes = R * 4
    buf_t1_s_bytes = max(R * 4, r1 * Q * 4)
    local_bytes = buf_t2_bytes + buf_t1_s_bytes

    pfx = f".L_{symbol}"
    lines: list[str] = []
    layout = emit_prologue(
        lines, symbol, abi=abi, save_gprs=("rbp", "rbx", "rsi", "rdi", "r12"),
        save_xmms=tuple(range(6, 10)), local_bytes=local_bytes, n_args=2, align32=True,
    )
    buf_t2_off = layout.local_base
    buf_t1_s_off = buf_t2_off + buf_t2_bytes

    # Stage 1: t_1 = vec_row(V_1^T X V_2)
    lines.extend([
        f"    lea         r8, [rip + {pfx}_V1T]",
        f"    lea         r10, [rip + {pfx}_V2T]",
        f"    lea         rdi, [rsp + {buf_t1_s_off}]",
        f"    mov         ebx, {r1}",
        ".p2align 4",
        f"{pfx}_st1_a:",
    ])
    for k in range(Q_vec):
        lines.append(f"    vxorps      ymm{k}, ymm{k}, ymm{k}")
    lines.extend([
        "    mov         r9, rcx",
        f"    mov         r11d, {P}",
        ".p2align 4",
        f"{pfx}_st1_p:",
        "    vbroadcastss ymm5, DWORD PTR [r8]",
        "    add         r8, 4",
    ])
    for k in range(Q_vec):
        disp = f" + {k * 32}" if k > 0 else ""
        lines.append(f"    vfmadd231ps ymm{k}, ymm5, YMMWORD PTR [r9{disp}]")
    lines.extend([f"    add         r9, {Q * 4}", "    dec         r11d", f"    jnz         {pfx}_st1_p"])

    row_stride_q = Q * 4
    for grp in range(r2 // 4):
        base_b = grp * 4 * row_stride_q
        for ri in range(4):
            off = base_b + ri * row_stride_q
            disp = f" + {off}" if off > 0 else ""
            lines.append(f"    vmulps      ymm{6 + ri}, ymm0, YMMWORD PTR [r10{disp}]")
        for k in range(1, Q_vec):
            for ri in range(4):
                lines.append(f"    vfmadd231ps ymm{6 + ri}, ymm{k}, YMMWORD PTR [r10 + {base_b + ri * row_stride_q + k * 32}]")
        lines.extend([
            "    vhaddps     ymm6, ymm6, ymm7",
            "    vhaddps     ymm8, ymm8, ymm9",
            "    vhaddps     ymm6, ymm6, ymm8",
            "    vextractf128 xmm7, ymm6, 1",
            "    vaddps      xmm6, xmm6, xmm7",
            "    vmovups     XMMWORD PTR [rdi], xmm6",
            "    add         rdi, 16",
        ])
    lines.extend(["    dec         ebx", f"    jnz         {pfx}_st1_a"])

    # Stage 2: t_2 = G * t_1 -> [rsp + buf_t2_off]
    for j in range(R_vec):
        lines.append(f"    vxorps      ymm{j}, ymm{j}, ymm{j}")
    lines.extend([
        f"    lea         r8, [rip + {pfx}_GT]",
        f"    lea         r9, [rsp + {buf_t1_s_off}]",
        f"    mov         r10d, {R}",
        ".p2align 4",
        f"{pfx}_st2_k:",
        "    vbroadcastss ymm8, DWORD PTR [r9]",
        "    add         r9, 4",
    ])
    for j in range(R_vec):
        disp = f" + {j * 32}" if j > 0 else ""
        lines.append(f"    vfmadd231ps ymm{j}, ymm8, YMMWORD PTR [r8{disp}]")
    lines.extend([f"    add         r8, {R * 4}", "    dec         r10d", f"    jnz         {pfx}_st2_k"])
    for j in range(R_vec):
        lines.append(f"    vmovups     YMMWORD PTR [rsp + {buf_t2_off + j * 32}], ymm{j}")

    # Stage 3a: S = T_2 * U_2^T
    lines.extend([
        f"    lea         r9, [rsp + {buf_t2_off}]",
        f"    lea         rdi, [rsp + {buf_t1_s_off}]",
        f"    lea         rsi, [rip + {pfx}_U2T]",
        f"    mov         ebx, {r1}",
        ".p2align 4",
        f"{pfx}_st3a_a:",
    ])
    for k in range(Q_vec):
        lines.append(f"    vxorps      ymm{k}, ymm{k}, ymm{k}")
    lines.extend(["    mov         r8, rsi", f"    mov         r10d, {r2}", ".p2align 4", f"{pfx}_st3a_b:", "    vbroadcastss ymm5, DWORD PTR [r9]", "    add         r9, 4"])
    for k in range(Q_vec):
        disp = f" + {k * 32}" if k > 0 else ""
        lines.append(f"    vfmadd231ps ymm{k}, ymm5, YMMWORD PTR [r8{disp}]")
    lines.extend([f"    add         r8, {Q * 4}", "    dec         r10d", f"    jnz         {pfx}_st3a_b"])
    for k in range(Q_vec):
        disp = f" + {k * 32}" if k > 0 else ""
        lines.append(f"    vmovups     YMMWORD PTR [rdi{disp}], ymm{k}")
    lines.extend([f"    add         rdi, {Q * 4}", "    dec         ebx", f"    jnz         {pfx}_st3a_a"])

    # Stage 3b: Y = U_1 * S (+ D * X)
    lines.extend([f"    lea         r8, [rip + {pfx}_U1]", f"    lea         rsi, [rsp + {buf_t1_s_off}]", "    mov         rdi, rdx"])
    if op.has_diag:
        lines.extend([f"    lea         r11, [rip + {pfx}_D]", "    mov         r12, rcx"])
    lines.extend([f"    mov         ebx, {P}", ".p2align 4", f"{pfx}_st3b_p:"])
    if op.has_diag:
        for k in range(Q_vec):
            disp = f" + {k * 32}" if k > 0 else ""
            lines.append(f"    vmovups     ymm{k}, YMMWORD PTR [r12{disp}]")
            lines.append(f"    vmulps      ymm{k}, ymm{k}, YMMWORD PTR [r11{disp}]")
        lines.extend([f"    add         r12, {Q * 4}", f"    add         r11, {Q * 4}"])
    else:
        for k in range(Q_vec):
            lines.append(f"    vxorps      ymm{k}, ymm{k}, ymm{k}")
    lines.extend(["    mov         r9, rsi", f"    mov         r10d, {r1}", ".p2align 4", f"{pfx}_st3b_a:", "    vbroadcastss ymm5, DWORD PTR [r8]", "    add         r8, 4"])
    for k in range(Q_vec):
        disp = f" + {k * 32}" if k > 0 else ""
        lines.append(f"    vfmadd231ps ymm{k}, ymm5, YMMWORD PTR [r9{disp}]")
    lines.extend([f"    add         r9, {Q * 4}", "    dec         r10d", f"    jnz         {pfx}_st3b_a"])
    for k in range(Q_vec):
        disp = f" + {k * 32}" if k > 0 else ""
        lines.append(f"    vmovups     YMMWORD PTR [rdi{disp}], ymm{k}")
    lines.extend([f"    add         rdi, {Q * 4}", "    dec         ebx", f"    jnz         {pfx}_st3b_p"])

    emit_epilogue(lines, layout, symbol, uses_ymm=True)
    _emit_batch_wrapper(lines, symbol, op.n, op.n, abi)
    emit_rodata_section(lines, abi)
    for tag, arr in (
        ("V1T", op.V1.T),
        ("V2T", op.V2.T),
        ("GT", op.G.T),
        ("U2T", op.U2.T),
        ("U1", op.U1),
    ):
        lines.extend([".balign 32", f"{pfx}_{tag}:"])
        _emit_f32_array(lines, arr)
    if op.has_diag:
        lines.extend([".balign 32", f"{pfx}_D:"])
        _emit_f32_array(lines, op.D)
    emit_file_footer(lines, abi)

    meta = {
        "method_id": "n12_t4_core_closure",
        "abi": abi,
        **sm,
        "P": P,
        "Q": Q,
        "r1": r1,
        "r2": r2,
        "has_diag": op.has_diag,
    }
    return "\n".join(lines), meta


# ==============================================================================
# Unified S6 Dispatcher
# ==============================================================================
_DISPATCH = {
    "e6_algebraic_compose": emit_e6_algebraic_compose,
    "e4_dynamic_sparse_outlier": emit_e4_dynamic_sparse_outlier,
    "n23_bi_yssr_ssm": emit_n23_bi_yssr_ssm,
    "n21_sr_smc": emit_n21_sr_smc,
    "n01_pm_alias_col2": emit_n01_pm_alias_col2,
    "n08_hkls_korobov": emit_n08_hkls_korobov,
    "n11_gcpa8_closure": emit_n11_gcpa8_closure,
    "n12_t4_core_closure": emit_n12_t4_core_closure,
}


def emit_classical_s6(
    kernel_id: str,
    W: np.ndarray,
    symbol: str | None = None,
    abi: str = "win64",
    **kwargs: Any,
) -> tuple[str, dict[str, Any]]:
    if kernel_id not in _DISPATCH:
        raise ValueError(f"Unknown S6 classical kernel {kernel_id!r}; expected one of {CLASSICAL_S6_KERNELS}")
    sym = symbol or f"nr_s6_{kernel_id}"
    return _DISPATCH[kernel_id](W, symbol=sym, abi=abi, **kwargs)
