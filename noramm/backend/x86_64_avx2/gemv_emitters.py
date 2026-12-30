"""
Dual-ABI (Win64 & Linux SysV) x86-64 AVX2+FMA3 Non-Restoring GEMV Kernel Emitters.

Emits all 10 Production GEMV Kernels (ALL-nta) + 3 Baseline GEMV Kernels:
  Production (10):
    1. nr_gemv_int8_u8rel_4row_nta
    2. nr_gemv_nf4_u8rel_4row_nta
    3. nr_gemv_nf3_u8rel_4row_nta
    4. nr_gemv_nf4_u8rel_1row_nta
    5. nr_gemv_nf3_u8rel_1row_nta
    6. nr_gemv_fused_wgate_wup_nf4_u8rel_4row_nta
    7. nr_gemv_wdown_col_nf4_u8rel_nta
    8. nr_gemv_wdown_col_nf3_u8rel_nta
    9. nr_gemv_lmhead_1bit_32row_nta
   10. nr_gemv_lmhead_bf16_sparse_1row
  Baselines (3):
   11. nr_gemv_base_f32_4row
   12. nr_gemv_base_bf16_4row
   13. nr_gemv_base_q4_0_4row

Every kernel enforces:
  - 0 .incbin, 0 dynamic allocs/memcpy, 0 B decompression buffers
  - max_stack <= 504 B (Win64 <= 488 B, SysV <= 328 B)
  - vzeroupper before ret
  - Total 10-kernel production .text <= 32 KiB L1i resident
"""

from __future__ import annotations

import struct

from ...core.primitives import NF3_F32, NF3_POS_U8, NF4_U8, _NF4_BF16_HI, _NF4_BF16_LO
from .abi import (
    STD_GPRS,
    STD_XMMS,
    emit_epilogue,
    emit_file_footer,
    emit_prologue,
    emit_rodata_section,
)


# ==============================================================================
# Shared Low-Level AVX2+FMA3 Helpers
# ==============================================================================
def _f32_hex(val: float) -> str:
    return f"0x{struct.unpack('<I', struct.pack('<f', float(val)))[0]:08x}"


def nf4_u8_lut_asm_bytes() -> str:
    b = NF4_U8.tolist()
    return ", ".join(f"0x{v:02x}" for v in (b + b))


def nf3_pos_u8_lut_asm_bytes() -> str:
    b16 = NF3_POS_U8.tolist() + [0] * 12
    return ", ".join(f"0x{v:02x}" for v in (b16 + b16))


def nf4_bf16_lo_asm_bytes() -> str:
    b = _NF4_BF16_LO.tolist()
    return ", ".join(f"0x{v:02x}" for v in (b + b))


def nf4_bf16_hi_asm_bytes() -> str:
    b = _NF4_BF16_HI.tolist()
    return ", ".join(f"0x{v:02x}" for v in (b + b))


def emit_hsum_4x_i32_to_xmm0(lines: list[str]) -> None:
    lines.extend([
        "    vpunpckldq  ymm4, ymm0, ymm1",
        "    vpunpckhdq  ymm5, ymm0, ymm1",
        "    vpaddd      ymm0, ymm4, ymm5",
        "    vpunpckldq  ymm4, ymm2, ymm3",
        "    vpunpckhdq  ymm5, ymm2, ymm3",
        "    vpaddd      ymm2, ymm4, ymm5",
        "    vpunpcklqdq ymm4, ymm0, ymm2",
        "    vpunpckhqdq ymm5, ymm0, ymm2",
        "    vpaddd      ymm0, ymm4, ymm5",
        "    vextracti128 xmm4, ymm0, 1",
        "    vpaddd      xmm0, xmm0, xmm4",
    ])


def _emit_nf3_sym_constants_load(lines: list[str], L: str) -> None:
    lines.extend([
        f"    vmovdqa     ymm14, YMMWORD PTR [rip + {L}_nf3_pos_lut]",
        f"    vmovdqa     ymm13, YMMWORD PTR [rip + {L}_sh0246]",
        f"    vmovdqa     ymm12, YMMWORD PTR [rip + {L}_shuf_hi1]",
        f"    vmovdqa     ymm11, YMMWORD PTR [rip + {L}_bitmask]",
        f"    vpbroadcastd ymm10, DWORD PTR [rip + {L}_ones_i16]",
        f"    vpbroadcastd ymm9, DWORD PTR [rip + {L}_mask03]",
    ])


def _emit_nf3_sym_constants_rdata(lines: list[str], L: str) -> None:
    shuf_hi1 = [0] * 8 + [1] * 8 + [2] * 8 + [3] * 8
    bitmask = [1, 2, 4, 8, 16, 32, 64, 128] * 4
    lines.extend([
        ".balign 32",
        f"{L}_nf3_pos_lut:",
        f"    .byte {nf3_pos_u8_lut_asm_bytes()}",
        ".balign 32",
        f"{L}_sh0246:",
        "    .quad 0, 2, 4, 6",
        ".balign 32",
        f"{L}_shuf_hi1:",
        f"    .byte {', '.join(str(v) for v in shuf_hi1)}",
        ".balign 32",
        f"{L}_bitmask:",
        f"    .byte {', '.join(f'0x{v:02x}' for v in bitmask)}",
        ".balign 16",
        f"{L}_ones_i16:",
        "    .long 0x00010001",
        f"{L}_mask03:",
        "    .long 0x03030303",
    ])


def _emit_nf3_sym_unpack32_1row(lines: list[str], ptr_expr: str) -> None:
    lines.extend([
        f"    vpbroadcastq ymm4, QWORD PTR [{ptr_expr}]",
        "    vpsrlvq     ymm4, ymm4, ymm13",
        "    vpand       ymm4, ymm4, ymm9",
        "    vpshufb     ymm4, ymm14, ymm4",
        f"    vpbroadcastd ymm5, DWORD PTR [{ptr_expr} + 8]",
        "    vpshufb     ymm5, ymm5, ymm12",
        "    vpand       ymm5, ymm5, ymm11",
        "    vpcmpeqb    ymm5, ymm5, ymm11",
        "    vpxor       ymm4, ymm4, ymm5",
    ])


def _emit_nf3_sym_pair_1limb_chunk(
    lines: list[str], ptrA: str, ptrB: str, dstA: int, dstB: int, first_chunk: bool
) -> None:
    lines.extend([
        f"    vpbroadcastq ymm4, QWORD PTR [{ptrA}]",
        f"    vpbroadcastq ymm7, QWORD PTR [{ptrB}]",
        "    vpsrlvq     ymm4, ymm4, ymm13",
        "    vpsrlvq     ymm7, ymm7, ymm13",
        "    vpand       ymm4, ymm4, ymm9",
        "    vpand       ymm7, ymm7, ymm9",
        "    vpshufb     ymm4, ymm14, ymm4",
        "    vpshufb     ymm7, ymm14, ymm7",
        f"    vpbroadcastd ymm5, DWORD PTR [{ptrA} + 8]",
        f"    vpbroadcastd ymm8, DWORD PTR [{ptrB} + 8]",
        "    vpshufb     ymm5, ymm5, ymm12",
        "    vpshufb     ymm8, ymm8, ymm12",
        "    vpand       ymm5, ymm5, ymm11",
        "    vpand       ymm8, ymm8, ymm11",
        "    vpcmpeqb    ymm5, ymm5, ymm11",
        "    vpcmpeqb    ymm8, ymm8, ymm11",
        "    vpxor       ymm4, ymm4, ymm5",
        "    vpxor       ymm7, ymm7, ymm8",
        "    vpmaddubsw  ymm4, ymm4, ymm6",
        "    vpmaddubsw  ymm7, ymm7, ymm6",
    ])
    if first_chunk:
        lines.extend([
            f"    vpmaddwd    ymm{dstA}, ymm4, ymm10",
            f"    vpmaddwd    ymm{dstB}, ymm7, ymm10",
        ])
    else:
        lines.extend([
            "    vpmaddwd    ymm4, ymm4, ymm10",
            "    vpmaddwd    ymm7, ymm7, ymm10",
            f"    vpaddd      ymm{dstA}, ymm{dstA}, ymm4",
            f"    vpaddd      ymm{dstB}, ymm{dstB}, ymm7",
        ])


def _emit_int8_u8_4row_1limb_block(lines: list[str], w_base: str, x_base: str) -> None:
    lines.extend([
        f"    vmovdqu     ymm6, YMMWORD PTR [{x_base} + 0]",
        f"    vmovdqu     ymm7, YMMWORD PTR [{x_base} + 32]",
        f"    vmovdqu     ymm8, YMMWORD PTR [{x_base} + 64]",
        f"    vmovdqu     ymm9, YMMWORD PTR [{x_base} + 96]",
    ])
    for r in range(4):
        off = 4 + r * 128
        lines.extend([
            f"    vmovdqu     ymm4, YMMWORD PTR [{w_base} + {off + 0}]",
            f"    vmovdqu     ymm5, YMMWORD PTR [{w_base} + {off + 32}]",
            "    vpmaddubsw  ymm4, ymm4, ymm6",
            "    vpmaddubsw  ymm5, ymm5, ymm7",
            "    vpmaddwd    ymm4, ymm4, ymm11",
            "    vpmaddwd    ymm5, ymm5, ymm11",
            f"    vpaddd      ymm{r}, ymm4, ymm5",
            f"    vmovdqu     ymm4, YMMWORD PTR [{w_base} + {off + 64}]",
            f"    vmovdqu     ymm5, YMMWORD PTR [{w_base} + {off + 96}]",
            "    vpmaddubsw  ymm4, ymm4, ymm8",
            "    vpmaddubsw  ymm5, ymm5, ymm9",
            "    vpmaddwd    ymm4, ymm4, ymm11",
            "    vpmaddwd    ymm5, ymm5, ymm11",
            "    vpaddd      ymm4, ymm4, ymm5",
            f"    vpaddd      ymm{r}, ymm{r}, ymm4",
        ])


def _emit_int8_u8_4row_2limb_block(lines: list[str], w_base: str, xhi_expr: str, xlo_expr: str) -> None:
    for half, w_rel, x_off in ((0, 4, 0), (1, 68, 64)):
        lines.extend([
            f"    vmovdqu     ymm6, YMMWORD PTR [{xhi_expr} + {x_off}]",
            f"    vmovdqu     ymm7, YMMWORD PTR [{xhi_expr} + {x_off + 32}]",
            f"    vmovdqu     ymm8, YMMWORD PTR [{xlo_expr} + {x_off}]",
            f"    vmovdqu     ymm9, YMMWORD PTR [{xlo_expr} + {x_off + 32}]",
        ])
        for r in range(4):
            off = w_rel + r * 128
            lines.extend([
                f"    vmovdqu     ymm4, YMMWORD PTR [{w_base} + {off}]",
                f"    vmovdqu     ymm5, YMMWORD PTR [{w_base} + {off + 32}]",
                "    vpmaddubsw  ymm10, ymm4, ymm6",
                "    vpmaddubsw  ymm12, ymm5, ymm7",
                "    vpaddw      ymm10, ymm10, ymm12",
                "    vpmaddwd    ymm10, ymm10, ymm11",
                "    vpslld      ymm10, ymm10, 6",
                "    vpmaddubsw  ymm4, ymm4, ymm8",
                "    vpmaddubsw  ymm5, ymm5, ymm9",
                "    vpaddw      ymm4, ymm4, ymm5",
                "    vpmaddwd    ymm4, ymm4, ymm11",
                "    vpaddd      ymm10, ymm10, ymm4",
            ])
            if half == 0:
                lines.append(f"    vmovdqa     ymm{r}, ymm10")
            else:
                lines.append(f"    vpaddd      ymm{r}, ymm{r}, ymm10")


def _emit_nf4_u8_4row_1limb_off4(lines: list[str], w_base: str, x_base: str) -> None:
    lines.extend([
        f"    vmovdqu     ymm6, YMMWORD PTR [{x_base} + 0]",
        f"    vmovdqu     ymm7, YMMWORD PTR [{x_base} + 32]",
        f"    vmovdqu     ymm4, YMMWORD PTR [{w_base} + 4]",
        f"    vmovdqu     ymm8, YMMWORD PTR [{w_base} + 68]",
        "    vpand       ymm5, ymm4, ymm13",
        "    vpand       ymm9, ymm8, ymm13",
        "    vpsrlw      ymm4, ymm4, 4",
        "    vpsrlw      ymm8, ymm8, 4",
        "    vpand       ymm4, ymm4, ymm13",
        "    vpand       ymm8, ymm8, ymm13",
        "    vpshufb     ymm5, ymm14, ymm5",
        "    vpshufb     ymm4, ymm14, ymm4",
        "    vpshufb     ymm9, ymm14, ymm9",
        "    vpshufb     ymm8, ymm14, ymm8",
        "    vpmaddubsw  ymm5, ymm5, ymm6",
        "    vpmaddubsw  ymm4, ymm4, ymm7",
        "    vpmaddubsw  ymm9, ymm9, ymm6",
        "    vpmaddubsw  ymm8, ymm8, ymm7",
        "    vpmaddwd    ymm5, ymm5, ymm11",
        "    vpmaddwd    ymm4, ymm4, ymm11",
        "    vpmaddwd    ymm9, ymm9, ymm11",
        "    vpmaddwd    ymm8, ymm8, ymm11",
        "    vpaddd      ymm0, ymm5, ymm4",
        "    vpaddd      ymm1, ymm9, ymm8",
        f"    vmovdqu     ymm4, YMMWORD PTR [{w_base} + 132]",
        f"    vmovdqu     ymm8, YMMWORD PTR [{w_base} + 196]",
        "    vpand       ymm5, ymm4, ymm13",
        "    vpand       ymm9, ymm8, ymm13",
        "    vpsrlw      ymm4, ymm4, 4",
        "    vpsrlw      ymm8, ymm8, 4",
        "    vpand       ymm4, ymm4, ymm13",
        "    vpand       ymm8, ymm8, ymm13",
        "    vpshufb     ymm5, ymm14, ymm5",
        "    vpshufb     ymm4, ymm14, ymm4",
        "    vpshufb     ymm9, ymm14, ymm9",
        "    vpshufb     ymm8, ymm14, ymm8",
        "    vpmaddubsw  ymm5, ymm5, ymm6",
        "    vpmaddubsw  ymm4, ymm4, ymm7",
        "    vpmaddubsw  ymm9, ymm9, ymm6",
        "    vpmaddubsw  ymm8, ymm8, ymm7",
        "    vpmaddwd    ymm5, ymm5, ymm11",
        "    vpmaddwd    ymm4, ymm4, ymm11",
        "    vpmaddwd    ymm9, ymm9, ymm11",
        "    vpmaddwd    ymm8, ymm8, ymm11",
        "    vpaddd      ymm2, ymm5, ymm4",
        "    vpaddd      ymm3, ymm9, ymm8",
        f"    vmovdqu     ymm6, YMMWORD PTR [{x_base} + 64]",
        f"    vmovdqu     ymm7, YMMWORD PTR [{x_base} + 96]",
        f"    vmovdqu     ymm4, YMMWORD PTR [{w_base} + 36]",
        f"    vmovdqu     ymm8, YMMWORD PTR [{w_base} + 100]",
        "    vpand       ymm5, ymm4, ymm13",
        "    vpand       ymm9, ymm8, ymm13",
        "    vpsrlw      ymm4, ymm4, 4",
        "    vpsrlw      ymm8, ymm8, 4",
        "    vpand       ymm4, ymm4, ymm13",
        "    vpand       ymm8, ymm8, ymm13",
        "    vpshufb     ymm5, ymm14, ymm5",
        "    vpshufb     ymm4, ymm14, ymm4",
        "    vpshufb     ymm9, ymm14, ymm9",
        "    vpshufb     ymm8, ymm14, ymm8",
        "    vpmaddubsw  ymm5, ymm5, ymm6",
        "    vpmaddubsw  ymm4, ymm4, ymm7",
        "    vpmaddubsw  ymm9, ymm9, ymm6",
        "    vpmaddubsw  ymm8, ymm8, ymm7",
        "    vpmaddwd    ymm5, ymm5, ymm11",
        "    vpmaddwd    ymm4, ymm4, ymm11",
        "    vpmaddwd    ymm9, ymm9, ymm11",
        "    vpmaddwd    ymm8, ymm8, ymm11",
        "    vpaddd      ymm5, ymm5, ymm4",
        "    vpaddd      ymm9, ymm9, ymm8",
        "    vpaddd      ymm0, ymm0, ymm5",
        "    vpaddd      ymm1, ymm1, ymm9",
        f"    vmovdqu     ymm4, YMMWORD PTR [{w_base} + 164]",
        f"    vmovdqu     ymm8, YMMWORD PTR [{w_base} + 228]",
        "    vpand       ymm5, ymm4, ymm13",
        "    vpand       ymm9, ymm8, ymm13",
        "    vpsrlw      ymm4, ymm4, 4",
        "    vpsrlw      ymm8, ymm8, 4",
        "    vpand       ymm4, ymm4, ymm13",
        "    vpand       ymm8, ymm8, ymm13",
        "    vpshufb     ymm5, ymm14, ymm5",
        "    vpshufb     ymm4, ymm14, ymm4",
        "    vpshufb     ymm9, ymm14, ymm9",
        "    vpshufb     ymm8, ymm14, ymm8",
        "    vpmaddubsw  ymm5, ymm5, ymm6",
        "    vpmaddubsw  ymm4, ymm4, ymm7",
        "    vpmaddubsw  ymm9, ymm9, ymm6",
        "    vpmaddubsw  ymm8, ymm8, ymm7",
        "    vpmaddwd    ymm5, ymm5, ymm11",
        "    vpmaddwd    ymm4, ymm4, ymm11",
        "    vpmaddwd    ymm9, ymm9, ymm11",
        "    vpmaddwd    ymm8, ymm8, ymm11",
        "    vpaddd      ymm5, ymm5, ymm4",
        "    vpaddd      ymm9, ymm9, ymm8",
        "    vpaddd      ymm2, ymm2, ymm5",
        "    vpaddd      ymm3, ymm3, ymm9",
    ])


def _emit_nf4_u8_4row_1limb_off264_reuse_hi(lines: list[str], w_base: str, x_base: str) -> None:
    """Compute W_up NF4 1-limb dot reusing ymm6/ymm7 = x_hi[64..127] from W_gate first."""
    lines.extend([
        f"    vmovdqu     ymm4, YMMWORD PTR [{w_base} + 296]",
        f"    vmovdqu     ymm8, YMMWORD PTR [{w_base} + 360]",
        "    vpand       ymm5, ymm4, ymm13",
        "    vpand       ymm9, ymm8, ymm13",
        "    vpsrlw      ymm4, ymm4, 4",
        "    vpsrlw      ymm8, ymm8, 4",
        "    vpand       ymm4, ymm4, ymm13",
        "    vpand       ymm8, ymm8, ymm13",
        "    vpshufb     ymm5, ymm14, ymm5",
        "    vpshufb     ymm4, ymm14, ymm4",
        "    vpshufb     ymm9, ymm14, ymm9",
        "    vpshufb     ymm8, ymm14, ymm8",
        "    vpmaddubsw  ymm5, ymm5, ymm6",
        "    vpmaddubsw  ymm4, ymm4, ymm7",
        "    vpmaddubsw  ymm9, ymm9, ymm6",
        "    vpmaddubsw  ymm8, ymm8, ymm7",
        "    vpmaddwd    ymm5, ymm5, ymm11",
        "    vpmaddwd    ymm4, ymm4, ymm11",
        "    vpmaddwd    ymm9, ymm9, ymm11",
        "    vpmaddwd    ymm8, ymm8, ymm11",
        "    vpaddd      ymm0, ymm5, ymm4",
        "    vpaddd      ymm1, ymm9, ymm8",
        f"    vmovdqu     ymm4, YMMWORD PTR [{w_base} + 424]",
        f"    vmovdqu     ymm8, YMMWORD PTR [{w_base} + 488]",
        "    vpand       ymm5, ymm4, ymm13",
        "    vpand       ymm9, ymm8, ymm13",
        "    vpsrlw      ymm4, ymm4, 4",
        "    vpsrlw      ymm8, ymm8, 4",
        "    vpand       ymm4, ymm4, ymm13",
        "    vpand       ymm8, ymm8, ymm13",
        "    vpshufb     ymm5, ymm14, ymm5",
        "    vpshufb     ymm4, ymm14, ymm4",
        "    vpshufb     ymm9, ymm14, ymm9",
        "    vpshufb     ymm8, ymm14, ymm8",
        "    vpmaddubsw  ymm5, ymm5, ymm6",
        "    vpmaddubsw  ymm4, ymm4, ymm7",
        "    vpmaddubsw  ymm9, ymm9, ymm6",
        "    vpmaddubsw  ymm8, ymm8, ymm7",
        "    vpmaddwd    ymm5, ymm5, ymm11",
        "    vpmaddwd    ymm4, ymm4, ymm11",
        "    vpmaddwd    ymm9, ymm9, ymm11",
        "    vpmaddwd    ymm8, ymm8, ymm11",
        "    vpaddd      ymm2, ymm5, ymm4",
        "    vpaddd      ymm3, ymm9, ymm8",
        f"    vmovdqu     ymm6, YMMWORD PTR [{x_base} + 0]",
        f"    vmovdqu     ymm7, YMMWORD PTR [{x_base} + 32]",
        f"    vmovdqu     ymm4, YMMWORD PTR [{w_base} + 264]",
        f"    vmovdqu     ymm8, YMMWORD PTR [{w_base} + 328]",
        "    vpand       ymm5, ymm4, ymm13",
        "    vpand       ymm9, ymm8, ymm13",
        "    vpsrlw      ymm4, ymm4, 4",
        "    vpsrlw      ymm8, ymm8, 4",
        "    vpand       ymm4, ymm4, ymm13",
        "    vpand       ymm8, ymm8, ymm13",
        "    vpshufb     ymm5, ymm14, ymm5",
        "    vpshufb     ymm4, ymm14, ymm4",
        "    vpshufb     ymm9, ymm14, ymm9",
        "    vpshufb     ymm8, ymm14, ymm8",
        "    vpmaddubsw  ymm5, ymm5, ymm6",
        "    vpmaddubsw  ymm4, ymm4, ymm7",
        "    vpmaddubsw  ymm9, ymm9, ymm6",
        "    vpmaddubsw  ymm8, ymm8, ymm7",
        "    vpmaddwd    ymm5, ymm5, ymm11",
        "    vpmaddwd    ymm4, ymm4, ymm11",
        "    vpmaddwd    ymm9, ymm9, ymm11",
        "    vpmaddwd    ymm8, ymm8, ymm11",
        "    vpaddd      ymm5, ymm5, ymm4",
        "    vpaddd      ymm9, ymm9, ymm8",
        "    vpaddd      ymm0, ymm0, ymm5",
        "    vpaddd      ymm1, ymm1, ymm9",
        f"    vmovdqu     ymm4, YMMWORD PTR [{w_base} + 392]",
        f"    vmovdqu     ymm8, YMMWORD PTR [{w_base} + 456]",
        "    vpand       ymm5, ymm4, ymm13",
        "    vpand       ymm9, ymm8, ymm13",
        "    vpsrlw      ymm4, ymm4, 4",
        "    vpsrlw      ymm8, ymm8, 4",
        "    vpand       ymm4, ymm4, ymm13",
        "    vpand       ymm8, ymm8, ymm13",
        "    vpshufb     ymm5, ymm14, ymm5",
        "    vpshufb     ymm4, ymm14, ymm4",
        "    vpshufb     ymm9, ymm14, ymm9",
        "    vpshufb     ymm8, ymm14, ymm8",
        "    vpmaddubsw  ymm5, ymm5, ymm6",
        "    vpmaddubsw  ymm4, ymm4, ymm7",
        "    vpmaddubsw  ymm9, ymm9, ymm6",
        "    vpmaddubsw  ymm8, ymm8, ymm7",
        "    vpmaddwd    ymm5, ymm5, ymm11",
        "    vpmaddwd    ymm4, ymm4, ymm11",
        "    vpmaddwd    ymm9, ymm9, ymm11",
        "    vpmaddwd    ymm8, ymm8, ymm11",
        "    vpaddd      ymm5, ymm5, ymm4",
        "    vpaddd      ymm9, ymm9, ymm8",
        "    vpaddd      ymm2, ymm2, ymm5",
        "    vpaddd      ymm3, ymm3, ymm9",
    ])


def _emit_nf4_u8_4row_2limb_off4(lines: list[str], w_base: str, xhi_expr: str, xlo_expr: str) -> None:
    for half, w_off, x_off in ((0, 4, 0), (1, 36, 64)):
        lines.extend([
            f"    vmovdqu     ymm6, YMMWORD PTR [{xhi_expr} + {x_off}]",
            f"    vmovdqu     ymm7, YMMWORD PTR [{xhi_expr} + {x_off + 32}]",
            f"    vmovdqu     ymm8, YMMWORD PTR [{xlo_expr} + {x_off}]",
            f"    vmovdqu     ymm9, YMMWORD PTR [{xlo_expr} + {x_off + 32}]",
        ])
        for r in range(4):
            lines.extend([
                f"    vmovdqu     ymm4, YMMWORD PTR [{w_base} + {w_off + r * 64}]",
                "    vpand       ymm5, ymm4, ymm13",
                "    vpsrlw      ymm4, ymm4, 4",
                "    vpand       ymm4, ymm4, ymm13",
                "    vpshufb     ymm5, ymm14, ymm5",
                "    vpshufb     ymm4, ymm14, ymm4",
                "    vpmaddubsw  ymm10, ymm5, ymm6",
                "    vpmaddubsw  ymm12, ymm4, ymm7",
                "    vpaddw      ymm10, ymm10, ymm12",
                "    vpmaddwd    ymm10, ymm10, ymm11",
                "    vpslld      ymm10, ymm10, 6",
                "    vpmaddubsw  ymm5, ymm5, ymm8",
                "    vpmaddubsw  ymm4, ymm4, ymm9",
                "    vpaddw      ymm5, ymm5, ymm4",
                "    vpmaddwd    ymm5, ymm5, ymm11",
                "    vpaddd      ymm10, ymm10, ymm5",
            ])
            if half == 0:
                lines.append(f"    vmovdqa     ymm{r}, ymm10")
            else:
                lines.append(f"    vpaddd      ymm{r}, ymm{r}, ymm10")


def _emit_nf3_sym_4row_1limb_off4(lines: list[str], w_base: str, x_base: str) -> None:
    for c in range(4):
        lines.append(f"    vmovdqu     ymm6, YMMWORD PTR [{x_base} + {c * 32}]")
        off0 = 4 + c * 48
        _emit_nf3_sym_pair_1limb_chunk(lines, f"{w_base} + {off0}", f"{w_base} + {off0 + 12}", 0, 1, c == 0)
        _emit_nf3_sym_pair_1limb_chunk(lines, f"{w_base} + {off0 + 24}", f"{w_base} + {off0 + 36}", 2, 3, c == 0)


def _emit_nf3_sym_4row_2limb_off4(lines: list[str], w_base: str, xhi_expr: str, xlo_expr: str) -> None:
    for c in range(4):
        lines.extend([
            f"    vmovdqu     ymm6, YMMWORD PTR [{xhi_expr} + {c * 32}]",
            f"    vmovdqu     ymm7, YMMWORD PTR [{xlo_expr} + {c * 32}]",
        ])
        for r in range(4):
            off = 4 + c * 48 + r * 12
            _emit_nf3_sym_unpack32_1row(lines, f"{w_base} + {off}")
            lines.extend([
                "    vpmaddubsw  ymm5, ymm4, ymm6",
                "    vpmaddwd    ymm5, ymm5, ymm10",
                "    vpslld      ymm5, ymm5, 6",
                "    vpmaddubsw  ymm4, ymm4, ymm7",
                "    vpmaddwd    ymm4, ymm4, ymm10",
            ])
            if c == 0:
                lines.append(f"    vpaddd      ymm{r}, ymm5, ymm4")
            else:
                lines.append("    vpaddd      ymm5, ymm5, ymm4")
                lines.append(f"    vpaddd      ymm{r}, ymm{r}, ymm5")


def _emit_nf4_u8_2row_1blk(
    lines: list[str], wA: str, wB: str, w_off: int, x_base: str, x_off: int, dstA: int, dstB: int
) -> None:
    lines.extend([
        f"    vmovdqu     ymm6, YMMWORD PTR [{x_base} + {x_off}]",
        f"    vmovdqu     ymm7, YMMWORD PTR [{x_base} + {x_off + 32}]",
        f"    vmovdqu     ymm4, YMMWORD PTR [{wA} + {w_off}]",
        f"    vmovdqu     ymm8, YMMWORD PTR [{wB} + {w_off}]",
        "    vpand       ymm5, ymm4, ymm13",
        "    vpand       ymm9, ymm8, ymm13",
        "    vpsrlw      ymm4, ymm4, 4",
        "    vpsrlw      ymm8, ymm8, 4",
        "    vpand       ymm4, ymm4, ymm13",
        "    vpand       ymm8, ymm8, ymm13",
        "    vpshufb     ymm5, ymm14, ymm5",
        "    vpshufb     ymm4, ymm14, ymm4",
        "    vpshufb     ymm9, ymm14, ymm9",
        "    vpshufb     ymm8, ymm14, ymm8",
        "    vpmaddubsw  ymm5, ymm5, ymm6",
        "    vpmaddubsw  ymm4, ymm4, ymm7",
        "    vpmaddubsw  ymm9, ymm9, ymm6",
        "    vpmaddubsw  ymm8, ymm8, ymm7",
        "    vpmaddwd    ymm5, ymm5, ymm11",
        "    vpmaddwd    ymm4, ymm4, ymm11",
        "    vpmaddwd    ymm9, ymm9, ymm11",
        "    vpmaddwd    ymm8, ymm8, ymm11",
        f"    vpaddd      ymm{dstA}, ymm5, ymm4",
        f"    vpaddd      ymm{dstB}, ymm9, ymm8",
        f"    vmovdqu     ymm6, YMMWORD PTR [{x_base} + {x_off + 64}]",
        f"    vmovdqu     ymm7, YMMWORD PTR [{x_base} + {x_off + 96}]",
        f"    vmovdqu     ymm4, YMMWORD PTR [{wA} + {w_off + 32}]",
        f"    vmovdqu     ymm8, YMMWORD PTR [{wB} + {w_off + 32}]",
        "    vpand       ymm5, ymm4, ymm13",
        "    vpand       ymm9, ymm8, ymm13",
        "    vpsrlw      ymm4, ymm4, 4",
        "    vpsrlw      ymm8, ymm8, 4",
        "    vpand       ymm4, ymm4, ymm13",
        "    vpand       ymm8, ymm8, ymm13",
        "    vpshufb     ymm5, ymm14, ymm5",
        "    vpshufb     ymm4, ymm14, ymm4",
        "    vpshufb     ymm9, ymm14, ymm9",
        "    vpshufb     ymm8, ymm14, ymm8",
        "    vpmaddubsw  ymm5, ymm5, ymm6",
        "    vpmaddubsw  ymm4, ymm4, ymm7",
        "    vpmaddubsw  ymm9, ymm9, ymm6",
        "    vpmaddubsw  ymm8, ymm8, ymm7",
        "    vpmaddwd    ymm5, ymm5, ymm11",
        "    vpmaddwd    ymm4, ymm4, ymm11",
        "    vpmaddwd    ymm9, ymm9, ymm11",
        "    vpmaddwd    ymm8, ymm8, ymm11",
        "    vpaddd      ymm5, ymm5, ymm4",
        "    vpaddd      ymm9, ymm9, ymm8",
        f"    vpaddd      ymm{dstA}, ymm{dstA}, ymm5",
        f"    vpaddd      ymm{dstB}, ymm{dstB}, ymm9",
    ])


def _emit_nf4_u8_1row_1limb(lines: list[str], w_base: str, w_off: int, x_base: str, x_off: int, dst_ymm: int) -> None:
    lines.extend([
        f"    vmovdqu     ymm4, YMMWORD PTR [{w_base} + {w_off}]",
        "    vpand       ymm5, ymm4, ymm13",
        "    vpsrlw      ymm4, ymm4, 4",
        "    vpand       ymm4, ymm4, ymm13",
        "    vpshufb     ymm5, ymm14, ymm5",
        "    vpshufb     ymm4, ymm14, ymm4",
        f"    vpmaddubsw  ymm5, ymm5, YMMWORD PTR [{x_base} + {x_off}]",
        f"    vpmaddubsw  ymm4, ymm4, YMMWORD PTR [{x_base} + {x_off + 32}]",
        "    vpmaddwd    ymm5, ymm5, ymm11",
        "    vpmaddwd    ymm4, ymm4, ymm11",
        f"    vpaddd      ymm{dst_ymm}, ymm5, ymm4",
        f"    vmovdqu     ymm4, YMMWORD PTR [{w_base} + {w_off + 32}]",
        "    vpand       ymm5, ymm4, ymm13",
        "    vpsrlw      ymm4, ymm4, 4",
        "    vpand       ymm4, ymm4, ymm13",
        "    vpshufb     ymm5, ymm14, ymm5",
        "    vpshufb     ymm4, ymm14, ymm4",
        f"    vpmaddubsw  ymm5, ymm5, YMMWORD PTR [{x_base} + {x_off + 64}]",
        f"    vpmaddubsw  ymm4, ymm4, YMMWORD PTR [{x_base} + {x_off + 96}]",
        "    vpmaddwd    ymm5, ymm5, ymm11",
        "    vpmaddwd    ymm4, ymm4, ymm11",
        "    vpaddd      ymm5, ymm5, ymm4",
        f"    vpaddd      ymm{dst_ymm}, ymm{dst_ymm}, ymm5",
    ])


def _emit_nf4_u8_1row_2limb(lines: list[str], w_base: str, xhi_expr: str, xlo_expr: str, dst_ymm: int) -> None:
    for half, w_off, x_off in ((0, 0, 0), (1, 32, 64)):
        lines.extend([
            f"    vmovdqu     ymm4, YMMWORD PTR [{w_base} + {w_off}]",
            "    vpand       ymm5, ymm4, ymm13",
            "    vpsrlw      ymm4, ymm4, 4",
            "    vpand       ymm4, ymm4, ymm13",
            "    vpshufb     ymm5, ymm14, ymm5",
            "    vpshufb     ymm4, ymm14, ymm4",
            f"    vpmaddubsw  ymm6, ymm5, YMMWORD PTR [{xhi_expr} + {x_off}]",
            f"    vpmaddubsw  ymm7, ymm4, YMMWORD PTR [{xhi_expr} + {x_off + 32}]",
            "    vpaddw      ymm6, ymm6, ymm7",
            "    vpmaddwd    ymm6, ymm6, ymm11",
            "    vpslld      ymm6, ymm6, 6",
            f"    vpmaddubsw  ymm5, ymm5, YMMWORD PTR [{xlo_expr} + {x_off}]",
            f"    vpmaddubsw  ymm4, ymm4, YMMWORD PTR [{xlo_expr} + {x_off + 32}]",
            "    vpaddw      ymm5, ymm5, ymm4",
            "    vpmaddwd    ymm5, ymm5, ymm11",
            "    vpaddd      ymm6, ymm6, ymm5",
        ])
        if half == 0:
            lines.append(f"    vmovdqa     ymm{dst_ymm}, ymm6")
        else:
            lines.append(f"    vpaddd      ymm{dst_ymm}, ymm{dst_ymm}, ymm6")


def _emit_nf3_sym_2row_1blk(
    lines: list[str], wA: str, wB: str, w_off: int, x_base: str, x_off: int, dstA: int, dstB: int
) -> None:
    for c in range(4):
        lines.append(f"    vmovdqu     ymm6, YMMWORD PTR [{x_base} + {x_off + c * 32}]")
        _emit_nf3_sym_pair_1limb_chunk(
            lines, f"{wA} + {w_off + c * 12}", f"{wB} + {w_off + c * 12}", dstA, dstB, c == 0
        )


def _emit_nf3_sym_1row_1limb(lines: list[str], w_base: str, w_off: int, x_base: str, x_off: int, dst_ymm: int) -> None:
    for c in range(4):
        _emit_nf3_sym_unpack32_1row(lines, f"{w_base} + {w_off + c * 12}")
        lines.append(f"    vpmaddubsw  ymm4, ymm4, YMMWORD PTR [{x_base} + {x_off + c * 32}]")
        if c == 0:
            lines.append(f"    vpmaddwd    ymm{dst_ymm}, ymm4, ymm10")
        else:
            lines.append("    vpmaddwd    ymm4, ymm4, ymm10")
            lines.append(f"    vpaddd      ymm{dst_ymm}, ymm{dst_ymm}, ymm4")


def _emit_nf3_sym_1row_2limb(lines: list[str], w_base: str, xhi_expr: str, xlo_expr: str, dst_ymm: int) -> None:
    for c in range(4):
        _emit_nf3_sym_unpack32_1row(lines, f"{w_base} + {c * 12}")
        lines.extend([
            f"    vpmaddubsw  ymm5, ymm4, YMMWORD PTR [{xhi_expr} + {c * 32}]",
            "    vpmaddwd    ymm5, ymm5, ymm10",
            "    vpslld      ymm5, ymm5, 6",
            f"    vpmaddubsw  ymm4, ymm4, YMMWORD PTR [{xlo_expr} + {c * 32}]",
            "    vpmaddwd    ymm4, ymm4, ymm10",
        ])
        if c == 0:
            lines.append(f"    vpaddd      ymm{dst_ymm}, ymm5, ymm4")
        else:
            lines.append("    vpaddd      ymm5, ymm5, ymm4")
            lines.append(f"    vpaddd      ymm{dst_ymm}, ymm{dst_ymm}, ymm5")


def _emit_4row_sink_postloop(lines: list[str], L: str, b: int) -> None:
    lines.extend([
        f"{L}_check_sinks:",
        f"    mov         r9, QWORD PTR [rsp + {b + 0}]",
        "    mov         ebx, DWORD PTR [r9 + 84]",
        "    test        ebx, ebx",
        f"    jz          {L}_epilogue",
        "    mov         r13, QWORD PTR [r9 + 104]",
        "    test        r13, r13",
        f"    jz          {L}_epilogue",
        "    mov         r14, QWORD PTR [r9 + 112]",
        "    test        r14, r14",
        f"    jz          {L}_epilogue",
        "    mov         r12d, DWORD PTR [r9 + 120]",
        "    mov         r15, r12",
        "    shl         r15, 8",
        "    shl         r12d, 2",
        f"    mov         r10d, DWORD PTR [rsp + {b + 16}]",
        f"    mov         r11d, DWORD PTR [rsp + {b + 20}]",
        "    shl         r10d, 2",
        "    shl         r11d, 2",
        f"    mov         rdi, QWORD PTR [rsp + {b + 8}]",
        ".p2align 4",
        f"{L}_sink_loop:",
        "    mov         edx, DWORD PTR [r13]",
        "    mov         eax, edx",
        "    sub         eax, r10d",
        "    cmp         eax, r11d",
        f"    jae         {L}_sink_next",
        "    mov         rsi, QWORD PTR [r9 + 48]",
        "    mov         r8, r14",
        "    vxorps      ymm0, ymm0, ymm0",
        "    vxorps      ymm1, ymm1, ymm1",
        "    vxorps      ymm2, ymm2, ymm2",
        "    vxorps      ymm3, ymm3, ymm3",
        "    mov         ecx, r12d",
        ".p2align 4",
        f"{L}_sink_dot:",
        "    vpmovzxwd   ymm4, XMMWORD PTR [r8]",
        "    vpslld      ymm4, ymm4, 16",
        "    vfmadd231ps ymm0, ymm4, YMMWORD PTR [rsi]",
        "    vpmovzxwd   ymm5, XMMWORD PTR [r8 + 16]",
        "    vpslld      ymm5, ymm5, 16",
        "    vfmadd231ps ymm1, ymm5, YMMWORD PTR [rsi + 32]",
        "    vpmovzxwd   ymm6, XMMWORD PTR [r8 + 32]",
        "    vpslld      ymm6, ymm6, 16",
        "    vfmadd231ps ymm2, ymm6, YMMWORD PTR [rsi + 64]",
        "    vpmovzxwd   ymm7, XMMWORD PTR [r8 + 48]",
        "    vpslld      ymm7, ymm7, 16",
        "    vfmadd231ps ymm3, ymm7, YMMWORD PTR [rsi + 96]",
        "    add         r8, 64",
        "    add         rsi, 128",
        "    dec         ecx",
        f"    jnz         {L}_sink_dot",
        "    vaddps      ymm0, ymm0, ymm1",
        "    vaddps      ymm2, ymm2, ymm3",
        "    vaddps      ymm0, ymm0, ymm2",
        "    vextractf128 xmm1, ymm0, 1",
        "    vaddps      xmm0, xmm0, xmm1",
        "    vhaddps     xmm0, xmm0, xmm0",
        "    vhaddps     xmm0, xmm0, xmm0",
        f"    mov         rsi, QWORD PTR [rsp + {b + 32}]",
        "    test        rsi, rsi",
        f"    jz          {L}_sink_no_bias",
        "    vaddss      xmm0, xmm0, DWORD PTR [rsi + rdx*4]",
        f"{L}_sink_no_bias:",
        "    vmovss      DWORD PTR [rdi + rax*4], xmm0",
        f"{L}_sink_next:",
        "    add         r13, 4",
        "    add         r14, r15",
        "    dec         ebx",
        f"    jnz         {L}_sink_loop",
    ])


# ==============================================================================
# Kernels 1, 2, 3: 4-Row Block-128 ALL-NTA (int8, nf4, nf3)
# ==============================================================================
def _gen_4row_nta_asm(fmt: str, abi: str = "win64") -> str:
    assert fmt in ("int8", "nf4", "nf3")
    symbol = f"nr_gemv_{fmt}_u8rel_4row_nta"
    L = f".L_{symbol}"
    blk_bytes = {"int8": 516, "nf4": 260, "nf3": 196}[fmt]

    lines: list[str] = []
    layout = emit_prologue(lines, symbol, abi=abi, save_gprs=STD_GPRS, save_xmms=STD_XMMS, local_bytes=56, n_args=1)
    b = layout.local_base

    lines.extend([
        f"    mov         QWORD PTR [rsp + {b + 0}], rcx",
        "    mov         r12, QWORD PTR [rcx + 0]",
        "    mov         r13, QWORD PTR [rcx + 8]",
        "    mov         r14, QWORD PTR [rcx + 16]",
        "    mov         rbp, QWORD PTR [rcx + 24]",
        "    mov         rdx, QWORD PTR [rcx + 56]",
        f"    mov         QWORD PTR [rsp + {b + 8}], rdx",
        "    mov         eax, DWORD PTR [rcx + 64]",
        f"    mov         DWORD PTR [rsp + {b + 16}], eax",
        "    mov         ebx, DWORD PTR [rcx + 68]",
        f"    mov         DWORD PTR [rsp + {b + 20}], ebx",
        "    test        ebx, ebx",
        f"    jz          {L}_epilogue",
        "    mov         r15d, DWORD PTR [rcx + 120]",
        f"    mov         DWORD PTR [rsp + {b + 48}], r15d",
        "    test        r15d, r15d",
        f"    jz          {L}_epilogue",
        f"    imul        r10, r15, {blk_bytes}",
        "    add         r10, 8",
        f"    mov         QWORD PTR [rsp + {b + 40}], r10",
    ])

    if fmt == "int8":
        lines.append(f"    vpbroadcastd ymm11, DWORD PTR [rip + {L}_ones_i16]")
    elif fmt == "nf4":
        lines.extend([
            f"    vmovdqa     ymm14, YMMWORD PTR [rip + {L}_nf4_u8_lut]",
            f"    vpbroadcastd ymm13, DWORD PTR [rip + {L}_mask0f]",
            f"    vpbroadcastd ymm11, DWORD PTR [rip + {L}_ones_i16]",
        ])
    else:
        _emit_nf3_sym_constants_load(lines, L)

    lines.extend([
        "    mov         r8, rax",
        "    imul        r8, r10",
        "    add         r8, QWORD PTR [rcx + 88]",
        "    xor         r9, r9",
        f"    mov         QWORD PTR [rsp + {b + 24}], r9",
        f"    mov         QWORD PTR [rsp + {b + 32}], r9",
        "    cmp         DWORD PTR [rcx + 80], 0",
        f"    je          {L}_bias_ready",
        "    mov         r9, QWORD PTR [rcx + 96]",
        "    test        r9, r9",
        f"    jz          {L}_bias_ready",
        f"    mov         QWORD PTR [rsp + {b + 32}], r9",
        "    shl         rax, 4",
        "    add         r9, rax",
        f"    mov         QWORD PTR [rsp + {b + 24}], r9",
        f"{L}_bias_ready:",
        "    cmp         DWORD PTR [rcx + 72], r15d",
        f"    jne         {L}_gen_row",
        "    cmp         DWORD PTR [rcx + 76], 0",
        f"    jne         {L}_gen_row",
        "",
        ".p2align 4",
        f"{L}_fast_row:",
        "    vxorps      xmm15, xmm15, xmm15",
        "    lea         r11, [r8 + 8]",
        "    mov         rcx, r12",
        "    xor         rsi, rsi",
        ".p2align 4",
        f"{L}_fast_blk:",
    ])

    if fmt == "int8":
        _emit_int8_u8_4row_1limb_block(lines, "r11", "rcx")
    elif fmt == "nf4":
        _emit_nf4_u8_4row_1limb_off4(lines, "r11", "rcx")
    else:
        _emit_nf3_sym_4row_1limb_off4(lines, "r11", "rcx")

    emit_hsum_4x_i32_to_xmm0(lines)
    if fmt == "nf3":
        lines.append("    vpslld      xmm0, xmm0, 1")
    lines.extend([
        "    vpbroadcastd xmm4, DWORD PTR [rbp + rsi*4]",
        "    vpsubd      xmm0, xmm0, xmm4",
        "    vcvtdq2ps   xmm0, xmm0",
        "    vpmovzxbd   xmm4, DWORD PTR [r11]",
        "    vcvtdq2ps   xmm4, xmm4",
        "    vbroadcastss xmm5, DWORD PTR [r14 + rsi*4]",
        "    vmulps      xmm4, xmm4, xmm5",
        "    vfmadd231ps xmm15, xmm0, xmm4",
        "    lea         rdi, [r11 + r10]",
        "    prefetchnta BYTE PTR [rdi + 0]",
        "    prefetchnta BYTE PTR [rdi + 64]",
        "    prefetchnta BYTE PTR [rdi + 128]",
        "    prefetchnta BYTE PTR [rdi + 192]",
    ])
    if fmt == "int8":
        lines.extend([
            "    prefetchnta BYTE PTR [rdi + 256]",
            "    prefetchnta BYTE PTR [rdi + 320]",
            "    prefetchnta BYTE PTR [rdi + 384]",
            "    prefetchnta BYTE PTR [rdi + 448]",
        ])
    lines.extend([
        f"    add         r11, {blk_bytes}",
        "    add         rcx, 128",
        "    inc         rsi",
        "    cmp         rsi, r15",
        f"    jb          {L}_fast_blk",
        "    vpmovzxwd   xmm4, QWORD PTR [r8]",
        "    vpslld      xmm4, xmm4, 16",
        "    vmulps      xmm15, xmm15, xmm4",
        f"    mov         rax, QWORD PTR [rsp + {b + 24}]",
        "    test        rax, rax",
        f"    jz          {L}_fast_no_bias",
        "    vaddps      xmm15, xmm15, XMMWORD PTR [rax]",
        "    add         rax, 16",
        f"    mov         QWORD PTR [rsp + {b + 24}], rax",
        f"{L}_fast_no_bias:",
        "    vmovups     XMMWORD PTR [rdx], xmm15",
        "    add         rdx, 16",
        "    add         r8, r10",
        "    dec         ebx",
        f"    jnz         {L}_fast_row",
        f"    jmp         {L}_check_sinks",
        "",
        ".p2align 4",
        f"{L}_gen_row:",
        "    vxorps      xmm15, xmm15, xmm15",
        f"    mov         r9, QWORD PTR [rsp + {b + 0}]",
        "    mov         r15, QWORD PTR [r9 + 32]",
        "    mov         r10d, DWORD PTR [r9 + 72]",
        "    test        r10d, r10d",
        f"    jz          {L}_do_2l",
        ".p2align 4",
        f"{L}_loop_1l:",
        "    movzx       rsi, WORD PTR [r15]",
        "    add         r15, 2",
        "    mov         rcx, rsi",
        "    shl         rcx, 7",
        "    add         rcx, r12",
        f"    imul        rax, rsi, {blk_bytes}",
        "    lea         r11, [r8 + rax + 8]",
    ])

    if fmt == "int8":
        _emit_int8_u8_4row_1limb_block(lines, "r11", "rcx")
    elif fmt == "nf4":
        _emit_nf4_u8_4row_1limb_off4(lines, "r11", "rcx")
    else:
        _emit_nf3_sym_4row_1limb_off4(lines, "r11", "rcx")

    emit_hsum_4x_i32_to_xmm0(lines)
    if fmt == "nf3":
        lines.append("    vpslld      xmm0, xmm0, 1")
    lines.extend([
        "    vpbroadcastd xmm4, DWORD PTR [rbp + rsi*4]",
        "    vpsubd      xmm0, xmm0, xmm4",
        "    vcvtdq2ps   xmm0, xmm0",
        "    vpmovzxbd   xmm4, DWORD PTR [r11]",
        "    vcvtdq2ps   xmm4, xmm4",
        "    vbroadcastss xmm5, DWORD PTR [r14 + rsi*4]",
        "    vmulps      xmm4, xmm4, xmm5",
        "    vfmadd231ps xmm15, xmm0, xmm4",
        "    dec         r10d",
        f"    jnz         {L}_loop_1l",
        "",
        f"{L}_do_2l:",
        "    mov         r15, QWORD PTR [r9 + 40]",
        "    mov         r10d, DWORD PTR [r9 + 76]",
        "    test        r10d, r10d",
        f"    jz          {L}_gen_store",
        ".p2align 4",
        f"{L}_loop_2l:",
        "    movzx       rsi, WORD PTR [r15]",
        "    add         r15, 2",
        "    mov         rcx, rsi",
        "    shl         rcx, 7",
        f"    imul        rax, rsi, {blk_bytes}",
        "    lea         r11, [r8 + rax + 8]",
    ])

    if fmt == "int8":
        _emit_int8_u8_4row_2limb_block(lines, "r11", "r12 + rcx", "r13 + rcx")
    elif fmt == "nf4":
        _emit_nf4_u8_4row_2limb_off4(lines, "r11", "r12 + rcx", "r13 + rcx")
    else:
        _emit_nf3_sym_4row_2limb_off4(lines, "r11", "r12 + rcx", "r13 + rcx")

    emit_hsum_4x_i32_to_xmm0(lines)
    if fmt == "nf3":
        lines.append("    vpslld      xmm0, xmm0, 1")
    lines.extend([
        "    vpbroadcastd xmm4, DWORD PTR [rbp + rsi*4]",
        "    vpsubd      xmm0, xmm0, xmm4",
        "    vcvtdq2ps   xmm0, xmm0",
        "    vpmovzxbd   xmm4, DWORD PTR [r11]",
        "    vcvtdq2ps   xmm4, xmm4",
        "    vbroadcastss xmm5, DWORD PTR [r14 + rsi*4]",
        "    vmulps      xmm4, xmm4, xmm5",
        "    vfmadd231ps xmm15, xmm0, xmm4",
        "    dec         r10d",
        f"    jnz         {L}_loop_2l",
        "",
        f"{L}_gen_store:",
        "    vpmovzxwd   xmm4, QWORD PTR [r8]",
        "    vpslld      xmm4, xmm4, 16",
        "    vmulps      xmm15, xmm15, xmm4",
        f"    mov         rax, QWORD PTR [rsp + {b + 24}]",
        "    test        rax, rax",
        f"    jz          {L}_gen_no_bias",
        "    vaddps      xmm15, xmm15, XMMWORD PTR [rax]",
        "    add         rax, 16",
        f"    mov         QWORD PTR [rsp + {b + 24}], rax",
        f"{L}_gen_no_bias:",
        "    vmovups     XMMWORD PTR [rdx], xmm15",
        "    add         rdx, 16",
        f"    add         r8, QWORD PTR [rsp + {b + 40}]",
        "    dec         ebx",
        f"    jnz         {L}_gen_row",
        "",
    ])

    _emit_4row_sink_postloop(lines, L, b)

    lines.append(f"{L}_epilogue:")
    emit_epilogue(lines, layout, symbol, uses_ymm=True)
    emit_rodata_section(lines, abi)
    if fmt == "int8":
        lines.extend([
            ".balign 16",
            f"{L}_ones_i16:",
            "    .long 0x00010001",
        ])
    elif fmt == "nf4":
        lines.extend([
            ".balign 32",
            f"{L}_nf4_u8_lut:",
            f"    .byte {nf4_u8_lut_asm_bytes()}",
            ".balign 16",
            f"{L}_mask0f:",
            "    .long 0x0f0f0f0f",
            f"{L}_ones_i16:",
            "    .long 0x00010001",
        ])
    else:
        _emit_nf3_sym_constants_rdata(lines, L)
    emit_file_footer(lines, abi)
    return "\n".join(lines)


def gen_nr_gemv_int8_u8rel_4row_nta_asm(abi: str = "win64") -> str:
    return _gen_4row_nta_asm("int8", abi=abi)


def gen_nr_gemv_nf4_u8rel_4row_nta_asm(abi: str = "win64") -> str:
    return _gen_4row_nta_asm("nf4", abi=abi)


def gen_nr_gemv_nf3_u8rel_4row_nta_asm(abi: str = "win64") -> str:
    return _gen_4row_nta_asm("nf3", abi=abi)


# ==============================================================================
# Kernels 4 & 5: 1-Row Sparse/Contiguous ALL-NTA (nf4, nf3)
# ==============================================================================
def _gen_1row_nta_asm(fmt: str, abi: str = "win64") -> str:
    assert fmt in ("nf4", "nf3")
    symbol = f"nr_gemv_{fmt}_u8rel_1row_nta"
    L = f".L_{symbol}"
    blk_bytes = 64 if fmt == "nf4" else 48
    pair_bytes = 2 * blk_bytes
    pf_step = 64 if fmt == "nf4" else 48

    lines: list[str] = []
    layout = emit_prologue(lines, symbol, abi=abi, save_gprs=STD_GPRS, save_xmms=STD_XMMS, local_bytes=88, n_args=1)
    b = layout.local_base

    lines.extend([
        f"    mov         QWORD PTR [rsp + {b + 0}], rcx",
        "    mov         ebx, DWORD PTR [rcx + 68]",
        "    test        ebx, ebx",
        f"    jz          {L}_epilogue",
        "    mov         r15d, DWORD PTR [rcx + 88]",
        "    test        r15d, r15d",
        f"    jz          {L}_epilogue",
        f"    mov         QWORD PTR [rsp + {b + 24}], r15",
        "    lea         rax, [r15 + 2]",
        f"    mov         QWORD PTR [rsp + {b + 32}], rax",
        f"    imul        rax, r15, {blk_bytes + 1}",
        "    add         rax, 2",
        f"    mov         QWORD PTR [rsp + {b + 16}], rax",
        "    mov         r9, r15",
        "    and         r9, -2",
        f"    mov         QWORD PTR [rsp + {b + 40}], r9",
        "    mov         r9d, r15d",
        "    and         r9d, 1",
        f"    mov         DWORD PTR [rsp + {b + 80}], r9d",
        "    cmp         r15d, 12",
        f"    ja          {L}_pf_cfg_large",
        f"    mov         DWORD PTR [rsp + {b + 64}], 8",
        f"    mov         DWORD PTR [rsp + {b + 68}], 16",
        "    lea         r9, [rax * 4]",
        f"    mov         QWORD PTR [rsp + {b + 72}], r9",
        f"    jmp         {L}_pf_cfg_done",
        f"{L}_pf_cfg_large:",
        f"    mov         DWORD PTR [rsp + {b + 64}], 4",
        f"    mov         DWORD PTR [rsp + {b + 68}], 0",
        f"    mov         QWORD PTR [rsp + {b + 72}], 0",
        f"{L}_pf_cfg_done:",
        "    mov         r12, QWORD PTR [rcx + 0]",
        "    mov         r13, QWORD PTR [rcx + 8]",
        f"    mov         QWORD PTR [rsp + {b + 8}], r13",
        "    mov         r14, QWORD PTR [rcx + 16]",
        "    mov         rbp, QWORD PTR [rcx + 24]",
        "    mov         rdi, QWORD PTR [rcx + 48]",
        "    mov         rdx, QWORD PTR [rcx + 56]",
        "    mov         r8, QWORD PTR [rcx + 80]",
        "    test        rdi, rdi",
        f"    jnz         {L}_ptr_ready",
        "    mov         eax, DWORD PTR [rcx + 64]",
        f"    imul        rax, QWORD PTR [rsp + {b + 16}]",
        "    add         r8, rax",
        f"{L}_ptr_ready:",
    ])

    if fmt == "nf4":
        lines.extend([
            f"    vmovdqa     ymm14, YMMWORD PTR [rip + {L}_nf4_u8_lut]",
            f"    vpbroadcastd ymm13, DWORD PTR [rip + {L}_mask0f]",
            f"    vpbroadcastd ymm11, DWORD PTR [rip + {L}_ones_i16]",
        ])
    else:
        _emit_nf3_sym_constants_load(lines, L)

    lines.extend([
        "    cmp         DWORD PTR [rcx + 72], r15d",
        f"    jne         {L}_gen_row",
        "    cmp         DWORD PTR [rcx + 76], 0",
        f"    jne         {L}_gen_row",
        "",
        "    cmp         ebx, 2",
        f"    jb          {L}_fast_tail1",
        "    test        rdi, rdi",
        f"    jz          {L}_fast_row2",
        "    mov         ecx, 4",
        "    cmp         r15d, 12",
        f"    jbe         {L}_pf_init_cnt",
        "    mov         ecx, 2",
        f"{L}_pf_init_cnt:",
        "    cmp         ebx, ecx",
        "    cmovb       ecx, ebx",
        "    mov         rsi, rdi",
        f"    mov         r9, QWORD PTR [rsp + {b + 16}]",
        ".p2align 4",
        f"{L}_pf_init:",
        "    mov         eax, DWORD PTR [rsi]",
        "    add         rsi, 4",
        "    imul        rax, r9",
        "    add         rax, r8",
        "    prefetchnta BYTE PTR [rax + 0]",
        "    prefetchnta BYTE PTR [rax + 64]",
        "    prefetchnta BYTE PTR [rax + 128]",
        "    prefetchnta BYTE PTR [rax + 192]",
        "    dec         ecx",
        f"    jnz         {L}_pf_init",
        "",
        ".p2align 4",
        f"{L}_fast_row2:",
        "    test        rdi, rdi",
        f"    jz          {L}_fast2_contig",
        "    mov         eax, DWORD PTR [rdi]",
        "    mov         ecx, DWORD PTR [rdi + 4]",
        "    add         rdi, 8",
        f"    mov         r9, QWORD PTR [rsp + {b + 16}]",
        "    imul        rax, r9",
        "    imul        rcx, r9",
        "    lea         r11, [r8 + rax]",
        "    lea         r10, [r8 + rcx]",
        "    mov         rax, r11",
        "    mov         rcx, r10",
        f"    cmp         ebx, DWORD PTR [rsp + {b + 64}]",
        f"    jb          {L}_fast2_pf_set",
        f"    mov         esi, DWORD PTR [rsp + {b + 68}]",
        "    mov         eax, DWORD PTR [rdi + rsi]",
        "    mov         ecx, DWORD PTR [rdi + rsi + 4]",
        "    imul        rax, r9",
        "    imul        rcx, r9",
        "    add         rax, r8",
        "    add         rcx, r8",
        f"    jmp         {L}_fast2_pf_set",
        f"{L}_fast2_contig:",
        "    mov         r11, r8",
        f"    mov         r9, QWORD PTR [rsp + {b + 16}]",
        "    lea         r10, [r8 + r9]",
        "    lea         r8, [r10 + r9]",
        "    mov         rax, r11",
        "    mov         rcx, r10",
        f"    cmp         ebx, DWORD PTR [rsp + {b + 64}]",
        f"    jb          {L}_fast2_pf_set",
        f"    mov         rsi, QWORD PTR [rsp + {b + 72}]",
        "    lea         rax, [r8 + rsi]",
        "    lea         rcx, [rax + r9]",
        f"{L}_fast2_pf_set:",
        f"    mov         r9, QWORD PTR [rsp + {b + 16}]",
        "    prefetchnta BYTE PTR [rax]",
        "    prefetchnta BYTE PTR [rcx]",
        "    prefetchnta BYTE PTR [rax + r9 - 1]",
        "    prefetchnta BYTE PTR [rcx + r9 - 1]",
        f"    lea         rax, [rax + {pf_step}]",
        f"    lea         rcx, [rcx + {pf_step}]",
        f"    mov         QWORD PTR [rsp + {b + 48}], rax",
        f"    mov         QWORD PTR [rsp + {b + 56}], rcx",
        f"    mov         rsi, QWORD PTR [rsp + {b + 32}]",
        "    lea         r9, [r11 + rsi]",
        "    lea         r13, [r10 + rsi]",
        "    mov         r15, r12",
        "    xor         rsi, rsi",
        "    vxorps      xmm15, xmm15, xmm15",
        f"    cmp         QWORD PTR [rsp + {b + 40}], 0",
        f"    je          {L}_fast2_odd",
        ".p2align 4",
        f"{L}_fast2_pair:",
        f"    mov         rax, QWORD PTR [rsp + {b + 48}]",
        f"    mov         rcx, QWORD PTR [rsp + {b + 56}]",
        "    prefetchnta BYTE PTR [rax + 0]",
        f"    prefetchnta BYTE PTR [rax + {pf_step}]",
        "    prefetchnta BYTE PTR [rcx + 0]",
        f"    prefetchnta BYTE PTR [rcx + {pf_step}]",
        f"    add         rax, {pair_bytes}",
        f"    add         rcx, {pair_bytes}",
        f"    mov         QWORD PTR [rsp + {b + 48}], rax",
        f"    mov         QWORD PTR [rsp + {b + 56}], rcx",
    ])

    if fmt == "nf4":
        _emit_nf4_u8_2row_1blk(lines, "r9", "r13", 0, "r15", 0, 0, 2)
        _emit_nf4_u8_2row_1blk(lines, "r9", "r13", 64, "r15", 128, 1, 3)
    else:
        _emit_nf3_sym_2row_1blk(lines, "r9", "r13", 0, "r15", 0, 0, 2)
        _emit_nf3_sym_2row_1blk(lines, "r9", "r13", 48, "r15", 128, 1, 3)

    emit_hsum_4x_i32_to_xmm0(lines)
    if fmt == "nf3":
        lines.append("    vpslld      xmm0, xmm0, 1")
    lines.extend([
        "    vmovq       xmm4, QWORD PTR [rbp + rsi*4]",
        "    vpunpcklqdq xmm4, xmm4, xmm4",
        "    vpsubd      xmm0, xmm0, xmm4",
        "    vcvtdq2ps   xmm0, xmm0",
        "    movzx       eax, WORD PTR [r11 + rsi + 2]",
        "    movzx       ecx, WORD PTR [r10 + rsi + 2]",
        "    shl         ecx, 16",
        "    or          eax, ecx",
        "    vmovd       xmm4, eax",
        "    vpmovzxbd   xmm4, xmm4",
        "    vcvtdq2ps   xmm4, xmm4",
        "    vmovq       xmm5, QWORD PTR [r14 + rsi*4]",
        "    vpunpcklqdq xmm5, xmm5, xmm5",
        "    vmulps      xmm4, xmm4, xmm5",
        "    vfmadd231ps xmm15, xmm0, xmm4",
        f"    add         r9, {pair_bytes}",
        f"    add         r13, {pair_bytes}",
        "    add         r15, 256",
        "    add         rsi, 2",
        f"    cmp         rsi, QWORD PTR [rsp + {b + 40}]",
        f"    jb          {L}_fast2_pair",
        "",
        f"{L}_fast2_odd:",
        f"    cmp         DWORD PTR [rsp + {b + 80}], 0",
        f"    je          {L}_fast2_reduce",
        f"    mov         rax, QWORD PTR [rsp + {b + 48}]",
        f"    mov         rcx, QWORD PTR [rsp + {b + 56}]",
        "    prefetchnta BYTE PTR [rax]",
        "    prefetchnta BYTE PTR [rcx]",
    ])

    if fmt == "nf4":
        _emit_nf4_u8_2row_1blk(lines, "r9", "r13", 0, "r15", 0, 0, 2)
    else:
        _emit_nf3_sym_2row_1blk(lines, "r9", "r13", 0, "r15", 0, 0, 2)

    lines.extend([
        "    vpxor       ymm1, ymm1, ymm1",
        "    vpxor       ymm3, ymm3, ymm3",
    ])
    emit_hsum_4x_i32_to_xmm0(lines)
    if fmt == "nf3":
        lines.append("    vpslld      xmm0, xmm0, 1")
    lines.extend([
        "    vpbroadcastd xmm4, DWORD PTR [rbp + rsi*4]",
        "    vpsubd      xmm0, xmm0, xmm4",
        "    vcvtdq2ps   xmm0, xmm0",
        "    movzx       eax, BYTE PTR [r11 + rsi + 2]",
        "    movzx       ecx, BYTE PTR [r10 + rsi + 2]",
        "    shl         ecx, 16",
        "    or          eax, ecx",
        "    vmovd       xmm4, eax",
        "    vpmovzxbd   xmm4, xmm4",
        "    vcvtdq2ps   xmm4, xmm4",
        "    vbroadcastss xmm5, DWORD PTR [r14 + rsi*4]",
        "    vmulps      xmm4, xmm4, xmm5",
        "    vfmadd231ps xmm15, xmm0, xmm4",
        "",
        f"{L}_fast2_reduce:",
        "    vhaddps     xmm15, xmm15, xmm15",
        "    movzx       eax, WORD PTR [r11]",
        "    movzx       ecx, WORD PTR [r10]",
        "    shl         ecx, 16",
        "    or          eax, ecx",
        "    vmovd       xmm4, eax",
        "    vpmovzxwd   xmm4, xmm4",
        "    vpslld      xmm4, xmm4, 16",
        "    vmulps      xmm15, xmm15, xmm4",
        "    vmovq       QWORD PTR [rdx], xmm15",
        "    add         rdx, 8",
        "    sub         ebx, 2",
        "    cmp         ebx, 2",
        f"    jae         {L}_fast_row2",
        "",
        f"{L}_fast_tail1:",
        "    test        ebx, ebx",
        f"    jz          {L}_epilogue",
        "    test        rdi, rdi",
        f"    jz          {L}_fast1_contig",
        "    mov         eax, DWORD PTR [rdi]",
        f"    imul        rax, QWORD PTR [rsp + {b + 16}]",
        "    lea         r11, [r8 + rax]",
        f"    jmp         {L}_fast1_body",
        f"{L}_fast1_contig:",
        "    mov         r11, r8",
        f"{L}_fast1_body:",
        "    vxorps      xmm15, xmm15, xmm15",
        f"    mov         r9, QWORD PTR [rsp + {b + 32}]",
        "    add         r9, r11",
        "    mov         r15, r12",
        "    xor         rsi, rsi",
        f"    mov         rcx, QWORD PTR [rsp + {b + 24}]",
        ".p2align 4",
        f"{L}_fast1_blk:",
    ])

    if fmt == "nf4":
        _emit_nf4_u8_1row_1limb(lines, "r9", 0, "r15", 0, 0)
    else:
        _emit_nf3_sym_1row_1limb(lines, "r9", 0, "r15", 0, 0)

    lines.extend([
        "    vextracti128 xmm4, ymm0, 1",
        "    vpaddd      xmm0, xmm0, xmm4",
        "    vphaddd     xmm0, xmm0, xmm0",
        "    vphaddd     xmm0, xmm0, xmm0",
    ])
    if fmt == "nf3":
        lines.append("    vpslld      xmm0, xmm0, 1")
    lines.extend([
        "    vmovd       xmm4, DWORD PTR [rbp + rsi*4]",
        "    vpsubd      xmm0, xmm0, xmm4",
        "    vcvtdq2ps   xmm0, xmm0",
        "    movzx       eax, BYTE PTR [r11 + rsi + 2]",
        "    vcvtsi2ss   xmm4, xmm0, eax",
        "    vmulss      xmm4, xmm4, DWORD PTR [r14 + rsi*4]",
        "    vfmadd231ss xmm15, xmm0, xmm4",
        f"    add         r9, {blk_bytes}",
        "    add         r15, 128",
        "    inc         rsi",
        "    cmp         rsi, rcx",
        f"    jb          {L}_fast1_blk",
        "    movzx       eax, WORD PTR [r11]",
        "    shl         eax, 16",
        "    vmovd       xmm4, eax",
        "    vmulss      xmm15, xmm15, xmm4",
        "    vmovss      DWORD PTR [rdx], xmm15",
        f"    jmp         {L}_epilogue",
        "",
        ".p2align 4",
        f"{L}_gen_row:",
        "    test        rdi, rdi",
        f"    jz          {L}_gen_contig",
        "    mov         eax, DWORD PTR [rdi]",
        "    add         rdi, 4",
        f"    imul        rax, QWORD PTR [rsp + {b + 16}]",
        "    lea         r11, [r8 + rax]",
        f"    jmp         {L}_gen_body",
        f"{L}_gen_contig:",
        "    mov         r11, r8",
        f"    add         r8, QWORD PTR [rsp + {b + 16}]",
        f"{L}_gen_body:",
        "    vxorps      xmm15, xmm15, xmm15",
        f"    mov         r9, QWORD PTR [rsp + {b + 0}]",
        "    mov         r15, QWORD PTR [r9 + 32]",
        "    mov         r10d, DWORD PTR [r9 + 72]",
        "    test        r10d, r10d",
        f"    jz          {L}_gen_do_2l",
        ".p2align 4",
        f"{L}_gen_loop_1l:",
        "    movzx       rsi, WORD PTR [r15]",
        "    add         r15, 2",
        "    mov         rcx, rsi",
        "    shl         rcx, 7",
        "    add         rcx, r12",
        f"    imul        rax, rsi, {blk_bytes}",
        f"    add         rax, QWORD PTR [rsp + {b + 32}]",
        "    add         rax, r11",
    ])

    if fmt == "nf4":
        _emit_nf4_u8_1row_1limb(lines, "rax", 0, "rcx", 0, 0)
    else:
        _emit_nf3_sym_1row_1limb(lines, "rax", 0, "rcx", 0, 0)

    lines.extend([
        "    vextracti128 xmm4, ymm0, 1",
        "    vpaddd      xmm0, xmm0, xmm4",
        "    vphaddd     xmm0, xmm0, xmm0",
        "    vphaddd     xmm0, xmm0, xmm0",
    ])
    if fmt == "nf3":
        lines.append("    vpslld      xmm0, xmm0, 1")
    lines.extend([
        "    vmovd       xmm4, DWORD PTR [rbp + rsi*4]",
        "    vpsubd      xmm0, xmm0, xmm4",
        "    vcvtdq2ps   xmm0, xmm0",
        "    movzx       eax, BYTE PTR [r11 + rsi + 2]",
        "    vcvtsi2ss   xmm4, xmm0, eax",
        "    vmulss      xmm4, xmm4, DWORD PTR [r14 + rsi*4]",
        "    vfmadd231ss xmm15, xmm0, xmm4",
        "    dec         r10d",
        f"    jnz         {L}_gen_loop_1l",
        "",
        f"{L}_gen_do_2l:",
        "    mov         r15, QWORD PTR [r9 + 40]",
        "    mov         r10d, DWORD PTR [r9 + 76]",
        "    test        r10d, r10d",
        f"    jz          {L}_gen_store",
        ".p2align 4",
        f"{L}_gen_loop_2l:",
        "    movzx       rsi, WORD PTR [r15]",
        "    add         r15, 2",
        "    mov         rcx, rsi",
        "    shl         rcx, 7",
        f"    imul        rax, rsi, {blk_bytes}",
        f"    add         rax, QWORD PTR [rsp + {b + 32}]",
        "    add         rax, r11",
    ])

    if fmt == "nf4":
        _emit_nf4_u8_1row_2limb(lines, "rax", "r12 + rcx", "r13 + rcx", 0)
    else:
        _emit_nf3_sym_1row_2limb(lines, "rax", "r12 + rcx", "r13 + rcx", 0)

    lines.extend([
        "    vextracti128 xmm4, ymm0, 1",
        "    vpaddd      xmm0, xmm0, xmm4",
        "    vphaddd     xmm0, xmm0, xmm0",
        "    vphaddd     xmm0, xmm0, xmm0",
    ])
    if fmt == "nf3":
        lines.append("    vpslld      xmm0, xmm0, 1")
    lines.extend([
        "    vmovd       xmm4, DWORD PTR [rbp + rsi*4]",
        "    vpsubd      xmm0, xmm0, xmm4",
        "    vcvtdq2ps   xmm0, xmm0",
        "    movzx       eax, BYTE PTR [r11 + rsi + 2]",
        "    vcvtsi2ss   xmm4, xmm0, eax",
        "    vmulss      xmm4, xmm4, DWORD PTR [r14 + rsi*4]",
        "    vfmadd231ss xmm15, xmm0, xmm4",
        "    dec         r10d",
        f"    jnz         {L}_gen_loop_2l",
        "",
        f"{L}_gen_store:",
        "    movzx       eax, WORD PTR [r11]",
        "    shl         eax, 16",
        "    vmovd       xmm4, eax",
        "    vmulss      xmm15, xmm15, xmm4",
        "    vmovss      DWORD PTR [rdx], xmm15",
        "    add         rdx, 4",
        "    dec         ebx",
        f"    jnz         {L}_gen_row",
        "",
        f"{L}_epilogue:",
    ])

    emit_epilogue(lines, layout, symbol, uses_ymm=True)
    emit_rodata_section(lines, abi)
    if fmt == "nf4":
        lines.extend([
            ".balign 32",
            f"{L}_nf4_u8_lut:",
            f"    .byte {nf4_u8_lut_asm_bytes()}",
            ".balign 16",
            f"{L}_mask0f:",
            "    .long 0x0f0f0f0f",
            f"{L}_ones_i16:",
            "    .long 0x00010001",
        ])
    else:
        _emit_nf3_sym_constants_rdata(lines, L)
    emit_file_footer(lines, abi)
    return "\n".join(lines)


def gen_nr_gemv_nf4_u8rel_1row_nta_asm(abi: str = "win64") -> str:
    return _gen_1row_nta_asm("nf4", abi=abi)


def gen_nr_gemv_nf3_u8rel_1row_nta_asm(abi: str = "win64") -> str:
    return _gen_1row_nta_asm("nf3", abi=abi)


# ==============================================================================
# Kernel 6: Single-Pass Fused W_gate + W_up NF4 u8_rel 4-Row NTA (pf_dist=3584)
# ==============================================================================
def _emit_fused_rowgroup_finalize(lines: list[str], L: str, tag: str, b: int) -> None:
    lines.extend([
        "    vpmovzxwd   xmm4, QWORD PTR [r8]",
        "    vpslld      xmm4, xmm4, 16",
        "    vmulps      xmm15, xmm15, xmm4",
        "    vpmovzxwd   xmm5, QWORD PTR [r8 + 8]",
        "    vpslld      xmm5, xmm5, 16",
        "    vmulps      xmm12, xmm12, xmm5",
        f"    mov         rax, QWORD PTR [rsp + {b + 16}]",
        "    test        rax, rax",
        f"    jz          {L}_{tag}_no_bg",
        "    vaddps      xmm15, xmm15, XMMWORD PTR [rax]",
        "    add         rax, 16",
        f"    mov         QWORD PTR [rsp + {b + 16}], rax",
        f"{L}_{tag}_no_bg:",
        f"    mov         rax, QWORD PTR [rsp + {b + 24}]",
        "    test        rax, rax",
        f"    jz          {L}_{tag}_no_bu",
        "    vaddps      xmm12, xmm12, XMMWORD PTR [rax]",
        "    add         rax, 16",
        f"    mov         QWORD PTR [rsp + {b + 24}], rax",
        f"{L}_{tag}_no_bu:",
        f"    cmp         DWORD PTR [rsp + {b + 48}], 0",
        f"    je          {L}_{tag}_raw_store",
        f"    vxorps      xmm0, xmm15, XMMWORD PTR [rip + {L}_sign_mask]",
        f"    vminps      xmm0, xmm0, XMMWORD PTR [rip + {L}_exp_hi]",
        f"    vmaxps      xmm0, xmm0, XMMWORD PTR [rip + {L}_exp_lo]",
        f"    vmulps      xmm1, xmm0, XMMWORD PTR [rip + {L}_log2e]",
        "    vroundps    xmm1, xmm1, 8",
        f"    vfnmadd231ps xmm0, xmm1, XMMWORD PTR [rip + {L}_ln2_hi]",
        f"    vfnmadd231ps xmm0, xmm1, XMMWORD PTR [rip + {L}_ln2_lo]",
        f"    vmovaps     xmm2, XMMWORD PTR [rip + {L}_c6]",
        f"    vfmadd213ps xmm2, xmm0, XMMWORD PTR [rip + {L}_c5]",
        f"    vfmadd213ps xmm2, xmm0, XMMWORD PTR [rip + {L}_c4]",
        f"    vfmadd213ps xmm2, xmm0, XMMWORD PTR [rip + {L}_c3]",
        f"    vfmadd213ps xmm2, xmm0, XMMWORD PTR [rip + {L}_c2]",
        f"    vfmadd213ps xmm2, xmm0, XMMWORD PTR [rip + {L}_c1]",
        "    vmulps      xmm3, xmm0, xmm0",
        f"    vaddps      xmm4, xmm0, XMMWORD PTR [rip + {L}_one]",
        "    vfmadd213ps xmm2, xmm3, xmm4",
        "    vcvtps2dq   xmm1, xmm1",
        f"    vpaddd      xmm1, xmm1, XMMWORD PTR [rip + {L}_i127]",
        "    vpslld      xmm1, xmm1, 23",
        "    vmulps      xmm2, xmm2, xmm1",
        f"    vaddps      xmm2, xmm2, XMMWORD PTR [rip + {L}_one]",
        "    vdivps      xmm0, xmm15, xmm2",
        "    vmulps      xmm0, xmm0, xmm12",
        "    vmovups     XMMWORD PTR [rdx], xmm0",
        f"    vmovaps     xmm1, XMMWORD PTR [rsp + {b + 80}]",
        f"    vmovaps     xmm2, XMMWORD PTR [rsp + {b + 96}]",
        "    vfmadd231ps xmm1, xmm0, xmm0",
        f"    vmovaps     XMMWORD PTR [rsp + {b + 80}], xmm2",
        f"    vmovaps     XMMWORD PTR [rsp + {b + 96}], xmm1",
        f"    vandps      xmm0, xmm0, XMMWORD PTR [rip + {L}_absmask]",
        f"    vmaxps      xmm0, xmm0, XMMWORD PTR [rsp + {b + 112}]",
        f"    vmovaps     XMMWORD PTR [rsp + {b + 112}], xmm0",
        f"    jmp         {L}_{tag}_store_done",
        f"{L}_{tag}_raw_store:",
        "    vmovups     XMMWORD PTR [rdx], xmm15",
        f"    mov         rax, QWORD PTR [rsp + {b + 8}]",
        "    vmovups     XMMWORD PTR [rax], xmm12",
        "    add         rax, 16",
        f"    mov         QWORD PTR [rsp + {b + 8}], rax",
        f"{L}_{tag}_store_done:",
        "    add         rdx, 16",
    ])


def gen_nr_gemv_fused_wgate_wup_nf4_u8rel_4row_nta_asm(
    abi: str = "win64",
    pf_dist: int = 3584,
) -> str:
    symbol = "nr_gemv_fused_wgate_wup_nf4_u8rel_4row_nta"
    L = f".L_{symbol}"

    lines: list[str] = []
    layout = emit_prologue(lines, symbol, abi=abi, save_gprs=STD_GPRS, save_xmms=STD_XMMS, local_bytes=128, n_args=1)
    b = layout.local_base

    lines.extend([
        f"    mov         QWORD PTR [rsp + {b + 0}], rcx",
        "    vxorps      xmm0, xmm0, xmm0",
        f"    vmovaps     XMMWORD PTR [rsp + {b + 80}], xmm0",
        f"    vmovaps     XMMWORD PTR [rsp + {b + 96}], xmm0",
        f"    vmovaps     XMMWORD PTR [rsp + {b + 112}], xmm0",
        "    mov         eax, DWORD PTR [rcx + 124]",
        f"    mov         DWORD PTR [rsp + {b + 48}], eax",
        "    mov         ebx, DWORD PTR [rcx + 108]",
        "    test        ebx, ebx",
        f"    jz          {L}_write_stats",
        "    mov         r15d, DWORD PTR [rcx + 120]",
        "    test        r15d, r15d",
        f"    jz          {L}_write_stats",
        f"    mov         QWORD PTR [rsp + {b + 40}], r15",
        "    imul        r10, r15, 520",
        "    add         r10, 16",
        f"    mov         QWORD PTR [rsp + {b + 32}], r10",
        "    mov         r12, QWORD PTR [rcx + 0]",
        "    mov         r13, QWORD PTR [rcx + 8]",
        "    mov         r14, QWORD PTR [rcx + 16]",
        "    mov         rbp, QWORD PTR [rcx + 24]",
        "    mov         rdx, QWORD PTR [rcx + 72]",
        "    mov         rax, QWORD PTR [rcx + 80]",
        f"    mov         QWORD PTR [rsp + {b + 8}], rax",
        "    mov         eax, DWORD PTR [rcx + 104]",
        "    mov         r8, rax",
        "    imul        r8, r10",
        "    add         r8, QWORD PTR [rcx + 48]",
        "    shl         rax, 4",
        "    mov         r9, QWORD PTR [rcx + 56]",
        "    test        r9, r9",
        f"    jz          {L}_bg_null",
        "    add         r9, rax",
        f"{L}_bg_null:",
        f"    mov         QWORD PTR [rsp + {b + 16}], r9",
        "    mov         r9, QWORD PTR [rcx + 64]",
        "    test        r9, r9",
        f"    jz          {L}_bu_null",
        "    add         r9, rax",
        f"{L}_bu_null:",
        f"    mov         QWORD PTR [rsp + {b + 24}], r9",
        f"    vmovdqa     ymm14, YMMWORD PTR [rip + {L}_nf4_u8_lut]",
        f"    vpbroadcastd ymm13, DWORD PTR [rip + {L}_mask0f]",
        f"    vpbroadcastd ymm11, DWORD PTR [rip + {L}_ones_i16]",
        "    cmp         DWORD PTR [rcx + 112], r15d",
        f"    jne         {L}_gen_row",
        "    cmp         DWORD PTR [rcx + 116], 0",
        f"    jne         {L}_gen_row",
        "",
        ".p2align 4",
        f"{L}_fast_row:",
        "    vxorps      xmm15, xmm15, xmm15",
        "    vxorps      xmm12, xmm12, xmm12",
        "    vxorps      xmm10, xmm10, xmm10",
        "    lea         r11, [r8 + 16]",
        "    mov         rcx, r12",
        "    xor         rsi, rsi",
        ".p2align 4",
        f"{L}_fast_blk:",
    ])

    if pf_dist > 0:
        lines.extend([
            f"    prefetchnta BYTE PTR [r11 + {pf_dist + 0}]",
            f"    prefetchnta BYTE PTR [r11 + {pf_dist + 64}]",
            f"    prefetchnta BYTE PTR [r11 + {pf_dist + 128}]",
            f"    prefetchnta BYTE PTR [r11 + {pf_dist + 192}]",
        ])
    else:
        lines.extend([
            "    lea         rdi, [r11 + r10]",
            "    prefetchnta BYTE PTR [rdi + 0]",
            "    prefetchnta BYTE PTR [rdi + 64]",
            "    prefetchnta BYTE PTR [rdi + 128]",
            "    prefetchnta BYTE PTR [rdi + 192]",
        ])

    _emit_nf4_u8_4row_1limb_off4(lines, "r11", "rcx")
    emit_hsum_4x_i32_to_xmm0(lines)
    lines.extend([
        "    vpbroadcastd xmm4, DWORD PTR [rbp + rsi*4]",
        "    vpsubd      xmm0, xmm0, xmm4",
        "    vcvtdq2ps   xmm0, xmm0",
        "    vpmovzxbd   xmm4, DWORD PTR [r11]",
        "    vcvtdq2ps   xmm4, xmm4",
        "    vbroadcastss xmm5, DWORD PTR [r14 + rsi*4]",
        "    vmulps      xmm4, xmm4, xmm5",
        "    vfmadd231ps xmm15, xmm0, xmm4",
    ])

    if pf_dist > 0:
        lines.extend([
            f"    prefetchnta BYTE PTR [r11 + {pf_dist + 256}]",
            f"    prefetchnta BYTE PTR [r11 + {pf_dist + 320}]",
            f"    prefetchnta BYTE PTR [r11 + {pf_dist + 384}]",
            f"    prefetchnta BYTE PTR [r11 + {pf_dist + 448}]",
        ])
    else:
        lines.extend([
            "    prefetchnta BYTE PTR [rdi + 256]",
            "    prefetchnta BYTE PTR [rdi + 320]",
            "    prefetchnta BYTE PTR [rdi + 384]",
            "    prefetchnta BYTE PTR [rdi + 448]",
        ])

    _emit_nf4_u8_4row_1limb_off264_reuse_hi(lines, "r11", "rcx")
    emit_hsum_4x_i32_to_xmm0(lines)
    lines.extend([
        "    vpbroadcastd xmm4, DWORD PTR [rbp + rsi*4]",
        "    vpsubd      xmm0, xmm0, xmm4",
        "    vcvtdq2ps   xmm0, xmm0",
        "    vpmovzxbd   xmm4, DWORD PTR [r11 + 260]",
        "    vcvtdq2ps   xmm4, xmm4",
        "    vbroadcastss xmm5, DWORD PTR [r14 + rsi*4]",
        "    vmulps      xmm4, xmm4, xmm5",
        "    vfmadd231ps xmm12, xmm0, xmm4",
        "    vmovaps     xmm4, xmm12",
        "    vmovaps     xmm12, xmm10",
        "    vmovaps     xmm10, xmm4",
        "    add         r11, 520",
        "    add         rcx, 128",
        "    inc         rsi",
        "    cmp         rsi, r15",
        f"    jb          {L}_fast_blk",
        "    vaddps      xmm12, xmm12, xmm10",
    ])

    _emit_fused_rowgroup_finalize(lines, L, "fast", b)
    lines.extend([
        "    add         r8, r10",
        "    dec         ebx",
        f"    jnz         {L}_fast_row",
        f"    jmp         {L}_write_stats",
        "",
        ".p2align 4",
        f"{L}_gen_row:",
        "    vxorps      xmm15, xmm15, xmm15",
        "    vxorps      xmm12, xmm12, xmm12",
        f"    mov         r9, QWORD PTR [rsp + {b + 0}]",
        "    mov         r15, QWORD PTR [r9 + 32]",
        "    mov         r10d, DWORD PTR [r9 + 112]",
        "    test        r10d, r10d",
        f"    jz          {L}_do_2l",
        ".p2align 4",
        f"{L}_loop_1l:",
        "    movzx       rsi, WORD PTR [r15]",
        "    add         r15, 2",
        "    mov         rcx, rsi",
        "    shl         rcx, 7",
        "    add         rcx, r12",
        "    imul        rax, rsi, 520",
        "    lea         r11, [r8 + rax + 16]",
    ])

    _emit_nf4_u8_4row_1limb_off4(lines, "r11", "rcx")
    emit_hsum_4x_i32_to_xmm0(lines)
    lines.extend([
        "    vpbroadcastd xmm10, DWORD PTR [rbp + rsi*4]",
        "    vpsubd      xmm0, xmm0, xmm10",
        "    vcvtdq2ps   xmm0, xmm0",
        "    vpmovzxbd   xmm4, DWORD PTR [r11]",
        "    vcvtdq2ps   xmm4, xmm4",
        "    vbroadcastss xmm5, DWORD PTR [r14 + rsi*4]",
        "    vmulps      xmm4, xmm4, xmm5",
        "    vfmadd231ps xmm15, xmm0, xmm4",
    ])

    _emit_nf4_u8_4row_1limb_off264_reuse_hi(lines, "r11", "rcx")
    emit_hsum_4x_i32_to_xmm0(lines)
    lines.extend([
        "    vpsubd      xmm0, xmm0, xmm10",
        "    vcvtdq2ps   xmm0, xmm0",
        "    vpmovzxbd   xmm4, DWORD PTR [r11 + 260]",
        "    vcvtdq2ps   xmm4, xmm4",
        "    vbroadcastss xmm5, DWORD PTR [r14 + rsi*4]",
        "    vmulps      xmm4, xmm4, xmm5",
        "    vfmadd231ps xmm12, xmm0, xmm4",
        "    dec         r10d",
        f"    jnz         {L}_loop_1l",
        "",
        f"{L}_do_2l:",
        "    mov         r15, QWORD PTR [r9 + 40]",
        "    mov         r10d, DWORD PTR [r9 + 116]",
        "    test        r10d, r10d",
        f"    jz          {L}_gen_store",
        f"    vmovaps     XMMWORD PTR [rsp + {b + 64}], xmm12",
        ".p2align 4",
        f"{L}_loop_2l:",
        "    movzx       rsi, WORD PTR [r15]",
        "    add         r15, 2",
        "    mov         rcx, rsi",
        "    shl         rcx, 7",
        "    imul        rax, rsi, 520",
        "    lea         r11, [r8 + rax + 16]",
    ])

    _emit_nf4_u8_4row_2limb_off4(lines, "r11", "r12 + rcx", "r13 + rcx")
    emit_hsum_4x_i32_to_xmm0(lines)
    lines.extend([
        "    vpbroadcastd xmm4, DWORD PTR [rbp + rsi*4]",
        "    vpsubd      xmm0, xmm0, xmm4",
        "    vcvtdq2ps   xmm0, xmm0",
        "    vpmovzxbd   xmm4, DWORD PTR [r11]",
        "    vcvtdq2ps   xmm4, xmm4",
        "    vbroadcastss xmm5, DWORD PTR [r14 + rsi*4]",
        "    vmulps      xmm4, xmm4, xmm5",
        "    vfmadd231ps xmm15, xmm0, xmm4",
        "    add         r11, 260",
    ])

    _emit_nf4_u8_4row_2limb_off4(lines, "r11", "r12 + rcx", "r13 + rcx")
    emit_hsum_4x_i32_to_xmm0(lines)
    lines.extend([
        "    vpbroadcastd xmm4, DWORD PTR [rbp + rsi*4]",
        "    vpsubd      xmm0, xmm0, xmm4",
        "    vcvtdq2ps   xmm0, xmm0",
        "    vpmovzxbd   xmm4, DWORD PTR [r11]",
        "    vcvtdq2ps   xmm4, xmm4",
        "    vbroadcastss xmm5, DWORD PTR [r14 + rsi*4]",
        "    vmulps      xmm4, xmm4, xmm5",
        f"    vmovaps     xmm12, XMMWORD PTR [rsp + {b + 64}]",
        "    vfmadd231ps xmm12, xmm0, xmm4",
        f"    vmovaps     XMMWORD PTR [rsp + {b + 64}], xmm12",
        "    dec         r10d",
        f"    jnz         {L}_loop_2l",
        f"    vmovaps     xmm12, XMMWORD PTR [rsp + {b + 64}]",
        "",
        f"{L}_gen_store:",
    ])

    _emit_fused_rowgroup_finalize(lines, L, "gen", b)
    lines.extend([
        f"    add         r8, QWORD PTR [rsp + {b + 32}]",
        "    dec         ebx",
        f"    jnz         {L}_gen_row",
        "",
        f"{L}_write_stats:",
        f"    cmp         DWORD PTR [rsp + {b + 48}], 0",
        f"    je          {L}_epilogue",
        f"    mov         r9, QWORD PTR [rsp + {b + 0}]",
        "    mov         rax, QWORD PTR [r9 + 88]",
        "    test        rax, rax",
        f"    jz          {L}_no_sq_out",
        f"    vmovaps     xmm0, XMMWORD PTR [rsp + {b + 80}]",
        f"    vaddps      xmm0, xmm0, XMMWORD PTR [rsp + {b + 96}]",
        "    vhaddps     xmm0, xmm0, xmm0",
        "    vhaddps     xmm0, xmm0, xmm0",
        "    vmovss      DWORD PTR [rax], xmm0",
        f"{L}_no_sq_out:",
        "    mov         rax, QWORD PTR [r9 + 96]",
        "    test        rax, rax",
        f"    jz          {L}_epilogue",
        f"    vmovaps     xmm0, XMMWORD PTR [rsp + {b + 112}]",
        "    vpermilps   xmm1, xmm0, 0x4E",
        "    vmaxps      xmm0, xmm0, xmm1",
        "    vpermilps   xmm1, xmm0, 0xB1",
        "    vmaxps      xmm0, xmm0, xmm1",
        "    vmovss      DWORD PTR [rax], xmm0",
        "",
        f"{L}_epilogue:",
    ])

    emit_epilogue(lines, layout, symbol, uses_ymm=True)
    emit_rodata_section(lines, abi)
    lines.extend([
        ".balign 32",
        f"{L}_nf4_u8_lut:",
        f"    .byte {nf4_u8_lut_asm_bytes()}",
        ".balign 16",
        f"{L}_mask0f:",
        "    .long 0x0f0f0f0f",
        f"{L}_ones_i16:",
        "    .long 0x00010001",
        ".balign 16",
        f"{L}_sign_mask:",
        "    .long 0x80000000, 0x80000000, 0x80000000, 0x80000000",
        f"{L}_absmask:",
        "    .long 0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff",
        f"{L}_exp_lo:",
        f"    .long {', '.join([_f32_hex(-88.3762626647949)] * 4)}",
        f"{L}_exp_hi:",
        f"    .long {', '.join([_f32_hex(88.3762626647949)] * 4)}",
        f"{L}_log2e:",
        f"    .long {', '.join([_f32_hex(1.44269504088896341)] * 4)}",
        f"{L}_ln2_hi:",
        f"    .long {', '.join([_f32_hex(0.693359375)] * 4)}",
        f"{L}_ln2_lo:",
        f"    .long {', '.join([_f32_hex(-2.12194440e-4)] * 4)}",
        f"{L}_c6:",
        f"    .long {', '.join([_f32_hex(1.9875691500e-4)] * 4)}",
        f"{L}_c5:",
        f"    .long {', '.join([_f32_hex(1.3981999507e-3)] * 4)}",
        f"{L}_c4:",
        f"    .long {', '.join([_f32_hex(8.3334519073e-3)] * 4)}",
        f"{L}_c3:",
        f"    .long {', '.join([_f32_hex(4.1665795894e-2)] * 4)}",
        f"{L}_c2:",
        f"    .long {', '.join([_f32_hex(1.6666665459e-1)] * 4)}",
        f"{L}_c1:",
        f"    .long {', '.join([_f32_hex(5.0000001201e-1)] * 4)}",
        f"{L}_one:",
        f"    .long {', '.join([_f32_hex(1.0)] * 4)}",
        f"{L}_i127:",
        "    .long 127, 127, 127, 127",
    ])
    emit_file_footer(lines, abi)
    return "\n".join(lines)


# ==============================================================================
# Kernels 7 & 8: W_down Column-Major Design A Kc=16 ALL-NTA (NF4 & NF3)
# ==============================================================================
def _emit_nf4_64row_tile_fma(lines: list[str], L: str, mem_expr: str) -> None:
    lines.extend([
        f"    vmovdqu     ymm8, YMMWORD PTR [{mem_expr}]",
        f"    vpand       ymm9, ymm8, YMMWORD PTR [rip + {L}_mask0f]",
        "    vpsrlw      ymm8, ymm8, 4",
        f"    vpand       ymm8, ymm8, YMMWORD PTR [rip + {L}_mask0f]",
        "    vpshufb     ymm10, ymm14, ymm9",
        "    vpshufb     ymm9,  ymm13, ymm9",
        "    vpunpcklbw  ymm11, ymm10, ymm9",
        "    vpunpckhbw  ymm9,  ymm10, ymm9",
        "    vpslld      ymm10, ymm11, 16",
        "    vpand       ymm11, ymm11, ymm12",
        "    vfmadd231ps ymm0,  ymm10, ymm15",
        "    vfmadd231ps ymm1,  ymm11, ymm15",
        "    vpslld      ymm10, ymm9,  16",
        "    vpand       ymm9,  ymm9,  ymm12",
        "    vfmadd231ps ymm2,  ymm10, ymm15",
        "    vfmadd231ps ymm3,  ymm9,  ymm15",
        "    vpshufb     ymm10, ymm14, ymm8",
        "    vpshufb     ymm8,  ymm13, ymm8",
        "    vpunpcklbw  ymm11, ymm10, ymm8",
        "    vpunpckhbw  ymm8,  ymm10, ymm8",
        "    vpslld      ymm10, ymm11, 16",
        "    vpand       ymm11, ymm11, ymm12",
        "    vfmadd231ps ymm4,  ymm10, ymm15",
        "    vfmadd231ps ymm5,  ymm11, ymm15",
        "    vpslld      ymm10, ymm8,  16",
        "    vpand       ymm8,  ymm8,  ymm12",
        "    vfmadd231ps ymm6,  ymm10, ymm15",
        "    vfmadd231ps ymm7,  ymm8,  ymm15",
    ])


def _emit_nf3_64row_tile_add(lines: list[str], base_expr: str, extra_off: int) -> None:
    o = extra_off
    lines.extend([
        f"    vmovdqu      xmm8, XMMWORD PTR [{base_expr} + {o + 0}]",
        f"    vinserti128  ymm8, ymm8, XMMWORD PTR [{base_expr} + {o + 12}], 1",
        "    vpshufb      ymm8, ymm8, ymm12",
        "    vpmulhuw     ymm9,  ymm8,  ymm13",
        "    vpsrld       ymm10, ymm8,  6",
        "    vpsrld       ymm11, ymm8,  9",
        "    vpermps      ymm10, ymm10, ymm15",
        "    vpermps      ymm11, ymm11, ymm15",
        "    vaddps       ymm2,  ymm2,  ymm10",
        "    vaddps       ymm3,  ymm3,  ymm11",
        "    vpsrld       ymm10, ymm8,  12",
        "    vpermps      ymm8,  ymm8,  ymm15",
        "    vpermps      ymm9,  ymm9,  ymm15",
        "    vaddps       ymm0,  ymm0,  ymm8",
        "    vaddps       ymm1,  ymm1,  ymm9",
        "    vpmulhuw     ymm9,  ymm10, ymm13",
        "    vpsrld       ymm8,  ymm10, 6",
        "    vpsrld       ymm11, ymm10, 9",
        "    vpermps      ymm10, ymm10, ymm15",
        "    vpermps      ymm9,  ymm9,  ymm15",
        "    vpermps      ymm8,  ymm8,  ymm15",
        "    vpermps      ymm11, ymm11, ymm15",
        "    vaddps       ymm4,  ymm4,  ymm10",
        "    vaddps       ymm5,  ymm5,  ymm9",
        "    vaddps       ymm6,  ymm6,  ymm8",
        "    vaddps       ymm7,  ymm7,  ymm11",
    ])


def _emit_wdown_sink_postloop(lines: list[str], L: str, args_off: int) -> None:
    lines.extend([
        f"{L}_sinks:",
        f"    mov         r9, QWORD PTR [rsp + {args_off}]",
        "    mov         ebx, DWORD PTR [r9 + 56]",
        "    test        ebx, ebx",
        f"    jz          {L}_epilogue",
        "    mov         r11, QWORD PTR [r9 + 40]",
        "    test        r11, r11",
        f"    jz          {L}_epilogue",
        "    mov         r8d, DWORD PTR [r9 + 48]",
        "    mov         r12d, DWORD PTR [r9 + 52]",
        "    test        r8d, r8d",
        f"    jnz         {L}_sink_has_active",
        "    test        r12d, r12d",
        f"    jnz         {L}_epilogue",
        "    vxorps      xmm0, xmm0, xmm0",
        ".p2align 4",
        f"{L}_sink_zero_loop:",
        "    vmovss      DWORD PTR [r11], xmm0",
        "    add         r11, 4",
        "    dec         ebx",
        f"    jnz         {L}_sink_zero_loop",
        f"    jmp         {L}_epilogue",
        "",
        f"{L}_sink_has_active:",
        "    mov         r10, QWORD PTR [r9 + 0]",
        "    mov         rbp, QWORD PTR [r9 + 8]",
        "    mov         r14, QWORD PTR [r9 + 32]",
        "    test        r14, r14",
        f"    jz          {L}_epilogue",
        "    mov         r15d, DWORD PTR [r9 + 60]",
        "    shl         r15, 1",
        ".p2align 4",
        f"{L}_sink_row_loop:",
        "    test        r12d, r12d",
        f"    jz          {L}_sink_init_zero",
        "    vmovss      xmm2, DWORD PTR [r11]",
        f"    jmp         {L}_sink_dot_start",
        f"{L}_sink_init_zero:",
        "    vxorps      xmm2, xmm2, xmm2",
        f"{L}_sink_dot_start:",
        "    mov         rsi, rbp",
        "    mov         ecx, r8d",
        ".p2align 4",
        f"{L}_sink_col_loop:",
        "    mov         eax, DWORD PTR [rsi]",
        "    add         rsi, 4",
        "    vmovss      xmm0, DWORD PTR [r10 + rax*4]",
        "    movzx       edx, WORD PTR [r14 + rax*2]",
        "    shl         edx, 16",
        "    vmovd       xmm1, edx",
        "    vfmadd231ss xmm2, xmm0, xmm1",
        "    dec         ecx",
        f"    jnz         {L}_sink_col_loop",
        "    vmovss      DWORD PTR [r11], xmm2",
        "    add         r11, 4",
        "    add         r14, r15",
        "    dec         ebx",
        f"    jnz         {L}_sink_row_loop",
    ])


def _emit_load_or_zero_ymm0_7(
    lines: list[str], L: str, tag: str, base_reg: str, base_off: int, init_flag_expr: str
) -> None:
    lines.extend([
        f"    cmp         DWORD PTR [{init_flag_expr}], 0",
        f"    jne         {L}_{tag}_zero",
    ])
    for r in range(8):
        lines.append(f"    vmovups     ymm{r}, YMMWORD PTR [{base_reg} + {base_off + r * 32}]")
    lines.extend([
        f"    jmp         {L}_{tag}_ready",
        f"{L}_{tag}_zero:",
    ])
    for r in range(8):
        lines.append(f"    vxorps      ymm{r}, ymm{r}, ymm{r}")
    lines.append(f"{L}_{tag}_ready:")


def _emit_store_ymm0_7(lines: list[str], base_reg: str, base_off: int) -> None:
    for r in range(8):
        lines.append(f"    vmovups     YMMWORD PTR [{base_reg} + {base_off + r * 32}], ymm{r}")


def _gen_wdown_col_nta_asm(fmt: str, abi: str = "win64") -> str:
    assert fmt in ("nf4", "nf3")
    symbol = f"nr_gemv_wdown_col_{fmt}_u8rel_nta"
    L = f".L_{symbol}"
    kc = 16
    blk_bytes = 64 if fmt == "nf4" else 48
    pf_dist = 2
    blk1_pf_off = 64 if fmt == "nf4" else 95

    lines: list[str] = []
    layout = emit_prologue(lines, symbol, abi=abi, save_gprs=STD_GPRS, save_xmms=STD_XMMS, local_bytes=328, n_args=1)
    b = layout.local_base
    wptr_off = b + 0
    a_sunit_off = b + 128
    s_eff_off = b + 192
    o_args = b + 256
    o_y = b + 264
    o_a = b + 272
    o_cstr = b + 280
    o_pay = b + 288
    o_chk = b + 296
    o_nblks = b + 304
    o_kccur = b + 308
    o_initz = b + 312
    o_rem = b + 316
    o_nxt = b + 320

    lines.extend([
        f"    mov         QWORD PTR [rsp + {o_args}], rcx",
        "    mov         r9, QWORD PTR [rcx + 16]",
        f"    mov         QWORD PTR [rsp + {o_y}], r9",
        "    mov         rax, QWORD PTR [rcx + 0]",
        f"    mov         QWORD PTR [rsp + {o_a}], rax",
        "    mov         r10d, DWORD PTR [rcx + 64]",
        f"    mov         DWORD PTR [rsp + {o_nblks}], r10d",
        "    test        r10d, r10d",
        f"    jz          {L}_sinks",
        "    mov         ebx, DWORD PTR [rcx + 48]",
        "    mov         edx, DWORD PTR [rcx + 52]",
        "    test        ebx, ebx",
        f"    jnz         {L}_has_active",
        "    test        edx, edx",
        f"    jnz         {L}_sinks",
        "    vxorps      ymm0, ymm0, ymm0",
        "    mov         rdi, r9",
        "    mov         eax, r10d",
        "    shl         eax, 2",
        ".p2align 4",
        f"{L}_zero_y:",
        "    vmovups     YMMWORD PTR [rdi + 0], ymm0",
        "    vmovups     YMMWORD PTR [rdi + 32], ymm0",
        "    vmovups     YMMWORD PTR [rdi + 64], ymm0",
        "    vmovups     YMMWORD PTR [rdi + 96], ymm0",
        "    add         rdi, 128",
        "    dec         eax",
        f"    jnz         {L}_zero_y",
        f"    jmp         {L}_sinks",
        "",
        f"{L}_has_active:",
        "    xor         eax, eax",
        "    test        edx, edx",
        "    sete        al",
        f"    mov         DWORD PTR [rsp + {o_initz}], eax",
        f"    imul        r8, r10, {blk_bytes}",
        f"    mov         QWORD PTR [rsp + {o_pay}], r8",
        "    lea         r12, [r8 + r10 + 2]",
        f"    mov         QWORD PTR [rsp + {o_cstr}], r12",
        "    mov         rbp, QWORD PTR [rcx + 8]",
        "    mov         r13, QWORD PTR [rcx + 24]",
    ])

    if fmt == "nf4":
        lines.extend([
            f"    vmovdqa     ymm14, YMMWORD PTR [rip + {L}_nf4_bf16_lo]",
            f"    vmovdqa     ymm13, YMMWORD PTR [rip + {L}_nf4_bf16_hi]",
            f"    vpbroadcastd ymm12, DWORD PTR [rip + {L}_mask_hi16]",
        ])
    else:
        lines.extend([
            f"    vmovaps     ymm14, YMMWORD PTR [rip + {L}_nf3_f32]",
            f"    vmovdqa     ymm12, YMMWORD PTR [rip + {L}_shuf_3b_to_4b]",
            f"    vpbroadcastd ymm13, DWORD PTR [rip + {L}_mul_r3]",
        ])

    lines.extend([
        "    mov         ecx, 8",
        "    cmp         ebx, ecx",
        "    cmovb       ecx, ebx",
        "    mov         rsi, rbp",
        ".p2align 4",
        f"{L}_pf_init:",
        "    mov         eax, DWORD PTR [rsi]",
        "    add         rsi, 4",
        "    imul        rax, r12",
        "    add         rax, r13",
        "    prefetchnta BYTE PTR [rax + r8]",
        "    prefetchnta BYTE PTR [rax + 0]",
        "    dec         ecx",
        f"    jnz         {L}_pf_init",
        "",
        ".p2align 4",
        f"{L}_chunk_loop:",
        f"    mov         ecx, {kc}",
        "    cmp         ebx, ecx",
        "    cmovb       ecx, ebx",
        "    sub         ebx, ecx",
        f"    mov         DWORD PTR [rsp + {o_kccur}], ecx",
        f"    mov         DWORD PTR [rsp + {o_rem}], ebx",
        f"    mov         QWORD PTR [rsp + {o_chk}], rbp",
        f"    mov         r10, QWORD PTR [rsp + {o_a}]",
        f"    mov         r8, QWORD PTR [rsp + {o_pay}]",
        f"    mov         r9d, DWORD PTR [rsp + {o_nblks}]",
        "    xor         r11d, r11d",
        ".p2align 4",
        f"{L}_prep_col:",
        "    mov         eax, DWORD PTR [rbp]",
        "    add         rbp, 4",
        "    vmovss      xmm0, DWORD PTR [r10 + rax*4]",
        "    mov         rsi, rax",
        "    imul        rsi, r12",
        "    add         rsi, r13",
        f"    mov         QWORD PTR [rsp + {wptr_off} + r11*8], rsi",
        "    prefetchnta BYTE PTR [rsi + 0]",
        "    cmp         r9d, 2",
        f"    jb          {L}_prep_nob1",
        f"    prefetchnta BYTE PTR [rsi + {blk1_pf_off}]",
        f"{L}_prep_nob1:",
        "    movzx       edx, WORD PTR [rsi + r8]",
        "    shl         edx, 16",
        "    vmovd       xmm1, edx",
        "    vmulss      xmm0, xmm0, xmm1",
        f"    vmovss      DWORD PTR [rsp + {a_sunit_off} + r11*4], xmm0",
        "    inc         r11d",
        "    cmp         r11d, ecx",
        f"    jb          {L}_prep_col",
        f"    mov         QWORD PTR [rsp + {o_nxt}], rbp",
        "",
        f"    mov         rdi, QWORD PTR [rsp + {o_y}]",
        "    xor         r15, r15",
        "    lea         r14, [r8 + 2]",
        f"    mov         r9d, DWORD PTR [rsp + {o_nblks}]",
        ".p2align 4",
        f"{L}_blk_loop:",
    ])

    _emit_load_or_zero_ymm0_7(lines, L, "t0", "rdi", 0, f"rsp + {o_initz}")
    lines.extend([
        f"    mov         r8d, DWORD PTR [rsp + {o_kccur}]",
        "    xor         rcx, rcx",
        ".p2align 4",
        f"{L}_t0_kloop:",
        f"    mov         rax, QWORD PTR [rsp + {wptr_off} + rcx*8]",
        "    movzx       edx, BYTE PTR [rax + r14]",
        "    vxorps      xmm15, xmm15, xmm15",
        "    vcvtsi2ss   xmm15, xmm15, edx",
        f"    vmulss      xmm15, xmm15, DWORD PTR [rsp + {a_sunit_off} + rcx*4]",
        f"    vmovss      DWORD PTR [rsp + {s_eff_off} + rcx*4], xmm15",
        "    vbroadcastss ymm15, xmm15",
    ])
    if fmt == "nf3":
        lines.append("    vmulps      ymm15, ymm14, ymm15")

    pf_off = (pf_dist * 64) if fmt == "nf4" else (pf_dist * 48 + 47)
    lines.extend([
        f"    cmp         r9d, {pf_dist}",
        f"    jbe         {L}_t0_nopf",
        f"    prefetchnta BYTE PTR [rax + r15 + {pf_off}]",
        f"{L}_t0_nopf:",
    ])
    if fmt == "nf4":
        _emit_nf4_64row_tile_fma(lines, L, "rax + r15")
    else:
        _emit_nf3_64row_tile_add(lines, "rax + r15", 0)
    lines.extend([
        "    inc         rcx",
        "    cmp         rcx, r8",
        f"    jb          {L}_t0_kloop",
    ])
    _emit_store_ymm0_7(lines, "rdi", 0)
    lines.extend([
        "    add         rdi, 256",
        "    cmp         r9d, 2",
        f"    ja          {L}_skip_nc_pf",
        f"    mov         ecx, DWORD PTR [rsp + {o_rem}]",
        "    test        ecx, ecx",
        f"    jz          {L}_skip_nc_pf",
        f"    mov         rsi, QWORD PTR [rsp + {o_nxt}]",
        "    cmp         r9d, 2",
        f"    je          {L}_nc_pf_stage0",
        f"    cmp         DWORD PTR [rsp + {o_nblks}], 1",
        f"    je          {L}_nc_pf_stage0",
        "    cmp         ecx, 8",
        f"    jbe         {L}_skip_nc_pf",
        "    sub         ecx, 8",
        "    add         rsi, 32",
        f"{L}_nc_pf_stage0:",
        "    mov         eax, 8",
        "    cmp         ecx, eax",
        "    cmova       ecx, eax",
        f"    mov         r10, QWORD PTR [rsp + {o_pay}]",
        ".p2align 4",
        f"{L}_nc_pf_loop:",
        "    mov         eax, DWORD PTR [rsi]",
        "    add         rsi, 4",
        "    imul        rax, r12",
        "    add         rax, r13",
        "    prefetchnta BYTE PTR [rax + r10]",
        "    prefetchnta BYTE PTR [rax + 0]",
        "    dec         ecx",
        f"    jnz         {L}_nc_pf_loop",
        f"{L}_skip_nc_pf:",
    ])

    _emit_load_or_zero_ymm0_7(lines, L, "t1", "rdi", 0, f"rsp + {o_initz}")
    lines.extend([
        f"    mov         r8d, DWORD PTR [rsp + {o_kccur}]",
        "    xor         rcx, rcx",
        ".p2align 4",
        f"{L}_t1_kloop:",
        f"    mov         rax, QWORD PTR [rsp + {wptr_off} + rcx*8]",
        f"    vbroadcastss ymm15, DWORD PTR [rsp + {s_eff_off} + rcx*4]",
    ])
    if fmt == "nf4":
        _emit_nf4_64row_tile_fma(lines, L, "rax + r15 + 32")
    else:
        lines.append("    vmulps      ymm15, ymm14, ymm15")
        _emit_nf3_64row_tile_add(lines, "rax + r15", 24)
    lines.extend([
        "    inc         rcx",
        "    cmp         rcx, r8",
        f"    jb          {L}_t1_kloop",
    ])
    _emit_store_ymm0_7(lines, "rdi", 0)
    lines.extend([
        "    add         rdi, 256",
        f"    add         r15, {blk_bytes}",
        "    inc         r14",
        "    dec         r9d",
        f"    jnz         {L}_blk_loop",
        "",
        f"    mov         DWORD PTR [rsp + {o_initz}], 0",
        f"    mov         rbp, QWORD PTR [rsp + {o_nxt}]",
        f"    mov         ebx, DWORD PTR [rsp + {o_rem}]",
        "    test        ebx, ebx",
        f"    jnz         {L}_chunk_loop",
        "",
    ])

    _emit_wdown_sink_postloop(lines, L, args_off=o_args)
    lines.append(f"{L}_epilogue:")
    emit_epilogue(lines, layout, symbol, uses_ymm=True)
    emit_rodata_section(lines, abi)
    if fmt == "nf4":
        lines.extend([
            ".balign 32",
            f"{L}_nf4_bf16_lo:",
            f"    .byte {nf4_bf16_lo_asm_bytes()}",
            ".balign 32",
            f"{L}_nf4_bf16_hi:",
            f"    .byte {nf4_bf16_hi_asm_bytes()}",
            ".balign 32",
            f"{L}_mask0f:",
            "    .long 0x0f0f0f0f, 0x0f0f0f0f, 0x0f0f0f0f, 0x0f0f0f0f",
            "    .long 0x0f0f0f0f, 0x0f0f0f0f, 0x0f0f0f0f, 0x0f0f0f0f",
            ".balign 16",
            f"{L}_mask_hi16:",
            "    .long 0xffff0000",
        ])
    else:
        nf3_hex = ", ".join(_f32_hex(float(v)) for v in NF3_F32)
        shuf_lane = [0, 1, 2, 0x80, 3, 4, 5, 0x80, 6, 7, 8, 0x80, 9, 10, 11, 0x80]
        shuf_bytes = ", ".join(f"0x{v:02x}" for v in (shuf_lane + shuf_lane))
        lines.extend([
            ".balign 32",
            f"{L}_nf3_f32:",
            f"    .long {nf3_hex}",
            ".balign 32",
            f"{L}_shuf_3b_to_4b:",
            f"    .byte {shuf_bytes}",
            ".balign 16",
            f"{L}_mul_r3:",
            "    .long 0x20002000",
        ])
    emit_file_footer(lines, abi)
    return "\n".join(lines)


def gen_nr_gemv_wdown_col_nf4_u8rel_nta_asm(abi: str = "win64") -> str:
    return _gen_wdown_col_nta_asm("nf4", abi=abi)


def gen_nr_gemv_wdown_col_nf3_u8rel_nta_asm(abi: str = "win64") -> str:
    return _gen_wdown_col_nta_asm("nf3", abi=abi)


# ==============================================================================
# Kernel 9: LM-Head 1-Bit Four-Russians 32-Row NTA (Overflow-Proof int32)
# ==============================================================================
def gen_nr_gemv_lmhead_1bit_32row_nta_asm(abi: str = "win64") -> str:
    symbol = "nr_gemv_lmhead_1bit_32row_nta"
    L = f".L_{symbol}"
    gprs = ("rbx", "rsi", "rdi", "r12", "r14", "r15")
    xmms = tuple(range(6, 15))

    lines: list[str] = []
    layout = emit_prologue(lines, symbol, abi=abi, save_gprs=gprs, save_xmms=xmms, local_bytes=128, n_args=1)
    b = layout.local_base

    lines.extend([
        "    mov         ebx, DWORD PTR [rcx + 36]",
        "    test        ebx, ebx",
        f"    jz          {L}_epilogue",
        "    mov         r15d, DWORD PTR [rcx + 40]",
        "    test        r15d, r15d",
        f"    jz          {L}_epilogue",
        "    mov         r10, r15",
        "    shl         r10, 9",
        "    add         r10, 64",
        "    mov         r12, QWORD PTR [rcx + 0]",
        "    mov         eax, DWORD PTR [rcx + 32]",
        "    mov         r8, rax",
        "    imul        r8, r10",
        "    add         r8, QWORD PTR [rcx + 8]",
        "    mov         rdx, QWORD PTR [rcx + 16]",
        "    mov         r9, QWORD PTR [rcx + 24]",
        "    mov         eax, r15d",
        "    shl         eax, 12",
        "    vmovd       xmm11, eax",
        "    vpbroadcastd ymm11, xmm11",
        f"    vpbroadcastd ymm13, DWORD PTR [rip + {L}_mask0f]",
        f"    vpbroadcastd ymm12, DWORD PTR [rip + {L}_ones_u8]",
        f"    vbroadcastss ymm14, DWORD PTR [rip + {L}_neginf]",
        "",
        ".p2align 4",
        f"{L}_grp_loop:",
        "    prefetchnta BYTE PTR [r8 + r10]",
        "    vpxor       ymm0, ymm0, ymm0",
        f"    vmovdqu     YMMWORD PTR [rsp + {b + 0}], ymm0",
        f"    vmovdqu     YMMWORD PTR [rsp + {b + 32}], ymm0",
        f"    vmovdqu     YMMWORD PTR [rsp + {b + 64}], ymm0",
        f"    vmovdqu     YMMWORD PTR [rsp + {b + 96}], ymm0",
        "    mov         rsi, r12",
        "    lea         rdi, [r8 + 64]",
        "    mov         r14d, r15d",
        "",
        ".p2align 4",
        f"{L}_chunk_loop:",
        "    mov         eax, 8",
        "    cmp         r14d, eax",
        "    cmovb       eax, r14d",
        "    sub         r14d, eax",
        "    lea         ecx, [eax*8]",
        "    vpxor       ymm0, ymm0, ymm0",
        "    vpxor       ymm1, ymm1, ymm1",
        "    vpxor       ymm2, ymm2, ymm2",
        "    vpxor       ymm3, ymm3, ymm3",
        "",
        ".p2align 4",
        f"{L}_inner:",
        "    prefetchnta BYTE PTR [rdi + r10]",
        "    vbroadcasti128 ymm6, XMMWORD PTR [rsi + 0]",
        "    vbroadcasti128 ymm7, XMMWORD PTR [rsi + 16]",
        "    vmovdqu     ymm4, YMMWORD PTR [rdi + 0]",
        "    vpand       ymm5, ymm4, ymm13",
        "    vpsrld      ymm4, ymm4, 4",
        "    vpand       ymm4, ymm4, ymm13",
        "    vpshufb     ymm5, ymm6, ymm5",
        "    vpshufb     ymm4, ymm7, ymm4",
        "    vpunpcklbw  ymm8, ymm5, ymm4",
        "    vpunpckhbw  ymm9, ymm5, ymm4",
        "    vpmaddubsw  ymm8, ymm8, ymm12",
        "    vpmaddubsw  ymm9, ymm9, ymm12",
        "    vpaddw      ymm0, ymm0, ymm8",
        "    vpaddw      ymm1, ymm1, ymm9",
        "    vbroadcasti128 ymm6, XMMWORD PTR [rsi + 32]",
        "    vbroadcasti128 ymm7, XMMWORD PTR [rsi + 48]",
        "    vmovdqu     ymm4, YMMWORD PTR [rdi + 32]",
        "    vpand       ymm5, ymm4, ymm13",
        "    vpsrld      ymm4, ymm4, 4",
        "    vpand       ymm4, ymm4, ymm13",
        "    vpshufb     ymm5, ymm6, ymm5",
        "    vpshufb     ymm4, ymm7, ymm4",
        "    vpunpcklbw  ymm8, ymm5, ymm4",
        "    vpunpckhbw  ymm9, ymm5, ymm4",
        "    vpmaddubsw  ymm8, ymm8, ymm12",
        "    vpmaddubsw  ymm9, ymm9, ymm12",
        "    vpaddw      ymm2, ymm2, ymm8",
        "    vpaddw      ymm3, ymm3, ymm9",
        "    add         rsi, 64",
        "    add         rdi, 64",
        "    dec         ecx",
        f"    jnz         {L}_inner",
        "",
        "    vpaddw      ymm0, ymm0, ymm2",
        "    vpaddw      ymm1, ymm1, ymm3",
        "    vextracti128 xmm2, ymm0, 1",
        "    vextracti128 xmm3, ymm1, 1",
        "    vpmovzxwd   ymm4, xmm0",
        "    vpmovzxwd   ymm5, xmm1",
        f"    vpaddd      ymm4, ymm4, YMMWORD PTR [rsp + {b + 0}]",
        f"    vpaddd      ymm5, ymm5, YMMWORD PTR [rsp + {b + 32}]",
        f"    vmovdqu     YMMWORD PTR [rsp + {b + 0}], ymm4",
        f"    vmovdqu     YMMWORD PTR [rsp + {b + 32}], ymm5",
        "    vpmovzxwd   ymm4, xmm2",
        "    vpmovzxwd   ymm5, xmm3",
        f"    vpaddd      ymm4, ymm4, YMMWORD PTR [rsp + {b + 64}]",
        f"    vpaddd      ymm5, ymm5, YMMWORD PTR [rsp + {b + 96}]",
        f"    vmovdqu     YMMWORD PTR [rsp + {b + 64}], ymm4",
        f"    vmovdqu     YMMWORD PTR [rsp + {b + 96}], ymm5",
        "    test        r14d, r14d",
        f"    jnz         {L}_chunk_loop",
        "",
    ])

    for q in range(4):
        lines.extend([
            f"    vmovdqu     ymm4, YMMWORD PTR [rsp + {b + q * 32}]",
            "    vpsubd      ymm4, ymm4, ymm11",
            "    vcvtdq2ps   ymm4, ymm4",
            f"    vpmovzxwd   ymm5, XMMWORD PTR [r8 + {q * 16}]",
            "    vpslld      ymm5, ymm5, 16",
            "    vmulps      ymm4, ymm4, ymm5",
            f"    vmovups     YMMWORD PTR [rdx + {q * 32}], ymm4",
            "    vmaxps      ymm14, ymm14, ymm4",
        ])

    lines.extend([
        "    add         rdx, 128",
        "    add         r8, r10",
        "    dec         ebx",
        f"    jnz         {L}_grp_loop",
        "",
        "    test        r9, r9",
        f"    jz          {L}_epilogue",
        "    vextractf128 xmm4, ymm14, 1",
        "    vmaxps      xmm14, xmm14, xmm4",
        "    vpermilps   xmm4, xmm14, 0x4E",
        "    vmaxps      xmm14, xmm14, xmm4",
        "    vpermilps   xmm4, xmm14, 0xB1",
        "    vmaxps      xmm14, xmm14, xmm4",
        "    vmovss      DWORD PTR [r9], xmm14",
        "",
        f"{L}_epilogue:",
    ])

    emit_epilogue(lines, layout, symbol, uses_ymm=True)
    emit_rodata_section(lines, abi)
    lines.extend([
        ".balign 16",
        f"{L}_mask0f:",
        "    .long 0x0f0f0f0f",
        f"{L}_ones_u8:",
        "    .long 0x01010101",
        f"{L}_neginf:",
        "    .long 0xff800000",
    ])
    emit_file_footer(lines, abi)
    return "\n".join(lines)


# ==============================================================================
# Kernel 10: LM-Head Stage-2 Exact BF16 Sparse 1-Row (0 B stack)
# ==============================================================================
def gen_nr_gemv_lmhead_bf16_sparse_1row_asm(abi: str = "win64") -> str:
    symbol = "nr_gemv_lmhead_bf16_sparse_1row"
    L = f".L_{symbol}"
    gprs = ("rbx", "rsi", "rdi", "r12", "r13")

    lines: list[str] = []
    layout = emit_prologue(lines, symbol, abi=abi, save_gprs=gprs, save_xmms=(), local_bytes=0, n_args=1)

    lines.extend([
        "    mov         ebx, DWORD PTR [rcx + 32]",
        "    test        ebx, ebx",
        f"    jz          {L}_epilogue",
        "    mov         r13d, DWORD PTR [rcx + 36]",
        "    test        r13d, r13d",
        f"    jz          {L}_epilogue",
        "    lea         r12, [r13*2]",
        "    shr         r13d, 5",
        "    mov         r10, QWORD PTR [rcx + 0]",
        "    mov         r9, QWORD PTR [rcx + 8]",
        "    mov         rdi, QWORD PTR [rcx + 16]",
        "    mov         rdx, QWORD PTR [rcx + 24]",
        "",
        "    mov         eax, DWORD PTR [rdi]",
        "    mov         r8, rax",
        "    imul        r8, r12",
        "    add         r8, r10",
        "    prefetchnta BYTE PTR [r8 + 0]",
        "    prefetchnta BYTE PTR [r8 + 64]",
        "    prefetchnta BYTE PTR [r8 + 128]",
        "    prefetchnta BYTE PTR [r8 + 192]",
        "    cmp         ebx, 1",
        f"    jbe         {L}_cand_loop",
        "    mov         eax, DWORD PTR [rdi + 4]",
        "    mov         r11, rax",
        "    imul        r11, r12",
        "    add         r11, r10",
        "    prefetchnta BYTE PTR [r11 + 0]",
        "    prefetchnta BYTE PTR [r11 + 64]",
        "    prefetchnta BYTE PTR [r11 + 128]",
        "    prefetchnta BYTE PTR [r11 + 192]",
        "",
        ".p2align 4",
        f"{L}_cand_loop:",
        "    mov         eax, DWORD PTR [rdi]",
        "    mov         r8, rax",
        "    imul        r8, r12",
        "    add         r8, r10",
        "    mov         r11, r8",
        "    cmp         ebx, 2",
        f"    jbe         {L}_pf_ready",
        "    mov         eax, DWORD PTR [rdi + 8]",
        "    mov         r11, rax",
        "    imul        r11, r12",
        "    add         r11, r10",
        f"{L}_pf_ready:",
        "    mov         rsi, r9",
        "    vxorps      ymm0, ymm0, ymm0",
        "    vxorps      ymm1, ymm1, ymm1",
        "    vxorps      ymm2, ymm2, ymm2",
        "    vxorps      ymm3, ymm3, ymm3",
        "    mov         ecx, r13d",
        "",
        ".p2align 4",
        f"{L}_dot:",
        "    prefetchnta BYTE PTR [r11]",
        "    vpmovzxwd   ymm4, XMMWORD PTR [r8 + 0]",
        "    vpmovzxwd   ymm5, XMMWORD PTR [r8 + 16]",
        "    vpslld      ymm4, ymm4, 16",
        "    vpslld      ymm5, ymm5, 16",
        "    vfmadd231ps ymm0, ymm4, YMMWORD PTR [rsi + 0]",
        "    vfmadd231ps ymm1, ymm5, YMMWORD PTR [rsi + 32]",
        "    vpmovzxwd   ymm4, XMMWORD PTR [r8 + 32]",
        "    vpmovzxwd   ymm5, XMMWORD PTR [r8 + 48]",
        "    vpslld      ymm4, ymm4, 16",
        "    vpslld      ymm5, ymm5, 16",
        "    vfmadd231ps ymm2, ymm4, YMMWORD PTR [rsi + 64]",
        "    vfmadd231ps ymm3, ymm5, YMMWORD PTR [rsi + 96]",
        "    add         r8, 64",
        "    add         r11, 64",
        "    add         rsi, 128",
        "    dec         ecx",
        f"    jnz         {L}_dot",
        "",
        "    vaddps      ymm0, ymm0, ymm1",
        "    vaddps      ymm2, ymm2, ymm3",
        "    vaddps      ymm0, ymm0, ymm2",
        "    vextractf128 xmm1, ymm0, 1",
        "    vaddps      xmm0, xmm0, xmm1",
        "    vhaddps     xmm0, xmm0, xmm0",
        "    vhaddps     xmm0, xmm0, xmm0",
        "    vmovss      DWORD PTR [rdx], xmm0",
        "    add         rdi, 4",
        "    add         rdx, 4",
        "    dec         ebx",
        f"    jnz         {L}_cand_loop",
        "",
        f"{L}_epilogue:",
    ])

    emit_epilogue(lines, layout, symbol, uses_ymm=True)
    emit_file_footer(lines, abi)
    return "\n".join(lines)


# ==============================================================================
# Baseline Kernels 11, 12, 13: FP32, BF16, GGML Q4_0
# ==============================================================================
def gen_nr_gemv_base_f32_4row_asm(abi: str = "win64") -> str:
    symbol = "nr_gemv_base_f32_4row"
    L = f".L_{symbol}"
    lines: list[str] = []
    layout = emit_prologue(lines, symbol, abi=abi, save_gprs=STD_GPRS, save_xmms=(), local_bytes=0, n_args=1)

    lines.extend([
        "    mov         ebx, DWORD PTR [rcx + 40]",
        "    test        ebx, ebx",
        f"    jz          {L}_done",
        "    mov         ebp, DWORD PTR [rcx + 32]",
        "    lea         r13, [rbp*4]",
        "    lea         r14, [r13*4]",
        "    mov         eax, DWORD PTR [rcx + 36]",
        "    mov         r8, rax",
        "    imul        r8, r14",
        "    add         r8, QWORD PTR [rcx + 0]",
        "    add         r8, r13",
        "    lea         r9, [r8 + r13]",
        "    lea         r10, [r9 + r13]",
        "    lea         rdi, [r10 + r13]",
        "    mov         rsi, QWORD PTR [rcx + 16]",
        "    add         rsi, r13",
        "    mov         rdx, QWORD PTR [rcx + 24]",
        "    xor         r12, r12",
        "    cmp         DWORD PTR [rcx + 44], 0",
        f"    je          {L}_bias_done",
        "    mov         r12, QWORD PTR [rcx + 8]",
        "    test        r12, r12",
        f"    jz          {L}_bias_done",
        "    shl         rax, 4",
        "    add         r12, rax",
        f"{L}_bias_done:",
        "    mov         r15, r13",
        "    neg         r15",
        ".p2align 4",
        f"{L}_row:",
        "    vxorps      ymm0, ymm0, ymm0",
        "    vxorps      ymm1, ymm1, ymm1",
        "    vxorps      ymm2, ymm2, ymm2",
        "    vxorps      ymm3, ymm3, ymm3",
        "    mov         rax, r15",
        "    test        rax, rax",
        f"    jz          {L}_col_done",
        ".p2align 4",
        f"{L}_col:",
        "    vmovups     ymm4, YMMWORD PTR [rsi + rax]",
        "    vfmadd231ps ymm0, ymm4, YMMWORD PTR [r8 + rax]",
        "    vfmadd231ps ymm1, ymm4, YMMWORD PTR [r9 + rax]",
        "    vfmadd231ps ymm2, ymm4, YMMWORD PTR [r10 + rax]",
        "    vfmadd231ps ymm3, ymm4, YMMWORD PTR [rdi + rax]",
        "    add         rax, 32",
        f"    jnz         {L}_col",
        f"{L}_col_done:",
        "    vhaddps     ymm0, ymm0, ymm1",
        "    vhaddps     ymm2, ymm2, ymm3",
        "    vhaddps     ymm0, ymm0, ymm2",
        "    vextractf128 xmm4, ymm0, 1",
        "    vaddps      xmm0, xmm0, xmm4",
        "    test        r12, r12",
        f"    jz          {L}_nb",
        "    vaddps      xmm0, xmm0, XMMWORD PTR [r12]",
        "    add         r12, 16",
        f"{L}_nb:",
        "    vmovups     XMMWORD PTR [rdx], xmm0",
        "    add         rdx, 16",
        "    add         r8, r14",
        "    add         r9, r14",
        "    add         r10, r14",
        "    add         rdi, r14",
        "    dec         ebx",
        f"    jnz         {L}_row",
        f"{L}_done:",
    ])

    emit_epilogue(lines, layout, symbol, uses_ymm=True)
    emit_file_footer(lines, abi)
    return "\n".join(lines)


def gen_nr_gemv_base_bf16_4row_asm(abi: str = "win64") -> str:
    symbol = "nr_gemv_base_bf16_4row"
    L = f".L_{symbol}"
    lines: list[str] = []
    layout = emit_prologue(lines, symbol, abi=abi, save_gprs=STD_GPRS, save_xmms=(), local_bytes=0, n_args=1)

    lines.extend([
        "    mov         ebx, DWORD PTR [rcx + 40]",
        "    test        ebx, ebx",
        f"    jz          {L}_done",
        "    mov         ebp, DWORD PTR [rcx + 32]",
        "    lea         r13, [rbp*2]",
        "    lea         r14, [r13*4]",
        "    mov         eax, DWORD PTR [rcx + 36]",
        "    mov         r8, rax",
        "    imul        r8, r14",
        "    add         r8, QWORD PTR [rcx + 0]",
        "    add         r8, r13",
        "    lea         r9, [r8 + r13]",
        "    lea         r10, [r9 + r13]",
        "    lea         rdi, [r10 + r13]",
        "    mov         rsi, QWORD PTR [rcx + 16]",
        "    lea         rsi, [rsi + rbp*4]",
        "    mov         rdx, QWORD PTR [rcx + 24]",
        "    xor         r12, r12",
        "    cmp         DWORD PTR [rcx + 44], 0",
        f"    je          {L}_bias_done",
        "    mov         r12, QWORD PTR [rcx + 8]",
        "    test        r12, r12",
        f"    jz          {L}_bias_done",
        "    shl         rax, 4",
        "    add         r12, rax",
        f"{L}_bias_done:",
        "    mov         r15, rbp",
        "    neg         r15",
        ".p2align 4",
        f"{L}_row:",
        "    vxorps      ymm0, ymm0, ymm0",
        "    vxorps      ymm1, ymm1, ymm1",
        "    vxorps      ymm2, ymm2, ymm2",
        "    vxorps      ymm3, ymm3, ymm3",
        "    mov         rax, r15",
        "    test        rax, rax",
        f"    jz          {L}_col_done",
        ".p2align 4",
        f"{L}_col:",
        "    vmovups     ymm4, YMMWORD PTR [rsi + rax*4]",
        "    vpmovzxwd   ymm5, XMMWORD PTR [r8 + rax*2]",
        "    vpslld      ymm5, ymm5, 16",
        "    vfmadd231ps ymm0, ymm4, ymm5",
        "    vpmovzxwd   ymm5, XMMWORD PTR [r9 + rax*2]",
        "    vpslld      ymm5, ymm5, 16",
        "    vfmadd231ps ymm1, ymm4, ymm5",
        "    vpmovzxwd   ymm5, XMMWORD PTR [r10 + rax*2]",
        "    vpslld      ymm5, ymm5, 16",
        "    vfmadd231ps ymm2, ymm4, ymm5",
        "    vpmovzxwd   ymm5, XMMWORD PTR [rdi + rax*2]",
        "    vpslld      ymm5, ymm5, 16",
        "    vfmadd231ps ymm3, ymm4, ymm5",
        "    add         rax, 8",
        f"    jnz         {L}_col",
        f"{L}_col_done:",
        "    vhaddps     ymm0, ymm0, ymm1",
        "    vhaddps     ymm2, ymm2, ymm3",
        "    vhaddps     ymm0, ymm0, ymm2",
        "    vextractf128 xmm4, ymm0, 1",
        "    vaddps      xmm0, xmm0, xmm4",
        "    test        r12, r12",
        f"    jz          {L}_nb",
        "    vaddps      xmm0, xmm0, XMMWORD PTR [r12]",
        "    add         r12, 16",
        f"{L}_nb:",
        "    vmovups     XMMWORD PTR [rdx], xmm0",
        "    add         rdx, 16",
        "    add         r8, r14",
        "    add         r9, r14",
        "    add         r10, r14",
        "    add         rdi, r14",
        "    dec         ebx",
        f"    jnz         {L}_row",
        f"{L}_done:",
    ])

    emit_epilogue(lines, layout, symbol, uses_ymm=True)
    emit_file_footer(lines, abi)
    return "\n".join(lines)


def _emit_q4_0_pair_block(lines: list[str], pA: str, pB: str, accA: int, accB: int) -> None:
    lines.extend([
        f"    vmovdqu     xmm4, XMMWORD PTR [{pA} + 2]",
        f"    vinserti128 ymm4, ymm4, XMMWORD PTR [{pB} + 2], 1",
        "    vpand       ymm5, ymm4, ymm14",
        "    vpsrlw      ymm4, ymm4, 4",
        "    vpand       ymm4, ymm4, ymm14",
        "    vpsubb      ymm5, ymm5, ymm15",
        "    vpsubb      ymm4, ymm4, ymm15",
        "    vpmovsxbd   ymm10, xmm5",
        "    vpsrldq     xmm11, xmm5, 8",
        "    vpmovsxbd   ymm11, xmm11",
        "    vcvtdq2ps   ymm10, ymm10",
        "    vcvtdq2ps   ymm11, ymm11",
        "    vmulps      ymm10, ymm10, ymm6",
        "    vfmadd231ps ymm10, ymm11, ymm7",
        "    vpmovsxbd   ymm12, xmm4",
        "    vpsrldq     xmm13, xmm4, 8",
        "    vpmovsxbd   ymm13, xmm13",
        "    vcvtdq2ps   ymm12, ymm12",
        "    vcvtdq2ps   ymm13, ymm13",
        "    vmulps      ymm12, ymm12, ymm8",
        "    vfmadd231ps ymm12, ymm13, ymm9",
        "    vaddps      ymm10, ymm10, ymm12",
        f"    movzx       eax, WORD PTR [{pA}]",
        "    vmovd       xmm11, eax",
        "    vcvtph2ps   xmm11, xmm11",
        "    vbroadcastss ymm11, xmm11",
        f"    vfmadd231ps ymm{accA}, ymm10, ymm11",
        "    vextracti128 xmm5, ymm5, 1",
        "    vextracti128 xmm4, ymm4, 1",
        "    vpmovsxbd   ymm10, xmm5",
        "    vpsrldq     xmm5, xmm5, 8",
        "    vpmovsxbd   ymm11, xmm5",
        "    vcvtdq2ps   ymm10, ymm10",
        "    vcvtdq2ps   ymm11, ymm11",
        "    vmulps      ymm10, ymm10, ymm6",
        "    vfmadd231ps ymm10, ymm11, ymm7",
        "    vpmovsxbd   ymm12, xmm4",
        "    vpsrldq     xmm4, xmm4, 8",
        "    vpmovsxbd   ymm13, xmm4",
        "    vcvtdq2ps   ymm12, ymm12",
        "    vcvtdq2ps   ymm13, ymm13",
        "    vmulps      ymm12, ymm12, ymm8",
        "    vfmadd231ps ymm12, ymm13, ymm9",
        "    vaddps      ymm10, ymm10, ymm12",
        f"    movzx       eax, WORD PTR [{pB}]",
        "    vmovd       xmm11, eax",
        "    vcvtph2ps   xmm11, xmm11",
        "    vbroadcastss ymm11, xmm11",
        f"    vfmadd231ps ymm{accB}, ymm10, ymm11",
    ])


def gen_nr_gemv_base_q4_0_4row_asm(abi: str = "win64") -> str:
    symbol = "nr_gemv_base_q4_0_4row"
    L = f".L_{symbol}"
    lines: list[str] = []
    layout = emit_prologue(lines, symbol, abi=abi, save_gprs=STD_GPRS, save_xmms=STD_XMMS, local_bytes=0, n_args=1)

    lines.extend([
        "    mov         ebx, DWORD PTR [rcx + 40]",
        "    test        ebx, ebx",
        f"    jz          {L}_epilogue",
        "    mov         r15d, DWORD PTR [rcx + 32]",
        "    shr         r15, 5",
        "    imul        rax, r15, 18",
        "    lea         r14, [rax + rax*2]",
        "    mov         r11d, DWORD PTR [rcx + 36]",
        "    lea         r8, [r11*4]",
        "    imul        r8, rax",
        "    add         r8, QWORD PTR [rcx + 0]",
        "    lea         r9, [r8 + rax]",
        "    lea         r10, [r9 + rax]",
        "    lea         rdi, [r10 + rax]",
        "    mov         r13, QWORD PTR [rcx + 16]",
        "    mov         rdx, QWORD PTR [rcx + 24]",
        "    xor         r12, r12",
        "    cmp         DWORD PTR [rcx + 44], 0",
        f"    je          {L}_bias_done",
        "    mov         r12, QWORD PTR [rcx + 8]",
        "    test        r12, r12",
        f"    jz          {L}_bias_done",
        "    shl         r11, 4",
        "    add         r12, r11",
        f"{L}_bias_done:",
        f"    vpbroadcastd ymm14, DWORD PTR [rip + {L}_mask0f]",
        f"    vpbroadcastd ymm15, DWORD PTR [rip + {L}_bias8]",
        ".p2align 4",
        f"{L}_row:",
        "    vxorps      ymm0, ymm0, ymm0",
        "    vxorps      ymm1, ymm1, ymm1",
        "    vxorps      ymm2, ymm2, ymm2",
        "    vxorps      ymm3, ymm3, ymm3",
        "    mov         rsi, r13",
        "    mov         rbp, r15",
        "    test        rbp, rbp",
        f"    jz          {L}_blk_done",
        ".p2align 4",
        f"{L}_blk:",
        "    vmovups     ymm6, YMMWORD PTR [rsi + 0]",
        "    vmovups     ymm7, YMMWORD PTR [rsi + 32]",
        "    vmovups     ymm8, YMMWORD PTR [rsi + 64]",
        "    vmovups     ymm9, YMMWORD PTR [rsi + 96]",
    ])
    _emit_q4_0_pair_block(lines, "r8", "r9", 0, 1)
    _emit_q4_0_pair_block(lines, "r10", "rdi", 2, 3)
    lines.extend([
        "    add         r8, 18",
        "    add         r9, 18",
        "    add         r10, 18",
        "    add         rdi, 18",
        "    add         rsi, 128",
        "    dec         rbp",
        f"    jnz         {L}_blk",
        f"{L}_blk_done:",
        "    vhaddps     ymm0, ymm0, ymm1",
        "    vhaddps     ymm2, ymm2, ymm3",
        "    vhaddps     ymm0, ymm0, ymm2",
        "    vextractf128 xmm4, ymm0, 1",
        "    vaddps      xmm0, xmm0, xmm4",
        "    test        r12, r12",
        f"    jz          {L}_nb",
        "    vaddps      xmm0, xmm0, XMMWORD PTR [r12]",
        "    add         r12, 16",
        f"{L}_nb:",
        "    vmovups     XMMWORD PTR [rdx], xmm0",
        "    add         rdx, 16",
        "    add         r8, r14",
        "    add         r9, r14",
        "    add         r10, r14",
        "    add         rdi, r14",
        "    dec         ebx",
        f"    jnz         {L}_row",
        f"{L}_epilogue:",
    ])

    emit_epilogue(lines, layout, symbol, uses_ymm=True)
    emit_rodata_section(lines, abi)
    lines.extend([
        ".balign 16",
        f"{L}_mask0f:",
        "    .long 0x0f0f0f0f",
        f"{L}_bias8:",
        "    .long 0x08080808",
    ])
    emit_file_footer(lines, abi)
    return "\n".join(lines)


PRODUCTION_GEMV_KERNELS = (
    "nr_gemv_int8_u8rel_4row_nta",
    "nr_gemv_nf4_u8rel_4row_nta",
    "nr_gemv_nf3_u8rel_4row_nta",
    "nr_gemv_nf4_u8rel_1row_nta",
    "nr_gemv_nf3_u8rel_1row_nta",
    "nr_gemv_fused_wgate_wup_nf4_u8rel_4row_nta",
    "nr_gemv_wdown_col_nf4_u8rel_nta",
    "nr_gemv_wdown_col_nf3_u8rel_nta",
    "nr_gemv_lmhead_1bit_32row_nta",
    "nr_gemv_lmhead_bf16_sparse_1row",
)

BASELINE_GEMV_KERNELS = (
    "nr_gemv_base_f32_4row",
    "nr_gemv_base_bf16_4row",
    "nr_gemv_base_q4_0_4row",
)


def emit_all_gemv_kernels(abi: str = "win64", pf_dist: int = 3584) -> dict[str, str]:
    """Return {symbol: asm_text} for all 10 production + 3 baseline GEMV kernels."""
    return {
        "nr_gemv_int8_u8rel_4row_nta": gen_nr_gemv_int8_u8rel_4row_nta_asm(abi=abi),
        "nr_gemv_nf4_u8rel_4row_nta": gen_nr_gemv_nf4_u8rel_4row_nta_asm(abi=abi),
        "nr_gemv_nf3_u8rel_4row_nta": gen_nr_gemv_nf3_u8rel_4row_nta_asm(abi=abi),
        "nr_gemv_nf4_u8rel_1row_nta": gen_nr_gemv_nf4_u8rel_1row_nta_asm(abi=abi),
        "nr_gemv_nf3_u8rel_1row_nta": gen_nr_gemv_nf3_u8rel_1row_nta_asm(abi=abi),
        "nr_gemv_fused_wgate_wup_nf4_u8rel_4row_nta": gen_nr_gemv_fused_wgate_wup_nf4_u8rel_4row_nta_asm(
            abi=abi, pf_dist=pf_dist
        ),
        "nr_gemv_wdown_col_nf4_u8rel_nta": gen_nr_gemv_wdown_col_nf4_u8rel_nta_asm(abi=abi),
        "nr_gemv_wdown_col_nf3_u8rel_nta": gen_nr_gemv_wdown_col_nf3_u8rel_nta_asm(abi=abi),
        "nr_gemv_lmhead_1bit_32row_nta": gen_nr_gemv_lmhead_1bit_32row_nta_asm(abi=abi),
        "nr_gemv_lmhead_bf16_sparse_1row": gen_nr_gemv_lmhead_bf16_sparse_1row_asm(abi=abi),
        "nr_gemv_base_f32_4row": gen_nr_gemv_base_f32_4row_asm(abi=abi),
        "nr_gemv_base_bf16_4row": gen_nr_gemv_base_bf16_4row_asm(abi=abi),
        "nr_gemv_base_q4_0_4row": gen_nr_gemv_base_q4_0_4row_asm(abi=abi),
    }
