"""
Dual-ABI (Win64 & Linux SysV) x86-64 AVX2+FMA3 Non-Restoring Micro-Tile GEMM Kernel Suite.

Zero duplicate weight storage: reads the EXACT quantized binary weight layouts emitted by
primitives.py for batch=1 GEMV, amortizing weight dequantization & DRAM loads across K tokens:
  1. nr_gemm_nf4_u8rel_4row_k8        (4-row NF4 u8_rel, K=8, 1l/2l + bias + BF16 sinks)
  2. nr_gemm_int8_u8rel_4row_k8       (4-row INT8 u8_rel, K=8, register-resident accs)
  3. nr_gemm_nf3_u8rel_4row_k8        (4-row NF3 vpxor u8_rel, K=8, corr255)
  4. nr_gemm_nf4_u8rel_1row_k8        (1-row NF4 u8_rel contiguous/sparse, K=8)
  5. nr_gemm_wdown_col_nf4_u8rel_k4            (Design A Kc=16 col-major NF4, K=4 MR=16 + BF16 sinks)
  6. nr_gemm_fused_wgate_wup_nf4_u8rel_4row_k8 (A-4a fused W_gate+W_up NF4 slab, K=8, 0 B duplicate storage)

Every kernel enforces:
  - 0 .incbin, 0 dynamic allocs/memcpy, 0 B decompression buffers
  - max_stack <= 504 B (Win64 <= 488 B, SysV <= 328 B)
  - vzeroupper before ret
  - Total 6-kernel GEMM suite .text <= 32 KiB L1i resident
"""

from __future__ import annotations

from .abi import (
    STD_GPRS,
    STD_XMMS,
    emit_epilogue,
    emit_file_footer,
    emit_prologue,
    emit_rodata_section,
)
from .gemv_emitters import (
    nf3_pos_u8_lut_asm_bytes,
    nf4_bf16_hi_asm_bytes,
    nf4_bf16_lo_asm_bytes,
    nf4_u8_lut_asm_bytes,
)


def _emit_hsum_8x_i32_to_ymm0(lines: list[str], tmp0: str = "ymm8", tmp1: str = "ymm9") -> None:
    t0_x = "x" + tmp0[1:]
    lines.extend([
        f"    vpunpckldq  {tmp0}, ymm0, ymm1",
        f"    vpunpckhdq  {tmp1}, ymm0, ymm1",
        f"    vpaddd      ymm0, {tmp0}, {tmp1}",
        f"    vpunpckldq  {tmp0}, ymm2, ymm3",
        f"    vpunpckhdq  {tmp1}, ymm2, ymm3",
        f"    vpaddd      ymm2, {tmp0}, {tmp1}",
        f"    vpunpcklqdq {tmp0}, ymm0, ymm2",
        f"    vpunpckhqdq {tmp1}, ymm0, ymm2",
        f"    vpaddd      ymm0, {tmp0}, {tmp1}",
        f"    vextracti128 {t0_x}, ymm0, 1",
        f"    vpaddd      xmm0, xmm0, {t0_x}",
        f"    vpunpckldq  {tmp0}, ymm4, ymm5",
        f"    vpunpckhdq  {tmp1}, ymm4, ymm5",
        f"    vpaddd      ymm4, {tmp0}, {tmp1}",
        f"    vpunpckldq  {tmp0}, ymm6, ymm7",
        f"    vpunpckhdq  {tmp1}, ymm6, ymm7",
        f"    vpaddd      ymm6, {tmp0}, {tmp1}",
        f"    vpunpcklqdq {tmp0}, ymm4, ymm6",
        f"    vpunpckhqdq {tmp1}, ymm4, ymm6",
        f"    vpaddd      ymm4, {tmp0}, {tmp1}",
        f"    vextracti128 {t0_x}, ymm4, 1",
        f"    vpaddd      xmm4, xmm4, {t0_x}",
        "    vinserti128 ymm0, ymm0, xmm4, 1",
    ])


def _emit_nf3_gemm_rdata(lines: list[str], L: str) -> None:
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
        ".balign 32",
        f"{L}_mask03_32:",
        "    .long 0x03030303, 0x03030303, 0x03030303, 0x03030303",
        "    .long 0x03030303, 0x03030303, 0x03030303, 0x03030303",
        ".balign 16",
        f"{L}_ones_i16:",
        "    .long 0x00010001",
    ])


def _emit_gemm_4row_sink_postloop(
    lines: list[str], L: str, args_off: int, y_off: int, rg_off: int, nrg_off: int, bias_base_off: int
) -> None:
    lines.extend([
        f"{L}_check_sinks:",
        f"    mov         r9, QWORD PTR [rsp + {args_off}]",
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
        "    mov         rbp, r12",
        "    shl         rbp, 8",
        f"    mov         r10d, DWORD PTR [rsp + {rg_off}]",
        f"    mov         r11d, DWORD PTR [rsp + {nrg_off}]",
        "    shl         r10d, 2",
        "    shl         r11d, 2",
        "    mov         r15, QWORD PTR [r9 + 136]",
        ".p2align 4",
        f"{L}_sink_loop:",
        "    mov         edx, DWORD PTR [r13]",
        "    mov         eax, edx",
        "    sub         eax, r10d",
        "    cmp         eax, r11d",
        f"    jae         {L}_sink_next",
        "    mov         rsi, QWORD PTR [r9 + 48]",
        f"    mov         rdi, QWORD PTR [rsp + {y_off}]",
        "    lea         rdi, [rdi + rax*4]",
        "    mov         eax, DWORD PTR [r9 + 124]",
        "    cmp         eax, 2",
        f"    jb          {L}_sink_tail1_check",
        "",
        ".p2align 4",
        f"{L}_sink_pair_kloop:",
        "    mov         r8, r14",
        "    mov         rcx, rsi",
        "    vxorps      ymm0, ymm0, ymm0",
        "    vxorps      ymm1, ymm1, ymm1",
        "    vxorps      ymm2, ymm2, ymm2",
        "    vxorps      ymm3, ymm3, ymm3",
        "    vxorps      ymm4, ymm4, ymm4",
        "    vxorps      ymm5, ymm5, ymm5",
        "    vxorps      ymm6, ymm6, ymm6",
        "    vxorps      ymm7, ymm7, ymm7",
        "    push        rax",
        "    mov         eax, r12d",
        "    shl         eax, 2",
        ".p2align 4",
        f"{L}_sink_pair_dot:",
        "    vpmovzxwd   ymm8,  XMMWORD PTR [r8]",
        "    vpslld      ymm8,  ymm8,  16",
        "    vpmovzxwd   ymm9,  XMMWORD PTR [r8 + 16]",
        "    vpslld      ymm9,  ymm9,  16",
        "    vpmovzxwd   ymm10, XMMWORD PTR [r8 + 32]",
        "    vpslld      ymm10, ymm10, 16",
        "    vpmovzxwd   ymm11, XMMWORD PTR [r8 + 48]",
        "    vpslld      ymm11, ymm11, 16",
        "    vfmadd231ps ymm0, ymm8,  YMMWORD PTR [rcx]",
        "    vfmadd231ps ymm1, ymm9,  YMMWORD PTR [rcx + 32]",
        "    vfmadd231ps ymm2, ymm10, YMMWORD PTR [rcx + 64]",
        "    vfmadd231ps ymm3, ymm11, YMMWORD PTR [rcx + 96]",
        "    vfmadd231ps ymm4, ymm8,  YMMWORD PTR [rcx + r15]",
        "    vfmadd231ps ymm5, ymm9,  YMMWORD PTR [rcx + r15 + 32]",
        "    vfmadd231ps ymm6, ymm10, YMMWORD PTR [rcx + r15 + 64]",
        "    vfmadd231ps ymm7, ymm11, YMMWORD PTR [rcx + r15 + 96]",
        "    add         r8, 64",
        "    add         rcx, 128",
        "    dec         eax",
        f"    jnz         {L}_sink_pair_dot",
        "    pop         rax",
        "    vaddps      ymm0, ymm0, ymm1",
        "    vaddps      ymm2, ymm2, ymm3",
        "    vaddps      ymm0, ymm0, ymm2",
        "    vextractf128 xmm1, ymm0, 1",
        "    vaddps      xmm0, xmm0, xmm1",
        "    vhaddps     xmm0, xmm0, xmm0",
        "    vhaddps     xmm0, xmm0, xmm0",
        "    vaddps      ymm4, ymm4, ymm5",
        "    vaddps      ymm6, ymm6, ymm7",
        "    vaddps      ymm4, ymm4, ymm6",
        "    vextractf128 xmm5, ymm4, 1",
        "    vaddps      xmm4, xmm4, xmm5",
        "    vhaddps     xmm4, xmm4, xmm4",
        "    vhaddps     xmm4, xmm4, xmm4",
        f"    mov         rcx, QWORD PTR [rsp + {bias_base_off}]",
        "    test        rcx, rcx",
        f"    jz          {L}_sink_pair_nobias",
        "    vmovss      xmm8, DWORD PTR [rcx + rdx*4]",
        "    vaddss      xmm0, xmm0, xmm8",
        "    vaddss      xmm4, xmm4, xmm8",
        f"{L}_sink_pair_nobias:",
        "    vmovss      DWORD PTR [rdi], xmm0",
        "    add         rdi, QWORD PTR [r9 + 128]",
        "    vmovss      DWORD PTR [rdi], xmm4",
        "    add         rdi, QWORD PTR [r9 + 128]",
        "    lea         rsi, [rsi + r15*2]",
        "    sub         eax, 2",
        "    cmp         eax, 2",
        f"    jae         {L}_sink_pair_kloop",
        "",
        f"{L}_sink_tail1_check:",
        "    test        eax, eax",
        f"    jz          {L}_sink_next",
        "    mov         r8, r14",
        "    mov         rcx, rsi",
        "    vxorps      ymm0, ymm0, ymm0",
        "    vxorps      ymm1, ymm1, ymm1",
        "    vxorps      ymm2, ymm2, ymm2",
        "    vxorps      ymm3, ymm3, ymm3",
        "    mov         eax, r12d",
        "    shl         eax, 2",
        ".p2align 4",
        f"{L}_sink_tail_dot:",
        "    vpmovzxwd   ymm4, XMMWORD PTR [r8]",
        "    vpslld      ymm4, ymm4, 16",
        "    vfmadd231ps ymm0, ymm4, YMMWORD PTR [rcx]",
        "    vpmovzxwd   ymm5, XMMWORD PTR [r8 + 16]",
        "    vpslld      ymm5, ymm5, 16",
        "    vfmadd231ps ymm1, ymm5, YMMWORD PTR [rcx + 32]",
        "    vpmovzxwd   ymm6, XMMWORD PTR [r8 + 32]",
        "    vpslld      ymm6, ymm6, 16",
        "    vfmadd231ps ymm2, ymm6, YMMWORD PTR [rcx + 64]",
        "    vpmovzxwd   ymm7, XMMWORD PTR [r8 + 48]",
        "    vpslld      ymm7, ymm7, 16",
        "    vfmadd231ps ymm3, ymm7, YMMWORD PTR [rcx + 96]",
        "    add         r8, 64",
        "    add         rcx, 128",
        "    dec         eax",
        f"    jnz         {L}_sink_tail_dot",
        "    vaddps      ymm0, ymm0, ymm1",
        "    vaddps      ymm2, ymm2, ymm3",
        "    vaddps      ymm0, ymm0, ymm2",
        "    vextractf128 xmm1, ymm0, 1",
        "    vaddps      xmm0, xmm0, xmm1",
        "    vhaddps     xmm0, xmm0, xmm0",
        "    vhaddps     xmm0, xmm0, xmm0",
        f"    mov         rcx, QWORD PTR [rsp + {bias_base_off}]",
        "    test        rcx, rcx",
        f"    jz          {L}_sink_tail_nobias",
        "    vaddss      xmm0, xmm0, DWORD PTR [rcx + rdx*4]",
        f"{L}_sink_tail_nobias:",
        "    vmovss      DWORD PTR [rdi], xmm0",
        "",
        f"{L}_sink_next:",
        "    add         r13, 4",
        "    add         r14, rbp",
        "    dec         ebx",
        f"    jnz         {L}_sink_loop",
    ])


def _emit_4row_transpose_scale_store_k8(
    lines: list[str],
    L: str,
    tag: str,
    from_regs: tuple[int, int, int, int] | None,
    acc_off: int,
    bias_ptr_off: int,
    ld_y_off: int,
    k_cur_off: int,
    y_cur_off: int,
) -> None:
    if from_regs is not None:
        r0, r1, r2, r3 = from_regs
        lines.extend([
            f"    vunpcklps   ymm4, ymm{r0}, ymm{r1}",
            f"    vunpckhps   ymm5, ymm{r0}, ymm{r1}",
            f"    vunpcklps   ymm6, ymm{r2}, ymm{r3}",
            f"    vunpckhps   ymm7, ymm{r2}, ymm{r3}",
        ])
    else:
        lines.extend([
            f"    vmovups     ymm0, YMMWORD PTR [rsp + {acc_off + 0}]",
            f"    vmovups     ymm1, YMMWORD PTR [rsp + {acc_off + 32}]",
            f"    vmovups     ymm2, YMMWORD PTR [rsp + {acc_off + 64}]",
            f"    vmovups     ymm3, YMMWORD PTR [rsp + {acc_off + 96}]",
            "    vunpcklps   ymm4, ymm0, ymm1",
            "    vunpckhps   ymm5, ymm0, ymm1",
            "    vunpcklps   ymm6, ymm2, ymm3",
            "    vunpckhps   ymm7, ymm2, ymm3",
        ])
    lines.extend([
        "    vunpcklpd   ymm0, ymm4, ymm6",
        "    vunpckhpd   ymm1, ymm4, ymm6",
        "    vunpcklpd   ymm2, ymm5, ymm7",
        "    vunpckhpd   ymm3, ymm5, ymm7",
        "    vpmovzxwd   xmm4, QWORD PTR [r8]",
        "    vpslld      xmm4, xmm4, 16",
        "    vinsertf128 ymm4, ymm4, xmm4, 1",
        "    vmulps      ymm0, ymm0, ymm4",
        "    vmulps      ymm1, ymm1, ymm4",
        "    vmulps      ymm2, ymm2, ymm4",
        "    vmulps      ymm3, ymm3, ymm4",
        f"    mov         rax, QWORD PTR [rsp + {bias_ptr_off}]",
        "    test        rax, rax",
        f"    jz          {L}_{tag}_nobias",
        "    vbroadcastf128 ymm5, XMMWORD PTR [rax]",
        "    vaddps      ymm0, ymm0, ymm5",
        "    vaddps      ymm1, ymm1, ymm5",
        "    vaddps      ymm2, ymm2, ymm5",
        "    vaddps      ymm3, ymm3, ymm5",
        "    add         rax, 16",
        f"    mov         QWORD PTR [rsp + {bias_ptr_off}], rax",
        f"{L}_{tag}_nobias:",
        f"    mov         rdi, QWORD PTR [rsp + {y_cur_off}]",
        "    lea         rax, [rdi + 16]",
        f"    mov         QWORD PTR [rsp + {y_cur_off}], rax",
        f"    mov         rax, QWORD PTR [rsp + {ld_y_off}]",
        f"    mov         ecx, DWORD PTR [rsp + {k_cur_off}]",
        "    cmp         ecx, 8",
        f"    jne         {L}_{tag}_tail_store",
        "    vmovups     XMMWORD PTR [rdi], xmm0",
        "    add         rdi, rax",
        "    vmovups     XMMWORD PTR [rdi], xmm1",
        "    add         rdi, rax",
        "    vmovups     XMMWORD PTR [rdi], xmm2",
        "    add         rdi, rax",
        "    vmovups     XMMWORD PTR [rdi], xmm3",
        "    add         rdi, rax",
        "    vextractf128 XMMWORD PTR [rdi], ymm0, 1",
        "    add         rdi, rax",
        "    vextractf128 XMMWORD PTR [rdi], ymm1, 1",
        "    add         rdi, rax",
        "    vextractf128 XMMWORD PTR [rdi], ymm2, 1",
        "    add         rdi, rax",
        "    vextractf128 XMMWORD PTR [rdi], ymm3, 1",
        f"    jmp         {L}_{tag}_stored",
        f"{L}_{tag}_tail_store:",
        "    vmovups     XMMWORD PTR [rdi], xmm0",
        "    cmp         ecx, 1",
        f"    jbe         {L}_{tag}_stored",
        "    add         rdi, rax",
        "    vmovups     XMMWORD PTR [rdi], xmm1",
        "    cmp         ecx, 2",
        f"    jbe         {L}_{tag}_stored",
        "    add         rdi, rax",
        "    vmovups     XMMWORD PTR [rdi], xmm2",
        "    cmp         ecx, 3",
        f"    jbe         {L}_{tag}_stored",
        "    add         rdi, rax",
        "    vmovups     XMMWORD PTR [rdi], xmm3",
        "    cmp         ecx, 4",
        f"    jbe         {L}_{tag}_stored",
        "    add         rdi, rax",
        "    vextractf128 XMMWORD PTR [rdi], ymm0, 1",
        "    cmp         ecx, 5",
        f"    jbe         {L}_{tag}_stored",
        "    add         rdi, rax",
        "    vextractf128 XMMWORD PTR [rdi], ymm1, 1",
        "    cmp         ecx, 6",
        f"    jbe         {L}_{tag}_stored",
        "    add         rdi, rax",
        "    vextractf128 XMMWORD PTR [rdi], ymm2, 1",
        f"{L}_{tag}_stored:",
    ])


def _emit_nf4_1row_1limb_cols_k8(
    lines: list[str], w_reg: str, x_reg: str, w_lo: str, w_hi: str, t0: str, t1: str
) -> None:
    c_stride = 32 * 8
    lines.extend([
        f"    vmovdqu     {w_hi}, YMMWORD PTR [{w_reg} + 0]",
        f"    vpand       {w_lo}, {w_hi}, ymm13",
        f"    vpsrlw      {w_hi}, {w_hi}, 4",
        f"    vpand       {w_hi}, {w_hi}, ymm13",
        f"    vpshufb     {w_lo}, ymm14, {w_lo}",
        f"    vpshufb     {w_hi}, ymm14, {w_hi}",
    ])
    for k in range(8):
        lines.extend([
            f"    vpmaddubsw  {t0}, {w_lo}, YMMWORD PTR [{x_reg} + {k * 32}]",
            f"    vpmaddubsw  {t1}, {w_hi}, YMMWORD PTR [{x_reg} + {c_stride + k * 32}]",
            f"    vpmaddwd    {t0}, {t0}, ymm11",
            f"    vpmaddwd    {t1}, {t1}, ymm11",
            f"    vpaddd      ymm{k}, {t0}, {t1}",
        ])
    lines.extend([
        f"    vmovdqu     {w_hi}, YMMWORD PTR [{w_reg} + 32]",
        f"    vpand       {w_lo}, {w_hi}, ymm13",
        f"    vpsrlw      {w_hi}, {w_hi}, 4",
        f"    vpand       {w_hi}, {w_hi}, ymm13",
        f"    vpshufb     {w_lo}, ymm14, {w_lo}",
        f"    vpshufb     {w_hi}, ymm14, {w_hi}",
    ])
    for k in range(8):
        lines.extend([
            f"    vpmaddubsw  {t0}, {w_lo}, YMMWORD PTR [{x_reg} + {2 * c_stride + k * 32}]",
            f"    vpmaddubsw  {t1}, {w_hi}, YMMWORD PTR [{x_reg} + {3 * c_stride + k * 32}]",
            f"    vpmaddwd    {t0}, {t0}, ymm11",
            f"    vpmaddwd    {t1}, {t1}, ymm11",
            f"    vpaddd      {t0}, {t0}, {t1}",
            f"    vpaddd      ymm{k}, ymm{k}, {t0}",
        ])


def _emit_nf4_1row_2limb_cols_k8(
    lines: list[str], w_reg: str, xhi_expr: str, xlo_expr: str, w_lo: str, w_hi: str, t0: str, t1: str, t2: str
) -> None:
    c_stride = 32 * 8
    for half, w_off, x_base_off in ((0, 0, 0), (1, 32, 2 * c_stride)):
        lines.extend([
            f"    vmovdqu     {w_hi}, YMMWORD PTR [{w_reg} + {w_off}]",
            f"    vpand       {w_lo}, {w_hi}, ymm13",
            f"    vpsrlw      {w_hi}, {w_hi}, 4",
            f"    vpand       {w_hi}, {w_hi}, ymm13",
            f"    vpshufb     {w_lo}, ymm14, {w_lo}",
            f"    vpshufb     {w_hi}, ymm14, {w_hi}",
        ])
        for k in range(8):
            o0 = x_base_off + k * 32
            o1 = x_base_off + c_stride + k * 32
            lines.extend([
                f"    vpmaddubsw  {t0}, {w_lo}, YMMWORD PTR [{xhi_expr} + {o0}]",
                f"    vpmaddubsw  {t1}, {w_hi}, YMMWORD PTR [{xhi_expr} + {o1}]",
                f"    vpaddw      {t0}, {t0}, {t1}",
                f"    vpmaddwd    {t0}, {t0}, ymm11",
                f"    vpslld      {t0}, {t0}, 6",
                f"    vpmaddubsw  {t1}, {w_lo}, YMMWORD PTR [{xlo_expr} + {o0}]",
                f"    vpmaddubsw  {t2}, {w_hi}, YMMWORD PTR [{xlo_expr} + {o1}]",
                f"    vpaddw      {t1}, {t1}, {t2}",
                f"    vpmaddwd    {t1}, {t1}, ymm11",
                f"    vpaddd      {t0}, {t0}, {t1}",
            ])
            if half == 0:
                lines.append(f"    vmovdqa     ymm{k}, {t0}")
            else:
                lines.append(f"    vpaddd      ymm{k}, ymm{k}, {t0}")


def _emit_int8_1row_1limb_cols_k8(
    lines: list[str], L: str, tag: str, w_reg: str, x_reg: str, w_tmp: str, t0: str, t1: str
) -> None:
    c_stride = 32 * 8
    for k in range(8):
        lines.append(f"    vpxor       ymm{k}, ymm{k}, ymm{k}")
    lines.extend([
        f"    mov         r9, {x_reg}",
        "    mov         edx, 4",
        ".p2align 4",
        f"{L}_{tag}_cloop:",
        f"    vmovdqu     {w_tmp}, YMMWORD PTR [{w_reg}]",
    ])
    for k in range(0, 8, 2):
        lines.extend([
            f"    vpmaddubsw  {t0}, {w_tmp}, YMMWORD PTR [r9 + {k * 32}]",
            f"    vpmaddubsw  {t1}, {w_tmp}, YMMWORD PTR [r9 + {(k + 1) * 32}]",
            f"    vpmaddwd    {t0}, {t0}, ymm11",
            f"    vpmaddwd    {t1}, {t1}, ymm11",
            f"    vpaddd      ymm{k},     ymm{k},     {t0}",
            f"    vpaddd      ymm{k + 1}, ymm{k + 1}, {t1}",
        ])
    lines.extend([
        f"    add         {w_reg}, 32",
        f"    add         r9, {c_stride}",
        "    dec         edx",
        f"    jnz         {L}_{tag}_cloop",
    ])


def _emit_int8_1row_2limb_cols_k8(
    lines: list[str], L: str, tag: str, w_reg: str, w_tmp: str, t0: str, t1: str
) -> None:
    c_stride = 32 * 8
    for k in range(8):
        lines.append(f"    vpxor       ymm{k}, ymm{k}, ymm{k}")
    lines.extend([
        "    mov         r9, rcx",
        "    mov         edx, 4",
        ".p2align 4",
        f"{L}_{tag}_cloop:",
        f"    vmovdqu     {w_tmp}, YMMWORD PTR [{w_reg}]",
    ])
    for k in range(8):
        off = k * 32
        lines.extend([
            f"    vpmaddubsw  {t0}, {w_tmp}, YMMWORD PTR [r12 + r9 + {off}]",
            f"    vpmaddwd    {t0}, {t0}, ymm11",
            f"    vpslld      {t0}, {t0}, 6",
            f"    vpmaddubsw  {t1}, {w_tmp}, YMMWORD PTR [r13 + r9 + {off}]",
            f"    vpmaddwd    {t1}, {t1}, ymm11",
            f"    vpaddd      {t0}, {t0}, {t1}",
            f"    vpaddd      ymm{k}, ymm{k}, {t0}",
        ])
    lines.extend([
        f"    add         {w_reg}, 32",
        f"    add         r9, {c_stride}",
        "    dec         edx",
        f"    jnz         {L}_{tag}_cloop",
    ])


def _emit_nf3_1row_1limb_cols_k8(
    lines: list[str], L: str, w_reg: str, x_reg: str, w_tmp: str, t0: str, t1: str
) -> None:
    c_stride = 32 * 8
    for c in range(4):
        wo = c * 48
        lines.extend([
            f"    vpbroadcastq {w_tmp}, QWORD PTR [{w_reg} + {wo}]",
            f"    vpsrlvq     {w_tmp}, {w_tmp}, YMMWORD PTR [rip + {L}_sh0246]",
            f"    vpand       {w_tmp}, {w_tmp}, YMMWORD PTR [rip + {L}_mask03_32]",
            f"    vpshufb     {w_tmp}, ymm14, {w_tmp}",
            f"    vpbroadcastd {t0}, DWORD PTR [{w_reg} + {wo + 8}]",
            f"    vpshufb     {t0}, {t0}, YMMWORD PTR [rip + {L}_shuf_hi1]",
            f"    vpand       {t0}, {t0}, ymm13",
            f"    vpcmpeqb    {t0}, {t0}, ymm13",
            f"    vpxor       {w_tmp}, {w_tmp}, {t0}",
        ])
        for k in range(0, 8, 2):
            lines.extend([
                f"    vpmaddubsw  {t0}, {w_tmp}, YMMWORD PTR [{x_reg} + {c * c_stride + k * 32}]",
                f"    vpmaddubsw  {t1}, {w_tmp}, YMMWORD PTR [{x_reg} + {c * c_stride + (k + 1) * 32}]",
            ])
            if c == 0:
                lines.extend([
                    f"    vpmaddwd    ymm{k},     {t0}, ymm11",
                    f"    vpmaddwd    ymm{k + 1}, {t1}, ymm11",
                ])
            else:
                lines.extend([
                    f"    vpmaddwd    {t0}, {t0}, ymm11",
                    f"    vpmaddwd    {t1}, {t1}, ymm11",
                    f"    vpaddd      ymm{k},     ymm{k},     {t0}",
                    f"    vpaddd      ymm{k + 1}, ymm{k + 1}, {t1}",
                ])


def _emit_nf3_1row_2limb_cols_k8(
    lines: list[str], L: str, w_reg: str, xhi_expr: str, xlo_expr: str, w_tmp: str, t0: str, t1: str
) -> None:
    c_stride = 32 * 8
    for c in range(4):
        wo = c * 48
        lines.extend([
            f"    vpbroadcastq {w_tmp}, QWORD PTR [{w_reg} + {wo}]",
            f"    vpsrlvq     {w_tmp}, {w_tmp}, YMMWORD PTR [rip + {L}_sh0246]",
            f"    vpand       {w_tmp}, {w_tmp}, YMMWORD PTR [rip + {L}_mask03_32]",
            f"    vpshufb     {w_tmp}, ymm14, {w_tmp}",
            f"    vpbroadcastd {t0}, DWORD PTR [{w_reg} + {wo + 8}]",
            f"    vpshufb     {t0}, {t0}, YMMWORD PTR [rip + {L}_shuf_hi1]",
            f"    vpand       {t0}, {t0}, ymm13",
            f"    vpcmpeqb    {t0}, {t0}, ymm13",
            f"    vpxor       {w_tmp}, {w_tmp}, {t0}",
        ])
        for k in range(8):
            off = c * c_stride + k * 32
            lines.extend([
                f"    vpmaddubsw  {t0}, {w_tmp}, YMMWORD PTR [{xhi_expr} + {off}]",
                f"    vpmaddwd    {t0}, {t0}, ymm11",
                f"    vpslld      {t0}, {t0}, 6",
                f"    vpmaddubsw  {t1}, {w_tmp}, YMMWORD PTR [{xlo_expr} + {off}]",
                f"    vpmaddwd    {t1}, {t1}, ymm11",
                f"    vpaddd      {t0}, {t0}, {t1}",
            ])
            if c == 0:
                lines.append(f"    vmovdqa     ymm{k}, {t0}")
            else:
                lines.append(f"    vpaddd      ymm{k}, ymm{k}, {t0}")


# ==============================================================================
# Kernels 1-3: 4-Row GEMM K=8 (nf4, int8, nf3)
# ==============================================================================
def _gen_gemm_4row_k8_asm(fmt: str, abi: str = "win64") -> str:
    assert fmt in ("nf4", "int8", "nf3")
    symbol = f"nr_gemm_{fmt}_u8rel_4row_k8"
    L = f".L_{symbol}"
    blk_bytes = {"int8": 516, "nf4": 260, "nf3": 196}[fmt]
    row_pay_step = {"int8": 128, "nf4": 64, "nf3": 12}[fmt]
    x_blk_shift = 10
    sc_blk_shift = 5

    use_stack_acc = fmt in ("nf4", "nf3")
    local_bytes = (128 + 88) if use_stack_acc else 88

    lines: list[str] = []
    layout = emit_prologue(lines, symbol, abi=abi, save_gprs=STD_GPRS, save_xmms=STD_XMMS, local_bytes=local_bytes, n_args=1)
    b = layout.local_base

    acc_off = b
    base_loc = b + (128 if use_stack_acc else 0)
    args_off = base_loc + 0
    y_base_off = base_loc + 8
    rg_off = base_loc + 16
    nrg_off = base_loc + 20
    bias_ptr_off = base_loc + 24
    bias_base_off = base_loc + 32
    stride_off = base_loc + 40
    nblks_off = base_loc + 48
    ld_y_off = base_loc + 56
    k_cur_off = base_loc + 64
    y_cur_off = base_loc + 72
    xlo_off = base_loc + 80
    reg_accs = (12, 13, 14, 15)

    lines.extend([
        f"    mov         QWORD PTR [rsp + {args_off}], rcx",
        "    mov         eax, DWORD PTR [rcx + 124]",
        f"    mov         DWORD PTR [rsp + {k_cur_off}], eax",
        "    test        eax, eax",
        f"    jz          {L}_epilogue",
        "    mov         ebx, DWORD PTR [rcx + 68]",
        f"    mov         DWORD PTR [rsp + {nrg_off}], ebx",
        "    test        ebx, ebx",
        f"    jz          {L}_epilogue",
        "    mov         r15d, DWORD PTR [rcx + 120]",
        f"    mov         QWORD PTR [rsp + {nblks_off}], r15",
        "    test        r15d, r15d",
        f"    jz          {L}_epilogue",
        "    mov         r12, QWORD PTR [rcx + 0]",
        "    mov         r13, QWORD PTR [rcx + 8]",
        f"    mov         QWORD PTR [rsp + {xlo_off}], r13",
        "    mov         r14, QWORD PTR [rcx + 16]",
        "    mov         rbp, QWORD PTR [rcx + 24]",
        "    mov         rdx, QWORD PTR [rcx + 56]",
        f"    mov         QWORD PTR [rsp + {y_base_off}], rdx",
        f"    mov         QWORD PTR [rsp + {y_cur_off}], rdx",
        "    mov         rax, QWORD PTR [rcx + 128]",
        f"    mov         QWORD PTR [rsp + {ld_y_off}], rax",
        "    mov         eax, DWORD PTR [rcx + 64]",
        f"    mov         DWORD PTR [rsp + {rg_off}], eax",
        f"    imul        r10, r15, {blk_bytes}",
        "    add         r10, 8",
        f"    mov         QWORD PTR [rsp + {stride_off}], r10",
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
        lines.extend([
            f"    vmovdqa     ymm14, YMMWORD PTR [rip + {L}_nf3_pos_lut]",
            f"    vmovdqa     ymm13, YMMWORD PTR [rip + {L}_bitmask]",
            f"    vpbroadcastd ymm11, DWORD PTR [rip + {L}_ones_i16]",
        ])

    lines.extend([
        "    mov         r8, rax",
        "    imul        r8, r10",
        "    add         r8, QWORD PTR [rcx + 88]",
        "    xor         r9, r9",
        f"    mov         QWORD PTR [rsp + {bias_ptr_off}], r9",
        f"    mov         QWORD PTR [rsp + {bias_base_off}], r9",
        "    cmp         DWORD PTR [rcx + 80], 0",
        f"    je          {L}_bias_ready",
        "    mov         r9, QWORD PTR [rcx + 96]",
        "    test        r9, r9",
        f"    jz          {L}_bias_ready",
        f"    mov         QWORD PTR [rsp + {bias_base_off}], r9",
        "    shl         rax, 4",
        "    add         r9, rax",
        f"    mov         QWORD PTR [rsp + {bias_ptr_off}], r9",
        f"{L}_bias_ready:",
        "    cmp         DWORD PTR [rcx + 72], r15d",
        f"    jne         {L}_gen_row",
        "    cmp         DWORD PTR [rcx + 76], 0",
        f"    jne         {L}_gen_row",
        "",
    ])

    def _emit_blk_body(mode: str, tag: str) -> None:
        if not use_stack_acc:
            lines.extend([
                "    mov         rdi, rsi",
                f"    shl         rdi, {sc_blk_shift}",
                "    lea         rax, [r11 + 4]",
            ])
            for r in range(4):
                acc_r = reg_accs[r]
                if mode == "1l":
                    _emit_int8_1row_1limb_cols_k8(lines, L, f"{tag}_r{r}", "rax", "rcx", "ymm8", "ymm9", "ymm10")
                else:
                    _emit_int8_1row_2limb_cols_k8(lines, L, f"{tag}_r{r}", "rax", "ymm8", "ymm9", "ymm10")
                _emit_hsum_8x_i32_to_ymm0(lines, "ymm8", "ymm9")
                lines.extend([
                    "    vpsubd      ymm0, ymm0, YMMWORD PTR [rbp + rdi]",
                    "    vcvtdq2ps   ymm0, ymm0",
                    f"    movzx       edx, BYTE PTR [r11 + {r}]",
                    "    vxorps      xmm8, xmm8, xmm8",
                    "    vcvtsi2ss   xmm8, xmm8, edx",
                    "    vbroadcastss ymm8, xmm8",
                    "    vmulps      ymm8, ymm8, YMMWORD PTR [r14 + rdi]",
                    f"    vfmadd231ps ymm{acc_r}, ymm0, ymm8",
                ])
        else:
            lines.extend([
                "    mov         rdi, rsi",
                "    shl         rdi, 5",
                "    lea         rax, [r11 + 4]",
                "    xor         r9, r9",
                ".p2align 4",
                f"{L}_{tag}_rloop:",
            ])
            if fmt == "nf4":
                if mode == "1l":
                    _emit_nf4_1row_1limb_cols_k8(lines, "rax", "rcx", "ymm9", "ymm8", "ymm10", "ymm12")
                else:
                    _emit_nf4_1row_2limb_cols_k8(lines, "rax", "r12 + rcx", "r13 + rcx", "ymm9", "ymm8", "ymm10", "ymm12", "ymm15")
            else:
                if mode == "1l":
                    _emit_nf3_1row_1limb_cols_k8(lines, L, "rax", "rcx", "ymm8", "ymm9", "ymm10")
                else:
                    _emit_nf3_1row_2limb_cols_k8(lines, L, "rax", "r12 + rcx", "r13 + rcx", "ymm8", "ymm9", "ymm10")
            _emit_hsum_8x_i32_to_ymm0(lines, "ymm8", "ymm9")
            if fmt == "nf3":
                lines.append("    vpslld      ymm0, ymm0, 1")
            lines.extend([
                "    vpsubd      ymm0, ymm0, YMMWORD PTR [rbp + rdi]",
                "    vcvtdq2ps   ymm0, ymm0",
                "    movzx       edx, BYTE PTR [r11 + r9]",
                "    vxorps      xmm8, xmm8, xmm8",
                "    vcvtsi2ss   xmm8, xmm8, edx",
                "    vbroadcastss ymm8, xmm8",
                "    vmulps      ymm8, ymm8, YMMWORD PTR [r14 + rdi]",
                "    mov         rdx, r9",
                "    shl         rdx, 5",
                f"    vmovups     ymm9, YMMWORD PTR [rsp + {acc_off} + rdx]",
                "    vfmadd231ps ymm9, ymm0, ymm8",
                f"    vmovups     YMMWORD PTR [rsp + {acc_off} + rdx], ymm9",
                f"    add         rax, {row_pay_step}",
                "    inc         r9",
                "    cmp         r9, 4",
                f"    jb          {L}_{tag}_rloop",
            ])

    # Fast 1-limb path
    lines.extend([".p2align 4", f"{L}_fast_row:"])
    if use_stack_acc:
        lines.extend([
            "    xor         r9, r9",
            ".p2align 4",
            f"{L}_fast_rloop:",
            "    vxorps      ymm15, ymm15, ymm15",
            "    lea         r11, [r8 + 8]",
            f"    imul        rax, r9, {row_pay_step}",
            "    lea         rax, [r11 + rax + 4]",
            "    mov         rcx, r12",
            "    xor         rsi, rsi",
            "    xor         rdi, rdi",
            ".p2align 4",
            f"{L}_fast_blk:",
        ])
        if fmt == "nf4":
            _emit_nf4_1row_1limb_cols_k8(lines, "rax", "rcx", "ymm9", "ymm8", "ymm10", "ymm12")
        else:
            _emit_nf3_1row_1limb_cols_k8(lines, L, "rax", "rcx", "ymm8", "ymm9", "ymm10")
        _emit_hsum_8x_i32_to_ymm0(lines, "ymm8", "ymm9")
        if fmt == "nf3":
            lines.append("    vpslld      ymm0, ymm0, 1")
        lines.extend([
            "    vpsubd      ymm0, ymm0, YMMWORD PTR [rbp + rdi]",
            "    vcvtdq2ps   ymm0, ymm0",
            "    movzx       edx, BYTE PTR [r11 + r9]",
            "    vxorps      xmm8, xmm8, xmm8",
            "    vcvtsi2ss   xmm8, xmm8, edx",
            "    vbroadcastss ymm8, xmm8",
            "    vmulps      ymm8, ymm8, YMMWORD PTR [r14 + rdi]",
            "    vfmadd231ps ymm15, ymm0, ymm8",
            f"    add         r11, {blk_bytes}",
            f"    add         rax, {blk_bytes}",
            f"    add         rcx, {1 << x_blk_shift}",
            "    add         rdi, 32",
            "    inc         rsi",
            "    cmp         rsi, r15",
            f"    jb          {L}_fast_blk",
            "    mov         rdx, r9",
            "    shl         rdx, 5",
            f"    vmovups     YMMWORD PTR [rsp + {acc_off} + rdx], ymm15",
            "    inc         r9",
            "    cmp         r9, 4",
            f"    jb          {L}_fast_rloop",
        ])
        _emit_4row_transpose_scale_store_k8(
            lines, L, "fast", None, acc_off, bias_ptr_off, ld_y_off, k_cur_off, y_cur_off
        )
    else:
        for ar in reg_accs:
            lines.append(f"    vxorps      ymm{ar}, ymm{ar}, ymm{ar}")
        lines.extend([
            "    lea         r11, [r8 + 8]",
            "    mov         rcx, r12",
            "    xor         rsi, rsi",
            ".p2align 4",
            f"{L}_fast_blk:",
        ])
        _emit_blk_body("1l", "fast")
        lines.extend([
            f"    add         r11, {blk_bytes}",
            f"    add         rcx, {1 << x_blk_shift}",
            "    inc         rsi",
            "    cmp         rsi, r15",
            f"    jb          {L}_fast_blk",
        ])
        _emit_4row_transpose_scale_store_k8(
            lines, L, "fast", reg_accs, acc_off, bias_ptr_off, ld_y_off, k_cur_off, y_cur_off
        )
    lines.extend([
        "    add         r8, r10",
        "    dec         ebx",
        f"    jnz         {L}_fast_row",
        f"    jmp         {L}_check_sinks",
        "",
    ])

    # General 1-limb + 2-limb path
    lines.extend([".p2align 4", f"{L}_gen_row:"])
    if use_stack_acc:
        lines.extend([
            "    vxorps      ymm0, ymm0, ymm0",
            f"    vmovups     YMMWORD PTR [rsp + {acc_off + 0}], ymm0",
            f"    vmovups     YMMWORD PTR [rsp + {acc_off + 32}], ymm0",
            f"    vmovups     YMMWORD PTR [rsp + {acc_off + 64}], ymm0",
            f"    vmovups     YMMWORD PTR [rsp + {acc_off + 96}], ymm0",
        ])
    else:
        for ar in reg_accs:
            lines.append(f"    vxorps      ymm{ar}, ymm{ar}, ymm{ar}")

    lines.extend([
        f"    mov         rax, QWORD PTR [rsp + {args_off}]",
        "    mov         r15, QWORD PTR [rax + 32]",
        "    mov         r10d, DWORD PTR [rax + 72]",
        "    test        r10d, r10d",
        f"    jz          {L}_do_2l",
        ".p2align 4",
        f"{L}_loop_1l:",
        "    movzx       rsi, WORD PTR [r15]",
        "    add         r15, 2",
        "    mov         rcx, rsi",
        f"    shl         rcx, {x_blk_shift}",
        "    add         rcx, r12",
        f"    imul        rax, rsi, {blk_bytes}",
        "    lea         r11, [r8 + rax + 8]",
    ])
    _emit_blk_body("1l", "g1l")
    lines.extend([
        "    dec         r10d",
        f"    jnz         {L}_loop_1l",
        "",
        f"{L}_do_2l:",
        f"    mov         rax, QWORD PTR [rsp + {args_off}]",
        "    mov         r15, QWORD PTR [rax + 40]",
        "    mov         r10d, DWORD PTR [rax + 76]",
        "    test        r10d, r10d",
        f"    jz          {L}_gen_store",
        f"    mov         r13, QWORD PTR [rsp + {xlo_off}]",
        ".p2align 4",
        f"{L}_loop_2l:",
        "    movzx       rsi, WORD PTR [r15]",
        "    add         r15, 2",
        "    mov         rcx, rsi",
        f"    shl         rcx, {x_blk_shift}",
        f"    imul        rax, rsi, {blk_bytes}",
        "    lea         r11, [r8 + rax + 8]",
    ])
    _emit_blk_body("2l", "g2l")
    lines.extend([
        "    dec         r10d",
        f"    jnz         {L}_loop_2l",
        "",
        f"{L}_gen_store:",
    ])
    _emit_4row_transpose_scale_store_k8(
        lines, L, "gen", None if use_stack_acc else reg_accs, acc_off, bias_ptr_off, ld_y_off, k_cur_off, y_cur_off
    )
    lines.extend([
        f"    add         r8, QWORD PTR [rsp + {stride_off}]",
        "    dec         ebx",
        f"    jnz         {L}_gen_row",
        "",
    ])

    _emit_gemm_4row_sink_postloop(lines, L, args_off, y_base_off, rg_off, nrg_off, bias_base_off)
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
        _emit_nf3_gemm_rdata(lines, L)
    emit_file_footer(lines, abi)
    return "\n".join(lines)


def gen_nr_gemm_nf4_u8rel_4row_k8_asm(abi: str = "win64") -> str:
    return _gen_gemm_4row_k8_asm("nf4", abi=abi)


def gen_nr_gemm_int8_u8rel_4row_k8_asm(abi: str = "win64") -> str:
    return _gen_gemm_4row_k8_asm("int8", abi=abi)


def gen_nr_gemm_nf3_u8rel_4row_k8_asm(abi: str = "win64") -> str:
    return _gen_gemm_4row_k8_asm("nf3", abi=abi)


# ==============================================================================
# Kernel 4: 1-Row NF4 GEMM K=8 (contiguous & sparse active_rows)
# ==============================================================================
def gen_nr_gemm_nf4_u8rel_1row_k8_asm(abi: str = "win64") -> str:
    symbol = "nr_gemm_nf4_u8rel_1row_k8"
    L = f".L_{symbol}"
    x_blk_shift = 10
    sc_blk_shift = 5

    lines: list[str] = []
    layout = emit_prologue(lines, symbol, abi=abi, save_gprs=STD_GPRS, save_xmms=STD_XMMS, local_bytes=88, n_args=1)
    b = layout.local_base
    # [b + 0..31]: 32 B store scratch
    # [b + 32]: args, [b + 40]: row_stride, [b + 48]: pay_off, [b + 56]: n_blks
    # [b + 64]: ld_y_bytes, [b + 72]: k_cur (u32), [b + 80]: x_lo
    o_st = b + 0
    o_args = b + 32
    o_rstr = b + 40
    o_poff = b + 48
    o_nblks = b + 56
    o_ldy = b + 64
    o_kcur = b + 72
    o_xlo = b + 80

    lines.extend([
        f"    mov         QWORD PTR [rsp + {o_args}], rcx",
        "    mov         eax, DWORD PTR [rcx + 92]",
        f"    mov         DWORD PTR [rsp + {o_kcur}], eax",
        "    test        eax, eax",
        f"    jz          {L}_epilogue",
        "    mov         ebx, DWORD PTR [rcx + 68]",
        "    test        ebx, ebx",
        f"    jz          {L}_epilogue",
        "    mov         r15d, DWORD PTR [rcx + 88]",
        "    test        r15d, r15d",
        f"    jz          {L}_epilogue",
        f"    mov         QWORD PTR [rsp + {o_nblks}], r15",
        "    lea         rax, [r15 + 2]",
        f"    mov         QWORD PTR [rsp + {o_poff}], rax",
        "    imul        rax, r15, 65",
        "    add         rax, 2",
        f"    mov         QWORD PTR [rsp + {o_rstr}], rax",
        "    mov         rax, QWORD PTR [rcx + 96]",
        f"    mov         QWORD PTR [rsp + {o_ldy}], rax",
        "    mov         r12, QWORD PTR [rcx + 0]",
        "    mov         r13, QWORD PTR [rcx + 8]",
        f"    mov         QWORD PTR [rsp + {o_xlo}], r13",
        "    mov         r14, QWORD PTR [rcx + 16]",
        "    mov         rbp, QWORD PTR [rcx + 24]",
        "    mov         rdi, QWORD PTR [rcx + 48]",
        "    mov         rdx, QWORD PTR [rcx + 56]",
        "    mov         r8, QWORD PTR [rcx + 80]",
        "    test        rdi, rdi",
        f"    jnz         {L}_ptr_ready",
        "    mov         eax, DWORD PTR [rcx + 64]",
        f"    imul        rax, QWORD PTR [rsp + {o_rstr}]",
        "    add         r8, rax",
        f"{L}_ptr_ready:",
        f"    vmovdqa     ymm14, YMMWORD PTR [rip + {L}_nf4_u8_lut]",
        f"    vpbroadcastd ymm13, DWORD PTR [rip + {L}_mask0f]",
        f"    vpbroadcastd ymm11, DWORD PTR [rip + {L}_ones_i16]",
        "    cmp         DWORD PTR [rcx + 72], r15d",
        f"    jne         {L}_gen_row",
        "    cmp         DWORD PTR [rcx + 76], 0",
        f"    jne         {L}_gen_row",
        "",
    ])

    def _emit_1row_store(tag: str) -> None:
        lines.extend([
            "    movzx       eax, WORD PTR [r11]",
            "    shl         eax, 16",
            "    vmovd       xmm8, eax",
            "    vbroadcastss ymm8, xmm8",
            "    vmulps      ymm15, ymm15, ymm8",
            f"    vmovups     YMMWORD PTR [rsp + {o_st}], ymm15",
            "    mov         r9, rdx",
            f"    mov         r10, QWORD PTR [rsp + {o_ldy}]",
            f"    mov         ecx, DWORD PTR [rsp + {o_kcur}]",
            "    xor         rax, rax",
            ".p2align 4",
            f"{L}_{tag}_st:",
            f"    mov         esi, DWORD PTR [rsp + {o_st} + rax*4]",
            "    mov         DWORD PTR [r9], esi",
            "    add         r9, r10",
            "    inc         rax",
            "    cmp         eax, ecx",
            f"    jb          {L}_{tag}_st",
            "    add         rdx, 4",
        ])

    lines.extend([
        ".p2align 4",
        f"{L}_fast_row:",
        "    test        rdi, rdi",
        f"    jz          {L}_fast_contig",
        "    mov         eax, DWORD PTR [rdi]",
        "    add         rdi, 4",
        f"    imul        rax, QWORD PTR [rsp + {o_rstr}]",
        "    lea         r11, [r8 + rax]",
        f"    jmp         {L}_fast_body",
        f"{L}_fast_contig:",
        "    mov         r11, r8",
        f"    add         r8, QWORD PTR [rsp + {o_rstr}]",
        f"{L}_fast_body:",
        "    vxorps      ymm15, ymm15, ymm15",
        f"    mov         r9, QWORD PTR [rsp + {o_poff}]",
        "    add         r9, r11",
        "    mov         rcx, r12",
        "    xor         rsi, rsi",
        f"    mov         r10, QWORD PTR [rsp + {o_nblks}]",
        "    test        rdi, rdi",
        f"    jnz         {L}_fast_blk",
        "    prefetchnta BYTE PTR [r8 + 0]",
        "    prefetchnta BYTE PTR [r8 + 64]",
        "    prefetchnta BYTE PTR [r8 + 128]",
        ".p2align 4",
        f"{L}_fast_blk:",
    ])
    _emit_nf4_1row_1limb_cols_k8(lines, "r9", "rcx", "ymm9", "ymm8", "ymm10", "ymm12")
    _emit_hsum_8x_i32_to_ymm0(lines, "ymm8", "ymm9")
    lines.extend([
        "    mov         rax, rsi",
        f"    shl         rax, {sc_blk_shift}",
        "    vpsubd      ymm0, ymm0, YMMWORD PTR [rbp + rax]",
        "    vcvtdq2ps   ymm0, ymm0",
        "    movzx       r15d, BYTE PTR [r11 + rsi + 2]",
        "    vxorps      xmm8, xmm8, xmm8",
        "    vcvtsi2ss   xmm8, xmm8, r15d",
        "    vbroadcastss ymm8, xmm8",
        "    vmulps      ymm8, ymm8, YMMWORD PTR [r14 + rax]",
        "    vfmadd231ps ymm15, ymm0, ymm8",
        "    add         r9, 64",
        f"    add         rcx, {1 << x_blk_shift}",
        "    inc         rsi",
        "    cmp         rsi, r10",
        f"    jb          {L}_fast_blk",
    ])
    _emit_1row_store("fast")
    lines.extend([
        "    dec         ebx",
        f"    jnz         {L}_fast_row",
        f"    jmp         {L}_epilogue",
        "",
        ".p2align 4",
        f"{L}_gen_row:",
        "    test        rdi, rdi",
        f"    jz          {L}_gen_contig",
        "    mov         eax, DWORD PTR [rdi]",
        "    add         rdi, 4",
        f"    imul        rax, QWORD PTR [rsp + {o_rstr}]",
        "    lea         r11, [r8 + rax]",
        f"    jmp         {L}_gen_body",
        f"{L}_gen_contig:",
        "    mov         r11, r8",
        f"    add         r8, QWORD PTR [rsp + {o_rstr}]",
        f"{L}_gen_body:",
        "    vxorps      ymm15, ymm15, ymm15",
        f"    mov         rax, QWORD PTR [rsp + {o_args}]",
        "    mov         r15, QWORD PTR [rax + 32]",
        "    mov         r10d, DWORD PTR [rax + 72]",
        "    test        r10d, r10d",
        f"    jz          {L}_gen_do_2l",
        ".p2align 4",
        f"{L}_gen_loop_1l:",
        "    movzx       rsi, WORD PTR [r15]",
        "    add         r15, 2",
        "    mov         rcx, rsi",
        f"    shl         rcx, {x_blk_shift}",
        "    add         rcx, r12",
        "    mov         r9, rsi",
        "    shl         r9, 6",
        f"    add         r9, QWORD PTR [rsp + {o_poff}]",
        "    add         r9, r11",
    ])
    _emit_nf4_1row_1limb_cols_k8(lines, "r9", "rcx", "ymm9", "ymm8", "ymm10", "ymm12")
    _emit_hsum_8x_i32_to_ymm0(lines, "ymm8", "ymm9")
    lines.extend([
        "    mov         rax, rsi",
        f"    shl         rax, {sc_blk_shift}",
        "    vpsubd      ymm0, ymm0, YMMWORD PTR [rbp + rax]",
        "    vcvtdq2ps   ymm0, ymm0",
        "    movzx       r9d, BYTE PTR [r11 + rsi + 2]",
        "    vxorps      xmm8, xmm8, xmm8",
        "    vcvtsi2ss   xmm8, xmm8, r9d",
        "    vbroadcastss ymm8, xmm8",
        "    vmulps      ymm8, ymm8, YMMWORD PTR [r14 + rax]",
        "    vfmadd231ps ymm15, ymm0, ymm8",
        "    dec         r10d",
        f"    jnz         {L}_gen_loop_1l",
        "",
        f"{L}_gen_do_2l:",
        f"    mov         rax, QWORD PTR [rsp + {o_args}]",
        "    mov         r15, QWORD PTR [rax + 40]",
        "    mov         r10d, DWORD PTR [rax + 76]",
        "    test        r10d, r10d",
        f"    jz          {L}_gen_store",
        f"    mov         r13, QWORD PTR [rsp + {o_xlo}]",
        ".p2align 4",
        f"{L}_gen_loop_2l:",
        "    movzx       rsi, WORD PTR [r15]",
        "    add         r15, 2",
        "    mov         rcx, rsi",
        f"    shl         rcx, {x_blk_shift}",
        "    mov         r9, rsi",
        "    shl         r9, 6",
        f"    add         r9, QWORD PTR [rsp + {o_poff}]",
        "    add         r9, r11",
    ])
    c_stride = 32 * 8
    for half, w_off, x_base_off in ((0, 0, 0), (1, 32, 2 * c_stride)):
        lines.extend([
            f"    vmovdqu     ymm8, YMMWORD PTR [r9 + {w_off}]",
            "    vpand       ymm9, ymm8, ymm13",
            "    vpsrlw      ymm8, ymm8, 4",
            "    vpand       ymm8, ymm8, ymm13",
            "    vpshufb     ymm9, ymm14, ymm9",
            "    vpshufb     ymm8, ymm14, ymm8",
        ])
        for k in range(8):
            o0 = x_base_off + k * 32
            o1 = x_base_off + c_stride + k * 32
            lines.extend([
                f"    vpmaddubsw  ymm10, ymm9, YMMWORD PTR [r12 + rcx + {o0}]",
                f"    vpmaddubsw  ymm12, ymm8, YMMWORD PTR [r12 + rcx + {o1}]",
                "    vpaddw      ymm10, ymm10, ymm12",
                "    vpmaddwd    ymm10, ymm10, ymm11",
                "    vpslld      ymm10, ymm10, 6",
            ])
            if half == 0:
                lines.append(f"    vmovdqa     ymm{k}, ymm10")
            else:
                lines.append(f"    vpaddd      ymm{k}, ymm{k}, ymm10")
            lines.extend([
                f"    vpmaddubsw  ymm10, ymm9, YMMWORD PTR [r13 + rcx + {o0}]",
                f"    vpmaddubsw  ymm12, ymm8, YMMWORD PTR [r13 + rcx + {o1}]",
                "    vpaddw      ymm10, ymm10, ymm12",
                "    vpmaddwd    ymm10, ymm10, ymm11",
                f"    vpaddd      ymm{k}, ymm{k}, ymm10",
            ])
    _emit_hsum_8x_i32_to_ymm0(lines, "ymm8", "ymm9")
    lines.extend([
        "    mov         rax, rsi",
        f"    shl         rax, {sc_blk_shift}",
        "    vpsubd      ymm0, ymm0, YMMWORD PTR [rbp + rax]",
        "    vcvtdq2ps   ymm0, ymm0",
        "    movzx       r9d, BYTE PTR [r11 + rsi + 2]",
        "    vxorps      xmm8, xmm8, xmm8",
        "    vcvtsi2ss   xmm8, xmm8, r9d",
        "    vbroadcastss ymm8, xmm8",
        "    vmulps      ymm8, ymm8, YMMWORD PTR [r14 + rax]",
        "    vfmadd231ps ymm15, ymm0, ymm8",
        "    dec         r10d",
        f"    jnz         {L}_gen_loop_2l",
        "",
        f"{L}_gen_store:",
    ])
    _emit_1row_store("gen")
    lines.extend([
        "    dec         ebx",
        f"    jnz         {L}_gen_row",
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
    ])
    emit_file_footer(lines, abi)
    return "\n".join(lines)


# ==============================================================================
# Kernel 5: W_down Column-Major Design A NF4 GEMM K=4 (MR=16, Kc=16)
# ==============================================================================
def _emit_wdown_k4_subtile_body(lines: list[str], nib: str, unpck: str) -> None:
    lines.append("    vmovdqu     ymm8, YMMWORD PTR [rax + r15]")
    if nib == "lo":
        lines.append("    vpand       ymm8, ymm8, ymm11")
    else:
        lines.extend([
            "    vpsrlw      ymm8, ymm8, 4",
            "    vpand       ymm8, ymm8, ymm11",
        ])
    lines.extend([
        "    vpshufb     ymm9,  ymm14, ymm8",
        "    vpshufb     ymm8,  ymm13, ymm8",
        f"    vpunpck{unpck}  ymm9,  ymm9,  ymm8",
        "    vpslld      ymm10, ymm9,  16",
        "    vpand       ymm9,  ymm9,  ymm12",
        "    vbroadcastss ymm15, DWORD PTR [rsi + 0]",
        "    vbroadcastss ymm8,  DWORD PTR [rsi + 4]",
        "    vfmadd231ps ymm0, ymm10, ymm15",
        "    vfmadd231ps ymm4, ymm9,  ymm15",
        "    vbroadcastss ymm15, DWORD PTR [rsi + 8]",
        "    vfmadd231ps ymm1, ymm10, ymm8",
        "    vfmadd231ps ymm5, ymm9,  ymm8",
        "    vbroadcastss ymm8,  DWORD PTR [rsi + 12]",
        "    vfmadd231ps ymm2, ymm10, ymm15",
        "    vfmadd231ps ymm6, ymm9,  ymm15",
        "    vfmadd231ps ymm3, ymm10, ymm8",
        "    vfmadd231ps ymm7, ymm9,  ymm8",
    ])


def gen_nr_gemm_wdown_col_nf4_u8rel_k4_asm(abi: str = "win64") -> str:
    symbol = "nr_gemm_wdown_col_nf4_u8rel_k4"
    L = f".L_{symbol}"
    kc = 16
    a_shift = 4
    seff_stride = 16
    row_step_bytes = 64

    lines: list[str] = []
    layout = emit_prologue(lines, symbol, abi=abi, save_gprs=STD_GPRS, save_xmms=STD_XMMS, local_bytes=328, n_args=1)
    b = layout.local_base
    seff_off = b + 0
    loc_off = b + 256
    o_args = loc_off + 0
    o_y = loc_off + 8
    o_a = loc_off + 16
    o_cstr = loc_off + 24
    o_pay = loc_off + 32
    o_chk = loc_off + 40
    o_nblks = loc_off + 48
    o_kccur = loc_off + 52
    o_initz = loc_off + 56
    o_rem = loc_off + 60
    o_nxt = loc_off + 64

    lines.extend([
        f"    mov         QWORD PTR [rsp + {o_args}], rcx",
        "    mov         eax, DWORD PTR [rcx + 72]",
        "    test        eax, eax",
        f"    jz          {L}_epilogue",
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
        "    mov         r11d, DWORD PTR [rcx + 72]",
        "    mov         r12, QWORD PTR [rcx + 80]",
        ".p2align 4",
        f"{L}_zero_kloop:",
        "    mov         rdi, r9",
        "    mov         eax, r10d",
        "    shl         eax, 2",
        ".p2align 4",
        f"{L}_zero_y:",
        "    vmovups     YMMWORD PTR [rdi + 0],  ymm0",
        "    vmovups     YMMWORD PTR [rdi + 32], ymm0",
        "    vmovups     YMMWORD PTR [rdi + 64], ymm0",
        "    vmovups     YMMWORD PTR [rdi + 96], ymm0",
        "    add         rdi, 128",
        "    dec         eax",
        f"    jnz         {L}_zero_y",
        "    add         r9, r12",
        "    dec         r11d",
        f"    jnz         {L}_zero_kloop",
        f"    jmp         {L}_sinks",
        "",
        f"{L}_has_active:",
        "    xor         eax, eax",
        "    test        edx, edx",
        "    sete        al",
        f"    mov         DWORD PTR [rsp + {o_initz}], eax",
        "    mov         r8, r10",
        "    shl         r8, 6",
        f"    mov         QWORD PTR [rsp + {o_pay}], r8",
        "    lea         r12, [r8 + r10 + 2]",
        f"    mov         QWORD PTR [rsp + {o_cstr}], r12",
        "    mov         rbp, QWORD PTR [rcx + 8]",
        "    test        rbp, rbp",
        f"    jnz         {L}_have_act_ptr",
        "    mov         ebp, DWORD PTR [rcx + 68]",
        f"{L}_have_act_ptr:",
        "    mov         r13, QWORD PTR [rcx + 24]",
        f"    vmovdqa     ymm14, YMMWORD PTR [rip + {L}_nf4_bf16_lo]",
        f"    vmovdqa     ymm13, YMMWORD PTR [rip + {L}_nf4_bf16_hi]",
        f"    vpbroadcastd ymm12, DWORD PTR [rip + {L}_mask_hi16]",
        f"    vpbroadcastd ymm11, DWORD PTR [rip + {L}_mask0f_s]",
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
        f"    mov         r8, QWORD PTR [rsp + {o_pay}]",
        f"    mov         r9, QWORD PTR [rsp + {o_args}]",
        "    mov         r10, QWORD PTR [r9 + 8]",
        "    xor         r11d, r11d",
        ".p2align 4",
        f"{L}_prep_col:",
        "    test        r10, r10",
        f"    jz          {L}_prep_contig",
        "    mov         eax, DWORD PTR [rbp]",
        "    add         rbp, 4",
        f"    jmp         {L}_prep_got_col",
        f"{L}_prep_contig:",
        "    mov         rax, rbp",
        "    inc         rbp",
        f"{L}_prep_got_col:",
        "    imul        rax, r12",
        "    add         rax, r13",
        "    prefetchnta BYTE PTR [rax + 0]",
        "    prefetchnta BYTE PTR [rax + r8]",
        "    inc         r11d",
        "    cmp         r11d, ecx",
        f"    jb          {L}_prep_col",
        f"    mov         QWORD PTR [rsp + {o_nxt}], rbp",
        "",
        f"    mov         rdi, QWORD PTR [rsp + {o_y}]",
        "    xor         r15, r15",
        "    lea         r14, [r8 + 2]",
        f"    mov         r9d, DWORD PTR [rsp + {o_nblks}]",
        f"    mov         rax, QWORD PTR [rsp + {o_args}]",
        "    mov         r10, QWORD PTR [rax + 80]",
        ".p2align 4",
        f"{L}_blk_loop:",
        f"    mov         r8d, DWORD PTR [rsp + {o_kccur}]",
        f"    mov         rax, QWORD PTR [rsp + {o_args}]",
        "    mov         rdx, QWORD PTR [rax + 8]",
        f"    mov         rsi, QWORD PTR [rsp + {o_chk}]",
        f"    mov         rbp, QWORD PTR [rsp + {o_a}]",
        f"    lea         rbx, [rsp + {seff_off}]",
        "    xor         rcx, rcx",
        ".p2align 4",
        f"{L}_precomp_sc:",
        "    test        rdx, rdx",
        f"    jz          {L}_psc_contig",
        "    mov         eax, DWORD PTR [rsi + rcx*4]",
        "    mov         r11, rax",
        f"    shl         r11, {a_shift}",
        "    add         r11, rbp",
        "    imul        rax, r12",
        "    add         rax, r13",
        f"    jmp         {L}_psc_got_a",
        f"{L}_psc_contig:",
        "    lea         rax, [rsi + rcx]",
        "    mov         r11, rax",
        f"    shl         r11, {a_shift}",
        "    add         r11, rbp",
        "    imul        rax, r12",
        "    add         rax, r13",
        f"{L}_psc_got_a:",
        "    vmovups     xmm0, XMMWORD PTR [r11]",
        f"    mov         r11, QWORD PTR [rsp + {o_pay}]",
        "    movzx       r11d, WORD PTR [rax + r11]",
        "    shl         r11d, 16",
        "    vmovd       xmm1, r11d",
        "    vbroadcastss xmm1, xmm1",
        "    vmulps      xmm0, xmm0, xmm1",
        "    movzx       r11d, BYTE PTR [rax + r14]",
        "    vxorps      xmm1, xmm1, xmm1",
        "    vcvtsi2ss   xmm1, xmm1, r11d",
        "    vbroadcastss xmm1, xmm1",
        "    vmulps      xmm0, xmm0, xmm1",
        "    vmovups     XMMWORD PTR [rbx], xmm0",
        "    cmp         r9d, 2",
        f"    jbe         {L}_precomp_nopf",
        "    prefetchnta BYTE PTR [rax + r15 + 128]",
        f"{L}_precomp_nopf:",
        f"    add         rbx, {seff_stride}",
        "    inc         rcx",
        "    cmp         rcx, r8",
        f"    jb          {L}_precomp_sc",
        "",
        "    mov         ebx, 2",
        ".p2align 4",
        f"{L}_half_loop:",
    ])

    def _emit_wd_ld(tag: str) -> None:
        lines.extend([
            f"    cmp         DWORD PTR [rsp + {o_initz}], 0",
            f"    jne         {L}_ld_{tag}_zero",
            f"    mov         rax, QWORD PTR [rsp + {o_args}]",
            "    mov         ecx, DWORD PTR [rax + 72]",
            "    mov         rsi, rdi",
            "    cmp         ecx, 4",
            f"    jne         {L}_ld_{tag}_tail",
            "    vmovups     ymm0, YMMWORD PTR [rsi + 0]",
            "    vmovups     ymm4, YMMWORD PTR [rsi + 32]",
            "    add         rsi, r10",
            "    vmovups     ymm1, YMMWORD PTR [rsi + 0]",
            "    vmovups     ymm5, YMMWORD PTR [rsi + 32]",
            "    add         rsi, r10",
            "    vmovups     ymm2, YMMWORD PTR [rsi + 0]",
            "    vmovups     ymm6, YMMWORD PTR [rsi + 32]",
            "    add         rsi, r10",
            "    vmovups     ymm3, YMMWORD PTR [rsi + 0]",
            "    vmovups     ymm7, YMMWORD PTR [rsi + 32]",
            f"    jmp         {L}_ld_{tag}_ready",
            f"{L}_ld_{tag}_tail:",
        ])
        for k in range(4):
            if k > 0:
                lines.extend([f"    cmp         ecx, {k}", f"    jbe         {L}_ld_{tag}_ready", "    add         rsi, r10"])
            lines.extend([
                f"    vmovups     ymm{k},     YMMWORD PTR [rsi + 0]",
                f"    vmovups     ymm{4 + k}, YMMWORD PTR [rsi + 32]",
            ])
        lines.extend([f"    jmp         {L}_ld_{tag}_ready", f"{L}_ld_{tag}_zero:"])
        for r in range(8):
            lines.append(f"    vxorps      ymm{r}, ymm{r}, ymm{r}")
        lines.append(f"{L}_ld_{tag}_ready:")

    def _emit_wd_st(tag: str) -> None:
        lines.extend([
            f"    mov         rax, QWORD PTR [rsp + {o_args}]",
            "    mov         ecx, DWORD PTR [rax + 72]",
            "    mov         rsi, rdi",
            "    cmp         ecx, 4",
            f"    jne         {L}_st_{tag}_tail",
            "    vmovups     YMMWORD PTR [rsi + 0],  ymm0",
            "    vmovups     YMMWORD PTR [rsi + 32], ymm4",
            "    add         rsi, r10",
            "    vmovups     YMMWORD PTR [rsi + 0],  ymm1",
            "    vmovups     YMMWORD PTR [rsi + 32], ymm5",
            "    add         rsi, r10",
            "    vmovups     YMMWORD PTR [rsi + 0],  ymm2",
            "    vmovups     YMMWORD PTR [rsi + 32], ymm6",
            "    add         rsi, r10",
            "    vmovups     YMMWORD PTR [rsi + 0],  ymm3",
            "    vmovups     YMMWORD PTR [rsi + 32], ymm7",
            f"    jmp         {L}_st_{tag}_done",
            f"{L}_st_{tag}_tail:",
        ])
        for k in range(4):
            if k > 0:
                lines.extend([f"    cmp         ecx, {k}", f"    jbe         {L}_st_{tag}_done", "    add         rsi, r10"])
            lines.extend([
                f"    vmovups     YMMWORD PTR [rsi + 0],  ymm{k}",
                f"    vmovups     YMMWORD PTR [rsi + 32], ymm{4 + k}",
            ])
        lines.append(f"{L}_st_{tag}_done:")

    for tag, nib, unpck in (("s0", "lo", "lbw"), ("s1", "lo", "hbw"), ("s2", "hi", "lbw"), ("s3", "hi", "hbw")):
        _emit_wd_ld(tag)
        lines.extend([
            f"    mov         r8d, DWORD PTR [rsp + {o_kccur}]",
            f"    lea         rsi, [rsp + {seff_off}]",
            f"    mov         rax, QWORD PTR [rsp + {o_args}]",
            "    mov         rdx, QWORD PTR [rax + 8]",
            "    test        rdx, rdx",
            f"    jnz         {L}_{tag}_sp_init",
            f"    mov         rax, QWORD PTR [rsp + {o_chk}]",
            "    imul        rax, r12",
            "    add         rax, r13",
            ".p2align 4",
            f"{L}_{tag}_kloop:",
        ])
        _emit_wdown_k4_subtile_body(lines, nib, unpck)
        lines.extend([
            "    add         rax, r12",
            f"    add         rsi, {seff_stride}",
            "    dec         r8d",
            f"    jnz         {L}_{tag}_kloop",
            f"    jmp         {L}_{tag}_done",
            f"{L}_{tag}_sp_init:",
            f"    mov         rbp, QWORD PTR [rsp + {o_chk}]",
            ".p2align 4",
            f"{L}_{tag}_sploop:",
            "    mov         eax, DWORD PTR [rbp]",
            "    add         rbp, 4",
            "    imul        rax, r12",
            "    add         rax, r13",
        ])
        _emit_wdown_k4_subtile_body(lines, nib, unpck)
        lines.extend([
            f"    add         rsi, {seff_stride}",
            "    dec         r8d",
            f"    jnz         {L}_{tag}_sploop",
            f"{L}_{tag}_done:",
        ])
        _emit_wd_st(tag)
        lines.append(f"    add         rdi, {row_step_bytes}")

    lines.extend([
        "    add         r15, 32",
        "    dec         ebx",
        f"    jnz         {L}_half_loop",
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
        f"{L}_sinks:",
        f"    mov         r9, QWORD PTR [rsp + {o_args}]",
        "    mov         ebx, DWORD PTR [r9 + 56]",
        "    test        ebx, ebx",
        f"    jz          {L}_epilogue",
        "    mov         r11, QWORD PTR [r9 + 40]",
        "    test        r11, r11",
        f"    jz          {L}_epilogue",
        "    mov         r8d, DWORD PTR [r9 + 48]",
        "    mov         r12d, DWORD PTR [r9 + 52]",
        "    mov         r13, QWORD PTR [r9 + 88]",
        "    mov         eax, DWORD PTR [r9 + 72]",
        "    test        r8d, r8d",
        f"    jnz         {L}_sink_has_active",
        "    test        r12d, r12d",
        f"    jnz         {L}_epilogue",
        "    vxorps      xmm0, xmm0, xmm0",
        "    mov         rdi, r11",
        ".p2align 4",
        f"{L}_sink_zero_k:",
        "    mov         rsi, rdi",
        "    mov         ecx, ebx",
        ".p2align 4",
        f"{L}_sink_zero_s:",
        "    vmovss      DWORD PTR [rsi], xmm0",
        "    add         rsi, 4",
        "    dec         ecx",
        f"    jnz         {L}_sink_zero_s",
        "    add         rdi, r13",
        "    dec         eax",
        f"    jnz         {L}_sink_zero_k",
        f"    jmp         {L}_epilogue",
        "",
        f"{L}_sink_has_active:",
        "    mov         r14, QWORD PTR [r9 + 32]",
        "    test        r14, r14",
        f"    jz          {L}_epilogue",
        "    mov         r10, QWORD PTR [r9 + 0]",
        "    mov         rbp, QWORD PTR [r9 + 8]",
        "    mov         r15d, DWORD PTR [r9 + 60]",
        "    shl         r15, 1",
        ".p2align 4",
        f"{L}_sink_row_loop:",
        "    vxorps      ymm2, ymm2, ymm2",
        "    mov         rsi, rbp",
        "    test        rbp, rbp",
        f"    jnz         {L}_sink_col_start",
        "    mov         esi, DWORD PTR [r9 + 68]",
        f"{L}_sink_col_start:",
        "    mov         ecx, r8d",
        ".p2align 4",
        f"{L}_sink_col_loop:",
        "    test        rbp, rbp",
        f"    jz          {L}_sink_col_contig",
        "    mov         eax, DWORD PTR [rsi]",
        "    add         rsi, 4",
        f"    jmp         {L}_sink_col_got",
        f"{L}_sink_col_contig:",
        "    mov         rax, rsi",
        "    inc         rsi",
        f"{L}_sink_col_got:",
        "    movzx       edx, WORD PTR [r14 + rax*2]",
        "    shl         edx, 16",
        "    vmovd       xmm1, edx",
        "    vbroadcastss xmm1, xmm1",
        f"    shl         rax, {a_shift}",
        "    vfmadd231ps xmm2, xmm1, XMMWORD PTR [r10 + rax]",
        "    dec         ecx",
        f"    jnz         {L}_sink_col_loop",
        f"    vmovups     XMMWORD PTR [rsp + {seff_off}], xmm2",
        "    mov         rdi, r11",
        "    mov         ecx, DWORD PTR [r9 + 72]",
        "    xor         rax, rax",
        ".p2align 4",
        f"{L}_sink_st_k:",
        f"    vmovss      xmm0, DWORD PTR [rsp + {seff_off} + rax*4]",
        "    test        r12d, r12d",
        f"    jz          {L}_sink_st_wr",
        "    vaddss      xmm0, xmm0, DWORD PTR [rdi]",
        f"{L}_sink_st_wr:",
        "    vmovss      DWORD PTR [rdi], xmm0",
        "    add         rdi, r13",
        "    inc         rax",
        "    cmp         eax, ecx",
        f"    jb          {L}_sink_st_k",
        "    add         r11, 4",
        "    add         r14, r15",
        "    dec         ebx",
        f"    jnz         {L}_sink_row_loop",
        "",
        f"{L}_epilogue:",
    ])

    emit_epilogue(lines, layout, symbol, uses_ymm=True)
    emit_rodata_section(lines, abi)
    lines.extend([
        ".balign 32",
        f"{L}_nf4_bf16_lo:",
        f"    .byte {nf4_bf16_lo_asm_bytes()}",
        ".balign 32",
        f"{L}_nf4_bf16_hi:",
        f"    .byte {nf4_bf16_hi_asm_bytes()}",
        ".balign 16",
        f"{L}_mask0f_s:",
        "    .long 0x0f0f0f0f",
        f"{L}_mask_hi16:",
        "    .long 0xffff0000",
    ])
    emit_file_footer(lines, abi)
    return "\n".join(lines)


# ==============================================================================
# Kernel 6: Fused W_gate + W_up NF4 u8_rel 4-Row GEMM K=8 (0 B Duplicate Storage)
# ==============================================================================
def _emit_fused_4row_transpose_scale_store_k8(
    lines: list[str],
    L: str,
    tag: str,
    acc_off: int,
    o_sub: int,
    o_bg_ptr: int,
    o_yg_cur: int,
    o_ldy: int,
    o_kcur: int,
) -> None:
    """Transpose [4 rows][8 tokens] -> [8 tokens][4 rows], scale by [r8 + sub*8], bias, store."""
    lines.extend([
        f"    vmovups     ymm0, YMMWORD PTR [rsp + {acc_off + 0}]",
        f"    vmovups     ymm1, YMMWORD PTR [rsp + {acc_off + 32}]",
        f"    vmovups     ymm2, YMMWORD PTR [rsp + {acc_off + 64}]",
        f"    vmovups     ymm3, YMMWORD PTR [rsp + {acc_off + 96}]",
        "    vunpcklps   ymm4, ymm0, ymm1",
        "    vunpckhps   ymm5, ymm0, ymm1",
        "    vunpcklps   ymm6, ymm2, ymm3",
        "    vunpckhps   ymm7, ymm2, ymm3",
        "    vunpcklpd   ymm0, ymm4, ymm6",
        "    vunpckhpd   ymm1, ymm4, ymm6",
        "    vunpcklpd   ymm2, ymm5, ymm7",
        "    vunpckhpd   ymm3, ymm5, ymm7",
        f"    mov         edx, DWORD PTR [rsp + {o_sub}]",
        "    vpmovzxwd   xmm4, QWORD PTR [r8 + rdx*8]",
        "    vpslld      xmm4, xmm4, 16",
        "    vinsertf128 ymm4, ymm4, xmm4, 1",
        "    vmulps      ymm0, ymm0, ymm4",
        "    vmulps      ymm1, ymm1, ymm4",
        "    vmulps      ymm2, ymm2, ymm4",
        "    vmulps      ymm3, ymm3, ymm4",
        f"    mov         rax, QWORD PTR [rsp + {o_bg_ptr} + rdx*8]",
        "    test        rax, rax",
        f"    jz          {L}_{tag}_nobias",
        "    vbroadcastf128 ymm5, XMMWORD PTR [rax]",
        "    vaddps      ymm0, ymm0, ymm5",
        "    vaddps      ymm1, ymm1, ymm5",
        "    vaddps      ymm2, ymm2, ymm5",
        "    vaddps      ymm3, ymm3, ymm5",
        "    add         rax, 16",
        f"    mov         QWORD PTR [rsp + {o_bg_ptr} + rdx*8], rax",
        f"{L}_{tag}_nobias:",
        f"    mov         rdi, QWORD PTR [rsp + {o_yg_cur} + rdx*8]",
        "    lea         rax, [rdi + 16]",
        f"    mov         QWORD PTR [rsp + {o_yg_cur} + rdx*8], rax",
        f"    mov         rax, QWORD PTR [rsp + {o_ldy}]",
        f"    mov         ecx, DWORD PTR [rsp + {o_kcur}]",
        "    cmp         ecx, 8",
        f"    jne         {L}_{tag}_tail_store",
        "    vmovups     XMMWORD PTR [rdi], xmm0",
        "    add         rdi, rax",
        "    vmovups     XMMWORD PTR [rdi], xmm1",
        "    add         rdi, rax",
        "    vmovups     XMMWORD PTR [rdi], xmm2",
        "    add         rdi, rax",
        "    vmovups     XMMWORD PTR [rdi], xmm3",
        "    add         rdi, rax",
        "    vextractf128 XMMWORD PTR [rdi], ymm0, 1",
        "    add         rdi, rax",
        "    vextractf128 XMMWORD PTR [rdi], ymm1, 1",
        "    add         rdi, rax",
        "    vextractf128 XMMWORD PTR [rdi], ymm2, 1",
        "    add         rdi, rax",
        "    vextractf128 XMMWORD PTR [rdi], ymm3, 1",
        f"    jmp         {L}_{tag}_stored",
        f"{L}_{tag}_tail_store:",
        "    vmovups     XMMWORD PTR [rdi], xmm0",
        "    cmp         ecx, 1",
        f"    jbe         {L}_{tag}_stored",
        "    add         rdi, rax",
        "    vmovups     XMMWORD PTR [rdi], xmm1",
        "    cmp         ecx, 2",
        f"    jbe         {L}_{tag}_stored",
        "    add         rdi, rax",
        "    vmovups     XMMWORD PTR [rdi], xmm2",
        "    cmp         ecx, 3",
        f"    jbe         {L}_{tag}_stored",
        "    add         rdi, rax",
        "    vmovups     XMMWORD PTR [rdi], xmm3",
        "    cmp         ecx, 4",
        f"    jbe         {L}_{tag}_stored",
        "    add         rdi, rax",
        "    vextractf128 XMMWORD PTR [rdi], ymm0, 1",
        "    cmp         ecx, 5",
        f"    jbe         {L}_{tag}_stored",
        "    add         rdi, rax",
        "    vextractf128 XMMWORD PTR [rdi], ymm1, 1",
        "    cmp         ecx, 6",
        f"    jbe         {L}_{tag}_stored",
        "    add         rdi, rax",
        "    vextractf128 XMMWORD PTR [rdi], ymm2, 1",
        f"{L}_{tag}_stored:",
    ])


def gen_nr_gemm_fused_wgate_wup_nf4_u8rel_4row_k8_asm(abi: str = "win64") -> str:
    """
    Zero-duplicate-storage batch>1 GEMM K=8 kernel operating directly on A-4a's
    interleaved fused W_gate + W_up NF4 slab (rg_stride = 16 + 520 * n_blks).
    Loops sub_mat = 0 (gate) and sub_mat = 1 (up) inside each 4-row group to keep
    executable .text compact (~4 KiB) so the entire 6-kernel GEMM suite stays <= 32 KiB L1i.
    """
    symbol = "nr_gemm_fused_wgate_wup_nf4_u8rel_4row_k8"
    L = f".L_{symbol}"
    x_blk_shift = 10

    lines: list[str] = []
    layout = emit_prologue(
        lines, symbol, abi=abi, save_gprs=STD_GPRS, save_xmms=STD_XMMS, local_bytes=224, n_args=1
    )
    b = layout.local_base

    acc_off = b + 0        # 128 B: 4 x 8 floats
    loc = b + 128
    o_args = loc + 0       # 8 B
    o_bg_ptr = loc + 8     # 8 B (sub=0: bias_gate)
    o_bu_ptr = loc + 16    # 8 B (sub=1: bias_up; MUST be o_bg_ptr + 8)
    o_yg_cur = loc + 24    # 8 B (sub=0: gate_out)
    o_yu_cur = loc + 32    # 8 B (sub=1: up_out; MUST be o_yg_cur + 8)
    o_stride = loc + 40    # 8 B (rg_stride = 16 + 520 * n_blks)
    o_nblks = loc + 48     # 8 B
    o_ldy = loc + 56       # 8 B
    o_xlo = loc + 64       # 8 B
    o_suboff = loc + 72    # 8 B (0 or 260)
    o_kcur = loc + 80      # 4 B
    o_sub = loc + 84       # 4 B (0 or 1)

    lines.extend([
        f"    mov         QWORD PTR [rsp + {o_args}], rcx",
        "    mov         eax, DWORD PTR [rcx + 108]",
        f"    mov         DWORD PTR [rsp + {o_kcur}], eax",
        "    test        eax, eax",
        f"    jz          {L}_epilogue",
        "    mov         ebx, DWORD PTR [rcx + 92]",
        "    test        ebx, ebx",
        f"    jz          {L}_epilogue",
        "    mov         r15d, DWORD PTR [rcx + 104]",
        "    test        r15d, r15d",
        f"    jz          {L}_epilogue",
        f"    mov         QWORD PTR [rsp + {o_nblks}], r15",
        "    imul        r10, r15, 520",
        "    add         r10, 16",
        f"    mov         QWORD PTR [rsp + {o_stride}], r10",
        "    mov         r12, QWORD PTR [rcx + 0]",
        "    mov         r13, QWORD PTR [rcx + 8]",
        f"    mov         QWORD PTR [rsp + {o_xlo}], r13",
        "    mov         r14, QWORD PTR [rcx + 16]",
        "    mov         rbp, QWORD PTR [rcx + 24]",
        "    mov         rax, QWORD PTR [rcx + 72]",
        f"    mov         QWORD PTR [rsp + {o_yg_cur}], rax",
        "    mov         rax, QWORD PTR [rcx + 80]",
        f"    mov         QWORD PTR [rsp + {o_yu_cur}], rax",
        "    mov         rax, QWORD PTR [rcx + 112]",
        f"    mov         QWORD PTR [rsp + {o_ldy}], rax",
        "    mov         eax, DWORD PTR [rcx + 88]",
        "    mov         r8, rax",
        "    imul        r8, r10",
        "    add         r8, QWORD PTR [rcx + 48]",
        "    shl         rax, 4",
        "    mov         r9, QWORD PTR [rcx + 56]",
        "    test        r9, r9",
        f"    jz          {L}_bg_null",
        "    add         r9, rax",
        f"{L}_bg_null:",
        f"    mov         QWORD PTR [rsp + {o_bg_ptr}], r9",
        "    mov         r9, QWORD PTR [rcx + 64]",
        "    test        r9, r9",
        f"    jz          {L}_bu_null",
        "    add         r9, rax",
        f"{L}_bu_null:",
        f"    mov         QWORD PTR [rsp + {o_bu_ptr}], r9",
        f"    vmovdqa     ymm14, YMMWORD PTR [rip + {L}_nf4_u8_lut]",
        f"    vpbroadcastd ymm13, DWORD PTR [rip + {L}_mask0f]",
        f"    vpbroadcastd ymm11, DWORD PTR [rip + {L}_ones_i16]",
        "    cmp         DWORD PTR [rcx + 96], r15d",
        f"    jne         {L}_gen_row",
        "    cmp         DWORD PTR [rcx + 100], 0",
        f"    jne         {L}_gen_row",
        "",
        ".p2align 4",
        f"{L}_fast_row:",
        f"    mov         DWORD PTR [rsp + {o_sub}], 0",
        f"    mov         QWORD PTR [rsp + {o_suboff}], 0",
        ".p2align 4",
        f"{L}_fast_sub_loop:",
        "    xor         r9, r9",
        ".p2align 4",
        f"{L}_fast_rloop:",
        "    vxorps      ymm15, ymm15, ymm15",
        f"    mov         r11, QWORD PTR [rsp + {o_suboff}]",
        "    lea         r11, [r8 + r11 + 16]",
        "    mov         rax, r9",
        "    shl         rax, 6",
        "    lea         rax, [r11 + rax + 4]",
        "    mov         rcx, r12",
        "    xor         rsi, rsi",
        "    xor         rdi, rdi",
        ".p2align 4",
        f"{L}_fast_blk:",
    ])
    _emit_nf4_1row_1limb_cols_k8(lines, "rax", "rcx", "ymm9", "ymm8", "ymm10", "ymm12")
    _emit_hsum_8x_i32_to_ymm0(lines, "ymm8", "ymm9")
    lines.extend([
        "    vpsubd      ymm0, ymm0, YMMWORD PTR [rbp + rdi]",
        "    vcvtdq2ps   ymm0, ymm0",
        "    movzx       edx, BYTE PTR [r11 + r9]",
        "    vxorps      xmm8, xmm8, xmm8",
        "    vcvtsi2ss   xmm8, xmm8, edx",
        "    vbroadcastss ymm8, xmm8",
        "    vmulps      ymm8, ymm8, YMMWORD PTR [r14 + rdi]",
        "    vfmadd231ps ymm15, ymm0, ymm8",
        "    add         r11, 520",
        "    add         rax, 520",
        f"    add         rcx, {1 << x_blk_shift}",
        "    add         rdi, 32",
        "    inc         rsi",
        "    cmp         rsi, r15",
        f"    jb          {L}_fast_blk",
        "    mov         rdx, r9",
        "    shl         rdx, 5",
        f"    vmovups     YMMWORD PTR [rsp + {acc_off} + rdx], ymm15",
        "    inc         r9",
        "    cmp         r9, 4",
        f"    jb          {L}_fast_rloop",
    ])
    _emit_fused_4row_transpose_scale_store_k8(
        lines, L, "fast", acc_off, o_sub, o_bg_ptr, o_yg_cur, o_ldy, o_kcur
    )
    lines.extend([
        f"    cmp         DWORD PTR [rsp + {o_sub}], 0",
        f"    jne         {L}_fast_rg_next",
        f"    mov         DWORD PTR [rsp + {o_sub}], 1",
        f"    mov         QWORD PTR [rsp + {o_suboff}], 260",
        f"    jmp         {L}_fast_sub_loop",
        f"{L}_fast_rg_next:",
        f"    add         r8, QWORD PTR [rsp + {o_stride}]",
        "    dec         ebx",
        f"    jnz         {L}_fast_row",
        f"    jmp         {L}_epilogue",
        "",
        ".p2align 4",
        f"{L}_gen_row:",
        f"    mov         DWORD PTR [rsp + {o_sub}], 0",
        f"    mov         QWORD PTR [rsp + {o_suboff}], 0",
        ".p2align 4",
        f"{L}_gen_sub_loop:",
        "    vxorps      ymm0, ymm0, ymm0",
        f"    vmovups     YMMWORD PTR [rsp + {acc_off + 0}], ymm0",
        f"    vmovups     YMMWORD PTR [rsp + {acc_off + 32}], ymm0",
        f"    vmovups     YMMWORD PTR [rsp + {acc_off + 64}], ymm0",
        f"    vmovups     YMMWORD PTR [rsp + {acc_off + 96}], ymm0",
        f"    mov         rax, QWORD PTR [rsp + {o_args}]",
        "    mov         r15, QWORD PTR [rax + 32]",
        "    mov         r10d, DWORD PTR [rax + 96]",
        "    test        r10d, r10d",
        f"    jz          {L}_do_2l",
        ".p2align 4",
        f"{L}_loop_1l:",
        "    movzx       rsi, WORD PTR [r15]",
        "    add         r15, 2",
        "    mov         rcx, rsi",
        f"    shl         rcx, {x_blk_shift}",
        "    add         rcx, r12",
        "    imul        rax, rsi, 520",
        f"    add         rax, QWORD PTR [rsp + {o_suboff}]",
        "    lea         r11, [r8 + rax + 16]",
        "    mov         rdi, rsi",
        "    shl         rdi, 5",
        "    lea         rax, [r11 + 4]",
        "    xor         r9, r9",
        ".p2align 4",
        f"{L}_g1l_rloop:",
    ])
    _emit_nf4_1row_1limb_cols_k8(lines, "rax", "rcx", "ymm9", "ymm8", "ymm10", "ymm12")
    _emit_hsum_8x_i32_to_ymm0(lines, "ymm8", "ymm9")
    lines.extend([
        "    vpsubd      ymm0, ymm0, YMMWORD PTR [rbp + rdi]",
        "    vcvtdq2ps   ymm0, ymm0",
        "    movzx       edx, BYTE PTR [r11 + r9]",
        "    vxorps      xmm8, xmm8, xmm8",
        "    vcvtsi2ss   xmm8, xmm8, edx",
        "    vbroadcastss ymm8, xmm8",
        "    vmulps      ymm8, ymm8, YMMWORD PTR [r14 + rdi]",
        "    mov         rdx, r9",
        "    shl         rdx, 5",
        f"    vmovups     ymm9, YMMWORD PTR [rsp + {acc_off} + rdx]",
        "    vfmadd231ps ymm9, ymm0, ymm8",
        f"    vmovups     YMMWORD PTR [rsp + {acc_off} + rdx], ymm9",
        "    add         rax, 64",
        "    inc         r9",
        "    cmp         r9, 4",
        f"    jb          {L}_g1l_rloop",
        "    dec         r10d",
        f"    jnz         {L}_loop_1l",
        "",
        f"{L}_do_2l:",
        f"    mov         rax, QWORD PTR [rsp + {o_args}]",
        "    mov         r15, QWORD PTR [rax + 40]",
        "    mov         r10d, DWORD PTR [rax + 100]",
        "    test        r10d, r10d",
        f"    jz          {L}_gen_store",
        f"    mov         r13, QWORD PTR [rsp + {o_xlo}]",
        ".p2align 4",
        f"{L}_loop_2l:",
        "    movzx       rsi, WORD PTR [r15]",
        "    add         r15, 2",
        "    mov         rcx, rsi",
        f"    shl         rcx, {x_blk_shift}",
        "    imul        rax, rsi, 520",
        f"    add         rax, QWORD PTR [rsp + {o_suboff}]",
        "    lea         r11, [r8 + rax + 16]",
        "    mov         rdi, rsi",
        "    shl         rdi, 5",
        "    lea         rax, [r11 + 4]",
        "    xor         r9, r9",
        ".p2align 4",
        f"{L}_g2l_rloop:",
    ])
    _emit_nf4_1row_2limb_cols_k8(lines, "rax", "r12 + rcx", "r13 + rcx", "ymm9", "ymm8", "ymm10", "ymm12", "ymm15")
    _emit_hsum_8x_i32_to_ymm0(lines, "ymm8", "ymm9")
    lines.extend([
        "    vpsubd      ymm0, ymm0, YMMWORD PTR [rbp + rdi]",
        "    vcvtdq2ps   ymm0, ymm0",
        "    movzx       edx, BYTE PTR [r11 + r9]",
        "    vxorps      xmm8, xmm8, xmm8",
        "    vcvtsi2ss   xmm8, xmm8, edx",
        "    vbroadcastss ymm8, xmm8",
        "    vmulps      ymm8, ymm8, YMMWORD PTR [r14 + rdi]",
        "    mov         rdx, r9",
        "    shl         rdx, 5",
        f"    vmovups     ymm9, YMMWORD PTR [rsp + {acc_off} + rdx]",
        "    vfmadd231ps ymm9, ymm0, ymm8",
        f"    vmovups     YMMWORD PTR [rsp + {acc_off} + rdx], ymm9",
        "    add         rax, 64",
        "    inc         r9",
        "    cmp         r9, 4",
        f"    jb          {L}_g2l_rloop",
        "    dec         r10d",
        f"    jnz         {L}_loop_2l",
        "",
        f"{L}_gen_store:",
    ])
    _emit_fused_4row_transpose_scale_store_k8(
        lines, L, "gen", acc_off, o_sub, o_bg_ptr, o_yg_cur, o_ldy, o_kcur
    )
    lines.extend([
        f"    cmp         DWORD PTR [rsp + {o_sub}], 0",
        f"    jne         {L}_gen_rg_next",
        f"    mov         DWORD PTR [rsp + {o_sub}], 1",
        f"    mov         QWORD PTR [rsp + {o_suboff}], 260",
        f"    jmp         {L}_gen_sub_loop",
        f"{L}_gen_rg_next:",
        f"    add         r8, QWORD PTR [rsp + {o_stride}]",
        "    dec         ebx",
        f"    jnz         {L}_gen_row",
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
    ])
    emit_file_footer(lines, abi)
    return "\n".join(lines)


PRODUCTION_GEMM_KERNELS = (
    "nr_gemm_nf4_u8rel_4row_k8",
    "nr_gemm_int8_u8rel_4row_k8",
    "nr_gemm_nf3_u8rel_4row_k8",
    "nr_gemm_nf4_u8rel_1row_k8",
    "nr_gemm_wdown_col_nf4_u8rel_k4",
    "nr_gemm_fused_wgate_wup_nf4_u8rel_4row_k8",
)


def emit_all_gemm_kernels(abi: str = "win64") -> dict[str, str]:
    """Return {symbol: asm_text} for all 6 Hybrid GEMM kernels."""
    return {
        "nr_gemm_nf4_u8rel_4row_k8": gen_nr_gemm_nf4_u8rel_4row_k8_asm(abi=abi),
        "nr_gemm_int8_u8rel_4row_k8": gen_nr_gemm_int8_u8rel_4row_k8_asm(abi=abi),
        "nr_gemm_nf3_u8rel_4row_k8": gen_nr_gemm_nf3_u8rel_4row_k8_asm(abi=abi),
        "nr_gemm_nf4_u8rel_1row_k8": gen_nr_gemm_nf4_u8rel_1row_k8_asm(abi=abi),
        "nr_gemm_wdown_col_nf4_u8rel_k4": gen_nr_gemm_wdown_col_nf4_u8rel_k4_asm(abi=abi),
        "nr_gemm_fused_wgate_wup_nf4_u8rel_4row_k8": gen_nr_gemm_fused_wgate_wup_nf4_u8rel_4row_k8_asm(abi=abi),
    }
