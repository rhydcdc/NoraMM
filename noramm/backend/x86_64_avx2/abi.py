"""
Dual-ABI (Windows x64 & Linux System V AMD64 ELF) assembly frame, prologue/epilogue,
and section directive generator for x86-64 AVX2+FMA3 kernels.

Contract:
  - win64:
      arg0=rcx, arg1=rdx, arg2=r8, arg3=r9
      callee-saved GPRs pushed + callee-saved xmm6..xmm15 saved on 16B-aligned stack
      .section .rdata,"dr"
  - sysv:
      arg0=rdi, arg1=rsi, arg2=rdx, arg3=rcx -> remapped into rcx/rdx/r8/r9 at entry
      saves callee-saved GPRs (NO xmm6..xmm15 save -> saves 160 B stack & 20 insns!)
      .type sym, @function / .size sym, .-sym
      .section .rodata
      .section .note.GNU-stack,"",@progbits
"""

from __future__ import annotations

from dataclasses import dataclass

SUPPORTED_ABIS = ("win64", "sysv")

STD_GPRS = ("rbx", "rbp", "rsi", "rdi", "r12", "r13", "r14", "r15")
STD_XMMS = tuple(range(6, 16))


@dataclass(frozen=True)
class AbiLayout:
    abi: str
    save_gprs: tuple[str, ...]
    saved_xmms: tuple[int, ...]
    local_base: int
    stack_sz: int
    align32: bool = False
    rbp_saved_gprs_after: int = 0


def validate_abi(abi: str) -> str:
    if abi not in SUPPORTED_ABIS:
        raise ValueError(f"Unsupported x86-64 ABI {abi!r}; expected one of {SUPPORTED_ABIS}")
    return abi


def emit_file_header(lines: list[str]) -> None:
    lines.extend([
        ".intel_syntax noprefix",
        ".text",
    ])


def emit_func_start(lines: list[str], symbol: str, abi: str, p2align: int = 4) -> None:
    validate_abi(abi)
    lines.append(f".p2align {p2align}")
    lines.append(f".globl {symbol}")
    if abi == "sysv":
        lines.append(f".type {symbol}, @function")
    lines.append(f"{symbol}:")


def _emit_sysv_arg_remap(lines: list[str], n_args: int) -> None:
    if n_args <= 0:
        return
    if n_args == 1:
        lines.append("    mov         rcx, rdi")
    elif n_args == 2:
        lines.extend([
            "    mov         rcx, rdi",
            "    mov         rdx, rsi",
        ])
    elif n_args == 3:
        lines.extend([
            "    mov         r8, rdx",
            "    mov         rcx, rdi",
            "    mov         rdx, rsi",
        ])
    elif n_args == 4:
        lines.extend([
            "    mov         r9, rcx",
            "    mov         r8, rdx",
            "    mov         rcx, rdi",
            "    mov         rdx, rsi",
        ])
    else:
        raise ValueError(f"Unsupported n_args={n_args} for register arg remap (max 4)")


def emit_prologue(
    lines: list[str],
    symbol: str,
    abi: str = "win64",
    save_gprs: tuple[str, ...] = STD_GPRS,
    save_xmms: tuple[int, ...] = STD_XMMS,
    local_bytes: int = 0,
    n_args: int = 1,
    align32: bool = False,
    p2align: int = 4,
    emit_header: bool = True,
) -> AbiLayout:
    """Emit function header, GPR pushes, SysV arg remap, stack allocation, and Win64 XMM saves."""
    validate_abi(abi)
    if emit_header:
        emit_file_header(lines)
    emit_func_start(lines, symbol, abi, p2align=p2align)

    xmm_list = tuple(save_xmms) if abi == "win64" else ()
    xmm_bytes = 16 * len(xmm_list)

    if align32:
        # Frame pointer rbp + remaining GPRs + 32-byte aligned rsp
        rem_gprs = tuple(g for g in save_gprs if g != "rbp")
        lines.extend([
            "    push        rbp",
            "    mov         rbp, rsp",
        ])
        for g in rem_gprs:
            lines.append(f"    push        {g}")
        if abi == "sysv":
            _emit_sysv_arg_remap(lines, n_args)
        raw_sz = xmm_bytes + local_bytes
        stack_sz = ((raw_sz + 31) // 32) * 32 if raw_sz > 0 else 0
        if stack_sz > 0:
            lines.extend([
                "    and         rsp, -32",
                f"    sub         rsp, {stack_sz}",
            ])
        for idx, xr in enumerate(xmm_list):
            lines.append(f"    vmovaps     XMMWORD PTR [rsp + {idx * 16}], xmm{xr}")
        return AbiLayout(
            abi=abi,
            save_gprs=("rbp",) + rem_gprs,
            saved_xmms=xmm_list,
            local_base=xmm_bytes,
            stack_sz=stack_sz,
            align32=True,
            rbp_saved_gprs_after=len(rem_gprs),
        )

    # Standard 16-byte aligned frame
    for g in save_gprs:
        lines.append(f"    push        {g}")
    if abi == "sysv":
        _emit_sysv_arg_remap(lines, n_args)

    raw_sz = xmm_bytes + local_bytes
    if raw_sz == 0:
        stack_sz = 0
    else:
        # On entry rsp % 16 == 8; after len(save_gprs) pushes, align total (8 + 8*n + stack_sz) % 16 == 0
        parity_mod16 = (8 + 8 * len(save_gprs) + raw_sz) % 16
        pad = (16 - parity_mod16) % 16
        stack_sz = raw_sz + pad
        lines.append(f"    sub         rsp, {stack_sz}")

    for idx, xr in enumerate(xmm_list):
        lines.append(f"    vmovaps     XMMWORD PTR [rsp + {idx * 16}], xmm{xr}")

    return AbiLayout(
        abi=abi,
        save_gprs=tuple(save_gprs),
        saved_xmms=xmm_list,
        local_base=xmm_bytes,
        stack_sz=stack_sz,
        align32=False,
        rbp_saved_gprs_after=0,
    )


def emit_epilogue(
    lines: list[str],
    layout: AbiLayout,
    symbol: str,
    uses_ymm: bool = True,
    emit_size: bool = True,
) -> None:
    """Emit matching XMM restores, stack teardown, vzeroupper, GPR pops, ret, and SysV .size."""
    for idx, xr in enumerate(layout.saved_xmms):
        lines.append(f"    vmovaps     xmm{xr}, XMMWORD PTR [rsp + {idx * 16}]")

    if layout.align32:
        if uses_ymm:
            lines.append("    vzeroupper")
        if layout.stack_sz > 0:
            lines.append(f"    lea         rsp, [rbp - {layout.rbp_saved_gprs_after * 8}]")
        for g in reversed(layout.save_gprs[1:]):
            lines.append(f"    pop         {g}")
        lines.append("    pop         rbp")
        lines.append("    ret")
    else:
        if layout.stack_sz > 0:
            lines.append(f"    add         rsp, {layout.stack_sz}")
        if uses_ymm:
            lines.append("    vzeroupper")
        for g in reversed(layout.save_gprs):
            lines.append(f"    pop         {g}")
        lines.append("    ret")

    if layout.abi == "sysv" and emit_size:
        lines.append(f".size {symbol}, .-{symbol}")


def emit_rodata_section(lines: list[str], abi: str) -> None:
    validate_abi(abi)
    lines.append("")
    if abi == "win64":
        lines.append('.section .rdata,"dr"')
    else:
        lines.append(".section .rodata")


def emit_file_footer(lines: list[str], abi: str) -> None:
    validate_abi(abi)
    if abi == "sysv":
        lines.extend([
            "",
            '.section .note.GNU-stack,"",@progbits',
            "",
        ])
    else:
        lines.append("")
