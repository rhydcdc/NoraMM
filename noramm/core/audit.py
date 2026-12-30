"""Self-contained static non-restoring assembly auditor, gcc assembler, and SysV syntax validator."""

from __future__ import annotations

import math
import platform
import re
import subprocess
import tempfile
import time
from pathlib import Path

from .. import BUILD_DIR

L1I_BYTES = 32 * 1024
L1D_BYTES = 32 * 1024
L2_BYTES = 512 * 1024
L3_BYTES = 16 * 1024 * 1024

PROD_STACK_LIMIT_BYTES = 504
HARD_STACK_CAP_BYTES = 2048

_FORBIDDEN_CALLS = (
    "malloc",
    "calloc",
    "realloc",
    "alloca",
    "memcpy",
    "memmove",
    "free",
    "_chkstk",
    "___chkstk_ms",
)


def _strip_asm_comments(asm_text: str) -> list[str]:
    """Return code lines with '#' and '//' comments stripped."""
    out: list[str] = []
    for raw in asm_text.splitlines():
        line = raw.split("#", 1)[0].split("//", 1)[0].strip()
        if line:
            out.append(line)
    return out


def inspect_object_sections(obj_path: Path) -> dict:
    """Measure pure executable .text + .rdata/.rodata/.data/.bss bytes via objdump -h."""
    proc = subprocess.run(
        ["objdump", "-h", str(obj_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    text_b = rdata_b = other_b = 0
    pat = re.compile(r"^\s*\d+\s+(\S+)\s+([0-9a-fA-F]+)\s+[0-9a-fA-F]+")
    for line in proc.stdout.splitlines():
        m = pat.match(line)
        if not m:
            continue
        sec, sz = m.group(1), int(m.group(2), 16)
        if sec.startswith(".text"):
            text_b += sz
        elif sec.startswith(".rdata") or sec.startswith(".rodata"):
            rdata_b += sz
        elif sec.startswith(".data") or sec.startswith(".bss"):
            other_b += sz
    data_b = rdata_b + other_b
    total_b = text_b + data_b
    l1i = math.ceil(text_b / 64) * 64 if text_b > 0 else 0
    l1d = math.ceil(data_b / 64) * 64 if data_b > 0 else 0
    tot_c = l1i + l1d
    if l1i <= L1I_BYTES and l1d <= L1D_BYTES:
        tier = "L1"
    elif tot_c <= L2_BYTES:
        tier = "L2"
    elif tot_c <= L3_BYTES:
        tier = "L3"
    else:
        tier = "DRAM"
    return {
        "text_bytes": text_b,
        "rdata_bytes": rdata_b,
        "other_data_bytes": other_b,
        "total_bytes": total_b,
        "cache_lines_64b": tot_c // 64,
        "cache_tier": tier,
    }


def audit_asm_non_restoring(
    asm_text: str,
    stack_limit: int = PROD_STACK_LIMIT_BYTES,
    hard_stack_cap: int = HARD_STACK_CAP_BYTES,
    abi: str | None = None,
) -> dict:
    """
    Enforce the non-restoring assembly contract:
      - max_stack <= stack_limit (default 504 B) and <= hard_stack_cap (2048 B)
      - vzeroupper before ret whenever ymm registers are used
      - 0 .incbin directives
      - 0 dynamic allocation/copy calls (malloc, calloc, realloc, alloca, memcpy, memmove, chkstk)
      - 0 B static decompression buffers (.bss/.comm/.lcomm)
      - Optional ABI directive sanity check for sysv (.note.GNU-stack)
    """
    warnings: list[str] = []
    code_lines = _strip_asm_comments(asm_text)
    code_joined = "\n".join(code_lines)
    code_lower = code_joined.lower()

    # 1. Stack allocation check (Intel and AT&T syntax)
    max_stack = 0
    for pat in (
        r"\bsub\s+rsp\s*,\s*(0x[0-9a-fA-F]+|\d+)",
        r"\bsubq\s+\$(0x[0-9a-fA-F]+|\d+)\s*,\s*%rsp",
    ):
        for m in re.finditer(pat, code_joined, re.IGNORECASE):
            val = int(m.group(1), 0)
            if val > max_stack:
                max_stack = val
            if val > hard_stack_cap:
                warnings.append(f"Stack exceeds hard cap ({hard_stack_cap} B): sub rsp, {val}")
            elif val > stack_limit:
                warnings.append(f"Stack exceeds limit ({stack_limit} B): sub rsp, {val}")

    # 2. vzeroupper before ret whenever ymm is used
    uses_ymm = bool(re.search(r"\bymm\d+\b", code_lower))
    has_vzeroupper = bool(re.search(r"\bvzeroupper\b", code_lower))
    if uses_ymm:
        if not has_vzeroupper:
            warnings.append("Missing vzeroupper despite ymm usage")
        else:
            # Verify each ret is preceded within recent instructions by vzeroupper
            ret_indices = [i for i, ln in enumerate(code_lines) if re.fullmatch(r"retq?", ln.lower())]
            for ridx in ret_indices:
                window = " ".join(code_lines[max(0, ridx - 20):ridx]).lower()
                if "vzeroupper" not in window:
                    warnings.append(f"ret at code line {ridx} not preceded by vzeroupper")

    # 3. Zero .incbin
    incbin_count = len(re.findall(r"(?m)^\s*\.incbin\b", code_lower))
    if incbin_count > 0:
        warnings.append(f"Forbidden .incbin directive count: {incbin_count}")

    # 4. Zero dynamic allocation / memcpy calls
    for bad in _FORBIDDEN_CALLS:
        if re.search(rf"\bcall\s+{re.escape(bad)}(@plt)?\b", code_joined, re.IGNORECASE):
            warnings.append(f"Forbidden dynamic allocation/copy call: {bad}")

    # 5. Zero static decompression buffers (.bss / .comm / .lcomm)
    for bad_sec in (r"(?m)^\s*\.bss\b", r"(?m)^\s*\.section\s+\.bss\b", r"(?m)^\s*\.l?comm\b"):
        if re.search(bad_sec, code_lower):
            warnings.append(f"Forbidden static mutable buffer directive: {bad_sec}")

    # 6. ABI-specific sanity checks
    if abi == "sysv":
        if ".note.gnu-stack" not in code_lower:
            warnings.append("SysV ELF assembly missing .section .note.GNU-stack")
        if ".section .rdata" in code_lower:
            warnings.append("SysV ELF assembly uses Windows .rdata instead of .rodata")

    return {
        "clean": len(warnings) == 0,
        "max_stack_bytes": max_stack,
        "stack_limit_bytes": stack_limit,
        "hard_stack_cap_bytes": hard_stack_cap,
        "uses_ymm": uses_ymm,
        "has_vzeroupper": has_vzeroupper,
        "incbin_count": incbin_count,
        "decompression_buffer_bytes": 0,
        "abi": abi or "unspecified",
        "warnings": warnings,
    }


def _strip_elf_only_directives_for_coff(asm_text: str) -> str:
    """
    Strip ELF-only metadata directives (.type, .size, .note.GNU-stack) and map
    .section .rodata -> .section .rdata,"dr" so Windows PE-COFF gas/gcc -c can
    syntax-verify and assemble every single x86-64 instruction of a SysV .s file.
    """
    out: list[str] = []
    for line in asm_text.splitlines():
        s = line.strip()
        if re.match(r"^\.type\b", s):
            continue
        if re.match(r"^\.size\b", s):
            continue
        if re.match(r"^\.section\s+\.note\.GNU-stack\b", s, re.IGNORECASE):
            continue
        if re.match(r"^\.section\s+\.rodata\b", s, re.IGNORECASE):
            out.append('.section .rdata,"dr"')
            continue
        out.append(line)
    return "\n".join(out) + "\n"


def validate_sysv_asm_syntax(
    name: str,
    asm_text: str,
    stack_limit: int = PROD_STACK_LIMIT_BYTES,
    hard_stack_cap: int = HARD_STACK_CAP_BYTES,
    save_asm_dir: Path | None = None,
) -> dict:
    """
    Audit a Linux System V AMD64 .s unit AND verify every instruction assembles cleanly via gcc -c.
    On Linux ELF hosts, assembles the raw SysV .s directly.
    On Windows PE-COFF hosts, strips ELF-only .type/.size/.note.GNU-stack directives into a
    temporary file and verifies gcc -c + objdump -h succeed with 0 syntax errors.
    """
    aud = audit_asm_non_restoring(
        asm_text,
        stack_limit=stack_limit,
        hard_stack_cap=hard_stack_cap,
        abi="sysv",
    )
    asm_path_str: str | None = None
    if save_asm_dir is not None:
        save_asm_dir.mkdir(parents=True, exist_ok=True)
        p_save = save_asm_dir / f"{name}.s"
        p_save.write_text(asm_text, encoding="utf-8")
        asm_path_str = str(p_save)

    is_windows = platform.system().lower().startswith("win")
    asm_for_gcc = _strip_elf_only_directives_for_coff(asm_text) if is_windows else asm_text

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="nr_sysv_") as td:
        tmp_s = Path(td) / f"{name}.s"
        tmp_o = Path(td) / f"{name}.o"
        tmp_s.write_text(asm_for_gcc, encoding="utf-8")
        proc = subprocess.run(
            ["gcc", "-c", str(tmp_s), "-o", str(tmp_o)],
            capture_output=True,
            text=True,
        )
        asm_ms = (time.perf_counter() - t0) * 1000.0
        if proc.returncode != 0:
            raise RuntimeError(f"SysV syntax assembly failed for {name}:\n{proc.stderr}")
        sec = inspect_object_sections(tmp_o)

    if not aud["clean"]:
        raise AssertionError(f"SysV static audit failed for {name}: {aud['warnings']}")

    return {
        "name": name,
        "abi": "sysv",
        "asm_path": asm_path_str,
        "syntax_assembled": True,
        "host_mode": "coff_stripped_syntax_check" if is_windows else "native_elf_assemble",
        "asm_ms": round(asm_ms, 2),
        "size": sec,
        "audit": aud,
    }


def assemble_unit(
    name: str,
    asm_text: str,
    gen_ms: float = 0.0,
    abi: str = "win64",
    gen_dir: Path | None = None,
    build_dir: Path | None = None,
    stack_limit: int = PROD_STACK_LIMIT_BYTES,
    hard_stack_cap: int = HARD_STACK_CAP_BYTES,
) -> dict:
    """
    Write .s, statically audit, and assemble via gcc -c + objdump -h.
    Supports both win64 (native COFF .o on Windows) and sysv (native ELF .o on Linux,
    or ELF-stripped syntax assembly + exact section sizing on Windows).
    """
    if abi == "sysv":
        g_dir = gen_dir or (BUILD_DIR / "sysv")
        res = validate_sysv_asm_syntax(
            name=name,
            asm_text=asm_text,
            stack_limit=stack_limit,
            hard_stack_cap=hard_stack_cap,
            save_asm_dir=g_dir,
        )
        res["gen_ms"] = round(gen_ms, 2)
        return res

    g_dir = gen_dir or (BUILD_DIR / "win64")
    b_dir = build_dir or (BUILD_DIR / "win64")
    g_dir.mkdir(parents=True, exist_ok=True)
    b_dir.mkdir(parents=True, exist_ok=True)

    asm_path = g_dir / f"{name}.s"
    obj_path = b_dir / f"{name}.o"
    asm_path.write_text(asm_text, encoding="utf-8")

    aud = audit_asm_non_restoring(
        asm_text,
        stack_limit=stack_limit,
        hard_stack_cap=hard_stack_cap,
        abi=abi,
    )
    if not aud["clean"]:
        raise AssertionError(f"Static audit failed for {name} ({abi}): {aud['warnings']}")

    t0 = time.perf_counter()
    proc = subprocess.run(
        ["gcc", "-c", str(asm_path), "-o", str(obj_path)],
        capture_output=True,
        text=True,
    )
    asm_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        raise RuntimeError(f"Assemble failed for {name} ({abi}):\n{proc.stderr}")
    sec = inspect_object_sections(obj_path)
    return {
        "name": name,
        "abi": abi,
        "asm_path": str(asm_path),
        "obj_path": str(obj_path),
        "gen_ms": round(gen_ms, 2),
        "asm_ms": round(asm_ms, 2),
        "size": sec,
        "audit": aud,
    }
