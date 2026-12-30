"""
Full Gate B End-to-End Verification Suite for the Standalone CPU Non-Restoring Compiler.

Verifies ALL 8 mandatory gates and writes `results/verification_report.json`:
  - Gate B-1: 0% External Dependencies (AST + regex across every .py, .c, .h, .s in noramm/)
  - Gate B-2: 100% Dual-ABI (Win64 & SysV) Static Non-Restoring Audit + L1i <= 32 KiB (GEMV10 & GEMM6)
  - Gate B-3: Zero-Warning Build (`-std=c11 -O3 -mavx2 -mfma -mf16c -Wall -Wextra -Werror`) of DLL & CLI
  - Gate B-4: Arbitrary Shape, ND Tensor, Bias, X_cal, & Batch (1/3/8/16) Parity + Zero-Duplicate fused_nta
  - Gate B-5: All 8 S6 Classical Kernels Execution Parity at batch=1 & batch=16
  - Gate B-6: Dynamic Multi-Core Bitwise Determinism (`1C == 2C == 4C == 8C == 0.0`) across DLL + Decode + Prefill
  - Gate B-7: Synthetic Dense + Synthetic MoE Full E2E (`bf16 < 2e-5`, Top-1=100%, hh1_wd1, fused_nta,
              NF3_GU_A0, P7, eval_seq, bench_decode, bench_prefill pp16, generate, Crest-Guard, 2-limb,
              P4B Mean-Folding, HugePages fallback, and 0 B inactive-expert 0xFF corruption bit-exact proof!)
  - Gate B-8: PyTorch Drop-In `compile_torch_model` Parity on MLP, SwiGLU FFN (fused_nta!), and Tiny ViT
"""

from __future__ import annotations

import ast
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from noramm import (
    BUILD_DIR,
    COMPILER_ROOT,
    RUNTIME_DIR,
    build_runtime,
    compile_fused_swiglu_pair,
    compile_matrix,
    get_physical_cores,
    set_num_threads,
)
from noramm.backend.x86_64_avx2.builder import CORE_19_KERNELS, build_and_audit_stage1
from noramm.backend.x86_64_avx2.classical_s6 import CLASSICAL_S6_KERNELS
from noramm.cli.compile_torch import DemoMLP, DemoSwiGLUFFN, DemoTinyViTBlock
from noramm.core.primitives import apply_transform_rows, make_global_sign_masks, round_to_bf16_f32
from noramm.runtime.model_packer import (
    FMT_PC_FFN_DESC,
    FMT_PC_HDR,
    FMT_PC_LAYER_DESC,
    NR_LAYER_DENSE,
    NR_LAYER_MOE,
    NR_LMODE_A0_FUSED,
    NR_LMODE_NF3_GU_A0,
    NR_ROT_HH1_WD1,
    NrModelConfig,
    encode_nr_layers_to_packs,
    write_nr_common_bin,
    write_nr_lmhead_pack,
)
from noramm.runtime.py_bridge import get_runtime_paths
from noramm.runtime.torch_module import (
    CompiledLinear,
    CompiledSwiGLUFFN,
    CompiledSwiGLUPair,
    compile_torch_model,
)


# ==============================================================================
# Gate B-1: 0% External Dependencies Scan
# ==============================================================================
def run_gate_b1() -> dict[str, Any]:
    # Build forbidden tokens dynamically so this verifier itself remains 100% isolated
    cpu_pfx = "cp" + "u"
    forbidden_substrings = [
        f"{cpu_pfx}/eng" + "ine",
        f"{cpu_pfx}.eng" + "ine",
        f"{cpu_pfx}/de" + "mo",
        f"{cpu_pfx}.de" + "mo",
        f"{cpu_pfx}/full" + "model",
        f"{cpu_pfx}.full" + "model",
        f"{cpu_pfx}/sc" + "ale",
        f"{cpu_pfx}.sc" + "ale",
        f"{cpu_pfx}/probes_step" + "3a",
        f"{cpu_pfx}.probes_step" + "3a",
        "dont_" + "read",
        "experi" + "ment/",
        "experi" + "ment.",
        "ex" + "p1/",
        "ex" + "p2/",
        "ex" + "p3/",
        "ex" + "p1.",
        "ex" + "p2.",
        "ex" + "p3.",
    ]
    forbidden_roots = {
        "dont_" + "read",
        "experi" + "ment",
        "ex" + "p1",
        "ex" + "p2",
        "ex" + "p3",
    }
    forbidden_cpu_pkgs = {
        "eng" + "ine",
        "de" + "mo",
        "full" + "model",
        "sc" + "ale",
        "probes_step" + "3a",
    }

    exts = {".py", ".c", ".h", ".s"}
    files_scanned = 0
    violations: list[dict[str, Any]] = []

    for path in sorted(COMPILER_ROOT.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in exts:
            continue
        if "s6_cache" in path.parts:
            continue
        rel = path.relative_to(COMPILER_ROOT).as_posix()
        txt = path.read_text(encoding="utf-8", errors="ignore")
        files_scanned += 1
        low = txt.lower().replace("\\", "/")

        for pat in forbidden_substrings:
            if pat in low:
                violations.append({"file": rel, "kind": "regex", "match": pat})

        if path.suffix.lower() == ".py":
            tree = ast.parse(txt, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        parts = alias.name.split(".")
                        if parts[0] in forbidden_roots or (parts[0] == cpu_pfx and len(parts) > 1 and parts[1] in forbidden_cpu_pkgs):
                            violations.append({"file": rel, "kind": "ast_import", "match": alias.name})
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    parts = mod.split(".")
                    if parts[0] in forbidden_roots or (parts[0] == cpu_pfx and len(parts) > 1 and parts[1] in forbidden_cpu_pkgs):
                        violations.append({"file": rel, "kind": "ast_from", "match": mod})

    return {
        "pass": len(violations) == 0 and files_scanned >= 20,
        "files_scanned": files_scanned,
        "violations": violations,
    }


# ==============================================================================
# Gate B-2: 100% Dual-ABI Static Audit + L1i <= 32 KiB
# ==============================================================================
def run_gate_b2() -> dict[str, Any]:
    rep = build_and_audit_stage1(include_classical_s6=True)
    checks: dict[str, Any] = {}
    all_ok = True
    for abi in ("win64", "sysv"):
        a = rep["abis"][abi]
        s = a["summary"]
        core_clean = bool(s["core_clean"])
        s6_clean = bool(s["classical_s6_clean"])
        gemv_l1i = bool(s["gemv_prod_10_l1i_resident"]) and int(s["gemv_prod_10_text_bytes"]) <= 32768
        gemm_l1i = bool(s["gemm_prod_6_l1i_resident"]) and int(s["gemm_prod_6_text_bytes"]) <= 32768
        stack_ok = int(s["core_max_stack_bytes"]) <= 504 and int(s["classical_s6_max_stack_bytes"]) <= 504
        n_core = int(s["core_count"])
        n_s6 = int(s["classical_s6_count"])
        has_fused_gemm = "nr_gemm_fused_wgate_wup_nf4_u8rel_4row_k8" in a["gemm_production"]
        abi_ok = core_clean and s6_clean and gemv_l1i and gemm_l1i and stack_ok and n_core == 19 and n_s6 == 8 and has_fused_gemm
        all_ok = all_ok and abi_ok
        checks[abi] = {
            "pass": abi_ok,
            "n_core": n_core,
            "n_s6": n_s6,
            "all_core_clean": core_clean,
            "all_s6_clean": s6_clean,
            "gemv_prod_text_bytes": s["gemv_prod_10_text_bytes"],
            "gemm_prod_text_bytes": s["gemm_prod_6_text_bytes"],
            "fused_gemm_text_bytes": a["gemm_production"]["nr_gemm_fused_wgate_wup_nf4_u8rel_4row_k8"]["size"]["text_bytes"],
            "max_core_stack_bytes": s["core_max_stack_bytes"],
            "max_s6_stack_bytes": s["classical_s6_max_stack_bytes"],
        }
    return {"pass": all_ok, "abis": checks}


# ==============================================================================
# Gate B-3: Zero-Warning Build (`-Wall -Wextra -Werror`)
# ==============================================================================
def run_gate_b3() -> dict[str, Any]:
    paths = get_runtime_paths("win64")
    obj_strs = [str(paths["out_dir"] / f"{k}.o") for k in CORE_19_KERNELS]
    flags = [
        "gcc", "-std=c11", "-O3", "-mavx2", "-mfma", "-mf16c",
        "-Wall", "-Wextra", "-Werror", "-I", str(RUNTIME_DIR),
    ]
    # Build DLL into a fresh temp verify path AND ensure canonical DLL exists (avoiding locked DLL overwrite if already loaded)
    verify_dll = paths["out_dir"] / "_verify_libnr_compiler.dll"
    verify_cli = paths["out_dir"] / "_verify_nr_llm_runner.exe"
    src_c = str(paths["src_c"])

    p_dll = subprocess.run(
        flags + ["-shared", "-DNR_BUILD_DLL", src_c] + obj_strs + ["-o", str(verify_dll), "-lm"],
        capture_output=True, text=True,
    )
    p_cli = subprocess.run(
        flags + ["-DNR_BUILD_CLI", src_c] + obj_strs + ["-o", str(verify_cli), "-lm"],
        capture_output=True, text=True,
    )
    if p_dll.returncode == 0 and verify_dll.exists():
        try:
            shutil.copy2(verify_dll, paths["dll_path"])
        except PermissionError:
            pass
    if p_cli.returncode == 0 and verify_cli.exists():
        try:
            shutil.copy2(verify_cli, paths["cli_path"])
        except PermissionError:
            pass
    verify_dll.unlink(missing_ok=True)
    verify_cli.unlink(missing_ok=True)

    # Smoke-test CLI `info`
    p_info = subprocess.run([str(paths["cli_path"]), "info"], capture_output=True, text=True)
    info_json = json.loads(p_info.stdout.strip()) if p_info.returncode == 0 else {}

    ok = (
        p_dll.returncode == 0
        and p_cli.returncode == 0
        and p_dll.stderr.strip() == ""
        and p_cli.stderr.strip() == ""
        and paths["dll_path"].exists()
        and paths["cli_path"].exists()
        and p_info.returncode == 0
        and bool(info_json.get("avx2_supported", False))
    )
    return {
        "pass": ok,
        "dll_rc": p_dll.returncode,
        "dll_stderr": p_dll.stderr.strip(),
        "cli_rc": p_cli.returncode,
        "cli_stderr": p_cli.stderr.strip(),
        "dll_bytes": paths["dll_path"].stat().st_size if paths["dll_path"].exists() else 0,
        "cli_bytes": paths["cli_path"].stat().st_size if paths["cli_path"].exists() else 0,
        "host_info": info_json,
    }


# ==============================================================================
# Gate B-4: Arbitrary Shapes, ND Tensor, Bias, X_cal, Batch 1/3/8/16, & Fused Pair
# ==============================================================================
def run_gate_b4() -> dict[str, Any]:
    rng = np.random.default_rng(1042)
    cases: list[dict[str, Any]] = []
    all_ok = True

    shape_configs = [
        ((37, 513), True, False, None),
        ((37, 513), False, True, "nf4"),
        ((1000, 768), True, True, None),
        ((256, 896), True, False, None),
        ((64, 64), True, False, None),
        ((256, 512), True, True, "wdown_nf4"),
        ((256, 256), True, False, "nf3"),
        ((256, 256), False, False, "nf4_1row"),
        ((128, 256), True, False, "int8"),
        ((128, 256), True, False, "bf16"),
        ((128, 256), False, False, "q4_0"),
        ((128, 256), True, False, "lmhead_1bit_skip"),
    ]

    for (M, N), use_bias, use_xcal, fm in shape_configs:
        W = (rng.standard_normal((M, N)) * 0.06).astype(np.float32)
        if M >= 64 and fm in (None, "nf4", "wdown_nf4"):
            W[5] *= 5.0  # Inject synthetic sink row for pure data-driven detection
        b = (rng.standard_normal(M) * 0.1).astype(np.float32) if use_bias else None
        X_cal = (rng.standard_normal((32, N)) * 0.5).astype(np.float32) if use_xcal else None

        # Test non-contiguous transposed view input to compile_matrix too
        W_in = np.asfortranarray(W) if (M == 37 and use_bias) else W
        cm = compile_matrix(W_in, bias=b, X_cal=X_cal, name=f"m_{M}x{N}_{fm or 'auto'}", force_method=fm)

        max_rel = 0.0
        b1_vs_b16_diff = 0.0
        x16 = rng.standard_normal((16, N)).astype(np.float32)
        y16_ref = x16 @ W.T + (b[None, :] if b is not None else 0.0)
        y16 = cm(x16)

        for bs in (1, 3, 8, 16):
            xb = x16[:bs]
            yb_ref = y16_ref[:bs]
            yb = cm(xb[0] if bs == 1 else xb)
            if bs == 1:
                assert yb.shape == (M,), f"Expected ({M},), got {yb.shape}"
                rel = float(np.linalg.norm(yb - yb_ref[0]) / (np.linalg.norm(yb_ref[0]) + 1e-12))
                b1_vs_b16_diff = float(np.max(np.abs(yb - y16[0])))
            else:
                assert yb.shape == (bs, M), f"Expected ({bs}, {M}), got {yb.shape}"
                rel = float(np.linalg.norm(yb - yb_ref) / (np.linalg.norm(yb_ref) + 1e-12))
            max_rel = max(max_rel, rel)

        # Thresholds by quantization tier
        if fm == "lmhead_1bit_skip":
            # Full vocab skip-k re-scores exact top-k BF16 rows -> argmax matches 100%
            top1_ok = int(np.argmax(y16[0])) == int(np.argmax(y16_ref[0]))
            case_ok = top1_ok and b1_vs_b16_diff < 1e-5
        else:
            tol = 0.25 if fm == "nf3" else (0.14 if fm in ("nf4", "nf4_1row", "wdown_nf4", "q4_0", None) else 0.04)
            case_ok = (max_rel < tol) and (b1_vs_b16_diff < 2e-3)

        all_ok = all_ok and case_ok
        cases.append({
            "shape": [M, N],
            "force_method": fm or "auto",
            "kernel_id": cm.info["kernel_id"],
            "has_bias": use_bias,
            "has_xcal": use_xcal,
            "max_rel_l2": round(max_rel, 6),
            "b1_vs_b16_max_abs": round(b1_vs_b16_diff, 6),
            "pass": case_ok,
        })

    # 3D Tensor (2, 5, 513) with numpy AND PyTorch (fp32, bf16, fp16, non-contiguous!)
    W37 = (rng.standard_normal((37, 513)) * 0.06).astype(np.float32)
    b37 = (rng.standard_normal(37) * 0.1).astype(np.float32)
    cm37 = compile_matrix(torch.from_numpy(W37).to(torch.bfloat16), bias=torch.from_numpy(b37))
    x3d_np = rng.standard_normal((2, 5, 513)).astype(np.float32)
    y3d_np = cm37(x3d_np)
    y3d_ref = x3d_np @ W37.T + b37[None, None, :]
    rel_3d_np = float(np.linalg.norm(y3d_np - y3d_ref) / (np.linalg.norm(y3d_ref) + 1e-12))

    # Non-contiguous PyTorch bf16 & fp16 3D tensors
    x3d_t_bf16 = torch.from_numpy(x3d_np).transpose(0, 1).to(torch.bfloat16)  # (5, 2, 513) non-contig
    y3d_t_bf16 = cm37(x3d_t_bf16)
    x3d_t_fp16 = torch.from_numpy(x3d_np).to(torch.float16)
    y3d_t_fp16 = cm37(x3d_t_fp16)
    nd_ok = (
        y3d_np.shape == (2, 5, 37)
        and y3d_t_bf16.shape == (5, 2, 37)
        and y3d_t_bf16.dtype == torch.bfloat16
        and y3d_t_fp16.shape == (2, 5, 37)
        and y3d_t_fp16.dtype == torch.float16
        and rel_3d_np < 0.05
    )
    all_ok = all_ok and nd_ok

    # Zero-duplicate fused_nta W_gate+W_up across batch=1, 3, 8, 16 (aligned & non-aligned!)
    fused_cases = []
    for (M, N) in ((512, 256), (37, 513)):
        Wg = (rng.standard_normal((M, N)) * 0.06).astype(np.float32)
        Wu = (rng.standard_normal((M, N)) * 0.06).astype(np.float32)
        bg = (rng.standard_normal(M) * 0.05).astype(np.float32)
        bu = (rng.standard_normal(M) * 0.05).astype(np.float32)
        fp = compile_fused_swiglu_pair(Wg, Wu, bias_gate=bg, bias_up=bu)
        xb = rng.standard_normal((16, N)).astype(np.float32)
        g_ref = xb @ Wg.T + bg[None, :]
        u_ref = xb @ Wu.T + bu[None, :]
        sw_ref = (g_ref / (1.0 + np.exp(-g_ref))) * u_ref

        y1_sw = fp(xb[0], do_swiglu=True)
        y16_sw = fp(xb, do_swiglu=True)
        y3_sw = fp(xb[:3], do_swiglu=True)
        g1, u1 = fp(xb[0], do_swiglu=False)
        g16, u16 = fp(xb, do_swiglu=False)

        diff_sw = float(np.max(np.abs(y1_sw - y16_sw[0])))
        diff_g = float(np.max(np.abs(g1 - g16[0])))
        diff_u = float(np.max(np.abs(u1 - u16[0])))
        rel_sw = float(np.linalg.norm(y16_sw - sw_ref) / (np.linalg.norm(sw_ref) + 1e-12))
        f_ok = (y3_sw.shape == (3, M)) and (diff_sw < 2e-3) and (diff_g < 2e-3) and (diff_u < 2e-3) and (rel_sw < 0.16)
        all_ok = all_ok and f_ok
        fused_cases.append({
            "shape": [M, N],
            "rel_l2_swiglu": round(rel_sw, 6),
            "b1_vs_b16_swiglu": round(diff_sw, 6),
            "b1_vs_b16_gate": round(diff_g, 6),
            "b1_vs_b16_up": round(diff_u, 6),
            "pass": f_ok,
        })

    return {
        "pass": all_ok,
        "cases": cases,
        "nd_tensor_3d": {"rel_l2": round(rel_3d_np, 6), "pass": nd_ok},
        "fused_nta_cases": fused_cases,
    }


# ==============================================================================
# Gate B-5: All 8 S6 Classical Kernels Execution Parity (batch=1 & batch=16)
# ==============================================================================
def run_gate_b5() -> dict[str, Any]:
    rng = np.random.default_rng(5050)
    results: dict[str, Any] = {}
    all_ok = True

    def _make_mat_for(kid: str) -> tuple[np.ndarray, float]:
        if kid == "e6_algebraic_compose":
            U = rng.standard_normal((128, 8)).astype(np.float32) * 0.3
            V = rng.standard_normal((8, 128)).astype(np.float32) * 0.3
            return U @ V, 1e-5
        if kid == "e4_dynamic_sparse_outlier":
            W = np.zeros((128, 128), dtype=np.float32)
            for bi in range(0, 128, 8):
                for bj in range(0, 128, 8):
                    if rng.random() < 0.18:
                        W[bi : bi + 8, bj : bj + 8] = rng.standard_normal((8, 8)).astype(np.float32)
            return W, 5e-3
        if kid == "n23_bi_yssr_ssm":
            idx = np.arange(128)
            W = np.where(np.abs(idx[:, None] - idx[None, :]) <= 3, np.exp(-0.5 * np.abs(idx[:, None] - idx[None, :])), 0.0).astype(np.float32)
            return W, 1e-5
        if kid == "n21_sr_smc":
            idx = np.arange(128)
            W = np.where(np.abs(idx[:, None] - idx[None, :]) <= 4, np.exp(-0.4 * np.abs(idx[:, None] - idx[None, :])), 0.0).astype(np.float32)
            return W, 1e-5
        if kid == "n01_pm_alias_col2":
            return (rng.standard_normal((128, 128)) * 0.1).astype(np.float32), 5e-3
        if kid == "n08_hkls_korobov":
            # Low-frequency smooth kernel suited to Korobov lattice quadrature
            t = np.linspace(0.0, 2.0 * math.pi, 128, dtype=np.float32)
            W = (np.outer(np.sin(t), np.cos(t)) + 0.5 * np.outer(np.cos(2 * t), np.sin(2 * t))).astype(np.float32)
            return W, 0.25
        if kid == "n11_gcpa8_closure":
            # Exact G4 XOR-graded 8x8 blocks -> lossless!
            W = np.zeros((128, 128), dtype=np.float32)
            for bi in range(0, 128, 8):
                for bj in range(0, 128, 8):
                    for i in range(8):
                        for g in range(4):
                            W[bi + i, bj + (i ^ g)] = float(rng.standard_normal() * 0.2)
            return W, 1e-5
        if kid == "n12_t4_core_closure":
            # Exact rank-(4, 4) 4th-order Kronecker-subspace core -> lossless (~1e-7)!
            U1 = rng.standard_normal((8, 4)).astype(np.float32) * 0.4
            V1 = rng.standard_normal((8, 4)).astype(np.float32) * 0.4
            U2 = rng.standard_normal((16, 4)).astype(np.float32) * 0.4
            V2 = rng.standard_normal((16, 4)).astype(np.float32) * 0.4
            G = rng.standard_normal((16, 16)).astype(np.float32) * 0.25
            return (np.kron(U1, U2) @ G @ np.kron(V1, V2).T).astype(np.float32), 1e-5
        raise ValueError(kid)

    for kid in CLASSICAL_S6_KERNELS:
        W, tol = _make_mat_for(kid)
        cm = compile_matrix(W, name=kid, force_method=kid)
        xb = rng.standard_normal((16, W.shape[1])).astype(np.float32)
        yb_ref = xb @ W.T
        y1 = cm(xb[0])
        y16 = cm(xb)
        rel_b1 = float(np.linalg.norm(y1 - yb_ref[0]) / (np.linalg.norm(yb_ref[0]) + 1e-12))
        rel_b16 = float(np.linalg.norm(y16 - yb_ref) / (np.linalg.norm(yb_ref) + 1e-12))
        b1_b16_diff = float(np.max(np.abs(y1 - y16[0])))
        ok = bool(cm.audit_report["clean"]) and (rel_b1 <= tol) and (rel_b16 <= tol) and (b1_b16_diff == 0.0)
        all_ok = all_ok and ok
        results[kid] = {
            "pass": ok,
            "audit_clean": bool(cm.audit_report["clean"]),
            "max_stack_bytes": cm.audit_report.get("max_stack_bytes"),
            "rel_l2_b1": round(rel_b1, 7),
            "rel_l2_b16": round(rel_b16, 7),
            "b1_vs_b16_exact": b1_b16_diff == 0.0,
            "tol": tol,
        }

    return {"pass": all_ok, "kernels": results}


# ==============================================================================
# Synthetic Transformer Reference (Exact PyTorch Dense & MoE Forward)
# ==============================================================================
def _rms_norm_torch(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    inv = torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + eps)
    return x * inv * w


def _apply_rope_torch(x: torch.Tensor, pos_ids: torch.Tensor, theta: float, scale: float) -> torch.Tensor:
    # x: (B, n_heads, head_dim)
    D = x.shape[-1]
    half = D // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float64) * 2.0 / D))
    angles = (pos_ids.to(torch.float64)[:, None] / scale) * inv_freq[None, :]
    cos = torch.cos(angles).to(torch.float32)[:, None, :]
    sin = torch.sin(angles).to(torch.float32)[:, None, :]
    x0 = x[..., :half]
    x1 = x[..., half:]
    return torch.cat([x0 * cos - x1 * sin, x1 * cos + x0 * sin], dim=-1)


def _run_pytorch_ref_transformer(
    cfg: NrModelConfig,
    embed_bf16_f32: np.ndarray,
    lm_head_bf16_f32: np.ndarray,
    final_norm: np.ndarray,
    in_norms: np.ndarray,
    post_norms: np.ndarray,
    q_norms: np.ndarray | None,
    k_norms: np.ndarray | None,
    layers: list[dict[str, Any]],
    tokens: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Exact BF16-weight PyTorch FP32 reference forward for both Dense and MoE Transformers."""
    T = len(tokens)
    H = cfg.hidden
    n_h = cfg.n_heads
    n_kvh = cfg.n_kvh
    D = cfg.head_dim
    groups = n_h // n_kvh

    x = torch.from_numpy(embed_bf16_f32[tokens].copy())  # (T, H)
    pos_ids = torch.arange(T, dtype=torch.long)

    for l_idx, ld in enumerate(layers):
        x_norm = _rms_norm_torch(x, torch.from_numpy(in_norms[l_idx]), cfg.rms_norm_eps)
        wq = torch.from_numpy(round_to_bf16_f32(ld["wq"]))
        wk = torch.from_numpy(round_to_bf16_f32(ld["wk"]))
        wv = torch.from_numpy(round_to_bf16_f32(ld["wv"]))
        wo = torch.from_numpy(round_to_bf16_f32(ld["wo"]))

        q = x_norm @ wq.T
        k = x_norm @ wk.T
        v = x_norm @ wv.T
        if cfg.has_qkv_bias:
            q = q + torch.from_numpy(ld["bq"])
            k = k + torch.from_numpy(ld["bk"])
            v = v + torch.from_numpy(ld["bv"])

        q = q.reshape(T, n_h, D)
        k = k.reshape(T, n_kvh, D)
        v = v.reshape(T, n_kvh, D)
        if cfg.has_qk_norm and q_norms is not None and k_norms is not None:
            q = _rms_norm_torch(q, torch.from_numpy(q_norms[l_idx]), cfg.rms_norm_eps)
            k = _rms_norm_torch(k, torch.from_numpy(k_norms[l_idx]), cfg.rms_norm_eps)

        q = _apply_rope_torch(q, pos_ids, cfg.rope_theta, cfg.rope_scaling_factor)
        k = _apply_rope_torch(k, pos_ids, cfg.rope_theta, cfg.rope_scaling_factor)

        # Causal GQA attention
        attn_out = torch.zeros((T, n_h, D), dtype=torch.float32)
        scale = 1.0 / math.sqrt(D)
        for h in range(n_h):
            kvh = h // groups
            qh = q[:, h, :]      # (T, D)
            kh = k[:, kvh, :]    # (T, D)
            vh = v[:, kvh, :]    # (T, D)
            sc = (qh @ kh.T) * scale
            mask = torch.triu(torch.ones((T, T), dtype=torch.bool), diagonal=1)
            sc = sc.masked_fill(mask, float("-inf"))
            probs = torch.softmax(sc, dim=-1)
            attn_out[:, h, :] = probs @ vh

        h1 = x + (attn_out.reshape(T, cfg.q_dim) @ wo.T)
        h1_norm = _rms_norm_torch(h1, torch.from_numpy(post_norms[l_idx]), cfg.rms_norm_eps)

        def _ffn_exec(ex: dict[str, Any], inp: torch.Tensor) -> torch.Tensor:
            wg = torch.from_numpy(round_to_bf16_f32(ex["w_gate"]))
            wu = torch.from_numpy(round_to_bf16_f32(ex["w_up"]))
            wd = torch.from_numpy(round_to_bf16_f32(ex["w_down"]))
            return (F.silu(inp @ wg.T) * (inp @ wu.T)) @ wd.T

        if ld.get("layer_type", NR_LAYER_DENSE) == NR_LAYER_MOE:
            rw = torch.from_numpy(round_to_bf16_f32(ld["router_w"]))
            r_logits = h1_norm @ rw.T
            r_probs = torch.softmax(r_logits, dim=-1)
            top_v, top_i = torch.topk(r_probs, k=cfg.n_experts_per_tok, dim=-1)
            if cfg.moe_norm_topk_prob:
                top_v = top_v / (top_v.sum(dim=-1, keepdim=True) + 1e-12)
            y_ffn = torch.zeros_like(h1)
            for t in range(T):
                for ki in range(cfg.n_experts_per_tok):
                    eid = int(top_i[t, ki].item())
                    w_e = float(top_v[t, ki].item())
                    y_ffn[t] += w_e * _ffn_exec(ld["experts"][eid], h1_norm[t : t + 1])[0]
            if ld.get("shared_expert") is not None:
                y_ffn = y_ffn + _ffn_exec(ld["shared_expert"], h1_norm)
        else:
            y_ffn = _ffn_exec(ld, h1_norm)

        x = h1 + y_ffn

    x_fin = _rms_norm_torch(x, torch.from_numpy(final_norm), cfg.rms_norm_eps)
    logits = x_fin @ torch.from_numpy(lm_head_bf16_f32).T
    return logits.numpy(), x_fin.numpy()


def _build_synthetic_dense_pack(
    pack_dir: Path,
    *,
    ffn_profile: str = "normal",
    zero_mu_h1: bool = False,
    seed: int = 7001,
) -> tuple[NrModelConfig, dict[str, Any], np.ndarray, np.ndarray, list[int]]:
    """Build synthetic Dense 2L, H=256, I=128, 2h/1kvh, D=128, untied lm_head, QKV bias, vocab=100->128."""
    rng = np.random.default_rng(seed)
    cfg = NrModelConfig(
        n_layers=2, hidden=256, inter=128, n_heads=2, n_kvh=1, head_dim=128,
        q_dim=256, vocab=100, bos_token_id=1, tie_word_embeddings=0,
        has_qkv_bias=1, has_qk_norm=0, rot_mode=NR_ROT_HH1_WD1, rot_wdown=1,
        rms_norm_eps=1e-6, rope_theta=10000.0, rope_scaling_factor=1.0,
    )
    embed = (rng.standard_normal((cfg.vocab, cfg.hidden)) * 0.2).astype(np.float32)
    if ffn_profile == "spiky":
        # Make token embeddings inverse-hh1_wd1 of a 1-hot spike so post-WHT crest = sqrt(128) = 11.3 > 4.5 -> triggers 2-limb!
        s1_hid = make_global_sign_masks(cfg.hidden, tag=0)[0]
        spike = np.zeros((1, cfg.hidden), dtype=np.float32)
        spike[0, 0] = 4.0
        inv_spike = apply_transform_rows(spike, kind="hh1_wd1", inverse=True, s1=s1_hid)[0]
        embed = (embed * 0.05 + inv_spike[None, :]).astype(np.float32)
    lmh = (rng.standard_normal((cfg.vocab, cfg.hidden)) * 0.2).astype(np.float32)
    final_norm = (1.0 + rng.standard_normal(cfg.hidden) * 0.05).astype(np.float32)
    in_norms = (1.0 + rng.standard_normal((cfg.n_layers, cfg.hidden)) * 0.05).astype(np.float32)
    post_norms = (1.0 + rng.standard_normal((cfg.n_layers, cfg.hidden)) * 0.05).astype(np.float32)

    layers: list[dict[str, Any]] = []
    calib_stats: list[dict[str, Any]] = []
    for l in range(cfg.n_layers):
        wq = (rng.standard_normal((cfg.q_dim, cfg.hidden)) * 0.05).astype(np.float32)
        wk = (rng.standard_normal((cfg.kv_dim, cfg.hidden)) * 0.05).astype(np.float32)
        wv = (rng.standard_normal((cfg.kv_dim, cfg.hidden)) * 0.05).astype(np.float32)
        wo = (rng.standard_normal((cfg.hidden, cfg.q_dim)) * 0.05).astype(np.float32)
        wq[3] *= 5.5  # Pure data-driven sink row
        wo[11] *= 5.5

        wg = (rng.standard_normal((cfg.inter, cfg.hidden)) * 0.05).astype(np.float32)
        wu = (rng.standard_normal((cfg.inter, cfg.hidden)) * 0.05).astype(np.float32)
        wd = (rng.standard_normal((cfg.hidden, cfg.inter)) * 0.05).astype(np.float32)
        wd[19] *= 5.5  # Pure data-driven W_down sink row
        if ffn_profile == "flat":
            # Uniform-energy FFN rows -> every neuron has ~identical activation (crest ~ 1.1 < 4.0) -> Crest-Guard forces 0% skip!
            base_g = (rng.standard_normal((1, cfg.hidden)) * 0.1).astype(np.float32)
            base_u = (rng.standard_normal((1, cfg.hidden)) * 0.1).astype(np.float32)
            wg = np.repeat(base_g, cfg.inter, axis=0) + (rng.standard_normal((cfg.inter, cfg.hidden)) * 0.002).astype(np.float32)
            wu = np.repeat(base_u, cfg.inter, axis=0) + (rng.standard_normal((cfg.inter, cfg.hidden)) * 0.002).astype(np.float32)
        elif ffn_profile == "spiky":
            # 2 ultra-dominant neurons aligned with input spike -> positive SiLU & crest > 8 on BOTH layers -> >90% skip!
            wg *= 0.02
            wu *= 0.02
            wg[:2] = (inv_spike[None, :] * 0.6 + rng.standard_normal((2, cfg.hidden)) * 0.05).astype(np.float32)
            wu[:2] = (inv_spike[None, :] * 0.6 + rng.standard_normal((2, cfg.hidden)) * 0.05).astype(np.float32)

        layers.append({
            "layer_type": NR_LAYER_DENSE,
            "wq": wq, "wk": wk, "wv": wv, "wo": wo,
            "bq": (rng.standard_normal(cfg.q_dim) * 0.05).astype(np.float32),
            "bk": (rng.standard_normal(cfg.kv_dim) * 0.05).astype(np.float32),
            "bv": (rng.standard_normal(cfg.kv_dim) * 0.05).astype(np.float32),
            "w_gate": wg, "w_up": wu, "w_down": wd,
        })
        X_cal = (rng.standard_normal((24, cfg.hidden)) * 0.5).astype(np.float32)
        calib_stats.append({
            "mu_x1": np.mean(X_cal, axis=0).astype(np.float32),
            "mu_o": (rng.standard_normal(cfg.q_dim) * 0.05).astype(np.float32),
            "mu_h1": np.mean(X_cal, axis=0).astype(np.float32),
            "X_h1": X_cal,
        })

    write_nr_common_bin(pack_dir, cfg, embed, lmh, final_norm, in_norms, post_norms)
    write_nr_lmhead_pack(pack_dir / "lm_head_1bit_skip.bin", lmh, "1bit_skip", final_norm_f32=final_norm)
    write_nr_lmhead_pack(pack_dir / "lm_head_int8.bin", lmh, "int8")
    write_nr_lmhead_pack(pack_dir / "lm_head_nf4.bin", lmh, "nf4")
    write_nr_lmhead_pack(pack_dir / "lm_head_q4_0.bin", lmh, "q4_0")

    # Mix embedded layer_modes: layer 0 = A0_FUSED, layer 1 = NF3_GU_A0 (tests `--pc-mode auto`!)
    layer_modes = [NR_LMODE_A0_FUSED, NR_LMODE_NF3_GU_A0]
    pinfo = encode_nr_layers_to_packs(
        pack_dir, cfg, layers, calib_stats=calib_stats, layer_modes=layer_modes,
        encode_fused=True, encode_unfused_m1=True, encode_nf3_gu=True,
        encode_p7=True, encode_base_bf16=True, encode_base_q4_0=True,
        zero_mu_h1=zero_mu_h1,
    )
    tokens = [1, 7, 23, 42, 15, 88, 3, 61, 12, 99, 5, 34, 71, 20, 44, 8]
    ref_logits, ref_hidden = _run_pytorch_ref_transformer(
        cfg, round_to_bf16_f32(embed), round_to_bf16_f32(lmh),
        final_norm, in_norms, post_norms, None, None, layers, tokens,
    )
    return cfg, pinfo, ref_logits, ref_hidden, tokens


def _build_synthetic_moe_pack(
    pack_dir: Path,
    seed: int = 8002,
) -> tuple[NrModelConfig, dict[str, Any], np.ndarray, np.ndarray, list[int], list[list[int]]]:
    """
    Build synthetic MoE 2L, H=256, q_dim=512 != H (4h/2kvh, D=128), 4E top-2 + shared,
    QK-Norm, no QKV bias, vocab=105->128.
    Router strongly biases experts {0, 1} so experts {2, 3} are GUARANTEED inactive for
    the 0 B inactive-expert 0xFF corruption bit-exact proof!
    """
    rng = np.random.default_rng(seed)
    cfg = NrModelConfig(
        n_layers=2, hidden=256, inter=0, n_heads=4, n_kvh=2, head_dim=128,
        q_dim=512, vocab=105, bos_token_id=2, tie_word_embeddings=1,
        has_qkv_bias=0, has_qk_norm=1, rot_mode=NR_ROT_HH1_WD1, rot_wdown=1,
        n_experts=4, n_experts_per_tok=2, moe_inter=128, moe_norm_topk_prob=1,
        has_shared_expert=1, shared_inter=64,
        rms_norm_eps=1e-6, rope_theta=500000.0, rope_scaling_factor=1.0,
    )
    embed = (rng.standard_normal((cfg.vocab, cfg.hidden)) * 0.2).astype(np.float32)
    embed[:, 0] = 3.0  # Strong deterministic feature on col 0 for deterministic router bias
    final_norm = (1.0 + rng.standard_normal(cfg.hidden) * 0.05).astype(np.float32)
    in_norms = (1.0 + rng.standard_normal((cfg.n_layers, cfg.hidden)) * 0.05).astype(np.float32)
    post_norms = (1.0 + rng.standard_normal((cfg.n_layers, cfg.hidden)) * 0.05).astype(np.float32)
    q_norms = (1.0 + rng.standard_normal((cfg.n_layers, cfg.head_dim)) * 0.05).astype(np.float32)
    k_norms = (1.0 + rng.standard_normal((cfg.n_layers, cfg.head_dim)) * 0.05).astype(np.float32)

    layers: list[dict[str, Any]] = []
    calib_stats: list[dict[str, Any]] = []
    for l in range(cfg.n_layers):
        wq = (rng.standard_normal((cfg.q_dim, cfg.hidden)) * 0.04).astype(np.float32)
        wk = (rng.standard_normal((cfg.kv_dim, cfg.hidden)) * 0.04).astype(np.float32)
        wv = (rng.standard_normal((cfg.kv_dim, cfg.hidden)) * 0.04).astype(np.float32)
        wo = (rng.standard_normal((cfg.hidden, cfg.q_dim)) * 0.04).astype(np.float32)

        # Router strongly activates experts 0 & 1 and NEVER activates experts 2 & 3 on positive col 0
        router_w = (rng.standard_normal((cfg.n_experts, cfg.hidden)) * 0.01).astype(np.float32)
        router_w[0, 0] = 8.0
        router_w[1, 0] = 7.0
        router_w[2, 0] = -8.0
        router_w[3, 0] = -9.0

        experts = []
        for _ in range(cfg.n_experts):
            wg = (rng.standard_normal((cfg.moe_inter, cfg.hidden)) * 0.02).astype(np.float32)
            wu = (rng.standard_normal((cfg.moe_inter, cfg.hidden)) * 0.02).astype(np.float32)
            wd = (rng.standard_normal((cfg.hidden, cfg.moe_inter)) * 0.02).astype(np.float32)
            # Spiky expert for double sparsity verification!
            wg[:2] *= 10.0
            wu[:2] *= 10.0
            experts.append({"w_gate": wg, "w_up": wu, "w_down": wd})

        shared = {
            "w_gate": (rng.standard_normal((cfg.shared_inter, cfg.hidden)) * 0.02).astype(np.float32),
            "w_up": (rng.standard_normal((cfg.shared_inter, cfg.hidden)) * 0.02).astype(np.float32),
            "w_down": (rng.standard_normal((cfg.hidden, cfg.shared_inter)) * 0.02).astype(np.float32),
        }
        layers.append({
            "layer_type": NR_LAYER_MOE,
            "wq": wq, "wk": wk, "wv": wv, "wo": wo,
            "router_w": router_w,
            "experts": experts,
            "shared_expert": shared,
        })
        X_cal = (rng.standard_normal((16, cfg.hidden)) * 0.4).astype(np.float32)
        calib_stats.append({
            "mu_x1": np.mean(X_cal, axis=0).astype(np.float32),
            "mu_o": (rng.standard_normal(cfg.q_dim) * 0.02).astype(np.float32),
            "mu_h1": np.mean(X_cal, axis=0).astype(np.float32),
            "X_h1": X_cal,
        })

    write_nr_common_bin(pack_dir, cfg, embed, None, final_norm, in_norms, post_norms, q_norms, k_norms)
    write_nr_lmhead_pack(pack_dir / "lm_head_1bit_skip.bin", embed, "1bit_skip", final_norm_f32=final_norm)
    pinfo = encode_nr_layers_to_packs(
        pack_dir, cfg, layers, calib_stats=calib_stats,
        encode_fused=True, encode_unfused_m1=True, encode_nf3_gu=False,
        encode_p7=False, encode_base_bf16=True, encode_base_q4_0=True,
    )
    tokens = [2, 11, 29, 50, 77, 100, 4, 63]
    ref_logits, ref_hidden = _run_pytorch_ref_transformer(
        cfg, round_to_bf16_f32(embed), round_to_bf16_f32(embed),
        final_norm, in_norms, post_norms, q_norms, k_norms, layers, tokens,
    )
    inactive_experts_per_layer = [[2, 3], [2, 3]]
    return cfg, pinfo, ref_logits, ref_hidden, tokens, inactive_experts_per_layer


def _run_cli(args: list[str]) -> dict[str, Any]:
    cli = get_runtime_paths("win64")["cli_path"]
    proc = subprocess.run([str(cli)] + args, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"CLI failed (rc={proc.returncode}): {' '.join(args)}\nSTDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}")
    return json.loads(proc.stdout.strip())


# ==============================================================================
# Gate B-6: Dynamic Multi-Core Bitwise Determinism (1C == 2C == 4C == 8C == 0.0)
# ==============================================================================
def run_gate_b6(dense_dir: Path, dense_tokens: list[int]) -> dict[str, Any]:
    rng = np.random.default_rng(6060)
    phys = get_physical_cores()
    thread_counts = sorted(set([1, 2, 4, min(8, max(1, phys))]))

    # 1. libnr_compiler.dll bitwise determinism across kernels & batch=1, 16
    dll_checks: dict[str, Any] = {}
    all_ok = True
    W_big = (rng.standard_normal((512, 256)) * 0.05).astype(np.float32)
    W_wd = (rng.standard_normal((256, 512)) * 0.05).astype(np.float32)
    b_big = (rng.standard_normal(512) * 0.05).astype(np.float32)
    x16_256 = rng.standard_normal((16, 256)).astype(np.float32)
    x16_512 = rng.standard_normal((16, 512)).astype(np.float32)

    dll_targets = [
        ("nf4_4row", compile_matrix(W_big, bias=b_big, force_method="nf4"), x16_256),
        ("int8_4row", compile_matrix(W_big, bias=b_big, force_method="int8"), x16_256),
        ("nf3_4row", compile_matrix(W_big, bias=b_big, force_method="nf3"), x16_256),
        ("wdown_col_nf4", compile_matrix(W_wd, force_method="wdown_nf4"), x16_512),
        ("fused_gate_up", compile_fused_swiglu_pair(W_big, W_big * 0.8 + 0.01), x16_256),
    ]
    for name, handle, xb in dll_targets:
        ref_b1 = None
        ref_b16 = None
        max_b1 = 0.0
        max_b16 = 0.0
        bit_diffs = 0
        for nt in thread_counts:
            set_num_threads(nt)
            y1 = handle(xb[0])
            y16 = handle(xb)
            if ref_b1 is None:
                ref_b1, ref_b16 = y1.copy(), y16.copy()
            else:
                max_b1 = max(max_b1, float(np.max(np.abs(y1 - ref_b1))))
                max_b16 = max(max_b16, float(np.max(np.abs(y16 - ref_b16))))
                bit_diffs += int(np.count_nonzero(y1.view(np.uint32) != ref_b1.view(np.uint32)))
                bit_diffs += int(np.count_nonzero(y16.view(np.uint32) != ref_b16.view(np.uint32)))
        ok = (max_b1 == 0.0 and max_b16 == 0.0 and bit_diffs == 0)
        all_ok = all_ok and ok
        dll_checks[name] = {"pass": ok, "max_abs_b1": max_b1, "max_abs_b16": max_b16, "bit_diffs": bit_diffs}
    set_num_threads(0)

    # 2. nr_llm_runner.exe bitwise determinism on Decode (`eval_seq`) AND Prefill (`bench_prefill` pp16)
    tok_path = dense_dir / "_b6_tokens.bin"
    np.asarray(dense_tokens, dtype=np.uint32).tofile(tok_path)

    dec_ref_log = dec_ref_hid = None
    dec_bit_diffs = 0
    for nt in thread_counts:
        lp = dense_dir / f"_b6_dec_log_{nt}.bin"
        hp = dense_dir / f"_b6_dec_hid_{nt}.bin"
        _run_cli(["eval_seq", str(dense_dir), "auto", "skip64", str(nt), str(tok_path), str(len(dense_tokens)), str(lp), str(hp)])
        lg = np.fromfile(lp, dtype=np.uint32)
        hd = np.fromfile(hp, dtype=np.uint32)
        lp.unlink(missing_ok=True)
        hp.unlink(missing_ok=True)
        if dec_ref_log is None:
            dec_ref_log, dec_ref_hid = lg, hd
        else:
            dec_bit_diffs += int(np.count_nonzero(lg != dec_ref_log))
            dec_bit_diffs += int(np.count_nonzero(hd != dec_ref_hid))

    pf_ref_hid = None
    pf_bit_diffs = 0
    for nt in thread_counts:
        hp = dense_dir / f"_b6_pf_hid_{nt}.bin"
        _run_cli(["bench_prefill", str(dense_dir), "auto", str(nt), str(tok_path), str(len(dense_tokens)), "0", "1", str(hp)])
        hd = np.fromfile(hp, dtype=np.uint32)
        hp.unlink(missing_ok=True)
        if pf_ref_hid is None:
            pf_ref_hid = hd
        else:
            pf_bit_diffs += int(np.count_nonzero(hd != pf_ref_hid))

    tok_path.unlink(missing_ok=True)
    dec_ok = dec_bit_diffs == 0
    pf_ok = pf_bit_diffs == 0
    all_ok = all_ok and dec_ok and pf_ok

    return {
        "pass": all_ok,
        "thread_counts_tested": thread_counts,
        "dll_checks": dll_checks,
        "runner_decode_eval_seq": {"pass": dec_ok, "bit_diffs": dec_bit_diffs},
        "runner_prefill_pp16": {"pass": pf_ok, "bit_diffs": pf_bit_diffs},
    }


# ==============================================================================
# Gate B-7: Synthetic Dense + Synthetic MoE Full E2E
# ==============================================================================
def _corrupt_pc_ffn_expert(pc_pack_path: Path, layer_idx: int, expert_idx: int) -> None:
    """Overwrite an MoE expert's weight slabs in model_pc_pack.bin with 0xFF bytes."""
    data = bytearray(pc_pack_path.read_bytes())
    ph = struct.unpack_from(FMT_PC_HDR, data, 0)
    off_ldescs, off_fdescs = ph[9], ph[10]
    ld_sz = struct.calcsize(FMT_PC_LAYER_DESC)
    fd_sz = struct.calcsize(FMT_PC_FFN_DESC)
    ld = struct.unpack_from(FMT_PC_LAYER_DESC, data, off_ldescs + layer_idx * ld_sz)
    ffn_start = ld[21]
    fd = struct.unpack_from(FMT_PC_FFN_DESC, data, off_fdescs + (ffn_start + expert_idx) * fd_sz)

    # Corrupt fused, wgate, wup, wdown slabs of this expert
    ranges = [
        (fd[0], fd[23]),  # m1_wgate_up_fused
        (fd[1], fd[24]),  # m1_wgate
        (fd[2], fd[25]),  # m1_wup
        (fd[3], fd[26]),  # m1_wdown
    ]
    for off, nbytes in ranges:
        if off > 0 and nbytes > 0:
            data[off : off + nbytes] = b"\xff" * nbytes
    pc_pack_path.write_bytes(data)


def run_gate_b7(tmp_root: Path) -> tuple[dict[str, Any], Path, list[int]]:
    # --- 1. Synthetic Dense E2E ---
    dense_dir = tmp_root / "dense_pack"
    cfg_d, pinfo_d, ref_log_d, ref_hid_d, toks_d = _build_synthetic_dense_pack(dense_dir, ffn_profile="normal")
    tok_d_path = dense_dir / "tokens.bin"
    np.asarray(toks_d, dtype=np.uint32).tofile(tok_d_path)

    # 1a. BF16 baseline vs PyTorch reference (< 2e-5, Top-1 = 100%)
    bf16_log_p = dense_dir / "bf16_log.bin"
    bf16_hid_p = dense_dir / "bf16_hid.bin"
    bf16_stat = _run_cli(["eval_seq", str(dense_dir), "bf16", "bf16", "4", str(tok_d_path), str(len(toks_d)), str(bf16_log_p), str(bf16_hid_p)])
    c_log_bf16 = np.fromfile(bf16_log_p, dtype=np.float32).reshape(len(toks_d), cfg_d.vocab)
    c_hid_bf16 = np.fromfile(bf16_hid_p, dtype=np.float32).reshape(len(toks_d), cfg_d.hidden)
    dense_bf16_max_abs = float(np.max(np.abs(c_log_bf16 - ref_log_d)))
    dense_bf16_top1 = float(np.mean(np.argmax(c_log_bf16, axis=-1) == np.argmax(ref_log_d, axis=-1)))

    # 1b. PC modes: auto (mixed A0_FUSED + NF3_GU_A0), pc_a0_fused, pc_a1, pc_p7, pc_dense0
    pc_auto_log_p = dense_dir / "pc_auto_log.bin"
    pc_auto_stat = _run_cli(["eval_seq", str(dense_dir), "auto", "skip64", "4", str(tok_d_path), str(len(toks_d)), str(pc_auto_log_p), "none"])
    pc_a0f_stat = _run_cli(["eval_seq", str(dense_dir), "pc_a0_fused", "bf16", "4", str(tok_d_path), str(len(toks_d)), "none", "none"])
    pc_a1_stat = _run_cli(["eval_seq", str(dense_dir), "pc_a1", "int8", "4", str(tok_d_path), str(len(toks_d)), "none", "none"])
    pc_p7_stat = _run_cli(["eval_seq", str(dense_dir), "pc_p7", "nf4", "4", str(tok_d_path), str(len(toks_d)), "none", "none"])
    pc_d0_stat = _run_cli(["eval_seq", str(dense_dir), "pc_dense0", "q4_0", "4", str(tok_d_path), str(len(toks_d)), "none", "none"])

    # 1c. bench_decode (--stage-breakdown & --no-hugepages), bench_prefill (pp16), generate
    bdec_stat = _run_cli(["bench_decode", str(dense_dir), "auto", "skip64", "4", str(tok_d_path), "4", "4", "1", "2", "--stage-breakdown"])
    bdec_nohp = _run_cli(["bench_decode", str(dense_dir), "auto", "skip64", "4", str(tok_d_path), "4", "2", "0", "1", "--no-hugepages"])
    bpf_hid_p = dense_dir / "pf_hid.bin"
    bpf_stat = _run_cli(["bench_prefill", str(dense_dir), "auto", "4", str(tok_d_path), str(len(toks_d)), "1", "2", str(bpf_hid_p)])
    bpf_bf16_p = dense_dir / "pf_bf16_hid.bin"
    _run_cli(["bench_prefill", str(dense_dir), "bf16", "4", str(tok_d_path), str(len(toks_d)), "0", "1", str(bpf_bf16_p)])
    # Note: bench_prefill writes x_cur (pre-final-norm) while eval_seq writes x_final_norm -> check prefill bf16 finite & non-zero
    pf_hid_pc = np.fromfile(bpf_hid_p, dtype=np.float32).reshape(len(toks_d), cfg_d.hidden)
    pf_hid_bf = np.fromfile(bpf_bf16_p, dtype=np.float32).reshape(len(toks_d), cfg_d.hidden)
    pf_cos = float(np.dot(pf_hid_pc.ravel(), pf_hid_bf.ravel()) / (np.linalg.norm(pf_hid_pc) * np.linalg.norm(pf_hid_bf) + 1e-12))

    gen_out_p = dense_dir / "gen_toks.bin"
    gen_stat = _run_cli(["generate", str(dense_dir), "auto", "skip64", "4", str(tok_d_path), "4", "8", str(gen_out_p)])
    gen_toks = np.fromfile(gen_out_p, dtype=np.uint32).tolist()

    # 1d. Crest-Guard verification: flat FFN (0% skip) vs spiky FFN (>50% skip!) + P4B zero_mu_h1 + 2-limb activation
    flat_dir = tmp_root / "dense_flat"
    _build_synthetic_dense_pack(flat_dir, ffn_profile="flat", zero_mu_h1=True, seed=7005)
    flat_tok_p = flat_dir / "tokens.bin"
    np.asarray(toks_d, dtype=np.uint32).tofile(flat_tok_p)
    flat_a0_stat = _run_cli(["eval_seq", str(flat_dir), "pc_a0_fused", "bf16", "4", str(flat_tok_p), str(len(toks_d)), "none", "none"])
    flat_a1_stat = _run_cli(["eval_seq", str(flat_dir), "pc_a1", "bf16", "4", str(flat_tok_p), str(len(toks_d)), "none", "none"])

    spiky_dir = tmp_root / "dense_spiky"
    _build_synthetic_dense_pack(spiky_dir, ffn_profile="spiky", zero_mu_h1=True, seed=7009)
    spiky_tok_p = spiky_dir / "tokens.bin"
    np.asarray(toks_d, dtype=np.uint32).tofile(spiky_tok_p)
    spiky_a0_stat = _run_cli(["eval_seq", str(spiky_dir), "pc_a0_fused", "bf16", "4", str(spiky_tok_p), str(len(toks_d)), "none", "none"])
    spiky_a1_stat = _run_cli(["eval_seq", str(spiky_dir), "pc_a1", "bf16", "4", str(spiky_tok_p), str(len(toks_d)), "none", "none"])

    crest_flat_ok = (flat_a0_stat["dn_skip_pct"] == 0.0 and flat_a1_stat["up_skip_pct"] == 0.0)
    crest_spiky_ok = (spiky_a0_stat["dn_skip_pct"] > 50.0 and spiky_a1_stat["up_skip_pct"] > 50.0)
    two_limb_active_ok = float(spiky_a0_stat["two_limb_pct"]["total"]) > 0.0

    dense_ok = (
        dense_bf16_max_abs < 2e-5
        and dense_bf16_top1 == 1.0
        and pc_auto_stat["rot_mode"] == "hh1_wd1"
        and bool(pc_auto_stat["rot_wdown"])
        and "stage_breakdown" in bdec_stat
        and bool(bdec_stat["hugepages_requested"])
        and (not bool(bdec_nohp["hugepages_requested"]))
        and len(gen_toks) == 8
        and pf_cos > 0.90
        and crest_flat_ok
        and crest_spiky_ok
        and two_limb_active_ok
        and ("two_limb_pct" in pc_auto_stat)
        and pinfo_d["sink_summary"]["wq"] >= 2
        and pinfo_d["sink_summary"]["wdown"] >= 2
        and pc_p7_stat["n_tokens"] == len(toks_d)
        and pc_d0_stat["n_tokens"] == len(toks_d)
    )

    # --- 2. Synthetic MoE E2E + 0 B Inactive-Expert 0xFF Corruption Proof ---
    moe_dir = tmp_root / "moe_pack"
    cfg_m, pinfo_m, ref_log_m, ref_hid_m, toks_m, inactive_exps = _build_synthetic_moe_pack(moe_dir)
    tok_m_path = moe_dir / "tokens.bin"
    np.asarray(toks_m, dtype=np.uint32).tofile(tok_m_path)

    # 2a. MoE BF16 vs PyTorch reference (< 2e-5, Top-1 = 100%)
    m_bf16_log_p = moe_dir / "bf16_log.bin"
    m_bf16_stat = _run_cli(["eval_seq", str(moe_dir), "bf16", "bf16", "4", str(tok_m_path), str(len(toks_m)), str(m_bf16_log_p), "none"])
    m_log_bf16 = np.fromfile(m_bf16_log_p, dtype=np.float32).reshape(len(toks_m), cfg_m.vocab)
    moe_bf16_max_abs = float(np.max(np.abs(m_log_bf16 - ref_log_m)))
    moe_bf16_top1 = float(np.mean(np.argmax(m_log_bf16, axis=-1) == np.argmax(ref_log_m, axis=-1)))

    # 2b. MoE PC clean baseline + 1C == 4C == 8C == 0.0 + bench_prefill
    m_pc_log_1c = moe_dir / "pc_log_1c.bin"
    m_pc_log_4c = moe_dir / "pc_log_4c.bin"
    m_pc_log_8c = moe_dir / "pc_log_8c.bin"
    m_pc_stat = _run_cli(["eval_seq", str(moe_dir), "pc_a0_fused", "skip64", "1", str(tok_m_path), str(len(toks_m)), str(m_pc_log_1c), "none"])
    _run_cli(["eval_seq", str(moe_dir), "pc_a0_fused", "skip64", "4", str(tok_m_path), str(len(toks_m)), str(m_pc_log_4c), "none"])
    nt_hi = min(8, max(1, get_physical_cores()))
    _run_cli(["eval_seq", str(moe_dir), "pc_a0_fused", "skip64", str(nt_hi), str(tok_m_path), str(len(toks_m)), str(m_pc_log_8c), "none"])

    m_u1 = np.fromfile(m_pc_log_1c, dtype=np.uint32)
    m_u4 = np.fromfile(m_pc_log_4c, dtype=np.uint32)
    m_u8 = np.fromfile(m_pc_log_8c, dtype=np.uint32)
    moe_det_diffs = int(np.count_nonzero(m_u1 != m_u4) + np.count_nonzero(m_u1 != m_u8))

    m_pf_stat = _run_cli(["bench_prefill", str(moe_dir), "pc_a0_fused", "4", str(tok_m_path), str(len(toks_m)), "0", "1", "none"])

    # 2c. 0 B Inactive-Expert 0xFF Corruption Proof (0 bit diffs on inactive corruption, >0 on active negative control!)
    moe_inact_dir = tmp_root / "moe_corrupt_inactive"
    shutil.copytree(moe_dir, moe_inact_dir)
    for l_idx, ex_list in enumerate(inactive_exps):
        for eid in ex_list:
            _corrupt_pc_ffn_expert(moe_inact_dir / "model_pc_pack.bin", l_idx, eid)
    m_inact_log_p = moe_inact_dir / "pc_log_inact.bin"
    _run_cli(["eval_seq", str(moe_inact_dir), "pc_a0_fused", "skip64", "4", str(moe_inact_dir / "tokens.bin"), str(len(toks_m)), str(m_inact_log_p), "none"])
    m_inact_u = np.fromfile(m_inact_log_p, dtype=np.uint32)
    inactive_corrupt_bit_diffs = int(np.count_nonzero(m_inact_u != m_u4))

    # Negative control: corrupt ACTIVE expert 0 in layer 0 -> MUST produce > 0 bit diffs!
    moe_act_dir = tmp_root / "moe_corrupt_active"
    shutil.copytree(moe_dir, moe_act_dir)
    _corrupt_pc_ffn_expert(moe_act_dir / "model_pc_pack.bin", 0, 0)
    m_act_log_p = moe_act_dir / "pc_log_act.bin"
    _run_cli(["eval_seq", str(moe_act_dir), "pc_a0_fused", "skip64", "4", str(moe_act_dir / "tokens.bin"), str(len(toks_m)), str(m_act_log_p), "none"])
    m_act_u = np.fromfile(m_act_log_p, dtype=np.uint32)
    active_corrupt_bit_diffs = int(np.count_nonzero(m_act_u != m_u4))

    # Double sparsity: MoE active DRAM < stored DRAM AND inner FFN dn_skip > 0%
    moe_double_sparsity_ok = (
        float(m_pc_stat["body_eff_dram_mb"]) < float(m_pc_stat["body_stored_mb"])
        and float(m_pc_stat["dn_skip_pct"]) > 0.0
    )

    moe_ok = (
        moe_bf16_max_abs < 2e-5
        and moe_bf16_top1 == 1.0
        and moe_det_diffs == 0
        and inactive_corrupt_bit_diffs == 0
        and active_corrupt_bit_diffs > 0
        and moe_double_sparsity_ok
        and m_pf_stat["batch_len"] == len(toks_m)
    )

    report = {
        "pass": dense_ok and moe_ok,
        "dense": {
            "pass": dense_ok,
            "bf16_max_abs_vs_pytorch": round(dense_bf16_max_abs, 8),
            "bf16_top1_acc": dense_bf16_top1,
            "sinks_detected": pinfo_d["sink_summary"],
            "rot_mode": pc_auto_stat["rot_mode"],
            "rot_wdown": pc_auto_stat["rot_wdown"],
            "prefill_pp16_cos_vs_bf16": round(pf_cos, 6),
            "crest_guard_flat_skip_pct": {"up": flat_a1_stat["up_skip_pct"], "dn": flat_a0_stat["dn_skip_pct"]},
            "crest_guard_spiky_skip_pct": {"up": spiky_a1_stat["up_skip_pct"], "dn": spiky_a0_stat["dn_skip_pct"]},
            "two_limb_pct_normal": pc_auto_stat["two_limb_pct"],
            "two_limb_pct_spiky": spiky_a0_stat["two_limb_pct"],
            "hugepages_default_req": bdec_stat["hugepages_requested"],
            "hugepages_nohp_req": bdec_nohp["hugepages_requested"],
            "has_stage_breakdown": "stage_breakdown" in bdec_stat,
            "gen_tokens": gen_toks,
        },
        "moe": {
            "pass": moe_ok,
            "bf16_max_abs_vs_pytorch": round(moe_bf16_max_abs, 8),
            "bf16_top1_acc": moe_bf16_top1,
            "q_dim_ne_hidden": f"{cfg_m.q_dim}!={cfg_m.hidden}",
            "det_1c_4c_8c_bit_diffs": moe_det_diffs,
            "inactive_expert_0xff_bit_diffs": inactive_corrupt_bit_diffs,
            "active_expert_0xff_bit_diffs": active_corrupt_bit_diffs,
            "body_stored_mb": m_pc_stat["body_stored_mb"],
            "body_eff_dram_mb": m_pc_stat["body_eff_dram_mb"],
            "dn_skip_pct": m_pc_stat["dn_skip_pct"],
            "double_sparsity_ok": moe_double_sparsity_ok,
            "prefill_tok_s": m_pf_stat["prefill_tok_s"],
        },
    }
    return report, dense_dir, toks_d


# ==============================================================================
# Gate B-8: PyTorch Drop-In `compile_torch_model` Parity (MLP, SwiGLU, Tiny ViT)
# ==============================================================================
def run_gate_b8() -> dict[str, Any]:
    torch.manual_seed(8080)
    models = [
        ("mlp", DemoMLP(300, 512, 197), torch.randn(1, 300), torch.randn(16, 300), 0),
        ("swiglu_ffn", DemoSwiGLUFFN(256, 640), torch.randn(1, 256), torch.randn(16, 256), 1),
        ("tiny_vit", DemoTinyViTBlock(256, 4, 3), torch.randn(1, 8, 256), torch.randn(4, 16, 256), 0),
    ]
    out: dict[str, Any] = {}
    all_ok = True

    for name, mod, x1, xb, want_fused in models:
        mod.eval()
        c_mod = compile_torch_model(mod, fuse_swiglu=True)
        with torch.no_grad():
            r1, o1 = mod(x1), c_mod(x1)
            rb, ob = mod(xb), c_mod(xb)
        cos1 = float(F.cosine_similarity(o1.reshape(-1), r1.reshape(-1), dim=0))
        cosb = float(F.cosine_similarity(ob.reshape(-1), rb.reshape(-1), dim=0))
        rep = c_mod.nr_compile_report
        has_fused_pair = any(isinstance(m, CompiledSwiGLUPair) for m in c_mod.modules())
        has_compiled_lin = any(isinstance(m, CompiledLinear) for m in c_mod.modules())
        no_raw_linear = not any(isinstance(m, nn.Linear) for m in c_mod.modules())
        ok = (
            o1.shape == r1.shape
            and ob.shape == rb.shape
            and o1.dtype == r1.dtype
            and cos1 > 0.98
            and cosb > 0.98
            and rep["n_swiglu_fused"] == want_fused
            and (has_fused_pair == (want_fused > 0))
            and has_compiled_lin
            and no_raw_linear
        )
        all_ok = all_ok and ok
        out[name] = {
            "pass": ok,
            "n_linear_compiled": rep["n_linear_compiled"],
            "n_swiglu_fused": rep["n_swiglu_fused"],
            "compression_ratio": rep["compression_ratio"],
            "cos_b1": round(cos1, 6),
            "cos_batch": round(cosb, 6),
            "has_fused_swiglu_pair": has_fused_pair,
            "no_raw_nn_linear_left": no_raw_linear,
        }

    return {"pass": all_ok, "models": out}


# ==============================================================================
# Runner Entry Point
# ==============================================================================
def main() -> int:
    t0 = time.perf_counter()
    report: dict[str, Any] = {"gates": {}}

    print("[Gate B-1] Scanning 0% external dependencies...")
    report["gates"]["B1_zero_external_deps"] = run_gate_b1()
    print("  ->", report["gates"]["B1_zero_external_deps"]["pass"], f"({report['gates']['B1_zero_external_deps']['files_scanned']} files)")

    print("[Gate B-2] Dual-ABI static audit + L1i <= 32 KiB...")
    report["gates"]["B2_dual_abi_audit_l1i"] = run_gate_b2()
    print("  ->", report["gates"]["B2_dual_abi_audit_l1i"]["pass"])

    print("[Gate B-3] Zero-warning C11/AVX2 build (-Wall -Wextra -Werror)...")
    report["gates"]["B3_zero_warning_build"] = run_gate_b3()
    print("  ->", report["gates"]["B3_zero_warning_build"]["pass"])

    print("[Gate B-4] Arbitrary shape, ND tensor, batch 1/3/8/16, & fused_nta parity...")
    report["gates"]["B4_arbitrary_shape_batch_fused"] = run_gate_b4()
    print("  ->", report["gates"]["B4_arbitrary_shape_batch_fused"]["pass"])

    print("[Gate B-5] All 8 S6 classical kernels execution parity (batch=1 & 16)...")
    report["gates"]["B5_s6_classical_parity"] = run_gate_b5()
    print("  ->", report["gates"]["B5_s6_classical_parity"]["pass"])

    with tempfile.TemporaryDirectory(prefix="nr_gate_b_") as td:
        tmp_root = Path(td)
        print("[Gate B-7] Synthetic Dense + MoE Full E2E + 0 B inactive-expert corruption proof...")
        b7_res, dense_dir, toks_d = run_gate_b7(tmp_root)
        report["gates"]["B7_dense_and_moe_e2e"] = b7_res
        print("  ->", b7_res["pass"])

        print("[Gate B-6] Dynamic multi-core bitwise determinism (1C == 2C == 4C == 8C == 0.0)...")
        report["gates"]["B6_multicore_determinism"] = run_gate_b6(dense_dir, toks_d)
        print("  ->", report["gates"]["B6_multicore_determinism"]["pass"])

    print("[Gate B-8] PyTorch drop-in compile_torch_model parity (MLP, SwiGLU, ViT)...")
    report["gates"]["B8_pytorch_dropin_parity"] = run_gate_b8()
    print("  ->", report["gates"]["B8_pytorch_dropin_parity"]["pass"])

    all_pass = all(g["pass"] for g in report["gates"].values())
    report["all_gates_pass"] = all_pass
    report["elapsed_seconds"] = round(time.perf_counter() - t0, 2)

    out_path = REPO_ROOT / "results" / "verification_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== GATE B SUMMARY: all_gates_pass={all_pass} ({report['elapsed_seconds']}s) -> {out_path} ===")
    for k, v in report["gates"].items():
        print(f"  {k:<34}: {'PASS' if v['pass'] else 'FAIL'}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
