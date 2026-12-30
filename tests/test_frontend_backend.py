"""
Stage 1 Verification Suite for Standalone CPU Non-Restoring Compiler (noramm/).

Verifies ALL Stage 1 gates:
  1. 0% External Dependency Check (AST + raw-text regex over every source file in noramm/)
  2. Hardware-Independent Frontend Check (zero backend/x86/AVX2 imports inside frontend/)
  3. Dual-ABI Audit Gate (18/18 Core GEMV+GEMM CLEAN on Win64 & SysV, <= 32 KiB L1i, max_stack <= 504 B,
     plus 8/8 S6 classical kernels CLEAN on Win64 & SysV, plus C11 header _Static_assert compile check!)
  4. Unit Smoke Tests:
     - hw_profile.detect_hardware_profile() & BackendRegistry auto-selection (+ AVX-512/ARM64 plugin slots)
     - primitives: hh1_wd1 orthogonality < 1e-14 for B=1,2,7,12; arbitrary shape padding/slicing;
       all binary weight slab encoders
     - analyzer + 6-way classifier on 10 diverse synthetic matrices (10/10 = 100% classification hit rate!)
     - A-5b 2-Fold CV Positive-Clamped MCKP allocator
"""

from __future__ import annotations

import ast
import ctypes
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
COMPILER_DIR = REPO_ROOT / 'noramm'
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from noramm.backend import BackendRegistry
from noramm.backend.x86_64_avx2.builder import (
    _make_representative_s6_matrices,
    build_and_audit_stage1,
)
from noramm.backend.x86_64_avx2.classical_s6 import CLASSICAL_S6_KERNELS
from noramm.core.audit import L1I_BYTES, PROD_STACK_LIMIT_BYTES
from noramm.core.hw_profile import detect_hardware_profile
from noramm.core.primitives import (
    apply_transform_rows,
    bf16_to_f32,
    dequant_base_q4_0,
    encode_base_bf16,
    encode_base_f32,
    encode_base_q4_0,
    encode_fused_wgate_wup_nf4_u8rel_4row,
    encode_int8_u8rel_4row,
    encode_lmhead_1bit_32row,
    encode_nf3_u8rel_4row_from_weights,
    encode_nf4_u8rel_1row,
    encode_nf4_u8rel_4row,
    encode_wdown_col_nf3_u8rel,
    encode_wdown_col_nf4_u8rel,
    pad_bias_1d,
    pad_matrix_2d,
    pad_vector_1d,
    round_to_bf16_u16,
    slice_output_1d,
    verify_orthogonality,
)
from noramm.frontend import (
    LayerPrecisionCandidate,
    allocate_mixed_precision_mckp,
    analyze_matrix,
    classify_fused_pair,
    classify_matrix,
)

# Forbidden external tokens built dynamically so this test file itself stays 100% clean
_FORBIDDEN_MODULES = (
    "cpu." + "engine",
    "cpu." + "fullmodel",
    "cpu." + "scale",
    "cpu." + "demo",
    "cpu." + "probes_step3a",
    "cpu/" + "engine",
    "cpu/" + "fullmodel",
    "cpu/" + "scale",
    "cpu/" + "demo",
    "cpu/" + "probes_step3a",
    "exp" + "1",
    "exp" + "2",
    "exp" + "3",
    "experi" + "ment",
    "dont_" + "read",
)


def check_zero_external_dependencies() -> dict:
    """Gate 1: AST + regex check over all .py/.h files in noramm/."""
    checked = 0
    violations: list[str] = []
    frontend_violations: list[str] = []

    for path in sorted(COMPILER_DIR.rglob("*")):
        if path.is_dir():
            continue
        if path.suffix not in (".py", ".h", ".c"):
            continue
        if "build" in path.parts:
            continue
        checked += 1
        text = path.read_text(encoding="utf-8")

        # Regex scan across raw file text
        for tok in _FORBIDDEN_MODULES:
            if re.search(rf"(?<![a-zA-Z0-9_]){re.escape(tok)}(?![a-zA-Z0-9_])", text, re.IGNORECASE):
                violations.append(f"{path.relative_to(COMPILER_DIR)}: forbidden ref '{tok}'")

        if path.suffix == ".py":
            tree = ast.parse(text, filename=str(path))
            is_frontend = "frontend" in path.relative_to(COMPILER_DIR).parts
            for node in ast.walk(tree):
                mod_names: list[str] = []
                if isinstance(node, ast.Import):
                    mod_names.extend(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    mod_names.append(node.module)
                for mod in mod_names:
                    for tok in _FORBIDDEN_MODULES:
                        if tok.replace("/", ".") in mod:
                            violations.append(f"{path.relative_to(COMPILER_DIR)}: forbidden import '{mod}'")
                    if is_frontend and ("backend" in mod or "avx" in mod or "x86" in mod or "arm64" in mod):
                        frontend_violations.append(f"{path.relative_to(COMPILER_DIR)}: backend import '{mod}'")

    assert not violations, f"External dependency violations: {violations}"
    assert not frontend_violations, f"Frontend hardware-independence violations: {frontend_violations}"
    return {
        "files_checked": checked,
        "external_dep_violations": len(violations),
        "frontend_hw_violations": len(frontend_violations),
        "pass": True,
    }


def check_c11_header_static_asserts(header_path: Path) -> bool:
    """Compile a tiny C11 unit including compiler_kernels.h to verify all _Static_assert offsets/sizes."""
    with tempfile.TemporaryDirectory(prefix="nr_hdr_") as td:
        c_file = Path(td) / "check_hdr.c"
        o_file = Path(td) / "check_hdr.o"
        c_file.write_text(f'#include "{header_path.as_posix()}"\nint nr_hdr_ok(void) {{ return 1; }}\n', encoding="utf-8")
        proc = subprocess.run(
            ["gcc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-c", str(c_file), "-o", str(o_file)],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"C11 header check failed:\n{proc.stderr}"
    return True


def check_hw_profile_and_backends() -> dict:
    hw = detect_hardware_profile()
    assert hw.physical_cores >= 1
    assert hw.wdown_chunks >= max(16, hw.physical_cores)
    assert hw.l1i_bytes >= 16 * 1024
    assert hw.abi in ("win64", "sysv", "aapcs64")

    backends = BackendRegistry.list_backends()
    b_names = {b["name"] for b in backends}
    assert {"x86_64_avx2", "x86_64_avx512", "arm64_neon"}.issubset(b_names)

    selected = BackendRegistry.select_for_hardware(hw)
    assert selected.name == "x86_64_avx2"
    return {
        "hw": hw.to_dict(),
        "registered_backends": sorted(b_names),
        "selected_backend": selected.name,
    }


def check_primitives() -> dict:
    # 1. Orthogonality of blk128 & hh1_wd1 for B = 1, 2, 7, 12 (< 1e-14!)
    ortho_errs = {}
    for B in (1, 2, 7, 12):
        N = 128 * B
        res = verify_orthogonality(N, kinds=("blk128", "hh1_wd1"))
        for k, v in res.items():
            assert v["pass"], f"Orthogonality failed for {k} B={B}: {v}"
            ortho_errs[f"{k}_B{B}"] = max(v["max_abs_RtR_minus_I"], v["max_abs_inv_err"])

    # 2. Arbitrary shape auto-padding & zero-error output slicing
    rng = np.random.default_rng(42)
    W_odd = rng.standard_normal((37, 513)).astype(np.float32)
    b_odd = rng.standard_normal(37).astype(np.float32)
    x_odd = rng.standard_normal(513).astype(np.float32)
    W_pad, sm = pad_matrix_2d(W_odd, align_m=4, align_n=128)
    b_pad, _ = pad_bias_1d(b_odd, align_m=4, pad_m=sm["pad_m"])
    x_pad = pad_vector_1d(x_odd, sm["pad_n"])
    assert (sm["orig_m"], sm["orig_n"], sm["pad_m"], sm["pad_n"]) == (37, 513, 40, 640)
    y_ref = W_odd @ x_odd + b_odd
    y_pad = W_pad @ x_pad + b_pad
    y_sliced = slice_output_1d(y_pad, sm["orig_m"])
    pad_err = float(np.max(np.abs(y_sliced - y_ref)))
    assert pad_err < 1e-5, f"Padding error {pad_err}"

    # 3. Smoke-test ALL binary slab encoders
    W = rng.standard_normal((32, 256)).astype(np.float32)
    W2 = rng.standard_normal((32, 256)).astype(np.float32)
    W_rot = apply_transform_rows(W, "hh1_wd1")
    W2_rot = apply_transform_rows(W2, "hh1_wd1")
    b_i8 = encode_int8_u8rel_4row(W_rot)
    b_nf4_4 = encode_nf4_u8rel_4row(W_rot)
    b_nf3_4 = encode_nf3_u8rel_4row_from_weights(W_rot)
    b_nf4_1 = encode_nf4_u8rel_1row(W_rot)
    b_fused = encode_fused_wgate_wup_nf4_u8rel_4row(W_rot, W2_rot)
    # Verify A-4a 0 B extra storage vs unfused (4row W_gate + 4row W_up)
    assert len(b_fused) == len(b_nf4_4) * 2 - 64, "Fused slab must have 0 B extra storage!"

    W_down = rng.standard_normal((256, 64)).astype(np.float32)
    wd_nf4, s_idx, s_bf16 = encode_wdown_col_nf4_u8rel(W_down, sink_rows=[3, 19], rot_mode="hh1_wd1")
    wd_nf3, _, _ = encode_wdown_col_nf3_u8rel(W_down, sink_rows=[3, 19], rot_mode="hh1_wd1")
    assert len(s_idx) == 2 and len(s_bf16) == 2 * 64 * 2
    assert len(wd_nf4) == 64 * (64 * 2 + 2 + 2) + 64
    assert len(wd_nf3) == 64 * (48 * 2 + 2 + 2) + 64

    lm_slab, lm_sc = encode_lmhead_1bit_32row(rng.standard_normal((100, 256)).astype(np.float32))
    assert lm_sc.shape == (128,)  # padded 100 -> 128

    b_f32 = encode_base_f32(W)
    b_bf16 = encode_base_bf16(W)
    b_q4 = encode_base_q4_0(W)
    W_q4_rec = dequant_base_q4_0(b_q4, 32, 256)
    assert W_q4_rec.shape == (32, 256)
    assert len(b_f32) == 32 * 256 * 4 + 64
    assert len(b_bf16) == 32 * 256 * 2 + 64
    assert np.allclose(bf16_to_f32(round_to_bf16_u16(np.array([1.0, -2.5], dtype=np.float32))), [1.0, -2.5])

    return {
        "max_ortho_err": max(ortho_errs.values()),
        "ortho_cases_passed": len(ortho_errs),
        "odd_shape_pad_err": pad_err,
        "fused_zero_extra_bytes": True,
        "encoders_tested": 11,
    }


def check_analyzer_and_6way_classifier() -> dict:
    """Test analyzer + 6-way classifier on 10 diverse synthetic matrices (100% target hit rate)."""
    rng = np.random.default_rng(1234)
    cases: list[tuple[str, np.ndarray, dict, str, str]] = []

    # 1. Giant vocab head (Branch 5)
    cases.append(("giant_vocab_lmhead", rng.standard_normal((20000, 256)).astype(np.float32), {}, "S5_giant_vocab", "lmhead_1bit_32row"))

    # 2. Low-rank matrix (Branch 6 -> e6_algebraic_compose)
    W_lr = (rng.standard_normal((256, 6)) @ rng.standard_normal((6, 256))).astype(np.float32)
    cases.append(("low_rank_256x256_r6", W_lr, {}, "S6_classical", "e6_algebraic_compose"))

    # 3. Kronecker separable (Branch 6 -> n12_t4_core_closure)
    W_kron = np.kron(rng.standard_normal((16, 16)), rng.standard_normal((16, 16))).astype(np.float32)
    cases.append(("kronecker_256x256", W_kron, {}, "S6_classical", "n12_t4_core_closure"))

    # 4. Pure narrow Toeplitz (Branch 6 -> n21_sr_smc)
    W_toep = np.zeros((128, 128), dtype=np.float32)
    for k, val in ((-3, 0.15), (-2, -0.3), (-1, 0.5), (0, 2.0), (1, -0.45), (2, 0.25)):
        np.fill_diagonal(W_toep[max(0, -k) :, max(0, k) :], val)
    cases.append(("toeplitz_128x128", W_toep, {}, "S6_classical", "n21_sr_smc"))

    # 5. Varying-diagonal banded / damped SSM (Branch 6 -> n23_bi_yssr_ssm)
    idx = np.arange(128)
    diff = np.abs(idx[:, None] - idx[None, :]).astype(np.float64)
    W_ssm = (np.exp(-0.22 * diff) * np.cos(0.35 * diff) * (1.0 + 0.45 * np.sin(0.2 * idx[:, None]))).astype(np.float32)
    cases.append(("banded_ssm_128x128", W_ssm, {}, "S6_classical", "n23_bi_yssr_ssm"))

    # 6. Block-sparse 80% zero 8x8 blocks (Branch 6 -> e4_dynamic_sparse_outlier)
    W_sp = np.zeros((256, 256), dtype=np.float32)
    for b in range(32):
        W_sp[b * 8 : (b + 1) * 8, b * 8 : (b + 1) * 8] = rng.standard_normal((8, 8)).astype(np.float32)
        if b + 1 < 32:
            W_sp[b * 8 : (b + 1) * 8, (b + 1) * 8 : (b + 2) * 8] = rng.standard_normal((8, 8)).astype(np.float32)
    cases.append(("block_sparse_256x256", W_sp, {}, "S6_classical", "e4_dynamic_sparse_outlier"))

    # 7. Small / high-sensitivity dense projection (Branch 1 -> int8_u8rel_4row)
    W_small = rng.standard_normal((128, 896)).astype(np.float32)
    cases.append(("small_kv_128x896", W_small, {}, "S1_small_sensitive", "int8_u8rel_4row"))

    # 8. Outlier / sink-heavy dense matrix (Branch 2 -> nf4_u8rel_4row + BF16 sinks)
    W_sink = rng.standard_normal((512, 896)).astype(np.float32)
    W_sink[7, :] *= 6.0
    W_sink[211, :] *= 5.0
    cases.append(("sink_heavy_512x896", W_sink, {}, "S2_outlier_sink", "nf4_u8rel_4row"))

    # 9. Static dense isotropic matrix (Branch 3 -> nf4_u8rel_4row)
    W_dense = rng.standard_normal((512, 896)).astype(np.float32)
    cases.append(("static_dense_512x896", W_dense, {}, "S3_static_dense", "nf4_u8rel_4row"))

    # 10. Dynamic-skip FFN down-proj with sparse X_cal (Branch 4 -> wdown_col_nf4_u8rel)
    W_down = rng.standard_normal((512, 1024)).astype(np.float32)
    X_sparse = rng.standard_normal((32, 1024)).astype(np.float32)
    X_sparse[rng.random(X_sparse.shape) < 0.65] = 0.0
    cases.append(("dynamic_skip_wdown", W_down, {"X_cal": X_sparse}, "S4_dynamic_skip", "wdown_col_nf4_u8rel"))

    hits = 0
    results = []
    for label, W, kwargs, exp_branch, exp_kernel in cases:
        ir = classify_matrix(W, name=label, **kwargs)
        ok = (ir.branch == exp_branch) and (ir.kernel_id == exp_kernel)
        if label == "sink_heavy_512x896":
            assert set(ir.sink_rows) == {7, 211}, f"Expected sink_rows [7, 211], got {ir.sink_rows}"
        if ok:
            hits += 1
        results.append({
            "case": label,
            "expected": f"{exp_branch}:{exp_kernel}",
            "actual": f"{ir.branch}:{ir.kernel_id}",
            "pass": ok,
        })
        assert ok, f"Classifier mismatch on {label}: expected {exp_branch}:{exp_kernel}, got {ir.branch}:{ir.kernel_id} (features={ir.features})"

    # Also test fused pair IR
    pair_ir = classify_fused_pair(W_dense, W_dense)
    assert pair_ir.batch1_kernel == "nr_gemv_fused_wgate_wup_nf4_u8rel_4row_nta"
    assert pair_ir.pf_dist == 3584

    return {"hits": hits, "total": len(cases), "hit_rate_pct": 100.0 * hits / len(cases), "cases": results}


def check_mckp_allocator() -> dict:
    """Test A-5b Zero-Leakage 2-Fold CV Positive-Clamped MCKP mixed-precision allocator."""
    # Construct 24 synthetic layers:
    #   - 4 low-sensitivity layers with tiny positive KL (0.001..0.003) and 1.1 MB saving
    #   - 1 layer with noisy negative fold0 (-0.01) & bad fold1 (+0.05) -> positive clamping MUST catch it!
    #   - 19 high-sensitivity layers with larger KL (0.02..0.06)
    layers: list[list[LayerPrecisionCandidate]] = []
    for l in range(24):
        base = LayerPrecisionCandidate(tier="A0_nf4_fused", dram_saving_mb=0.0, delta_kl_folds=(0.0, 0.0))
        if l in (10, 12, 15, 18):
            nf3 = LayerPrecisionCandidate(tier="A1_nf3_gptq", dram_saving_mb=1.085, delta_kl_folds=(0.0015, 0.0020))
        elif l == 5:
            # Noisy negative fold0 would fool an unclamped solver, but positive clamping catches fold1=+0.05!
            nf3 = LayerPrecisionCandidate(tier="A1_nf3_gptq", dram_saving_mb=1.085, delta_kl_folds=(-0.010, 0.050))
        else:
            nf3 = LayerPrecisionCandidate(tier="A1_nf3_gptq", dram_saving_mb=1.085, delta_kl_folds=(0.025, 0.030))
        layers.append([base, nf3])

    res = allocate_mixed_precision_mckp(layers, kl_budget=0.010, use_2fold_cv=True)
    selected_nf3_layers = [i for i, t in enumerate(res["selected_tiers"]) if t == "A1_nf3_gptq"]
    assert selected_nf3_layers == [10, 12, 15, 18], f"Unexpected MCKP selection: {selected_nf3_layers}"
    assert res["cv_verified"] is True
    assert abs(res["total_dram_saving_mb"] - 4.34) < 1e-3
    assert res["total_clamped_oof_kl"] <= 0.010
    return res


def check_live_s6_execution(audit_rep: dict) -> dict:
    """Link the 8 Win64 S6 .o files into a temp DLL and execute batch=1 + batch=3 on real hardware."""
    s6_recs = audit_rep["abis"]["win64"]["classical_s6"]
    s6_mats = _make_representative_s6_matrices()
    obj_paths = [s6_recs[kid]["obj_path"] for kid in CLASSICAL_S6_KERNELS]

    rng = np.random.default_rng(777)
    results = {}
    with tempfile.TemporaryDirectory(prefix="nr_s6_live_") as td:
        dll_path = Path(td) / "s6_live.dll"
        proc = subprocess.run(
            ["gcc", "-shared", "-o", str(dll_path)] + obj_paths,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"Linking S6 DLL failed:\n{proc.stderr}"
        lib = ctypes.CDLL(str(dll_path))
        try:
            for kid in CLASSICAL_S6_KERNELS:
                meta = s6_recs[kid]["meta"]
                orig_m, orig_n = meta["orig_m"], meta["orig_n"]
                pad_m, pad_n = meta["pad_m"], meta["pad_n"]
                W = s6_mats[kid]

                fn1 = getattr(lib, f"nr_s6_{kid}")
                fn1.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
                fn1.restype = None

                fnB = getattr(lib, f"nr_s6_{kid}_batch")
                fnB.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
                fnB.restype = None

                X = np.zeros((3, pad_n), dtype=np.float32)
                X[:, :orig_n] = rng.standard_normal((3, orig_n)).astype(np.float32)
                Y_b1 = np.zeros((3, pad_m), dtype=np.float32)
                for b in range(3):
                    fn1(X[b].ctypes.data, Y_b1[b].ctypes.data)

                Y_b3 = np.zeros((3, pad_m), dtype=np.float32)
                fnB(X.ctypes.data, Y_b3.ctypes.data, 3)

                batch_parity = float(np.max(np.abs(Y_b1 - Y_b3)))
                assert batch_parity == 0.0, f"{kid} batch=1 vs batch=3 mismatch: {batch_parity}"

                Y_ref = X[:, :orig_n] @ W.T
                Y_got = Y_b3[:, :orig_m]
                rel_err = float(np.linalg.norm(Y_got - Y_ref) / (np.linalg.norm(Y_ref) + 1e-12))
                # Structured lossless/high-precision kernels achieve <0.05; 4D Korobov lattice <0.12
                tol = 0.15 if kid == "n08_hkls_korobov" else 0.05
                assert rel_err < tol, f"{kid} live rel_err={rel_err:.5f} >= {tol}"
                results[kid] = {"rel_err": round(rel_err, 6), "batch_parity": batch_parity}
        finally:
            # Release DLL handle on Windows before TemporaryDirectory cleanup
            try:
                ctypes.windll.kernel32.FreeLibrary(ctypes.c_void_p(lib._handle))
            except Exception:
                pass
    return results


def run_all_stage1_tests() -> dict:
    dep_res = check_zero_external_dependencies()
    print(f"[GATE 1] Zero External Deps : PASS ({dep_res['files_checked']} files, 0 ext violations, 0 frontend hw violations)")

    audit_rep = build_and_audit_stage1(include_classical_s6=True)
    hdr_ok = check_c11_header_static_asserts(Path(audit_rep["header_path"]))
    for abi_name, d in audit_rep["abis"].items():
        s = d["summary"]
        assert s["core_clean"] and s["core_count"] == 19
        assert s["core_max_stack_bytes"] <= PROD_STACK_LIMIT_BYTES
        assert s["gemv_prod_10_text_bytes"] <= L1I_BYTES
        assert s["gemm_prod_6_text_bytes"] <= L1I_BYTES
        assert s["classical_s6_clean"] and s["classical_s6_count"] == 8
        print(
            f"[GATE 2] Audit ({abi_name:5s})      : PASS | Core 19/19 CLEAN | "
            f"GEMV10={s['gemv_prod_10_text_bytes']:,d} B (<=32KiB) | "
            f"GEMM6={s['gemm_prod_6_text_bytes']:,d} B (<=32KiB) | "
            f"max_stack={s['core_max_stack_bytes']} B | "
            f"S6 8/8 CLEAN (max_stack={s['classical_s6_max_stack_bytes']} B)"
        )
    print(f"[GATE 2] C11 Header Asserts : PASS ({hdr_ok})")

    s6_live = check_live_s6_execution(audit_rep)
    s6_str = ", ".join(f"{k.split('_')[0]}={v['rel_err']:.2e}" for k, v in s6_live.items())
    print(f"[GATE 2] Live S6 Exec (8/8) : PASS | batch1==batch3==0.0 | {s6_str}")

    hw_res = check_hw_profile_and_backends()
    hw = hw_res["hw"]
    print(
        f"[GATE 3] HW Profile         : PASS | {hw['cpu_model']} | {hw['os_name']}/{hw['abi']} | "
        f"phys_cores={hw['physical_cores']} wdown_chunks={hw['wdown_chunks']} "
        f"L1i={hw['l1i_bytes']//1024}K L1d={hw['l1d_bytes']//1024}K L2={hw['l2_bytes']//1024}K L3={hw['l3_bytes']//1024//1024}M | "
        f"backend={hw_res['selected_backend']} (slots={hw_res['registered_backends']})"
    )

    prim_res = check_primitives()
    print(
        f"[GATE 3] Primitives         : PASS | max_ortho_err={prim_res['max_ortho_err']:.2e} (<1e-14) | "
        f"odd_pad_err={prim_res['odd_shape_pad_err']:.2e} | encoders={prim_res['encoders_tested']}"
    )

    cls_res = check_analyzer_and_6way_classifier()
    print(f"[GATE 3] 6-Way Classifier   : PASS | {cls_res['hits']}/{cls_res['total']} ({cls_res['hit_rate_pct']:.1f}%)")

    mckp_res = check_mckp_allocator()
    print(
        f"[GATE 3] 2-Fold CV MCKP     : PASS | tiers={mckp_res['tier_counts']} | "
        f"saving={mckp_res['total_dram_saving_mb']} MB | clamped_kl={mckp_res['total_clamped_oof_kl']}"
    )

    return {
        "gate1_zero_ext_deps": dep_res,
        "gate2_audit": {abi: d["summary"] for abi, d in audit_rep["abis"].items()},
        "gate2_header_c11": hdr_ok,
        "gate2_live_s6_exec": s6_live,
        "gate3_hw_profile": hw_res,
        "gate3_primitives": prim_res,
        "gate3_classifier": cls_res,
        "gate3_mckp": mckp_res,
    }


if __name__ == "__main__":
    summary = run_all_stage1_tests()
    print("\nALL STAGE 1 VERIFICATION GATES PASSED!")
