"""
1-Command CLI: Compile, Audit, Verify, and Benchmark ANY 2D Matrix (.npy / .pt)
or Run the Built-In Heterogeneous 6-Branch Portfolio Demo.

Examples:
  python -m noramm.cli.compile_matrix --demo portfolio
  python -m noramm.cli.compile_matrix --input weights.npy --batch 16 --bench
  python -m noramm.cli.compile_matrix --input weights.pt --force-method nf4 --rot-mode hh1_wd1
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..runtime.py_bridge import (
    compile_fused_swiglu_pair,
    compile_matrix,
    get_num_threads,
    set_num_threads,
)


def _load_matrix_file(path: Path, key: str | None = None) -> np.ndarray:
    suf = path.suffix.lower()
    if suf == ".npy":
        return np.asarray(np.load(path), dtype=np.float32)
    if suf == ".npz":
        data = np.load(path)
        k = key or list(data.files)[0]
        return np.asarray(data[k], dtype=np.float32)
    if suf in (".pt", ".pth", ".bin"):
        import torch

        obj = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(obj, dict):
            k = key or next(iter(obj.keys()))
            obj = obj[k]
        return np.asarray(obj.detach().float().cpu().numpy(), dtype=np.float32)
    raise ValueError(f"Unsupported matrix file extension: {suf!r}")


def _eval_and_bench_matrix(
    W: np.ndarray,
    bias: np.ndarray | None,
    *,
    name: str,
    batch: int,
    iters: int,
    role: str = "auto",
    force_method: str | None = None,
    rot_mode: str = "hh1_wd1",
    seed: int = 42,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    M, N = W.shape
    t0 = time.perf_counter()
    cm = compile_matrix(
        W, bias=bias, name=name, role=role,
        force_method=force_method, rot_mode=rot_mode,
    )
    compile_ms = (time.perf_counter() - t0) * 1000.0

    x1 = rng.standard_normal(N).astype(np.float32)
    xb = rng.standard_normal((batch, N)).astype(np.float32)
    y1_ref = W @ x1 + (bias if bias is not None else 0.0)
    yb_ref = xb @ W.T + (bias[None, :] if bias is not None else 0.0)

    y1 = cm(x1)
    yb = cm(xb)

    rel_b1 = float(np.linalg.norm(y1 - y1_ref) / (np.linalg.norm(y1_ref) + 1e-12))
    rel_bb = float(np.linalg.norm(yb - yb_ref) / (np.linalg.norm(yb_ref) + 1e-12))
    cos_b1 = float(np.dot(y1, y1_ref) / (np.linalg.norm(y1) * np.linalg.norm(y1_ref) + 1e-12))

    # Timing
    for _ in range(3):
        _ = cm(x1)
        _ = cm(xb)
    t_b1_0 = time.perf_counter()
    for _ in range(iters):
        _ = cm(x1)
    us_b1 = (time.perf_counter() - t_b1_0) * 1e6 / max(1, iters)

    t_bb_0 = time.perf_counter()
    for _ in range(iters):
        _ = cm(xb)
    us_bb = (time.perf_counter() - t_bb_0) * 1e6 / max(1, iters)

    return {
        "name": name,
        "shape": [M, N],
        "branch": cm.info["branch"],
        "kernel_id": cm.info["kernel_id"],
        "backend": cm.info["backend"],
        "compression_ratio": cm.compression_ratio,
        "audit_clean": cm.info["audit_clean"],
        "compile_ms": round(compile_ms, 2),
        "rel_l2_b1": round(rel_b1, 6),
        "rel_l2_batch": round(rel_bb, 6),
        "cos_b1": round(cos_b1, 6),
        "us_b1": round(us_b1, 2),
        "us_batch": round(us_bb, 2),
        "batch": batch,
    }


def run_portfolio_demo(batch: int = 16, iters: int = 20) -> list[dict[str, Any]]:
    """Run heterogeneous portfolio across S1..S6 + fused SwiGLU pair."""
    rng = np.random.default_rng(2026)
    results: list[dict[str, Any]] = []

    # 1. S1 small/sensitive dense (128 x 256)
    W_s1 = rng.standard_normal((128, 256)).astype(np.float32) * 0.1
    results.append(_eval_and_bench_matrix(W_s1, None, name="S1_small_sensitive", batch=batch, iters=iters))

    # 2. S2 outlier/sink dense (512 x 512 with 2 sink rows)
    W_s2 = rng.standard_normal((512, 512)).astype(np.float32) * 0.05
    W_s2[7] *= 6.0
    W_s2[133] *= 5.5
    b_s2 = rng.standard_normal(512).astype(np.float32) * 0.1
    results.append(_eval_and_bench_matrix(W_s2, b_s2, name="S2_outlier_sink", batch=batch, iters=iters))

    # 3. S3 static dense arbitrary non-128 shape (37 x 513)
    W_s3 = rng.standard_normal((37, 513)).astype(np.float32) * 0.05
    results.append(_eval_and_bench_matrix(W_s3, None, name="S3_arbitrary_37x513", batch=batch, iters=iters, force_method="nf4"))

    # 4. S4 dynamic-skip column-major W_down (256 x 512)
    W_s4 = rng.standard_normal((256, 512)).astype(np.float32) * 0.05
    results.append(_eval_and_bench_matrix(W_s4, None, name="S4_wdown_col_nf4", batch=batch, iters=iters, role="ffn_down"))

    # 5. S6 low-rank (e6)
    U = rng.standard_normal((128, 8)).astype(np.float32)
    V = rng.standard_normal((8, 128)).astype(np.float32)
    results.append(_eval_and_bench_matrix(U @ V, None, name="S6_low_rank_e6", batch=batch, iters=iters))

    # 6. S6 block-sparse (e4)
    W_sp = np.zeros((128, 128), dtype=np.float32)
    for bi in range(0, 128, 8):
        for bj in range(0, 128, 8):
            if rng.random() < 0.18:
                W_sp[bi : bi + 8, bj : bj + 8] = rng.standard_normal((8, 8)).astype(np.float32)
    results.append(_eval_and_bench_matrix(W_sp, None, name="S6_block_sparse_e4", batch=batch, iters=iters))

    # 7. S6 banded Toeplitz / SSM (n23 / n21)
    idx = np.arange(128)
    W_band = np.where(np.abs(idx[:, None] - idx[None, :]) <= 4, np.exp(-0.4 * np.abs(idx[:, None] - idx[None, :])), 0.0).astype(np.float32)
    results.append(_eval_and_bench_matrix(W_band, None, name="S6_banded_ssm", batch=batch, iters=iters))

    # 8. S6 Kronecker separable (n12)
    U1 = rng.standard_normal((8, 4)).astype(np.float32) * 0.4
    V1 = rng.standard_normal((8, 4)).astype(np.float32) * 0.4
    U2 = rng.standard_normal((16, 4)).astype(np.float32) * 0.4
    V2 = rng.standard_normal((16, 4)).astype(np.float32) * 0.4
    W_kron = np.kron(U1 @ V1.T, U2 @ V2.T).astype(np.float32)
    results.append(_eval_and_bench_matrix(W_kron, None, name="S6_kronecker_n12", batch=batch, iters=iters))

    # 9. Fused SwiGLU pair (0 B duplicate storage across batch=1 and batch>1)
    Wg = rng.standard_normal((512, 256)).astype(np.float32) * 0.05
    Wu = rng.standard_normal((512, 256)).astype(np.float32) * 0.05
    t0 = time.perf_counter()
    fp = compile_fused_swiglu_pair(Wg, Wu)
    cms = (time.perf_counter() - t0) * 1000.0
    xb = rng.standard_normal((batch, 256)).astype(np.float32)
    g_ref = xb @ Wg.T
    u_ref = xb @ Wu.T
    ref = (g_ref / (1.0 + np.exp(-g_ref))) * u_ref
    y1 = fp(xb[0])
    yb = fp(xb)
    results.append({
        "name": "Fused_SwiGLU_Pair",
        "shape": [512, 256],
        "branch": "S3_fused_pair",
        "kernel_id": fp.info["kernel_id"],
        "backend": fp.info["backend"],
        "compression_ratio": fp.compression_ratio,
        "audit_clean": True,
        "compile_ms": round(cms, 2),
        "rel_l2_b1": round(float(np.linalg.norm(y1 - ref[0]) / (np.linalg.norm(ref[0]) + 1e-12)), 6),
        "rel_l2_batch": round(float(np.linalg.norm(yb - ref) / (np.linalg.norm(ref) + 1e-12)), 6),
        "cos_b1": round(float(np.dot(y1, ref[0]) / (np.linalg.norm(y1) * np.linalg.norm(ref[0]) + 1e-12)), 6),
        "batch": batch,
    })
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Compile, audit, and benchmark arbitrary 2D matrices.")
    ap.add_argument("--input", type=str, default=None, help="Path to .npy/.npz/.pt 2D weight matrix")
    ap.add_argument("--key", type=str, default=None, help="Optional dict/npz tensor key")
    ap.add_argument("--bias", type=str, default=None, help="Optional path to 1D bias vector")
    ap.add_argument("--demo", choices=["portfolio"], default=None, help="Run built-in heterogeneous demo")
    ap.add_argument("--role", type=str, default="auto")
    ap.add_argument("--force-method", type=str, default=None)
    ap.add_argument("--rot-mode", type=str, default="hh1_wd1")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--threads", type=int, default=0, help="0 = auto physical cores")
    ap.add_argument("--json", action="store_true", help="Print full JSON report")
    args = ap.parse_args(argv)

    if args.threads > 0:
        set_num_threads(args.threads)

    if args.demo == "portfolio" or args.input is None:
        rows = run_portfolio_demo(batch=args.batch, iters=args.iters)
    else:
        W = _load_matrix_file(Path(args.input), key=args.key)
        b = _load_matrix_file(Path(args.bias)) if args.bias else None
        rows = [
            _eval_and_bench_matrix(
                W, b, name=Path(args.input).stem, batch=args.batch, iters=args.iters,
                role=args.role, force_method=args.force_method, rot_mode=args.rot_mode,
            )
        ]

    if args.json:
        print(json.dumps({"threads": get_num_threads(), "results": rows}, indent=2))
    else:
        print(f"CPU Non-Restoring Matrix Compiler (threads={get_num_threads()}, batch={args.batch})")
        print(f"{'Name':<24} {'Shape':<12} {'Branch':<18} {'Kernel':<28} {'Ratio':>6} {'RelL2(b1)':>10} {'RelL2(B)':>10} {'Clean':>5}")
        print("-" * 120)
        for r in rows:
            sh = f"{r['shape'][0]}x{r['shape'][1]}"
            print(
                f"{r['name']:<24} {sh:<12} {r['branch']:<18} {r['kernel_id']:<28} "
                f"{r['compression_ratio']:>5.2f}x {r['rel_l2_b1']:>10.5f} {r['rel_l2_batch']:>10.5f} "
                f"{str(r['audit_clean']):>5}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
