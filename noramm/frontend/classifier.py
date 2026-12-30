"""
Hardware-independent 6-Way Automatic Matrix Classifier &
Zero-Leakage 2-Fold CV Positive-Clamped MCKP Mixed-Precision Allocator.

ZERO hardcoded matrix/layer names; operates cleanly both data-free (X_cal=None)
and with calibration activations (X_cal provided).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.primitives import pad_dim
from .analyzer import analyze_matrix
from .ir import ClassicalStructureIR, FusedPairIR, MatrixIR, ShapeSpec


def _make_shape_spec(orig_m: int, orig_n: int, align_m: int, align_n: int) -> ShapeSpec:
    return ShapeSpec(
        orig_m=orig_m,
        orig_n=orig_n,
        pad_m=pad_dim(orig_m, align_m),
        pad_n=pad_dim(orig_n, align_n),
        align_m=align_m,
        align_n=align_n,
    )


def classify_matrix(
    W: np.ndarray,
    name: str = "matrix",
    X_cal: np.ndarray | None = None,
    has_bias: bool = False,
    is_ffn_down: bool = False,
    is_ffn_up_coupled: bool = False,
    high_precision_req: bool = False,
    prefer_linear_exact: bool = False,
    composable_req: bool = False,
    compact_l1_req: bool = False,
    rot_mode: str = "hh1_wd1",
    prefetch_policy: str = "nta",
    precision_override: str | None = None,
    dynamic_skip_threshold: float = 0.0,
) -> MatrixIR:
    """
    6-Way Automatic Classifier mapping ANY 2D weight matrix W (M x N) -> MatrixIR:
      - Branch 5 (S5_giant_vocab)    : Giant vocab head (M >= 16384, M >= 4*N) -> 2-stage 1-bit + BF16 sparse
      - Branch 6 (S6_classical)      : Structural / algebraic (low-rank, block-sparse, banded/Toeplitz/SSM,
                                       shift-ring, Kronecker, Korobov linear-exact, BF16 alias, GCPA-8)
      - Branch 4 (S4_dynamic_skip)   : Coupled dynamic-skip FFN (1-row sparse W_up / Design A col-major W_down)
      - Branch 1 (S1_small_sensitive): Small/sensitive dense projection -> int8_u8rel_4row_nta
      - Branch 2 (S2_outlier_sink)   : Outlier/sink-heavy dense -> nf4_u8rel_4row_nta + hh1_wd1 + BF16 sinks
      - Branch 3 (S3_static_dense)   : Static dense -> nf4_u8rel_4row_nta (or nf3_u8rel_4row_nta via MCKP)
    """
    feat = analyze_matrix(W, X_cal=X_cal)
    M, N = feat.orig_m, feat.orig_n

    # ------------------------------------------------------------------
    # Branch 5: Giant Vocabulary Output (lm_head)
    # ------------------------------------------------------------------
    if feat.is_giant_vocab:
        skip_k = 1024 if M >= 200000 else 512
        shape = _make_shape_spec(M, N, align_m=32, align_n=128)
        return MatrixIR(
            name=name,
            shape=shape,
            branch="S5_giant_vocab",
            kernel_id="lmhead_1bit_32row",
            precision_tier="1bit_bf16_2stage",
            has_bias=has_bias,
            rot_mode="blk128",
            prefetch_policy=prefetch_policy,
            sink_rows=[],
            batch1_kernel="nr_gemv_lmhead_1bit_32row_nta",
            batch_gt1_kernel="nr_gemv_lmhead_1bit_32row_nta",
            batch_tile_k=1,
            skip_top_k=skip_k,
            features=feat,
            extra={"stage2_kernel": "nr_gemv_lmhead_bf16_sparse_1row"},
        )

    # ------------------------------------------------------------------
    # Branch 6: Structural / Algebraic (S6 Classical Non-Restoring Pool)
    # ------------------------------------------------------------------
    # Only route to S6 when not explicitly locked to FFN down/up coupled dynamic-skip
    if not is_ffn_down and not is_ffn_up_coupled and precision_override is None:
        # 6a. Explicit ultra-precision BF16 alias request
        if high_precision_req and max(M, N) <= 1024:
            shape = _make_shape_spec(M, N, align_m=32, align_n=2)
            c_ir = ClassicalStructureIR(
                structure_kind="bf16_alias",
                kernel_id="n01_pm_alias_col2",
                shape=shape,
                composable=False,
            )
            return MatrixIR(
                name=name,
                shape=shape,
                branch="S6_classical",
                kernel_id="n01_pm_alias_col2",
                precision_tier="bf16_alias",
                has_bias=has_bias,
                rot_mode="none",
                prefetch_policy="t0",
                batch1_kernel="n01_pm_alias_col2",
                batch_gt1_kernel="n01_pm_alias_col2",
                batch_tile_k=1,
                classical=c_ir,
                features=feat,
            )

        # 6b. Explicit dense linear-exact Korobov lattice request
        if prefer_linear_exact and max(M, N) <= 1024:
            shape = _make_shape_spec(M, N, align_m=4, align_n=64)
            c_ir = ClassicalStructureIR(
                structure_kind="korobov_dense",
                kernel_id="n08_hkls_korobov",
                shape=shape,
                composable=False,
            )
            return MatrixIR(
                name=name,
                shape=shape,
                branch="S6_classical",
                kernel_id="n08_hkls_korobov",
                precision_tier="korobov_4d",
                has_bias=has_bias,
                rot_mode="none",
                prefetch_policy="t0",
                batch1_kernel="n08_hkls_korobov",
                batch_gt1_kernel="n08_hkls_korobov",
                batch_tile_k=1,
                classical=c_ir,
                features=feat,
            )

        # 6c. Kronecker-separable operator (n12_t4_core_closure) - check BEFORE low-rank
        #     so structured Kronecker products A (x) B route to exact Kronecker closure
        if (
            feat.kron_rel_err <= 0.10
            and feat.block_sparsity_8x8 < 0.70
            and not feat.is_banded_toeplitz_ssm
            and min(M, N) >= 32
            and max(M, N) <= 1024
        ):
            S = pad_dim(max(M, N), 64)
            shape = ShapeSpec(orig_m=M, orig_n=N, pad_m=S, pad_n=S, align_m=64, align_n=64)
            c_ir = ClassicalStructureIR(
                structure_kind="kronecker",
                kernel_id="n12_t4_core_closure",
                shape=shape,
                kron_rel_err=feat.kron_rel_err,
                composable=True,
            )
            return MatrixIR(
                name=name,
                shape=shape,
                branch="S6_classical",
                kernel_id="n12_t4_core_closure",
                precision_tier="fp32_structured",
                has_bias=has_bias,
                rot_mode="none",
                prefetch_policy="t0",
                batch1_kernel="n12_t4_core_closure",
                batch_gt1_kernel="n12_t4_core_closure",
                batch_tile_k=1,
                classical=c_ir,
                features=feat,
            )

        # 6d. Low-rank operator (e6_algebraic_compose)
        if feat.effective_rank_ratio <= 0.15 and 1 <= feat.r99 <= 32 and feat.block_sparsity_8x8 < 0.70:
            shape = _make_shape_spec(M, N, align_m=8, align_n=16)
            c_ir = ClassicalStructureIR(
                structure_kind="low_rank",
                kernel_id="e6_algebraic_compose",
                shape=shape,
                rank=feat.r99,
                composable=True,
            )
            return MatrixIR(
                name=name,
                shape=shape,
                branch="S6_classical",
                kernel_id="e6_algebraic_compose",
                precision_tier="fp32_structured",
                has_bias=has_bias,
                rot_mode="none",
                prefetch_policy="t0",
                batch1_kernel="e6_algebraic_compose",
                batch_gt1_kernel="e6_algebraic_compose",
                batch_tile_k=1,
                classical=c_ir,
                features=feat,
            )

        # 6e. Banded / Toeplitz / SSM lossless (n23_bi_yssr_ssm vs n21_sr_smc shift-ring)
        if feat.is_banded_toeplitz_ssm and feat.block_sparsity_8x8 < 0.90 and max(M, N) <= 1024:
            S = pad_dim(max(M, N), 8)
            shape = ShapeSpec(orig_m=M, orig_n=N, pad_m=S, pad_n=S, align_m=8, align_n=8)
            use_shift_ring = bool(
                compact_l1_req
                or (feat.toeplitz_energy_frac >= 0.97 and feat.banded_energy_frac >= 0.95 and S <= 512)
            )
            k_id = "n21_sr_smc" if use_shift_ring else "n23_bi_yssr_ssm"
            s_kind = "shift_ring" if use_shift_ring else "banded_toeplitz_ssm"
            c_ir = ClassicalStructureIR(
                structure_kind=s_kind,
                kernel_id=k_id,
                shape=shape,
                diag_energy=max(feat.banded_energy_frac, feat.toeplitz_energy_frac),
                composable=False,
            )
            return MatrixIR(
                name=name,
                shape=shape,
                branch="S6_classical",
                kernel_id=k_id,
                precision_tier="fp32_structured",
                has_bias=has_bias,
                rot_mode="none",
                prefetch_policy="t0",
                batch1_kernel=k_id,
                batch_gt1_kernel=k_id,
                batch_tile_k=1,
                classical=c_ir,
                features=feat,
            )

        # 6f. Block-sparse (>= 70% zero 8x8 blocks) or G4-closed algebraic structure
        if feat.block_sparsity_8x8 >= 0.70 and max(M, N) <= 2048:
            if composable_req:
                shape = _make_shape_spec(M, N, align_m=8, align_n=8)
                k_id = "n11_gcpa8_closure"
                s_kind = "gcpa8_closure"
            else:
                shape = _make_shape_spec(M, N, align_m=8, align_n=16)
                k_id = "e4_dynamic_sparse_outlier"
                s_kind = "block_sparse"
            c_ir = ClassicalStructureIR(
                structure_kind=s_kind,
                kernel_id=k_id,
                shape=shape,
                block_sparsity=feat.block_sparsity_8x8,
                composable=composable_req,
            )
            return MatrixIR(
                name=name,
                shape=shape,
                branch="S6_classical",
                kernel_id=k_id,
                precision_tier="fp32_structured",
                has_bias=has_bias,
                rot_mode="none",
                prefetch_policy="t0",
                batch1_kernel=k_id,
                batch_gt1_kernel=k_id,
                batch_tile_k=1,
                classical=c_ir,
                features=feat,
            )

        if feat.g4_energy_frac >= 0.85 and max(M, N) <= 1024:
            shape = _make_shape_spec(M, N, align_m=32, align_n=8)
            c_ir = ClassicalStructureIR(
                structure_kind="gcpa8_closure",
                kernel_id="n11_gcpa8_closure",
                shape=shape,
                composable=True,
            )
            return MatrixIR(
                name=name,
                shape=shape,
                branch="S6_classical",
                kernel_id="n11_gcpa8_closure",
                precision_tier="fp32_structured",
                has_bias=has_bias,
                rot_mode="none",
                prefetch_policy="t0",
                batch1_kernel="n11_gcpa8_closure",
                batch_gt1_kernel="n11_gcpa8_closure",
                batch_tile_k=1,
                classical=c_ir,
                features=feat,
            )

    # ------------------------------------------------------------------
    # Branch 4: Dynamic-Skip Coupled (sparse W_up 1-row / Design A W_down col-major)
    # ------------------------------------------------------------------
    cal_dynamic_sparse = feat.has_calibration and feat.act_dynamic_skip_est >= 0.25
    if is_ffn_down or is_ffn_up_coupled or cal_dynamic_sparse:
        use_nf3 = (precision_override == "nf3")
        if is_ffn_down or (cal_dynamic_sparse and not is_ffn_up_coupled and M <= N):
            shape = _make_shape_spec(M, N, align_m=128, align_n=1)
            k_id = "wdown_col_nf3_u8rel" if use_nf3 else "wdown_col_nf4_u8rel"
            b1 = "nr_gemv_wdown_col_nf3_u8rel_nta" if use_nf3 else "nr_gemv_wdown_col_nf4_u8rel_nta"
            # Note: A-1 Hybrid GEMM uses K=4 for column-major W_down
            bgt1 = "nr_gemm_wdown_col_nf4_u8rel_k4" if not use_nf3 else "nr_gemv_wdown_col_nf3_u8rel_nta"
            return MatrixIR(
                name=name,
                shape=shape,
                branch="S4_dynamic_skip",
                kernel_id=k_id,
                precision_tier="nf3" if use_nf3 else "nf4",
                has_bias=has_bias,
                rot_mode=rot_mode,
                prefetch_policy=prefetch_policy,
                sink_rows=list(feat.sink_rows),
                dynamic_skip_threshold=dynamic_skip_threshold if dynamic_skip_threshold > 0.0 else 0.05,
                batch1_kernel=b1,
                batch_gt1_kernel=bgt1,
                batch_tile_k=4,
                features=feat,
            )
        else:
            shape = _make_shape_spec(M, N, align_m=1, align_n=128)
            k_id = "nf3_u8rel_1row" if use_nf3 else "nf4_u8rel_1row"
            b1 = "nr_gemv_nf3_u8rel_1row_nta" if use_nf3 else "nr_gemv_nf4_u8rel_1row_nta"
            bgt1 = "nr_gemm_nf4_u8rel_1row_k8" if not use_nf3 else "nr_gemv_nf3_u8rel_1row_nta"
            return MatrixIR(
                name=name,
                shape=shape,
                branch="S4_dynamic_skip",
                kernel_id=k_id,
                precision_tier="nf3" if use_nf3 else "nf4",
                has_bias=has_bias,
                rot_mode=rot_mode,
                prefetch_policy=prefetch_policy,
                sink_rows=[],
                dynamic_skip_threshold=dynamic_skip_threshold if dynamic_skip_threshold > 0.0 else 0.05,
                batch1_kernel=b1,
                batch_gt1_kernel=bgt1,
                batch_tile_k=8,
                features=feat,
            )

    # ------------------------------------------------------------------
    # Branch 1: Small / High-Sensitivity Dense (int8_u8rel_4row_nta)
    # ------------------------------------------------------------------
    if (feat.is_small_sensitive and precision_override is None) or precision_override == "int8":
        shape = _make_shape_spec(M, N, align_m=4, align_n=128)
        return MatrixIR(
            name=name,
            shape=shape,
            branch="S1_small_sensitive",
            kernel_id="int8_u8rel_4row",
            precision_tier="int8",
            has_bias=has_bias,
            rot_mode=rot_mode,
            prefetch_policy=prefetch_policy,
            sink_rows=list(feat.sink_rows),
            batch1_kernel="nr_gemv_int8_u8rel_4row_nta",
            batch_gt1_kernel="nr_gemm_int8_u8rel_4row_k8",
            batch_tile_k=8,
            features=feat,
        )

    # ------------------------------------------------------------------
    # Branch 2: Outlier / Sink-Heavy Dense (nf4 + hh1_wd1 + exact BF16 sinks)
    # ------------------------------------------------------------------
    is_outlier_sink = (
        len(feat.sink_rows) > 0
        or feat.outlier_ratio >= 8.0
        or (feat.has_calibration and feat.act_col_outlier_ratio >= 4.0)
    )
    if is_outlier_sink and precision_override != "nf3":
        shape = _make_shape_spec(M, N, align_m=4, align_n=128)
        return MatrixIR(
            name=name,
            shape=shape,
            branch="S2_outlier_sink",
            kernel_id="nf4_u8rel_4row",
            precision_tier="nf4",
            has_bias=has_bias,
            rot_mode="hh1_wd1" if rot_mode == "none" else rot_mode,
            prefetch_policy=prefetch_policy,
            sink_rows=list(feat.sink_rows),
            batch1_kernel="nr_gemv_nf4_u8rel_4row_nta",
            batch_gt1_kernel="nr_gemm_nf4_u8rel_4row_k8",
            batch_tile_k=8,
            features=feat,
        )

    # ------------------------------------------------------------------
    # Branch 3: Static Dense (NF4 4-row default, or NF3 4-row if selected by MCKP)
    # ------------------------------------------------------------------
    shape = _make_shape_spec(M, N, align_m=4, align_n=128)
    use_nf3 = (precision_override == "nf3")
    return MatrixIR(
        name=name,
        shape=shape,
        branch="S3_static_dense",
        kernel_id="nf3_u8rel_4row" if use_nf3 else "nf4_u8rel_4row",
        precision_tier="nf3" if use_nf3 else "nf4",
        has_bias=has_bias,
        rot_mode=rot_mode,
        prefetch_policy=prefetch_policy,
        sink_rows=list(feat.sink_rows),
        batch1_kernel="nr_gemv_nf3_u8rel_4row_nta" if use_nf3 else "nr_gemv_nf4_u8rel_4row_nta",
        batch_gt1_kernel="nr_gemm_nf3_u8rel_4row_k8" if use_nf3 else "nr_gemm_nf4_u8rel_4row_k8",
        batch_tile_k=8,
        features=feat,
    )


def classify_fused_pair(
    W_gate: np.ndarray,
    W_up: np.ndarray,
    gate_name: str = "gate_proj",
    up_name: str = "up_proj",
    activation: str = "silu",
    has_bias_gate: bool = False,
    has_bias_up: bool = False,
    rot_mode: str = "hh1_wd1",
    prefetch_policy: str = "nta",
    pf_dist: int = 3584,
) -> FusedPairIR:
    """Create a Branch 3 single-pass fused (W_gate + W_up) NF4 u8_rel 4-row IR (0 B extra storage)."""
    if W_gate.shape != W_up.shape:
        raise ValueError(f"Fused pair shape mismatch: {W_gate.shape} vs {W_up.shape}")
    M, N = int(W_gate.shape[0]), int(W_gate.shape[1])
    shape = _make_shape_spec(M, N, align_m=4, align_n=128)
    return FusedPairIR(
        gate_name=gate_name,
        up_name=up_name,
        shape=shape,
        activation=activation,
        has_bias_gate=has_bias_gate,
        has_bias_up=has_bias_up,
        rot_mode=rot_mode,
        prefetch_policy=prefetch_policy,
        pf_dist=pf_dist,
        precision_tier="nf4",
        batch1_kernel="nr_gemv_fused_wgate_wup_nf4_u8rel_4row_nta",
        batch_gt1_kernel="nr_gemm_fused_wgate_wup_nf4_u8rel_4row_k8",
        batch_tile_k=8,
    )


# ==============================================================================
# Zero-Leakage 2-Fold CV Positive-Clamped MCKP Mixed-Precision Allocator
# ==============================================================================
@dataclass
class LayerPrecisionCandidate:
    """One precision tier option for a single layer in the MCKP mixed-precision solver."""

    tier: str
    dram_saving_mb: float
    delta_kl_oof: float = 0.0
    delta_kl_folds: tuple[float, ...] = field(default_factory=tuple)

    def clamped_cost(self, fold_idx: int | None = None) -> float:
        """Positive-clamped cost max(delta_KL, 0) preventing noisy negative free-lunch cancellation."""
        if fold_idx is not None and self.delta_kl_folds:
            return max(0.0, float(self.delta_kl_folds[fold_idx]))
        if self.delta_kl_folds:
            # Clamp each fold independently before averaging!
            return float(sum(max(0.0, float(v)) for v in self.delta_kl_folds)) / float(len(self.delta_kl_folds))
        return max(0.0, float(self.delta_kl_oof))


def _solve_mckp_pareto_exact(
    layer_costs_savings: list[list[tuple[float, float]]],
    budget: float,
    max_frontier: int = 2048,
) -> tuple[list[int], float, float]:
    """
    Exact Pareto-frontier Multiple-Choice Knapsack Problem (MCKP) DP solver.
    Each layer l provides options [(cost_0, saving_0), (cost_1, saving_1), ...] with cost >= 0.
    Returns (chosen_option_idx_per_layer, total_cost, total_saving) maximizing total_saving
    subject to total_cost <= budget.
    """
    # Frontier entries: (cost, saving, tuple_of_choices) sorted by strictly increasing cost & saving
    frontier: list[tuple[float, float, tuple[int, ...]]] = [(0.0, 0.0, ())]

    for opts in layer_costs_savings:
        if not opts:
            raise ValueError("Each layer must have at least one precision option")
        nxt: list[tuple[float, float, tuple[int, ...]]] = []
        for c_prev, s_prev, ch_prev in frontier:
            for opt_i, (c_opt, s_opt) in enumerate(opts):
                c_new = c_prev + max(0.0, float(c_opt))
                if c_new <= budget + 1e-12:
                    nxt.append((c_new, s_prev + float(s_opt), ch_prev + (opt_i,)))

        if not nxt:
            # Fallback: pick lowest-cost option per layer if budget is ultra-tight
            min_i = int(np.argmin([max(0.0, c) for c, _ in opts]))
            c0, s0 = opts[min_i]
            c_prev, s_prev, ch_prev = frontier[0]
            frontier = [(c_prev + max(0.0, c0), s_prev + s0, ch_prev + (min_i,))]
            continue

        # Sort by cost ascending, then saving descending; prune all dominated states
        nxt.sort(key=lambda t: (t[0], -t[1]))
        pruned: list[tuple[float, float, tuple[int, ...]]] = []
        best_s = -1e30
        for item in nxt:
            if item[1] > best_s + 1e-12:
                pruned.append(item)
                best_s = item[1]

        # Bound worst-case frontier size cleanly without dropping endpoints
        if len(pruned) > max_frontier:
            idx_keep = np.linspace(0, len(pruned) - 1, max_frontier, dtype=int)
            pruned = [pruned[int(k)] for k in sorted(set(idx_keep.tolist()))]
        frontier = pruned

    best = max(frontier, key=lambda t: (t[1], -t[0]))
    return list(best[2]), float(best[0]), float(best[1])


def allocate_mixed_precision_mckp(
    layer_candidates: list[list[LayerPrecisionCandidate | dict[str, Any]]],
    kl_budget: float,
    use_2fold_cv: bool = True,
) -> dict[str, Any]:
    """
    Zero-leakage 2-Fold CV Positive-Clamped MCKP mixed-precision allocator.

    Inputs:
      - layer_candidates: list (length L = num_layers) of candidate lists per layer.
        Each candidate is a LayerPrecisionCandidate or dict with keys:
          {"tier", "dram_saving_mb", "delta_kl_oof" or "delta_kl_folds": (d0, d1)}
      - kl_budget: maximum allowed total clamped OOF delta-KL across the model.
      - use_2fold_cv: when candidates include >= 2 fold scores, cross-validates selection
        (fit on fold 0 -> verify OOF on fold 1, fit on fold 1 -> verify OOF on fold 0) and
        auto-tightens effective budget if OOF validation exceeds kl_budget.

    Returns dict with per-layer selected tier, indices, total DRAM saving, clamped OOF KL,
    and 2-fold CV diagnostics (ZERO hardcoded layer IDs).
    """
    if not layer_candidates:
        return {
            "selected_tiers": [],
            "selected_indices": [],
            "total_dram_saving_mb": 0.0,
            "total_clamped_oof_kl": 0.0,
            "kl_budget": float(kl_budget),
            "cv_verified": True,
            "cv_oof_kl_folds": [],
        }

    norm_layers: list[list[LayerPrecisionCandidate]] = []
    for opts in layer_candidates:
        row: list[LayerPrecisionCandidate] = []
        for item in opts:
            if isinstance(item, LayerPrecisionCandidate):
                row.append(item)
            else:
                folds = tuple(float(x) for x in item.get("delta_kl_folds", ()))
                row.append(
                    LayerPrecisionCandidate(
                        tier=str(item["tier"]),
                        dram_saving_mb=float(item.get("dram_saving_mb", 0.0)),
                        delta_kl_oof=float(item.get("delta_kl_oof", 0.0)),
                        delta_kl_folds=folds,
                    )
                )
        norm_layers.append(row)

    has_2folds = use_2fold_cv and all(
        all(len(opt.delta_kl_folds) >= 2 for opt in opts) for opts in norm_layers
    )

    eff_budget = max(0.0, float(kl_budget))
    raw_2fold_oof: list[float] = []
    selected_fold_kls: list[float] = []
    cv_verified = True

    if has_2folds:
        # 1. Measure standalone 2-fold OOF generalization diagnostics (train fold f -> eval fold 1-f)
        for train_f, val_f in ((0, 1), (1, 0)):
            cs_train = [
                [(opt.clamped_cost(fold_idx=train_f), opt.dram_saving_mb) for opt in opts]
                for opts in norm_layers
            ]
            chosen_f, _, _ = _solve_mckp_pareto_exact(cs_train, budget=eff_budget)
            val_kl = sum(
                norm_layers[l][chosen_f[l]].clamped_cost(fold_idx=val_f)
                for l in range(len(norm_layers))
            )
            raw_2fold_oof.append(round(val_kl, 6))

        # 2. Solve positive-clamped 2-fold MCKP and enforce BOTH folds stay <= kl_budget
        cs_final = [
            [(opt.clamped_cost(), opt.dram_saving_mb) for opt in opts]
            for opts in norm_layers
        ]
        chosen_idx: list[int] = [0] * len(norm_layers)
        total_kl = 0.0
        total_saving = 0.0
        cv_verified = False
        for shrink in (1.0, 0.90, 0.80, 0.70, 0.60, 0.50, 0.35, 0.20, 0.10, 0.0):
            test_b = eff_budget * shrink
            cand_idx, cand_kl, cand_sav = _solve_mckp_pareto_exact(cs_final, budget=test_b)
            f0_kl = sum(norm_layers[l][cand_idx[l]].clamped_cost(fold_idx=0) for l in range(len(norm_layers)))
            f1_kl = sum(norm_layers[l][cand_idx[l]].clamped_cost(fold_idx=1) for l in range(len(norm_layers)))
            if f0_kl <= eff_budget + 1e-12 and f1_kl <= eff_budget + 1e-12:
                chosen_idx = cand_idx
                total_kl = cand_kl
                total_saving = cand_sav
                eff_budget = test_b
                selected_fold_kls = [round(f0_kl, 6), round(f1_kl, 6)]
                cv_verified = True
                break
        if not cv_verified:
            chosen_idx, total_kl, total_saving = _solve_mckp_pareto_exact(cs_final, budget=0.0)
            selected_fold_kls = [
                round(sum(norm_layers[l][chosen_idx[l]].clamped_cost(fold_idx=0) for l in range(len(norm_layers))), 6),
                round(sum(norm_layers[l][chosen_idx[l]].clamped_cost(fold_idx=1) for l in range(len(norm_layers))), 6),
            ]
    else:
        cs_final = [
            [(opt.clamped_cost(), opt.dram_saving_mb) for opt in opts]
            for opts in norm_layers
        ]
        chosen_idx, total_kl, total_saving = _solve_mckp_pareto_exact(cs_final, budget=eff_budget)

    selected_tiers = [norm_layers[l][chosen_idx[l]].tier for l in range(len(norm_layers))]

    return {
        "selected_tiers": selected_tiers,
        "selected_indices": chosen_idx,
        "total_dram_saving_mb": round(total_saving, 4),
        "total_clamped_oof_kl": round(total_kl, 6),
        "kl_budget": round(float(kl_budget), 6),
        "effective_budget_used": round(eff_budget, 6),
        "cv_used": has_2folds,
        "cv_verified": cv_verified,
        "selected_fold_kls": selected_fold_kls,
        "cv_oof_kl_folds": raw_2fold_oof,
        "tier_counts": {t: selected_tiers.count(t) for t in sorted(set(selected_tiers))},
    }
