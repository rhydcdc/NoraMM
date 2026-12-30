"""
Hardware-independent zero-hardcode matrix feature analyzer for arbitrary W in R^{M x N}.

Extracts:
  - Effective rank ratio r99 / min(M, N) (exact SVD for small, fast randomized SVD for large)
  - Static 8x8 and 4x4 block sparsity + sparse/outlier block distribution
  - Toeplitz / banded / SSM bidirectional Hankel diagonal energy concentration
  - Van Loan-Pitsianis Kronecker separability ||W - A kron B||_F / ||W||_F
  - G4 graded in-lane SIMD-algebra energy fraction
  - Small/sensitive shape check & giant vocabulary output check
  - Pure data-driven sink-row detection (||W[i,:]||_2 > 2.5 * median, 0 hardcoded IDs)
  - Optional calibration activation statistics when X_cal is supplied
"""

from __future__ import annotations

import math

import numpy as np

from .ir import MatrixFeatures


def detect_sink_rows(
    W: np.ndarray,
    ratio_thresh: float = 2.5,
    max_sinks: int | None = None,
) -> tuple[list[int], float]:
    """
    Pure data-driven sink-row detector: returns sorted indices i where
      ||W[i, :]||_2 > ratio_thresh * median_j(||W[j, :]||_2)
    with ZERO hardcoded row IDs.
    """
    W32 = np.asarray(W, dtype=np.float32)
    M = int(W32.shape[0])
    if M == 0:
        return [], 1.0
    row_norms = np.linalg.norm(W32.astype(np.float64), axis=1)
    med = float(np.median(row_norms))
    if med <= 1e-12:
        return [], 1.0
    max_ratio = float(np.max(row_norms) / med)
    cand = np.flatnonzero(row_norms > ratio_thresh * med)
    if len(cand) == 0:
        return [], max_ratio
    cap = max_sinks if max_sinks is not None else min(32, max(1, M // 16))
    if len(cand) > cap:
        # Keep the top-norm rows up to cap
        top_order = np.argsort(row_norms[cand])[::-1][:cap]
        cand = np.sort(cand[top_order])
    return [int(i) for i in cand], max_ratio


def _fast_effective_rank(W32: np.ndarray, fro_sq: float) -> tuple[int, float]:
    """Compute r99 and effective_rank_ratio = r99 / min(M, N) using exact or fast randomized SVD."""
    M, N = W32.shape
    min_dim = min(M, N)
    if min_dim == 0 or fro_sq <= 1e-24:
        return 0, 0.0

    if min_dim <= 256 and max(M, N) <= 1024:
        s = np.linalg.svd(W32.astype(np.float64), full_matrices=False, compute_uv=False)
        cum = np.cumsum(s * s) / fro_sq
        r99 = int(np.searchsorted(cum, 0.99)) + 1
        r99 = min(r99, min_dim)
        return r99, float(r99) / float(min_dim)

    # Fast deterministic randomized SVD for large matrices
    k_probe = min(48, max(8, min_dim // 4))
    oversample = min(12, min_dim - k_probe)
    ell = k_probe + oversample
    rng = np.random.default_rng(20260101 + M * 31 + N * 17)

    # Project along the shorter dimension for minimal FLOPs
    if M >= N:
        Omega = rng.standard_normal((N, ell)).astype(np.float32)
        Y = W32 @ Omega
        Q, _ = np.linalg.qr(Y, mode="reduced")
        # 1 power iteration sharpens singular value spectrum
        Z = W32.T @ Q
        QZ, _ = np.linalg.qr(Z, mode="reduced")
        Y = W32 @ QZ
        Q, _ = np.linalg.qr(Y, mode="reduced")
        B_small = (Q.T @ W32).astype(np.float64)
    else:
        Omega = rng.standard_normal((M, ell)).astype(np.float32)
        Y = W32.T @ Omega
        Q, _ = np.linalg.qr(Y, mode="reduced")
        Z = W32 @ Q
        QZ, _ = np.linalg.qr(Z, mode="reduced")
        Y = W32.T @ QZ
        Q, _ = np.linalg.qr(Y, mode="reduced")
        B_small = (W32 @ Q).astype(np.float64)

    s = np.linalg.svd(B_small, full_matrices=False, compute_uv=False)[:k_probe]
    s_sq = s * s
    captured = float(np.sum(s_sq)) / fro_sq
    if captured >= 0.99:
        cum = np.cumsum(s_sq) / fro_sq
        r99 = int(np.searchsorted(cum, 0.99)) + 1
        r99 = min(r99, min_dim)
        return r99, float(r99) / float(min_dim)

    # Spectrum did not capture 99% within k_probe -> extrapolate conservatively toward full rank
    rem_energy = max(0.0, 0.99 - captured)
    tail_avg = max(float(s_sq[-1]), (fro_sq * max(1e-9, 1.0 - captured)) / max(1, min_dim - k_probe))
    est_extra = int(math.ceil((rem_energy * fro_sq) / (tail_avg + 1e-30)))
    r99_est = min(min_dim, k_probe + max(1, est_extra))
    return r99_est, float(r99_est) / float(min_dim)


def _compute_block_sparsity(
    W32: np.ndarray,
    rms: float,
    max_abs: float,
) -> tuple[float, float, bool]:
    """Compute 8x8 and 4x4 static zero-block fractions and whether sparse outlier blocks exist."""
    M, N = W32.shape
    if rms <= 1e-12 or max_abs <= 1e-12:
        return 1.0, 1.0, False

    tau_blk = max(1e-5, min(0.01 * max_abs, 0.05 * rms))

    # Subsample deterministically for gigantic matrices so analysis stays <10 ms
    if M * N > 4_000_000:
        row_step = max(8, ((M // 256) // 8) * 8)
        col_step = max(8, ((N // 256) // 8) * 8)
        rows = np.concatenate([np.arange(r, min(r + 8, M)) for r in range(0, M - 7, row_step)])
        cols = np.concatenate([np.arange(c, min(c + 8, N)) for c in range(0, N - 7, col_step)])
        W_sub = W32[np.ix_(rows, cols)]
    else:
        W_sub = W32

    Ms, Ns = W_sub.shape
    # 8x8 blocks
    m8, n8 = (Ms // 8) * 8, (Ns // 8) * 8
    if m8 >= 8 and n8 >= 8:
        b8 = W_sub[:m8, :n8].reshape(m8 // 8, 8, n8 // 8, 8).transpose(0, 2, 1, 3)
        b8_max = np.max(np.abs(b8), axis=(2, 3))
        sp8 = float(np.mean(b8_max <= tau_blk))
        active_b8 = b8[b8_max > tau_blk]
        if active_b8.size > 0:
            # Check if some active blocks are sparse (<=8 nnz) or have outlier entries
            nnz_per_blk = np.sum(np.abs(active_b8) > 0.5 * tau_blk, axis=(1, 2))
            has_outlier_blks = bool(np.any(nnz_per_blk <= 8))
        else:
            has_outlier_blks = False
    else:
        sp8 = float(np.mean(np.abs(W_sub) <= tau_blk))
        has_outlier_blks = False

    # 4x4 blocks
    m4, n4 = (Ms // 4) * 4, (Ns // 4) * 4
    if m4 >= 4 and n4 >= 4:
        b4 = W_sub[:m4, :n4].reshape(m4 // 4, 4, n4 // 4, 4)
        b4_max = np.max(np.abs(b4), axis=(1, 3))
        sp4 = float(np.mean(b4_max <= tau_blk))
    else:
        sp4 = sp8

    return sp8, sp4, has_outlier_blks


def _compute_banded_toeplitz_ssm(W32: np.ndarray, fro_sq: float) -> tuple[float, float, float, bool]:
    """
    Measure diagonal/banded energy concentration, Toeplitz constant-diagonal fit,
    and bidirectional Hankel low-rank (SSM) energy for square / near-square matrices.
    """
    M, N = W32.shape
    if fro_sq <= 1e-24 or min(M, N) < 16 or max(M, N) > 2048:
        return 0.0, 0.0, 0.0, False
    aspect = float(max(M, N)) / float(min(M, N))
    if aspect > 1.25:
        return 0.0, 0.0, 0.0, False

    S = min(M, N)
    W64 = W32[:S, :S].astype(np.float64)
    sub_e = float(np.sum(W64 * W64))
    if sub_e <= 1e-24:
        return 0.0, 0.0, 0.0, False

    # Band half-width <= min(24, max(8, S // 8))
    band_hw = min(24, max(8, S // 8))
    band_e = 0.0
    toep_e = 0.0
    for k in range(-band_hw, band_hw + 1):
        d = np.diagonal(W64, offset=k)
        band_e += float(np.dot(d, d))
        if k == 0:
            # Main diagonal is allowed to vary freely (exact diag(d0) in SR-SMC & Bi-YSSR!)
            toep_e += float(np.dot(d, d))
        else:
            mu = float(np.mean(d))
            toep_e += float(len(d)) * (mu * mu)

    banded_frac = min(1.0, band_e / fro_sq)
    toeplitz_frac = min(1.0, toep_e / fro_sq)

    # Bidirectional SSM Hankel test: off-diagonal blocks H_lo = W[S//2:, :S//2], H_hi = W[:S//2, S//2:]
    half = S // 2
    H_lo = W64[half:, :half]
    H_hi = W64[:half, half:]
    off_e = float(np.sum(H_lo * H_lo) + np.sum(H_hi * H_hi))
    if off_e <= 1e-12 * sub_e:
        ssm_hankel_frac = 1.0
    else:
        s_lo = np.linalg.svd(H_lo, full_matrices=False, compute_uv=False)
        s_hi = np.linalg.svd(H_hi, full_matrices=False, compute_uv=False)
        r4_e = float(np.sum(s_lo[:4] ** 2) + np.sum(s_hi[:4] ** 2))
        ssm_hankel_frac = min(1.0, r4_e / (off_e + 1e-30))

    # A matrix is banded/Toeplitz/SSM if either:
    #   - >= 95% energy inside the narrow diagonal band, OR
    #   - off-diagonal Hankel blocks are >= 98% captured by state_dim=4 bidirectional SSM
    #     AND local 8x8 diagonal + SSM captures structure (excluding pure low-rank which is checked separately)
    is_bts = bool(
        (banded_frac >= 0.95)
        or (toeplitz_frac >= 0.95)
        or (ssm_hankel_frac >= 0.985 and banded_frac >= 0.40)
    )
    return banded_frac, toeplitz_frac, ssm_hankel_frac, is_bts


def _factor_pair(n: int) -> tuple[int, int] | None:
    """Factor integer n into balanced (P, Q) with P >= 4, Q >= 4 for Kronecker check."""
    if n < 16:
        return None
    root = int(math.isqrt(n))
    for p in range(root, 3, -1):
        if n % p == 0:
            q = n // p
            if q >= 4:
                return p, q
    return None


def _compute_kronecker_separability(W32: np.ndarray, fro_sq: float) -> tuple[float, float]:
    """
    Compute exact nearest Kronecker product relative error ||W - A kron B||_F / ||W||_F
    and top-4 Kronecker-sum energy fraction via Van Loan-Pitsianis rearrangement SVD.
    """
    M, N = W32.shape
    if fro_sq <= 1e-24 or min(M, N) < 16 or max(M, N) > 1024:
        return 1.0, 0.0
    fp_m = _factor_pair(M)
    fp_n = _factor_pair(N)
    if fp_m is None or fp_n is None:
        return 1.0, 0.0
    P1, Q1 = fp_m
    P2, Q2 = fp_n
    # Rearranged matrix R(W) has shape (P1*P2, Q1*Q2)
    R_mat = (
        W32.astype(np.float64)
        .reshape(P1, Q1, P2, Q2)
        .transpose(0, 2, 1, 3)
        .reshape(P1 * P2, Q1 * Q2)
    )
    if min(R_mat.shape) > 256:
        return 1.0, 0.0
    s = np.linalg.svd(R_mat, full_matrices=False, compute_uv=False)
    e1 = float(s[0] * s[0]) / fro_sq
    e4 = float(np.sum(s[:4] ** 2)) / fro_sq
    rel_err = math.sqrt(max(0.0, 1.0 - min(1.0, e1)))
    return rel_err, min(1.0, e4)


def _compute_g4_energy(W32: np.ndarray, fro_sq: float) -> float:
    """Measure energy fraction in in-lane G4 XOR grades {0,1,2,3} of 8x8 blocks."""
    M, N = W32.shape
    if fro_sq <= 1e-24 or M < 8 or N < 8 or M * N > 1_048_576:
        return 0.5
    m8, n8 = (M // 8) * 8, (N // 8) * 8
    blks = W32[:m8, :n8].astype(np.float64).reshape(m8 // 8, 8, n8 // 8, 8).transpose(0, 2, 1, 3)
    idx_i = np.arange(8)
    g4_e = 0.0
    for g in range(4):
        c_g = blks[:, :, idx_i, idx_i ^ g]
        g4_e += float(np.sum(c_g * c_g))
    return min(1.0, g4_e / fro_sq)


def _analyze_calibration_activations(
    X_cal: np.ndarray | None,
    N: int,
) -> tuple[bool, float, float, float]:
    """Compute optional activation sparsity & channel-outlier metrics from X_cal (T, N)."""
    if X_cal is None:
        return False, 0.0, 1.0, 0.0
    X = np.asarray(X_cal, dtype=np.float32)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    if X.size == 0:
        return False, 0.0, 1.0, 0.0
    if X.shape[1] != N:
        # Gracefully accept padded/unpadded calibration width by slicing common columns
        cols = min(X.shape[1], N)
        X = X[:, :cols]

    X64 = X.astype(np.float64)
    rms_all = math.sqrt(float(np.mean(X64 * X64)))
    if rms_all <= 1e-12:
        return True, 1.0, 1.0, 1.0

    # Near-zero fraction & dynamic-skip estimate (threshold ~ 1e-2 * rms per sample)
    row_rms = np.sqrt(np.mean(X64 * X64, axis=1, keepdims=True)) + 1e-12
    near_zero_frac = float(np.mean(np.abs(X64) <= 1e-3 * row_rms))
    dyn_skip_est = float(np.mean(np.abs(X64) <= 0.05 * row_rms))

    # Channel outlier ratio: max_j rms(X[:, j]) / median_j rms(X[:, j])
    col_rms = np.sqrt(np.mean(X64 * X64, axis=0))
    med_col = float(np.median(col_rms))
    col_outlier_ratio = float(np.max(col_rms) / med_col) if med_col > 1e-12 else 1.0
    return True, near_zero_frac, col_outlier_ratio, dyn_skip_est


def analyze_matrix(
    W: np.ndarray,
    X_cal: np.ndarray | None = None,
    sink_ratio_thresh: float = 2.5,
) -> MatrixFeatures:
    """
    Zero-hardcode feature extraction for ANY 2D weight matrix W (M, N) and optional X_cal.
    """
    W32 = np.ascontiguousarray(W, dtype=np.float32)
    if W32.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {W32.shape}")
    M, N = int(W32.shape[0]), int(W32.shape[1])

    W_sq_sum = float(np.sum(W32.astype(np.float64) ** 2))
    fro = math.sqrt(W_sq_sum)
    rms = math.sqrt(W_sq_sum / float(max(1, M * N)))
    max_abs = float(np.max(np.abs(W32))) if W32.size > 0 else 0.0
    outlier_ratio = float(max_abs / (rms + 1e-12))

    is_giant_vocab = bool(M >= 16384 and M >= 4 * N)
    is_small_sensitive = bool((not is_giant_vocab) and min(M, N) <= 256 and (M * N) <= 262144)

    sink_rows, row_norm_ratio = detect_sink_rows(W32, ratio_thresh=sink_ratio_thresh)

    # Skip expensive structural probes on giant vocab heads (always Branch 5)
    if is_giant_vocab:
        r99, eff_rank_ratio = min(M, N), 1.0
        sp8, sp4, has_out_blk = 0.0, 0.0, False
        banded_frac, toep_frac, ssm_frac, is_bts = 0.0, 0.0, 0.0, False
        kron_err, kron_top4 = 1.0, 0.0
        g4_frac = 0.5
    else:
        r99, eff_rank_ratio = _fast_effective_rank(W32, W_sq_sum)
        sp8, sp4, has_out_blk = _compute_block_sparsity(W32, rms, max_abs)
        banded_frac, toep_frac, ssm_frac, is_bts = _compute_banded_toeplitz_ssm(W32, W_sq_sum)
        kron_err, kron_top4 = _compute_kronecker_separability(W32, W_sq_sum)
        g4_frac = _compute_g4_energy(W32, W_sq_sum)

    has_cal, act_nz, act_col_out, act_skip = _analyze_calibration_activations(X_cal, N)

    return MatrixFeatures(
        orig_m=M,
        orig_n=N,
        frobenius_norm=round(fro, 6),
        rms=round(rms, 6),
        max_abs=round(max_abs, 6),
        outlier_ratio=round(outlier_ratio, 4),
        r99=r99,
        effective_rank_ratio=round(eff_rank_ratio, 4),
        block_sparsity_8x8=round(sp8, 4),
        block_sparsity_4x4=round(sp4, 4),
        has_outlier_blocks=has_out_blk,
        banded_energy_frac=round(banded_frac, 4),
        toeplitz_energy_frac=round(toep_frac, 4),
        ssm_hankel_energy_frac=round(ssm_frac, 4),
        is_banded_toeplitz_ssm=is_bts,
        kron_rel_err=round(kron_err, 4),
        kron_top4_energy=round(kron_top4, 4),
        g4_energy_frac=round(g4_frac, 4),
        is_small_sensitive=is_small_sensitive,
        is_giant_vocab=is_giant_vocab,
        sink_rows=sink_rows,
        row_norm_max_to_median=round(row_norm_ratio, 4),
        has_calibration=has_cal,
        act_near_zero_frac=round(act_nz, 4),
        act_col_outlier_ratio=round(act_col_out, 4),
        act_dynamic_skip_est=round(act_skip, 4),
    )
