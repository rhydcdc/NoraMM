"""
Standalone bit-exact offline encoders, orthogonal transforms, quantization primitives,
and arbitrary-(M, N) auto-padding helpers for the CPU Non-Restoring Compiler.

Contains:
  - IEEE BF16 round-to-nearest-even (round_to_bf16_u16, bf16_to_f32)
  - Sylvester Walsh-Hadamard 128-point orthogonal transform (H128 / blk128)
  - Global exact orthogonal sign + WHT + lane-wise Householder transform (hh1_wd1) for ANY B >= 1
  - NF4 symmetric Gaussian Lloyd-Max (4-bit) alternating LS quantizer & _VP_IDX nibble packer
  - NF3 symmetric vpxor (3-bit) & NF3_F32 quantizers + leak-free Cholesky-damped GPTQ
  - u8_rel micro-scale quantizer (1 BF16 unit + B x uint8 relative micro-scales)
  - All binary weight slab encoders (4-row int8/NF4/NF3, 1-row NF4/NF3, fused W_gate+W_up NF4,
    Design A Kc=16 column-major W_down NF4/NF3, 32-row Four-Russians 1-bit LM-head,
    and FP32/BF16/GGML Q4_0 baselines)
  - Arbitrary (M, N) auto-padding and zero-error output slicing helpers
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

DEFAULT_SENTINEL_BYTES = 64

# ==============================================================================
# Core Constants & LUTs
# ==============================================================================
NF4_I8 = np.array(
    [-127, -96, -75, -58, -44, -31, -18, -6, 6, 18, 31, 44, 58, 75, 96, 127],
    dtype=np.int8,
)
NF4_U8 = (NF4_I8.astype(np.int32) + 128).astype(np.uint8)
assert NF4_U8.tolist() == [1, 32, 53, 70, 84, 97, 110, 122, 134, 146, 159, 172, 186, 203, 224, 255]
NF4_GAUSS_MAX = 2.733629

# AVX2 _mm256_packs_epi32 + _mm256_packs_epi16 byte order (zero-permute signed int8 input quant)
_VP_IDX = np.array([
    0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27,
    4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31,
], dtype=np.int32)

# Bit-exact BF16 low/high byte LUTs for NF4_I8 centroids (used by W_down Design A NF4)
_NF4_F32_U32 = NF4_I8.astype(np.float32).view(np.uint32)
assert np.all((_NF4_F32_U32 & np.uint32(0xFFFF)) == 0), "NF4_I8 must be bit-exact in BF16"
_NF4_BF16_U16 = (_NF4_F32_U32 >> np.uint32(16)).astype(np.uint16)
_NF4_BF16_LO = (_NF4_BF16_U16 & np.uint16(0xFF)).astype(np.uint8)
_NF4_BF16_HI = ((_NF4_BF16_U16 >> np.uint16(8)) & np.uint16(0xFF)).astype(np.uint8)

# 32-row packing order for zero-convert BF16-VPSHUFB unpack -> linear rows 0..31
_BF16_PAIR_IDX = np.array([
     0,  8,  1,  9,  2, 10,  3, 11,
    16, 24, 17, 25, 18, 26, 19, 27,
     4, 12,  5, 13,  6, 14,  7, 15,
    20, 28, 21, 29, 22, 30, 23, 31,
], dtype=np.int32)

# Deterministic SplitMix64 seeds matching C11 runtime bit-for-bit
SEED_S1_BASE = 0x9E3779B97F4A7C15
SEED_S2_BASE = 0xBF58476D1CE4E5B9


def _compute_nf3_gauss() -> tuple[np.ndarray, np.ndarray]:
    half = 4
    grid = np.linspace(0.0, 7.0, 70001, dtype=np.float64)
    pdf = np.exp(-0.5 * grid * grid) / math.sqrt(2.0 * math.pi)
    c = np.linspace(0.15, 2.8, half, dtype=np.float64)
    for _ in range(300):
        bounds = np.empty(half + 1, dtype=np.float64)
        bounds[0] = 0.0
        bounds[1:half] = 0.5 * (c[:-1] + c[1:])
        bounds[half] = 7.0
        c_new = np.empty_like(c)
        for k in range(half):
            mask = (grid >= bounds[k]) & (grid < bounds[k + 1])
            w = pdf[mask]
            c_new[k] = np.sum(grid[mask] * w) / (np.sum(w) + 1e-30)
        if np.max(np.abs(c_new - c)) < 1e-12:
            c = c_new
            break
        c = c_new
    c_sym = np.concatenate([-c[::-1], c])
    c_f32 = (c_sym / c_sym[-1]).astype(np.float32)
    return c_sym, c_f32


NF3_GAUSS_F64, NF3_F32 = _compute_nf3_gauss()
NF3_GAUSS_MAX = float(NF3_GAUSS_F64[-1])

NF3_POS_U8 = np.array([142, 172, 207, 255], dtype=np.uint8)
NF3_SYM_X2 = np.array([-255, -159, -89, -29, 29, 89, 159, 255], dtype=np.int32)
NF3_SYM_F64 = NF3_SYM_X2.astype(np.float64) * 0.5
NF3_SYM_F32 = NF3_SYM_F64.astype(np.float32)


# ==============================================================================
# IEEE BF16 Helpers
# ==============================================================================
def round_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Round float32 array to IEEE BF16 (uint16) using round-to-nearest-even."""
    x = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = x.view(np.uint32)
    rounding = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return ((u32 + rounding) >> np.uint32(16)).astype(np.uint16)


def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    """Convert uint16 IEEE BF16 array to float32."""
    u = np.ascontiguousarray(u16, dtype=np.uint16)
    return (u.astype(np.uint32) << np.uint32(16)).view(np.float32)


def round_to_bf16_f32(arr: np.ndarray) -> np.ndarray:
    """Round float32 array to BF16 precision and return as float32."""
    return bf16_to_f32(round_to_bf16_u16(arr))


# ==============================================================================
# Orthogonal Transforms: H_128 (blk128) & Global hh1_wd1 (for ANY B >= 1)
# ==============================================================================
def make_hadamard(n: int) -> np.ndarray:
    """Construct normalized Sylvester Hadamard matrix H_n (H_n @ H_n^T = I_n)."""
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Hadamard size must be a positive power of 2, got {n}")
    H = np.array([[1.0]], dtype=np.float64)
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return (H / math.sqrt(n)).astype(np.float64)


H128 = make_hadamard(128)
assert np.max(np.abs(H128 @ H128.T - np.eye(128))) < 1e-13


def _splitmix64_next(state: int) -> tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF
    return state, z


def make_global_sign_masks(
    N: int,
    tag: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate deterministic +-1 float64 vectors (s1, s2) and matching uint32 XOR masks
    (s1_xor, s2_xor) for any N = 128 * B (B >= 1). Matches C11 splitmix64 bit-for-bit.
    """
    if N <= 0 or N % 128 != 0:
        raise ValueError(f"Expected N > 0 and N % 128 == 0, got {N}")
    st1 = (SEED_S1_BASE ^ ((N * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF) ^ (tag * 0x517CC1B727220A95)) & 0xFFFFFFFFFFFFFFFF
    st2 = (SEED_S2_BASE ^ ((N * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF) ^ (tag * 0x517CC1B727220A95)) & 0xFFFFFFFFFFFFFFFF

    s1_xor = np.empty(N, dtype=np.uint32)
    s2_xor = np.empty(N, dtype=np.uint32)
    for i in range(0, N, 64):
        st1, w1 = _splitmix64_next(st1)
        st2, w2 = _splitmix64_next(st2)
        for bit in range(64):
            s1_xor[i + bit] = np.uint32(0x80000000) if ((w1 >> bit) & 1) else np.uint32(0)
            s2_xor[i + bit] = np.uint32(0x80000000) if ((w2 >> bit) & 1) else np.uint32(0)

    s1 = np.where(s1_xor != 0, -1.0, 1.0).astype(np.float64)
    s2 = np.where(s2_xor != 0, -1.0, 1.0).astype(np.float64)
    return s1, s2, s1_xor, s2_xor


def _apply_h128_rows(Z: np.ndarray) -> np.ndarray:
    orig = Z.shape
    N = orig[-1]
    B = N // 128
    return (Z.reshape(-1, B, 128) @ H128).reshape(orig)


def _apply_householder_B_rows(Z: np.ndarray) -> np.ndarray:
    """
    Lane-wise Householder P_B = I_B - (2/B) 1_B 1_B^T across B blocks of (..., 128*B).
    Exact symmetric orthogonal P_B = P_B^T = P_B^{-1} for EVERY B >= 1 (at B=1, P_1 = -I).
    """
    orig = Z.shape
    N = orig[-1]
    B = N // 128
    X = Z.reshape(-1, B, 128)
    s = np.sum(X, axis=1, keepdims=True) * (2.0 / float(B))
    return (X - s).reshape(orig)


def apply_right_wht128(W: np.ndarray, signs: np.ndarray | None = None) -> np.ndarray:
    """Right-side block-local WHT: W' = (W * signs) @ (I_B x H_128^T)."""
    M, N = W.shape
    if N <= 0 or N % 128 != 0:
        raise ValueError(f"Expected N > 0 and N % 128 == 0, got {N}")
    Z = np.asarray(W, dtype=np.float64)
    if signs is not None:
        Z = Z * np.asarray(signs, dtype=np.float64)[None, :]
    nb = N // 128
    Z = (Z.reshape(M, nb, 128) @ H128.T).reshape(M, N)
    return Z.astype(np.float32)


def apply_hh1(
    X: np.ndarray,
    inverse: bool = False,
    s1: np.ndarray | None = None,
    tag: int = 0,
    out_dtype=np.float32,
) -> np.ndarray:
    """
    Global exact orthogonal 1-pass transform hh1 / hh1_wd1 for ANY B >= 1 (N = 128 * B):
      Forward : R   = P_B @ (I_B x H_128) @ S_1
      Inverse : R^T = S_1 @ (I_B x H_128) @ P_B
    Satisfies ||R^T R - I||_max < 1e-14 and ||R^T (R x) - x||_max < 1e-14 for every B >= 1.
    """
    Z = np.asarray(X, dtype=np.float64)
    N = Z.shape[-1]
    if N <= 0 or N % 128 != 0:
        raise ValueError(f"Expected last dim N > 0 and N % 128 == 0, got {N}")
    if s1 is None:
        s1, _, _, _ = make_global_sign_masks(N, tag=tag)
    else:
        s1 = np.asarray(s1, dtype=np.float64)

    if not inverse:
        Z = Z * s1
        Z = _apply_h128_rows(Z)
        Z = _apply_householder_B_rows(Z)
    else:
        Z = _apply_householder_B_rows(Z)
        Z = _apply_h128_rows(Z)
        Z = Z * s1
    return Z.astype(out_dtype)


def apply_transform_rows(
    X: np.ndarray,
    kind: str = "hh1_wd1",
    inverse: bool = False,
    s1: np.ndarray | None = None,
    s2: np.ndarray | None = None,
    tag: int = 0,
    out_dtype=np.float32,
) -> np.ndarray:
    """
    Apply orthogonal transform R (or R^T if inverse=True) along the last axis of X (..., N=128*B).
      - kind="none"    : identity
      - kind="blk128"  : (optional S_1) -> I_B x H_128
      - kind="hh1" / "hh1_wd1" : S_1 -> I_B x H_128 -> Householder P_B
      - kind="hh2"     : S_1 -> I_B x H_128 -> P_B -> S_2 -> I_B x H_128
    """
    Z = np.asarray(X, dtype=np.float64)
    if kind == "none":
        return Z.astype(out_dtype)
    N = Z.shape[-1]
    if N <= 0 or N % 128 != 0:
        raise ValueError(f"Expected N > 0 and N % 128 == 0, got {N}")

    if kind == "blk128":
        if s1 is not None and not inverse:
            Z = Z * np.asarray(s1, dtype=np.float64)
        Z = _apply_h128_rows(Z)
        if s1 is not None and inverse:
            Z = Z * np.asarray(s1, dtype=np.float64)
        return Z.astype(out_dtype)

    if kind in ("hh1", "hh1_wd1"):
        return apply_hh1(Z, inverse=inverse, s1=s1, tag=tag, out_dtype=out_dtype)

    if kind == "hh2":
        if s1 is None or s2 is None:
            s1_d, s2_d, _, _ = make_global_sign_masks(N, tag=tag)
            s1 = s1_d if s1 is None else np.asarray(s1, dtype=np.float64)
            s2 = s2_d if s2 is None else np.asarray(s2, dtype=np.float64)
        if not inverse:
            Z = Z * s1
            Z = _apply_h128_rows(Z)
            Z = _apply_householder_B_rows(Z)
            Z = Z * s2
            Z = _apply_h128_rows(Z)
        else:
            Z = _apply_h128_rows(Z)
            Z = Z * s2
            Z = _apply_householder_B_rows(Z)
            Z = _apply_h128_rows(Z)
            Z = Z * s1
        return Z.astype(out_dtype)

    raise ValueError(f"Unknown transform kind: {kind!r}")


def apply_left_transform_cols(
    W: np.ndarray,
    kind: str = "hh1_wd1",
    inverse: bool = False,
    s1: np.ndarray | None = None,
    tag: int = 0,
    out_dtype=np.float32,
) -> np.ndarray:
    """Apply left-side orthogonal transform R @ W (or R^T @ W) along axis 0 (M = 128*B)."""
    Wt = np.ascontiguousarray(W.T, dtype=np.float64)
    Yt = apply_transform_rows(Wt, kind=kind, inverse=inverse, s1=s1, tag=tag, out_dtype=out_dtype)
    return np.ascontiguousarray(Yt.T, dtype=out_dtype)


def verify_orthogonality(
    N: int,
    kinds: tuple[str, ...] = ("blk128", "hh1_wd1"),
) -> dict:
    """Explicitly construct R (N x N) and verify ||R^T R - I||_max < 1e-14 and exact inverse."""
    I_N = np.eye(N, dtype=np.float64)
    rng = np.random.default_rng(12345 + N)
    x = rng.standard_normal((8, N)).astype(np.float64)
    res: dict = {}
    for k in kinds:
        R_T = apply_transform_rows(I_N, k, inverse=False, out_dtype=np.float64)
        R = R_T.T
        err_rtr = float(np.max(np.abs(R.T @ R - I_N)))
        err_rrt = float(np.max(np.abs(R @ R.T - I_N)))
        y = apply_transform_rows(x, k, inverse=False, out_dtype=np.float64)
        x_rec = apply_transform_rows(y, k, inverse=True, out_dtype=np.float64)
        err_inv = float(np.max(np.abs(x_rec - x)))
        res[k] = {
            "N": N,
            "B": N // 128,
            "max_abs_RtR_minus_I": err_rtr,
            "max_abs_RRt_minus_I": err_rrt,
            "max_abs_inv_err": err_inv,
            "pass": bool(err_rtr < 1e-14 and err_rrt < 1e-14 and err_inv < 1e-14),
        }
    return res


# ==============================================================================
# Arbitrary (M, N) Auto-Padding & Output Slicing Helpers
# ==============================================================================
def pad_dim(dim: int, align: int) -> int:
    """Round positive integer dim up to the next multiple of align."""
    if dim <= 0:
        raise ValueError(f"Dimension must be positive, got {dim}")
    if align <= 1:
        return int(dim)
    return ((int(dim) + int(align) - 1) // int(align)) * int(align)


def pad_vocab_32(vocab: int) -> int:
    return pad_dim(vocab, 32)


def pad_matrix_2d(
    W: np.ndarray,
    align_m: int = 4,
    align_n: int = 128,
) -> tuple[np.ndarray, dict[str, int]]:
    """
    Zero-pad any 2D weight matrix W of shape (orig_m, orig_n) to (pad_m, pad_n)
    aligned to (align_m, align_n), returning (W_pad_f32, shape_meta).
    """
    W32 = np.ascontiguousarray(W, dtype=np.float32)
    if W32.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {W32.shape}")
    orig_m, orig_n = int(W32.shape[0]), int(W32.shape[1])
    pad_m = pad_dim(orig_m, align_m)
    pad_n = pad_dim(orig_n, align_n)
    meta = {
        "orig_m": orig_m,
        "orig_n": orig_n,
        "pad_m": pad_m,
        "pad_n": pad_n,
        "align_m": int(align_m),
        "align_n": int(align_n),
    }
    if pad_m == orig_m and pad_n == orig_n:
        return W32, meta
    W_pad = np.zeros((pad_m, pad_n), dtype=np.float32)
    W_pad[:orig_m, :orig_n] = W32
    return W_pad, meta


def pad_bias_1d(
    b: np.ndarray | None,
    align_m: int = 4,
    pad_m: int | None = None,
) -> tuple[np.ndarray | None, dict[str, int]]:
    """Zero-pad optional 1D bias vector to pad_m (or next multiple of align_m)."""
    if b is None:
        return None, {"orig_m": 0, "pad_m": int(pad_m or 0)}
    b32 = np.ascontiguousarray(b, dtype=np.float32).reshape(-1)
    orig_m = int(b32.shape[0])
    target_m = int(pad_m) if pad_m is not None else pad_dim(orig_m, align_m)
    if target_m < orig_m:
        raise ValueError(f"pad_m={target_m} < orig_m={orig_m}")
    meta = {"orig_m": orig_m, "pad_m": target_m}
    if target_m == orig_m:
        return b32, meta
    b_pad = np.zeros(target_m, dtype=np.float32)
    b_pad[:orig_m] = b32
    return b_pad, meta


def pad_vector_1d(x: np.ndarray, pad_n: int) -> np.ndarray:
    """Zero-pad a 1D activation vector x (orig_n,) to (pad_n,)."""
    x32 = np.ascontiguousarray(x, dtype=np.float32).reshape(-1)
    if x32.shape[0] == pad_n:
        return x32
    if x32.shape[0] > pad_n:
        raise ValueError(f"Vector length {x32.shape[0]} exceeds pad_n={pad_n}")
    out = np.zeros(pad_n, dtype=np.float32)
    out[: x32.shape[0]] = x32
    return out


def slice_output_1d(y_pad: np.ndarray, orig_m: int) -> np.ndarray:
    """Slice padded 1D output back to exact (orig_m,) with zero error."""
    return np.ascontiguousarray(y_pad[:orig_m], dtype=np.float32)


def slice_output_2d(Y_pad: np.ndarray, orig_m: int) -> np.ndarray:
    """Slice padded 2D batched output (..., pad_m) back to (..., orig_m)."""
    return np.ascontiguousarray(Y_pad[..., :orig_m], dtype=np.float32)


# ==============================================================================
# NF4 / NF3 / GPTQ / u8_rel Quantization Primitives
# ==============================================================================
def _try_get_torch_quant_device() -> Any | None:
    """Return ('cuda' or 'cpu', torch) for accelerated bit-exact ALS quantization, or None."""
    try:
        import torch  # noqa: PLC0415
    except Exception:
        return None
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return dev, torch


def _quantize_blk128_als_torch(
    B_all_f32: np.ndarray,
    centroids_f32: np.ndarray,
    s_init_coeff: float,
    amax_div: float,
    n_iter: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Bit-exact PyTorch (CUDA or multi-threaded CPU) alternating-LS block-128 quantizer.
    Matches the pure-NumPy reference to 100% exact BF16 scales and indices while running
    up to ~80x faster on GPU during full-LLM compilation.
    """
    R = int(B_all_f32.shape[0])
    if R < 512:
        return None
    info = _try_get_torch_quant_device()
    if info is None:
        return None
    dev, torch = info

    C_f32 = torch.tensor(np.asarray(centroids_f32, dtype=np.float32), device=dev, dtype=torch.float32)
    C_f64 = C_f32.to(torch.float64)
    mids = 0.5 * (C_f32[:-1] + C_f32[1:])

    B_host = torch.from_numpy(np.ascontiguousarray(B_all_f32, dtype=np.float32))
    best_idx_out = np.empty((R, 128), dtype=np.uint8)
    best_s_out = np.empty(R, dtype=np.uint16)

    chunk = 65536 if dev == "cuda" else 16384
    with torch.no_grad():
        for r0 in range(0, R, chunk):
            r1 = min(r0 + chunk, R)
            B32 = B_host[r0:r1].to(dev, non_blocking=False)
            B64 = B32.to(torch.float64)
            rms = torch.sqrt(torch.mean(B64 * B64, dim=1)).to(torch.float32)
            amax = torch.amax(torch.abs(B32), dim=1)
            s_init = torch.where(rms > 1e-12, s_init_coeff * rms, amax / amax_div)
            s_init = torch.where(s_init > 1e-12, s_init, torch.ones_like(s_init))

            best_mse = torch.full((r1 - r0,), float("inf"), device=dev, dtype=torch.float64)
            best_idx = torch.zeros((r1 - r0, 128), device=dev, dtype=torch.uint8)
            best_s_bf16 = torch.zeros((r1 - r0,), device=dev, dtype=torch.bfloat16)

            for mult in (0.85, 1.0, 1.18):
                s = s_init * mult
                for _ in range(n_iter):
                    safe_s = torch.where(s > 1e-12, s, torch.ones_like(s))
                    idx = torch.bucketize(B32 / safe_s[:, None], mids)
                    q = C_f64[idx]
                    num = torch.sum(q * B64, dim=1)
                    den = torch.sum(q * q, dim=1)
                    s = torch.where(den > 1e-12, num / den, torch.zeros_like(num)).to(torch.float32)
                s_b16 = s.to(torch.bfloat16)
                s_f32 = s_b16.to(torch.float32)
                safe_s = torch.where(s_f32 > 1e-12, s_f32, torch.ones_like(s_f32))
                idx = torch.bucketize(B32 / safe_s[:, None], mids).to(torch.uint8)
                q = C_f64[idx.long()]
                err = B64 - q * s_f32.to(torch.float64)[:, None]
                mse = torch.mean(err * err, dim=1)
                better = mse < best_mse
                best_mse = torch.where(better, mse, best_mse)
                best_idx = torch.where(better[:, None], idx, best_idx)
                best_s_bf16 = torch.where(better, s_b16, best_s_bf16)

            best_idx_out[r0:r1] = best_idx.cpu().numpy()
            best_s_out[r0:r1] = best_s_bf16.view(torch.uint16).cpu().numpy()

    return best_idx_out, best_s_out


def quantize_nf4_blk128(W: np.ndarray, n_iter: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized MSE-optimal alternating LS NF4 quantization on 128-col blocks."""
    M, N = W.shape
    if N <= 0 or N % 128 != 0:
        raise ValueError(f"Expected N > 0 and N % 128 == 0, got {N}")
    n_blks = N // 128
    B32 = np.ascontiguousarray(W, dtype=np.float32).reshape(M * n_blks, 128)
    fast = _quantize_blk128_als_torch(
        B32, NF4_I8.astype(np.float32), NF4_GAUSS_MAX / 127.0, 127.0, n_iter
    )
    if fast is not None:
        return fast[0].reshape(M, n_blks, 128), fast[1].reshape(M, n_blks)

    R = B32.shape[0]
    C = NF4_I8.astype(np.float32)
    mids = 0.5 * (C[:-1] + C[1:])

    B64 = B32.astype(np.float64)
    rms = np.sqrt(np.mean(B64 * B64, axis=1)).astype(np.float32)
    amax = np.max(np.abs(B32), axis=1)
    s_init = np.where(rms > 1e-12, (NF4_GAUSS_MAX / 127.0) * rms, amax / 127.0).astype(np.float32)
    s_init = np.where(s_init > 1e-12, s_init, 1.0)

    best_mse = np.full(R, np.inf, dtype=np.float64)
    best_idx = np.zeros((R, 128), dtype=np.uint8)
    best_s_u16 = np.zeros(R, dtype=np.uint16)

    for mult in (0.85, 1.0, 1.18):
        s = (s_init * mult).astype(np.float32)
        for _ in range(n_iter):
            safe_s = np.where(s > 1e-12, s, 1.0)
            idx = np.searchsorted(mids, B32 / safe_s[:, None])
            q = NF4_I8[idx].astype(np.float64)
            num = np.sum(q * B64, axis=1)
            den = np.sum(q * q, axis=1)
            s = np.where(den > 1e-12, num / den, 0.0).astype(np.float32)
        s_u16 = round_to_bf16_u16(s)
        s_bf16 = bf16_to_f32(s_u16)
        safe_s = np.where(s_bf16 > 1e-12, s_bf16, 1.0)
        idx = np.searchsorted(mids, B32 / safe_s[:, None]).astype(np.uint8)
        q = NF4_I8[idx].astype(np.float64)
        err = B64 - q * s_bf16.astype(np.float64)[:, None]
        mse = np.mean(err * err, axis=1)
        better = mse < best_mse
        best_mse[better] = mse[better]
        best_idx[better] = idx[better]
        best_s_u16[better] = s_u16[better]

    return best_idx.reshape(M, n_blks, 128), best_s_u16.reshape(M, n_blks)


def pack_nf4_128_vp_nibbles(idx_u8: np.ndarray) -> np.ndarray:
    """Pack (..., 128) uint8 NF4 indices (0..15) into (..., 64) bytes in AVX2 _VP_IDX order."""
    orig_shape = idx_u8.shape[:-1]
    X = idx_u8.reshape(-1, 128)
    c0 = X[:, 0:32][:, _VP_IDX]
    c1 = X[:, 32:64][:, _VP_IDX]
    c2 = X[:, 64:96][:, _VP_IDX]
    c3 = X[:, 96:128][:, _VP_IDX]
    out = np.empty((X.shape[0], 64), dtype=np.uint8)
    out[:, 0:32] = (c0 & 0x0F) | ((c1 & 0x0F) << 4)
    out[:, 32:64] = (c2 & 0x0F) | ((c3 & 0x0F) << 4)
    return out.reshape(*orig_shape, 64)


def quantize_nf3_sym_blk128(B_all: np.ndarray, n_iter: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """MSE-optimal alternating LS quantization on (R, 128) blocks to NF3_SYM_F64."""
    R, Nb = B_all.shape
    if Nb != 128:
        raise ValueError(f"Expected block width 128, got {Nb}")
    B32 = np.ascontiguousarray(B_all, dtype=np.float32)
    fast = _quantize_blk128_als_torch(
        B32, NF3_SYM_F32, NF3_GAUSS_MAX / 127.5, 127.5, n_iter
    )
    if fast is not None:
        return fast[0], fast[1]

    B64 = B32.astype(np.float64)
    C = NF3_SYM_F32
    mids = 0.5 * (C[:-1] + C[1:])

    rms = np.sqrt(np.mean(B64 * B64, axis=1)).astype(np.float32)
    amax = np.max(np.abs(B32), axis=1)
    s_init = np.where(rms > 1e-12, (NF3_GAUSS_MAX / 127.5) * rms, amax / 127.5).astype(np.float32)
    s_init = np.where(s_init > 1e-12, s_init, 1.0)

    best_mse = np.full(R, np.inf, dtype=np.float64)
    best_idx = np.zeros((R, 128), dtype=np.uint8)
    best_s_u16 = np.zeros(R, dtype=np.uint16)

    for mult in (0.85, 1.0, 1.18):
        s = (s_init * mult).astype(np.float32)
        for _ in range(n_iter):
            safe_s = np.where(s > 1e-12, s, 1.0)
            idx = np.searchsorted(mids, B32 / safe_s[:, None])
            q = NF3_SYM_F64[idx]
            num = np.sum(q * B64, axis=1)
            den = np.sum(q * q, axis=1)
            s = np.where(den > 1e-12, num / den, 0.0).astype(np.float32)
        s_u16 = round_to_bf16_u16(s)
        s_bf16 = bf16_to_f32(s_u16)
        safe_s = np.where(s_bf16 > 1e-12, s_bf16, 1.0)
        idx = np.searchsorted(mids, B32 / safe_s[:, None]).astype(np.uint8)
        q = NF3_SYM_F64[idx]
        err = B64 - q * s_bf16.astype(np.float64)[:, None]
        mse = np.mean(err * err, axis=1)
        better = mse < best_mse
        best_mse[better] = mse[better]
        best_idx[better] = idx[better]
        best_s_u16[better] = s_u16[better]

    return best_idx, best_s_u16


def quantize_nf3_f32_blk128(W: np.ndarray, n_iter: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """MSE-optimal alternating LS NF3_F32 (Lloyd-Max float32 centroids in [-1,1]) on 128-col blocks."""
    M, N = W.shape
    if N <= 0 or N % 128 != 0:
        raise ValueError(f"Expected N > 0 and N % 128 == 0, got {N}")
    n_blks = N // 128
    B32 = np.ascontiguousarray(W, dtype=np.float32).reshape(M * n_blks, 128)
    fast = _quantize_blk128_als_torch(
        B32, NF3_F32.astype(np.float32), NF3_GAUSS_MAX, 1.0, n_iter
    )
    if fast is not None:
        return fast[0].reshape(M, n_blks, 128), fast[1].reshape(M, n_blks)

    R = B32.shape[0]
    B64 = B32.astype(np.float64)
    C = NF3_F32.astype(np.float32)
    mids = 0.5 * (C[:-1] + C[1:])

    rms = np.sqrt(np.mean(B64 * B64, axis=1)).astype(np.float32)
    amax = np.max(np.abs(B32), axis=1)
    s_init = np.where(rms > 1e-12, NF3_GAUSS_MAX * rms, amax).astype(np.float32)
    s_init = np.where(s_init > 1e-12, s_init, 1.0)

    best_mse = np.full(R, np.inf, dtype=np.float64)
    best_idx = np.zeros((R, 128), dtype=np.uint8)
    best_s_u16 = np.zeros(R, dtype=np.uint16)

    for mult in (0.85, 1.0, 1.18):
        s = (s_init * mult).astype(np.float32)
        for _ in range(n_iter):
            safe_s = np.where(s > 1e-12, s, 1.0)
            idx = np.searchsorted(mids, B32 / safe_s[:, None])
            q = C[idx].astype(np.float64)
            num = np.sum(q * B64, axis=1)
            den = np.sum(q * q, axis=1)
            s = np.where(den > 1e-12, num / den, 0.0).astype(np.float32)
        s_u16 = round_to_bf16_u16(s)
        s_bf16 = bf16_to_f32(s_u16)
        safe_s = np.where(s_bf16 > 1e-12, s_bf16, 1.0)
        idx = np.searchsorted(mids, B32 / safe_s[:, None]).astype(np.uint8)
        q = C[idx].astype(np.float64)
        err = B64 - q * s_bf16.astype(np.float64)[:, None]
        mse = np.mean(err * err, axis=1)
        better = mse < best_mse
        best_mse[better] = mse[better]
        best_idx[better] = idx[better]
        best_s_u16[better] = s_u16[better]

    return best_idx.reshape(M, n_blks, 128), best_s_u16.reshape(M, n_blks)


def encode_nf3_gptq_blk128(
    W_rot: np.ndarray,
    X_calib_rot: np.ndarray,
    damp_alpha: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Leak-free GPTQ/Hessian column compensation for symmetric 3-bit NF3_U8 vpxor blk128."""
    M, N = W_rot.shape
    if N <= 0 or N % 128 != 0:
        raise ValueError(f"Expected N > 0 and N % 128 == 0, got {N}")
    n_blks = N // 128

    X64 = np.asarray(X_calib_rot, dtype=np.float64)
    H = (X64.T @ X64) / float(max(1, X64.shape[0]))
    diag_mean = float(np.mean(np.diag(H)))
    damp = max(damp_alpha * diag_mean, 1e-6)
    H[np.diag_indices(N)] += damp

    L_H = np.linalg.cholesky(H)
    H_inv = np.linalg.solve(L_H.T, np.linalg.solve(L_H, np.eye(N, dtype=np.float64)))
    H_inv = 0.5 * (H_inv + H_inv.T)
    Hinv_U = np.linalg.cholesky(H_inv).T

    W_cur = W_rot.astype(np.float64).copy()
    idx_out = np.empty((M, n_blks, 128), dtype=np.uint8)
    scales_half_u16 = np.empty((M, n_blks), dtype=np.uint16)

    C_f64 = NF3_SYM_F64
    mids_f64 = 0.5 * (C_f64[:-1] + C_f64[1:])

    for b in range(n_blks):
        c0 = b * 128
        c1 = c0 + 128
        _, s_u16 = quantize_nf3_sym_blk128(W_cur[:, c0:c1].astype(np.float32), n_iter=4)
        s_bf16_f32 = bf16_to_f32(s_u16)
        s_half_u16 = round_to_bf16_u16(s_bf16_f32 * 0.5)
        scales_half_u16[:, b] = s_half_u16

        s_bf16 = s_bf16_f32.astype(np.float64)
        safe_s = np.where(s_bf16 > 1e-12, s_bf16, 1.0)

        W_blk = W_cur[:, c0:c1].copy()
        Err_blk = np.empty((M, 128), dtype=np.float64)

        for j in range(128):
            w_col = W_blk[:, j]
            idx = np.searchsorted(mids_f64, w_col / safe_s).astype(np.uint8)
            idx_out[:, b, j] = idx
            q_val = C_f64[idx] * s_bf16
            d = Hinv_U[c0 + j, c0 + j]
            err = (w_col - q_val) / d
            Err_blk[:, j] = err
            if j + 1 < 128:
                W_blk[:, j + 1 :] -= np.outer(err, Hinv_U[c0 + j, c0 + j + 1 : c1])

        if c1 < N:
            W_cur[:, c1:] -= Err_blk @ Hinv_U[c0:c1, c1:]

    return idx_out, scales_half_u16


def pack_nf3_sym_128_vp_12b(idx_u8: np.ndarray) -> np.ndarray:
    """Pack (..., 128) uint8 NF3 indices (0..7) into (..., 4, 12) bytes in _VP_IDX order."""
    orig_shape = idx_u8.shape[:-1]
    X = idx_u8.reshape(-1, 4, 32)[:, :, _VP_IDX]
    K = X.shape[0]
    sign = (X < 4).astype(np.uint8)
    mag = np.where(X < 4, 3 - X, X - 4).astype(np.uint8)

    out = np.empty((K, 4, 12), dtype=np.uint8)
    out[:, :, 0:8] = (
        mag[:, :, 0:8]
        | (mag[:, :, 8:16] << 2)
        | (mag[:, :, 16:24] << 4)
        | (mag[:, :, 24:32] << 6)
    )
    bits = (1 << np.arange(8, dtype=np.uint8))[None, None, None, :]
    sign_4x8 = sign.reshape(K, 4, 4, 8)
    out[:, :, 8:12] = np.sum(sign_4x8 * bits, axis=-1, dtype=np.uint8)
    return out.reshape(*orig_shape, 4, 12)


def quantize_u8_rel_scales(
    scales_u16: np.ndarray,
    extra_div: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert (M, B) uint16 BF16 block scales into u8_rel micro-scales:
      s_row_unit_u16 (M,)    : bf16(s_max / (255.0 * extra_div))
      q_rel_u8       (M, B)  : uint8(round(s_blk / s_max * 255))
    """
    s_f64 = bf16_to_f32(scales_u16).astype(np.float64)
    s_max = np.max(s_f64, axis=1)
    safe_max = np.where(s_max > 1e-30, s_max, 1.0)
    q_rel = np.clip(np.rint(s_f64 / safe_max[:, None] * 255.0), 0.0, 255.0).astype(np.uint8)
    s_unit_u16 = round_to_bf16_u16((s_max / (255.0 * extra_div)).astype(np.float32))
    return s_unit_u16, q_rel


# ==============================================================================
# Binary Weight Slab Encoders (All 10 Production + 3 Baseline Layouts)
# ==============================================================================
def _pad_sentinel(raw: bytes, pad_bytes: int = DEFAULT_SENTINEL_BYTES) -> bytes:
    return raw + (b"\x00" * pad_bytes) if pad_bytes > 0 else raw


def encode_sink_rows_bf16(
    W_orig: np.ndarray,
    sink_rows: list[int] | np.ndarray | None,
) -> tuple[np.ndarray, bytes]:
    """Extract arbitrary exact BF16 sink rows from an unrotated 2D weight matrix (M, N)."""
    if sink_rows is None or len(sink_rows) == 0:
        return np.zeros(0, dtype=np.uint32), b""
    idx = np.asarray(sink_rows, dtype=np.uint32).reshape(-1)
    M = W_orig.shape[0]
    if np.any(idx >= M):
        raise ValueError(f"sink_rows index out of range for M={M}: {idx.tolist()}")
    rows = np.ascontiguousarray(W_orig[idx, :], dtype=np.float32)
    return idx, round_to_bf16_u16(rows).tobytes()


def encode_int8_u8rel_4row(
    W_rot: np.ndarray,
    pad_bytes: int = DEFAULT_SENTINEL_BYTES,
) -> bytes:
    """
    Encode (M, 128*B) rotated matrix into 8-bit w_u8 = w_i8 + 128 with u8_rel:
      Per 4-row group (rg_stride = 8 + 516 * B):
        - bytes 0..7              : 4 x uint16 bf16 s_row_unit[0..3]
        - for b in 0..B-1 (516 B) : 4 x uint8 q_rel + 4 x 128 B w_u8 in _VP_IDX order
    """
    M, N = W_rot.shape
    if M % 4 != 0 or N % 128 != 0 or N <= 0:
        raise ValueError(f"Expected (M%4==0, N%128==0), got {(M, N)}")
    n_rg = M // 4
    n_blks = N // 128
    rg_stride = 8 + 516 * n_blks

    Wb = np.ascontiguousarray(W_rot, dtype=np.float32).reshape(M, n_blks, 128)
    amax = np.max(np.abs(Wb), axis=2)
    sc_raw = np.where(amax > 1e-12, amax / 127.0, 0.0).astype(np.float32)
    sc_u16 = round_to_bf16_u16(sc_raw)
    s_unit_u16, q_rel = quantize_u8_rel_scales(sc_u16)

    s_unit_f32 = bf16_to_f32(s_unit_u16).astype(np.float64)
    sc_eff = s_unit_f32[:, None] * q_rel.astype(np.float64)
    safe = np.where(sc_eff > 1e-30, sc_eff, 1.0)
    w_i8 = np.clip(np.rint(Wb.astype(np.float64) / safe[:, :, None]), -127, 127).astype(np.int16)
    w_u8 = (w_i8 + 128).astype(np.uint8)
    w_vp = w_u8.reshape(M, n_blks, 4, 32)[:, :, :, _VP_IDX].reshape(M, n_blks, 128)

    out = np.empty((n_rg, rg_stride), dtype=np.uint8)
    out[:, 0:8] = np.ascontiguousarray(s_unit_u16.reshape(n_rg, 4)).view(np.uint8)
    q_4 = np.ascontiguousarray(q_rel.reshape(n_rg, 4, n_blks).transpose(0, 2, 1))
    w_4 = np.ascontiguousarray(w_vp.reshape(n_rg, 4, n_blks, 128).transpose(0, 2, 1, 3))
    blk = np.empty((n_rg, n_blks, 516), dtype=np.uint8)
    blk[:, :, 0:4] = q_4
    blk[:, :, 4:516] = w_4.reshape(n_rg, n_blks, 512)
    out[:, 8:rg_stride] = blk.reshape(n_rg, 516 * n_blks)
    return _pad_sentinel(out.tobytes(), pad_bytes)


def encode_nf4_u8rel_4row(
    W_rot: np.ndarray,
    pad_bytes: int = DEFAULT_SENTINEL_BYTES,
) -> bytes:
    """
    Pack (M, 128*B) rotated matrix into 4-row NF4 u8_rel groups (rg_stride = 8 + 260 * B).
    """
    M, N = W_rot.shape
    if M % 4 != 0 or N % 128 != 0 or N <= 0:
        raise ValueError(f"Expected (M%4==0, N%128==0), got {(M, N)}")
    n_rg = M // 4
    n_blks = N // 128
    rg_stride = 8 + 260 * n_blks

    idx_u8, scales_u16 = quantize_nf4_blk128(W_rot)
    s_unit_u16, q_rel = quantize_u8_rel_scales(scales_u16)
    packed = pack_nf4_128_vp_nibbles(idx_u8)

    out = np.empty((n_rg, rg_stride), dtype=np.uint8)
    out[:, 0:8] = np.ascontiguousarray(s_unit_u16.reshape(n_rg, 4)).view(np.uint8)
    q_4 = np.ascontiguousarray(q_rel.reshape(n_rg, 4, n_blks).transpose(0, 2, 1))
    pk_4 = np.ascontiguousarray(packed.reshape(n_rg, 4, n_blks, 64).transpose(0, 2, 1, 3))
    blk = np.empty((n_rg, n_blks, 260), dtype=np.uint8)
    blk[:, :, 0:4] = q_4
    blk[:, :, 4:260] = pk_4.reshape(n_rg, n_blks, 256)
    out[:, 8:rg_stride] = blk.reshape(n_rg, 260 * n_blks)
    return _pad_sentinel(out.tobytes(), pad_bytes)


def encode_nf3_u8rel_4row(
    idx_u8: np.ndarray,
    scales_half_u16: np.ndarray,
    pad_bytes: int = DEFAULT_SENTINEL_BYTES,
) -> bytes:
    """
    Pack (M, B, 128) symmetric NF3 indices + scales_half_u16 into 4-row groups (8 + 196 * B).
    """
    M, n_blks, nb = idx_u8.shape
    if M % 4 != 0 or n_blks <= 0 or nb != 128:
        raise ValueError(f"Expected (M%4==0, B>0, 128), got {idx_u8.shape}")
    n_rg = M // 4
    rg_stride = 8 + 196 * n_blks

    s_unit_u16, q_rel = quantize_u8_rel_scales(scales_half_u16)
    packed = pack_nf3_sym_128_vp_12b(idx_u8)

    out = np.empty((n_rg, rg_stride), dtype=np.uint8)
    out[:, 0:8] = np.ascontiguousarray(s_unit_u16.reshape(n_rg, 4)).view(np.uint8)
    q_4 = np.ascontiguousarray(q_rel.reshape(n_rg, 4, n_blks).transpose(0, 2, 1))
    pk_4 = np.ascontiguousarray(packed.reshape(n_rg, 4, n_blks, 4, 12).transpose(0, 2, 3, 1, 4))
    blk = np.empty((n_rg, n_blks, 196), dtype=np.uint8)
    blk[:, :, 0:4] = q_4
    blk[:, :, 4:196] = pk_4.reshape(n_rg, n_blks, 192)
    out[:, 8:rg_stride] = blk.reshape(n_rg, 196 * n_blks)
    return _pad_sentinel(out.tobytes(), pad_bytes)


def encode_nf3_u8rel_4row_from_weights(
    W_rot: np.ndarray,
    X_calib_rot: np.ndarray | None = None,
    damp_alpha: float = 1.0,
    pad_bytes: int = DEFAULT_SENTINEL_BYTES,
) -> bytes:
    """Convenience wrapper: quantize (GPTQ if X_calib_rot else RTN) and pack NF3 4-row slab."""
    M, N = W_rot.shape
    n_blks = N // 128
    if X_calib_rot is not None:
        idx_u8, scales_half = encode_nf3_gptq_blk128(W_rot, X_calib_rot, damp_alpha=damp_alpha)
    else:
        idx_flat, sc_flat = quantize_nf3_sym_blk128(
            np.ascontiguousarray(W_rot, dtype=np.float32).reshape(M * n_blks, 128)
        )
        idx_u8 = idx_flat.reshape(M, n_blks, 128)
        scales_half = round_to_bf16_u16(bf16_to_f32(sc_flat.reshape(M, n_blks)) * 0.5)
    return encode_nf3_u8rel_4row(idx_u8, scales_half, pad_bytes=pad_bytes)


def encode_nf4_u8rel_1row(
    W_rot: np.ndarray,
    pad_bytes: int = DEFAULT_SENTINEL_BYTES,
) -> bytes:
    """
    Pack (M, 128*B) rotated matrix into 1-row NF4 u8_rel records (row_stride = 2 + 65 * B).
    """
    M, N = W_rot.shape
    if N <= 0 or N % 128 != 0:
        raise ValueError(f"Expected N > 0 and N % 128 == 0, got {N}")
    n_blks = N // 128
    pay_off = 2 + n_blks
    row_stride = pay_off + 64 * n_blks

    idx_u8, scales_u16 = quantize_nf4_blk128(W_rot)
    s_unit_u16, q_rel = quantize_u8_rel_scales(scales_u16)
    packed = pack_nf4_128_vp_nibbles(idx_u8)

    out = np.empty((M, row_stride), dtype=np.uint8)
    out[:, 0:2] = np.ascontiguousarray(s_unit_u16).view(np.uint8).reshape(M, 2)
    out[:, 2:pay_off] = q_rel
    out[:, pay_off:row_stride] = np.ascontiguousarray(packed).reshape(M, 64 * n_blks)
    return _pad_sentinel(out.tobytes(), pad_bytes)


def encode_nf3_u8rel_1row(
    idx_u8: np.ndarray,
    scales_half_u16: np.ndarray,
    pad_bytes: int = DEFAULT_SENTINEL_BYTES,
) -> bytes:
    """
    Pack (M, B, 128) symmetric NF3 indices + scales_half_u16 into 1-row records (2 + 49 * B).
    """
    M, n_blks, nb = idx_u8.shape
    if n_blks <= 0 or nb != 128:
        raise ValueError(f"Expected (M, B>0, 128), got {idx_u8.shape}")
    pay_off = 2 + n_blks
    row_stride = pay_off + 48 * n_blks

    s_unit_u16, q_rel = quantize_u8_rel_scales(scales_half_u16)
    packed = pack_nf3_sym_128_vp_12b(idx_u8)

    out = np.empty((M, row_stride), dtype=np.uint8)
    out[:, 0:2] = np.ascontiguousarray(s_unit_u16).view(np.uint8).reshape(M, 2)
    out[:, 2:pay_off] = q_rel
    out[:, pay_off:row_stride] = np.ascontiguousarray(packed).reshape(M, 48 * n_blks)
    return _pad_sentinel(out.tobytes(), pad_bytes)


def encode_fused_wgate_wup_nf4_u8rel_4row(
    W_gate_rot: np.ndarray,
    W_up_rot: np.ndarray,
    pad_bytes: int = DEFAULT_SENTINEL_BYTES,
) -> bytes:
    """
    Block-interleaved fused W_gate + W_up NF4 u8_rel 4-row slab (ZERO extra bytes vs unfused!):
      Per 4-row group (rg_stride = 16 + 520 * B):
        - bytes [0..7]   : 4 x uint16 bf16 s_gate_unit[0..3]
        - bytes [8..15]  : 4 x uint16 bf16 s_up_unit[0..3]
        - for b in 0..B-1 (520 B):
            [0..3] q_rel_gate, [4..259] W_gate NF4, [260..263] q_rel_up, [264..519] W_up NF4
    """
    if W_gate_rot.shape != W_up_rot.shape:
        raise ValueError(f"Shape mismatch: {W_gate_rot.shape} vs {W_up_rot.shape}")
    M, N = W_gate_rot.shape
    if M % 4 != 0 or N % 128 != 0 or N <= 0:
        raise ValueError(f"Expected (M%4==0, N%128==0), got {(M, N)}")
    n_rg = M // 4
    n_blks = N // 128
    rg_stride = 16 + 520 * n_blks

    idx_g, sc_g = quantize_nf4_blk128(W_gate_rot)
    su_g, qr_g = quantize_u8_rel_scales(sc_g)
    pk_g = pack_nf4_128_vp_nibbles(idx_g)

    idx_u, sc_u = quantize_nf4_blk128(W_up_rot)
    su_u, qr_u = quantize_u8_rel_scales(sc_u)
    pk_u = pack_nf4_128_vp_nibbles(idx_u)

    out = np.empty((n_rg, rg_stride), dtype=np.uint8)
    out[:, 0:8] = np.ascontiguousarray(su_g.reshape(n_rg, 4)).view(np.uint8)
    out[:, 8:16] = np.ascontiguousarray(su_u.reshape(n_rg, 4)).view(np.uint8)

    qg_4 = np.ascontiguousarray(qr_g.reshape(n_rg, 4, n_blks).transpose(0, 2, 1))
    pkg_4 = np.ascontiguousarray(pk_g.reshape(n_rg, 4, n_blks, 64).transpose(0, 2, 1, 3))
    qu_4 = np.ascontiguousarray(qr_u.reshape(n_rg, 4, n_blks).transpose(0, 2, 1))
    pku_4 = np.ascontiguousarray(pk_u.reshape(n_rg, 4, n_blks, 64).transpose(0, 2, 1, 3))

    blk = np.empty((n_rg, n_blks, 520), dtype=np.uint8)
    blk[:, :, 0:4] = qg_4
    blk[:, :, 4:260] = pkg_4.reshape(n_rg, n_blks, 256)
    blk[:, :, 260:264] = qu_4
    blk[:, :, 264:520] = pku_4.reshape(n_rg, n_blks, 256)
    out[:, 16:rg_stride] = blk.reshape(n_rg, 520 * n_blks)
    return _pad_sentinel(out.tobytes(), pad_bytes)


def _pack_wdown_nf4_64row_halves(idx_u8: np.ndarray) -> np.ndarray:
    N, B_out, D = idx_u8.shape
    assert D == 128
    c0 = idx_u8[:, :, 0:32][:, :, _BF16_PAIR_IDX]
    c1 = idx_u8[:, :, 32:64][:, :, _BF16_PAIR_IDX]
    c2 = idx_u8[:, :, 64:96][:, :, _BF16_PAIR_IDX]
    c3 = idx_u8[:, :, 96:128][:, :, _BF16_PAIR_IDX]
    out = np.empty((N, B_out, 64), dtype=np.uint8)
    out[:, :, 0:32] = (c0 & 0x0F) | ((c1 & 0x0F) << 4)
    out[:, :, 32:64] = (c2 & 0x0F) | ((c3 & 0x0F) << 4)
    return out


def encode_wdown_col_nf4_u8rel(
    W_down: np.ndarray,
    sink_rows: list[int] | np.ndarray | None = None,
    rot_mode: str = "blk128",
    s1: np.ndarray | None = None,
    tag: int = 0,
    pad_bytes: int = DEFAULT_SENTINEL_BYTES,
) -> tuple[bytes, np.ndarray, bytes]:
    """
    Encode W_down (M_out=128*B_out, N_cols) into Design A Kc=16 Payload-First NF4 layout:
      col_stride = 64*B_out + 2 + B_out (+ 64 B trailing zero sentinel).
    Supports left-side rotation rot_mode in {"blk128", "hh1_wd1", "hh1", "none"}.
    Returns (w_slab_bytes, sink_idx_u32, sink_rows_bf16_bytes).
    """
    M, N = W_down.shape
    if M <= 0 or M % 128 != 0:
        raise ValueError(f"Expected M > 0 and M % 128 == 0, got {M}")
    B_out = M // 128
    sink_idx_u32, sink_bf16_bytes = encode_sink_rows_bf16(W_down, sink_rows)

    W_work = W_down.astype(np.float32).copy()
    if len(sink_idx_u32) > 0:
        W_work[sink_idx_u32, :] = 0.0

    W_rot = apply_left_transform_cols(W_work, kind=rot_mode, inverse=False, s1=s1, tag=tag, out_dtype=np.float32)
    Wt = np.ascontiguousarray(W_rot.T, dtype=np.float32)

    idx_u8, scales_u16 = quantize_nf4_blk128(Wt)
    s_unit_u16, q_rel = quantize_u8_rel_scales(scales_u16)
    packed = _pack_wdown_nf4_64row_halves(idx_u8)

    payload_bytes = 64 * B_out
    col_stride = payload_bytes + 2 + B_out
    out = np.empty((N, col_stride), dtype=np.uint8)
    out[:, 0:payload_bytes] = np.ascontiguousarray(packed).reshape(N, payload_bytes)
    out[:, payload_bytes : payload_bytes + 2] = (
        np.ascontiguousarray(s_unit_u16, dtype=np.uint16).view(np.uint8).reshape(N, 2)
    )
    out[:, payload_bytes + 2 : col_stride] = np.ascontiguousarray(q_rel, dtype=np.uint8)
    return _pad_sentinel(out.tobytes(), pad_bytes), sink_idx_u32, sink_bf16_bytes


def encode_wdown_col_nf3_u8rel(
    W_down: np.ndarray,
    sink_rows: list[int] | np.ndarray | None = None,
    rot_mode: str = "blk128",
    s1: np.ndarray | None = None,
    tag: int = 0,
    pad_bytes: int = DEFAULT_SENTINEL_BYTES,
) -> tuple[bytes, np.ndarray, bytes]:
    """
    Encode W_down (M_out=128*B_out, N_cols) into Design A Kc=16 Payload-First NF3 layout:
      col_stride = 48*B_out + 2 + B_out (+ 64 B trailing zero sentinel).
    Returns (w_slab_bytes, sink_idx_u32, sink_rows_bf16_bytes).
    """
    M, N = W_down.shape
    if M <= 0 or M % 128 != 0:
        raise ValueError(f"Expected M > 0 and M % 128 == 0, got {M}")
    B_out = M // 128
    sink_idx_u32, sink_bf16_bytes = encode_sink_rows_bf16(W_down, sink_rows)

    W_work = W_down.astype(np.float32).copy()
    if len(sink_idx_u32) > 0:
        W_work[sink_idx_u32, :] = 0.0

    W_rot = apply_left_transform_cols(W_work, kind=rot_mode, inverse=False, s1=s1, tag=tag, out_dtype=np.float32)
    Wt = np.ascontiguousarray(W_rot.T, dtype=np.float32)

    idx_u8, scales_u16 = quantize_nf3_f32_blk128(Wt)
    s_unit_u16, q_rel = quantize_u8_rel_scales(scales_u16)

    h = idx_u8.reshape(N, B_out, 2, 8, 8).astype(np.uint32)
    val24 = (
        h[:, :, :, 0, :]
        | (h[:, :, :, 1, :] << 3)
        | (h[:, :, :, 2, :] << 6)
        | (h[:, :, :, 3, :] << 9)
        | (h[:, :, :, 4, :] << 12)
        | (h[:, :, :, 5, :] << 15)
        | (h[:, :, :, 6, :] << 18)
        | (h[:, :, :, 7, :] << 21)
    )
    packed = np.empty((N, B_out, 2, 8, 3), dtype=np.uint8)
    packed[:, :, :, :, 0] = (val24 & 0xFF).astype(np.uint8)
    packed[:, :, :, :, 1] = ((val24 >> 8) & 0xFF).astype(np.uint8)
    packed[:, :, :, :, 2] = ((val24 >> 16) & 0xFF).astype(np.uint8)

    payload_bytes = 48 * B_out
    col_stride = payload_bytes + 2 + B_out
    out = np.empty((N, col_stride), dtype=np.uint8)
    out[:, 0:payload_bytes] = np.ascontiguousarray(packed).reshape(N, payload_bytes)
    out[:, payload_bytes : payload_bytes + 2] = (
        np.ascontiguousarray(s_unit_u16, dtype=np.uint16).view(np.uint8).reshape(N, 2)
    )
    out[:, payload_bytes + 2 : col_stride] = np.ascontiguousarray(q_rel, dtype=np.uint8)
    return _pad_sentinel(out.tobytes(), pad_bytes), sink_idx_u32, sink_bf16_bytes


def encode_lmhead_1bit_32row_from_rot(
    W_rot: np.ndarray,
    pad_bytes: int = DEFAULT_SENTINEL_BYTES,
) -> tuple[bytes, np.ndarray]:
    """
    Pack (M, 128*B) rotated matrix (M % 32 == 0) into 32-row Four-Russians 1-bit groups:
      grp_stride = 64 + 512 * B.
    """
    M, N = W_rot.shape
    if M % 32 != 0 or N % 128 != 0 or N <= 0:
        raise ValueError(f"Expected (M%32==0, N%128==0), got {(M, N)}")
    n_grp = M // 32
    n_blks = N // 128
    n_pairs = 16 * n_blks
    grp_stride = 64 + 512 * n_blks

    w_scale = np.mean(np.abs(W_rot), axis=1).astype(np.float32)
    s_bf16 = round_to_bf16_u16(w_scale)

    bits = (W_rot >= 0.0).astype(np.uint8)
    packed_bytes = np.packbits(bits.reshape(n_grp, 32, n_pairs, 8), axis=-1, bitorder="little").squeeze(-1)
    packed_32 = np.ascontiguousarray(packed_bytes.transpose(0, 2, 1))

    out = np.empty((n_grp, grp_stride), dtype=np.uint8)
    out[:, 0:64] = np.ascontiguousarray(s_bf16.reshape(n_grp, 32)).view(np.uint8)
    out[:, 64:grp_stride] = packed_32.reshape(n_grp, n_pairs * 32)
    return _pad_sentinel(out.tobytes(), pad_bytes), s_bf16


def encode_lmhead_1bit_32row(
    W_lmh: np.ndarray,
    final_norm_w: np.ndarray | None = None,
    pad_bytes: int = DEFAULT_SENTINEL_BYTES,
    chunk_rows: int = 4096,
) -> tuple[bytes, np.ndarray]:
    """
    Data-free 1-bit Four-Russians 32-row LM-head encoder with mean-centering + optional norm fold.
    Automatically zero-pads vocab to a multiple of 32 and N to a multiple of 128 if needed.
    """
    vocab, N_orig = W_lmh.shape
    N = pad_dim(N_orig, 128)
    n_blks = N // 128
    vocab_pad = pad_vocab_32(vocab)
    if chunk_rows % 32 != 0:
        chunk_rows = pad_dim(chunk_rows, 32)

    fn_f64 = np.ones((1, N), dtype=np.float64)
    if final_norm_w is not None:
        fn_in = np.ascontiguousarray(final_norm_w, dtype=np.float64).reshape(-1)
        fn_f64[0, : len(fn_in)] = fn_in

    col_sum = np.zeros(N, dtype=np.float64)
    for r0 in range(0, vocab, chunk_rows):
        r1 = min(r0 + chunk_rows, vocab)
        col_sum[:N_orig] += np.sum(W_lmh[r0:r1].astype(np.float64), axis=0)
    w_mean = (col_sum / float(vocab)).reshape(1, N)

    chunks: list[bytes] = []
    scales_parts: list[np.ndarray] = []
    for r0 in range(0, vocab_pad, chunk_rows):
        r1_pad = min(r0 + chunk_rows, vocab_pad)
        r1_real = min(r1_pad, vocab)
        n_real = max(0, r1_real - r0)

        W_rot_chunk = np.zeros((r1_pad - r0, N), dtype=np.float64)
        if n_real > 0:
            W_buf = np.zeros((n_real, N), dtype=np.float64)
            W_buf[:, :N_orig] = W_lmh[r0:r1_real].astype(np.float64)
            W_c = W_buf - w_mean
            W_c_eff = W_c * fn_f64
            W_rot_chunk[:n_real] = (W_c_eff.reshape(n_real, n_blks, 128) @ H128.T).reshape(n_real, N)
        raw, sc_u16 = encode_lmhead_1bit_32row_from_rot(W_rot_chunk, pad_bytes=0)
        chunks.append(raw)
        scales_parts.append(sc_u16)

    payload = b"".join(chunks)
    return _pad_sentinel(payload, pad_bytes), np.concatenate(scales_parts, axis=0)


def encode_base_f32(
    W: np.ndarray,
    pad_bytes: int = DEFAULT_SENTINEL_BYTES,
) -> bytes:
    """Encode (M, N) row-major FP32 slab with trailing sentinel."""
    M, N = W.shape
    if M % 4 != 0 or N % 8 != 0:
        raise ValueError(f"Expected M%4==0, N%8==0, got {(M, N)}")
    return _pad_sentinel(np.ascontiguousarray(W, dtype=np.float32).tobytes(), pad_bytes)


def encode_base_bf16(
    W: np.ndarray,
    pad_bytes: int = DEFAULT_SENTINEL_BYTES,
) -> bytes:
    """Encode (M, N) row-major IEEE BF16 slab with trailing sentinel."""
    M, N = W.shape
    if M % 4 != 0 or N % 8 != 0:
        raise ValueError(f"Expected M%4==0, N%8==0, got {(M, N)}")
    return _pad_sentinel(round_to_bf16_u16(W).tobytes(), pad_bytes)


def encode_base_q4_0(
    W: np.ndarray,
    pad_bytes: int = DEFAULT_SENTINEL_BYTES,
) -> bytes:
    """Encode (M, N) matrix (M%4==0, N%32==0) in standard GGML Q4_0 format (18 B / 32 weights)."""
    M, N = W.shape
    if M % 4 != 0 or N % 32 != 0:
        raise ValueError(f"Expected M%4==0, N%32==0, got {(M, N)}")
    n_blks = N // 32
    B = np.ascontiguousarray(W, dtype=np.float32).reshape(M, n_blks, 32)

    idx_max = np.argmax(np.abs(B), axis=2, keepdims=True)
    max_signed = np.take_along_axis(B, idx_max, axis=2).squeeze(-1)
    d_f16 = np.clip(max_signed / -8.0, -65504.0, 65504.0).astype(np.float16)
    d_eff = d_f16.astype(np.float32)
    safe_d = np.where(d_eff != 0.0, d_eff, 1.0).astype(np.float32)
    inv_d = np.where(d_eff != 0.0, 1.0 / safe_d, 0.0).astype(np.float32)

    q = np.clip(np.floor(B * inv_d[:, :, None] + 8.5), 0.0, 15.0).astype(np.uint8)
    qs = (q[:, :, 0:16] & 0x0F) | ((q[:, :, 16:32] & 0x0F) << 4)

    out = np.empty((M, n_blks, 18), dtype=np.uint8)
    out[:, :, 0:2] = np.ascontiguousarray(d_f16).view(np.uint8).reshape(M, n_blks, 2)
    out[:, :, 2:18] = qs
    return _pad_sentinel(out.tobytes(), pad_bytes)


def dequant_base_q4_0(blob: bytes, M: int, N: int) -> np.ndarray:
    """Exact Python reference dequantizer for GGML Q4_0 slabs."""
    if N % 32 != 0:
        raise ValueError(f"Expected N%32==0, got {N}")
    n_blks = N // 32
    nbytes = M * n_blks * 18
    arr = np.frombuffer(blob[:nbytes], dtype=np.uint8).reshape(M, n_blks, 18)
    d_f32 = np.ascontiguousarray(arr[:, :, 0:2]).view(np.float16).reshape(M, n_blks).astype(np.float32)
    qs = arr[:, :, 2:18]
    q_lo = (qs & 0x0F).astype(np.int32) - 8
    q_hi = ((qs >> 4) & 0x0F).astype(np.int32) - 8
    w = np.empty((M, n_blks, 32), dtype=np.float32)
    w[:, :, 0:16] = q_lo.astype(np.float32) * d_f32[:, :, None]
    w[:, :, 16:32] = q_hi.astype(np.float32) * d_f32[:, :, None]
    return w.reshape(M, N)
