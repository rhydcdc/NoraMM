"""
Multi-ABI (Win64 + Linux SysV) x86-64 AVX2+FMA3 Kernel Suite Builder & Auditor.

Builds and audits:
  - 10 Production GEMV kernels (ALL-nta)
  -  3 Baseline GEMV kernels (f32, bf16, q4_0)
  -  6 Hybrid batch>1 GEMM kernels (zero duplicate weight storage, incl. fused W_gate+W_up)
  -  8 Classical S6 non-restoring structure kernels (tested on representative matrices)
across BOTH Win64 (assembled via gcc -c + objdump -h) AND Linux SysV
(emitted .s + static audit + gcc -c syntax assembly + section measurement).

Outputs:
  - noramm/build/win64/*.s, *.o
  - noramm/build/sysv/*.s
  - noramm/build/stage1_audit.json
  - noramm/runtime/compiler_kernels.h
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from ... import BUILD_DIR, RUNTIME_DIR
from ...core.audit import (
    HARD_STACK_CAP_BYTES,
    L1I_BYTES,
    PROD_STACK_LIMIT_BYTES,
    assemble_unit,
)
from .classical_s6 import CLASSICAL_S6_KERNELS, emit_classical_s6
from .gemm_emitters import PRODUCTION_GEMM_KERNELS, emit_all_gemm_kernels
from .gemv_emitters import (
    BASELINE_GEMV_KERNELS,
    PRODUCTION_GEMV_KERNELS,
    emit_all_gemv_kernels,
)

CORE_19_KERNELS: tuple[str, ...] = (
    tuple(PRODUCTION_GEMV_KERNELS)
    + tuple(BASELINE_GEMV_KERNELS)
    + tuple(PRODUCTION_GEMM_KERNELS)
)

COMPILER_KERNELS_HEADER = """#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Standalone CPU Non-Restoring Matrix-Multiplication Compiler Kernel ABI
 * Supports both Windows x64 (win64) and Linux System V AMD64 (sysv) ABIs.
 * Zero .incbin weight data, zero dynamic allocations, zero decompression buffers.
 * ============================================================================ */

/* 1. 4-Row Block-128 GEMV Args (N = 128 * n_blks): 128 B */
typedef struct {
    const int8_t   *x_hi;           /* +0   */
    const int8_t   *x_lo;           /* +8   */
    const float    *scale_x;        /* +16  */
    const int32_t  *corr;           /* +24  (NF3 uses corr255) */
    const uint16_t *idx_1l;         /* +32  */
    const uint16_t *idx_2l;         /* +40  */
    const float    *x_f32;          /* +48  (unrotated x_eff for BF16 sink rows) */
    float          *y_slice;        /* +56  */
    uint32_t        rg_start;       /* +64  */
    uint32_t        n_rg;           /* +68  */
    uint32_t        n_1l;           /* +72  */
    uint32_t        n_2l;           /* +76  */
    uint32_t        add_bias;       /* +80  (0 if bias == NULL) */
    uint32_t        n_sink_rows;    /* +84  */
    const uint8_t  *w_data;         /* +88  */
    const float    *bias;           /* +96  (NULL allowed) */
    const uint32_t *sink_row_idx;   /* +104 */
    const uint16_t *sink_rows_bf16; /* +112 */
    uint32_t        n_blks;         /* +120 (B = N / 128) */
    uint32_t        _pad;           /* +124 */
} NrGemv4RowArgs;

/* 2. 1-Row Sparse/Contiguous Block-128 GEMV Args (N = 128 * n_blks): 96 B */
typedef struct {
    const int8_t   *x_hi;           /* +0   */
    const int8_t   *x_lo;           /* +8   */
    const float    *scale_x;        /* +16  */
    const int32_t  *corr;           /* +24  (NF3 uses corr255) */
    const uint16_t *idx_1l;         /* +32  */
    const uint16_t *idx_2l;         /* +40  */
    const uint32_t *active_rows;    /* +48  (NULL = contiguous from row_start) */
    float          *y_out;          /* +56  */
    uint32_t        row_start;      /* +64  */
    uint32_t        n_rows;         /* +68  */
    uint32_t        n_1l;           /* +72  */
    uint32_t        n_2l;           /* +76  */
    const uint8_t  *w_data;         /* +80  */
    uint32_t        n_blks;         /* +88  (B = N / 128) */
    uint32_t        _pad;           /* +92  */
} NrGemv1RowArgs;

/* 3. Single-Pass Fused W_gate + W_up NF4 u8_rel 4-Row GEMV Args: 128 B */
typedef struct {
    const int8_t   *x_hi;           /* +0   */
    const int8_t   *x_lo;           /* +8   */
    const float    *scale_x;        /* +16  */
    const int32_t  *corr;           /* +24  */
    const uint16_t *idx_1l;         /* +32  */
    const uint16_t *idx_2l;         /* +40  */
    const uint8_t  *w_fused;        /* +48  (rg_stride = 16 + 520 * n_blks) */
    const float    *bias_gate;      /* +56  (optional, NULL=off) */
    const float    *bias_up;        /* +64  (optional, NULL=off) */
    float          *out0;           /* +72  (do_swiglu==0: gate_out, else swiglu_out) */
    float          *out1;           /* +80  (do_swiglu==0: up_out, else unused) */
    float          *sum_sq_out;     /* +88  (do_swiglu!=0: optional *sum_sq_out) */
    float          *max_abs_out;    /* +96  (do_swiglu!=0: optional *max_abs_out) */
    uint32_t        rg_start;       /* +104 */
    uint32_t        n_rg;           /* +108 */
    uint32_t        n_1l;           /* +112 */
    uint32_t        n_2l;           /* +116 */
    uint32_t        n_blks;         /* +120 (B = N / 128) */
    uint32_t        do_swiglu;      /* +124 (0=raw gate/up, 1=inline Poly-SiLU*up + stats) */
} NrGemvFusedGateUpArgs;

/* 4. W_down Column-Major Design A (Kc=16) GEMV Args (M_out = 128 * n_blks): 72 B */
typedef struct {
    const float    *a_vec;           /* +0   */
    const uint32_t *active_cols;     /* +8   */
    float          *y_local;         /* +16  (length M_out = 128 * n_blks) */
    const uint8_t  *w_data;          /* +24  */
    const uint16_t *sink_rows_bf16;  /* +32  */
    float          *y_sink_out;      /* +40  */
    uint32_t        n_active;        /* +48  */
    uint32_t        accum_mode;      /* +52  (0=zero y_local/y_sink, 1=accum) */
    uint32_t        n_sink_rows;     /* +56  */
    uint32_t        sink_row_stride; /* +60  */
    uint32_t        n_blks;          /* +64  (B_out = M_out / 128) */
    uint32_t        n_cols_total;    /* +68  */
} NrGemvWDownColArgs;

/* 5. 2-Stage LM-Head GEMV Args: 48 B each */
typedef struct {
    const uint8_t  *lut_u8;          /* +0   ((N/4) * 16 B = 512 * n_blks B) */
    const uint8_t  *w_data;          /* +8   (grp_stride = 64 + 512 * n_blks B) */
    float          *scores_out;      /* +16  */
    float          *max_out;         /* +24  (optional, NULL allowed) */
    uint32_t        grp_start;       /* +32  */
    uint32_t        n_grp;           /* +36  */
    uint32_t        n_blks;          /* +40  (B = N / 128) */
    uint32_t        _pad;            /* +44  */
} NrGemvLmHead1BitArgs;

typedef struct {
    const uint16_t *lmh_bf16;        /* +0   */
    const float    *x_f32;           /* +8   */
    const uint32_t *cand_ids;        /* +16  */
    float          *scores_out;      /* +24  */
    uint32_t        n_cand;          /* +32  */
    uint32_t        N;               /* +36  (multiple of 32) */
    uint64_t        _pad;            /* +40  */
} NrGemvLmHeadBf16SparseArgs;

/* 6. Baseline GEMV Args: 48 B each */
typedef struct {
    const float    *w_data;          /* +0   */
    const float    *bias;            /* +8   */
    const float    *x;               /* +16  */
    float          *y_slice;         /* +24  */
    uint32_t        N;               /* +32  */
    uint32_t        rg_start;        /* +36  */
    uint32_t        n_rg;            /* +40  */
    uint32_t        add_bias;        /* +44  */
} NrGemvBaseF32Args;

typedef struct {
    const uint16_t *w_data;          /* +0   */
    const float    *bias;            /* +8   */
    const float    *x;               /* +16  */
    float          *y_slice;         /* +24  */
    uint32_t        N;               /* +32  */
    uint32_t        rg_start;        /* +36  */
    uint32_t        n_rg;            /* +40  */
    uint32_t        add_bias;        /* +44  */
} NrGemvBaseBf16Args;

typedef struct {
    const uint8_t  *w_data;          /* +0   (GGML Q4_0: 18 B / 32 weights) */
    const float    *bias;            /* +8   */
    const float    *x;               /* +16  */
    float          *y_slice;         /* +24  */
    uint32_t        N;               /* +32  */
    uint32_t        rg_start;        /* +36  */
    uint32_t        n_rg;            /* +40  */
    uint32_t        add_bias;        /* +44  */
} NrGemvBaseQ4_0Args;

/* 7. Hybrid Batch>1 Micro-Tile GEMM Args (Zero Duplicate Weight Storage) */
typedef struct {
    const int8_t   *x_hi;                /* +0   [n_blks][4][K][32] */
    const int8_t   *x_lo;                /* +8   [n_blks][4][K][32] */
    const float    *scale_x;             /* +16  [n_blks][K] */
    const int32_t  *corr;                /* +24  [n_blks][K] */
    const uint16_t *idx_1l;              /* +32  */
    const uint16_t *idx_2l;              /* +40  */
    const float    *x_f32;               /* +48  token-major x_eff[k][N] */
    float          *y_out;               /* +56  token-major y[k][row0 + local_row] */
    uint32_t        rg_start;            /* +64  */
    uint32_t        n_rg;                /* +68  */
    uint32_t        n_1l;                /* +72  */
    uint32_t        n_2l;                /* +76  */
    uint32_t        add_bias;            /* +80  */
    uint32_t        n_sink_rows;         /* +84  */
    const uint8_t  *w_data;              /* +88  */
    const float    *bias;                /* +96  */
    const uint32_t *sink_row_idx;        /* +104 */
    const uint16_t *sink_rows_bf16;      /* +112 */
    uint32_t        n_blks;              /* +120 */
    uint32_t        k_cur;               /* +124 (1..K) */
    uint64_t        ld_y_bytes;          /* +128 */
    uint64_t        x_f32_stride_bytes;  /* +136 */
} NrGemm4RowArgs;

typedef struct {
    const int8_t   *x_hi;                /* +0   */
    const int8_t   *x_lo;                /* +8   */
    const float    *scale_x;             /* +16  */
    const int32_t  *corr;                /* +24  */
    const uint16_t *idx_1l;              /* +32  */
    const uint16_t *idx_2l;              /* +40  */
    const uint32_t *active_rows;         /* +48  */
    float          *y_out;               /* +56  */
    uint32_t        row_start;           /* +64  */
    uint32_t        n_rows;              /* +68  */
    uint32_t        n_1l;                /* +72  */
    uint32_t        n_2l;                /* +76  */
    const uint8_t  *w_data;              /* +80  */
    uint32_t        n_blks;              /* +88  */
    uint32_t        k_cur;               /* +92  */
    uint64_t        ld_y_bytes;          /* +96  */
} NrGemm1RowArgs;

typedef struct {
    const float    *a_panel;             /* +0   [N_cols][K] */
    const uint32_t *active_cols;         /* +8   */
    float          *y_local;             /* +16  */
    const uint8_t  *w_data;              /* +24  */
    const uint16_t *sink_rows_bf16;      /* +32  */
    float          *y_sink_out;          /* +40  */
    uint32_t        n_active;            /* +48  */
    uint32_t        accum_mode;          /* +52  */
    uint32_t        n_sink_rows;         /* +56  */
    uint32_t        sink_row_stride;     /* +60  */
    uint32_t        n_blks;              /* +64  */
    uint32_t        col_start;           /* +68  */
    uint32_t        k_cur;               /* +72  */
    uint32_t        _pad;                /* +76  */
    uint64_t        ld_y_bytes;          /* +80  */
    uint64_t        ld_sink_bytes;       /* +88  */
} NrGemmWDownColArgs;

typedef struct {
    const int8_t   *x_hi;                /* +0   [n_blks][4][8][32] */
    const int8_t   *x_lo;                /* +8   [n_blks][4][8][32] */
    const float    *scale_x;             /* +16  [n_blks][8] */
    const int32_t  *corr;                /* +24  [n_blks][8] */
    const uint16_t *idx_1l;              /* +32  */
    const uint16_t *idx_2l;              /* +40  */
    const uint8_t  *w_fused;             /* +48  rg_stride = 16 + 520 * n_blks */
    const float    *bias_gate;           /* +56  NULL allowed */
    const float    *bias_up;             /* +64  NULL allowed */
    float          *gate_out;            /* +72  token-major gate[k][rg0*4 + r] */
    float          *up_out;              /* +80  token-major up[k][rg0*4 + r] */
    uint32_t        rg_start;            /* +88  */
    uint32_t        n_rg;                /* +92  */
    uint32_t        n_1l;                /* +96  */
    uint32_t        n_2l;                /* +100 */
    uint32_t        n_blks;              /* +104 */
    uint32_t        k_cur;               /* +108 (1..8) */
    uint64_t        ld_y_bytes;          /* +112 */
} NrGemmFusedGateUpArgs;

/* 8. Classical S6 Kernel Function Pointer Types */
typedef void (*nr_s6_gemv_fn)(const float *x, float *y);
typedef void (*nr_s6_batch_fn)(const float *X, float *Y, uint32_t batch);

#if !defined(__cplusplus) && defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(sizeof(NrGemv4RowArgs) == 128, "NrGemv4RowArgs must be 128 B");
_Static_assert(offsetof(NrGemv4RowArgs, w_data) == 88, "w_data offset must be 88");
_Static_assert(offsetof(NrGemv4RowArgs, n_blks) == 120, "n_blks offset must be 120");
_Static_assert(sizeof(NrGemv1RowArgs) == 96, "NrGemv1RowArgs must be 96 B");
_Static_assert(offsetof(NrGemv1RowArgs, w_data) == 80, "w_data offset must be 80");
_Static_assert(offsetof(NrGemv1RowArgs, n_blks) == 88, "n_blks offset must be 88");
_Static_assert(sizeof(NrGemvFusedGateUpArgs) == 128, "NrGemvFusedGateUpArgs must be 128 B");
_Static_assert(offsetof(NrGemvFusedGateUpArgs, w_fused) == 48, "w_fused offset must be 48");
_Static_assert(offsetof(NrGemvFusedGateUpArgs, do_swiglu) == 124, "do_swiglu offset must be 124");
_Static_assert(sizeof(NrGemvWDownColArgs) == 72, "NrGemvWDownColArgs must be 72 B");
_Static_assert(offsetof(NrGemvWDownColArgs, n_blks) == 64, "n_blks offset must be 64");
_Static_assert(sizeof(NrGemvLmHead1BitArgs) == 48, "NrGemvLmHead1BitArgs must be 48 B");
_Static_assert(sizeof(NrGemvLmHeadBf16SparseArgs) == 48, "NrGemvLmHeadBf16SparseArgs must be 48 B");
_Static_assert(sizeof(NrGemvBaseF32Args) == 48, "NrGemvBaseF32Args must be 48 B");
_Static_assert(sizeof(NrGemvBaseBf16Args) == 48, "NrGemvBaseBf16Args must be 48 B");
_Static_assert(sizeof(NrGemvBaseQ4_0Args) == 48, "NrGemvBaseQ4_0Args must be 48 B");
_Static_assert(sizeof(NrGemm4RowArgs) == 144, "NrGemm4RowArgs must be 144 B");
_Static_assert(offsetof(NrGemm4RowArgs, k_cur) == 124, "k_cur offset must be 124");
_Static_assert(offsetof(NrGemm4RowArgs, ld_y_bytes) == 128, "ld_y_bytes offset must be 128");
_Static_assert(sizeof(NrGemm1RowArgs) == 104, "NrGemm1RowArgs must be 104 B");
_Static_assert(offsetof(NrGemm1RowArgs, ld_y_bytes) == 96, "ld_y_bytes offset must be 96");
_Static_assert(sizeof(NrGemmWDownColArgs) == 96, "NrGemmWDownColArgs must be 96 B");
_Static_assert(offsetof(NrGemmWDownColArgs, ld_y_bytes) == 80, "ld_y_bytes offset must be 80");
_Static_assert(sizeof(NrGemmFusedGateUpArgs) == 120, "NrGemmFusedGateUpArgs must be 120 B");
_Static_assert(offsetof(NrGemmFusedGateUpArgs, w_fused) == 48, "w_fused offset must be 48");
_Static_assert(offsetof(NrGemmFusedGateUpArgs, rg_start) == 88, "rg_start offset must be 88");
_Static_assert(offsetof(NrGemmFusedGateUpArgs, k_cur) == 108, "k_cur offset must be 108");
_Static_assert(offsetof(NrGemmFusedGateUpArgs, ld_y_bytes) == 112, "ld_y_bytes offset must be 112");
#endif

/* 10 Production Non-Restoring GEMV Kernels (ALL-nta) */
extern void nr_gemv_int8_u8rel_4row_nta(const NrGemv4RowArgs *args);
extern void nr_gemv_nf4_u8rel_4row_nta(const NrGemv4RowArgs *args);
extern void nr_gemv_nf3_u8rel_4row_nta(const NrGemv4RowArgs *args);
extern void nr_gemv_nf4_u8rel_1row_nta(const NrGemv1RowArgs *args);
extern void nr_gemv_nf3_u8rel_1row_nta(const NrGemv1RowArgs *args);
extern void nr_gemv_fused_wgate_wup_nf4_u8rel_4row_nta(const NrGemvFusedGateUpArgs *args);
extern void nr_gemv_wdown_col_nf4_u8rel_nta(const NrGemvWDownColArgs *args);
extern void nr_gemv_wdown_col_nf3_u8rel_nta(const NrGemvWDownColArgs *args);
extern void nr_gemv_lmhead_1bit_32row_nta(const NrGemvLmHead1BitArgs *args);
extern void nr_gemv_lmhead_bf16_sparse_1row(const NrGemvLmHeadBf16SparseArgs *args);

/* 3 Baseline GEMV Kernels */
extern void nr_gemv_base_f32_4row(const NrGemvBaseF32Args *args);
extern void nr_gemv_base_bf16_4row(const NrGemvBaseBf16Args *args);
extern void nr_gemv_base_q4_0_4row(const NrGemvBaseQ4_0Args *args);

/* 6 Hybrid Batch>1 Micro-Tile GEMM Kernels (Zero Duplicate Weight Storage) */
extern void nr_gemm_nf4_u8rel_4row_k8(const NrGemm4RowArgs *args);
extern void nr_gemm_int8_u8rel_4row_k8(const NrGemm4RowArgs *args);
extern void nr_gemm_nf3_u8rel_4row_k8(const NrGemm4RowArgs *args);
extern void nr_gemm_nf4_u8rel_1row_k8(const NrGemm1RowArgs *args);
extern void nr_gemm_wdown_col_nf4_u8rel_k4(const NrGemmWDownColArgs *args);
extern void nr_gemm_fused_wgate_wup_nf4_u8rel_4row_k8(const NrGemmFusedGateUpArgs *args);

#ifdef __cplusplus
}
#endif
"""


def _make_representative_s6_matrices() -> dict[str, np.ndarray]:
    """Deterministic representative matrices (including non-square shapes) to audit all 8 S6 emitters."""
    rng = np.random.default_rng(20260301)

    # Low-rank rectangular 48 x 80 (rank 4) -> tests auto-padding & rectangular e6
    W_lr = (rng.standard_normal((48, 4)) @ rng.standard_normal((4, 80))).astype(np.float32)

    # Block-sparse 64 x 64 (80% zero 8x8 blocks + sparse outlier block)
    W_sp = np.zeros((64, 64), dtype=np.float32)
    for bi in range(8):
        W_sp[bi * 8 : (bi + 1) * 8, bi * 8 : (bi + 1) * 8] = rng.standard_normal((8, 8)).astype(np.float32)
    W_sp[0, 17] = 2.5
    W_sp[3, 21] = -1.75

    # Banded / damped oscillatory SSM 64 x 64
    idx = np.arange(64)
    diff = np.abs(idx[:, None] - idx[None, :]).astype(np.float64)
    W_ssm = (np.exp(-0.25 * diff) * np.cos(0.4 * diff) * (1.0 + 0.1 * np.sin(idx[:, None]))).astype(np.float32)

    # Narrow Toeplitz 64 x 64
    W_toep = np.zeros((64, 64), dtype=np.float32)
    for k, val in ((-2, 0.2), (-1, -0.4), (0, 1.5), (1, 0.35), (2, -0.15)):
        np.fill_diagonal(W_toep[max(0, -k) :, max(0, k) :], val)

    # Dense small high-precision 37 x 50 (odd shape!) -> tests n01 auto-padding
    W_pm = rng.standard_normal((37, 50)).astype(np.float32)

    # Dense rectangular 52 x 128 -> tests n08 Korobov tiling
    W_hkls = rng.standard_normal((52, 128)).astype(np.float32)

    # G4-structured 64 x 64
    W_g4 = np.zeros((64, 64), dtype=np.float32)
    for bi in range(8):
        for i in range(8):
            for g in range(4):
                W_g4[bi * 8 + i, bi * 8 + (i ^ g)] = float(rng.standard_normal())

    # Kronecker-subspace separable 64 x 64 = (8x8 rank-4) kron (8x8 rank-4)
    A_k = rng.standard_normal((8, 4)) @ rng.standard_normal((4, 8))
    B_k = rng.standard_normal((8, 4)) @ rng.standard_normal((4, 8))
    W_kron = np.kron(A_k, B_k).astype(np.float32)

    return {
        "e6_algebraic_compose": W_lr,
        "e4_dynamic_sparse_outlier": W_sp,
        "n23_bi_yssr_ssm": W_ssm,
        "n21_sr_smc": W_toep,
        "n01_pm_alias_col2": W_pm,
        "n08_hkls_korobov": W_hkls,
        "n11_gcpa8_closure": W_g4,
        "n12_t4_core_closure": W_kron,
    }


def write_compiler_kernels_header(header_path: Path | None = None) -> Path:
    path = header_path or (RUNTIME_DIR / "compiler_kernels.h")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(COMPILER_KERNELS_HEADER, encoding="utf-8")
    return path


def build_and_audit_stage1(
    out_dir: Path | None = None,
    header_path: Path | None = None,
    pf_dist: int = 3584,
    include_classical_s6: bool = True,
) -> dict[str, Any]:
    """
    Emit, assemble, and statically audit the complete x86-64 AVX2+FMA3 kernel suite
    on BOTH win64 and sysv ABIs, generating stage1_audit.json and compiler_kernels.h.
    """
    t_all = time.perf_counter()
    b_root = out_dir or BUILD_DIR
    win_dir = b_root / "win64"
    sysv_dir = b_root / "sysv"
    win_dir.mkdir(parents=True, exist_ok=True)
    sysv_dir.mkdir(parents=True, exist_ok=True)

    hdr = write_compiler_kernels_header(header_path)

    report: dict[str, Any] = {
        "backend": "x86_64_avx2",
        "header_path": str(hdr),
        "pf_dist": pf_dist,
        "abis": {},
    }

    s6_mats = _make_representative_s6_matrices() if include_classical_s6 else {}

    for abi in ("win64", "sysv"):
        abi_dir = win_dir if abi == "win64" else sysv_dir
        gemv_asm = emit_all_gemv_kernels(abi=abi, pf_dist=pf_dist)
        gemm_asm = emit_all_gemm_kernels(abi=abi)

        gemv_prod_recs: dict[str, Any] = {}
        gemv_base_recs: dict[str, Any] = {}
        gemm_prod_recs: dict[str, Any] = {}
        s6_recs: dict[str, Any] = {}

        for name in PRODUCTION_GEMV_KERNELS:
            t0 = time.perf_counter()
            asm = gemv_asm[name]
            gen_ms = (time.perf_counter() - t0) * 1000.0
            rec = assemble_unit(
                name=name,
                asm_text=asm,
                gen_ms=gen_ms,
                abi=abi,
                gen_dir=abi_dir,
                build_dir=abi_dir,
                stack_limit=PROD_STACK_LIMIT_BYTES,
                hard_stack_cap=HARD_STACK_CAP_BYTES,
            )
            # Enforce all-nta on streaming kernels with _nta suffix
            if name.endswith("_nta"):
                assert "prefetcht0" not in asm, f"Unexpected prefetcht0 in {name} ({abi})"
                assert "prefetchnta" in asm, f"Missing prefetchnta in {name} ({abi})"
            gemv_prod_recs[name] = rec

        for name in BASELINE_GEMV_KERNELS:
            t0 = time.perf_counter()
            asm = gemv_asm[name]
            gen_ms = (time.perf_counter() - t0) * 1000.0
            rec = assemble_unit(
                name=name,
                asm_text=asm,
                gen_ms=gen_ms,
                abi=abi,
                gen_dir=abi_dir,
                build_dir=abi_dir,
                stack_limit=PROD_STACK_LIMIT_BYTES,
                hard_stack_cap=HARD_STACK_CAP_BYTES,
            )
            gemv_base_recs[name] = rec

        for name in PRODUCTION_GEMM_KERNELS:
            t0 = time.perf_counter()
            asm = gemm_asm[name]
            gen_ms = (time.perf_counter() - t0) * 1000.0
            rec = assemble_unit(
                name=name,
                asm_text=asm,
                gen_ms=gen_ms,
                abi=abi,
                gen_dir=abi_dir,
                build_dir=abi_dir,
                stack_limit=PROD_STACK_LIMIT_BYTES,
                hard_stack_cap=HARD_STACK_CAP_BYTES,
            )
            gemm_prod_recs[name] = rec

        if include_classical_s6:
            s6_dir = abi_dir / "classical_s6"
            s6_dir.mkdir(parents=True, exist_ok=True)
            for kid in CLASSICAL_S6_KERNELS:
                t0 = time.perf_counter()
                sym = f"nr_s6_{kid}"
                asm, meta = emit_classical_s6(kid, s6_mats[kid], symbol=sym, abi=abi)
                gen_ms = (time.perf_counter() - t0) * 1000.0
                rec = assemble_unit(
                    name=sym,
                    asm_text=asm,
                    gen_ms=gen_ms,
                    abi=abi,
                    gen_dir=s6_dir,
                    build_dir=s6_dir,
                    stack_limit=PROD_STACK_LIMIT_BYTES,
                    hard_stack_cap=HARD_STACK_CAP_BYTES,
                )
                rec["meta"] = meta
                s6_recs[kid] = rec

        gemv_prod_text = sum(r["size"]["text_bytes"] for r in gemv_prod_recs.values())
        gemv_prod_rdata = sum(r["size"]["rdata_bytes"] for r in gemv_prod_recs.values())
        gemv_base_text = sum(r["size"]["text_bytes"] for r in gemv_base_recs.values())
        gemm_prod_text = sum(r["size"]["text_bytes"] for r in gemm_prod_recs.values())
        gemm_prod_rdata = sum(r["size"]["rdata_bytes"] for r in gemm_prod_recs.values())

        core_all = list(gemv_prod_recs.values()) + list(gemv_base_recs.values()) + list(gemm_prod_recs.values())
        core_all_clean = all(r["audit"]["clean"] for r in core_all)
        core_all_max_stack = max(r["audit"]["max_stack_bytes"] for r in core_all)

        s6_all_clean = all(r["audit"]["clean"] for r in s6_recs.values()) if s6_recs else True
        s6_max_stack = max((r["audit"]["max_stack_bytes"] for r in s6_recs.values()), default=0)

        assert core_all_clean, f"Core {len(core_all)} audit failed on {abi}"
        assert core_all_max_stack <= PROD_STACK_LIMIT_BYTES, f"Core max_stack {core_all_max_stack} > 504 B on {abi}"
        assert gemv_prod_text <= L1I_BYTES, f"Production 10-kernel GEMV .text {gemv_prod_text} B > 32 KiB L1i on {abi}"
        assert gemm_prod_text <= L1I_BYTES, f"Production 6-kernel GEMM .text {gemm_prod_text} B > 32 KiB L1i on {abi}"
        assert s6_all_clean, f"Classical S6 audit failed on {abi}"

        report["abis"][abi] = {
            "gemv_production": gemv_prod_recs,
            "gemv_baseline": gemv_base_recs,
            "gemm_production": gemm_prod_recs,
            "classical_s6": s6_recs,
            "summary": {
                "core_count": len(core_all),
                "core_clean": core_all_clean,
                "core_max_stack_bytes": core_all_max_stack,
                "core_18_count": len(core_all),
                "core_18_clean": core_all_clean,
                "core_18_max_stack_bytes": core_all_max_stack,
                "gemv_prod_10_text_bytes": gemv_prod_text,
                "gemv_prod_10_rdata_bytes": gemv_prod_rdata,
                "gemv_prod_10_l1i_resident": gemv_prod_text <= L1I_BYTES,
                "gemv_base_3_text_bytes": gemv_base_text,
                "gemm_prod_6_text_bytes": gemm_prod_text,
                "gemm_prod_6_rdata_bytes": gemm_prod_rdata,
                "gemm_prod_6_l1i_resident": gemm_prod_text <= L1I_BYTES,
                "gemm_prod_5_text_bytes": gemm_prod_text,
                "gemm_prod_5_rdata_bytes": gemm_prod_rdata,
                "gemm_prod_5_l1i_resident": gemm_prod_text <= L1I_BYTES,
                "l1i_limit_bytes": L1I_BYTES,
                "classical_s6_count": len(s6_recs),
                "classical_s6_clean": s6_all_clean,
                "classical_s6_max_stack_bytes": s6_max_stack,
            },
        }

    report["build_sec"] = round(time.perf_counter() - t_all, 3)
    report["all_gates_pass"] = all(
        d["summary"]["core_clean"]
        and d["summary"]["gemv_prod_10_l1i_resident"]
        and d["summary"]["gemm_prod_6_l1i_resident"]
        and d["summary"]["classical_s6_clean"]
        for d in report["abis"].values()
    )

    audit_json = b_root / "stage1_audit.json"
    audit_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    report["audit_json_path"] = str(audit_json)
    return report


if __name__ == "__main__":
    rep = build_and_audit_stage1()
    for abi_name, d in rep["abis"].items():
        s = d["summary"]
        print(
            f"[{abi_name.upper():5s}] core{s['core_count']}_clean={s['core_clean']} "
            f"GEMV10 .text={s['gemv_prod_10_text_bytes']:,d} B (L1i={s['gemv_prod_10_l1i_resident']}) | "
            f"GEMM6 .text={s['gemm_prod_6_text_bytes']:,d} B (L1i={s['gemm_prod_6_l1i_resident']}) | "
            f"core max_stack={s['core_max_stack_bytes']} B | "
            f"S6 {s['classical_s6_count']}/8 clean={s['classical_s6_clean']} max_stack={s['classical_s6_max_stack_bytes']} B"
        )
    print(f"Audit JSON: {rep['audit_json_path']}")
    print(f"Header    : {rep['header_path']}")
