#pragma once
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
