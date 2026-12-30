#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Standalone CPU Non-Restoring Compiler Unified Binary Pack Format
 *
 * Supports:
 *   - Dense (NR_LAYER_DENSE=0) & MoE (NR_LAYER_MOE=1, optional shared expert,
 *     top_k, moe_norm_topk_prob, 0 B inactive expert DRAM reads)
 *   - All HF Transformer variations: tied/untied embeddings, QKV bias,
 *     per-head QK-RMSNorm, q_dim != hidden, head_dim (64/128/256),
 *     vocab/vocab_pad, bos_token_id fallback, rope_theta, rope_scaling_factor
 *   - Orthogonal WHT rotation: blk128 (0) or global hh1_wd1 (1), rot_wdown (0|1),
 *     embedded s1_sign_xor for hidden & q_dim
 *   - Single-pass fused_nta W_gate+W_up slab (off_m1_wgate_up_fused) shared by
 *     BOTH batch=1 GEMV and batch>1 GEMM (0 B duplicate storage!)
 *   - Per-layer mixed-precision execution modes embedded in layer_modes[]
 *     (DENSE0, A0_FUSED, A0, A1, NF3_GU_A0, P7) + NF3 4-row gate/up slabs
 *
 * All sub-buffers are 64-byte aligned; all quantized weight slabs carry
 * 64-byte trailing zero sentinel padding. All file offsets are uint64_t (>4 GB safe).
 * ============================================================================ */

#define NR_MAGIC_COMMON 0x314D524Eu /* "NRM1" */
#define NR_MAGIC_PC     0x3150524Eu /* "NRP1" */
#define NR_MAGIC_BASE   0x3142524Eu /* "NRB1" */
#define NR_MAGIC_LMHEAD 0x314C524Eu /* "NRL1" */

#define NR_FORMAT_VERSION 1u
#define NR_MAX_SINK_ROWS  64u

#define NR_LAYER_DENSE    0u
#define NR_LAYER_MOE      1u
#define NR_NO_FFN_DESC    0xFFFFFFFFu

/* Orthogonal rotation modes */
#define NR_ROT_BLK128     0u
#define NR_ROT_HH1_WD1    1u
#define NR_ROT_NONE       2u

/* Unified Matrix / Baseline / LM-Head kernel & dtype IDs */
#define NR_DTYPE_FP32               0u
#define NR_DTYPE_BF16               1u
#define NR_DTYPE_Q4_0               2u
#define NR_DTYPE_INT8_4ROW          3u
#define NR_DTYPE_NF4_4ROW           4u
#define NR_DTYPE_LMH_1BIT_SKIP      5u
#define NR_DTYPE_NF3_4ROW           6u
#define NR_DTYPE_NF4_1ROW           7u
#define NR_DTYPE_FUSED_GATE_UP_NF4  8u
#define NR_DTYPE_WDOWN_COL_NF4      9u
#define NR_DTYPE_WDOWN_COL_NF3      10u

/* Per-layer execution modes for PC engine (stored in layer_modes[n_layers]) */
#define NR_LMODE_DENSE0     0u /* 'D': NF4, tau1=0, tau2=0, fused_nta if present, MF=on */
#define NR_LMODE_A0_FUSED   1u /* 'F': NF4, tau1=0, tau2=tau2_a0, fused_nta, MF=on */
#define NR_LMODE_A0         2u /* '0': NF4, tau1=0, tau2=tau2_a0, unfused (or fused fallback), MF=on */
#define NR_LMODE_A1         3u /* '1': NF4, tau1=tau1_a1, tau2=tau2_a1, sparse 1-row W_up, MF=on */
#define NR_LMODE_NF3_GU_A0  4u /* '3': NF3 4-row W_gate+W_up + NF4 W_down, tau1=0, tau2=tau2_a0, MF=on */
#define NR_LMODE_P7         5u /* '7': 50/50 NF4/NF3-GPTQ striped, tau1=tau1_p7, tau2=tau2_p7 */

/* ============================================================================
 * 1. model_common.bin ("NRM1"): 192 B header
 * ============================================================================ */
typedef struct {
    uint32_t magic;                /* +0   "NRM1" */
    uint32_t version;              /* +4   1 */
    uint32_t n_layers;             /* +8   */
    uint32_t hidden;               /* +12  128 * B_hid */
    uint32_t inter;                /* +16  dense FFN inter (0 if pure MoE) */
    uint32_t n_heads;              /* +20  */
    uint32_t n_kvh;                /* +24  */
    uint32_t head_dim;             /* +28  */
    uint32_t q_dim;                /* +32  n_heads * head_dim (may != hidden) */
    uint32_t vocab;                /* +36  real vocab size */
    uint32_t vocab_pad;            /* +40  ((vocab + 31) / 32) * 32 */
    uint32_t bos_token_id;         /* +44  */
    uint32_t tie_word_embeddings;  /* +48  0|1 */
    uint32_t has_qkv_bias;         /* +52  0|1 */
    uint32_t has_qk_norm;          /* +56  0|1 */
    uint32_t rot_mode;             /* +60  NR_ROT_BLK128 (0) or NR_ROT_HH1_WD1 (1) */
    uint32_t rot_wdown;            /* +64  0|1 (1 => apply global rot_mode to W_down too) */
    uint32_t n_experts;            /* +68  0 = dense, >0 = MoE */
    uint32_t n_experts_per_tok;    /* +72  top_k (0 for dense) */
    uint32_t moe_inter;            /* +76  per-expert inter (0 for dense) */
    uint32_t moe_norm_topk_prob;   /* +80  0|1 */
    uint32_t has_shared_expert;    /* +84  0|1 */
    uint32_t shared_inter;         /* +88  0 if !has_shared_expert */
    uint32_t _pad0;                /* +92  0 */
    float    rms_norm_eps;         /* +96  */
    float    rope_theta;           /* +100 */
    float    rope_scaling_factor;  /* +104 default 1.0f */
    float    _pad1_f;              /* +108 0.0f */
    uint64_t off_embed_bf16;       /* +112 vocab_pad * hidden * uint16 */
    uint64_t off_lm_head_bf16;     /* +120 == off_embed_bf16 if tied, else separate */
    uint64_t off_final_norm_f32;   /* +128 hidden * float */
    uint64_t off_in_norm_f32;      /* +136 n_layers * hidden * float */
    uint64_t off_post_norm_f32;    /* +144 n_layers * hidden * float */
    uint64_t off_q_norm_f32;       /* +152 0 if !has_qk_norm, else n_layers * head_dim * float */
    uint64_t off_k_norm_f32;       /* +160 0 if !has_qk_norm, else n_layers * head_dim * float */
    uint64_t off_s1_hid_xor;       /* +168 hidden * uint32 (0 if blk128 without signs) */
    uint64_t off_s1_q_xor;         /* +176 q_dim * uint32 (W_o sign XOR for blk128 or hh1_wd1) */
    uint64_t total_file_bytes;     /* +184 */
} NrCommonHeader;

/* ============================================================================
 * 2. model_pc_pack.bin ("NRP1"):
 *    Fixed 64 B header + uint32_t layer_modes[n_layers]
 *    + NrPcLayerDesc[n_layers] + NrPcFfnDesc[n_ffn_descs]
 * ============================================================================ */
typedef struct {
    uint32_t magic;                /* +0   "NRP1" */
    uint32_t version;              /* +4   1 */
    uint32_t n_layers;             /* +8   */
    uint32_t n_ffn_descs;          /* +12  */
    uint32_t rot_mode;             /* +16  NR_ROT_BLK128 (0) or NR_ROT_HH1_WD1 (1) */
    uint32_t rot_wdown;            /* +20  0|1 */
    uint32_t _pad0;                /* +24  0 */
    uint32_t _pad1;                /* +28  0 */
    uint64_t off_layer_modes;      /* +32  uint32_t[n_layers] default mixed-precision modes */
    uint64_t off_layer_descs;      /* +40  NrPcLayerDesc[n_layers] */
    uint64_t off_ffn_descs;        /* +48  NrPcFfnDesc[n_ffn_descs] */
    uint64_t total_file_bytes;     /* +56  */
} NrPcPackHeader;

typedef struct {
    /* Shared Attention */
    uint64_t off_wk;
    uint64_t off_bk;               /* 0 if !has_qkv_bias */
    uint64_t off_wv;
    uint64_t off_bv;               /* 0 if !has_qkv_bias */
    uint64_t off_wq;
    uint64_t off_bq;               /* 0 if !has_qkv_bias */
    uint64_t off_wo;
    uint64_t off_wq_sink_idx;      /* uint32[n_wq_sinks], 0 if 0 */
    uint64_t off_wq_sink_bf16;     /* uint16[n_wq_sinks * hidden], 0 if 0 */
    uint64_t off_wo_sink_idx;      /* uint32[n_wo_sinks], 0 if 0 */
    uint64_t off_wo_sink_bf16;     /* uint16[n_wo_sinks * q_dim], 0 if 0 */
    uint64_t off_mu_x1;            /* float[hidden], 0 if disabled */
    uint64_t off_mu_o;             /* float[q_dim], 0 if disabled */
    uint64_t off_bmf_q;            /* float[q_dim] */
    uint64_t off_bmf_k;            /* float[kv_dim] */
    uint64_t off_bmf_v;            /* float[kv_dim] */
    uint64_t off_bmf_o;            /* float[hidden] */

    /* MoE Router & Byte Accounting */
    uint64_t off_router_bf16;      /* 0 if DENSE, else uint16[n_ffn_experts * hidden] */
    uint64_t attn_payload_bytes;
    uint64_t router_payload_bytes;

    /* Layer Type & FFN Descriptor Indexing */
    uint32_t layer_type;           /* NR_LAYER_DENSE (0) or NR_LAYER_MOE (1) */
    uint32_t ffn_desc_start;
    uint32_t n_ffn_experts;        /* 1 for DENSE, n_experts for MOE */
    uint32_t shared_ffn_desc_idx;  /* NR_NO_FFN_DESC if none */
    uint32_t n_wq_sinks;
    uint32_t n_wo_sinks;
    uint32_t default_lmode;        /* default NR_LMODE_* for this layer */
    uint32_t _pad0;
} NrPcLayerDesc;

typedef struct {
    /* Mode 1 NF4 (A-4a fused_nta + optional unfused for A1 sparse up-skip) */
    uint64_t off_m1_wgate_up_fused;     /* interleaved fused NF4 slab (16 + 520*B per rg), 0 if absent */
    uint64_t off_m1_wgate;              /* 4-row NF4, 0 if absent */
    uint64_t off_m1_wup;                /* 1-row NF4, 0 if absent */
    uint64_t off_m1_wdown;              /* Design A Col-Major NF4 */
    uint64_t off_wdown_sink_idx;        /* uint32[n_wdown_sinks], 0 if 0 */
    uint64_t off_m1_wdown_sink_bf16;    /* uint16[n_wdown_sinks * inter_dim], 0 if 0 */
    uint64_t off_mu_h1;                 /* float[hidden], 0 if mean-folding disabled */
    uint64_t off_bmf_gate;              /* float[inter_dim], 0 if off_mu_h1 == 0 */
    uint64_t off_bmf_up;                /* float[inter_dim], 0 if off_mu_h1 == 0 */
    uint64_t off_m1_w1_bf16;            /* uint16[inter_dim] */
    uint64_t off_m1_cn_bf16;            /* uint16[inter_dim] */

    /* Optional NF3 4-Row Gate/Up Slabs for Mixed-Precision NF3_GU_A0 */
    uint64_t off_nf3_wgate;             /* 4-row NF3, 0 if !has_nf3_gu */
    uint64_t off_nf3_wup;               /* 4-row NF3, 0 if !has_nf3_gu */

    /* Optional Mode 2 P7 (50/50 NF4/NF3-GPTQ; all 0 if !has_p7) */
    uint64_t off_p7_wgate_z0;
    uint64_t off_p7_wgate_z1;
    uint64_t off_p7_wup_z0;
    uint64_t off_p7_wup_z1;
    uint64_t off_p7_wdown_z0;
    uint64_t off_p7_wdown_z1;
    uint64_t off_p7_wdown_z0_sink_bf16;
    uint64_t off_p7_wdown_z1_sink_bf16;
    uint64_t off_p7_w1_bf16;
    uint64_t off_p7_cn_bf16;

    /* Exact Non-Padded Payload Byte Counts */
    uint64_t m1_wgate_up_fused_bytes;
    uint64_t m1_wgate_bytes;
    uint64_t m1_wup_bytes;
    uint64_t m1_wdown_main_bytes;
    uint64_t nf3_wgate_bytes;
    uint64_t nf3_wup_bytes;
    uint64_t p7_wgate_bytes;
    uint64_t p7_wup_z0_bytes;
    uint64_t p7_wup_z1_bytes;
    uint64_t p7_wdown_z0_bytes;
    uint64_t p7_wdown_z1_bytes;
    uint64_t wdown_sink_bytes;

    /* Dimensions, Flags & Calibrated Thresholds */
    uint32_t inter_dim;                 /* % 4 == 0 */
    uint32_t p7_inter_z0;               /* 0 if !has_p7, else % 4 == 0 */
    uint32_t p7_inter_z1;               /* 0 if !has_p7, else % 4 == 0 */
    uint32_t n_wdown_sinks;             /* 0..NR_MAX_SINK_ROWS */
    uint32_t has_p7;                    /* 0|1 */
    uint32_t has_nf3_gu;                /* 0|1 */
    uint32_t has_fused;                 /* 0|1 */
    uint32_t _pad0;
    float    wdown_med_col_norm;
    float    tau2_a0;
    float    tau1_a1;
    float    tau2_a1;
    float    tau1_p7;
    float    tau2_p7;
} NrPcFfnDesc;

/* ============================================================================
 * 3. model_base_{bf16,q4_0}.bin ("NRB1"): 48 B header + descs
 * ============================================================================ */
typedef struct {
    uint32_t magic;                /* +0   "NRB1" */
    uint32_t version;              /* +4   1 */
    uint32_t n_layers;             /* +8   */
    uint32_t n_ffn_descs;          /* +12  */
    uint32_t dtype_id;             /* +16  NR_DTYPE_BF16 or NR_DTYPE_Q4_0 */
    uint32_t _pad0;                /* +20  0 */
    uint64_t off_layer_descs;      /* +24  */
    uint64_t off_ffn_descs;        /* +32  */
    uint64_t total_file_bytes;     /* +40  */
} NrBasePackHeader;

typedef struct {
    uint64_t off_wq;
    uint64_t off_bq;
    uint64_t off_wk;
    uint64_t off_bk;
    uint64_t off_wv;
    uint64_t off_bv;
    uint64_t off_wo;
    uint64_t off_router_bf16;
    uint64_t attn_payload_bytes;
    uint64_t router_payload_bytes;
    uint32_t layer_type;
    uint32_t ffn_desc_start;
    uint32_t n_ffn_experts;
    uint32_t shared_ffn_desc_idx;
} NrBaseLayerDesc;

typedef struct {
    uint64_t off_wgate;
    uint64_t off_wup;
    uint64_t off_wdown;
    uint64_t ffn_payload_bytes;
    uint32_t inter_dim;
    uint32_t _pad0;
} NrBaseFfnDesc;

/* ============================================================================
 * 4. lm_head_{int8,nf4,q4_0,1bit_skip}.bin ("NRL1"): 48 B header
 * ============================================================================ */
typedef struct {
    uint32_t magic;                /* +0   "NRL1" */
    uint32_t version;              /* +4   1 */
    uint32_t dtype_id;             /* +8   */
    uint32_t vocab;                /* +12  */
    uint32_t vocab_pad;            /* +16  ((vocab + 31) / 32) * 32 */
    uint32_t hidden;               /* +20  */
    uint64_t off_w_data;           /* +24  64B aligned */
    uint64_t payload_bytes;        /* +32  */
    uint64_t total_file_bytes;     /* +40  */
} NrLmHeadHeader;

#if !defined(__cplusplus) && defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(sizeof(NrCommonHeader) == 192, "NrCommonHeader must be 192 B");
_Static_assert(offsetof(NrCommonHeader, rms_norm_eps) == 96, "rms_norm_eps offset must be 96");
_Static_assert(offsetof(NrCommonHeader, off_embed_bf16) == 112, "off_embed_bf16 offset must be 112");
_Static_assert(offsetof(NrCommonHeader, off_s1_hid_xor) == 168, "off_s1_hid_xor offset must be 168");
_Static_assert(offsetof(NrCommonHeader, total_file_bytes) == 184, "total_file_bytes offset must be 184");

_Static_assert(sizeof(NrPcPackHeader) == 64, "NrPcPackHeader must be 64 B");
_Static_assert(offsetof(NrPcPackHeader, off_layer_modes) == 32, "off_layer_modes offset must be 32");
_Static_assert(offsetof(NrPcPackHeader, off_layer_descs) == 40, "off_layer_descs offset must be 40");
_Static_assert(offsetof(NrPcPackHeader, off_ffn_descs) == 48, "off_ffn_descs offset must be 48");

_Static_assert(sizeof(NrPcLayerDesc) == 192, "NrPcLayerDesc must be 192 B");
_Static_assert(offsetof(NrPcLayerDesc, layer_type) == 160, "layer_type offset must be 160");

_Static_assert(sizeof(NrPcFfnDesc) == 336, "NrPcFfnDesc must be 336 B");
_Static_assert(offsetof(NrPcFfnDesc, off_nf3_wgate) == 88, "off_nf3_wgate offset must be 88");
_Static_assert(offsetof(NrPcFfnDesc, inter_dim) == 280, "inter_dim offset must be 280");
_Static_assert(offsetof(NrPcFfnDesc, wdown_med_col_norm) == 312, "wdown_med_col_norm offset must be 312");

_Static_assert(sizeof(NrBasePackHeader) == 48, "NrBasePackHeader must be 48 B");
_Static_assert(sizeof(NrBaseLayerDesc) == 96, "NrBaseLayerDesc must be 96 B");
_Static_assert(sizeof(NrBaseFfnDesc) == 40, "NrBaseFfnDesc must be 40 B");
_Static_assert(sizeof(NrLmHeadHeader) == 48, "NrLmHeadHeader must be 48 B");
#endif

#ifdef __cplusplus
}
#endif
