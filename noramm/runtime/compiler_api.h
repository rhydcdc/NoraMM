#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
  #if defined(NR_BUILD_DLL)
    #define NR_API __declspec(dllexport)
  #else
    #define NR_API
  #endif
#else
  #define NR_API __attribute__((visibility("default")))
#endif

/* ============================================================================
 * Exported C API for libnr_compiler.dll / libnr_compiler.so
 * ============================================================================ */

/* Runtime hardware check, physical core discovery, and thread-pool lifecycle */
NR_API int      nr_rt_check_avx2(void);
NR_API uint32_t nr_rt_get_physical_cores(void);
NR_API int      nr_rt_init(uint32_t n_threads);
NR_API uint32_t nr_rt_get_num_threads(void);
NR_API void     nr_rt_shutdown(void);

/* Unified arbitrary-shape linear / matrix execution descriptor.
 * Handles arbitrary (orig_m, orig_n) -> auto-pad to (pad_m, pad_n) -> exact slice to (batch, orig_m),
 * automatically routing batch==1 to GEMV (all-nta) and batch>1 to Hybrid K=8/K=4 GEMM! */
typedef struct {
    uint32_t kernel_kind;      /* NR_DTYPE_* from compiler_format.h */
    uint32_t rot_mode;         /* NR_ROT_BLK128 (0), NR_ROT_HH1_WD1 (1), NR_ROT_NONE (2) */
    uint32_t orig_m;           /* unpadded output rows */
    uint32_t orig_n;           /* unpadded input cols */
    uint32_t pad_m;            /* padded output rows matching w_data */
    uint32_t pad_n;            /* padded input cols matching w_data */
    uint32_t batch;            /* >= 1 */
    uint32_t n_sink_rows;      /* 0..64 */
    uint32_t fused_do_swiglu;  /* for NR_DTYPE_FUSED_GATE_UP_NF4: 0=raw gate/up, 1=SiLU(gate)*up */
    uint32_t lmhead_skip_k;    /* for NR_DTYPE_LMH_1BIT_SKIP (0 = stage-1 coarse only) */
    uint32_t rot_tag;          /* deterministic SplitMix64 tag for hh1_wd1 (default 0) */
    uint32_t _pad0;            /* 0 */
    const uint8_t  *w_data;         /* compiled quantized weight slab */
    const float    *bias;           /* optional [pad_m] (or bias_gate for fused) */
    const float    *bias2;          /* optional [pad_m] bias_up for fused */
    const uint32_t *sink_row_idx;   /* optional [n_sink_rows] */
    const uint16_t *sink_rows_bf16; /* optional BF16 sink rows (or full BF16 matrix for 1bit_skip) */
    const float    *x_in;           /* input [batch][orig_n] FP32 */
    float          *y_out;          /* output [batch][orig_m] FP32 */
    float          *y_out2;         /* optional output2 [batch][orig_m] (up_out for fused do_swiglu==0) */
    const uint32_t *s1_sign_xor;    /* optional [pad_n] (or [pad_m] for wdown) sign XOR; NULL=auto */
} NrLinearExecParams;

/* Returns 0 on success, non-zero error code on invalid args or unsupported ISA. */
NR_API int nr_linear_exec_f32(const NrLinearExecParams *params);

#ifdef __cplusplus
}
#endif
