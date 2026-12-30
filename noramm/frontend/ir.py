"""
Hardware-independent Compiler Intermediate Representation (IR).

ZERO architecture-specific or ISA-specific imports: describes matrices, fused pairs,
classical algebraic structures, Dense/MoE FFNs, Transformer layers, and complete models
independently of target CPU backend.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ShapeSpec:
    orig_m: int
    orig_n: int
    pad_m: int
    pad_n: int
    align_m: int = 4
    align_n: int = 128

    @property
    def needs_pad(self) -> bool:
        return self.orig_m != self.pad_m or self.orig_n != self.pad_n

    @property
    def n_blks_128(self) -> int:
        return self.pad_n // 128 if self.pad_n % 128 == 0 else 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MatrixFeatures:
    orig_m: int
    orig_n: int
    frobenius_norm: float
    rms: float
    max_abs: float
    outlier_ratio: float
    r99: int
    effective_rank_ratio: float
    block_sparsity_8x8: float
    block_sparsity_4x4: float
    has_outlier_blocks: bool
    banded_energy_frac: float
    toeplitz_energy_frac: float
    ssm_hankel_energy_frac: float
    is_banded_toeplitz_ssm: bool
    kron_rel_err: float
    kron_top4_energy: float
    g4_energy_frac: float
    is_small_sensitive: bool
    is_giant_vocab: bool
    sink_rows: list[int] = field(default_factory=list)
    row_norm_max_to_median: float = 1.0
    has_calibration: bool = False
    act_near_zero_frac: float = 0.0
    act_col_outlier_ratio: float = 1.0
    act_dynamic_skip_est: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ClassicalStructureIR:
    """Descriptor for Branch 6 structural / algebraic non-restoring operators."""

    structure_kind: str  # low_rank | block_sparse | banded_toeplitz_ssm | shift_ring | kronecker | korobov_dense | bf16_alias | gcpa8_closure
    kernel_id: str
    shape: ShapeSpec
    rank: int = 0
    block_sparsity: float = 0.0
    diag_energy: float = 0.0
    kron_rel_err: float = 1.0
    composable: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MatrixIR:
    """Hardware-independent compilation plan for a single 2D linear operator W (M x N)."""

    name: str
    shape: ShapeSpec
    branch: str  # S1_small_sensitive | S2_outlier_sink | S3_static_dense | S4_dynamic_skip | S5_giant_vocab | S6_classical
    kernel_id: str
    precision_tier: str  # int8 | nf4 | nf3 | 1bit_bf16_2stage | bf16_alias | fp32_structured
    has_bias: bool = False
    rot_mode: str = "hh1_wd1"  # hh1_wd1 | blk128 | none
    prefetch_policy: str = "nta"  # nta | t0
    sink_rows: list[int] = field(default_factory=list)
    dynamic_skip_threshold: float = 0.0
    batch1_kernel: str = ""
    batch_gt1_kernel: str = ""
    batch_tile_k: int = 8
    skip_top_k: int = 0
    classical: ClassicalStructureIR | None = None
    features: MatrixFeatures | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FusedPairIR:
    """Single-pass fused SwiGLU / GeGLU (W_gate + W_up) operator IR (0 B extra storage)."""

    gate_name: str
    up_name: str
    shape: ShapeSpec
    activation: str = "silu"  # silu | gelu
    has_bias_gate: bool = False
    has_bias_up: bool = False
    rot_mode: str = "hh1_wd1"
    prefetch_policy: str = "nta"
    pf_dist: int = 3584
    precision_tier: str = "nf4"
    batch1_kernel: str = "nr_gemv_fused_wgate_wup_nf4_u8rel_4row_nta"
    batch_gt1_kernel: str = "nr_gemm_fused_wgate_wup_nf4_u8rel_4row_k8"
    batch_tile_k: int = 8
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FfnIR:
    """Hardware-independent FFN IR supporting both Dense and Mixture-of-Experts (MoE) blocks."""

    is_moe: bool = False
    activation: str = "silu"
    fused_gate_up: FusedPairIR | None = None
    gate_proj: MatrixIR | None = None
    up_proj: MatrixIR | None = None
    down_proj: MatrixIR | None = None
    # MoE fields
    num_experts: int = 0
    num_experts_per_tok: int = 0
    router: MatrixIR | None = None
    experts: list[FfnIR] = field(default_factory=list)
    shared_expert: FfnIR | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LayerIR:
    """Hardware-independent Transformer layer IR."""

    layer_idx: int
    q_proj: MatrixIR
    k_proj: MatrixIR
    v_proj: MatrixIR
    o_proj: MatrixIR
    ffn: FfnIR
    has_qkv_bias: bool = False
    has_qk_norm: bool = False
    precision_tier: str = "A0_nf4_fused"
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ModelIR:
    """
    Complete hardware-independent Transformer model compilation IR.
    Supports Dense & MoE, tied/untied embeddings, QKV bias, QK-Norm,
    q_dim != hidden_size, explicit head_dim, bos_token_id fallback, and rope_theta/rope_scaling.
    """

    model_name: str
    arch_type: str = "dense"  # dense | moe
    vocab_size: int = 0
    hidden_size: int = 0
    intermediate_size: int = 0
    num_hidden_layers: int = 0
    num_attention_heads: int = 0
    num_key_value_heads: int = 0
    head_dim: int = 0
    q_dim: int = 0
    tie_word_embeddings: bool = True
    has_qkv_bias: bool = False
    has_qk_norm: bool = False
    bos_token_id: int | None = None
    eos_token_id: int | None = None
    rope_theta: float = 10000.0
    rope_scaling: dict[str, Any] | None = None
    rms_norm_eps: float = 1e-6
    rot_mode: str = "hh1_wd1"
    prefetch_policy: str = "nta"
    layers: list[LayerIR] = field(default_factory=list)
    lm_head: MatrixIR | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def resolved_head_dim(self) -> int:
        if self.head_dim > 0:
            return self.head_dim
        if self.num_attention_heads > 0 and self.hidden_size > 0:
            return self.hidden_size // self.num_attention_heads
        return 0

    def resolved_q_dim(self) -> int:
        if self.q_dim > 0:
            return self.q_dim
        return self.num_attention_heads * self.resolved_head_dim()

    def resolved_bos_token_id(self) -> int:
        if self.bos_token_id is not None:
            return int(self.bos_token_id)
        if self.eos_token_id is not None:
            return int(self.eos_token_id)
        return 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
