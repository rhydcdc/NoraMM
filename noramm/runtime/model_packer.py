"""
Standalone Binary Pack Writer for the CPU Non-Restoring Compiler.

Writes 64-byte-aligned, uint64-offset binary packs strictly matching
noramm/runtime/compiler_format.h:
  - model_common.bin          ("NRM1", 192 B header)
  - model_pc_pack.bin         ("NRP1", 64 B header + layer_modes + descs)
  - model_base_bf16.bin       ("NRB1", 48 B header + descs)
  - model_base_q4_0.bin       ("NRB1", 48 B header + descs)
  - lm_head_{int8,nf4,q4_0,1bit_skip}.bin ("NRL1", 48 B header)

Supports BOTH Dense and MoE Transformers (with optional shared expert),
all HF architecture variations (tied/untied embeddings, QKV bias, per-head
QK-RMSNorm, q_dim != hidden, arbitrary vocab -> vocab_pad%32), hh1_wd1 / blk128,
fused_nta W_gate+W_up, per-layer mixed-precision layer_modes[] + NF3 4-row slabs,
P4B Mean-Folding, and optional P7 50/50 NF4/NF3-GPTQ.
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..core.primitives import (
    DEFAULT_SENTINEL_BYTES,
    apply_transform_rows,
    bf16_to_f32,
    encode_base_bf16 as _encode_base_bf16,
    encode_base_q4_0 as _encode_base_q4_0,
    encode_fused_wgate_wup_nf4_u8rel_4row,
    encode_int8_u8rel_4row,
    encode_lmhead_1bit_32row,
    encode_nf3_gptq_blk128,
    encode_nf3_u8rel_1row,
    encode_nf3_u8rel_4row,
    encode_nf3_u8rel_4row_from_weights,
    encode_nf4_u8rel_1row,
    encode_nf4_u8rel_4row,
    encode_sink_rows_bf16,
    encode_wdown_col_nf3_u8rel,
    encode_wdown_col_nf4_u8rel,
    make_global_sign_masks,
    pad_vocab_32,
    quantize_nf3_sym_blk128,
    round_to_bf16_u16,
)
from ..frontend.analyzer import detect_sink_rows

# ==============================================================================
# Format Constants (exact match to compiler_format.h)
# ==============================================================================
NR_MAGIC_COMMON = 0x314D524E  # "NRM1"
NR_MAGIC_PC = 0x3150524E      # "NRP1"
NR_MAGIC_BASE = 0x3142524E    # "NRB1"
NR_MAGIC_LMHEAD = 0x314C524E  # "NRL1"
NR_FORMAT_VERSION = 1

NR_LAYER_DENSE = 0
NR_LAYER_MOE = 1
NR_NO_FFN_DESC = 0xFFFFFFFF

NR_ROT_BLK128 = 0
NR_ROT_HH1_WD1 = 1
NR_ROT_NONE = 2

NR_DTYPE_FP32 = 0
NR_DTYPE_BF16 = 1
NR_DTYPE_Q4_0 = 2
NR_DTYPE_INT8_4ROW = 3
NR_DTYPE_NF4_4ROW = 4
NR_DTYPE_LMH_1BIT_SKIP = 5
NR_DTYPE_NF3_4ROW = 6
NR_DTYPE_NF4_1ROW = 7
NR_DTYPE_FUSED_GATE_UP_NF4 = 8
NR_DTYPE_WDOWN_COL_NF4 = 9
NR_DTYPE_WDOWN_COL_NF3 = 10

NR_LMODE_DENSE0 = 0
NR_LMODE_A0_FUSED = 1
NR_LMODE_A0 = 2
NR_LMODE_A1 = 3
NR_LMODE_NF3_GU_A0 = 4
NR_LMODE_P7 = 5

LMODE_NAME_TO_ID = {
    "D": NR_LMODE_DENSE0,
    "DENSE0": NR_LMODE_DENSE0,
    "F": NR_LMODE_A0_FUSED,
    "A0_FUSED": NR_LMODE_A0_FUSED,
    "0": NR_LMODE_A0,
    "A0": NR_LMODE_A0,
    "1": NR_LMODE_A1,
    "A1": NR_LMODE_A1,
    "3": NR_LMODE_NF3_GU_A0,
    "NF3_GU_A0": NR_LMODE_NF3_GU_A0,
    "7": NR_LMODE_P7,
    "P7": NR_LMODE_P7,
}

# Struct pack formats verified against _Static_assert in compiler_format.h
FMT_COMMON_HDR = "<24I4f10Q"    # 192 B
FMT_PC_HDR = "<8I4Q"            # 64 B
FMT_PC_LAYER_DESC = "<20Q8I"    # 192 B
FMT_PC_FFN_DESC = "<35Q8I6f"    # 336 B
FMT_BASE_HDR = "<6I3Q"          # 48 B
FMT_BASE_LAYER_DESC = "<10Q4I"  # 96 B
FMT_BASE_FFN_DESC = "<4Q2I"     # 40 B
FMT_LMH_HDR = "<6I3Q"           # 48 B

assert struct.calcsize(FMT_COMMON_HDR) == 192
assert struct.calcsize(FMT_PC_HDR) == 64
assert struct.calcsize(FMT_PC_LAYER_DESC) == 192
assert struct.calcsize(FMT_PC_FFN_DESC) == 336
assert struct.calcsize(FMT_BASE_HDR) == 48
assert struct.calcsize(FMT_BASE_LAYER_DESC) == 96
assert struct.calcsize(FMT_BASE_FFN_DESC) == 40
assert struct.calcsize(FMT_LMH_HDR) == 48


@dataclass
class NrModelConfig:
    n_layers: int
    hidden: int
    inter: int
    n_heads: int
    n_kvh: int
    head_dim: int
    vocab: int
    q_dim: int = 0
    bos_token_id: int = 0
    tie_word_embeddings: int = 1
    has_qkv_bias: int = 0
    has_qk_norm: int = 0
    rot_mode: int = NR_ROT_HH1_WD1
    rot_wdown: int = 1
    n_experts: int = 0
    n_experts_per_tok: int = 0
    moe_inter: int = 0
    moe_norm_topk_prob: int = 1
    has_shared_expert: int = 0
    shared_inter: int = 0
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    rope_scaling_factor: float = 1.0

    def __post_init__(self) -> None:
        if self.q_dim <= 0:
            self.q_dim = self.n_heads * self.head_dim
        if self.hidden <= 0 or self.hidden % 128 != 0:
            raise ValueError(f"hidden must be a positive multiple of 128, got {self.hidden}")
        if self.q_dim <= 0 or self.q_dim % 128 != 0:
            raise ValueError(f"q_dim must be a positive multiple of 128, got {self.q_dim}")

    @property
    def vocab_pad(self) -> int:
        return pad_vocab_32(self.vocab)

    @property
    def kv_dim(self) -> int:
        return self.n_kvh * self.head_dim


class AlignedBinWriter:
    """64-byte-aligned binary stream writer supporting >4 GB files."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.path, "wb")
        self._pos = 0

    def tell(self) -> int:
        return self._pos

    def align(self, alignment: int = 64) -> int:
        rem = self._pos % alignment
        if rem != 0:
            pad = alignment - rem
            self._f.write(b"\x00" * pad)
            self._pos += pad
        return self._pos

    def reserve(self, nbytes: int) -> int:
        off = self._pos
        self._f.write(b"\x00" * nbytes)
        self._pos += nbytes
        return off

    def write_aligned(self, data: bytes | bytearray | memoryview, alignment: int = 64) -> int:
        off = self.align(alignment)
        self._f.write(data)
        self._pos += len(data)
        return off

    def patch_at(self, offset: int, data: bytes) -> None:
        cur = self._pos
        self._f.seek(offset, os.SEEK_SET)
        self._f.write(data)
        self._f.seek(cur, os.SEEK_SET)

    def close(self) -> int:
        self.align(64)
        total = self._pos
        self._f.close()
        return total

    def __enter__(self) -> "AlignedBinWriter":
        return self

    def __exit__(self, *args: Any) -> None:
        if not self._f.closed:
            self._f.close()


def _pad_rows_bf16(mat: np.ndarray, target_rows: int) -> bytes:
    M, N = mat.shape
    if M == target_rows:
        return round_to_bf16_u16(mat).tobytes()
    out = np.zeros((target_rows, N), dtype=np.uint16)
    out[:M] = round_to_bf16_u16(mat)
    return out.tobytes()


def write_nr_common_bin(
    out_dir: Path | str,
    cfg: NrModelConfig,
    embed_f32: np.ndarray,
    lm_head_f32: np.ndarray | None,
    final_norm_f32: np.ndarray,
    in_norms_f32: np.ndarray,
    post_norms_f32: np.ndarray,
    q_norms_f32: np.ndarray | None = None,
    k_norms_f32: np.ndarray | None = None,
    s1_hid_xor: np.ndarray | None = None,
    s1_q_xor: np.ndarray | None = None,
) -> Path:
    """Write model_common.bin ('NRM1') with 64-byte alignment."""
    out_path = Path(out_dir) / "model_common.bin"
    vp = cfg.vocab_pad
    H = cfg.hidden

    if s1_hid_xor is None and cfg.rot_mode == NR_ROT_HH1_WD1:
        _, _, s1_hid_xor, _ = make_global_sign_masks(H, tag=0)
    if s1_q_xor is None:
        # Always generate deterministic s1_q_xor (tag=1) for W_o (used by both blk128 & hh1_wd1)
        _, _, s1_q_xor, _ = make_global_sign_masks(cfg.q_dim, tag=1)

    with AlignedBinWriter(out_path) as w:
        w.reserve(struct.calcsize(FMT_COMMON_HDR))
        off_embed = w.write_aligned(_pad_rows_bf16(embed_f32, vp))
        if cfg.tie_word_embeddings or lm_head_f32 is None:
            off_lmh = off_embed
        else:
            off_lmh = w.write_aligned(_pad_rows_bf16(lm_head_f32, vp))

        off_fn = w.write_aligned(np.ascontiguousarray(final_norm_f32, dtype=np.float32).tobytes())
        off_in = w.write_aligned(np.ascontiguousarray(in_norms_f32, dtype=np.float32).tobytes())
        off_pn = w.write_aligned(np.ascontiguousarray(post_norms_f32, dtype=np.float32).tobytes())

        off_qn = 0
        off_kn = 0
        if cfg.has_qk_norm:
            if q_norms_f32 is None or k_norms_f32 is None:
                raise ValueError("has_qk_norm=1 requires q_norms_f32 and k_norms_f32")
            off_qn = w.write_aligned(np.ascontiguousarray(q_norms_f32, dtype=np.float32).tobytes())
            off_kn = w.write_aligned(np.ascontiguousarray(k_norms_f32, dtype=np.float32).tobytes())

        off_s1_hid = (
            w.write_aligned(np.ascontiguousarray(s1_hid_xor, dtype=np.uint32).tobytes())
            if s1_hid_xor is not None
            else 0
        )
        off_s1_q = (
            w.write_aligned(np.ascontiguousarray(s1_q_xor, dtype=np.uint32).tobytes())
            if s1_q_xor is not None
            else 0
        )

        w.align(64)
        total_bytes = w.tell()
        hdr = struct.pack(
            FMT_COMMON_HDR,
            NR_MAGIC_COMMON,
            NR_FORMAT_VERSION,
            cfg.n_layers,
            cfg.hidden,
            cfg.inter,
            cfg.n_heads,
            cfg.n_kvh,
            cfg.head_dim,
            cfg.q_dim,
            cfg.vocab,
            vp,
            cfg.bos_token_id,
            int(bool(cfg.tie_word_embeddings)),
            int(bool(cfg.has_qkv_bias)),
            int(bool(cfg.has_qk_norm)),
            cfg.rot_mode,
            int(bool(cfg.rot_wdown)),
            cfg.n_experts,
            cfg.n_experts_per_tok,
            cfg.moe_inter,
            int(bool(cfg.moe_norm_topk_prob)),
            int(bool(cfg.has_shared_expert)),
            cfg.shared_inter,
            0,  # _pad0
            float(cfg.rms_norm_eps),
            float(cfg.rope_theta),
            float(cfg.rope_scaling_factor),
            0.0,  # _pad1_f
            off_embed,
            off_lmh,
            off_fn,
            off_in,
            off_pn,
            off_qn,
            off_kn,
            off_s1_hid,
            off_s1_q,
            total_bytes,
        )
        w.patch_at(0, hdr)
    return out_path


def write_nr_lmhead_pack(
    out_path: Path | str,
    W_lmh_f32: np.ndarray,
    dtype_name: str,
    final_norm_f32: np.ndarray | None = None,
) -> Path:
    """Write lm_head_{int8,nf4,q4_0,1bit_skip}.bin ('NRL1')."""
    vocab, H = int(W_lmh_f32.shape[0]), int(W_lmh_f32.shape[1])
    vp = pad_vocab_32(vocab)
    if H % 128 != 0:
        raise ValueError(f"LM-head hidden must be %128==0, got {H}")

    if dtype_name == "1bit_skip":
        dtype_id = NR_DTYPE_LMH_1BIT_SKIP
        blob, _ = encode_lmhead_1bit_32row(W_lmh_f32, final_norm_w=final_norm_f32)
    else:
        W_pad = np.zeros((vp, H), dtype=np.float32)
        W_pad[:vocab] = np.asarray(W_lmh_f32, dtype=np.float32)
        if dtype_name == "q4_0":
            dtype_id = NR_DTYPE_Q4_0
            blob = _encode_base_q4_0(W_pad)
        elif dtype_name == "int8":
            dtype_id = NR_DTYPE_INT8_4ROW
            W_rot = apply_transform_rows(W_pad, kind="blk128", s1=None)
            blob = encode_int8_u8rel_4row(W_rot)
        elif dtype_name == "nf4":
            dtype_id = NR_DTYPE_NF4_4ROW
            W_rot = apply_transform_rows(W_pad, kind="blk128", s1=None)
            blob = encode_nf4_u8rel_4row(W_rot)
        else:
            raise ValueError(f"Unknown lm_head dtype_name={dtype_name!r}")

    payload_bytes = max(0, len(blob) - DEFAULT_SENTINEL_BYTES)
    p = Path(out_path)
    with AlignedBinWriter(p) as w:
        w.reserve(struct.calcsize(FMT_LMH_HDR))
        off_w = w.write_aligned(blob)
        w.align(64)
        total_bytes = w.tell()
        hdr = struct.pack(
            FMT_LMH_HDR,
            NR_MAGIC_LMHEAD,
            NR_FORMAT_VERSION,
            dtype_id,
            vocab,
            vp,
            H,
            off_w,
            payload_bytes,
            total_bytes,
        )
        w.patch_at(0, hdr)
    return p


def encode_nr_lmhead_1bit_skip_from_common(data_dir: Path | str) -> Path:
    """Data-free encode lm_head_1bit_skip.bin directly from model_common.bin."""
    d = Path(data_dir)
    raw = (d / "model_common.bin").read_bytes()
    fields = struct.unpack(FMT_COMMON_HDR, raw[: struct.calcsize(FMT_COMMON_HDR)])
    magic = fields[0]
    if magic != NR_MAGIC_COMMON:
        raise ValueError(f"Invalid model_common.bin magic: 0x{magic:08x}")
    H = fields[3]
    vocab = fields[9]
    off_lmh = fields[29]
    off_fn = fields[30]
    lmh_u16 = np.frombuffer(raw, dtype=np.uint16, count=vocab * H, offset=off_lmh).reshape(vocab, H)
    fn_f32 = np.frombuffer(raw, dtype=np.float32, count=H, offset=off_fn)
    W_lmh = bf16_to_f32(lmh_u16)
    return write_nr_lmhead_pack(d / "lm_head_1bit_skip.bin", W_lmh, "1bit_skip", final_norm_f32=fn_f32)


def _calibrate_ffn_thresholds(
    W_up: np.ndarray,
    W_down: np.ndarray,
    X_h1: np.ndarray | None = None,
    W_gate: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute exact w1_bf16, cn_bf16, wdown_med_col_norm, and data-driven skip thresholds."""
    w1_norm = np.linalg.norm(W_up.astype(np.float64), axis=1).astype(np.float32)
    cn_norm = np.linalg.norm(W_down.astype(np.float64), axis=0).astype(np.float32)
    med_cn = float(np.median(cn_norm)) if cn_norm.size > 0 else 1.0
    if med_cn <= 1e-12:
        med_cn = 1.0

    # Safe calibrated thresholds (mildly conservative when calibration activations are absent)
    tau2_a0 = 0.05
    tau1_a1 = 0.03
    tau2_a1 = 0.07
    tau1_p7 = 0.035
    tau2_p7 = 0.08

    if X_h1 is not None and W_gate is not None and X_h1.shape[0] > 0:
        X32 = np.asarray(X_h1, dtype=np.float32)
        g = X32 @ W_gate.T
        u = X32 @ W_up.T
        silu = g / (1.0 + np.exp(-np.clip(g, -40.0, 40.0)))
        a = silu * u
        # Estimate target quantiles on weighted magnitude |a_j| * cn_j / (rms(a) * med_cn)
        a_rms = np.sqrt(np.mean(a * a, axis=1, keepdims=True)) + 1e-12
        score2 = (np.abs(a) * cn_norm[None, :]) / (a_rms * med_cn)
        # Keep ~65% active for A0 (35% skip), ~55% active for A1 (45% skip)
        q_a0 = float(np.quantile(score2, 0.30))
        q_a1 = float(np.quantile(score2, 0.40))
        tau2_a0 = float(np.clip(q_a0, 0.02, 0.25))
        tau2_a1 = float(np.clip(q_a1, 0.03, 0.35))
        tau2_p7 = float(np.clip(q_a1 * 1.1, 0.035, 0.40))

        s_rms = np.sqrt(np.mean(silu * silu, axis=1, keepdims=True)) + 1e-12
        med_w1 = float(np.median(w1_norm)) + 1e-12
        score1 = (np.abs(silu) * w1_norm[None, :]) / (s_rms * med_w1)
        tau1_a1 = float(np.clip(float(np.quantile(score1, 0.25)), 0.015, 0.20))
        tau1_p7 = float(np.clip(tau1_a1 * 1.1, 0.02, 0.25))

    return {
        "w1_bf16": round_to_bf16_u16(w1_norm),
        "cn_bf16": round_to_bf16_u16(cn_norm),
        "wdown_med_col_norm": med_cn,
        "tau2_a0": tau2_a0,
        "tau1_a1": tau1_a1,
        "tau2_a1": tau2_a1,
        "tau1_p7": tau1_p7,
        "tau2_p7": tau2_p7,
    }


def _pack_pc_ffn_desc_bytes(d: dict[str, Any]) -> bytes:
    return struct.pack(
        FMT_PC_FFN_DESC,
        d["off_m1_wgate_up_fused"],
        d["off_m1_wgate"],
        d["off_m1_wup"],
        d["off_m1_wdown"],
        d["off_wdown_sink_idx"],
        d["off_m1_wdown_sink_bf16"],
        d["off_mu_h1"],
        d["off_bmf_gate"],
        d["off_bmf_up"],
        d["off_m1_w1_bf16"],
        d["off_m1_cn_bf16"],
        d["off_nf3_wgate"],
        d["off_nf3_wup"],
        d["off_p7_wgate_z0"],
        d["off_p7_wgate_z1"],
        d["off_p7_wup_z0"],
        d["off_p7_wup_z1"],
        d["off_p7_wdown_z0"],
        d["off_p7_wdown_z1"],
        d["off_p7_wdown_z0_sink_bf16"],
        d["off_p7_wdown_z1_sink_bf16"],
        d["off_p7_w1_bf16"],
        d["off_p7_cn_bf16"],
        d["m1_wgate_up_fused_bytes"],
        d["m1_wgate_bytes"],
        d["m1_wup_bytes"],
        d["m1_wdown_main_bytes"],
        d["nf3_wgate_bytes"],
        d["nf3_wup_bytes"],
        d["p7_wgate_bytes"],
        d["p7_wup_z0_bytes"],
        d["p7_wup_z1_bytes"],
        d["p7_wdown_z0_bytes"],
        d["p7_wdown_z1_bytes"],
        d["wdown_sink_bytes"],
        d["inter_dim"],
        d["p7_inter_z0"],
        d["p7_inter_z1"],
        d["n_wdown_sinks"],
        d["has_p7"],
        d["has_nf3_gu"],
        d["has_fused"],
        0,  # _pad0
        float(d["wdown_med_col_norm"]),
        float(d["tau2_a0"]),
        float(d["tau1_a1"]),
        float(d["tau2_a1"]),
        float(d["tau1_p7"]),
        float(d["tau2_p7"]),
    )


def _encode_single_pc_ffn(
    pw: AlignedBinWriter,
    W_gate: np.ndarray,
    W_up: np.ndarray,
    W_down: np.ndarray,
    rot_kind: str,
    wd_rot_kind: str,
    s1_hid: np.ndarray | None,
    mu_h1: np.ndarray | None,
    X_h1_cal: np.ndarray | None,
    encode_fused: bool,
    encode_unfused_m1: bool,
    encode_nf3_gu: bool,
    encode_p7: bool,
    zero_mu_h1: bool,
    sink_ratio_thresh: float,
) -> dict[str, Any]:
    inter_dim, H = int(W_gate.shape[0]), int(W_gate.shape[1])
    if inter_dim % 4 != 0 or H % 128 != 0:
        raise ValueError(f"FFN shape must have inter%4==0, hidden%128==0, got {(inter_dim, H)}")

    Wg32 = np.ascontiguousarray(W_gate, dtype=np.float32)
    Wu32 = np.ascontiguousarray(W_up, dtype=np.float32)
    Wd32 = np.ascontiguousarray(W_down, dtype=np.float32)

    Wg_rot = apply_transform_rows(Wg32, kind=rot_kind, s1=s1_hid)
    Wu_rot = apply_transform_rows(Wu32, kind=rot_kind, s1=s1_hid)

    # Pure data-driven sink detection on W_down (> 2.5x median)
    wd_sinks, _ = detect_sink_rows(Wd32, ratio_thresh=sink_ratio_thresh, max_sinks=64)
    wd_slab, wd_sidx, wd_sbf16 = encode_wdown_col_nf4_u8rel(
        Wd32,
        sink_rows=wd_sinks,
        rot_mode=wd_rot_kind,
        s1=s1_hid if wd_rot_kind == "hh1_wd1" else None,
    )

    off_fused = 0
    fused_bytes = 0
    if encode_fused:
        fused_blob = encode_fused_wgate_wup_nf4_u8rel_4row(Wg_rot, Wu_rot)
        off_fused = pw.write_aligned(fused_blob)
        fused_bytes = max(0, len(fused_blob) - DEFAULT_SENTINEL_BYTES)

    off_m1_wg = 0
    off_m1_wu = 0
    m1_wg_bytes = 0
    m1_wu_bytes = 0
    if encode_unfused_m1 or not encode_fused:
        wg_blob = encode_nf4_u8rel_4row(Wg_rot)
        wu_blob = encode_nf4_u8rel_1row(Wu_rot)
        off_m1_wg = pw.write_aligned(wg_blob)
        off_m1_wu = pw.write_aligned(wu_blob)
        m1_wg_bytes = max(0, len(wg_blob) - DEFAULT_SENTINEL_BYTES)
        m1_wu_bytes = max(0, len(wu_blob) - DEFAULT_SENTINEL_BYTES)

    off_m1_wd = pw.write_aligned(wd_slab)
    m1_wd_bytes = max(0, len(wd_slab) - DEFAULT_SENTINEL_BYTES)

    off_wd_sidx = pw.write_aligned(wd_sidx.tobytes()) if len(wd_sidx) > 0 else 0
    off_wd_sbf16 = pw.write_aligned(wd_sbf16) if len(wd_sbf16) > 0 else 0

    # P4B Mean-Folding
    off_mu_h1 = 0
    off_bmf_gate = 0
    off_bmf_up = 0
    if (not zero_mu_h1) and (mu_h1 is not None):
        mu_f32 = np.ascontiguousarray(mu_h1, dtype=np.float32).reshape(H)
        if float(np.linalg.norm(mu_f32)) > 1e-12:
            bmf_g = (Wg32.astype(np.float64) @ mu_f32.astype(np.float64)).astype(np.float32)
            bmf_u = (Wu32.astype(np.float64) @ mu_f32.astype(np.float64)).astype(np.float32)
            off_mu_h1 = pw.write_aligned(mu_f32.tobytes())
            off_bmf_gate = pw.write_aligned(bmf_g.tobytes())
            off_bmf_up = pw.write_aligned(bmf_u.tobytes())

    th = _calibrate_ffn_thresholds(Wu32, Wd32, X_h1=X_h1_cal, W_gate=Wg32)
    off_w1 = pw.write_aligned(th["w1_bf16"].tobytes())
    off_cn = pw.write_aligned(th["cn_bf16"].tobytes())

    # Optional NF3 4-Row W_gate / W_up (for mixed-precision NF3_GU_A0)
    off_nf3_wg = 0
    off_nf3_wu = 0
    nf3_wg_bytes = 0
    nf3_wu_bytes = 0
    if encode_nf3_gu:
        X_cal_rot = None
        if X_h1_cal is not None and X_h1_cal.shape[0] >= 8:
            Xc = np.asarray(X_h1_cal, dtype=np.float32)
            if (not zero_mu_h1) and (mu_h1 is not None):
                Xc = Xc - np.asarray(mu_h1, dtype=np.float32)[None, :]
            X_cal_rot = apply_transform_rows(Xc, kind=rot_kind, s1=s1_hid)
        nf3_wg_blob = encode_nf3_u8rel_4row_from_weights(Wg_rot, X_calib_rot=X_cal_rot)
        nf3_wu_blob = encode_nf3_u8rel_4row_from_weights(Wu_rot, X_calib_rot=X_cal_rot)
        off_nf3_wg = pw.write_aligned(nf3_wg_blob)
        off_nf3_wu = pw.write_aligned(nf3_wu_blob)
        nf3_wg_bytes = max(0, len(nf3_wg_blob) - DEFAULT_SENTINEL_BYTES)
        nf3_wu_bytes = max(0, len(nf3_wu_blob) - DEFAULT_SENTINEL_BYTES)

    # Optional Mode 2 P7 (50/50 NF4/NF3-GPTQ striped)
    p7_fields = {
        "off_p7_wgate_z0": 0,
        "off_p7_wgate_z1": 0,
        "off_p7_wup_z0": 0,
        "off_p7_wup_z1": 0,
        "off_p7_wdown_z0": 0,
        "off_p7_wdown_z1": 0,
        "off_p7_wdown_z0_sink_bf16": 0,
        "off_p7_wdown_z1_sink_bf16": 0,
        "off_p7_w1_bf16": 0,
        "off_p7_cn_bf16": 0,
        "p7_wgate_bytes": 0,
        "p7_wup_z0_bytes": 0,
        "p7_wup_z1_bytes": 0,
        "p7_wdown_z0_bytes": 0,
        "p7_wdown_z1_bytes": 0,
        "p7_inter_z0": 0,
        "p7_inter_z1": 0,
        "has_p7": 0,
    }
    if encode_p7 and inter_dim >= 8:
        # Sort neurons by importance = ||W_down[:, j]||_2 * ||W_up[j, :]||_2 descending
        imp = np.linalg.norm(Wd32, axis=0) * np.linalg.norm(Wu32, axis=1)
        perm = np.argsort(imp)[::-1]
        z0 = ((inter_dim // 2) // 4) * 4
        if z0 < 4:
            z0 = 4
        z1 = inter_dim - z0
        if z1 >= 4 and (z1 % 4) == 0:
            p0 = perm[:z0]
            p1 = perm[z0:]
            Wg_z0 = Wg_rot[p0]
            Wg_z1 = Wg_rot[p1]
            Wu_z0 = Wu_rot[p0]
            Wu_z1 = Wu_rot[p1]
            Wd_z0 = Wd32[:, p0]
            Wd_z1 = Wd32[:, p1]

            b_wg0 = encode_nf4_u8rel_4row(Wg_z0)
            b_wu0 = encode_nf4_u8rel_1row(Wu_z0)
            b_wd0, _, sbf0 = encode_wdown_col_nf4_u8rel(
                Wd_z0, sink_rows=wd_sinks, rot_mode=wd_rot_kind,
                s1=s1_hid if wd_rot_kind == "hh1_wd1" else None,
            )

            X_cal_rot = None
            if X_h1_cal is not None and X_h1_cal.shape[0] >= 8:
                Xc = np.asarray(X_h1_cal, dtype=np.float32)
                if (not zero_mu_h1) and (mu_h1 is not None):
                    Xc = Xc - np.asarray(mu_h1, dtype=np.float32)[None, :]
                X_cal_rot = apply_transform_rows(Xc, kind=rot_kind, s1=s1_hid)

            if X_cal_rot is not None:
                ig1, sg1 = encode_nf3_gptq_blk128(Wg_z1, X_cal_rot)
                iu1, su1 = encode_nf3_gptq_blk128(Wu_z1, X_cal_rot)
            else:
                nb = H // 128
                ig1_f, sg1_f = quantize_nf3_sym_blk128(Wg_z1.reshape(z1 * nb, 128))
                ig1 = ig1_f.reshape(z1, nb, 128)
                sg1 = round_to_bf16_u16(bf16_to_f32(sg1_f.reshape(z1, nb)) * 0.5)
                iu1_f, su1_f = quantize_nf3_sym_blk128(Wu_z1.reshape(z1 * nb, 128))
                iu1 = iu1_f.reshape(z1, nb, 128)
                su1 = round_to_bf16_u16(bf16_to_f32(su1_f.reshape(z1, nb)) * 0.5)

            b_wg1 = encode_nf3_u8rel_4row(ig1, sg1)
            b_wu1 = encode_nf3_u8rel_1row(iu1, su1)
            b_wd1, _, sbf1 = encode_wdown_col_nf3_u8rel(
                Wd_z1, sink_rows=wd_sinks, rot_mode=wd_rot_kind,
                s1=s1_hid if wd_rot_kind == "hh1_wd1" else None,
            )

            w1_perm = round_to_bf16_u16(np.linalg.norm(Wu32[perm], axis=1))
            cn_perm = round_to_bf16_u16(np.linalg.norm(Wd32[:, perm], axis=0))

            p7_fields.update({
                "off_p7_wgate_z0": pw.write_aligned(b_wg0),
                "off_p7_wgate_z1": pw.write_aligned(b_wg1),
                "off_p7_wup_z0": pw.write_aligned(b_wu0),
                "off_p7_wup_z1": pw.write_aligned(b_wu1),
                "off_p7_wdown_z0": pw.write_aligned(b_wd0),
                "off_p7_wdown_z1": pw.write_aligned(b_wd1),
                "off_p7_wdown_z0_sink_bf16": pw.write_aligned(sbf0) if len(sbf0) > 0 else 0,
                "off_p7_wdown_z1_sink_bf16": pw.write_aligned(sbf1) if len(sbf1) > 0 else 0,
                "off_p7_w1_bf16": pw.write_aligned(w1_perm.tobytes()),
                "off_p7_cn_bf16": pw.write_aligned(cn_perm.tobytes()),
                "p7_wgate_bytes": max(0, len(b_wg0) - DEFAULT_SENTINEL_BYTES) + max(0, len(b_wg1) - DEFAULT_SENTINEL_BYTES),
                "p7_wup_z0_bytes": max(0, len(b_wu0) - DEFAULT_SENTINEL_BYTES),
                "p7_wup_z1_bytes": max(0, len(b_wu1) - DEFAULT_SENTINEL_BYTES),
                "p7_wdown_z0_bytes": max(0, len(b_wd0) - DEFAULT_SENTINEL_BYTES),
                "p7_wdown_z1_bytes": max(0, len(b_wd1) - DEFAULT_SENTINEL_BYTES),
                "p7_inter_z0": z0,
                "p7_inter_z1": z1,
                "has_p7": 1,
            })

    return {
        "off_m1_wgate_up_fused": off_fused,
        "off_m1_wgate": off_m1_wg,
        "off_m1_wup": off_m1_wu,
        "off_m1_wdown": off_m1_wd,
        "off_wdown_sink_idx": off_wd_sidx,
        "off_m1_wdown_sink_bf16": off_wd_sbf16,
        "off_mu_h1": off_mu_h1,
        "off_bmf_gate": off_bmf_gate,
        "off_bmf_up": off_bmf_up,
        "off_m1_w1_bf16": off_w1,
        "off_m1_cn_bf16": off_cn,
        "off_nf3_wgate": off_nf3_wg,
        "off_nf3_wup": off_nf3_wu,
        **p7_fields,
        "m1_wgate_up_fused_bytes": fused_bytes,
        "m1_wgate_bytes": m1_wg_bytes,
        "m1_wup_bytes": m1_wu_bytes,
        "m1_wdown_main_bytes": m1_wd_bytes,
        "nf3_wgate_bytes": nf3_wg_bytes,
        "nf3_wup_bytes": nf3_wu_bytes,
        "wdown_sink_bytes": len(wd_sbf16),
        "inter_dim": inter_dim,
        "n_wdown_sinks": len(wd_sidx),
        "has_nf3_gu": 1 if encode_nf3_gu else 0,
        "has_fused": 1 if encode_fused else 0,
        "wdown_med_col_norm": th["wdown_med_col_norm"],
        "tau2_a0": th["tau2_a0"],
        "tau1_a1": th["tau1_a1"],
        "tau2_a1": th["tau2_a1"],
        "tau1_p7": th["tau1_p7"],
        "tau2_p7": th["tau2_p7"],
    }


def encode_nr_layers_to_packs(
    out_dir: Path | str,
    cfg: NrModelConfig,
    layer_data_list: list[dict[str, Any]],
    calib_stats: list[dict[str, Any]] | None = None,
    layer_modes: list[int] | None = None,
    encode_fused: bool = True,
    encode_unfused_m1: bool = True,
    encode_nf3_gu: bool = False,
    encode_p7: bool = False,
    encode_base_bf16: bool = True,
    encode_base_q4_0: bool = True,
    zero_mu_h1: bool = False,
    sink_ratio_thresh: float = 2.5,
) -> dict[str, Any]:
    """
    Encode all layers (Dense or MoE + optional shared expert) into:
      - model_pc_pack.bin
      - model_base_bf16.bin (if encode_base_bf16)
      - model_base_q4_0.bin (if encode_base_q4_0)

    Each entry in layer_data_list has:
      wq, wk, wv, wo (float32 2D)
      optional bq, bk, bv (float32 1D when cfg.has_qkv_bias)
      layer_type: NR_LAYER_DENSE (0) or NR_LAYER_MOE (1)
      If DENSE: w_gate, w_up, w_down
      If MOE:
        router_w (n_experts, hidden)
        experts: list of dicts {"w_gate", "w_up", "w_down"}
        optional shared_expert: dict {"w_gate", "w_up", "w_down"}
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    L_count = cfg.n_layers
    if len(layer_data_list) != L_count:
        raise ValueError(f"Expected {L_count} layers, got {len(layer_data_list)}")

    if layer_modes is None:
        layer_modes = [NR_LMODE_A0_FUSED if encode_fused else NR_LMODE_A0] * L_count
    if len(layer_modes) != L_count:
        raise ValueError(f"layer_modes length {len(layer_modes)} != n_layers {L_count}")

    rot_kind = "hh1_wd1" if cfg.rot_mode == NR_ROT_HH1_WD1 else "blk128"
    wd_rot_kind = "hh1_wd1" if (cfg.rot_mode == NR_ROT_HH1_WD1 and cfg.rot_wdown) else "blk128"
    s1_hid = make_global_sign_masks(cfg.hidden, tag=0)[0] if cfg.rot_mode == NR_ROT_HH1_WD1 else None
    s1_q = make_global_sign_masks(cfg.q_dim, tag=1)[0]

    # Count total FFN descriptors across all layers
    total_ffn_descs = 0
    for ld in layer_data_list:
        if ld.get("layer_type", NR_LAYER_DENSE) == NR_LAYER_MOE:
            total_ffn_descs += len(ld["experts"])
            if ld.get("shared_expert") is not None:
                total_ffn_descs += 1
        else:
            total_ffn_descs += 1

    pc_path = out / "model_pc_pack.bin"
    bf16_path = out / "model_base_bf16.bin" if encode_base_bf16 else None
    q4_path = out / "model_base_q4_0.bin" if encode_base_q4_0 else None

    pc_layer_descs: list[bytes] = []
    pc_ffn_descs: list[bytes] = []
    bf16_layer_descs: list[bytes] = []
    bf16_ffn_descs: list[bytes] = []
    q4_layer_descs: list[bytes] = []
    q4_ffn_descs: list[bytes] = []

    sink_summary: dict[str, int] = {"wq": 0, "wo": 0, "wdown": 0}

    pw = AlignedBinWriter(pc_path)
    bw = AlignedBinWriter(bf16_path) if bf16_path else None
    qw = AlignedBinWriter(q4_path) if q4_path else None

    try:
        # Reserve headers + descriptor tables
        pw.reserve(struct.calcsize(FMT_PC_HDR))
        off_pc_lmodes = pw.write_aligned(np.asarray(layer_modes, dtype=np.uint32).tobytes())
        off_pc_ldescs = pw.align(64)
        pw.reserve(L_count * struct.calcsize(FMT_PC_LAYER_DESC))
        off_pc_fdescs = pw.align(64)
        pw.reserve(total_ffn_descs * struct.calcsize(FMT_PC_FFN_DESC))

        if bw is not None:
            bw.reserve(struct.calcsize(FMT_BASE_HDR))
            off_b_ldescs = bw.align(64)
            bw.reserve(L_count * struct.calcsize(FMT_BASE_LAYER_DESC))
            off_b_fdescs = bw.align(64)
            bw.reserve(total_ffn_descs * struct.calcsize(FMT_BASE_FFN_DESC))

        if qw is not None:
            qw.reserve(struct.calcsize(FMT_BASE_HDR))
            off_q_ldescs = qw.align(64)
            qw.reserve(L_count * struct.calcsize(FMT_BASE_LAYER_DESC))
            off_q_fdescs = qw.align(64)
            qw.reserve(total_ffn_descs * struct.calcsize(FMT_BASE_FFN_DESC))

        ffn_cursor = 0
        for l_idx, ld in enumerate(layer_data_list):
            cs = calib_stats[l_idx] if (calib_stats is not None and l_idx < len(calib_stats)) else {}
            lmode = int(layer_modes[l_idx])
            ltype = int(ld.get("layer_type", NR_LAYER_DENSE))

            wq = np.ascontiguousarray(ld["wq"], dtype=np.float32)
            wk = np.ascontiguousarray(ld["wk"], dtype=np.float32)
            wv = np.ascontiguousarray(ld["wv"], dtype=np.float32)
            wo = np.ascontiguousarray(ld["wo"], dtype=np.float32)
            bq = np.ascontiguousarray(ld["bq"], dtype=np.float32) if (cfg.has_qkv_bias and ld.get("bq") is not None) else None
            bk = np.ascontiguousarray(ld["bk"], dtype=np.float32) if (cfg.has_qkv_bias and ld.get("bk") is not None) else None
            bv = np.ascontiguousarray(ld["bv"], dtype=np.float32) if (cfg.has_qkv_bias and ld.get("bv") is not None) else None

            # --- PC Attention ---
            wq_rot = apply_transform_rows(wq, kind=rot_kind, s1=s1_hid)
            wk_rot = apply_transform_rows(wk, kind=rot_kind, s1=s1_hid)
            wv_rot = apply_transform_rows(wv, kind=rot_kind, s1=s1_hid)
            wo_rot = apply_transform_rows(wo, kind=rot_kind, s1=s1_q)

            wq_sinks, _ = detect_sink_rows(wq, ratio_thresh=sink_ratio_thresh, max_sinks=64)
            wo_sinks, _ = detect_sink_rows(wo, ratio_thresh=sink_ratio_thresh, max_sinks=64)
            wq_sidx, wq_sbf16 = encode_sink_rows_bf16(wq, wq_sinks)
            wo_sidx, wo_sbf16 = encode_sink_rows_bf16(wo, wo_sinks)
            sink_summary["wq"] += len(wq_sidx)
            sink_summary["wo"] += len(wo_sidx)

            b_wk = encode_int8_u8rel_4row(wk_rot)
            b_wv = encode_int8_u8rel_4row(wv_rot)
            b_wq = encode_nf4_u8rel_4row(wq_rot)
            b_wo = encode_nf4_u8rel_4row(wo_rot)

            off_wk = pw.write_aligned(b_wk)
            off_bk = pw.write_aligned(bk.tobytes()) if bk is not None else 0
            off_wv = pw.write_aligned(b_wv)
            off_bv = pw.write_aligned(bv.tobytes()) if bv is not None else 0
            off_wq = pw.write_aligned(b_wq)
            off_bq = pw.write_aligned(bq.tobytes()) if bq is not None else 0
            off_wo = pw.write_aligned(b_wo)

            off_wq_sidx = pw.write_aligned(wq_sidx.tobytes()) if len(wq_sidx) > 0 else 0
            off_wq_sbf16 = pw.write_aligned(wq_sbf16) if len(wq_sbf16) > 0 else 0
            off_wo_sidx = pw.write_aligned(wo_sidx.tobytes()) if len(wo_sidx) > 0 else 0
            off_wo_sbf16 = pw.write_aligned(wo_sbf16) if len(wo_sbf16) > 0 else 0

            # P4B Mean-Folding for Attention
            mu_x1 = cs.get("mu_x1")
            mu_o = cs.get("mu_o")
            off_mu_x1 = off_bmf_q = off_bmf_k = off_bmf_v = 0
            if mu_x1 is not None:
                mx1 = np.ascontiguousarray(mu_x1, dtype=np.float32).reshape(cfg.hidden)
                if float(np.linalg.norm(mx1)) > 1e-12:
                    bmf_q = (wq.astype(np.float64) @ mx1.astype(np.float64)).astype(np.float32)
                    bmf_k = (wk.astype(np.float64) @ mx1.astype(np.float64)).astype(np.float32)
                    bmf_v = (wv.astype(np.float64) @ mx1.astype(np.float64)).astype(np.float32)
                    off_mu_x1 = pw.write_aligned(mx1.tobytes())
                    off_bmf_q = pw.write_aligned(bmf_q.tobytes())
                    off_bmf_k = pw.write_aligned(bmf_k.tobytes())
                    off_bmf_v = pw.write_aligned(bmf_v.tobytes())

            off_mu_o = off_bmf_o = 0
            if mu_o is not None:
                mo = np.ascontiguousarray(mu_o, dtype=np.float32).reshape(cfg.q_dim)
                if float(np.linalg.norm(mo)) > 1e-12:
                    bmf_o = (wo.astype(np.float64) @ mo.astype(np.float64)).astype(np.float32)
                    off_mu_o = pw.write_aligned(mo.tobytes())
                    off_bmf_o = pw.write_aligned(bmf_o.tobytes())

            attn_bytes = (
                max(0, len(b_wk) - DEFAULT_SENTINEL_BYTES)
                + max(0, len(b_wv) - DEFAULT_SENTINEL_BYTES)
                + max(0, len(b_wq) - DEFAULT_SENTINEL_BYTES)
                + max(0, len(b_wo) - DEFAULT_SENTINEL_BYTES)
                + len(wq_sbf16)
                + len(wo_sbf16)
            )

            # Router (MoE only)
            router_bf16_bytes = b""
            off_pc_router = 0
            if ltype == NR_LAYER_MOE:
                rw = np.ascontiguousarray(ld["router_w"], dtype=np.float32)
                router_bf16_bytes = round_to_bf16_u16(rw).tobytes()
                off_pc_router = pw.write_aligned(router_bf16_bytes)

            # --- PC FFN descriptors ---
            ffn_start = ffn_cursor
            want_nf3 = bool(encode_nf3_gu or (lmode == NR_LMODE_NF3_GU_A0))
            mu_h1 = cs.get("mu_h1")
            X_h1 = cs.get("X_h1")

            if ltype == NR_LAYER_MOE:
                experts = ld["experts"]
                n_ffn_exp = len(experts)
                for ex in experts:
                    fd = _encode_single_pc_ffn(
                        pw, ex["w_gate"], ex["w_up"], ex["w_down"],
                        rot_kind, wd_rot_kind, s1_hid, mu_h1, X_h1,
                        encode_fused=encode_fused,
                        encode_unfused_m1=encode_unfused_m1,
                        encode_nf3_gu=want_nf3,
                        encode_p7=encode_p7,
                        zero_mu_h1=zero_mu_h1,
                        sink_ratio_thresh=sink_ratio_thresh,
                    )
                    sink_summary["wdown"] += fd["n_wdown_sinks"]
                    pc_ffn_descs.append(_pack_pc_ffn_desc_bytes(fd))
                    ffn_cursor += 1

                shared_idx = NR_NO_FFN_DESC
                if ld.get("shared_expert") is not None:
                    sh = ld["shared_expert"]
                    fd = _encode_single_pc_ffn(
                        pw, sh["w_gate"], sh["w_up"], sh["w_down"],
                        rot_kind, wd_rot_kind, s1_hid, mu_h1, X_h1,
                        encode_fused=encode_fused,
                        encode_unfused_m1=encode_unfused_m1,
                        encode_nf3_gu=want_nf3,
                        encode_p7=encode_p7,
                        zero_mu_h1=zero_mu_h1,
                        sink_ratio_thresh=sink_ratio_thresh,
                    )
                    sink_summary["wdown"] += fd["n_wdown_sinks"]
                    pc_ffn_descs.append(_pack_pc_ffn_desc_bytes(fd))
                    shared_idx = ffn_cursor
                    ffn_cursor += 1
            else:
                n_ffn_exp = 1
                shared_idx = NR_NO_FFN_DESC
                fd = _encode_single_pc_ffn(
                    pw, ld["w_gate"], ld["w_up"], ld["w_down"],
                    rot_kind, wd_rot_kind, s1_hid, mu_h1, X_h1,
                    encode_fused=encode_fused,
                    encode_unfused_m1=encode_unfused_m1,
                    encode_nf3_gu=want_nf3,
                    encode_p7=encode_p7,
                    zero_mu_h1=zero_mu_h1,
                    sink_ratio_thresh=sink_ratio_thresh,
                )
                sink_summary["wdown"] += fd["n_wdown_sinks"]
                pc_ffn_descs.append(_pack_pc_ffn_desc_bytes(fd))
                ffn_cursor += 1

            pc_layer_descs.append(
                struct.pack(
                    FMT_PC_LAYER_DESC,
                    off_wk, off_bk, off_wv, off_bv, off_wq, off_bq, off_wo,
                    off_wq_sidx, off_wq_sbf16, off_wo_sidx, off_wo_sbf16,
                    off_mu_x1, off_mu_o, off_bmf_q, off_bmf_k, off_bmf_v, off_bmf_o,
                    off_pc_router, attn_bytes, len(router_bf16_bytes),
                    ltype, ffn_start, n_ffn_exp, shared_idx,
                    len(wq_sidx), len(wo_sidx), lmode, 0,
                )
            )

            # --- Baseline Packs (BF16 & Q4_0) ---
            for w_base, enc_fn, l_descs, f_descs in (
                (bw, _encode_base_bf16, bf16_layer_descs, bf16_ffn_descs),
                (qw, _encode_base_q4_0, q4_layer_descs, q4_ffn_descs),
            ):
                if w_base is None:
                    continue
                sb_q = enc_fn(wq)
                sb_k = enc_fn(wk)
                sb_v = enc_fn(wv)
                sb_o = enc_fn(wo)
                o_q = w_base.write_aligned(sb_q)
                o_bq = w_base.write_aligned(bq.tobytes()) if bq is not None else 0
                o_k = w_base.write_aligned(sb_k)
                o_bk = w_base.write_aligned(bk.tobytes()) if bk is not None else 0
                o_v = w_base.write_aligned(sb_v)
                o_bv = w_base.write_aligned(bv.tobytes()) if bv is not None else 0
                o_o = w_base.write_aligned(sb_o)
                o_rt = w_base.write_aligned(router_bf16_bytes) if router_bf16_bytes else 0
                b_attn = (
                    max(0, len(sb_q) - DEFAULT_SENTINEL_BYTES)
                    + max(0, len(sb_k) - DEFAULT_SENTINEL_BYTES)
                    + max(0, len(sb_v) - DEFAULT_SENTINEL_BYTES)
                    + max(0, len(sb_o) - DEFAULT_SENTINEL_BYTES)
                )
                l_descs.append(
                    struct.pack(
                        FMT_BASE_LAYER_DESC,
                        o_q, o_bq, o_k, o_bk, o_v, o_bv, o_o, o_rt,
                        b_attn, len(router_bf16_bytes),
                        ltype, ffn_start, n_ffn_exp, shared_idx,
                    )
                )
                ffn_list = (
                    list(ld["experts"]) + ([ld["shared_expert"]] if ld.get("shared_expert") is not None else [])
                    if ltype == NR_LAYER_MOE
                    else [{"w_gate": ld["w_gate"], "w_up": ld["w_up"], "w_down": ld["w_down"]}]
                )
                for ex in ffn_list:
                    sg = enc_fn(np.ascontiguousarray(ex["w_gate"], dtype=np.float32))
                    su = enc_fn(np.ascontiguousarray(ex["w_up"], dtype=np.float32))
                    sd = enc_fn(np.ascontiguousarray(ex["w_down"], dtype=np.float32))
                    og = w_base.write_aligned(sg)
                    ou = w_base.write_aligned(su)
                    od = w_base.write_aligned(sd)
                    fb = (
                        max(0, len(sg) - DEFAULT_SENTINEL_BYTES)
                        + max(0, len(su) - DEFAULT_SENTINEL_BYTES)
                        + max(0, len(sd) - DEFAULT_SENTINEL_BYTES)
                    )
                    f_descs.append(struct.pack(FMT_BASE_FFN_DESC, og, ou, od, fb, int(ex["w_gate"].shape[0]), 0))

        # Patch PC header & descriptors
        pw.align(64)
        pc_total = pw.tell()
        pw.patch_at(off_pc_ldescs, b"".join(pc_layer_descs))
        pw.patch_at(off_pc_fdescs, b"".join(pc_ffn_descs))
        pw.patch_at(
            0,
            struct.pack(
                FMT_PC_HDR,
                NR_MAGIC_PC,
                NR_FORMAT_VERSION,
                L_count,
                total_ffn_descs,
                cfg.rot_mode,
                int(bool(cfg.rot_wdown)),
                0,
                0,
                off_pc_lmodes,
                off_pc_ldescs,
                off_pc_fdescs,
                pc_total,
            ),
        )

        bf16_total = 0
        if bw is not None:
            bw.align(64)
            bf16_total = bw.tell()
            bw.patch_at(off_b_ldescs, b"".join(bf16_layer_descs))
            bw.patch_at(off_b_fdescs, b"".join(bf16_ffn_descs))
            bw.patch_at(
                0,
                struct.pack(
                    FMT_BASE_HDR,
                    NR_MAGIC_BASE, NR_FORMAT_VERSION, L_count, total_ffn_descs,
                    NR_DTYPE_BF16, 0, off_b_ldescs, off_b_fdescs, bf16_total,
                ),
            )

        q4_total = 0
        if qw is not None:
            qw.align(64)
            q4_total = qw.tell()
            qw.patch_at(off_q_ldescs, b"".join(q4_layer_descs))
            qw.patch_at(off_q_fdescs, b"".join(q4_ffn_descs))
            qw.patch_at(
                0,
                struct.pack(
                    FMT_BASE_HDR,
                    NR_MAGIC_BASE, NR_FORMAT_VERSION, L_count, total_ffn_descs,
                    NR_DTYPE_Q4_0, 0, off_q_ldescs, off_q_fdescs, q4_total,
                ),
            )
    finally:
        pw.close()
        if bw is not None:
            bw.close()
        if qw is not None:
            qw.close()

    return {
        "pc_pack_path": str(pc_path),
        "pc_pack_bytes": pc_total,
        "base_bf16_path": str(bf16_path) if bf16_path else None,
        "base_bf16_bytes": bf16_total,
        "base_q4_0_path": str(q4_path) if q4_path else None,
        "base_q4_0_bytes": q4_total,
        "n_ffn_descs": total_ffn_descs,
        "sink_summary": sink_summary,
    }
