"""
1-Command Zero-Manual-Tuning HuggingFace Transformer LLM Compiler (`compile`, `eval`, `bench`, `generate`).

Works out-of-the-box on ANY standard HuggingFace Dense or MoE Transformer
(Qwen2.5, Qwen3-MoE, Llama-3, Mistral, DeepSeek-MoE, Mixtral, etc.) with ZERO hardcoded
model IDs, layer IDs, or sink row indices:
  - Auto-detects config.json & model state: tie_word_embeddings, has_qkv_bias,
    has_qk_norm, q_dim != hidden, head_dim, vocab / vocab_pad, bos_token_id fallback,
    rope_theta, rope_scaling_factor, Dense vs MoE (+ optional shared expert).
  - Runs built-in disjoint calibration corpus (GPU-accelerated automatically when CUDA
    is available!) to collect P4B Mean-Folding & dynamic-skip calibration stats.
  - Pure data-driven sink detection (> 2.5x median), global hh1_wd1 orthogonal WHT,
    A-4a fused_nta single-pass W_gate+W_up (0 B duplicate storage across decode & prefill!),
    2-stage 1-bit + BF16 sparse LM-head, and optional `--mixed-precision auto`
    (A-5b 2-fold CV positive-clamped MCKP per-layer NF4 vs NF3_GU_A0 allocator).
  - Emits standalone pack directory + `compile_manifest.json` executable directly by
    `nr_llm_runner.exe` (with zero Python overhead at inference time!).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..core.primitives import (
    apply_transform_rows,
    bf16_to_f32,
    quantize_nf3_sym_blk128,
    quantize_nf4_blk128,
    NF4_I8,
    NF3_SYM_F32,
    make_global_sign_masks,
)
from ..frontend.classifier import LayerPrecisionCandidate, allocate_mixed_precision_mckp
from ..runtime.model_packer import (
    NR_LAYER_DENSE,
    NR_LAYER_MOE,
    NR_LMODE_A0_FUSED,
    NR_LMODE_NF3_GU_A0,
    NR_ROT_BLK128,
    NR_ROT_HH1_WD1,
    NrModelConfig,
    encode_nr_layers_to_packs,
    write_nr_common_bin,
    write_nr_lmhead_pack,
)
from ..runtime.py_bridge import build_runtime, get_runtime_paths
from .calib_corpus import get_calibration_token_batches


# ==============================================================================
# Auto-Detection Helpers (ZERO Hardcoded Model Names!)
# ==============================================================================
def _get_rope_theta(hf_cfg: Any) -> float:
    rt = getattr(hf_cfg, "rope_theta", None)
    if rt is not None:
        return float(rt)
    rp = getattr(hf_cfg, "rope_parameters", None)
    if isinstance(rp, dict) and "rope_theta" in rp:
        return float(rp["rope_theta"])
    return 10000.0


def _get_rope_scaling_factor(hf_cfg: Any) -> float:
    rs = getattr(hf_cfg, "rope_scaling", None)
    if isinstance(rs, dict) and rs.get("type") in ("linear", None) and "factor" in rs:
        return float(rs["factor"])
    return 1.0


def _get_bos_token_id(hf_cfg: Any, tokenizer: Any) -> int:
    for cand in (
        getattr(hf_cfg, "bos_token_id", None),
        getattr(tokenizer, "bos_token_id", None),
        getattr(hf_cfg, "eos_token_id", None),
        getattr(tokenizer, "eos_token_id", None),
    ):
        if isinstance(cand, list) and cand:
            cand = cand[0]
        if cand is not None:
            return int(cand)
    return 0


def _to_np_f32(t: Any) -> np.ndarray:
    return np.ascontiguousarray(t.detach().to(device="cpu", dtype=__import__("torch").float32).numpy())


def _extract_moe_block(mlp: Any) -> dict[str, Any] | None:
    """Detect MoE MLP block across standard HF architectures (Qwen3MoE/Qwen2MoE/Mixtral/DeepSeek)."""
    experts = getattr(mlp, "experts", None)
    gate = getattr(mlp, "gate", None)
    if experts is None or gate is None or not hasattr(gate, "weight"):
        return None
    if len(experts) == 0:
        return None

    exp_list: list[dict[str, np.ndarray]] = []
    for ex in experts:
        wg = getattr(ex, "gate_proj", None) or getattr(ex, "w1", None)
        wu = getattr(ex, "up_proj", None) or getattr(ex, "w3", None)
        wd = getattr(ex, "down_proj", None) or getattr(ex, "w2", None)
        if wg is None or wu is None or wd is None:
            return None
        exp_list.append({
            "w_gate": _to_np_f32(wg.weight),
            "w_up": _to_np_f32(wu.weight),
            "w_down": _to_np_f32(wd.weight),
        })

    shared = None
    sh_mod = getattr(mlp, "shared_expert", None) or getattr(mlp, "shared_experts", None)
    if sh_mod is not None and hasattr(sh_mod, "gate_proj"):
        shared = {
            "w_gate": _to_np_f32(sh_mod.gate_proj.weight),
            "w_up": _to_np_f32(sh_mod.up_proj.weight),
            "w_down": _to_np_f32(sh_mod.down_proj.weight),
        }

    return {
        "router_w": _to_np_f32(gate.weight),
        "experts": exp_list,
        "shared_expert": shared,
    }


def _fake_quant_nf4_rot(W: np.ndarray, rot_kind: str, s1: np.ndarray | None) -> np.ndarray:
    W_rot = apply_transform_rows(W, kind=rot_kind, s1=s1)
    idx, sc_u16 = quantize_nf4_blk128(W_rot)
    sc = bf16_to_f32(sc_u16).astype(np.float32)
    q_rot = (NF4_I8[idx].astype(np.float32) * sc[:, :, None]).reshape(W.shape)
    return apply_transform_rows(q_rot, kind=rot_kind, inverse=True, s1=s1)


def _fake_quant_nf3_rot(W: np.ndarray, rot_kind: str, s1: np.ndarray | None) -> np.ndarray:
    M, N = W.shape
    nb = N // 128
    W_rot = apply_transform_rows(W, kind=rot_kind, s1=s1)
    idx_f, sc_f = quantize_nf3_sym_blk128(W_rot.reshape(M * nb, 128), n_iter=3)
    sc = bf16_to_f32(sc_f).astype(np.float32)
    q_rot = (NF3_SYM_F32[idx_f] * sc[:, None]).reshape(M, N)
    return apply_transform_rows(q_rot, kind=rot_kind, inverse=True, s1=s1)


# ==============================================================================
# Calibration Forward & Optional 2-Fold CV MCKP Mixed-Precision Selector
# ==============================================================================
def _collect_calibration_stats(
    model: Any,
    layers: Any,
    token_seqs: list[list[int]],
    device: str,
    max_samples_per_layer: int = 256,
) -> list[dict[str, Any]]:
    import torch

    n_layers = len(layers)
    acc_x1: list[list[np.ndarray]] = [[] for _ in range(n_layers)]
    acc_o: list[list[np.ndarray]] = [[] for _ in range(n_layers)]
    acc_h1: list[list[np.ndarray]] = [[] for _ in range(n_layers)]
    hooks = []

    def _make_hook(store: list[list[np.ndarray]], idx: int):
        def _hook(_mod: Any, inp: tuple[Any, ...]) -> None:
            if not inp:
                return
            x = inp[0].detach().float().reshape(-1, inp[0].shape[-1]).cpu().numpy()
            store[idx].append(x)
        return _hook

    for l_idx, layer in enumerate(layers):
        attn = layer.self_attn
        mlp = layer.mlp
        hooks.append(attn.q_proj.register_forward_pre_hook(_make_hook(acc_x1, l_idx)))
        hooks.append(attn.o_proj.register_forward_pre_hook(_make_hook(acc_o, l_idx)))
        hooks.append(mlp.register_forward_pre_hook(_make_hook(acc_h1, l_idx)))

    try:
        with torch.no_grad():
            for seq in token_seqs:
                t_in = torch.tensor([seq], dtype=torch.long, device=device)
                model(input_ids=t_in, use_cache=False)
    finally:
        for h in hooks:
            h.remove()

    stats: list[dict[str, Any]] = []
    for l_idx in range(n_layers):
        X_x1 = np.concatenate(acc_x1[l_idx], axis=0) if acc_x1[l_idx] else None
        X_o = np.concatenate(acc_o[l_idx], axis=0) if acc_o[l_idx] else None
        X_h1 = np.concatenate(acc_h1[l_idx], axis=0) if acc_h1[l_idx] else None

        if X_h1 is not None and X_h1.shape[0] > max_samples_per_layer:
            step = max(1, X_h1.shape[0] // max_samples_per_layer)
            X_h1_sub = X_h1[::step][:max_samples_per_layer]
        else:
            X_h1_sub = X_h1

        stats.append({
            "mu_x1": np.mean(X_x1, axis=0).astype(np.float32) if X_x1 is not None else None,
            "mu_o": np.mean(X_o, axis=0).astype(np.float32) if X_o is not None else None,
            "mu_h1": np.mean(X_h1, axis=0).astype(np.float32) if X_h1 is not None else None,
            "X_h1": X_h1_sub.astype(np.float32) if X_h1_sub is not None else None,
        })
    return stats


def _run_2fold_cv_mckp_selection(
    model: Any,
    layers: Any,
    folds: list[list[list[int]]],
    cfg: NrModelConfig,
    device: str,
    kl_budget: float,
) -> tuple[list[int], dict[str, Any]]:
    """
    Zero-leakage A-5b 2-fold CV Positive-Clamped MCKP mixed-precision allocator:
    Evaluates per-layer OOF delta-KL between A0_FUSED (NF4) and NF3_GU_A0 (NF3 W_gate+W_up)
    on 2 disjoint folds of BUILTIN_CALIB_TEXTS, then solves Pareto-exact MCKP.
    """
    import torch
    import torch.nn.functional as F

    rot_kind = "hh1_wd1" if cfg.rot_mode == NR_ROT_HH1_WD1 else "blk128"
    s1_hid = make_global_sign_masks(cfg.hidden, tag=0)[0] if cfg.rot_mode == NR_ROT_HH1_WD1 else None

    # Reference logits per fold (keep last 32 positions per sequence for low RAM)
    ref_logp_folds: list[list[torch.Tensor]] = []
    with torch.no_grad():
        for fold_seqs in folds:
            f_list = []
            for seq in fold_seqs:
                t_in = torch.tensor([seq], dtype=torch.long, device=device)
                logits = model(input_ids=t_in, use_cache=False).logits[0, -32:, :].float()
                f_list.append(F.log_softmax(logits, dim=-1).cpu())
            ref_logp_folds.append(f_list)

    def _eval_fold_kl(fold_idx: int) -> float:
        total_kl = 0.0
        n_tok = 0
        with torch.no_grad():
            for s_i, seq in enumerate(folds[fold_idx]):
                t_in = torch.tensor([seq], dtype=torch.long, device=device)
                logits = model(input_ids=t_in, use_cache=False).logits[0, -32:, :].float()
                lp_q = F.log_softmax(logits, dim=-1).cpu()
                lp_ref = ref_logp_folds[fold_idx][s_i]
                p_ref = lp_ref.exp()
                kl = float(torch.sum(p_ref * (lp_ref - lp_q)).item())
                total_kl += kl
                n_tok += lp_ref.shape[0]
        return total_kl / float(max(1, n_tok))

    layer_cands: list[list[LayerPrecisionCandidate]] = []
    for l_idx, layer in enumerate(layers):
        mlp = layer.mlp
        # Skip MoE layers for NF3_GU_A0 in fast single-pass MCKP unless dense gate_proj/up_proj present
        if not (hasattr(mlp, "gate_proj") and hasattr(mlp, "up_proj")):
            layer_cands.append([
                LayerPrecisionCandidate(tier="A0_FUSED", dram_saving_mb=0.0, delta_kl_folds=(0.0, 0.0))
            ])
            continue

        orig_wg = mlp.gate_proj.weight.data.clone()
        orig_wu = mlp.up_proj.weight.data.clone()
        wg_np = _to_np_f32(orig_wg)
        wu_np = _to_np_f32(orig_wu)
        n_elems = wg_np.size + wu_np.size
        # NF4 (4.0625 b/w) -> NF3 (3.0625 b/w) saves ~1.0 bit/weight on gate+up
        saving_mb = (n_elems / 8.0) / (1024.0 * 1024.0)

        # Evaluate NF4 baseline KL on both folds
        wg_nf4 = _fake_quant_nf4_rot(wg_np, rot_kind, s1_hid)
        wu_nf4 = _fake_quant_nf4_rot(wu_np, rot_kind, s1_hid)
        mlp.gate_proj.weight.data.copy_(torch.from_numpy(wg_nf4).to(device=orig_wg.device, dtype=orig_wg.dtype))
        mlp.up_proj.weight.data.copy_(torch.from_numpy(wu_nf4).to(device=orig_wu.device, dtype=orig_wu.dtype))
        kl_nf4_f0 = _eval_fold_kl(0)
        kl_nf4_f1 = _eval_fold_kl(1)

        # Evaluate NF3_GU_A0 KL on both folds
        wg_nf3 = _fake_quant_nf3_rot(wg_np, rot_kind, s1_hid)
        wu_nf3 = _fake_quant_nf3_rot(wu_np, rot_kind, s1_hid)
        mlp.gate_proj.weight.data.copy_(torch.from_numpy(wg_nf3).to(device=orig_wg.device, dtype=orig_wg.dtype))
        mlp.up_proj.weight.data.copy_(torch.from_numpy(wu_nf3).to(device=orig_wu.device, dtype=orig_wu.dtype))
        kl_nf3_f0 = _eval_fold_kl(0)
        kl_nf3_f1 = _eval_fold_kl(1)

        # Restore exact weights
        mlp.gate_proj.weight.data.copy_(orig_wg)
        mlp.up_proj.weight.data.copy_(orig_wu)

        d0 = kl_nf3_f0 - kl_nf4_f0
        d1 = kl_nf3_f1 - kl_nf4_f1
        layer_cands.append([
            LayerPrecisionCandidate(tier="A0_FUSED", dram_saving_mb=0.0, delta_kl_folds=(0.0, 0.0)),
            LayerPrecisionCandidate(tier="NF3_GU_A0", dram_saving_mb=saving_mb, delta_kl_folds=(d0, d1)),
        ])

    mckp_res = allocate_mixed_precision_mckp(layer_cands, kl_budget=kl_budget, use_2fold_cv=True)
    modes = [
        NR_LMODE_NF3_GU_A0 if t == "NF3_GU_A0" else NR_LMODE_A0_FUSED
        for t in mckp_res["selected_tiers"]
    ]
    return modes, mckp_res


# ==============================================================================
# Subcommand 1: `compile`
# ==============================================================================
def cmd_compile(args: argparse.Namespace) -> int:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Ensure C11/AVX2 CLI runner is built
    rt_info = build_runtime(force=False, build_cli=True)

    use_cuda = (args.device == "cuda") or (args.device == "auto" and torch.cuda.is_available())
    cal_device = "cuda" if use_cuda else "cpu"
    load_dtype = torch.bfloat16 if use_cuda else torch.float32

    print(f"[compile_hf_llm] Loading {args.model} (calib_device={cal_device}, dtype={load_dtype})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=load_dtype,
        device_map=cal_device,
        trust_remote_code=args.trust_remote_code,
    )
    model.eval()
    hf_cfg = model.config

    core = model.model if hasattr(model, "model") else model.transformer
    layers = core.layers
    n_layers = len(layers)
    hidden = int(hf_cfg.hidden_size)
    n_heads = int(hf_cfg.num_attention_heads)
    n_kvh = int(getattr(hf_cfg, "num_key_value_heads", n_heads))
    head_dim = int(getattr(hf_cfg, "head_dim", hidden // n_heads))
    q_dim = int(layers[0].self_attn.q_proj.weight.shape[0])
    vocab = int(core.embed_tokens.weight.shape[0])
    bos_id = _get_bos_token_id(hf_cfg, tokenizer)

    has_qkv_bias = int(layers[0].self_attn.q_proj.bias is not None)
    has_qk_norm = int(hasattr(layers[0].self_attn, "q_norm") and layers[0].self_attn.q_norm is not None)

    # Check tied embeddings
    embed_w = _to_np_f32(core.embed_tokens.weight)
    lmh_mod = getattr(model, "lm_head", None)
    if lmh_mod is not None and lmh_mod.weight.data_ptr() != core.embed_tokens.weight.data_ptr():
        lmh_w = _to_np_f32(lmh_mod.weight)
        tie_emb = int(bool(getattr(hf_cfg, "tie_word_embeddings", False) and np.allclose(embed_w[:16], lmh_w[:16], atol=1e-6)))
    else:
        lmh_w = embed_w
        tie_emb = 1

    # Detect Dense vs MoE automatically
    moe0 = _extract_moe_block(layers[0].mlp)
    if moe0 is not None:
        n_experts = len(moe0["experts"])
        n_experts_per_tok = int(getattr(hf_cfg, "num_experts_per_tok", 2))
        moe_inter = int(moe0["experts"][0]["w_gate"].shape[0])
        moe_norm_topk = int(bool(getattr(hf_cfg, "norm_topk_prob", True)))
        has_shared = int(moe0["shared_expert"] is not None)
        shared_inter = int(moe0["shared_expert"]["w_gate"].shape[0]) if moe0["shared_expert"] is not None else 0
        dense_inter = int(getattr(hf_cfg, "intermediate_size", 0))
    else:
        n_experts = 0
        n_experts_per_tok = 0
        moe_inter = 0
        moe_norm_topk = 0
        has_shared = 0
        shared_inter = 0
        dense_inter = int(layers[0].mlp.gate_proj.weight.shape[0])

    rot_mode_id = NR_ROT_HH1_WD1 if args.rot_mode == "hh1_wd1" else NR_ROT_BLK128
    rot_wdown = 1 if (rot_mode_id == NR_ROT_HH1_WD1 and not args.no_rot_wdown) else 0

    cfg = NrModelConfig(
        n_layers=n_layers,
        hidden=hidden,
        inter=dense_inter,
        n_heads=n_heads,
        n_kvh=n_kvh,
        head_dim=head_dim,
        vocab=vocab,
        q_dim=q_dim,
        bos_token_id=bos_id,
        tie_word_embeddings=tie_emb,
        has_qkv_bias=has_qkv_bias,
        has_qk_norm=has_qk_norm,
        rot_mode=rot_mode_id,
        rot_wdown=rot_wdown,
        n_experts=n_experts,
        n_experts_per_tok=n_experts_per_tok,
        moe_inter=moe_inter,
        moe_norm_topk_prob=moe_norm_topk,
        has_shared_expert=has_shared,
        shared_inter=shared_inter,
        rms_norm_eps=float(getattr(hf_cfg, "rms_norm_eps", 1e-6)),
        rope_theta=_get_rope_theta(hf_cfg),
        rope_scaling_factor=_get_rope_scaling_factor(hf_cfg),
    )

    # 1. Built-in Disjoint Calibration Forward
    calib_stats = None
    mckp_report: dict[str, Any] = {"enabled": False}
    layer_modes = [NR_LMODE_A0_FUSED] * n_layers

    if not args.no_calibration:
        print(f"[compile_hf_llm] Running built-in disjoint calibration (max_tokens={args.calib_tokens})...", flush=True)
        all_seqs, folds = get_calibration_token_batches(
            tokenizer, max_tokens_per_text=args.calib_tokens, bos_token_id=bos_id, n_folds=2
        )
        calib_stats = _collect_calibration_stats(model, layers, all_seqs, cal_device)

        if args.mixed_precision == "auto" and args.kl_budget > 0.0 and n_experts == 0:
            print(f"[compile_hf_llm] Running 2-fold CV MCKP mixed-precision allocator (kl_budget={args.kl_budget})...", flush=True)
            layer_modes, mckp_report = _run_2fold_cv_mckp_selection(
                model, layers, folds, cfg, cal_device, kl_budget=args.kl_budget
            )
            mckp_report["enabled"] = True

    # 2. Extract Norms & Write model_common.bin
    final_norm = _to_np_f32(core.norm.weight)
    in_norms = np.stack([_to_np_f32(l.input_layernorm.weight) for l in layers], axis=0)
    post_norms = np.stack([_to_np_f32(l.post_attention_layernorm.weight) for l in layers], axis=0)
    q_norms = np.stack([_to_np_f32(l.self_attn.q_norm.weight) for l in layers], axis=0) if has_qk_norm else None
    k_norms = np.stack([_to_np_f32(l.self_attn.k_norm.weight) for l in layers], axis=0) if has_qk_norm else None

    print("[compile_hf_llm] Writing model_common.bin + lm_head_1bit_skip.bin...", flush=True)
    write_nr_common_bin(
        out_dir, cfg, embed_w, None if tie_emb else lmh_w,
        final_norm, in_norms, post_norms, q_norms, k_norms,
    )
    write_nr_lmhead_pack(out_dir / "lm_head_1bit_skip.bin", lmh_w, "1bit_skip", final_norm_f32=final_norm)
    if args.encode_extra_lmheads:
        write_nr_lmhead_pack(out_dir / "lm_head_int8.bin", lmh_w, "int8")
        write_nr_lmhead_pack(out_dir / "lm_head_nf4.bin", lmh_w, "nf4")
        write_nr_lmhead_pack(out_dir / "lm_head_q4_0.bin", lmh_w, "q4_0")

    # 3. Extract Layer Weights & Free HF Model ASAP
    layer_data: list[dict[str, Any]] = []
    for l_idx, layer in enumerate(layers):
        attn = layer.self_attn
        entry: dict[str, Any] = {
            "wq": _to_np_f32(attn.q_proj.weight),
            "wk": _to_np_f32(attn.k_proj.weight),
            "wv": _to_np_f32(attn.v_proj.weight),
            "wo": _to_np_f32(attn.o_proj.weight),
        }
        if has_qkv_bias:
            entry["bq"] = _to_np_f32(attn.q_proj.bias)
            entry["bk"] = _to_np_f32(attn.k_proj.bias)
            entry["bv"] = _to_np_f32(attn.v_proj.bias)
        moe_blk = _extract_moe_block(layer.mlp)
        if moe_blk is not None:
            entry["layer_type"] = NR_LAYER_MOE
            entry.update(moe_blk)
        else:
            entry["layer_type"] = NR_LAYER_DENSE
            entry["w_gate"] = _to_np_f32(layer.mlp.gate_proj.weight)
            entry["w_up"] = _to_np_f32(layer.mlp.up_proj.weight)
            entry["w_down"] = _to_np_f32(layer.mlp.down_proj.weight)
        layer_data.append(entry)

    del model, core, layers
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()

    # Save tokenizer alongside pack so `eval` / `generate` work offline
    tokenizer.save_pretrained(str(out_dir / "tokenizer"))

    # 4. Encode Non-Restoring Binary Packs
    print(f"[compile_hf_llm] Encoding {n_layers} layers (rot={args.rot_mode}, fused_nta=True)...", flush=True)
    pack_info = encode_nr_layers_to_packs(
        out_dir,
        cfg,
        layer_data,
        calib_stats=calib_stats,
        layer_modes=layer_modes,
        encode_fused=True,
        encode_unfused_m1=bool(args.encode_unfused_m1),
        encode_nf3_gu=bool(args.encode_nf3_gu),
        encode_p7=bool(args.encode_p7),
        encode_base_bf16=bool(args.encode_base_bf16),
        encode_base_q4_0=bool(args.encode_base_q4_0),
    )

    elapsed_s = time.perf_counter() - t_start
    manifest = {
        "model_id": args.model,
        "out_dir": str(out_dir.resolve()),
        "cli_runner": rt_info["cli_path"],
        "compile_seconds": round(elapsed_s, 2),
        "config": {
            "n_layers": cfg.n_layers,
            "hidden": cfg.hidden,
            "inter": cfg.inter,
            "n_heads": cfg.n_heads,
            "n_kvh": cfg.n_kvh,
            "head_dim": cfg.head_dim,
            "q_dim": cfg.q_dim,
            "vocab": cfg.vocab,
            "vocab_pad": cfg.vocab_pad,
            "bos_token_id": cfg.bos_token_id,
            "tie_word_embeddings": bool(cfg.tie_word_embeddings),
            "has_qkv_bias": bool(cfg.has_qkv_bias),
            "has_qk_norm": bool(cfg.has_qk_norm),
            "rot_mode": args.rot_mode,
            "rot_wdown": bool(cfg.rot_wdown),
            "n_experts": cfg.n_experts,
            "n_experts_per_tok": cfg.n_experts_per_tok,
            "moe_inter": cfg.moe_inter,
            "has_shared_expert": bool(cfg.has_shared_expert),
        },
        "layer_modes": layer_modes,
        "mckp": mckp_report,
        "pack_info": pack_info,
    }
    manifest_path = out_dir / "compile_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[compile_hf_llm] Done in {elapsed_s:.2f}s -> {manifest_path}", flush=True)
    return 0


# ==============================================================================
# Subcommands 2, 3, 4: `eval`, `bench`, `generate` (Thin Wrappers on nr_llm_runner)
# ==============================================================================
def _ensure_cli() -> Path:
    paths = get_runtime_paths()
    if not paths["cli_path"].exists():
        build_runtime(force=False, build_cli=True)
    return paths["cli_path"]


def _load_tok_from_pack(pack_dir: Path) -> Any:
    from transformers import AutoTokenizer

    tok_dir = pack_dir / "tokenizer"
    if tok_dir.exists():
        return AutoTokenizer.from_pretrained(str(tok_dir))
    man = json.loads((pack_dir / "compile_manifest.json").read_text(encoding="utf-8"))
    return AutoTokenizer.from_pretrained(man["model_id"])


def _resolve_lmh_arg(lmhead: str, skip_k: int) -> str:
    if lmhead in ("1bit_skip", "skip"):
        return f"skip{int(skip_k)}"
    return lmhead


def cmd_eval(args: argparse.Namespace) -> int:
    cli = _ensure_cli()
    pack_dir = Path(args.pack_dir)
    if args.tokens:
        tok_ids = [int(x) for x in args.tokens.split(",") if x.strip()]
    else:
        tok = _load_tok_from_pack(pack_dir)
        text = args.text or "The laws of thermodynamics govern energy conversion in physical systems."
        tok_ids = [int(t) for t in tok.encode(text, add_special_tokens=True)]

    tok_file = pack_dir / "_tmp_eval_tokens.bin"
    np.asarray(tok_ids, dtype=np.uint32).tofile(tok_file)
    lmh_arg = _resolve_lmh_arg(args.lmhead, args.skip_k)
    cmd = [
        str(cli), "eval_seq", str(pack_dir), args.mode, lmh_arg,
        str(args.threads), str(tok_file), str(len(tok_ids)), "none", "none",
    ]
    if args.no_hugepages:
        cmd.append("--no-hugepages")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    tok_file.unlink(missing_ok=True)
    if proc.returncode != 0:
        print(proc.stderr)
        return proc.returncode
    print(proc.stdout.strip())
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    cli = _ensure_cli()
    pack_dir = Path(args.pack_dir)
    man_path = pack_dir / "compile_manifest.json"
    bos_id = 0
    if man_path.exists():
        bos_id = int(json.loads(man_path.read_text(encoding="utf-8")).get("config", {}).get("bos_token_id", 0))

    tok_file = pack_dir / "_tmp_bench_tokens.bin"
    if args.prefill:
        toks = np.full(args.n_tokens, bos_id, dtype=np.uint32)
        toks.tofile(tok_file)
        cmd = [
            str(cli), "bench_prefill", str(pack_dir), args.mode,
            str(args.threads), str(tok_file), str(args.n_tokens),
            str(args.warmup), str(args.runs), "none",
        ]
    else:
        n_prompt = max(2, int(args.n_prompt))
        toks = np.full(n_prompt, bos_id, dtype=np.uint32)
        toks.tofile(tok_file)
        lmh_arg = _resolve_lmh_arg(args.lmhead, args.skip_k)
        cmd = [
            str(cli), "bench_decode", str(pack_dir), args.mode, lmh_arg,
            str(args.threads), str(tok_file), str(n_prompt), str(args.n_tokens),
            str(args.warmup), str(args.runs),
        ]
        if args.stage_breakdown:
            cmd.append("--stage-breakdown")
    if args.no_hugepages:
        cmd.append("--no-hugepages")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    tok_file.unlink(missing_ok=True)
    if proc.returncode != 0:
        print(proc.stderr)
        return proc.returncode
    print(proc.stdout.strip())
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    cli = _ensure_cli()
    pack_dir = Path(args.pack_dir)
    tok = _load_tok_from_pack(pack_dir)
    prompt_ids = [int(t) for t in tok.encode(args.prompt, add_special_tokens=True)]
    in_file = pack_dir / "_tmp_gen_prompt.bin"
    out_file = pack_dir / "_tmp_gen_out.bin"
    np.asarray(prompt_ids, dtype=np.uint32).tofile(in_file)
    lmh_arg = _resolve_lmh_arg(args.lmhead, args.skip_k)
    cmd = [
        str(cli), "generate", str(pack_dir), args.mode, lmh_arg,
        str(args.threads), str(in_file), str(len(prompt_ids)), str(args.max_new), str(out_file),
    ]
    if args.no_hugepages:
        cmd.append("--no-hugepages")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    in_file.unlink(missing_ok=True)
    if proc.returncode != 0:
        out_file.unlink(missing_ok=True)
        print(proc.stderr)
        return proc.returncode
    gen_ids = np.fromfile(out_file, dtype=np.uint32).tolist()
    out_file.unlink(missing_ok=True)
    stats = json.loads(proc.stdout.strip())
    stats["prompt"] = args.prompt
    stats["generated_text"] = tok.decode(gen_ids, skip_special_tokens=True)
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="1-Command Zero-Manual-Tuning HF Transformer LLM Compiler")
    sp = ap.add_subparsers(dest="subcmd", required=True)

    p_c = sp.add_parser("compile", help="Compile any HF Dense or MoE Transformer to standalone non-restoring packs")
    p_c.add_argument("model", type=str, help="HF model ID or local path")
    p_c.add_argument("out_dir", type=str, help="Output directory for compiled packs")
    p_c.add_argument("--rot-mode", choices=["hh1_wd1", "blk128"], default="hh1_wd1")
    p_c.add_argument("--no-rot-wdown", action="store_true")
    p_c.add_argument("--mixed-precision", choices=["auto", "off"], default="off")
    p_c.add_argument("--kl-budget", type=float, default=0.015)
    p_c.add_argument("--calib-tokens", type=int, default=96)
    p_c.add_argument("--no-calibration", action="store_true")
    p_c.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p_c.add_argument("--encode-unfused-m1", action="store_true", help="Also encode unfused NF4 slabs for pc_a1")
    p_c.add_argument("--encode-nf3-gu", action="store_true", help="Encode NF3 4-row gate/up for all layers")
    p_c.add_argument("--encode-p7", action="store_true", help="Also encode Mode 2 P7 slabs")
    p_c.add_argument("--encode-base-bf16", action="store_true", help="Also write model_base_bf16.bin")
    p_c.add_argument("--encode-base-q4-0", action="store_true", help="Also write model_base_q4_0.bin")
    p_c.add_argument("--encode-extra-lmheads", action="store_true", help="Also write int8/nf4/q4_0 LM-heads")
    p_c.add_argument("--trust-remote-code", action="store_true")

    p_e = sp.add_parser("eval", help="Evaluate sequence perplexity & stats using nr_llm_runner")
    p_e.add_argument("pack_dir", type=str)
    p_e.add_argument("--mode", type=str, default="auto")
    p_e.add_argument("--lmhead", type=str, default="1bit_skip")
    p_e.add_argument("--skip-k", type=int, default=512)
    p_e.add_argument("--threads", type=int, default=0)
    p_e.add_argument("--text", type=str, default=None)
    p_e.add_argument("--tokens", type=str, default=None, help="Comma-separated token IDs")
    p_e.add_argument("--no-hugepages", action="store_true")

    p_b = sp.add_parser("bench", help="Benchmark Cold-DRAM decode or multi-token prefill")
    p_b.add_argument("pack_dir", type=str)
    p_b.add_argument("--mode", type=str, default="auto")
    p_b.add_argument("--lmhead", type=str, default="1bit_skip")
    p_b.add_argument("--skip-k", type=int, default=512)
    p_b.add_argument("--n-prompt", type=int, default=16)
    p_b.add_argument("--n-tokens", type=int, default=64)
    p_b.add_argument("--warmup", type=int, default=1)
    p_b.add_argument("--runs", type=int, default=3)
    p_b.add_argument("--threads", type=int, default=0)
    p_b.add_argument("--prefill", action="store_true", help="Benchmark multi-token Hybrid GEMM prefill")
    p_b.add_argument("--stage-breakdown", action="store_true")
    p_b.add_argument("--no-hugepages", action="store_true")

    p_g = sp.add_parser("generate", help="Greedy text generation using nr_llm_runner")
    p_g.add_argument("pack_dir", type=str)
    p_g.add_argument("--prompt", type=str, required=True)
    p_g.add_argument("--max-new", type=int, default=48)
    p_g.add_argument("--mode", type=str, default="auto")
    p_g.add_argument("--lmhead", type=str, default="1bit_skip")
    p_g.add_argument("--skip-k", type=int, default=512)
    p_g.add_argument("--threads", type=int, default=0)
    p_g.add_argument("--no-hugepages", action="store_true")

    args = ap.parse_args(argv)
    if args.subcmd == "compile":
        return cmd_compile(args)
    if args.subcmd == "eval":
        return cmd_eval(args)
    if args.subcmd == "bench":
        return cmd_bench(args)
    return cmd_generate(args)


if __name__ == "__main__":
    raise SystemExit(main())
