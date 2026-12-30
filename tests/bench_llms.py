#!/usr/bin/env python3
"""
Step 3-C Wave 2 — Proof 2: Full End-to-End Real-Silicon LLM Showdown
(Qwen/Qwen2.5-0.5B AND Unseen Qwen/Qwen2.5-1.5B vs Official llama.cpp b13810).

Uses ONLY the standalone compiler (`compile_hf_llm.py` + `nr_llm_runner.exe`) with
0% manual tuning and 0 hardcoded model/layer/row IDs.

Four-Event Strictly Sequential Same-Session Benchmark for BOTH 0.5B & 1.5B:
  - Event 1: Decode Speed (tg128 AND d=64, tg=32 Cold-DRAM, optimal threads per GGUF)
  - Event 2: Prefill Speed (pp64 AND pp512, Hybrid K=8/K=4 zero-dup fused_nta GEMM)
  - Event 3: Unseen 633-Token EVAL_TEXTS Accuracy (Zero Leakage vs BUILTIN_CALIB_TEXTS)
  - Event 4: Real 4x48 Greedy Generation (GEN_PROMPTS) & 1C == 8C == 0.0 Bitwise Determinism

Outputs: results/bench_llms.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import shutil
import statistics
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "0")
os.environ.setdefault("HF_DATASETS_OFFLINE", "0")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "0")

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from noramm import COMPILER_ROOT, get_physical_cores
from noramm.cli.calib_corpus import BUILTIN_CALIB_TEXTS
from noramm.runtime.model_packer import (
    FMT_PC_FFN_DESC,
    FMT_PC_HDR,
    FMT_PC_LAYER_DESC,
)
from noramm.runtime.py_bridge import get_runtime_paths

# ==============================================================================
# Strictly Unseen Evaluation & Generation Corpora (Zero Overlap with Calib)
# ==============================================================================
EVAL_TEXTS: list[tuple[str, str]] = [
    (
        "physics_thermo",
        (
            "Classical thermodynamics emerged in the nineteenth century from practical "
            "efforts to improve the efficiency of steam engines, yet its two foundational "
            "laws govern every physical and chemical transformation in the universe. "
            "The first law states that total internal energy is conserved across heat "
            "transfer and mechanical work, whereas the second law introduces entropy as "
            "an arrow of time forbidding complete conversion of thermal energy from a "
            "single reservoir into useful work. Later, Ludwig Boltzmann and Josiah Willard "
            "Gibbs derived these macroscopic principles from statistical ensembles of "
            "microscopic states, linking entropy directly to the logarithm of accessible "
            "microstates and laying the mathematical groundwork for quantum mechanics and "
            "information theory alike."
        ),
    ),
    (
        "systems_db",
        (
            "Relational database engines rely on write-ahead logging and multi-version "
            "concurrency control to guarantee atomicity and durability without blocking "
            "concurrent readers. Before any modified B-tree page is flushed to disk, a "
            "compact redo record describing the state transition is appended sequentially "
            "to the journal file and forced to nonvolatile storage. During crash recovery, "
            "the storage manager replays committed log entries from the most recent "
            "checkpoint forward and rolls back uncommitted transactions using undo chains. "
            "Because sequential append operations avoid random disk seeks, group commit "
            "batches multiple client transactions into a single synchronization barrier "
            "to sustain high throughput under contention."
        ),
    ),
    (
        "code_graph",
        (
            "import heapq\n\n"
            "def shortest_paths(adj: dict[int, list[tuple[int, float]]], source: int) -> dict[int, float]:\n"
            "    dist: dict[int, float] = {source: 0.0}\n"
            "    heap: list[tuple[float, int]] = [(0.0, source)]\n"
            "    while heap:\n"
            "        cur_d, u = heapq.heappop(heap)\n"
            "        if cur_d > dist.get(u, float('inf')):\n"
            "            continue\n"
            "        for v, weight in adj.get(u, ()):\n"
            "            cand = cur_d + weight\n"
            "            if cand < dist.get(v, float('inf')):\n"
            "                dist[v] = cand\n"
            "                heapq.heappush(heap, (cand, v))\n"
            "    return dist\n\n"
            "# Dijkstra's algorithm computes single-source shortest paths for graphs with non-negative edge weights.\n"
        ),
    ),
    (
        "history_aviation",
        (
            "Between the first powered flight at Kitty Hawk in December 1903 and the "
            "introduction of pressurized jet airliners half a century later, aeronautical "
            "engineering progressed from wood-and-fabric biplanes to swept-wing aluminum "
            "structures capable of cruising near the speed of sound. Wind tunnel testing "
            "revealed that streamlining fuselages, retracting landing gear, and replacing "
            "external wire bracing with cantilevered monoplane wings cut parasitic drag "
            "dramatically. Simultaneously, radio navigation beacons and gyroscopic flight "
            "instruments transformed aviation from a fair-weather spectacle into reliable "
            "all-weather intercontinental transport."
        ),
    ),
    (
        "math_prob",
        (
            "The central limit theorem explains why sums of many independent random "
            "variables with finite mean and variance converge in distribution toward a "
            "normal curve regardless of the shape of the underlying individual distributions. "
            "In signal processing and machine learning, this concentration phenomenon "
            "justifies Gaussian approximations for inner products of high-dimensional "
            "vectors, provided no single coordinate carries an overwhelming fraction of "
            "the total energy. When heavy-tailed outliers violate that regularity condition, "
            "applying a randomized orthogonal mixing matrix restores approximate normality "
            "across coordinates without altering Euclidean distances."
        ),
    ),
]

GEN_PROMPTS: list[tuple[str, str]] = [
    (
        "science_explain",
        "Question: Why does ice float on liquid water?\nAnswer:",
    ),
    (
        "code_python",
        "```python\n# Compute the n-th Fibonacci number iteratively in O(n) time and O(1) space\ndef fibonacci(n: int) -> int:\n",
    ),
    (
        "logic_math",
        "A train travels at 60 kilometers per hour for 2.5 hours, then slows down to 40 kilometers per hour for 1.5 hours. The total distance traveled is",
    ),
    (
        "systems_prose",
        "The main reason CPU cache locality matters for matrix multiplication is that",
    ),
]

GEN_MAX_NEW_TOKENS = 48
LLAMA_ORDER = ["llama_Q4_0", "llama_Q4_0_embdq4", "llama_Q4_K_M", "llama_BF16"]


# ==============================================================================
# Zero-Overlap Verification
# ==============================================================================
def verify_zero_corpus_overlap() -> dict[str, Any]:
    cal_texts = [e["text"] for e in BUILTIN_CALIB_TEXTS]
    eval_texts = [t for _, t in EVAL_TEXTS]
    gen_texts = [p for _, p in GEN_PROMPTS]

    cal_set = set(cal_texts)
    eval_set = set(eval_texts)
    gen_set = set(gen_texts)
    assert cal_set.isdisjoint(eval_set), "Calibration/eval exact overlap!"
    assert cal_set.isdisjoint(gen_set), "Calibration/gen exact overlap!"
    assert eval_set.isdisjoint(gen_set), "Eval/gen exact overlap!"

    def _word_ngrams(texts: list[str], n: int = 8) -> set[tuple[str, ...]]:
        out: set[tuple[str, ...]] = set()
        for t in texts:
            ws = t.lower().split()
            for i in range(max(0, len(ws) - n + 1)):
                out.add(tuple(ws[i : i + n]))
        return out

    cal_8 = _word_ngrams(cal_texts, 8)
    eval_8 = _word_ngrams(eval_texts, 8)
    gen_8 = _word_ngrams(gen_texts, 8)
    ov_ce = len(cal_8 & eval_8)
    ov_cg = len(cal_8 & gen_8)
    assert ov_ce == 0 and ov_cg == 0, f"8-gram overlap detected: ce={ov_ce}, cg={ov_cg}"
    return {
        "n_calib_passages": len(cal_texts),
        "n_eval_passages": len(eval_texts),
        "n_gen_prompts": len(gen_texts),
        "exact_overlap_calib_eval": 0,
        "exact_overlap_calib_gen": 0,
        "word_8gram_overlap_calib_eval": ov_ce,
        "word_8gram_overlap_calib_gen": ov_cg,
        "verified_zero_leakage": True,
    }


# ==============================================================================
# Subprocess & Parsing Helpers
# ==============================================================================
def run_cmd(args: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        args,
        capture_output=True,
        text=True,
        cwd=str(cwd) if cwd else None,
        encoding="utf-8",
        errors="replace",
    )


def run_json_last_line(exe: Path, args: list[str]) -> dict[str, Any]:
    p = run_cmd([str(exe), *args])
    if p.returncode != 0:
        raise RuntimeError(
            f"{exe.name} failed ({p.returncode}): {args}\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}"
        )
    lines = [ln for ln in p.stdout.strip().splitlines() if ln.strip()]
    return json.loads(lines[-1])


def run_llama_bench_json(llama_bench: Path, model_path: Path, extra_args: list[str]) -> list[dict[str, Any]]:
    cmd = [str(llama_bench), "-m", str(model_path), "-ngl", "0", "-o", "json", *extra_args]
    p = run_cmd(cmd)
    if p.returncode != 0:
        raise RuntimeError(
            f"llama-bench failed ({p.returncode}): {cmd}\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}"
        )
    idx = p.stdout.find("[")
    if idx < 0:
        raise RuntimeError(f"No JSON array in llama-bench output:\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}")
    return json.loads(p.stdout[idx:])


def summarize_llama_bench_entry(entry: dict[str, Any]) -> dict[str, Any]:
    n_prompt = int(entry["n_prompt"])
    n_gen = int(entry["n_gen"])
    n_tok = n_gen if n_gen > 0 else max(1, n_prompt)
    is_prefill = (n_gen == 0 and n_prompt > 0)

    samples_ns = [int(x) for x in entry["samples_ns"]]
    samples_ts = [float(x) for x in entry["samples_ts"]]
    samples_total_ms = [ns / 1e6 for ns in samples_ns]
    samples_ms_per_tok = [(ns / 1e6) / n_tok for ns in samples_ns]

    mean_total_ms = float(entry["avg_ns"]) / 1e6
    median_total_ms = float(statistics.median(samples_total_ms))
    mean_ms_tok = mean_total_ms / n_tok
    median_ms_tok = float(statistics.median(samples_ms_per_tok))
    mean_tok_s = float(entry["avg_ts"])
    median_tok_s = float(statistics.median(samples_ts))

    model_size_bytes = int(entry["model_size"])
    model_size_mb = model_size_bytes * 1e-6

    out: dict[str, Any] = {
        "n_threads": int(entry["n_threads"]),
        "flash_attn": int(entry["flash_attn"]),
        "load_mode": str(entry["load_mode"]),
        "repack": bool(entry["repack"]),
        "n_depth": int(entry["n_depth"]),
        "n_prompt": n_prompt,
        "n_gen": n_gen,
        "n_runs": len(samples_ns),
        "model_size_bytes": model_size_bytes,
        "model_size_mb": round(model_size_mb, 2),
        "model_size_mib": round(model_size_bytes / (1024.0 * 1024.0), 2),
        "mean_tok_s": round(mean_tok_s, 3),
        "stddev_tok_s": round(float(entry["stddev_ts"]), 3),
        "median_tok_s": round(median_tok_s, 3),
        "samples_tok_s": [round(x, 3) for x in samples_ts],
    }
    if is_prefill:
        out.update({
            "mean_ms": round(mean_total_ms, 4),
            "median_ms": round(median_total_ms, 4),
            "samples_ms": [round(x, 4) for x in samples_total_ms],
        })
    else:
        out.update({
            "mean_ms_per_tok": round(mean_ms_tok, 4),
            "median_ms_per_tok": round(median_ms_tok, 4),
            "mean_eff_dram_gbps": round(model_size_mb / mean_ms_tok, 2),
            "median_eff_dram_gbps": round(model_size_mb / median_ms_tok, 2),
            "samples_ms_per_tok": [round(x, 4) for x in samples_ms_per_tok],
        })
    return out


# ==============================================================================
# Pack & GGUF Inspection Helpers
# ==============================================================================
def inspect_pc_pack_zero_dup(pack_dir: Path) -> dict[str, Any]:
    """Read NrPcPackHeader & NrPcFfnDesc directly from model_pc_pack.bin to verify zero duplicate storage."""
    pc_path = pack_dir / "model_pc_pack.bin"
    with open(pc_path, "rb") as f:
        hdr_raw = f.read(struct.calcsize(FMT_PC_HDR))
        hdr = struct.unpack(FMT_PC_HDR, hdr_raw)
        magic, ver, n_layers, n_ffn, rot_mode, rot_wdown, _p0, _p1, off_lm, off_ld, off_fd, tot_b = hdr
        f.seek(off_fd)
        fd_sz = struct.calcsize(FMT_PC_FFN_DESC)
        sum_fused = 0
        sum_unfused_g = 0
        sum_unfused_u = 0
        sum_nf3_g = 0
        sum_nf3_u = 0
        sum_wdown = 0
        sum_sinks = 0
        n_has_fused = 0
        n_has_nf3 = 0
        for _ in range(n_ffn):
            vals = struct.unpack(FMT_PC_FFN_DESC, f.read(fd_sz))
            # Indices in FMT_PC_FFN_DESC (<35Q8I6f):
            # 23: m1_wgate_up_fused_bytes, 24: m1_wgate_bytes, 25: m1_wup_bytes,
            # 26: m1_wdown_main_bytes, 27: nf3_wgate_bytes, 28: nf3_wup_bytes, 34: wdown_sink_bytes
            # 40: has_nf3_gu, 41: has_fused
            sum_fused += vals[23]
            sum_unfused_g += vals[24]
            sum_unfused_u += vals[25]
            sum_wdown += vals[26]
            sum_nf3_g += vals[27]
            sum_nf3_u += vals[28]
            sum_sinks += vals[34]
            n_has_nf3 += int(vals[40] != 0)
            n_has_fused += int(vals[41] != 0)

    files_mb = {}
    for p in sorted(pack_dir.iterdir()):
        if p.is_file():
            files_mb[p.name] = {
                "bytes": p.stat().st_size,
                "mb": round(p.stat().st_size * 1e-6, 2),
                "mib": round(p.stat().st_size / (1024.0 * 1024.0), 2),
            }

    return {
        "n_layers": n_layers,
        "n_ffn_descs": n_ffn,
        "rot_mode_id": rot_mode,
        "rot_wdown": bool(rot_wdown),
        "n_ffn_has_fused": n_has_fused,
        "n_ffn_has_nf3_gu": n_has_nf3,
        "fused_gate_up_mb": round(sum_fused * 1e-6, 3),
        "unfused_m1_gate_bytes": sum_unfused_g,
        "unfused_m1_up_bytes": sum_unfused_u,
        "zero_unfused_duplicate_storage": (sum_unfused_g == 0 and sum_unfused_u == 0 and n_has_fused == n_ffn),
        "nf3_gate_up_mb": round((sum_nf3_g + sum_nf3_u) * 1e-6, 3),
        "wdown_main_mb": round(sum_wdown * 1e-6, 3),
        "wdown_sinks_mb": round(sum_sinks * 1e-6, 3),
        "pack_files": files_mb,
    }


def inspect_gguf_models(gguf_py_dir: Path, gguf_map: dict[str, Path]) -> dict[str, Any]:
    if str(gguf_py_dir) not in sys.path:
        sys.path.insert(0, str(gguf_py_dir))
    from gguf import GGUFReader  # type: ignore

    out: dict[str, Any] = {}
    for key, path in gguf_map.items():
        assert path.exists(), f"Missing GGUF: {path}"
        reader = GGUFReader(str(path), "r")
        dtype_counts: dict[str, int] = {}
        dtype_bytes: dict[str, int] = {}
        embd_info = None
        body_bytes = 0
        total_tensor_bytes = 0
        total_elems = 0
        ffn_down_types: dict[str, int] = {}
        ffn_gu_types: dict[str, int] = {}
        attn_types: dict[str, int] = {}

        for t in reader.tensors:
            tname = t.name
            ttype = t.tensor_type.name
            nbytes = int(t.n_bytes)
            nelems = int(t.n_elements)
            dtype_counts[ttype] = dtype_counts.get(ttype, 0) + 1
            dtype_bytes[ttype] = dtype_bytes.get(ttype, 0) + nbytes
            total_tensor_bytes += nbytes
            total_elems += nelems
            if tname == "token_embd.weight":
                embd_info = {
                    "name": tname,
                    "type": ttype,
                    "shape": [int(x) for x in t.shape],
                    "bytes": nbytes,
                    "mb": round(nbytes * 1e-6, 2),
                    "mib": round(nbytes / (1024**2), 2),
                }
            else:
                body_bytes += nbytes
                if "ffn_down.weight" in tname:
                    ffn_down_types[ttype] = ffn_down_types.get(ttype, 0) + 1
                elif "ffn_gate.weight" in tname or "ffn_up.weight" in tname:
                    ffn_gu_types[ttype] = ffn_gu_types.get(ttype, 0) + 1
                elif "attn_" in tname and ".weight" in tname:
                    attn_types[ttype] = attn_types.get(ttype, 0) + 1

        file_bytes = path.stat().st_size
        # Check if Q4_K_M had any Q5_0 fallback (happens when hidden % 256 != 0)
        q4km_fallback_q5_0 = int(dtype_counts.get("Q5_0", 0)) if key == "llama_Q4_K_M" else 0
        out[key] = {
            "path": str(path),
            "file_bytes": file_bytes,
            "file_mb": round(file_bytes * 1e-6, 2),
            "file_mib": round(file_bytes / (1024**2), 2),
            "weights_total_bytes": total_tensor_bytes,
            "weights_total_mb": round(total_tensor_bytes * 1e-6, 2),
            "weights_total_mib": round(total_tensor_bytes / (1024**2), 2),
            "weights_bpw": round(8.0 * total_tensor_bytes / total_elems, 4),
            "body_bytes": body_bytes,
            "body_mb": round(body_bytes * 1e-6, 2),
            "body_mib": round(body_bytes / (1024**2), 2),
            "token_embd_tied_output": embd_info,
            "tensor_dtype_counts": dtype_counts,
            "tensor_dtype_mb": {k: round(v * 1e-6, 2) for k, v in dtype_bytes.items()},
            "q4_k_m_q5_0_fallback_tensors": q4km_fallback_q5_0,
            "breakdown_linear": {
                "attn_weights": attn_types,
                "ffn_gate_up_weights": ffn_gu_types,
                "ffn_down_weights": ffn_down_types,
            },
        }
    return out


# ==============================================================================
# Accuracy & Generation Metric Helpers
# ==============================================================================
def full_logit_metrics(logits_q: np.ndarray, logits_ref: np.ndarray, target_ids: np.ndarray) -> dict[str, Any]:
    lq = torch.from_numpy(logits_q[:-1]).to(torch.float64)
    lr = torch.from_numpy(logits_ref[:-1]).to(torch.float64)
    tgt = torch.from_numpy(target_ids[1:].astype(np.int64))

    logp_q = F.log_softmax(lq, dim=-1)
    logp_r = F.log_softmax(lr, dim=-1)
    p_r = logp_r.exp()

    nll_vec = -logp_q.gather(1, tgt.unsqueeze(1)).squeeze(1)
    kl_vec = (p_r * (logp_r - logp_q)).sum(dim=-1)
    cos_vec = F.cosine_similarity(lq, lr, dim=-1)
    rel_l2_vec = torch.linalg.norm(lq - lr, dim=-1) / (torch.linalg.norm(lr, dim=-1) + 1e-12)

    top1_r = lr.argmax(dim=-1)
    top1_q = lq.argmax(dim=-1)
    top5_q = lq.topk(5, dim=-1).indices
    top1_match = (top1_q == top1_r).to(torch.float64)
    top5_match = (top5_q == top1_r.unsqueeze(1)).any(dim=-1).to(torch.float64)

    return {
        "n_pred_tokens": int(lq.shape[0]),
        "sum_nll": float(nll_vec.sum().item()),
        "sum_kl": float(kl_vec.sum().item()),
        "sum_logit_cos": float(cos_vec.sum().item()),
        "sum_logit_rel_l2": float(rel_l2_vec.sum().item()),
        "sum_top1_match": float(top1_match.sum().item()),
        "sum_top5_match": float(top5_match.sum().item()),
        "max_logit_abs_diff": float((lq - lr).abs().max().item()),
    }


def agg_full_metrics(parts: list[dict[str, Any]], fp32_ppl: float | None = None) -> dict[str, Any]:
    n_tot = sum(p["n_pred_tokens"] for p in parts)
    mean_nll = sum(p["sum_nll"] for p in parts) / n_tot
    ppl = math.exp(mean_nll)
    out = {
        "n_pred_tokens": n_tot,
        "mean_nll": round(mean_nll, 6),
        "ppl": round(ppl, 4),
        "delta_ppl_vs_fp32": round(ppl - fp32_ppl, 4) if fp32_ppl is not None else 0.0,
        "mean_kl_vs_fp32": round(sum(p["sum_kl"] for p in parts) / n_tot, 6),
        "mean_logit_cos_vs_fp32": round(sum(p["sum_logit_cos"] for p in parts) / n_tot, 6),
        "mean_logit_rel_l2_vs_fp32": round(sum(p["sum_logit_rel_l2"] for p in parts) / n_tot, 6),
        "top1_agree_pct_vs_fp32": round(100.0 * sum(p["sum_top1_match"] for p in parts) / n_tot, 2),
        "top5_agree_pct_vs_fp32": round(100.0 * sum(p["sum_top5_match"] for p in parts) / n_tot, 2),
        "max_logit_abs_diff": round(max(p["max_logit_abs_diff"] for p in parts), 4),
    }
    return out


def skip_logit_metrics(
    logits_skip: np.ndarray,
    logits_body_bf16: np.ndarray,
    logits_fp32: np.ndarray,
    target_ids: np.ndarray,
) -> dict[str, Any]:
    """Compare sparse skip-K top-1 predictions against both same-body BF16 LM-head and HF fp32."""
    ls = logits_skip[:-1]
    lb = logits_body_bf16[:-1]
    lr = logits_fp32[:-1]
    tgt = target_ids[1:].astype(np.int64)

    t1_skip = np.argmax(ls, axis=-1)
    t1_bf16 = np.argmax(lb, axis=-1)
    t1_fp32 = np.argmax(lr, axis=-1)

    in_topk_body_top1 = ls[np.arange(len(t1_bf16)), t1_bf16] > -1e8
    in_topk_tgt = ls[np.arange(len(tgt)), tgt] > -1e8
    return {
        "n_pred_tokens": int(ls.shape[0]),
        "sum_top1_vs_bf16_lmh": int(np.sum(t1_skip == t1_bf16)),
        "sum_top1_vs_fp32": int(np.sum(t1_skip == t1_fp32)),
        "sum_body_top1_in_candidates": int(np.sum(in_topk_body_top1)),
        "sum_target_in_candidates": int(np.sum(in_topk_tgt)),
    }


def agg_skip_metrics(parts: list[dict[str, Any]]) -> dict[str, Any]:
    n_tot = sum(p["n_pred_tokens"] for p in parts)
    t1_b = sum(p["sum_top1_vs_bf16_lmh"] for p in parts)
    t1_f = sum(p["sum_top1_vs_fp32"] for p in parts)
    in_b = sum(p["sum_body_top1_in_candidates"] for p in parts)
    in_t = sum(p["sum_target_in_candidates"] for p in parts)
    return {
        "n_pred_tokens": n_tot,
        "top1_match_vs_full_bf16_lmh_pct": round(100.0 * t1_b / n_tot, 2),
        "top1_match_vs_full_bf16_lmh_count": f"{t1_b}/{n_tot}",
        "top1_agree_pct_vs_fp32": round(100.0 * t1_f / n_tot, 2),
        "top1_agree_vs_fp32_count": f"{t1_f}/{n_tot}",
        "body_top1_recall_in_skipk_pct": round(100.0 * in_b / n_tot, 2),
        "target_token_in_skipk_pct": round(100.0 * in_t / n_tot, 2),
    }


def compare_gen_tokens(gids: list[int], ref_ids: list[int]) -> tuple[bool, int, int]:
    exact = (gids == ref_ids)
    prefix = 0
    for a, b in zip(gids, ref_ids):
        if a == b:
            prefix += 1
        else:
            break
    n_eq = sum(1 for a, b in zip(gids, ref_ids) if a == b)
    return exact, prefix, n_eq


def repetition_stats(gids: list[int]) -> dict[str, Any]:
    """Detect degenerate repetition loops objectively using token n-grams."""
    if len(gids) < 6:
        return {"unique_4gram_ratio": 1.0, "max_6gram_repeat": 1, "has_loop": False}
    ng4 = [tuple(gids[i : i + 4]) for i in range(len(gids) - 3)]
    ng6 = [tuple(gids[i : i + 6]) for i in range(len(gids) - 5)]
    counts6: dict[tuple[int, ...], int] = {}
    for g in ng6:
        counts6[g] = counts6.get(g, 0) + 1
    max_rep6 = max(counts6.values()) if counts6 else 1
    u4 = len(set(ng4)) / float(len(ng4))
    return {
        "unique_4gram_ratio": round(u4, 3),
        "max_6gram_repeat": int(max_rep6),
        "has_loop": bool(max_rep6 >= 3),
    }


# ==============================================================================
# HF FP32 Reference Runner
# ==============================================================================
def run_hf_fp32_reference(
    model_id: str,
    eval_toks: list[tuple[str, np.ndarray]],
    prompt_toks: list[tuple[str, np.ndarray]],
    tokenizer: Any,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]], dict[str, Any]]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        # Check free VRAM; 1.5B fp32 needs ~6.5 GB -> use CPU if free VRAM < 6.8 GB
        free_b, _ = torch.cuda.mem_get_info()
        if "1.5B" in model_id and free_b < int(6.8 * 1024**3):
            device = "cpu"

    print(f"\n=== [HF fp32 Reference] Loading {model_id} (device={device}) ===", flush=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, local_files_only=True, dtype=torch.float32).to(device)
    except RuntimeError:
        if device == "cuda":
            torch.cuda.empty_cache()
            device = "cpu"
            print(f"  [Fallback] CUDA OOM for {model_id} fp32 -> using exact CPU fp32", flush=True)
            model = AutoModelForCausalLM.from_pretrained(model_id, local_files_only=True, dtype=torch.float32)
        else:
            raise

    model.eval()
    logits_map: dict[str, np.ndarray] = {}
    gen_map: dict[str, dict[str, Any]] = {}
    with torch.no_grad():
        for name, tids in eval_toks:
            inp = torch.from_numpy(tids.astype(np.int64)).unsqueeze(0).to(device)
            out = model(input_ids=inp, use_cache=False)
            logits_map[name] = out.logits[0].to(torch.float32).cpu().numpy()
        for pname, ptids in prompt_toks:
            inp = torch.from_numpy(ptids.astype(np.int64)).unsqueeze(0).to(device)
            gids = model.generate(
                input_ids=inp,
                max_new_tokens=GEN_MAX_NEW_TOKENS,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
            )[0, len(ptids) :].cpu().numpy().astype(np.int32).tolist()
            gtext = tokenizer.decode(gids, skip_special_tokens=False)
            gen_map[pname] = {
                "token_ids": gids,
                "text": gtext,
                "repetition": repetition_stats(gids),
            }

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    agg = agg_full_metrics([full_logit_metrics(logits_map[n], logits_map[n], a) for n, a in eval_toks])
    print(f"  [HF fp32 {model_id}] PPL={agg['ppl']:.4f} (NLL={agg['mean_nll']:.6f}, pred_tok={agg['n_pred_tokens']})", flush=True)
    return logits_map, gen_map, agg


# ==============================================================================
# Per-Model Full 4-Event Benchmark Runner
# ==============================================================================
def benchmark_one_model(
    tag: str,
    model_id: str,
    pack_dir: Path,
    pack_a1_dir: Path,
    gguf_map: dict[str, Path],
    llama_bin_dir: Path,
    gguf_py_dir: Path,
    nr_runner: Path,
    tmp_dir: Path,
    n_runs_speed: int = 5,
) -> dict[str, Any]:
    print(f"\n{'='*88}", flush=True)
    print(f"  BENCHMARKING {model_id} (tag={tag})", flush=True)
    print(f"{'='*88}", flush=True)

    llama_bench = llama_bin_dir / "llama-bench.exe"
    llama_helper = llama_bin_dir / "llama_eval_helper.exe"
    tmp_m = tmp_dir / tag
    tmp_m.mkdir(parents=True, exist_ok=True)

    # 1. Inspect Compile Manifest & Pack Structure + GGUFs
    manifest = json.loads((pack_dir / "compile_manifest.json").read_text(encoding="utf-8"))
    pack_audit = inspect_pc_pack_zero_dup(pack_dir)
    a1_manifest = json.loads((pack_a1_dir / "compile_manifest.json").read_text(encoding="utf-8")) if (pack_a1_dir / "compile_manifest.json").exists() else {}
    gguf_info = inspect_gguf_models(gguf_py_dir, gguf_map)
    vocab = int(manifest["config"]["vocab"])
    hidden = int(manifest["config"]["hidden"])

    print(
        f"  [Compile] {model_id}: compile={manifest['compile_seconds']}s | rot={manifest['config']['rot_mode']} | "
        f"zero_dup_fused={pack_audit['zero_unfused_duplicate_storage']} | "
        f"sinks={manifest['pack_info']['sink_summary']} | "
        f"MCKP tiers={manifest['mckp'].get('tier_counts')} (cv_verified={manifest['mckp'].get('cv_verified')})",
        flush=True,
    )
    for k, v in gguf_info.items():
        print(
            f"  [GGUF] {k:18s}: file={v['file_mb']:7.2f} MB | weights={v['weights_total_mb']:7.2f} MB "
            f"({v['weights_bpw']:.3f} bpw) | embd={v['token_embd_tied_output']['mb']:6.2f} MB "
            f"({v['token_embd_tied_output']['type']}) | Q5_0_fb={v['q4_k_m_q5_0_fallback_tensors']} | "
            f"types={v['tensor_dtype_counts']}",
            flush=True,
        )

    # 2. Prepare Token Files (Exact same tokenizer & BOS convention)
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    bos_id = int(tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id)

    eval_toks: list[tuple[str, np.ndarray]] = []
    for name, text in EVAL_TEXTS:
        arr = np.asarray([bos_id] + tokenizer.encode(text, add_special_tokens=False), dtype=np.uint32)
        arr.tofile(tmp_m / f"eval_{name}.u32")
        eval_toks.append((name, arr))

    prompt_toks: list[tuple[str, np.ndarray]] = []
    for pname, prompt in GEN_PROMPTS:
        arr = np.asarray([bos_id] + tokenizer.encode(prompt, add_special_tokens=False), dtype=np.uint32)
        arr.tofile(tmp_m / f"prompt_{pname}.u32")
        prompt_toks.append((pname, arr))

    # Build 1-token prompt (tg128), 64-token prompt (d64_tg32 & pp64), and 512-token prompt (pp512)
    concat_ids: list[int] = [bos_id]
    for _, text in EVAL_TEXTS:
        concat_ids.extend(tokenizer.encode(text, add_special_tokens=False))
    assert len(concat_ids) >= 512, f"Expected >=512 eval tokens, got {len(concat_ids)}"

    p1_path = tmp_m / "bench_p1.u32"
    p64_path = tmp_m / "bench_p64.u32"
    p512_path = tmp_m / "bench_p512.u32"
    np.asarray([bos_id], dtype=np.uint32).tofile(p1_path)
    np.asarray(concat_ids[:64], dtype=np.uint32).tofile(p64_path)
    np.asarray(concat_ids[:512], dtype=np.uint32).tofile(p512_path)

    # ==========================================================================
    # Step A: Peak-Config Thread Sweep for Official llama.cpp (Decode & Prefill)
    # ==========================================================================
    print(f"\n--- [{tag}] llama.cpp Thread Sweep t in [6, 8, 9, 10, 12] (-fa 1 --repack 1) ---", flush=True)
    thread_grid = [6, 8, 9, 10, 12]
    t_arg = ",".join(str(t) for t in thread_grid)
    sweep_decode: dict[str, list[dict[str, Any]]] = {}
    sweep_prefill: dict[str, list[dict[str, Any]]] = {}
    best_t_decode: dict[str, int] = {}
    best_t_prefill: dict[str, int] = {}

    for mkey in LLAMA_ORDER:
        mpath = gguf_map[mkey]
        time.sleep(0.25)
        rows_d = run_llama_bench_json(
            llama_bench, mpath,
            ["-d", "64", "-p", "0", "-n", "32", "-r", "3", "-t", t_arg, "-fa", "1", "-lm", "mmap", "--repack", "1"],
        )
        sd_list = [summarize_llama_bench_entry(r) for r in rows_d]
        sweep_decode[mkey] = sd_list
        best_d = max(sd_list, key=lambda x: x["mean_tok_s"])
        best_t_decode[mkey] = int(best_d["n_threads"])
        print(
            f"  [SWEEP DECODE  {mkey:17s}] best t={best_t_decode[mkey]:2d} ({best_d['mean_tok_s']:6.2f} tok/s) | "
            + ", ".join(f"t{s['n_threads']}={s['mean_tok_s']:.1f}" for s in sd_list),
            flush=True,
        )

        time.sleep(0.25)
        rows_p = run_llama_bench_json(
            llama_bench, mpath,
            ["-d", "0", "-p", "64", "-n", "0", "-r", "3", "-t", t_arg, "-fa", "1", "-lm", "mmap", "--repack", "1"],
        )
        sp_list = [summarize_llama_bench_entry(r) for r in rows_p]
        sweep_prefill[mkey] = sp_list
        best_p = max(sp_list, key=lambda x: x["mean_tok_s"])
        best_t_prefill[mkey] = int(best_p["n_threads"])
        print(
            f"  [SWEEP PREFILL {mkey:17s}] best t={best_t_prefill[mkey]:2d} ({best_p['mean_tok_s']:6.2f} tok/s) | "
            + ", ".join(f"t{s['n_threads']}={s['mean_tok_s']:.1f}" for s in sp_list),
            flush=True,
        )

    # ==========================================================================
    # EVENT 1: Decode Speed (tg128 AND d=64, tg=32 Cold-DRAM) — Same Session
    # ==========================================================================
    print(f"\n=== [{tag} EVENT 1] Decode Speed (tg128 + d=64, tg=32 Cold-DRAM, r={n_runs_speed}) ===", flush=True)
    event1: dict[str, Any] = {}
    our_decode_configs: list[tuple[str, Path, str, str]] = [
        ("pc_a0_fused+skip512", pack_dir, "pc_a0_fused", "skip512"),
        ("auto+skip512",        pack_dir, "auto",        "skip512"),
        ("pc_a1+skip1024",      pack_a1_dir, "pc_a1",    "skip1024"),
        ("bf16+bf16",           pack_dir, "bf16",        "bf16"),
    ]

    for suite_name, d_val, n_gen, p_path, n_prompt in [
        ("tg128",     0, 128, p1_path,  1),
        ("d64_tg32", 64,  32, p64_path, 64),
    ]:
        print(f"\n  --- Suite {suite_name} (llama: -d {d_val} -n {n_gen} -r {n_runs_speed} | nr: p={n_prompt}, n={n_gen}, r={n_runs_speed}) ---", flush=True)
        s_llama: dict[str, Any] = {}
        s_ours: dict[str, Any] = {}

        for mkey in LLAMA_ORDER:
            mpath = gguf_map[mkey]
            tb = best_t_decode[mkey]
            time.sleep(0.3)
            rows = run_llama_bench_json(
                llama_bench, mpath,
                ["-d", str(d_val), "-p", "0", "-n", str(n_gen), "-r", str(n_runs_speed),
                 "-t", str(tb), "-fa", "1", "-lm", "mmap", "--repack", "1"],
            )
            rec = summarize_llama_bench_entry(rows[0])
            s_llama[mkey] = rec
            print(
                f"    [LLAMA] {mkey:18s} (t={tb:2d}) | DRAM={rec['model_size_mb']:6.1f}MB | "
                f"mean={rec['mean_tok_s']:6.2f} ± {rec['stddev_tok_s']:4.2f} tok/s ({rec['mean_ms_per_tok']:6.3f}ms, {rec['mean_eff_dram_gbps']:4.1f} GB/s) | "
                f"med={rec['median_tok_s']:6.2f} tok/s ({rec['median_ms_per_tok']:6.3f}ms)",
                flush=True,
            )

        for cname, pdir, mode, lmh in our_decode_configs:
            time.sleep(0.3)
            r = run_json_last_line(nr_runner, [
                "bench_decode", str(pdir), mode, lmh, "8",
                str(p_path), str(n_prompt), str(n_gen), "1", str(n_runs_speed),
            ])
            s_ours[cname] = r
            fe = r["full_e2e"]
            bd = r["body"]
            lh = r["lmhead"]
            print(
                f"    [OURS ] {cname:18s} (8C pin) | DRAM={fe['eff_dram_mb']:6.1f}MB | "
                f"mean={fe['mean_tok_s']:6.2f} tok/s ({fe['mean_ms']:6.3f}ms) | "
                f"med={fe['median_tok_s']:6.2f} tok/s ({fe['median_ms']:6.3f}ms, {fe['median_eff_dram_gbps']:4.1f} GB/s) | "
                f"body={bd['median_ms']:5.2f}+lmh={lh['median_ms']:4.2f} | hp={r['hugepages_active']} | "
                f"dn_skip={r['dn_skip_pct']:.1f}%",
                flush=True,
            )

        ratios: dict[str, Any] = {}
        for okey in ["pc_a0_fused+skip512", "auto+skip512", "pc_a1+skip1024"]:
            o_mean = s_ours[okey]["full_e2e"]["mean_tok_s"]
            o_med = s_ours[okey]["full_e2e"]["median_tok_s"]
            ratios[okey] = {}
            for lkey in LLAMA_ORDER:
                l_mean = s_llama[lkey]["mean_tok_s"]
                l_med = s_llama[lkey]["median_tok_s"]
                ratios[okey][f"vs_{lkey}"] = {
                    "mean_vs_mean_speedup": round(o_mean / l_mean, 3),
                    "median_vs_median_speedup": round(o_med / l_med, 3),
                }

        event1[suite_name] = {
            "llama_cpp": s_llama,
            "nr_compiler": s_ours,
            "speedup_ratios": ratios,
        }

    # ==========================================================================
    # EVENT 2: Prefill Speed (pp64 AND pp512) — Same Session
    # ==========================================================================
    print(f"\n=== [{tag} EVENT 2] Prefill Speed (pp64 + pp512, r={n_runs_speed}) ===", flush=True)
    event2: dict[str, Any] = {}

    for pp_name, pp_len, pp_tok_path in [("pp64", 64, p64_path), ("pp512", 512, p512_path)]:
        print(f"\n  --- Prefill {pp_name} (B={pp_len}, r={n_runs_speed}) ---", flush=True)
        p_llama: dict[str, Any] = {}
        p_ours: dict[str, Any] = {}

        for mkey in LLAMA_ORDER:
            mpath = gguf_map[mkey]
            tb = best_t_prefill[mkey]
            time.sleep(0.3)
            rows = run_llama_bench_json(
                llama_bench, mpath,
                ["-d", "0", "-p", str(pp_len), "-n", "0", "-r", str(n_runs_speed),
                 "-t", str(tb), "-fa", "1", "-lm", "mmap", "--repack", "1"],
            )
            rec = summarize_llama_bench_entry(rows[0])
            p_llama[mkey] = rec
            print(
                f"    [LLAMA] {mkey:18s} (t={tb:2d}) | mean={rec['mean_tok_s']:7.2f} ± {rec['stddev_tok_s']:5.2f} tok/s "
                f"({rec['mean_ms']:7.2f}ms) | med={rec['median_tok_s']:7.2f} tok/s ({rec['median_ms']:7.2f}ms)",
                flush=True,
            )

        for cname, mode in [("pc_a0_fused", "pc_a0_fused"), ("auto", "auto")]:
            time.sleep(0.3)
            r = run_json_last_line(nr_runner, [
                "bench_prefill", str(pack_dir), mode, "8",
                str(pp_tok_path), str(pp_len), "1", str(n_runs_speed), "none",
            ])
            mean_ms = float(r["prefill_mean_ms"])
            r["prefill_mean_tok_s"] = round(pp_len * 1000.0 / mean_ms, 3) if mean_ms > 1e-12 else 0.0
            p_ours[cname] = r
            print(
                f"    [OURS ] {cname:18s} (8C pin) | med={r['prefill_tok_s']:7.2f} tok/s ({r['prefill_median_ms']:7.2f}ms) | "
                f"mean={r['prefill_mean_tok_s']:7.2f} tok/s ({r['prefill_mean_ms']:7.2f}ms) | "
                f"lin={r['linear_ms']:.1f} prep={r['prep_ms']:.1f} attn={r['attn_ms']:.1f} | hp={r['hugepages_active']}",
                flush=True,
            )

        ratios_p: dict[str, Any] = {}
        for okey in ["pc_a0_fused", "auto"]:
            o_med = p_ours[okey]["prefill_tok_s"]
            o_mean = p_ours[okey]["prefill_mean_tok_s"]
            ratios_p[okey] = {}
            for lkey in LLAMA_ORDER:
                l_med = p_llama[lkey]["median_tok_s"]
                l_mean = p_llama[lkey]["mean_tok_s"]
                ratios_p[okey][f"vs_{lkey}"] = {
                    "median_vs_median_speedup": round(o_med / l_med, 3),
                    "mean_vs_mean_speedup": round(o_mean / l_mean, 3),
                }

        event2[pp_name] = {
            "llama_cpp": p_llama,
            "nr_compiler": p_ours,
            "speedup_ratios": ratios_p,
        }

    # ==========================================================================
    # EVENT 3: Unseen 633-Token EVAL_TEXTS Accuracy (Zero Leakage)
    # ==========================================================================
    print(f"\n=== [{tag} EVENT 3] Unseen 633-Token EVAL_TEXTS Accuracy ===", flush=True)
    fp32_logits, fp32_gen, fp32_agg = run_hf_fp32_reference(model_id, eval_toks, prompt_toks, tokenizer)
    fp32_ppl = float(fp32_agg["ppl"])

    acc_full: dict[str, Any] = {"HF_fp32": {"metrics": fp32_agg}}
    acc_skip: dict[str, Any] = {}

    # 3a. llama.cpp GGUFs (BF16, Q4_0, Q4_0_embdq4, Q4_K_M)
    for mkey in ["llama_BF16", "llama_Q4_0", "llama_Q4_0_embdq4", "llama_Q4_K_M"]:
        mpath = gguf_map[mkey]
        parts = []
        per_p: dict[str, Any] = {}
        for ename, earr in eval_toks:
            tok_p = tmp_m / f"eval_{ename}.u32"
            log_p = tmp_m / "tmp_llama_logits.f32"
            _ = run_json_last_line(llama_helper, ["eval_seq", str(mpath), "8", str(tok_p), str(len(earr)), str(log_p), "decode1"])
            lq = np.fromfile(log_p, dtype=np.float32).reshape(len(earr), vocab)
            log_p.unlink(missing_ok=True)
            m = full_logit_metrics(lq, fp32_logits[ename], earr)
            parts.append(m)
            per_p[ename] = {"ppl": round(math.exp(m["sum_nll"] / m["n_pred_tokens"]), 4)}
        agg = agg_full_metrics(parts, fp32_ppl=fp32_ppl)
        acc_full[mkey] = {"metrics": agg, "per_passage": per_p}
        print(
            f"  [ACC LLAMA] {mkey:18s} | PPL={agg['ppl']:7.4f} (dPPL={agg['delta_ppl_vs_fp32']:+.4f}) | "
            f"KL={agg['mean_kl_vs_fp32']:.5f} | cos={agg['mean_logit_cos_vs_fp32']:.5f} | T1={agg['top1_agree_pct_vs_fp32']:6.2f}%",
            flush=True,
        )

    # 3b. Our nr_llm_runner.exe full-logit evaluations + same-body BF16 ceilings for skip comparisons
    our_full_eval_specs: list[tuple[str, Path, str, str, bool]] = [
        ("CPU_bf16+bf16",    pack_dir,    "bf16",        "bf16", False),
        ("pc_a0_fused+bf16", pack_dir,    "pc_a0_fused", "bf16", True),
        ("pc_a0_fused+int8", pack_dir,    "pc_a0_fused", "int8", False),
        ("auto+bf16",        pack_dir,    "auto",        "bf16", True),
        ("auto+int8",        pack_dir,    "auto",        "int8", False),
        ("pc_a1+bf16",       pack_a1_dir, "pc_a1",       "bf16", True),
    ]
    body_bf16_logits_cache: dict[str, dict[str, np.ndarray]] = {}

    for label, pdir, mode, lmh, cache_for_skip in our_full_eval_specs:
        parts = []
        per_p = {}
        eff_dram_list = []
        dn_skip_list = []
        up_skip_list = []
        if cache_for_skip:
            body_bf16_logits_cache[mode] = {}
        for ename, earr in eval_toks:
            tok_p = tmp_m / f"eval_{ename}.u32"
            log_p = tmp_m / "tmp_nr_logits.f32"
            r = run_json_last_line(nr_runner, [
                "eval_seq", str(pdir), mode, lmh, "8", str(tok_p), str(len(earr)), str(log_p), "none",
            ])
            lq = np.fromfile(log_p, dtype=np.float32).reshape(len(earr), vocab)
            log_p.unlink(missing_ok=True)
            if cache_for_skip:
                body_bf16_logits_cache[mode][ename] = lq
            m = full_logit_metrics(lq, fp32_logits[ename], earr)
            parts.append(m)
            per_p[ename] = {"ppl": round(math.exp(m["sum_nll"] / m["n_pred_tokens"]), 4)}
            eff_dram_list.append(float(r["total_eff_dram_mb"]))
            dn_skip_list.append(float(r["dn_skip_pct"]))
            up_skip_list.append(float(r["up_skip_pct"]))
        agg = agg_full_metrics(parts, fp32_ppl=fp32_ppl)
        acc_full[label] = {
            "metrics": agg,
            "per_passage": per_p,
            "mean_total_eff_dram_mb": round(statistics.mean(eff_dram_list), 2),
            "mean_up_skip_pct": round(statistics.mean(up_skip_list), 2),
            "mean_dn_skip_pct": round(statistics.mean(dn_skip_list), 2),
        }
        print(
            f"  [ACC OURS ] {label:18s} | PPL={agg['ppl']:7.4f} (dPPL={agg['delta_ppl_vs_fp32']:+.4f}) | "
            f"KL={agg['mean_kl_vs_fp32']:.5f} | cos={agg['mean_logit_cos_vs_fp32']:.5f} | T1={agg['top1_agree_pct_vs_fp32']:6.2f}% | "
            f"dn_skip={statistics.mean(dn_skip_list):.1f}%",
            flush=True,
        )

    # Sanity check: HF fp32 vs CPU_bf16 vs llama.cpp BF16 within < 0.01 PPL!
    cpu_bf16_ppl = float(acc_full["CPU_bf16+bf16"]["metrics"]["ppl"])
    llama_bf16_ppl = float(acc_full["llama_BF16"]["metrics"]["ppl"])
    bf16_sanity = {
        "hf_fp32_ppl": fp32_ppl,
        "cpu_bf16_ppl": cpu_bf16_ppl,
        "llama_bf16_ppl": llama_bf16_ppl,
        "abs_diff_cpu_bf16_vs_fp32": round(abs(cpu_bf16_ppl - fp32_ppl), 5),
        "abs_diff_llama_bf16_vs_fp32": round(abs(llama_bf16_ppl - fp32_ppl), 5),
        "abs_diff_cpu_vs_llama_bf16": round(abs(cpu_bf16_ppl - llama_bf16_ppl), 5),
        "all_within_0_01_ppl": bool(
            abs(cpu_bf16_ppl - fp32_ppl) < 0.01
            and abs(llama_bf16_ppl - fp32_ppl) < 0.01
            and abs(cpu_bf16_ppl - llama_bf16_ppl) < 0.01
        ),
    }
    print(f"  [BF16 SANITY] {bf16_sanity}", flush=True)

    # 3c. Our 2-Stage Sparse Skip-K LM-Head evaluations
    our_skip_specs: list[tuple[str, Path, str, str]] = [
        ("pc_a0_fused+skip512", pack_dir,    "pc_a0_fused", "skip512"),
        ("auto+skip512",        pack_dir,    "auto",        "skip512"),
        ("pc_a1+skip1024",      pack_a1_dir, "pc_a1",       "skip1024"),
    ]
    for label, pdir, mode, lmh in our_skip_specs:
        sparts = []
        eff_dram_list = []
        for ename, earr in eval_toks:
            tok_p = tmp_m / f"eval_{ename}.u32"
            log_p = tmp_m / "tmp_nr_skip_logits.f32"
            r = run_json_last_line(nr_runner, [
                "eval_seq", str(pdir), mode, lmh, "8", str(tok_p), str(len(earr)), str(log_p), "none",
            ])
            ls = np.fromfile(log_p, dtype=np.float32).reshape(len(earr), vocab)
            log_p.unlink(missing_ok=True)
            sparts.append(skip_logit_metrics(ls, body_bf16_logits_cache[mode][ename], fp32_logits[ename], earr))
            eff_dram_list.append(float(r["total_eff_dram_mb"]))
        sagg = agg_skip_metrics(sparts)
        acc_skip[label] = {
            "skip_metrics": sagg,
            "same_body_full_bf16_ceiling": acc_full[f"{mode}+bf16"]["metrics"],
            "mean_total_eff_dram_mb": round(statistics.mean(eff_dram_list), 2),
        }
        print(
            f"  [ACC SKIP ] {label:18s} | Top1_vs_BF16_LMH={sagg['top1_match_vs_full_bf16_lmh_pct']:6.2f}% "
            f"({sagg['top1_match_vs_full_bf16_lmh_count']}) | Top1_vs_fp32={sagg['top1_agree_pct_vs_fp32']:6.2f}% | "
            f"body_ceiling_PPL={acc_full[f'{mode}+bf16']['metrics']['ppl']:.4f}",
            flush=True,
        )

    # Free large fp32/bf16 logits before Event 4
    del body_bf16_logits_cache, fp32_logits
    gc.collect()

    # ==========================================================================
    # EVENT 4: 1C == 8C == 0.0 Bitwise Determinism + Real 4x48 Greedy Generation
    # ==========================================================================
    print(f"\n=== [{tag} EVENT 4] 1C == 8C == 0.0 Bitwise Determinism & 4x48 Greedy Generation ===", flush=True)

    # 4a. 1C == 8C Bitwise Determinism (Decode + Prefill on BOTH pc_a0_fused and auto)
    det_results: dict[str, Any] = {}
    det_tok_name, det_tok_arr = eval_toks[0]
    det_tok_path = tmp_m / f"eval_{det_tok_name}.u32"

    for mode in ("pc_a0_fused", "auto"):
        # Decode determinism
        h1_p = tmp_m / f"det_dec_{mode}_1c_h.f32"
        l1_p = tmp_m / f"det_dec_{mode}_1c_l.f32"
        h8_p = tmp_m / f"det_dec_{mode}_8c_h.f32"
        l8_p = tmp_m / f"det_dec_{mode}_8c_l.f32"
        _ = run_json_last_line(nr_runner, ["eval_seq", str(pack_dir), mode, "skip512", "1", str(det_tok_path), str(len(det_tok_arr)), str(l1_p), str(h1_p)])
        _ = run_json_last_line(nr_runner, ["eval_seq", str(pack_dir), mode, "skip512", "8", str(det_tok_path), str(len(det_tok_arr)), str(l8_p), str(h8_p)])
        h1 = np.fromfile(h1_p, dtype=np.float32)
        h8 = np.fromfile(h8_p, dtype=np.float32)
        l1 = np.fromfile(l1_p, dtype=np.float32)
        l8 = np.fromfile(l8_p, dtype=np.float32)
        for p in (h1_p, l1_p, h8_p, l8_p):
            p.unlink(missing_ok=True)
        h_bit_diffs = int(np.sum(h1.view(np.uint32) != h8.view(np.uint32)))
        l_bit_diffs = int(np.sum(l1.view(np.uint32) != l8.view(np.uint32)))
        h_max_abs = float(np.max(np.abs(h1 - h8)))
        l_max_abs = float(np.max(np.abs(l1 - l8)))

        # Prefill determinism (B=64)
        ph1_p = tmp_m / f"det_pf_{mode}_1c_h.f32"
        ph8_p = tmp_m / f"det_pf_{mode}_8c_h.f32"
        _ = run_json_last_line(nr_runner, ["bench_prefill", str(pack_dir), mode, "1", str(p64_path), "64", "0", "1", str(ph1_p)])
        _ = run_json_last_line(nr_runner, ["bench_prefill", str(pack_dir), mode, "8", str(p64_path), "64", "0", "1", str(ph8_p)])
        ph1 = np.fromfile(ph1_p, dtype=np.float32)
        ph8 = np.fromfile(ph8_p, dtype=np.float32)
        ph1_p.unlink(missing_ok=True)
        ph8_p.unlink(missing_ok=True)
        pf_bit_diffs = int(np.sum(ph1.view(np.uint32) != ph8.view(np.uint32)))
        pf_max_abs = float(np.max(np.abs(ph1 - ph8)))

        det_results[mode] = {
            "decode_hidden_bit_diffs": h_bit_diffs,
            "decode_hidden_max_abs_diff": h_max_abs,
            "decode_logits_bit_diffs": l_bit_diffs,
            "decode_logits_max_abs_diff": l_max_abs,
            "prefill_pp64_hidden_bit_diffs": pf_bit_diffs,
            "prefill_pp64_hidden_max_abs_diff": pf_max_abs,
            "pass_exact_zero_bit_diff": bool(h_bit_diffs == 0 and l_bit_diffs == 0 and pf_bit_diffs == 0),
        }
        print(
            f"  [DET 1C==8C] {mode:12s} | dec_hid_bits={h_bit_diffs} dec_log_bits={l_bit_diffs} "
            f"pf64_hid_bits={pf_bit_diffs} -> PASS={det_results[mode]['pass_exact_zero_bit_diff']}",
            flush=True,
        )

    # 4b. Real 4x48 Greedy Generation
    gen_results: dict[str, Any] = {"HF_fp32": fp32_gen}

    # llama.cpp generation (Q4_0, Q4_0_embdq4, Q4_K_M)
    for mkey in ["llama_Q4_0", "llama_Q4_0_embdq4", "llama_Q4_K_M"]:
        mpath = gguf_map[mkey]
        g_map: dict[str, Any] = {}
        ex_fp = 0
        tok_fp = 0
        loops = 0
        for pname, parr in prompt_toks:
            ptok_p = tmp_m / f"prompt_{pname}.u32"
            rg = run_json_last_line(llama_helper, ["generate", str(mpath), "8", str(ptok_p), str(len(parr)), str(GEN_MAX_NEW_TOKENS)])
            gids = [int(x) for x in rg["gen_tokens"]]
            gtext = tokenizer.decode(gids, skip_special_tokens=False)
            ex, pref, eq = compare_gen_tokens(gids, fp32_gen[pname]["token_ids"])
            rep = repetition_stats(gids)
            ex_fp += int(ex)
            tok_fp += eq
            loops += int(rep["has_loop"])
            g_map[pname] = {
                "token_ids": gids,
                "text": gtext,
                "exact_48_vs_fp32": ex,
                "prefix_match_vs_fp32": pref,
                "n_match_vs_fp32": eq,
                "repetition": rep,
            }
        gen_results[mkey] = {
            "exact_vs_fp32": f"{ex_fp}/4 ({tok_fp}/{4*GEN_MAX_NEW_TOKENS})",
            "n_prompts_with_loop": loops,
            "prompts": g_map,
        }
        print(f"  [GEN LLAMA] {mkey:18s} | vs_fp32={ex_fp}/4 ({tok_fp}/192) | loops={loops}/4", flush=True)

    # Our nr_llm_runner generation: same-body BF16 ceiling vs Skip-K
    our_gen_pairs: list[tuple[str, str, Path, str, str]] = [
        ("pc_a0_fused+bf16", "pc_a0_fused+skip512", pack_dir,    "pc_a0_fused", "skip512"),
        ("auto+bf16",        "auto+skip512",        pack_dir,    "auto",        "skip512"),
        ("pc_a1+bf16",       "pc_a1+skip1024",      pack_a1_dir, "pc_a1",       "skip1024"),
    ]
    for ceil_label, skip_label, pdir, mode, skip_lmh in our_gen_pairs:
        ceil_map: dict[str, Any] = {}
        skip_map: dict[str, Any] = {}
        c_ex_fp = c_tok_fp = c_loops = 0
        s_ex_fp = s_tok_fp = s_loops = 0
        s_ex_ceil = s_tok_ceil = 0

        for pname, parr in prompt_toks:
            ptok_p = tmp_m / f"prompt_{pname}.u32"
            rc = run_json_last_line(nr_runner, [
                "generate", str(pdir), mode, "bf16", "8", str(ptok_p), str(len(parr)), str(GEN_MAX_NEW_TOKENS), "none",
            ])
            rs = run_json_last_line(nr_runner, [
                "generate", str(pdir), mode, skip_lmh, "8", str(ptok_p), str(len(parr)), str(GEN_MAX_NEW_TOKENS), "none",
            ])
            cids = [int(x) for x in rc["gen_tokens"]]
            sids = [int(x) for x in rs["gen_tokens"]]
            ctext = tokenizer.decode(cids, skip_special_tokens=False)
            stext = tokenizer.decode(sids, skip_special_tokens=False)

            ex_cf, pref_cf, eq_cf = compare_gen_tokens(cids, fp32_gen[pname]["token_ids"])
            ex_sf, pref_sf, eq_sf = compare_gen_tokens(sids, fp32_gen[pname]["token_ids"])
            ex_sc, pref_sc, eq_sc = compare_gen_tokens(sids, cids)
            rep_c = repetition_stats(cids)
            rep_s = repetition_stats(sids)

            c_ex_fp += int(ex_cf); c_tok_fp += eq_cf; c_loops += int(rep_c["has_loop"])
            s_ex_fp += int(ex_sf); s_tok_fp += eq_sf; s_loops += int(rep_s["has_loop"])
            s_ex_ceil += int(ex_sc); s_tok_ceil += eq_sc

            ceil_map[pname] = {
                "token_ids": cids, "text": ctext,
                "exact_48_vs_fp32": ex_cf, "prefix_match_vs_fp32": pref_cf, "n_match_vs_fp32": eq_cf,
                "repetition": rep_c,
            }
            skip_map[pname] = {
                "token_ids": sids, "text": stext,
                "exact_48_vs_fp32": ex_sf, "prefix_match_vs_fp32": pref_sf, "n_match_vs_fp32": eq_sf,
                "exact_48_vs_same_body_bf16": ex_sc, "prefix_match_vs_same_body_bf16": pref_sc, "n_match_vs_same_body_bf16": eq_sc,
                "repetition": rep_s,
            }

        gen_results[ceil_label] = {
            "exact_vs_fp32": f"{c_ex_fp}/4 ({c_tok_fp}/{4*GEN_MAX_NEW_TOKENS})",
            "n_prompts_with_loop": c_loops,
            "prompts": ceil_map,
        }
        gen_results[skip_label] = {
            "exact_vs_fp32": f"{s_ex_fp}/4 ({s_tok_fp}/{4*GEN_MAX_NEW_TOKENS})",
            "exact_vs_same_body_bf16": f"{s_ex_ceil}/4 ({s_tok_ceil}/{4*GEN_MAX_NEW_TOKENS})",
            "exact_4of4_192of192_vs_bf16": bool(s_ex_ceil == 4 and s_tok_ceil == 4 * GEN_MAX_NEW_TOKENS),
            "n_prompts_with_loop": s_loops,
            "prompts": skip_map,
        }
        print(
            f"  [GEN OURS ] {skip_label:18s} | vs_same_body_BF16={s_ex_ceil}/4 ({s_tok_ceil}/192) | "
            f"vs_fp32={s_ex_fp}/4 ({s_tok_fp}/192) | loops={s_loops}/4",
            flush=True,
        )

    return {
        "model_id": model_id,
        "compile_manifest": manifest,
        "pack_zero_dup_audit": pack_audit,
        "a1_pack_compile_seconds": a1_manifest.get("compile_seconds"),
        "gguf_inspection": gguf_info,
        "llama_thread_sweep": {
            "decode_d64_tg32": sweep_decode,
            "prefill_pp64": sweep_prefill,
            "best_threads_decode": best_t_decode,
            "best_threads_prefill": best_t_prefill,
        },
        "event1_decode_speed": event1,
        "event2_prefill_speed": event2,
        "event3_accuracy": {
            "bf16_sanity": bf16_sanity,
            "full_logit": acc_full,
            "skip_lmhead": acc_skip,
        },
        "event4_determinism_and_generation": {
            "bitwise_determinism_1c_vs_8c": det_results,
            "greedy_4x48_generation": gen_results,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Step 3-C Wave 2 Proof 2: Real-Silicon 0.5B & 1.5B LLM Showdown")
    ap.add_argument("--llamacpp-dir", type=Path, required=True, help="Directory with official llama.cpp b13810 bin/, gguf-py/, models/")
    ap.add_argument("--packs-dir", type=Path, default=COMPILER_ROOT / "build" / "step3c_llm_packs")
    ap.add_argument("--gguf-15b-dir", type=Path, default=COMPILER_ROOT / "build" / "llamacpp_15b")
    ap.add_argument("--out-json", type=Path, default=REPO_ROOT / "results" / "bench_llms.json")
    ap.add_argument("--models", type=str, default="0.5b,1.5b", help="Comma-separated models to benchmark: 0.5b,1.5b")
    ap.add_argument("--runs", type=int, default=5, help="Timed runs per speed event")
    args = ap.parse_args()

    t0 = time.perf_counter()
    overlap_report = verify_zero_corpus_overlap()
    print(f"[Zero-Overlap Check] PASS: {overlap_report}", flush=True)

    llama_bin_dir = args.llamacpp_dir / "bin"
    gguf_py_dir = args.llamacpp_dir / "gguf-py"
    gguf_05b_dir = args.llamacpp_dir / "models"
    nr_runner = get_runtime_paths("win64")["cli_path"]
    assert nr_runner.exists(), f"Missing nr_llm_runner: {nr_runner}"
    for bname in ("llama-bench.exe", "llama_eval_helper.exe"):
        assert (llama_bin_dir / bname).exists(), f"Missing llama.cpp binary: {llama_bin_dir / bname}"

    nr_info = run_json_last_line(nr_runner, ["info"])
    p_ver = run_cmd([str(llama_bin_dir / "llama-bench.exe"), "--version"])
    llama_ver = (p_ver.stdout + "\n" + p_ver.stderr).strip()

    tmp_dir = args.packs_dir / "_bench_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)

    selected = [m.strip().lower() for m in args.models.split(",") if m.strip()]
    results: dict[str, Any] = {
        "benchmark": "Step 3-C Wave 2 Proof 2 — Standalone Compiler vs Official llama.cpp b13810 (0.5B & Unseen 1.5B)",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "logical_cpus": os.cpu_count(),
            "physical_cores": get_physical_cores(),
            "nr_runner_info": nr_info,
            "llama_cpp_version": llama_ver,
        },
        "zero_overlap_verification": overlap_report,
        "models": {},
    }

    # Merge existing models if running incrementally
    if args.out_json.exists() and len(selected) == 1:
        try:
            prev = json.loads(args.out_json.read_text(encoding="utf-8"))
            if isinstance(prev.get("models"), dict):
                results["models"].update(prev["models"])
        except Exception:
            pass

    if "0.5b" in selected:
        gguf_05b_map = {
            "llama_BF16":        gguf_05b_dir / "qwen25_05b_bf16.gguf",
            "llama_Q4_0":        gguf_05b_dir / "qwen25_05b_q4_0.gguf",
            "llama_Q4_0_embdq4": gguf_05b_dir / "qwen25_05b_q4_0_embdq4.gguf",
            "llama_Q4_K_M":      gguf_05b_dir / "qwen25_05b_q4_k_m.gguf",
        }
        results["models"]["qwen25_05b"] = benchmark_one_model(
            tag="qwen25_05b",
            model_id="Qwen/Qwen2.5-0.5B",
            pack_dir=args.packs_dir / "qwen25_05b",
            pack_a1_dir=args.packs_dir / "qwen25_05b_a1",
            gguf_map=gguf_05b_map,
            llama_bin_dir=llama_bin_dir,
            gguf_py_dir=gguf_py_dir,
            nr_runner=nr_runner,
            tmp_dir=tmp_dir,
            n_runs_speed=args.runs,
        )
        args.out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    if "1.5b" in selected:
        gguf_15b_map = {
            "llama_BF16":        args.gguf_15b_dir / "qwen25_15b_bf16.gguf",
            "llama_Q4_0":        args.gguf_15b_dir / "qwen25_15b_q4_0.gguf",
            "llama_Q4_0_embdq4": args.gguf_15b_dir / "qwen25_15b_q4_0_embdq4.gguf",
            "llama_Q4_K_M":      args.gguf_15b_dir / "qwen25_15b_q4_k_m.gguf",
        }
        results["models"]["qwen25_15b"] = benchmark_one_model(
            tag="qwen25_15b",
            model_id="Qwen/Qwen2.5-1.5B",
            pack_dir=args.packs_dir / "qwen25_15b",
            pack_a1_dir=args.packs_dir / "qwen25_15b_a1",
            gguf_map=gguf_15b_map,
            llama_bin_dir=llama_bin_dir,
            gguf_py_dir=gguf_py_dir,
            nr_runner=nr_runner,
            tmp_dir=tmp_dir,
            n_runs_speed=args.runs,
        )

    results["total_benchmark_seconds"] = round(time.perf_counter() - t0, 2)
    args.out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"\n[DONE] Saved complete Proof 2 results -> {args.out_json} ({results['total_benchmark_seconds']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
