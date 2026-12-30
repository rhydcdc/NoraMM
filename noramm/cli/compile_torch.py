"""
1-Command PyTorch Model Compiler & Benchmark CLI.

Demonstrates drop-in `compile_torch_model()` on arbitrary PyTorch architectures:
  - `--demo mlp`    : 3-layer MLP with non-128 dimensions
  - `--demo swiglu` : SwiGLU FFN verifying automatic `CompiledSwiGLUPair` (`fused_nta`) fusion
  - `--demo vit`    : Tiny Vision Transformer block (QKV + proj + MLP, 3D tensors `(B, S, D)`)
  - `--demo ssm`    : Banded/SSM state-space mixing layer (auto-routed to S6 lossless `n23`/`n21`!)
  - `--demo all`    : Run all 4 demos
  - `--hf-whisper <model_id>` : Compile encoder/decoder `nn.Linear` layers of any HF Whisper model
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..runtime.py_bridge import get_num_threads, set_num_threads
from ..runtime.torch_module import compile_torch_model


class DemoMLP(nn.Module):
    def __init__(self, d_in: int = 300, d_hid: int = 512, d_out: int = 197) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hid)
        self.fc2 = nn.Linear(d_hid, d_hid)
        self.fc3 = nn.Linear(d_hid, d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.fc1(x))
        x = F.gelu(self.fc2(x))
        return self.fc3(x)


class DemoSwiGLUFFN(nn.Module):
    def __init__(self, hidden: int = 256, inter: int = 640) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class DemoTinyViTBlock(nn.Module):
    def __init__(self, dim: int = 256, n_heads: int = 4, mlp_ratio: int = 3) -> None:
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * mlp_ratio)
        self.fc2 = nn.Linear(dim * mlp_ratio, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, S, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = F.scaled_dot_product_attention(q, k, v)
        x = x + self.proj(attn.transpose(1, 2).reshape(B, S, D))
        x = x + self.fc2(F.gelu(self.fc1(self.norm2(x))))
        return x


class DemoSSMLayer(nn.Module):
    def __init__(self, dim: int = 128) -> None:
        super().__init__()
        self.mix = nn.Linear(dim, dim, bias=False)
        # Initialize as banded exponential decay SSM operator (routes to S6 lossless n23/n21!)
        idx = np.arange(dim)
        W = np.where(np.abs(idx[:, None] - idx[None, :]) <= 4, np.exp(-0.4 * np.abs(idx[:, None] - idx[None, :])), 0.0).astype(np.float32)
        with torch.no_grad():
            self.mix.weight.copy_(torch.from_numpy(W))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mix(x)


def _eval_demo(name: str, mod: nn.Module, x_b1: torch.Tensor, x_bb: torch.Tensor, iters: int = 15) -> dict[str, Any]:
    mod.eval()
    t0 = time.perf_counter()
    c_mod = compile_torch_model(mod, fuse_swiglu=True)
    comp_ms = (time.perf_counter() - t0) * 1000.0

    with torch.no_grad():
        ref1 = mod(x_b1)
        out1 = c_mod(x_b1)
        refb = mod(x_bb)
        outb = c_mod(x_bb)

        rel1 = float((out1 - ref1).norm() / (ref1.norm() + 1e-12))
        relb = float((outb - refb).norm() / (refb.norm() + 1e-12))
        cos1 = float(F.cosine_similarity(out1.reshape(-1), ref1.reshape(-1), dim=0))
        cosb = float(F.cosine_similarity(outb.reshape(-1), refb.reshape(-1), dim=0))

        # Benchmark PyTorch vs Compiled on batch=1 and batch>1
        for _ in range(3):
            _ = mod(x_b1)
            _ = c_mod(x_b1)
        t_pt = time.perf_counter()
        for _ in range(iters):
            _ = mod(x_b1)
        pt_us = (time.perf_counter() - t_pt) * 1e6 / iters

        t_nr = time.perf_counter()
        for _ in range(iters):
            _ = c_mod(x_b1)
        nr_us = (time.perf_counter() - t_nr) * 1e6 / iters

    rep = c_mod.nr_compile_report
    return {
        "demo": name,
        "n_linear_compiled": rep["n_linear_compiled"],
        "n_swiglu_fused": rep["n_swiglu_fused"],
        "compression_ratio": rep["compression_ratio"],
        "compile_ms": round(comp_ms, 2),
        "rel_l2_b1": round(rel1, 6),
        "rel_l2_batch": round(relb, 6),
        "cos_b1": round(cos1, 6),
        "cos_batch": round(cosb, 6),
        "torch_b1_us": round(pt_us, 1),
        "compiled_b1_us": round(nr_us, 1),
        "kernels": [l["kernel_id"] for l in rep["layers"]],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Compile & benchmark arbitrary PyTorch nn.Module models.")
    ap.add_argument("--demo", choices=["mlp", "swiglu", "vit", "ssm", "all"], default="all")
    ap.add_argument("--hf-whisper", type=str, default=None, help="Optional HF Whisper model ID to compile")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    if args.threads > 0:
        set_num_threads(args.threads)

    torch.manual_seed(2026)
    results: list[dict[str, Any]] = []

    if args.hf_whisper:
        from transformers import WhisperModel

        wmod = WhisperModel.from_pretrained(args.hf_whisper).eval()
        enc = wmod.encoder
        t0 = time.perf_counter()
        c_enc = compile_torch_model(enc, fuse_swiglu=True)
        comp_ms = (time.perf_counter() - t0) * 1000.0
        feats = torch.randn(1, wmod.config.num_mel_bins, 3000)
        with torch.no_grad():
            ref = enc(feats).last_hidden_state
            out = c_enc(feats).last_hidden_state
        rep = c_enc.nr_compile_report
        results.append({
            "demo": f"whisper:{args.hf_whisper}",
            "n_linear_compiled": rep["n_linear_compiled"],
            "n_swiglu_fused": rep["n_swiglu_fused"],
            "compression_ratio": rep["compression_ratio"],
            "compile_ms": round(comp_ms, 2),
            "cos_b1": round(float(F.cosine_similarity(out.reshape(-1), ref.reshape(-1), dim=0)), 6),
        })
    else:
        demos = ["mlp", "swiglu", "vit", "ssm"] if args.demo == "all" else [args.demo]
        for d in demos:
            if d == "mlp":
                results.append(_eval_demo("mlp", DemoMLP(), torch.randn(1, 300), torch.randn(16, 300), args.iters))
            elif d == "swiglu":
                results.append(_eval_demo("swiglu", DemoSwiGLUFFN(), torch.randn(1, 256), torch.randn(16, 256), args.iters))
            elif d == "vit":
                results.append(_eval_demo("vit", DemoTinyViTBlock(), torch.randn(1, 8, 256), torch.randn(4, 16, 256), args.iters))
            elif d == "ssm":
                results.append(_eval_demo("ssm", DemoSSMLayer(), torch.randn(1, 128), torch.randn(16, 128), args.iters))

    if args.json:
        print(json.dumps({"threads": get_num_threads(), "results": results}, indent=2))
    else:
        print(f"CPU Non-Restoring PyTorch Drop-In Compiler (threads={get_num_threads()})")
        for r in results:
            print(
                f"  {r['demo']:<12} linears={r['n_linear_compiled']:<2} fused_swiglu={r['n_swiglu_fused']} "
                f"ratio={r['compression_ratio']:.2f}x cos(b1)={r.get('cos_b1', 0):.5f} "
                f"cos(B)={r.get('cos_batch', 0):.5f} kernels={r.get('kernels', [])}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
