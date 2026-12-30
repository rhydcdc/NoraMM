"""
PyTorch Drop-In Module Bridge (`CompiledLinear`, `CompiledSwiGLUPair`, `compile_torch_model`).

Walks any PyTorch `nn.Module`:
  - Automatically detects SwiGLU / GeGLU `gate_proj` + `up_proj` pairs and fuses them
    into a single-pass zero-duplicate `CompiledSwiGLUPair` (`fused_nta` for BOTH
    batch==1 GEMV and batch>1 GEMM!) + compiles `down_proj` with `role="ffn_down"`.
  - Replaces every remaining `nn.Linear` with `CompiledLinear`, preserving exact
    input/output shapes (1D/2D/3D/ND) and tensor dtypes (fp32/fp16/bf16).
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .py_bridge import (
    CompiledFusedPair,
    CompiledMatrix,
    compile_fused_swiglu_pair,
    compile_matrix,
)


class CompiledLinear(nn.Module):
    """Drop-in replacement for `torch.nn.Linear` backed by our non-restoring AVX2 compiler."""

    def __init__(self, compiled: CompiledMatrix) -> None:
        super().__init__()
        self.compiled = compiled
        self.in_features = compiled.orig_n
        self.out_features = compiled.orig_m

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        name: str = "linear",
        X_cal: np.ndarray | torch.Tensor | None = None,
        role: str = "auto",
        force_method: str | None = None,
        rot_mode: str = "hh1_wd1",
    ) -> "CompiledLinear":
        cm = compile_matrix(
            linear.weight.detach(),
            bias=linear.bias.detach() if linear.bias is not None else None,
            X_cal=X_cal,
            name=name,
            role=role,
            force_method=force_method,
            rot_mode=rot_mode,
        )
        return cls(cm)

    @property
    def info(self) -> dict[str, Any]:
        return self.compiled.info

    @property
    def audit_report(self) -> dict[str, Any]:
        return self.compiled.audit_report

    @property
    def compression_ratio(self) -> float:
        return self.compiled.compression_ratio

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.compiled(x)

    def extra_repr(self) -> str:
        inf = self.compiled.info
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"kernel={inf['kernel_id']}, branch={inf['branch']}, "
            f"ratio={self.compression_ratio:.2f}x"
        )


class CompiledSwiGLUPair(nn.Module):
    """
    Drop-in fused `(gate_proj, up_proj)` pair backed by ONE A-4a `fused_nta` slab
    (0 B duplicate weight storage for both `batch==1` GEMV and `batch>1` GEMM).
    Computes `act(gate_proj(x)) * up_proj(x)` in a single pass over X.
    """

    def __init__(self, compiled_pair: CompiledFusedPair, activation: str = "silu") -> None:
        super().__init__()
        self.compiled_pair = compiled_pair
        self.in_features = compiled_pair.orig_n
        self.out_features = compiled_pair.orig_m
        self.activation = activation.lower()

    @classmethod
    def from_linears(
        cls,
        gate_proj: nn.Linear,
        up_proj: nn.Linear,
        *,
        gate_name: str = "gate_proj",
        up_name: str = "up_proj",
        activation: str = "silu",
        rot_mode: str = "hh1_wd1",
    ) -> "CompiledSwiGLUPair":
        act = activation.lower()
        pair = compile_fused_swiglu_pair(
            gate_proj.weight.detach(),
            up_proj.weight.detach(),
            bias_gate=gate_proj.bias.detach() if gate_proj.bias is not None else None,
            bias_up=up_proj.bias.detach() if up_proj.bias is not None else None,
            gate_name=gate_name,
            up_name=up_name,
            activation=act,
            rot_mode=rot_mode,
            do_swiglu=(act == "silu"),
        )
        return cls(pair, activation=act)

    @property
    def info(self) -> dict[str, Any]:
        return self.compiled_pair.info

    @property
    def compression_ratio(self) -> float:
        return self.compiled_pair.compression_ratio

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.activation == "silu":
            return self.compiled_pair(x, do_swiglu=True)
        gate, up = self.compiled_pair(x, do_swiglu=False)
        if self.activation in ("gelu", "gelu_pytorch_tanh", "geglu"):
            return F.gelu(gate) * up
        if self.activation == "relu":
            return F.relu(gate) * up
        return F.silu(gate) * up

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"act={self.activation}, kernel=fused_wgate_wup_nf4_u8rel_4row, "
            f"ratio={self.compression_ratio:.2f}x"
        )


class CompiledSwiGLUFFN(nn.Module):
    """Compiled gated FFN block: `down_proj(CompiledSwiGLUPair(x))`."""

    def __init__(self, fused_gate_up: CompiledSwiGLUPair, down_proj: CompiledLinear) -> None:
        super().__init__()
        self.fused_gate_up = fused_gate_up
        self.down_proj = down_proj

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.fused_gate_up(x))


def _detect_swiglu_activation(mod: nn.Module) -> str | None:
    """Detect whether an FFN module uses SiLU/GeLU/ReLU gated activation."""
    act = getattr(mod, "act_fn", None) or getattr(mod, "activation_fn", None) or getattr(mod, "act", None)
    if act is None:
        # Check common class names or default SwiGLU when gate_proj + up_proj + down_proj exist
        cls_name = type(mod).__name__.lower()
        if "geglu" in cls_name or "gelu" in cls_name:
            return "gelu"
        return "silu"
    if isinstance(act, nn.SiLU) or getattr(act, "__name__", "") == "silu":
        return "silu"
    if isinstance(act, nn.GELU) or "gelu" in type(act).__name__.lower() or "gelu" in getattr(act, "__name__", "").lower():
        return "gelu"
    if isinstance(act, nn.ReLU) or getattr(act, "__name__", "") == "relu":
        return "relu"
    return None


def _is_fusable_gated_ffn(mod: nn.Module) -> tuple[bool, str]:
    """Return (True, activation) if `mod` is a standard (gate_proj, up_proj, down_proj) gated FFN."""
    gate = getattr(mod, "gate_proj", None)
    up = getattr(mod, "up_proj", None)
    down = getattr(mod, "down_proj", None)
    if not (isinstance(gate, nn.Linear) and isinstance(up, nn.Linear) and isinstance(down, nn.Linear)):
        return False, ""
    if gate.weight.shape != up.weight.shape:
        return False, ""
    if down.in_features != gate.out_features:
        return False, ""
    # Ensure no unexpected extra nn.Linear children inside the block
    linear_children = [n for n, c in mod.named_children() if isinstance(c, nn.Linear)]
    if set(linear_children) != {"gate_proj", "up_proj", "down_proj"}:
        return False, ""
    act = _detect_swiglu_activation(mod)
    if act is None:
        return False, ""
    return True, act


def compile_torch_model(
    model: nn.Module,
    *,
    X_cal_hooks: dict[str, Any] | None = None,
    fuse_swiglu: bool = True,
    rot_mode: str = "hh1_wd1",
    force_method: str | None = None,
    inplace: bool = False,
    skip_modules: set[str] | None = None,
) -> nn.Module:
    """
    Walk ANY PyTorch `nn.Module` and compile every `nn.Linear` (and SwiGLU/GeGLU FFN
    `gate_proj` + `up_proj` pairs when `fuse_swiglu=True`) into non-restoring AVX2 kernels.

    Attaches `compiled_model.nr_compile_report` summarizing every compiled layer,
    fusion count, and aggregate compression ratio.
    """
    target = model if inplace else copy.deepcopy(model)
    target.eval()
    cal_map = X_cal_hooks or {}
    skip = skip_modules or set()

    report_layers: list[dict[str, Any]] = []
    n_linear_compiled = 0
    n_swiglu_fused = 0
    total_orig_bytes = 0
    total_comp_bytes = 0

    def _walk(parent: nn.Module, prefix: str) -> None:
        nonlocal n_linear_compiled, n_swiglu_fused, total_orig_bytes, total_comp_bytes
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if full_name in skip:
                continue

            # 1. Detect SwiGLU/GeGLU FFN block for fused_nta pair compilation
            if fuse_swiglu and force_method is None:
                ok_fuse, act = _is_fusable_gated_ffn(child)
                if ok_fuse:
                    fused_pair = CompiledSwiGLUPair.from_linears(
                        child.gate_proj,  # type: ignore[arg-type]
                        child.up_proj,    # type: ignore[arg-type]
                        gate_name=f"{full_name}.gate_proj",
                        up_name=f"{full_name}.up_proj",
                        activation=act,
                        rot_mode=rot_mode,
                    )
                    down_compiled = CompiledLinear.from_linear(
                        child.down_proj,  # type: ignore[arg-type]
                        name=f"{full_name}.down_proj",
                        X_cal=cal_map.get(f"{full_name}.down_proj"),
                        role="ffn_down",
                        rot_mode=rot_mode,
                    )
                    setattr(parent, child_name, CompiledSwiGLUFFN(fused_pair, down_compiled))
                    n_swiglu_fused += 1
                    n_linear_compiled += 1
                    total_orig_bytes += fused_pair.compiled_pair.orig_bytes + down_compiled.compiled.orig_bytes
                    total_comp_bytes += fused_pair.compiled_pair.compiled_bytes + down_compiled.compiled.compiled_bytes
                    report_layers.append({"module": f"{full_name}.fused_gate_up", **fused_pair.info})
                    report_layers.append({"module": f"{full_name}.down_proj", **down_compiled.info})
                    continue

            # 2. Replace standalone nn.Linear
            if isinstance(child, nn.Linear):
                role = "auto"
                if child_name == "down_proj":
                    role = "ffn_down"
                elif child_name == "lm_head" and child.out_features >= 16384:
                    role = "lm_head"
                cl = CompiledLinear.from_linear(
                    child,
                    name=full_name,
                    X_cal=cal_map.get(full_name),
                    role=role,
                    force_method=force_method,
                    rot_mode=rot_mode,
                )
                setattr(parent, child_name, cl)
                n_linear_compiled += 1
                total_orig_bytes += cl.compiled.orig_bytes
                total_comp_bytes += cl.compiled.compiled_bytes
                report_layers.append({"module": full_name, **cl.info})
                continue

            # 3. Recurse
            _walk(child, full_name)

    # Top-level single-module edge cases
    if isinstance(target, nn.Linear):
        cl = CompiledLinear.from_linear(
            target, name="root", X_cal=cal_map.get("root"),
            force_method=force_method, rot_mode=rot_mode,
        )
        cl.nr_compile_report = {
            "n_linear_compiled": 1,
            "n_swiglu_fused": 0,
            "total_orig_bytes": cl.compiled.orig_bytes,
            "total_compiled_bytes": cl.compiled.compiled_bytes,
            "compression_ratio": cl.compression_ratio,
            "layers": [{"module": "root", **cl.info}],
        }
        return cl

    if fuse_swiglu and force_method is None:
        ok_fuse, act = _is_fusable_gated_ffn(target)
        if ok_fuse:
            fused_pair = CompiledSwiGLUPair.from_linears(
                target.gate_proj, target.up_proj,  # type: ignore[arg-type]
                gate_name="gate_proj", up_name="up_proj",
                activation=act, rot_mode=rot_mode,
            )
            down_compiled = CompiledLinear.from_linear(
                target.down_proj, name="down_proj",  # type: ignore[arg-type]
                X_cal=cal_map.get("down_proj"), role="ffn_down", rot_mode=rot_mode,
            )
            out_mod = CompiledSwiGLUFFN(fused_pair, down_compiled)
            orig_b = fused_pair.compiled_pair.orig_bytes + down_compiled.compiled.orig_bytes
            comp_b = fused_pair.compiled_pair.compiled_bytes + down_compiled.compiled.compiled_bytes
            out_mod.nr_compile_report = {
                "n_linear_compiled": 1,
                "n_swiglu_fused": 1,
                "total_orig_bytes": orig_b,
                "total_compiled_bytes": comp_b,
                "compression_ratio": round(orig_b / max(1, comp_b), 3),
                "layers": [
                    {"module": "fused_gate_up", **fused_pair.info},
                    {"module": "down_proj", **down_compiled.info},
                ],
            }
            return out_mod

    _walk(target, "")
    target.nr_compile_report = {
        "n_linear_compiled": n_linear_compiled,
        "n_swiglu_fused": n_swiglu_fused,
        "total_orig_bytes": total_orig_bytes,
        "total_compiled_bytes": total_comp_bytes,
        "compression_ratio": round(total_orig_bytes / max(1, total_comp_bytes), 3),
        "layers": report_layers,
    }
    return target
