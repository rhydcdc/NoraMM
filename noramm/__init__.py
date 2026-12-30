"""NoraMM — Standalone CPU Non-Restoring Assembly Matrix-Multiplication Compiler."""

from __future__ import annotations

from pathlib import Path

COMPILER_ROOT = Path(__file__).resolve().parent
BUILD_DIR = COMPILER_ROOT / "build"
RUNTIME_DIR = COMPILER_ROOT / "runtime"

__version__ = "1.0.0"

from .runtime.py_bridge import (  # noqa: E402
    CompiledFusedPair,
    CompiledMatrix,
    build_runtime,
    compile_fused_swiglu_pair,
    compile_matrix,
    get_num_threads,
    get_physical_cores,
    set_num_threads,
)


def compile_torch_model(*args, **kwargs):
    """Drop-in PyTorch nn.Module compiler (lazy import so NumPy-only users do not require torch)."""
    from .runtime.torch_module import compile_torch_model as _impl

    return _impl(*args, **kwargs)


__all__ = [
    "COMPILER_ROOT",
    "BUILD_DIR",
    "RUNTIME_DIR",
    "__version__",
    "CompiledMatrix",
    "CompiledFusedPair",
    "compile_matrix",
    "compile_fused_swiglu_pair",
    "compile_torch_model",
    "build_runtime",
    "set_num_threads",
    "get_num_threads",
    "get_physical_cores",
]
