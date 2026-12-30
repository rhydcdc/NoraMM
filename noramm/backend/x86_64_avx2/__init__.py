"""Active Production Backend: x86-64 AVX2 + FMA3 + F16C (Dual Win64 & Linux SysV ABI)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..base import Backend, BackendRegistry
from .builder import build_and_audit_stage1
from .classical_s6 import CLASSICAL_S6_KERNELS, emit_classical_s6
from .gemm_emitters import PRODUCTION_GEMM_KERNELS, emit_all_gemm_kernels
from .gemv_emitters import (
    BASELINE_GEMV_KERNELS,
    PRODUCTION_GEMV_KERNELS,
    emit_all_gemv_kernels,
)


@BackendRegistry.register
class X86_64Avx2Backend(Backend):
    name = "x86_64_avx2"
    arch = "x86_64"
    supported_isa = ("avx2", "fma")
    supported_abis = ("win64", "sysv")
    implemented = True
    priority = 100

    def emit_gemv_suite(self, abi: str = "win64", pf_dist: int = 3584) -> dict[str, str]:
        return emit_all_gemv_kernels(abi=abi, pf_dist=pf_dist)

    def emit_gemm_suite(self, abi: str = "win64") -> dict[str, str]:
        return emit_all_gemm_kernels(abi=abi)

    def emit_classical_kernel(
        self,
        kernel_id: str,
        W: np.ndarray,
        symbol: str = "nr_s6_kernel",
        abi: str = "win64",
        **kwargs: Any,
    ) -> tuple[str, dict[str, Any]]:
        return emit_classical_s6(kernel_id, W, symbol=symbol, abi=abi, **kwargs)

    def audit_all(self, out_dir: Path | None = None, pf_dist: int = 3584) -> dict[str, Any]:
        return build_and_audit_stage1(out_dir=out_dir, pf_dist=pf_dist, include_classical_s6=True)


__all__ = [
    "X86_64Avx2Backend",
    "PRODUCTION_GEMV_KERNELS",
    "BASELINE_GEMV_KERNELS",
    "PRODUCTION_GEMM_KERNELS",
    "CLASSICAL_S6_KERNELS",
    "build_and_audit_stage1",
]
