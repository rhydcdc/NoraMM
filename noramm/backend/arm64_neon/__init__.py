"""
Future Plugin Slot: ARM64 (AArch64) NEON + DotProd Backend.

Registers cleanly in BackendRegistry with architectural hook specifications for:
  - ARMv8.2-A DotProd (`sdot` / `udot` 4-way int8/uint8 dot products)
  - NEON `tbl` / `tbx` 16-byte register LUT lookup for NF4/NF3 zero-restoration unpack
  - NEON `fmla` 4-wide FP32 FMA and `aapcs64` calling convention
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..base import Backend, BackendRegistry


@BackendRegistry.register
class Arm64NeonBackend(Backend):
    name = "arm64_neon"
    arch = "arm64"
    supported_isa = ("neon",)
    supported_abis = ("aapcs64",)
    implemented = False
    priority = 100

    planned_hooks = {
        "neon_sdot": "sdot / udot v.4s, v.16b, v.16b (16 int8 MACs/insn)",
        "neon_tbl": "tbl v.16b, {v_lut.16b}, v_idx.16b (NF4/NF3 register-only LUT unpack)",
        "neon_fmla": "fmla v.4s, v.4s, v.s[lane] (W_down & classical structured FMA)",
        "abi": "AAPCS64 (x0..x7 args, d8..d15 callee-saved, no vzeroupper required)",
    }

    def emit_gemv_suite(self, abi: str = "aapcs64", pf_dist: int = 3584) -> dict[str, str]:
        raise NotImplementedError(
            "arm64_neon backend is a future plugin slot (planned hooks: "
            + ", ".join(self.planned_hooks.keys())
            + ")."
        )

    def emit_gemm_suite(self, abi: str = "aapcs64") -> dict[str, str]:
        raise NotImplementedError("arm64_neon GEMM suite is reserved for future ARM64 support.")

    def emit_classical_kernel(
        self,
        kernel_id: str,
        W: np.ndarray,
        symbol: str = "nr_s6_kernel",
        abi: str = "aapcs64",
        **kwargs: Any,
    ) -> tuple[str, dict[str, Any]]:
        raise NotImplementedError("arm64_neon classical S6 emitters are reserved for future ARM64 support.")

    def audit_all(self, out_dir: Path | None = None, pf_dist: int = 3584) -> dict[str, Any]:
        return {
            "backend": self.name,
            "implemented": self.implemented,
            "status": "plugin_slot_future",
            "planned_hooks": self.planned_hooks,
        }


__all__ = ["Arm64NeonBackend"]
