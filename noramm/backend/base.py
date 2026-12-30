"""Hardware backend ABC and dynamic BackendRegistry auto-selecting from HardwareProfile."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np

from ..core.hw_profile import HardwareProfile


class Backend(ABC):
    """Abstract base class for target-ISA non-restoring assembly compiler backends."""

    name: str = ""
    arch: str = ""
    supported_isa: tuple[str, ...] = ()
    supported_abis: tuple[str, ...] = ()
    implemented: bool = False
    priority: int = 0

    def is_supported(self, hw: HardwareProfile) -> bool:
        if hw.arch != self.arch:
            return False
        if hw.abi not in self.supported_abis:
            return False
        return all(hw.has_isa(flag) for flag in self.supported_isa)

    @abstractmethod
    def emit_gemv_suite(self, abi: str = "win64", pf_dist: int = 3584) -> dict[str, str]:
        """Emit assembly strings for all production + baseline GEMV kernels."""

    @abstractmethod
    def emit_gemm_suite(self, abi: str = "win64") -> dict[str, str]:
        """Emit assembly strings for all batch>1 micro-tile GEMM kernels (zero duplicate weights)."""

    @abstractmethod
    def emit_classical_kernel(
        self,
        kernel_id: str,
        W: np.ndarray,
        symbol: str = "nr_s6_kernel",
        abi: str = "win64",
        **kwargs: Any,
    ) -> tuple[str, dict[str, Any]]:
        """Emit assembly + metadata for one S6 classical non-restoring structure kernel."""

    @abstractmethod
    def audit_all(
        self,
        out_dir: Path | None = None,
        pf_dist: int = 3584,
    ) -> dict[str, Any]:
        """Emit, assemble, and statically audit the full kernel suite across supported ABIs."""


class BackendRegistry:
    """Global registry mapping backend names to Backend classes with hardware auto-selection."""

    _backends: dict[str, type[Backend]] = {}

    @classmethod
    def register(cls, backend_cls: type[Backend]) -> type[Backend]:
        if not backend_cls.name:
            raise ValueError(f"Backend class {backend_cls.__name__} must set a non-empty name")
        cls._backends[backend_cls.name] = backend_cls
        return backend_cls

    @classmethod
    def get(cls, name: str) -> Backend:
        if name not in cls._backends:
            avail = ", ".join(sorted(cls._backends.keys()))
            raise KeyError(f"Unknown backend {name!r}. Available: {avail}")
        return cls._backends[name]()

    @classmethod
    def list_backends(cls) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for name in sorted(cls._backends.keys()):
            b = cls._backends[name]
            out.append({
                "name": b.name,
                "arch": b.arch,
                "supported_isa": list(b.supported_isa),
                "supported_abis": list(b.supported_abis),
                "implemented": b.implemented,
                "priority": b.priority,
            })
        return out

    @classmethod
    def select_for_hardware(cls, hw: HardwareProfile) -> Backend:
        """Select the highest-priority implemented backend compatible with hw."""
        candidates: list[Backend] = []
        for b_cls in cls._backends.values():
            inst = b_cls()
            if inst.implemented and inst.is_supported(hw):
                candidates.append(inst)
        if not candidates:
            raise RuntimeError(
                f"No implemented backend supports host hardware: "
                f"arch={hw.arch}, abi={hw.abi}, isa={hw.isa_flags}"
            )
        candidates.sort(key=lambda b: b.priority, reverse=True)
        return candidates[0]
