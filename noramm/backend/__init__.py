"""Target CPU backend registry and architecture plugins (AVX2+FMA3 active; AVX-512 & ARM64 NEON plugin slots)."""

from __future__ import annotations

from .base import Backend, BackendRegistry

# Import concrete backends so they self-register in BackendRegistry
from . import x86_64_avx2  # noqa: F401
from . import x86_64_avx512  # noqa: F401
from . import arm64_neon  # noqa: F401

__all__ = [
    "Backend",
    "BackendRegistry",
]
