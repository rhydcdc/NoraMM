"""Hardware-independent compiler frontend: IR, zero-hardcode matrix analyzer, 6-way classifier, and MCKP allocator."""

from __future__ import annotations

from .analyzer import analyze_matrix, detect_sink_rows
from .classifier import (
    LayerPrecisionCandidate,
    allocate_mixed_precision_mckp,
    classify_fused_pair,
    classify_matrix,
)
from .ir import (
    ClassicalStructureIR,
    FfnIR,
    FusedPairIR,
    LayerIR,
    MatrixFeatures,
    MatrixIR,
    ModelIR,
    ShapeSpec,
)

__all__ = [
    "ShapeSpec",
    "MatrixFeatures",
    "MatrixIR",
    "FusedPairIR",
    "ClassicalStructureIR",
    "FfnIR",
    "LayerIR",
    "ModelIR",
    "detect_sink_rows",
    "analyze_matrix",
    "classify_matrix",
    "classify_fused_pair",
    "LayerPrecisionCandidate",
    "allocate_mixed_precision_mckp",
]
