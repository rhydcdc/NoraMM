"""CLI entry points for the Standalone CPU Non-Restoring Compiler."""

from .calib_corpus import BUILTIN_CALIB_TEXTS, get_calibration_token_batches

__all__ = [
    "BUILTIN_CALIB_TEXTS",
    "get_calibration_token_batches",
]
