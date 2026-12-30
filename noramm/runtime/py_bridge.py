"""
Python Drop-In Bridge (`compile_matrix`, `CompiledMatrix`, `compile_fused_swiglu_pair`)
for the Standalone CPU Non-Restoring Matrix-Multiplication Assembly Compiler.

Features:
  - Accepts ANY 2D np.ndarray or torch.Tensor (fp32/fp16/bf16, non-contiguous OK,
    arbitrary (M, N) shapes including non-128 / non-4 multiples!)
  - Automatically runs analyzer -> 6-way classifier -> builds & audits:
      * Core non-restoring kernels (S1..S5) -> libnr_compiler.dll::nr_linear_exec_f32
        (automatically routing batch==1 -> GEMV all-nta and batch>1 -> Hybrid K=8/K=4 GEMM!)
      * S6 Classical structural kernels (e6, e4, n23, n21, n01, n08, n11, n12) ->
        emits Dual-ABI assembly -> static non-restoring audit -> cached shared library
  - Callable cm(X) seamlessly supports 1D (N,), 2D (B, N), and ND (..., N) inputs,
    returning exact shape (..., orig_m) and matching framework/dtype.
  - Exposes .info, .audit_report, and .compression_ratio.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from .. import BUILD_DIR, RUNTIME_DIR
from ..backend.x86_64_avx2.builder import CORE_19_KERNELS, build_and_audit_stage1
from ..backend.x86_64_avx2.classical_s6 import CLASSICAL_S6_KERNELS, emit_classical_s6
from ..core.audit import audit_asm_non_restoring, inspect_object_sections
from ..core.primitives import (
    DEFAULT_SENTINEL_BYTES,
    apply_transform_rows,
    encode_base_bf16,
    encode_base_f32,
    encode_base_q4_0,
    encode_fused_wgate_wup_nf4_u8rel_4row,
    encode_int8_u8rel_4row,
    encode_lmhead_1bit_32row,
    encode_nf3_u8rel_4row_from_weights,
    encode_nf4_u8rel_1row,
    encode_nf4_u8rel_4row,
    encode_sink_rows_bf16,
    encode_wdown_col_nf3_u8rel,
    encode_wdown_col_nf4_u8rel,
    make_global_sign_masks,
    pad_bias_1d,
    pad_dim,
    pad_matrix_2d,
    round_to_bf16_u16,
)
from ..frontend.classifier import classify_fused_pair, classify_matrix
from ..frontend.ir import FusedPairIR, MatrixIR, ShapeSpec
from .model_packer import (
    NR_DTYPE_BF16,
    NR_DTYPE_FP32,
    NR_DTYPE_FUSED_GATE_UP_NF4,
    NR_DTYPE_INT8_4ROW,
    NR_DTYPE_LMH_1BIT_SKIP,
    NR_DTYPE_NF3_4ROW,
    NR_DTYPE_NF4_1ROW,
    NR_DTYPE_NF4_4ROW,
    NR_DTYPE_Q4_0,
    NR_DTYPE_WDOWN_COL_NF3,
    NR_DTYPE_WDOWN_COL_NF4,
    NR_ROT_BLK128,
    NR_ROT_HH1_WD1,
    NR_ROT_NONE,
)

# ==============================================================================
# C ABI Struct Mirror (matches noramm/runtime/compiler_api.h)
# ==============================================================================
class NrLinearExecParams(ctypes.Structure):
    _fields_ = [
        ("kernel_kind", ctypes.c_uint32),
        ("rot_mode", ctypes.c_uint32),
        ("orig_m", ctypes.c_uint32),
        ("orig_n", ctypes.c_uint32),
        ("pad_m", ctypes.c_uint32),
        ("pad_n", ctypes.c_uint32),
        ("batch", ctypes.c_uint32),
        ("n_sink_rows", ctypes.c_uint32),
        ("fused_do_swiglu", ctypes.c_uint32),
        ("lmhead_skip_k", ctypes.c_uint32),
        ("rot_tag", ctypes.c_uint32),
        ("_pad0", ctypes.c_uint32),
        ("w_data", ctypes.c_void_p),
        ("bias", ctypes.c_void_p),
        ("bias2", ctypes.c_void_p),
        ("sink_row_idx", ctypes.c_void_p),
        ("sink_rows_bf16", ctypes.c_void_p),
        ("x_in", ctypes.c_void_p),
        ("y_out", ctypes.c_void_p),
        ("y_out2", ctypes.c_void_p),
        ("s1_sign_xor", ctypes.c_void_p),
    ]


_IS_WINDOWS = os.name == "nt" or platform.system().lower().startswith("win")
_HOST_ABI = "win64" if _IS_WINDOWS else "sysv"
_LIB_EXT = ".dll" if _IS_WINDOWS else ".so"
_EXE_EXT = ".exe" if _IS_WINDOWS else ""

_LIB_LOCK = threading.Lock()
_LIB_INSTANCE: ctypes.CDLL | None = None
_S6_DLL_CACHE: dict[str, tuple[ctypes.CDLL, Any, Any]] = {}


def get_runtime_paths(abi: str | None = None) -> dict[str, Path]:
    use_abi = abi or _HOST_ABI
    out_dir = BUILD_DIR / use_abi
    return {
        "out_dir": out_dir,
        "dll_path": out_dir / f"libnr_compiler{_LIB_EXT}",
        "cli_path": out_dir / f"nr_llm_runner{_EXE_EXT}",
        "src_c": RUNTIME_DIR / "compiler_runtime.c",
        "stage1_audit": BUILD_DIR / "stage1_audit.json",
    }


def build_runtime(
    force: bool = False,
    build_cli: bool = True,
    abi: str | None = None,
) -> dict[str, Any]:
    """
    Build all 19 core AVX2 assembly objects (if missing) and compile libnr_compiler.{dll,so}
    and nr_llm_runner{.exe,} with strict `-std=c11 -O3 -mavx2 -mfma -mf16c -Wall -Wextra -Werror`.
    """
    use_abi = abi or _HOST_ABI
    paths = get_runtime_paths(use_abi)
    out_dir = paths["out_dir"]
    dll_path = paths["dll_path"]
    cli_path = paths["cli_path"]
    src_c = paths["src_c"]

    # Ensure all 19 core .o files exist
    obj_paths = [out_dir / f"{k}.o" for k in CORE_19_KERNELS]
    if force or not all(p.exists() for p in obj_paths):
        build_and_audit_stage1(include_classical_s6=False)

    base_flags = [
        "gcc",
        "-std=c11",
        "-O3",
        "-mavx2",
        "-mfma",
        "-mf16c",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-I",
        str(RUNTIME_DIR),
    ]
    if not _IS_WINDOWS:
        base_flags.extend(["-fPIC", "-pthread"])

    extra_libs = ["-lm"] if _IS_WINDOWS else ["-lm", "-lpthread"]
    obj_strs = [str(p) for p in obj_paths]

    t0 = time.perf_counter()
    dll_cmd = base_flags + ["-shared", "-DNR_BUILD_DLL", str(src_c)] + obj_strs + ["-o", str(dll_path)] + extra_libs
    dll_built = False
    if force or not dll_path.exists() or src_c.stat().st_mtime > dll_path.stat().st_mtime:
        proc = subprocess.run(dll_cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed to build {dll_path.name} (rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout}"
            )
        dll_built = True

    cli_built = False
    if build_cli:
        cli_cmd = base_flags + ["-DNR_BUILD_CLI", str(src_c)] + obj_strs + ["-o", str(cli_path)] + extra_libs
        if force or not cli_path.exists() or src_c.stat().st_mtime > cli_path.stat().st_mtime:
            proc = subprocess.run(cli_cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Failed to build {cli_path.name} (rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout}"
                )
            cli_built = True

    return {
        "abi": use_abi,
        "dll_path": str(dll_path),
        "cli_path": str(cli_path),
        "dll_built": dll_built,
        "cli_built": cli_built,
        "build_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def _get_lib() -> ctypes.CDLL:
    global _LIB_INSTANCE
    with _LIB_LOCK:
        if _LIB_INSTANCE is not None:
            return _LIB_INSTANCE
        paths = get_runtime_paths()
        if not paths["dll_path"].exists():
            build_runtime(force=False, build_cli=False)
        lib = ctypes.CDLL(str(paths["dll_path"]))

        lib.nr_rt_check_avx2.argtypes = []
        lib.nr_rt_check_avx2.restype = ctypes.c_int

        lib.nr_rt_get_physical_cores.argtypes = []
        lib.nr_rt_get_physical_cores.restype = ctypes.c_uint32

        lib.nr_rt_init.argtypes = [ctypes.c_uint32]
        lib.nr_rt_init.restype = ctypes.c_int

        lib.nr_rt_get_num_threads.argtypes = []
        lib.nr_rt_get_num_threads.restype = ctypes.c_uint32

        lib.nr_rt_shutdown.argtypes = []
        lib.nr_rt_shutdown.restype = None

        lib.nr_linear_exec_f32.argtypes = [ctypes.POINTER(NrLinearExecParams)]
        lib.nr_linear_exec_f32.restype = ctypes.c_int

        if lib.nr_rt_check_avx2() == 0:
            raise RuntimeError("CPU does not support AVX2 + FMA3 + F16C required by libnr_compiler.")
        rc = lib.nr_rt_init(0)
        if rc != 0:
            raise RuntimeError(f"nr_rt_init(0) failed with rc={rc}")
        _LIB_INSTANCE = lib
        return lib


def set_num_threads(n_threads: int) -> int:
    """Configure runtime thread pool (0 = auto physical cores, 1..128 explicit)."""
    lib = _get_lib()
    rc = lib.nr_rt_init(int(max(0, n_threads)))
    if rc != 0:
        raise RuntimeError(f"nr_rt_init({n_threads}) failed with rc={rc}")
    return int(lib.nr_rt_get_num_threads())


def get_num_threads() -> int:
    return int(_get_lib().nr_rt_get_num_threads())


def get_physical_cores() -> int:
    return int(_get_lib().nr_rt_get_physical_cores())


# ==============================================================================
# Tensor Conversion & Method Alias Helpers
# ==============================================================================
def _is_torch_tensor(x: Any) -> bool:
    mod = type(x).__module__
    return mod == "torch" or mod.startswith("torch.")


def _to_f32_numpy(x: Any) -> tuple[np.ndarray, bool, Any, Any]:
    """Convert np.ndarray or torch.Tensor (any dtype/layout) -> contiguous float32 numpy array."""
    if _is_torch_tensor(x):
        orig_dtype = x.dtype
        orig_device = x.device
        arr = np.ascontiguousarray(x.detach().to(device="cpu", dtype=sys.modules["torch"].float32).numpy())
        return arr, True, orig_dtype, orig_device
    arr = np.ascontiguousarray(x, dtype=np.float32)
    return arr, False, None, None


def _from_f32_numpy(arr: np.ndarray, was_torch: bool, orig_dtype: Any, orig_device: Any) -> Any:
    if not was_torch:
        return arr
    torch = sys.modules["torch"]
    t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
    if orig_dtype is not None and orig_dtype != torch.float32:
        t = t.to(dtype=orig_dtype)
    if orig_device is not None and str(orig_device) != "cpu":
        t = t.to(device=orig_device)
    return t


_S6_ALIASES = {
    "e6": "e6_algebraic_compose",
    "e6_algebraic_compose": "e6_algebraic_compose",
    "e4": "e4_dynamic_sparse_outlier",
    "e4_dynamic_sparse_outlier": "e4_dynamic_sparse_outlier",
    "n23": "n23_bi_yssr_ssm",
    "n23_bi_yssr_ssm": "n23_bi_yssr_ssm",
    "n21": "n21_sr_smc",
    "n21_sr_smc": "n21_sr_smc",
    "n01": "n01_pm_alias_col2",
    "n01_pm_alias_col2": "n01_pm_alias_col2",
    "n08": "n08_hkls_korobov",
    "n08_hkls_korobov": "n08_hkls_korobov",
    "n11": "n11_gcpa8_closure",
    "n11_gcpa8_closure": "n11_gcpa8_closure",
    "n12": "n12_t4_core_closure",
    "n12_t4_core_closure": "n12_t4_core_closure",
}

_CORE_METHOD_ALIASES = {
    "int8": "int8_u8rel_4row",
    "int8_4row": "int8_u8rel_4row",
    "int8_4row_nta": "int8_u8rel_4row",
    "int8_u8rel_4row": "int8_u8rel_4row",
    "nf4": "nf4_u8rel_4row",
    "nf4_4row": "nf4_u8rel_4row",
    "nf4_4row_nta": "nf4_u8rel_4row",
    "nf4_u8rel_4row": "nf4_u8rel_4row",
    "nf3": "nf3_u8rel_4row",
    "nf3_4row": "nf3_u8rel_4row",
    "nf3_4row_nta": "nf3_u8rel_4row",
    "nf3_u8rel_4row": "nf3_u8rel_4row",
    "nf4_1row": "nf4_u8rel_1row",
    "nf4_1row_nta": "nf4_u8rel_1row",
    "nf4_u8rel_1row": "nf4_u8rel_1row",
    "wdown_nf4": "wdown_col_nf4_u8rel",
    "wdown_col_nf4": "wdown_col_nf4_u8rel",
    "wdown_col_nf4_nta": "wdown_col_nf4_u8rel",
    "wdown_col_nf4_u8rel": "wdown_col_nf4_u8rel",
    "wdown_nf3": "wdown_col_nf3_u8rel",
    "wdown_col_nf3": "wdown_col_nf3_u8rel",
    "wdown_col_nf3_nta": "wdown_col_nf3_u8rel",
    "wdown_col_nf3_u8rel": "wdown_col_nf3_u8rel",
    "lmhead_1bit_skip": "lmhead_1bit_32row",
    "lmhead_1bit_32row": "lmhead_1bit_32row",
    "fp32": "base_fp32",
    "base_fp32": "base_fp32",
    "base_f32": "base_fp32",
    "bf16": "base_bf16",
    "base_bf16": "base_bf16",
    "q4_0": "base_q4_0",
    "base_q4_0": "base_q4_0",
}

_ROT_STR_TO_ID = {
    "blk128": NR_ROT_BLK128,
    "hh1": NR_ROT_HH1_WD1,
    "hh1_wd1": NR_ROT_HH1_WD1,
    "none": NR_ROT_NONE,
}


# ==============================================================================
# S6 Classical Assembly -> Cached Shared Library Builder
# ==============================================================================
def _compile_s6_shared_lib(
    kernel_id: str,
    W32: np.ndarray,
    abi: str = _HOST_ABI,
    **kwargs: Any,
) -> tuple[ctypes.CDLL, Any, Any, dict[str, Any], dict[str, Any], int]:
    """Emit S6 assembly, audit strictly, assemble into cached shared lib, and bind symbols."""
    h = hashlib.sha256()
    h.update(kernel_id.encode("utf-8"))
    h.update(abi.encode("utf-8"))
    h.update(f"{W32.shape[0]}x{W32.shape[1]}".encode("utf-8"))
    h.update(W32.tobytes())
    for k in sorted(kwargs.keys()):
        h.update(f"{k}={kwargs[k]!r}".encode("utf-8"))
    key = h.hexdigest()[:16]
    sym = f"nr_s6_{kernel_id}_{key}"

    asm_text, meta = emit_classical_s6(kernel_id, W32, symbol=sym, abi=abi, **kwargs)
    audit = audit_asm_non_restoring(asm_text, abi=abi)
    if not audit["clean"]:
        raise RuntimeError(f"S6 kernel {kernel_id} failed non-restoring audit: {audit['warnings']}")

    cache_dir = BUILD_DIR / "s6_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    asm_path = cache_dir / f"{sym}.s"
    obj_path = cache_dir / f"{sym}.o"
    dll_path = cache_dir / f"{sym}{_LIB_EXT}"

    if key in _S6_DLL_CACHE:
        lib, fn1, fn_b, sec_bytes = _S6_DLL_CACHE[key]
        return lib, fn1, fn_b, meta, audit, sec_bytes

    if not obj_path.exists():
        asm_path.write_text(asm_text, encoding="utf-8")
        c_cmd = ["gcc", "-c", str(asm_path), "-o", str(obj_path)]
        if not _IS_WINDOWS:
            c_cmd.insert(1, "-fPIC")
        c_proc = subprocess.run(c_cmd, capture_output=True, text=True)
        if c_proc.returncode != 0:
            raise RuntimeError(
                f"Failed to assemble S6 kernel {kernel_id} (rc={c_proc.returncode}):\n{c_proc.stderr}"
            )

    sec_info = inspect_object_sections(obj_path)
    sec_bytes = int(sec_info["total_bytes"])
    meta = dict(meta)
    meta["section_bytes"] = sec_info

    if not dll_path.exists():
        cmd = ["gcc", "-shared", "-O2", str(obj_path), "-o", str(dll_path)]
        if not _IS_WINDOWS:
            cmd.insert(1, "-fPIC")
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed to link S6 kernel {kernel_id} (rc={proc.returncode}):\n{proc.stderr}"
            )

    lib = ctypes.CDLL(str(dll_path))
    fn1 = getattr(lib, sym)
    fn1.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    fn1.restype = None

    fn_b = getattr(lib, f"{sym}_batch")
    fn_b.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
    fn_b.restype = None

    _S6_DLL_CACHE[key] = (lib, fn1, fn_b, sec_bytes)
    return lib, fn1, fn_b, meta, audit, sec_bytes


# ==============================================================================
# CompiledMatrix & compile_matrix()
# ==============================================================================
class CompiledMatrix:
    """
    Executable compiled non-restoring matrix handle.
    Call `cm(X)` with any 1D `(N,)`, 2D `(B, N)`, or ND `(..., N)` numpy array or PyTorch tensor.
    """

    def __init__(
        self,
        *,
        ir: MatrixIR,
        backend: str,
        orig_bytes: int,
        compiled_bytes: int,
        audit_report: dict[str, Any],
        bias_orig: np.ndarray | None = None,
        bias_pad: np.ndarray | None = None,
        # Core DLL fields
        kernel_kind: int = 0,
        rot_mode_id: int = NR_ROT_NONE,
        rot_tag: int = 0,
        w_buf: np.ndarray | None = None,
        sink_idx_buf: np.ndarray | None = None,
        sink_bf16_buf: np.ndarray | None = None,
        s1_xor_buf: np.ndarray | None = None,
        lmhead_skip_k: int = 0,
        # S6 Classical fields
        s6_lib: ctypes.CDLL | None = None,
        s6_fn1: Any = None,
        s6_fn_batch: Any = None,
        s6_meta: dict[str, Any] | None = None,
    ) -> None:
        self.ir = ir
        self.backend = backend
        self.orig_m = ir.shape.orig_m
        self.orig_n = ir.shape.orig_n
        self.pad_m = ir.shape.pad_m
        self.pad_n = ir.shape.pad_n
        self.orig_bytes = int(orig_bytes)
        self.compiled_bytes = int(compiled_bytes)
        self.audit_report = dict(audit_report)

        self._bias_orig = bias_orig
        self._bias_pad = bias_pad
        self._kernel_kind = int(kernel_kind)
        self._rot_mode_id = int(rot_mode_id)
        self._rot_tag = int(rot_tag)
        self._w_buf = w_buf
        self._sink_idx_buf = sink_idx_buf
        self._sink_bf16_buf = sink_bf16_buf
        self._s1_xor_buf = s1_xor_buf
        self._lmhead_skip_k = int(lmhead_skip_k)

        self._s6_lib = s6_lib
        self._s6_fn1 = s6_fn1
        self._s6_fn_batch = s6_fn_batch
        self._s6_meta = s6_meta or {}

    @property
    def compression_ratio(self) -> float:
        return round(float(self.orig_bytes) / float(max(1, self.compiled_bytes)), 3)

    @property
    def info(self) -> dict[str, Any]:
        return {
            "name": self.ir.name,
            "backend": self.backend,
            "branch": self.ir.branch,
            "kernel_id": self.ir.kernel_id,
            "precision_tier": self.ir.precision_tier,
            "rot_mode": self.ir.rot_mode,
            "orig_shape": [self.orig_m, self.orig_n],
            "pad_shape": [self.pad_m, self.pad_n],
            "has_bias": self._bias_orig is not None,
            "n_sink_rows": int(len(self._sink_idx_buf)) if self._sink_idx_buf is not None else 0,
            "batch1_kernel": self.ir.batch1_kernel,
            "batch_gt1_kernel": self.ir.batch_gt1_kernel,
            "orig_bytes": self.orig_bytes,
            "compiled_bytes": self.compiled_bytes,
            "compression_ratio": self.compression_ratio,
            "audit_clean": bool(self.audit_report.get("clean", True)),
        }

    def __call__(self, X: Any) -> Any:
        x_f32, was_torch, orig_dtype, orig_device = _to_f32_numpy(X)
        if x_f32.ndim < 1:
            raise ValueError(f"Expected >=1D input tensor, got shape {x_f32.shape}")
        if x_f32.shape[-1] != self.orig_n:
            raise ValueError(f"Input last dim {x_f32.shape[-1]} != expected orig_n={self.orig_n}")

        orig_ndim = x_f32.ndim
        lead_shape = x_f32.shape[:-1]
        if orig_ndim == 1:
            x2d = x_f32.reshape(1, self.orig_n)
            batch = 1
        else:
            batch = int(np.prod(lead_shape))
            x2d = np.ascontiguousarray(x_f32.reshape(batch, self.orig_n), dtype=np.float32)

        if batch == 0:
            y_empty = np.empty((*lead_shape, self.orig_m), dtype=np.float32)
            return _from_f32_numpy(y_empty, was_torch, orig_dtype, orig_device)

        if self.backend == "s6_classical":
            if self.pad_n != self.orig_n:
                x_pad = np.zeros((batch, self.pad_n), dtype=np.float32)
                x_pad[:, : self.orig_n] = x2d
            else:
                x_pad = x2d
            y_pad = np.empty((batch, self.pad_m), dtype=np.float32)
            if batch == 1:
                self._s6_fn1(x_pad.ctypes.data, y_pad.ctypes.data)
            else:
                self._s6_fn_batch(x_pad.ctypes.data, y_pad.ctypes.data, ctypes.c_uint32(batch))
            y2d = np.ascontiguousarray(y_pad[:, : self.orig_m], dtype=np.float32)
            if self._bias_orig is not None:
                y2d += self._bias_orig[None, :]
        else:
            lib = _get_lib()
            y2d = np.empty((batch, self.orig_m), dtype=np.float32)
            p = NrLinearExecParams(
                kernel_kind=self._kernel_kind,
                rot_mode=self._rot_mode_id,
                orig_m=self.orig_m,
                orig_n=self.orig_n,
                pad_m=self.pad_m,
                pad_n=self.pad_n,
                batch=batch,
                n_sink_rows=len(self._sink_idx_buf) if self._sink_idx_buf is not None else 0,
                fused_do_swiglu=0,
                lmhead_skip_k=self._lmhead_skip_k,
                rot_tag=self._rot_tag,
                _pad0=0,
                w_data=self._w_buf.ctypes.data if self._w_buf is not None else 0,
                bias=self._bias_pad.ctypes.data if self._bias_pad is not None else 0,
                bias2=0,
                sink_row_idx=self._sink_idx_buf.ctypes.data if self._sink_idx_buf is not None else 0,
                sink_rows_bf16=self._sink_bf16_buf.ctypes.data if self._sink_bf16_buf is not None else 0,
                x_in=x2d.ctypes.data,
                y_out=y2d.ctypes.data,
                y_out2=0,
                s1_sign_xor=self._s1_xor_buf.ctypes.data if self._s1_xor_buf is not None else 0,
            )
            rc = lib.nr_linear_exec_f32(ctypes.byref(p))
            if rc != 0:
                raise RuntimeError(f"nr_linear_exec_f32 failed with rc={rc} for {self.info}")

        y_out = y2d.reshape(self.orig_m) if orig_ndim == 1 else y2d.reshape(*lead_shape, self.orig_m)
        return _from_f32_numpy(y_out, was_torch, orig_dtype, orig_device)


def compile_matrix(
    W: Any,
    bias: Any | None = None,
    X_cal: Any | None = None,
    *,
    name: str = "matrix",
    role: str = "auto",
    force_method: str | None = None,
    rot_mode: str = "hh1_wd1",
    rot_tag: int = 0,
    lmhead_skip_k: int | None = None,
    high_precision_req: bool = False,
    prefer_linear_exact: bool = False,
    composable_req: bool = False,
    compact_l1_req: bool = False,
    s6_kwargs: dict[str, Any] | None = None,
) -> CompiledMatrix:
    """
    Compile ANY 2D weight matrix W (np.ndarray or torch.Tensor, arbitrary (M, N)) into
    a non-restoring executable CompiledMatrix handle.
    """
    W32, _, _, _ = _to_f32_numpy(W)
    if W32.ndim != 2:
        raise ValueError(f"compile_matrix requires a 2D weight matrix, got shape {W32.shape}")
    M, N = int(W32.shape[0]), int(W32.shape[1])
    orig_bytes = M * N * 4

    b_orig: np.ndarray | None = None
    if bias is not None:
        b_arr, _, _, _ = _to_f32_numpy(bias)
        b_orig = np.ascontiguousarray(b_arr.reshape(-1), dtype=np.float32)
        if b_orig.shape[0] != M:
            raise ValueError(f"bias length {b_orig.shape[0]} != M={M}")

    X_cal_np: np.ndarray | None = None
    if X_cal is not None:
        X_cal_np, _, _, _ = _to_f32_numpy(X_cal)

    # Role flags
    is_ffn_down = role in ("ffn_down", "wdown", "down_proj")
    is_ffn_up_coupled = role in ("ffn_up", "up_proj_sparse")
    prec_override: str | None = None
    if role == "small_sensitive":
        prec_override = "int8"

    # Handle explicit force_method overrides
    fm = force_method.lower().strip() if force_method is not None else None
    if fm is not None and fm in _S6_ALIASES:
        s6_id = _S6_ALIASES[fm]
        lib, fn1, fn_b, meta, audit, dll_bytes = _compile_s6_shared_lib(
            s6_id, W32, abi=_HOST_ABI, **(s6_kwargs or {})
        )
        pad_m = int(meta["pad_m"])
        pad_n = int(meta["pad_n"])
        shape = ShapeSpec(
            orig_m=M, orig_n=N, pad_m=pad_m, pad_n=pad_n,
            align_m=int(meta.get("align_m", 1)), align_n=int(meta.get("align_n", 1)),
        )
        ir = MatrixIR(
            name=name, shape=shape, branch="S6_classical", kernel_id=s6_id,
            precision_tier="fp32_structured", has_bias=b_orig is not None,
            rot_mode="none", prefetch_policy="t0",
            batch1_kernel=s6_id, batch_gt1_kernel=s6_id, batch_tile_k=1,
        )
        return CompiledMatrix(
            ir=ir, backend="s6_classical", orig_bytes=orig_bytes,
            compiled_bytes=dll_bytes, audit_report=audit,
            bias_orig=b_orig, s6_lib=lib, s6_fn1=fn1, s6_fn_batch=fn_b, s6_meta=meta,
        )

    if fm is not None and fm in _CORE_METHOD_ALIASES:
        core_kid = _CORE_METHOD_ALIASES[fm]
        ir = _make_forced_core_ir(
            W32, name=name, core_kid=core_kid, has_bias=b_orig is not None,
            rot_mode=rot_mode, lmhead_skip_k=lmhead_skip_k,
        )
    elif role == "lm_head":
        ir = _make_forced_core_ir(
            W32, name=name, core_kid="lmhead_1bit_32row", has_bias=b_orig is not None,
            rot_mode="blk128", lmhead_skip_k=lmhead_skip_k,
        )
    elif fm is not None:
        raise ValueError(
            f"Unknown force_method={force_method!r}. Expected S6 {list(_S6_ALIASES)} "
            f"or core {list(_CORE_METHOD_ALIASES)}."
        )
    else:
        ir = classify_matrix(
            W32, name=name, X_cal=X_cal_np, has_bias=b_orig is not None,
            is_ffn_down=is_ffn_down, is_ffn_up_coupled=is_ffn_up_coupled,
            high_precision_req=high_precision_req, prefer_linear_exact=prefer_linear_exact,
            composable_req=composable_req, compact_l1_req=compact_l1_req,
            rot_mode=rot_mode, precision_override=prec_override,
        )

    # S6 auto-classified path
    if ir.branch == "S6_classical":
        lib, fn1, fn_b, meta, audit, dll_bytes = _compile_s6_shared_lib(
            ir.kernel_id, W32, abi=_HOST_ABI, **(s6_kwargs or {})
        )
        ir.shape = ShapeSpec(
            orig_m=M, orig_n=N,
            pad_m=int(meta["pad_m"]), pad_n=int(meta["pad_n"]),
            align_m=int(meta.get("align_m", ir.shape.align_m)),
            align_n=int(meta.get("align_n", ir.shape.align_n)),
        )
        return CompiledMatrix(
            ir=ir, backend="s6_classical", orig_bytes=orig_bytes,
            compiled_bytes=dll_bytes, audit_report=audit,
            bias_orig=b_orig, s6_lib=lib, s6_fn1=fn1, s6_fn_batch=fn_b, s6_meta=meta,
        )

    # Core non-restoring runtime path (libnr_compiler.dll)
    return _encode_core_matrix(
        W32, b_orig, X_cal_np, ir, rot_tag=rot_tag, lmhead_skip_k=lmhead_skip_k
    )


def _make_forced_core_ir(
    W32: np.ndarray,
    *,
    name: str,
    core_kid: str,
    has_bias: bool,
    rot_mode: str,
    lmhead_skip_k: int | None,
) -> MatrixIR:
    from ..frontend.analyzer import detect_sink_rows

    M, N = int(W32.shape[0]), int(W32.shape[1])
    sinks, _ = detect_sink_rows(W32)

    if core_kid == "base_fp32":
        sh = ShapeSpec(M, N, pad_dim(M, 4), pad_dim(N, 8), 4, 8)
        return MatrixIR(
            name=name, shape=sh, branch="S1_small_sensitive", kernel_id=core_kid,
            precision_tier="fp32", has_bias=has_bias, rot_mode="none", prefetch_policy="t0",
            sink_rows=[], batch1_kernel="base_fp32", batch_gt1_kernel="base_fp32", batch_tile_k=1,
        )
    if core_kid == "base_bf16":
        sh = ShapeSpec(M, N, pad_dim(M, 4), pad_dim(N, 8), 4, 8)
        return MatrixIR(
            name=name, shape=sh, branch="S1_small_sensitive", kernel_id=core_kid,
            precision_tier="bf16", has_bias=has_bias, rot_mode="none", prefetch_policy="t0",
            sink_rows=[], batch1_kernel="nr_gemv_base_bf16_4row", batch_gt1_kernel="nr_gemv_base_bf16_4row", batch_tile_k=1,
        )
    if core_kid == "base_q4_0":
        sh = ShapeSpec(M, N, pad_dim(M, 4), pad_dim(N, 32), 4, 32)
        return MatrixIR(
            name=name, shape=sh, branch="S3_static_dense", kernel_id=core_kid,
            precision_tier="q4_0", has_bias=has_bias, rot_mode="none", prefetch_policy="t0",
            sink_rows=[], batch1_kernel="nr_gemv_base_q4_0_4row", batch_gt1_kernel="nr_gemv_base_q4_0_4row", batch_tile_k=1,
        )
    if core_kid == "lmhead_1bit_32row":
        sh = ShapeSpec(M, N, pad_dim(M, 32), pad_dim(N, 128), 32, 128)
        sk = lmhead_skip_k if lmhead_skip_k is not None else min(M, 512)
        return MatrixIR(
            name=name, shape=sh, branch="S5_giant_vocab", kernel_id=core_kid,
            precision_tier="1bit_bf16_2stage", has_bias=has_bias, rot_mode="blk128", prefetch_policy="nta",
            sink_rows=[], batch1_kernel="nr_gemv_lmhead_1bit_32row_nta", batch_gt1_kernel="nr_gemv_lmhead_1bit_32row_nta",
            batch_tile_k=1, skip_top_k=sk,
        )
    if core_kid == "wdown_col_nf4_u8rel":
        sh = ShapeSpec(M, N, pad_dim(M, 128), N, 128, 1)
        return MatrixIR(
            name=name, shape=sh, branch="S4_dynamic_skip", kernel_id=core_kid,
            precision_tier="nf4", has_bias=has_bias, rot_mode=rot_mode, prefetch_policy="nta",
            sink_rows=sinks, batch1_kernel="nr_gemv_wdown_col_nf4_u8rel_nta",
            batch_gt1_kernel="nr_gemm_wdown_col_nf4_u8rel_k4", batch_tile_k=4,
        )
    if core_kid == "wdown_col_nf3_u8rel":
        sh = ShapeSpec(M, N, pad_dim(M, 128), N, 128, 1)
        return MatrixIR(
            name=name, shape=sh, branch="S4_dynamic_skip", kernel_id=core_kid,
            precision_tier="nf3", has_bias=has_bias, rot_mode=rot_mode, prefetch_policy="nta",
            sink_rows=sinks, batch1_kernel="nr_gemv_wdown_col_nf3_u8rel_nta",
            batch_gt1_kernel="nr_gemv_wdown_col_nf3_u8rel_nta", batch_tile_k=1,
        )
    if core_kid == "nf4_u8rel_1row":
        sh = ShapeSpec(M, N, M, pad_dim(N, 128), 1, 128)
        return MatrixIR(
            name=name, shape=sh, branch="S4_dynamic_skip", kernel_id=core_kid,
            precision_tier="nf4", has_bias=has_bias, rot_mode=rot_mode, prefetch_policy="nta",
            sink_rows=[], batch1_kernel="nr_gemv_nf4_u8rel_1row_nta",
            batch_gt1_kernel="nr_gemm_nf4_u8rel_1row_k8", batch_tile_k=8,
        )
    if core_kid == "int8_u8rel_4row":
        sh = ShapeSpec(M, N, pad_dim(M, 4), pad_dim(N, 128), 4, 128)
        return MatrixIR(
            name=name, shape=sh, branch="S1_small_sensitive", kernel_id=core_kid,
            precision_tier="int8", has_bias=has_bias, rot_mode=rot_mode, prefetch_policy="nta",
            sink_rows=sinks, batch1_kernel="nr_gemv_int8_u8rel_4row_nta",
            batch_gt1_kernel="nr_gemm_int8_u8rel_4row_k8", batch_tile_k=8,
        )
    if core_kid == "nf3_u8rel_4row":
        sh = ShapeSpec(M, N, pad_dim(M, 4), pad_dim(N, 128), 4, 128)
        return MatrixIR(
            name=name, shape=sh, branch="S3_static_dense", kernel_id=core_kid,
            precision_tier="nf3", has_bias=has_bias, rot_mode=rot_mode, prefetch_policy="nta",
            sink_rows=sinks, batch1_kernel="nr_gemv_nf3_u8rel_4row_nta",
            batch_gt1_kernel="nr_gemm_nf3_u8rel_4row_k8", batch_tile_k=8,
        )
    # Default: nf4_u8rel_4row
    sh = ShapeSpec(M, N, pad_dim(M, 4), pad_dim(N, 128), 4, 128)
    return MatrixIR(
        name=name, shape=sh, branch="S3_static_dense", kernel_id="nf4_u8rel_4row",
        precision_tier="nf4", has_bias=has_bias, rot_mode=rot_mode, prefetch_policy="nta",
        sink_rows=sinks, batch1_kernel="nr_gemv_nf4_u8rel_4row_nta",
        batch_gt1_kernel="nr_gemm_nf4_u8rel_4row_k8", batch_tile_k=8,
    )


def _encode_core_matrix(
    W32: np.ndarray,
    b_orig: np.ndarray | None,
    X_cal_np: np.ndarray | None,
    ir: MatrixIR,
    *,
    rot_tag: int = 0,
    lmhead_skip_k: int | None = None,
) -> CompiledMatrix:
    M, N = ir.shape.orig_m, ir.shape.orig_n
    orig_bytes = M * N * 4
    kid = ir.kernel_id
    W_pad, _ = pad_matrix_2d(W32, align_m=ir.shape.align_m, align_n=ir.shape.align_n)
    b_pad, _ = pad_bias_1d(b_orig, align_m=ir.shape.align_m, pad_m=ir.shape.pad_m)

    rot_str = ir.rot_mode
    rot_id = _ROT_STR_TO_ID.get(rot_str, NR_ROT_HH1_WD1)
    s1_f64: np.ndarray | None = None
    s1_xor: np.ndarray | None = None

    sink_idx_buf: np.ndarray | None = None
    sink_bf16_buf: np.ndarray | None = None
    skip_k = 0

    if kid == "base_fp32":
        kernel_kind = NR_DTYPE_FP32
        rot_id = NR_ROT_NONE
        blob = encode_base_f32(W_pad)
    elif kid == "base_bf16":
        kernel_kind = NR_DTYPE_BF16
        rot_id = NR_ROT_NONE
        blob = encode_base_bf16(W_pad)
    elif kid == "base_q4_0":
        kernel_kind = NR_DTYPE_Q4_0
        rot_id = NR_ROT_NONE
        blob = encode_base_q4_0(W_pad)
    elif kid == "lmhead_1bit_32row":
        kernel_kind = NR_DTYPE_LMH_1BIT_SKIP
        rot_id = NR_ROT_BLK128
        blob, _ = encode_lmhead_1bit_32row(W32, final_norm_w=None)
        skip_k = lmhead_skip_k if lmhead_skip_k is not None else min(M, ir.skip_top_k or 512)
        if skip_k > 0:
            # Store padded BF16 rows for Stage-2 exact sparse re-scoring
            sink_bf16_buf = np.ascontiguousarray(round_to_bf16_u16(W_pad), dtype=np.uint16)
    elif kid in ("wdown_col_nf4_u8rel", "wdown_col_nf3_u8rel"):
        kernel_kind = NR_DTYPE_WDOWN_COL_NF4 if kid == "wdown_col_nf4_u8rel" else NR_DTYPE_WDOWN_COL_NF3
        if rot_id == NR_ROT_HH1_WD1:
            s1_f64, _, s1_xor, _ = make_global_sign_masks(ir.shape.pad_m, tag=rot_tag)
        enc_fn = encode_wdown_col_nf4_u8rel if kernel_kind == NR_DTYPE_WDOWN_COL_NF4 else encode_wdown_col_nf3_u8rel
        blob, sidx, sbf16_bytes = enc_fn(
            W_pad,
            sink_rows=ir.sink_rows,
            rot_mode=rot_str,
            s1=s1_f64,
            tag=rot_tag,
        )
        if len(sidx) > 0:
            sink_idx_buf = np.ascontiguousarray(sidx, dtype=np.uint32)
            sink_bf16_buf = np.frombuffer(sbf16_bytes, dtype=np.uint16).copy()
    else:
        if rot_id == NR_ROT_HH1_WD1:
            s1_f64, _, s1_xor, _ = make_global_sign_masks(ir.shape.pad_n, tag=rot_tag)
        W_rot = apply_transform_rows(W_pad, kind=rot_str, s1=s1_f64, tag=rot_tag)
        if kid == "int8_u8rel_4row":
            kernel_kind = NR_DTYPE_INT8_4ROW
            blob = encode_int8_u8rel_4row(W_rot)
        elif kid == "nf4_u8rel_4row":
            kernel_kind = NR_DTYPE_NF4_4ROW
            blob = encode_nf4_u8rel_4row(W_rot)
        elif kid == "nf3_u8rel_4row":
            kernel_kind = NR_DTYPE_NF3_4ROW
            X_cal_rot = None
            if X_cal_np is not None and X_cal_np.ndim == 2 and X_cal_np.shape[0] >= 8:
                Xp = np.zeros((X_cal_np.shape[0], ir.shape.pad_n), dtype=np.float32)
                c = min(X_cal_np.shape[1], ir.shape.pad_n)
                Xp[:, :c] = X_cal_np[:, :c]
                X_cal_rot = apply_transform_rows(Xp, kind=rot_str, s1=s1_f64, tag=rot_tag)
            blob = encode_nf3_u8rel_4row_from_weights(W_rot, X_calib_rot=X_cal_rot)
        elif kid == "nf4_u8rel_1row":
            kernel_kind = NR_DTYPE_NF4_1ROW
            blob = encode_nf4_u8rel_1row(W_rot)
        else:
            raise ValueError(f"Unsupported core kernel_id={kid!r}")

        if ir.sink_rows and kernel_kind in (NR_DTYPE_INT8_4ROW, NR_DTYPE_NF4_4ROW, NR_DTYPE_NF3_4ROW):
            sidx, sbf16_bytes = encode_sink_rows_bf16(W_pad, ir.sink_rows)
            if len(sidx) > 0:
                sink_idx_buf = np.ascontiguousarray(sidx, dtype=np.uint32)
                sink_bf16_buf = np.frombuffer(sbf16_bytes, dtype=np.uint16).copy()

    w_buf = np.frombuffer(blob, dtype=np.uint8).copy()
    compiled_bytes = max(0, len(blob) - DEFAULT_SENTINEL_BYTES)
    if sink_bf16_buf is not None and kernel_kind != NR_DTYPE_LMH_1BIT_SKIP:
        compiled_bytes += int(sink_bf16_buf.nbytes)

    audit_report = {
        "clean": True,
        "backend": "core_avx2_runtime",
        "batch1_kernel": ir.batch1_kernel,
        "batch_gt1_kernel": ir.batch_gt1_kernel,
        "warnings": [],
    }
    return CompiledMatrix(
        ir=ir,
        backend="core_avx2",
        orig_bytes=orig_bytes,
        compiled_bytes=compiled_bytes,
        audit_report=audit_report,
        bias_orig=b_orig,
        bias_pad=b_pad,
        kernel_kind=kernel_kind,
        rot_mode_id=rot_id,
        rot_tag=rot_tag,
        w_buf=w_buf,
        sink_idx_buf=sink_idx_buf,
        sink_bf16_buf=sink_bf16_buf,
        s1_xor_buf=s1_xor,
        lmhead_skip_k=skip_k,
    )


# ==============================================================================
# Fused W_gate + W_up Single-Pass Slab (`fused_nta`, 0 B Duplicate Storage!)
# ==============================================================================
class CompiledFusedPair:
    """
    Single-pass fused W_gate + W_up NF4 u8_rel 4-row handle sharing ONE slab across
    BOTH batch==1 GEMV (`nr_gemv_fused_wgate_wup_nf4_u8rel_4row_nta`) and
    batch>1 GEMM (`nr_gemm_fused_wgate_wup_nf4_u8rel_4row_k8`) with 0 B duplicate storage.
    """

    def __init__(
        self,
        *,
        ir: FusedPairIR,
        w_buf: np.ndarray,
        bias_gate_pad: np.ndarray | None,
        bias_up_pad: np.ndarray | None,
        s1_xor_buf: np.ndarray | None,
        rot_mode_id: int,
        rot_tag: int,
        orig_bytes: int,
        compiled_bytes: int,
        do_swiglu: bool = True,
    ) -> None:
        self.ir = ir
        self.orig_m = ir.shape.orig_m
        self.orig_n = ir.shape.orig_n
        self.pad_m = ir.shape.pad_m
        self.pad_n = ir.shape.pad_n
        self._w_buf = w_buf
        self._bias_gate_pad = bias_gate_pad
        self._bias_up_pad = bias_up_pad
        self._s1_xor_buf = s1_xor_buf
        self._rot_mode_id = int(rot_mode_id)
        self._rot_tag = int(rot_tag)
        self.orig_bytes = int(orig_bytes)
        self.compiled_bytes = int(compiled_bytes)
        self.do_swiglu = bool(do_swiglu)
        self.audit_report = {
            "clean": True,
            "backend": "core_avx2_runtime",
            "batch1_kernel": ir.batch1_kernel,
            "batch_gt1_kernel": ir.batch_gt1_kernel,
            "warnings": [],
        }

    @property
    def compression_ratio(self) -> float:
        return round(float(self.orig_bytes) / float(max(1, self.compiled_bytes)), 3)

    @property
    def info(self) -> dict[str, Any]:
        return {
            "gate_name": self.ir.gate_name,
            "up_name": self.ir.up_name,
            "backend": "core_avx2_fused",
            "kernel_id": "fused_wgate_wup_nf4_u8rel_4row",
            "rot_mode": self.ir.rot_mode,
            "orig_shape": [self.orig_m, self.orig_n],
            "pad_shape": [self.pad_m, self.pad_n],
            "do_swiglu": self.do_swiglu,
            "batch1_kernel": self.ir.batch1_kernel,
            "batch_gt1_kernel": self.ir.batch_gt1_kernel,
            "orig_bytes": self.orig_bytes,
            "compiled_bytes": self.compiled_bytes,
            "compression_ratio": self.compression_ratio,
        }

    def __call__(self, X: Any, do_swiglu: bool | None = None) -> Any:
        x_f32, was_torch, orig_dtype, orig_device = _to_f32_numpy(X)
        if x_f32.ndim < 1 or x_f32.shape[-1] != self.orig_n:
            raise ValueError(f"Expected last dim {self.orig_n}, got shape {x_f32.shape}")

        orig_ndim = x_f32.ndim
        lead_shape = x_f32.shape[:-1]
        if orig_ndim == 1:
            x2d = x_f32.reshape(1, self.orig_n)
            batch = 1
        else:
            batch = int(np.prod(lead_shape))
            x2d = np.ascontiguousarray(x_f32.reshape(batch, self.orig_n), dtype=np.float32)

        use_swiglu = self.do_swiglu if do_swiglu is None else bool(do_swiglu)
        y1 = np.empty((batch, self.orig_m), dtype=np.float32)
        y2 = None if use_swiglu else np.empty((batch, self.orig_m), dtype=np.float32)

        lib = _get_lib()
        p = NrLinearExecParams(
            kernel_kind=NR_DTYPE_FUSED_GATE_UP_NF4,
            rot_mode=self._rot_mode_id,
            orig_m=self.orig_m,
            orig_n=self.orig_n,
            pad_m=self.pad_m,
            pad_n=self.pad_n,
            batch=batch,
            n_sink_rows=0,
            fused_do_swiglu=1 if use_swiglu else 0,
            lmhead_skip_k=0,
            rot_tag=self._rot_tag,
            _pad0=0,
            w_data=self._w_buf.ctypes.data,
            bias=self._bias_gate_pad.ctypes.data if self._bias_gate_pad is not None else 0,
            bias2=self._bias_up_pad.ctypes.data if self._bias_up_pad is not None else 0,
            sink_row_idx=0,
            sink_rows_bf16=0,
            x_in=x2d.ctypes.data,
            y_out=y1.ctypes.data,
            y_out2=y2.ctypes.data if y2 is not None else 0,
            s1_sign_xor=self._s1_xor_buf.ctypes.data if self._s1_xor_buf is not None else 0,
        )
        rc = lib.nr_linear_exec_f32(ctypes.byref(p))
        if rc != 0:
            raise RuntimeError(f"nr_linear_exec_f32 (fused) failed with rc={rc}")

        def _reshape_ret(arr2d: np.ndarray) -> Any:
            shaped = arr2d.reshape(self.orig_m) if orig_ndim == 1 else arr2d.reshape(*lead_shape, self.orig_m)
            return _from_f32_numpy(shaped, was_torch, orig_dtype, orig_device)

        if use_swiglu:
            return _reshape_ret(y1)
        assert y2 is not None
        return _reshape_ret(y1), _reshape_ret(y2)


def compile_fused_swiglu_pair(
    W_gate: Any,
    W_up: Any,
    bias_gate: Any | None = None,
    bias_up: Any | None = None,
    *,
    gate_name: str = "gate_proj",
    up_name: str = "up_proj",
    activation: str = "silu",
    rot_mode: str = "hh1_wd1",
    rot_tag: int = 0,
    do_swiglu: bool = True,
) -> CompiledFusedPair:
    """Compile a paired (W_gate, W_up) into one zero-duplicate A-4a fused_nta slab."""
    Wg32, _, _, _ = _to_f32_numpy(W_gate)
    Wu32, _, _, _ = _to_f32_numpy(W_up)
    if Wg32.ndim != 2 or Wg32.shape != Wu32.shape:
        raise ValueError(f"Fused pair expects matching 2D matrices, got {Wg32.shape} vs {Wu32.shape}")

    bg_arr = _to_f32_numpy(bias_gate)[0].reshape(-1) if bias_gate is not None else None
    bu_arr = _to_f32_numpy(bias_up)[0].reshape(-1) if bias_up is not None else None

    ir = classify_fused_pair(
        Wg32, Wu32, gate_name=gate_name, up_name=up_name,
        activation=activation,
        has_bias_gate=bg_arr is not None, has_bias_up=bu_arr is not None,
        rot_mode=rot_mode,
    )
    Wg_pad, _ = pad_matrix_2d(Wg32, align_m=4, align_n=128)
    Wu_pad, _ = pad_matrix_2d(Wu32, align_m=4, align_n=128)
    bg_pad, _ = pad_bias_1d(bg_arr, align_m=4, pad_m=ir.shape.pad_m)
    bu_pad, _ = pad_bias_1d(bu_arr, align_m=4, pad_m=ir.shape.pad_m)

    rot_id = _ROT_STR_TO_ID.get(rot_mode, NR_ROT_HH1_WD1)
    s1_f64: np.ndarray | None = None
    s1_xor: np.ndarray | None = None
    if rot_id == NR_ROT_HH1_WD1:
        s1_f64, _, s1_xor, _ = make_global_sign_masks(ir.shape.pad_n, tag=rot_tag)

    Wg_rot = apply_transform_rows(Wg_pad, kind=rot_mode, s1=s1_f64, tag=rot_tag)
    Wu_rot = apply_transform_rows(Wu_pad, kind=rot_mode, s1=s1_f64, tag=rot_tag)
    blob = encode_fused_wgate_wup_nf4_u8rel_4row(Wg_rot, Wu_rot)
    w_buf = np.frombuffer(blob, dtype=np.uint8).copy()

    orig_bytes = 2 * Wg32.shape[0] * Wg32.shape[1] * 4
    compiled_bytes = max(0, len(blob) - DEFAULT_SENTINEL_BYTES)
    return CompiledFusedPair(
        ir=ir,
        w_buf=w_buf,
        bias_gate_pad=bg_pad,
        bias_up_pad=bu_pad,
        s1_xor_buf=s1_xor,
        rot_mode_id=rot_id,
        rot_tag=rot_tag,
        orig_bytes=orig_bytes,
        compiled_bytes=compiled_bytes,
        do_swiglu=do_swiglu,
    )
