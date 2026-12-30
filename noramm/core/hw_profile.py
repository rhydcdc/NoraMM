"""Zero-hardcode runtime hardware auto-detector (OS, ABI, ISA, physical cores, cache, HugePages)."""

from __future__ import annotations

import ctypes
import os
import platform
import re
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class HardwareProfile:
    os_name: str
    arch: str
    abi: str
    cpu_model: str
    isa_flags: dict[str, bool] = field(default_factory=dict)
    logical_cpus: int = 1
    physical_cores: int = 1
    p_cores: int = 1
    e_cores: int = 0
    is_hybrid: bool = False
    smt_threads_per_core: int = 1
    l1i_bytes: int = 32 * 1024
    l1d_bytes: int = 32 * 1024
    l2_bytes: int = 512 * 1024
    l3_bytes: int = 16 * 1024 * 1024
    hugepages_supported: bool = False
    hugepage_size_bytes: int = 0
    recommended_threads: int = 1
    wdown_chunks: int = 16
    default_pf_dist: int = 3584

    def has_isa(self, flag: str) -> bool:
        return bool(self.isa_flags.get(flag.lower(), False))

    def to_dict(self) -> dict:
        return asdict(self)


def _normalize_arch(raw: str) -> str:
    m = raw.lower()
    if m in ("amd64", "x86_64", "x64"):
        return "x86_64"
    if m in ("aarch64", "arm64"):
        return "arm64"
    return m or "unknown"


def _detect_windows_cpu_model() -> str:
    try:
        import winreg  # type: ignore

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
        ) as key:
            val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            return str(val).strip()
    except Exception:
        return platform.processor() or "Unknown x86_64 CPU"


def _detect_windows_topology_and_caches() -> dict:
    """
    Query exact physical core count (handling SMT-2 and hybrid P/E cores) and
    L1i/L1d/L2/L3 cache sizes via Win32 GetLogicalProcessorInformationEx.
    """
    result = {
        "physical_cores": max(1, (os.cpu_count() or 2) // 2),
        "p_cores": 0,
        "e_cores": 0,
        "is_hybrid": False,
        "smt_threads_per_core": 1,
        "l1i_bytes": 32 * 1024,
        "l1d_bytes": 32 * 1024,
        "l2_bytes": 512 * 1024,
        "l3_bytes": 16 * 1024 * 1024,
    }
    try:
        k32 = ctypes.windll.kernel32
        k32.GetLogicalProcessorInformationEx.argtypes = [
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        k32.GetLogicalProcessorInformationEx.restype = ctypes.c_int

        def _query_raw(relation: int) -> bytes:
            length = ctypes.c_uint32(0)
            k32.GetLogicalProcessorInformationEx(relation, None, ctypes.byref(length))
            if length.value == 0:
                return b""
            buf = (ctypes.c_ubyte * length.value)()
            ok = k32.GetLogicalProcessorInformationEx(relation, buf, ctypes.byref(length))
            return bytes(buf[: length.value]) if ok else b""

        # RelationProcessorCore == 0
        raw_cores = _query_raw(0)
        if raw_cores:
            off = 0
            eff_classes: list[int] = []
            max_smt = 1
            while off + 8 <= len(raw_cores):
                rel = int.from_bytes(raw_cores[off : off + 4], "little")
                sz = int.from_bytes(raw_cores[off + 4 : off + 8], "little")
                if sz < 8 or off + sz > len(raw_cores):
                    break
                if rel == 0 and sz >= 40:
                    # PROCESSOR_RELATIONSHIP starts at off + 8:
                    #   +0: Flags (u8), +1: EfficiencyClass (u8), +2..21: Reserved, +22: GroupCount (u16)
                    #   +24: GROUP_AFFINITY[0]: Mask (u64 on x64), Group (u16), Reserved[3]
                    eff = raw_cores[off + 9]
                    eff_classes.append(eff)
                    mask = int.from_bytes(raw_cores[off + 32 : off + 40], "little")
                    pop = bin(mask).count("1")
                    if pop > max_smt:
                        max_smt = pop
                off += sz

            if eff_classes:
                n_phys = len(eff_classes)
                unique_eff = sorted(set(eff_classes))
                if len(unique_eff) > 1:
                    hi = unique_eff[-1]
                    p_cnt = sum(1 for e in eff_classes if e == hi)
                    e_cnt = n_phys - p_cnt
                    result["is_hybrid"] = True
                    result["p_cores"] = p_cnt
                    result["e_cores"] = e_cnt
                else:
                    result["is_hybrid"] = False
                    result["p_cores"] = n_phys
                    result["e_cores"] = 0
                result["physical_cores"] = n_phys
                result["smt_threads_per_core"] = max_smt

        # RelationCache == 2
        raw_cache = _query_raw(2)
        if raw_cache:
            off = 0
            l1i = l1d = l2 = l3 = 0
            while off + 8 <= len(raw_cache):
                rel = int.from_bytes(raw_cache[off : off + 4], "little")
                sz = int.from_bytes(raw_cache[off + 4 : off + 8], "little")
                if sz < 8 or off + sz > len(raw_cache):
                    break
                if rel == 2 and sz >= 24:
                    # CACHE_RELATIONSHIP at off + 8:
                    #   +0: Level (u8), +1: Associativity (u8), +2: LineSize (u16)
                    #   +4: CacheSize (u32), +8: Type (u32: 0=Unified,1=Instruction,2=Data,3=Trace)
                    level = raw_cache[off + 8]
                    cache_sz = int.from_bytes(raw_cache[off + 12 : off + 16], "little")
                    ctype = int.from_bytes(raw_cache[off + 16 : off + 20], "little")
                    if level == 1 and ctype == 1:
                        l1i = max(l1i, cache_sz)
                    elif level == 1 and ctype == 2:
                        l1d = max(l1d, cache_sz)
                    elif level == 2:
                        l2 = max(l2, cache_sz)
                    elif level == 3:
                        l3 = max(l3, cache_sz)
                off += sz
            if l1i > 0:
                result["l1i_bytes"] = l1i
            if l1d > 0:
                result["l1d_bytes"] = l1d
            if l2 > 0:
                result["l2_bytes"] = l2
            if l3 > 0:
                result["l3_bytes"] = l3
    except Exception:
        pass
    return result


def _detect_windows_isa_flags(arch: str) -> dict[str, bool]:
    flags = {
        "avx2": False,
        "fma": False,
        "f16c": False,
        "avx512f": False,
        "avx512vnni": False,
        "neon": arch == "arm64",
    }
    if arch != "x86_64":
        return flags

    try:
        k32 = ctypes.windll.kernel32
        flags["avx2"] = bool(k32.IsProcessorFeaturePresent(40))
        flags["avx512f"] = bool(k32.IsProcessorFeaturePresent(41))
    except Exception:
        pass

    # Refine FMA / F16C / AVX512VNNI cleanly via compiler native target macros if gcc is present
    try:
        proc = subprocess.run(
            ["gcc", "-march=native", "-dM", "-E", "-x", "c", "NUL"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode == 0:
            macros = set(re.findall(r"#define\s+(__[A-Z0-9_]+__)\s+1", proc.stdout))
            if "__AVX2__" in macros:
                flags["avx2"] = True
            if "__FMA__" in macros:
                flags["fma"] = True
            if "__F16C__" in macros:
                flags["f16c"] = True
            if "__AVX512F__" in macros:
                flags["avx512f"] = True
            if "__AVX512VNNI__" in macros:
                flags["avx512vnni"] = True
    except Exception:
        # On all x86-64 CPUs supporting AVX2 (Haswell+/Excavator+), FMA3 and F16C are architectural companions
        if flags["avx2"]:
            flags["fma"] = True
            flags["f16c"] = True
    return flags


def _detect_windows_hugepages() -> tuple[bool, int]:
    try:
        k32 = ctypes.windll.kernel32
        k32.GetLargePageMinimum.restype = ctypes.c_size_t
        hp_sz = int(k32.GetLargePageMinimum())
        return hp_sz > 0, hp_sz
    except Exception:
        return False, 0


def _parse_linux_size(text: str) -> int:
    s = text.strip().upper()
    if s.endswith("K"):
        return int(s[:-1]) * 1024
    if s.endswith("M"):
        return int(s[:-1]) * 1024 * 1024
    if s.endswith("G"):
        return int(s[:-1]) * 1024 * 1024 * 1024
    return int(s)


def _detect_linux_info(arch: str) -> dict:
    cpu_model = platform.processor() or "Unknown CPU"
    flags = {
        "avx2": False,
        "fma": False,
        "f16c": False,
        "avx512f": False,
        "avx512vnni": False,
        "neon": arch == "arm64",
    }
    cpuinfo_path = Path("/proc/cpuinfo")
    if cpuinfo_path.exists():
        txt = cpuinfo_path.read_text(encoding="utf-8", errors="ignore")
        m_model = re.search(r"^(?:model name|Hardware)\s*:\s*(.+)$", txt, re.MULTILINE)
        if m_model:
            cpu_model = m_model.group(1).strip()
        m_flags = re.search(r"^(?:flags|Features)\s*:\s*(.+)$", txt, re.MULTILINE)
        if m_flags:
            toks = set(m_flags.group(1).lower().split())
            flags["avx2"] = "avx2" in toks
            flags["fma"] = "fma" in toks
            flags["f16c"] = "f16c" in toks
            flags["avx512f"] = "avx512f" in toks
            flags["avx512vnni"] = "avx512_vnni" in toks or "avx512vnni" in toks
            if "asimd" in toks or "neon" in toks:
                flags["neon"] = True

    # Physical core count from /sys/devices/system/cpu/cpu*/topology
    sys_cpu = Path("/sys/devices/system/cpu")
    core_pairs: set[tuple[str, str]] = set()
    if sys_cpu.exists():
        for cpu_dir in sys_cpu.glob("cpu[0-9]*"):
            topo = cpu_dir / "topology"
            cid = topo / "core_id"
            pid = topo / "physical_package_id"
            if cid.exists() and pid.exists():
                core_pairs.add((pid.read_text().strip(), cid.read_text().strip()))
    logical = os.cpu_count() or 1
    physical = len(core_pairs) if core_pairs else max(1, logical // 2)
    smt = max(1, logical // max(1, physical))

    l1i, l1d, l2, l3 = 32 * 1024, 32 * 1024, 512 * 1024, 16 * 1024 * 1024
    cache_root = sys_cpu / "cpu0" / "cache"
    if cache_root.exists():
        for idx_dir in cache_root.glob("index*"):
            try:
                lvl = int((idx_dir / "level").read_text().strip())
                ctype = (idx_dir / "type").read_text().strip().lower()
                csz = _parse_linux_size((idx_dir / "size").read_text().strip())
                if lvl == 1 and ctype == "instruction":
                    l1i = csz
                elif lvl == 1 and ctype == "data":
                    l1d = csz
                elif lvl == 2:
                    l2 = csz
                elif lvl == 3:
                    l3 = csz
            except Exception:
                continue

    hp_ok, hp_sz = False, 0
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        mtxt = meminfo.read_text(encoding="utf-8", errors="ignore")
        m_sz = re.search(r"^Hugepagesize:\s*(\d+)\s*kB", mtxt, re.MULTILINE)
        m_tot = re.search(r"^HugePages_Total:\s*(\d+)", mtxt, re.MULTILINE)
        if m_sz:
            hp_sz = int(m_sz.group(1)) * 1024
        if m_tot and int(m_tot.group(1)) > 0:
            hp_ok = True
    thp = Path("/sys/kernel/mm/transparent_hugepage/enabled")
    if thp.exists() and "[never]" not in thp.read_text(encoding="utf-8", errors="ignore"):
        hp_ok = True
        if hp_sz == 0:
            hp_sz = 2 * 1024 * 1024

    return {
        "cpu_model": cpu_model,
        "isa_flags": flags,
        "physical_cores": physical,
        "p_cores": physical,
        "e_cores": 0,
        "is_hybrid": False,
        "smt_threads_per_core": smt,
        "l1i_bytes": l1i,
        "l1d_bytes": l1d,
        "l2_bytes": l2,
        "l3_bytes": l3,
        "hugepages_supported": hp_ok,
        "hugepage_size_bytes": hp_sz,
    }


def detect_hardware_profile() -> HardwareProfile:
    """Auto-detect OS, native ABI, CPU ISA, physical cores, cache hierarchy, and tuning defaults."""
    raw_sys = platform.system().lower()
    if raw_sys.startswith("win"):
        os_name = "windows"
    elif raw_sys.startswith("linux"):
        os_name = "linux"
    elif raw_sys.startswith("darwin"):
        os_name = "darwin"
    else:
        os_name = raw_sys or "unknown"

    arch = _normalize_arch(platform.machine())
    if arch == "x86_64":
        abi = "win64" if os_name == "windows" else "sysv"
    elif arch == "arm64":
        abi = "aapcs64"
    else:
        abi = "unknown"

    logical_cpus = os.cpu_count() or 1

    if os_name == "windows":
        cpu_model = _detect_windows_cpu_model()
        topo = _detect_windows_topology_and_caches()
        isa_flags = _detect_windows_isa_flags(arch)
        hp_ok, hp_sz = _detect_windows_hugepages()
    else:
        info = _detect_linux_info(arch)
        cpu_model = info["cpu_model"]
        topo = info
        isa_flags = info["isa_flags"]
        hp_ok = info["hugepages_supported"]
        hp_sz = info["hugepage_size_bytes"]

    phys = max(1, int(topo["physical_cores"]))
    wdown_chunks = max(16, phys)
    l2_b = int(topo["l2_bytes"])
    # Cache-aware streaming prefetch distance for fused W_gate+W_up (3584 B optimal on >=256 KiB L2)
    default_pf_dist = 3584 if l2_b >= 256 * 1024 else 2048

    return HardwareProfile(
        os_name=os_name,
        arch=arch,
        abi=abi,
        cpu_model=cpu_model,
        isa_flags=isa_flags,
        logical_cpus=logical_cpus,
        physical_cores=phys,
        p_cores=int(topo["p_cores"]) if topo["p_cores"] > 0 else phys,
        e_cores=int(topo["e_cores"]),
        is_hybrid=bool(topo["is_hybrid"]),
        smt_threads_per_core=int(topo["smt_threads_per_core"]),
        l1i_bytes=int(topo["l1i_bytes"]),
        l1d_bytes=int(topo["l1d_bytes"]),
        l2_bytes=l2_b,
        l3_bytes=int(topo["l3_bytes"]),
        hugepages_supported=hp_ok,
        hugepage_size_bytes=hp_sz,
        recommended_threads=phys,
        wdown_chunks=wdown_chunks,
        default_pf_dist=default_pf_dist,
    )
