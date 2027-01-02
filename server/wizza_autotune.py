"""Wizza hardware discovery and launch planning. Plans are estimates, not a fit guarantee."""
from __future__ import annotations

if __package__:
    from . import wizza_devices
else:
    import wizza_devices

import copy
import ctypes
import json
import math
import os
import platform
import re
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path
import wizza_library as _library
from typing import Any

if __package__:
    from . import wizza_amd
else:
    import wizza_amd

# ---------------------------------------------------------------------------
# Hardware Profile Data Structures
# ---------------------------------------------------------------------------
ARCH_FAMILIES: dict[int, str] = {
    70: "Volta",
    75: "Turing",
    80: "Ampere",
    86: "Ampere",
    87: "Ampere Orin",
    89: "Ada Lovelace",
    90: "Hopper",
    100: "Blackwell Datacenter",
    101: "Blackwell",
    103: "Blackwell Ultra",
    110: "Blackwell",
    120: "Blackwell",
    121: "Blackwell GB10 (DGX Spark)",
}

SM_PERF_KEYS: tuple[str, ...] = (
    "WIZZA_SM70_PERF",
    "WIZZA_SM75_PERF",
    "WIZZA_SM80_PERF",
    "WIZZA_SM86_PERF",
    "WIZZA_SM89_PERF",
    "WIZZA_SM90_PERF",
    "WIZZA_SM100_PERF",
    "WIZZA_SM120_PERF",
    "WIZZA_SM121_PERF",
)

REQUIRED_CUDA_DLLS: tuple[str, ...] = (
    "cudart64_12.dll",
    "cublas64_12.dll",
    "cublasLt64_12.dll",
)


@dataclass
class GpuDeviceInfo:
    index: int
    name: str
    cc_major: int
    cc_minor: int
    vram_total_mib: int
    vram_free_mib: int
    pcie_gen: int = 4
    pcie_width: int = 16
    uuid: str = ''
    arch: str = ""  # AMD gfx target (gfx1201); empty on NVIDIA

    @property
    def cc(self) -> int:
        return self.cc_major * 10 + self.cc_minor

    @property
    def vram_total_gib(self) -> float:
        return self.vram_total_mib / 1024.0

    @property
    def vram_free_gib(self) -> float:
        return self.vram_free_mib / 1024.0

    @property
    def arch_family(self) -> str:
        if self.arch:
            return "AMD"
        return ARCH_FAMILIES.get(self.cc, "NVIDIA CUDA")

    @property
    def arch_label(self) -> str:
        if self.arch:
            return wizza_amd.arch_label(self.arch)
        return f"{self.arch_family} (sm_{self.cc})" if self.cc > 0 else "NVIDIA CUDA"

    @property
    def is_dgx_spark(self) -> bool:
        low = self.name.lower()
        return self.cc == 121 or ("gb10" in low) or ("dgx spark" in low)

    @property
    def is_uma(self) -> bool:
        return self.is_dgx_spark or self.cc == 87


@dataclass
class HardwareProfile:
    gpus: list[GpuDeviceInfo] = field(default_factory=list)
    ram_total_gib: float = 32.0
    ram_avail_gib: float = 16.0
    cpu_brand: str = "x86_64 CPU"
    logical_cores: int = 8
    is_hybrid_intel: bool = False
    cuda_lib_dirs: list[str] = field(default_factory=list)
    cuda_source: str = "system"

    physical_cores: int = 0
    l3_cores: int = 0

    def visible_gpus(self, env=None):
        if any(g.arch for g in self.gpus):
            return wizza_amd.visible(self.gpus, env or {})
        return wizza_devices.visible(self.gpus, env or {})

    def device(self, index: int) -> GpuDeviceInfo | None:
        return next((g for g in self.gpus if g.index == index), None)

    @property
    def primary_gpu(self) -> GpuDeviceInfo | None:
        return self.gpus[0] if self.gpus else None


@dataclass
class AutoTuneReport:
    enabled: bool
    preset_kind: str
    vram_tier: str
    ram_tier: str
    arch_tier: str
    primary_gpu_index: int
    multi_gpu_indices: list[int]
    cuda_source: str
    kv_mode: str
    max_context: int
    prefill_chunk: str
    prefill_ring: str
    drafter_label: str
    gdn_tc_label: str
    ple_io: str
    conv_cache_mib: int
    changes: list[str]
    warnings: list[str]
    hardware: HardwareProfile
    pool_workers: int | None = None
    calibration: str = "not applicable"
    adaptive_draft: bool = False
    gpu_transport: str = "single"

    def to_dict(self) -> dict[str, Any]:
        g = self.hardware.device(self.primary_gpu_index) or self.hardware.primary_gpu
        return {
            "enabled": self.enabled,
            "preset": self.preset_kind,
            "vram_tier": self.vram_tier,
            "ram_tier": self.ram_tier,
            "arch_tier": self.arch_tier,
            "primary_gpu_index": self.primary_gpu_index,
            "multi_gpu_indices": list(self.multi_gpu_indices),
            "gpu_transport": self.gpu_transport,
            "gpu_count": len(self.hardware.gpus),
            "gpu_name": g.name if g else "Unknown",
            "gpu_arch": g.arch_label if g else "Unknown",
            "vram_total_gib": round(g.vram_total_gib, 1) if g else 0.0,
            "ram_total_gib": round(self.hardware.ram_total_gib, 1),
            "ram_avail_gib": round(self.hardware.ram_avail_gib, 1),
            "cpu_brand": self.hardware.cpu_brand,
            "logical_cores": self.hardware.logical_cores,
            "physical_cores": self.hardware.physical_cores or None,
            "vram_free_gib": round(g.vram_free_gib, 2) if g and g.vram_free_mib >= 0 else None,
            "is_hybrid_intel": self.hardware.is_hybrid_intel,
            "cuda_source": self.cuda_source,
            "plan": {
                "kv": self.kv_mode,
                "max_context": self.max_context,
                "prefill": self.prefill_chunk,
                "prefill_ring": self.prefill_ring,
                "pool_workers": self.pool_workers,
                "calibration": self.calibration,
                "adaptive_draft": self.adaptive_draft,
                "drafter": self.drafter_label,
                "gdn_tc": self.gdn_tc_label,
                "ple_io": self.ple_io,
                "conversation_cache_mib": self.conv_cache_mib,
            },
            "changes": list(self.changes),
            "warnings": list(self.warnings),
        }


# ---------------------------------------------------------------------------
# Zero-Dependency Hardware Detection (NVML + Kernel32 + Registry + CUDA)
# ---------------------------------------------------------------------------
class _MemInfo(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


class _WinMemStat(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def _probe_nvidia_gpus() -> list[GpuDeviceInfo]:
    gpus: list[GpuDeviceInfo] = []
    lib = None
    candidates = [
        r"C:\Windows\System32\nvml.dll",
        r"C:\Program Files\NVIDIA Corporation\NVSMI\nvml.dll",
        "nvml.dll",
        "libnvidia-ml.so.1",
    ]
    for path in candidates:
        if path in ("nvml.dll", "libnvidia-ml.so.1") or os.path.isfile(path):
            try:
                lib = ctypes.CDLL(path)
                break
            except OSError:
                continue
    if lib is None:
        return gpus

    try:
        if lib.nvmlInit_v2() != 0:
            return gpus
        count = ctypes.c_uint(0)
        if lib.nvmlDeviceGetCount_v2(ctypes.byref(count)) != 0:
            return gpus
        for idx in range(int(count.value)):
            h = ctypes.c_void_p()
            if lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(idx), ctypes.byref(h)) != 0:
                continue
            buf = ctypes.create_string_buffer(128)
            name = f"NVIDIA GPU #{idx}"
            if lib.nvmlDeviceGetName(h, buf, ctypes.c_uint(128)) == 0:
                name = buf.value.decode("utf-8", errors="replace").strip()
            maj, mn = ctypes.c_int(0), ctypes.c_int(0)
            try:
                lib.nvmlDeviceGetCudaComputeCapability(h, ctypes.byref(maj), ctypes.byref(mn))
            except Exception:
                pass
            mem = _MemInfo()
            v_tot, v_free = 0, -1
            if lib.nvmlDeviceGetMemoryInfo(h, ctypes.byref(mem)) == 0:
                v_tot = int(mem.total // 1048576)
                v_free = int(mem.free // 1048576)
            gen, width = ctypes.c_uint(4), ctypes.c_uint(16)
            try:
                if lib.nvmlDeviceGetMaxPcieLinkGeneration(h, ctypes.byref(gen)) != 0:
                    gen.value = 4
                if lib.nvmlDeviceGetMaxPcieLinkWidth(h, ctypes.byref(width)) != 0:
                    width.value = 16
            except Exception:
                pass
            identity = ctypes.create_string_buffer(96)
            try:
                if lib.nvmlDeviceGetUUID(h, identity, len(identity)):
                    identity.value = b""
            except AttributeError:
                pass
            gpus.append(
                GpuDeviceInfo(
                    index=idx,
                    name=name,
                    cc_major=int(maj.value),
                    cc_minor=int(mn.value),
                    vram_total_mib=v_tot,
                    vram_free_mib=v_free,
                    pcie_gen=int(gen.value),
                    pcie_width=int(width.value),
                    uuid=identity.value.decode('ascii', 'ignore'),
                )
            )
    except Exception:
        pass
    finally:
        try:
            lib.nvmlShutdown()
        except Exception:
            pass
    return gpus


def _linux_memory_budget(total, available, base=Path("/sys/fs/cgroup"), membership=Path("/proc/self/cgroup")):
    # A container may expose host MemAvailable. Respect each visible cgroup v2
    # ancestor, including a container whose mount already starts at its own root.
    try:
        rel = next(row[3:] for row in membership.read_text().splitlines() if row.startswith("0::"))
        group = base / rel.lstrip("/")
        if ".." in group.parts:
            return total, available
        while True:
            limit = group / "memory.max"
            if limit.is_file():
                raw = limit.read_text().strip()
                if raw.isdecimal():
                    cap = int(raw)
                    total = min(total, cap / 2**30)
                    used = int((group / "memory.current").read_text())
                    available = min(available, max(0, cap - used) / 2**30)
            if group == base:
                break
            group = group.parent
    except (OSError, StopIteration, ValueError):
        pass
    return total, available


def _probe_ram() -> tuple[float, float]:
    if sys.platform == "win32":
        try:
            ms = _WinMemStat()
            ms.dwLength = ctypes.sizeof(_WinMemStat)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                return (
                    round(ms.ullTotalPhys / (1024**3), 2),
                    round(ms.ullAvailPhys / (1024**3), 2),
                )
        except Exception:
            pass
    else:
        try:
            info: dict[str, int] = {}
            with open("/proc/meminfo", encoding="utf-8") as fh:
                for line in fh:
                    parts = line.split()
                    if len(parts) >= 2:
                        info[parts[0].rstrip(":")] = int(parts[1])
            tot = info.get("MemTotal", 0) / (1024**2)
            avail = info.get("MemAvailable", info.get("MemFree", 0)) / (1024**2)
            if tot > 0:
                if sys.platform.startswith("linux"):
                    tot, avail = _linux_memory_budget(tot, avail)
                return round(tot, 2), round(avail, 2)
        except Exception:
            pass
    return 32.0, 16.0


def _linux_l3_cores(cpus, base=Path("/sys/devices/system/cpu")):
    domains = {}
    try:
        for cpu in cpus:
            folder = base / f"cpu{cpu}"
            l3 = next(p for p in (folder / "cache").glob("index*")
                      if (p / "level").read_text().strip() == "3")
            domain = (l3 / "shared_cpu_list").read_text().strip()
            core = tuple(int((folder / "topology" / key).read_text())
                         for key in ("physical_package_id", "core_id"))
            domains.setdefault(domain, set()).add(core)
        widths = {len(cores) for cores in domains.values()}
        if (len(domains) > 1 and len(widths) == 1
                and len(set().union(*domains.values())) == len(domains) * min(widths)):
            return min(widths)
    except (OSError, ValueError, StopIteration):
        pass
    return 0


def _l3_cores() -> int:
    """Physical cores per L3 for symmetric cache domains visible to this process."""
    if sys.platform.startswith("linux") and hasattr(os, "sched_getaffinity"):
        try:
            return _linux_l3_cores(os.sched_getaffinity(0))
        except OSError:
            return 0
    if sys.platform != "win32" or ctypes.sizeof(ctypes.c_size_t) != 8:
        return 0
    lib = ctypes.WinDLL("kernel32", use_last_error=True)
    if lib.GetActiveProcessorGroupCount() != 1:
        return 0
    affinity, system = ctypes.c_size_t(), ctypes.c_size_t()
    if not lib.GetProcessAffinityMask(ctypes.c_void_p(-1), ctypes.byref(affinity), ctypes.byref(system)):
        return 0
    if affinity.value != system.value:
        return 0
    # SYSTEM_LOGICAL_PROCESSOR_INFORMATION (Win64): mask, relation, 4 bytes padding, 16-byte union.
    size = ctypes.c_ulong()
    query = lib.GetLogicalProcessorInformation
    query(None, ctypes.byref(size))
    if not size.value or size.value % 32:
        return 0
    buf = ctypes.create_string_buffer(size.value)
    if not query(buf, ctypes.byref(size)):
        return 0
    rows = list(struct.iter_unpack("<QI4x16s", buf.raw[:size.value]))
    cores = [mask for mask, rel, _ in rows if rel == 0]
    caches = [mask for mask, rel, data in rows if rel == 2 and data[0] == 3]
    widths = {sum(bool(core & cache) for core in cores) for cache in caches}
    if len(caches) < 2 or len(widths) != 1 or len(cores) != len(caches) * min(widths):
        return 0
    return min(widths)


def _available_cores(logical: int) -> tuple[int, int]:
    """Count distinct cores in the process affinity. Unknown topology returns zero."""
    try:
        if sys.platform == "win32":
            lib = ctypes.WinDLL("kernel32", use_last_error=True)
            affinity, system = ctypes.c_size_t(), ctypes.c_size_t()
            if not lib.GetProcessAffinityMask(ctypes.c_void_p(-1), ctypes.byref(affinity), ctypes.byref(system)):
                return logical, 0
            # GROUP_AFFINITY in a single processor group. Avoid guessing on multi-group hosts.
            if lib.GetActiveProcessorGroupCount() != 1:
                return logical, 0
            logical = max(1, bin(affinity.value).count("1"))
            size = ctypes.c_ulong()
            query = lib.GetLogicalProcessorInformationEx
            query(0, None, ctypes.byref(size))  # RelationProcessorCore
            buf = ctypes.create_string_buffer(size.value)
            if not query(0, buf, ctypes.byref(size)):
                return logical, 0
            pos = physical = 0
            while pos < size.value:
                rel, length = struct.unpack_from("<II", buf, pos)
                if rel != 0 or length < 32 + ctypes.sizeof(ctypes.c_size_t) or pos + length > size.value:
                    return logical, 0
                mask = ctypes.c_size_t.from_buffer(buf, pos + 32).value
                physical += bool(mask & affinity.value)
                pos += length
            return logical, min(physical, logical)
        if hasattr(os, "sched_getaffinity"):
            available = os.sched_getaffinity(0)
            logical = max(1, len(available))
            cores = set()
            for cpu in available:
                topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
                cores.add(tuple(int((topology / field).read_text()) for field in ("physical_package_id", "core_id")))
            return logical, len(cores)
    except (OSError, ValueError, AttributeError, struct.error):
        pass
    return logical, 0


def _probe_cpu() -> tuple[str, int, bool]:
    logical = os.cpu_count() or 8
    mach = (platform.machine() or "").lower()
    brand = "ARM64 CPU" if mach in ("aarch64", "arm64") else "x86_64 CPU"
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as k:
                val, _ = winreg.QueryValueEx(k, "ProcessorNameString")
                brand = re.sub(r"\s+", " ", str(val)).strip()
        except Exception:
            pass
    else:
        try:
            cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
            m = re.search(r"^(?:model name|Hardware)\s*:\s*(.+)$", cpuinfo, re.M)
            if m:
                brand = re.sub(r"\s+", " ", m.group(1)).strip()
            elif mach in ("aarch64", "arm64"):
                # NVIDIA DGX Spark Grace CPU (10x Cortex-X925 + 10x Cortex-A725 = 20 cores)
                if "0xd85" in cpuinfo.lower() or "0xd87" in cpuinfo.lower() or logical == 20:
                    brand = "NVIDIA Grace ARM64 (Cortex-X925/A725)"
                else:
                    brand = f"ARM64 Neoverse/Grace ({logical}C)"
        except Exception:
            pass
    # Detect Intel hybrid P-core + E-core CPUs (12th/13th/14th Gen Core & Core Ultra)
    is_hybrid = False
    if "intel" in brand.lower():
        if re.search(r"core\(tm\)\s+ultra|i[3579]-1[234]\d{2,3}", brand, re.I):
            is_hybrid = True
    return brand, logical, is_hybrid


def _has_cuda_dlls(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    if sys.platform == "win32":
        if all((directory / dll).is_file() for dll in REQUIRED_CUDA_DLLS):
            return True
        # Also recognize CUDA 13 runtime DLLs on Windows
        return all((directory / dll).is_file() for dll in ("cudart64_13.dll", "cublas64_13.dll", "cublasLt64_13.dll"))
    # Linux (including DGX Spark ARM64 / x86_64 datacenter)
    has_rt = any(directory.glob("libcudart.so*"))
    has_blas = any(directory.glob("libcublas.so*"))
    return has_rt and has_blas


def discover_cuda_lib_dirs(wizza_root: Path, configured_dirs: list[str] | None = None) -> tuple[list[str], str]:
    """Locate CUDA 12/13 runtime libraries: bundled bin/ first, then configured dirs, then auto-scan."""
    found: list[str] = []
    source = "system-path"

    def _add(p: Path, label: str) -> None:
        nonlocal source
        sp = str(p.resolve())
        if sp not in found and p.is_dir():
            if not found and _has_cuda_dlls(p):
                source = label
            found.append(sp)

    # 1. Bundled directly inside wizza-engine/bin (100% portable, zero CUDA Toolkit required!)
    bin_dir = wizza_root / "bin"
    if _has_cuda_dlls(bin_dir):
        _add(bin_dir, "bin\\ (bundled)" if sys.platform == "win32" else "bin/ (bundled)")

    # 2. Configured lib_dirs that exist on this host
    for raw in configured_dirs or []:
        p = Path(raw)
        if not p.is_absolute():
            p = (wizza_root / p).resolve()
        if _has_cuda_dlls(p):
            _add(p, f"CUDA ({p.parent.name})" if p.name.lower() in ("bin", "lib64") else str(p.name))

    # 3. Environment CUDA_PATH / CUDA_HOME / CUDA_PATH_V13_* / CUDA_PATH_V12_*
    sub_dir = "bin" if sys.platform == "win32" else "lib64"
    env_candidates: list[tuple[str, Path]] = []
    for k, v in os.environ.items():
        if k in ("CUDA_PATH", "CUDA_HOME") or k.startswith(("CUDA_PATH_V13", "CUDA_PATH_V12")):
            bp = Path(v) / sub_dir
            if _has_cuda_dlls(bp):
                env_candidates.append((k, bp))
    for k, bp in sorted(env_candidates, reverse=True):
        _add(bp, f"env {k}")

    # 4. Standard NVIDIA CUDA Toolkit installation directory (newest v13.x / v12.x first)
    if sys.platform == "win32":
        toolkit_root = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
        if toolkit_root.is_dir():
            vers: list[tuple[tuple[int, ...], Path]] = []
            for sub in toolkit_root.iterdir():
                m = re.match(r"^v(1[23])\.(\d+)$", sub.name, re.I)
                if m and _has_cuda_dlls(sub / "bin"):
                    vers.append(((int(m.group(1)), int(m.group(2))), sub / "bin"))
            for _ver, bp in sorted(vers, reverse=True):
                _add(bp, f"CUDA {bp.parent.name}")
    else:
        for cand_str in (
            "/usr/local/cuda/lib64",
            "/usr/local/cuda-13/lib64",
            "/usr/local/cuda-12/lib64",
            "/usr/lib/aarch64-linux-gnu",
            "/usr/lib/x86_64-linux-gnu",
        ):
            cp = Path(cand_str)
            if _has_cuda_dlls(cp):
                _add(cp, f"CUDA ({cp.parent.name if cp.name == 'lib64' else cp.name})")

    # 5. Keep any remaining existing configured dirs even if partial
    for raw in configured_dirs or []:
        p = Path(raw)
        if not p.is_absolute():
            p = (wizza_root / p).resolve()
        if p.is_dir() and str(p) not in found:
            found.append(str(p))

    return found, source


def probe_hardware(wizza_root: Path, configured_lib_dirs: list[str] | None = None) -> HardwareProfile:
    gpus = _probe_nvidia_gpus()
    amd = []
    if not gpus and sys.platform.startswith("linux"):
        amd = gpus = [GpuDeviceInfo(**g) for g in wizza_amd.probe_amd_gpus()]
    ram_tot, ram_avail = _probe_ram()
    # On UMA systems (DGX Spark GB10 sm_121 / Jetson Orin sm_87), NVML may report 0 discrete VRAM
    # because GPU and CPU share unified memory. Populate from host unified RAM so tiering never under-sizes.
    for g in gpus:
        if g.is_uma and g.vram_total_mib <= 0 and ram_tot > 0:
            g.vram_total_mib = int(round(ram_tot * 1024))
            g.vram_free_mib = int(round(ram_avail * 1024))
    cpu_brand, logical, is_hybrid = _probe_cpu()
    logical, physical = _available_cores(logical)
    # On AMD keep the configured lib_dirs and add no CUDA runtime to the engine's library path.
    cuda_dirs, cuda_src = ([], "ROCm") if amd else discover_cuda_lib_dirs(wizza_root, configured_lib_dirs)
    return HardwareProfile(
        gpus=gpus,
        ram_total_gib=ram_tot,
        ram_avail_gib=ram_avail,
        cpu_brand=cpu_brand,
        logical_cores=logical,
        physical_cores=physical,
        l3_cores=_l3_cores(),
        is_hybrid_intel=is_hybrid,
        cuda_lib_dirs=cuda_dirs,
        cuda_source=cuda_src,
    )


# ---------------------------------------------------------------------------
# CLI Arg List Helpers
# ---------------------------------------------------------------------------
_VALUE_FLAGS: set[str] = {
    "--pack", "--native", "--native-dense-gguf", "--ple-gguf", "--ple-io",
    "--expert-profile", "--expert-cache", "--mtp", "--mtp-q4", "--mtp-draft-vocab",
    "--spec-min-p", "--suffix-draft", "--lookup-chain", "--lookup-max-t", "--prefill", "--kv",
    "--kv-resident", "--max-context", "--vram-reserve-mib", "--conversation-cache-mib",
    "--conversation-cache-min-free-mib", "--draft", "--draft-model", "--draft-tap",
    "--draft-fallback", "--spec", "--draft-cap", "--draft-conf", "--draft-mtp-spec",
    "--draft-mtp-min-p", "--lookup-sizes", "--pcie-frac", "--gpu", "--ram-keep-gib",
    "--pool-affinity", "--host-core", "--pool-workers",
    "--expert-cache-device1", "--expert-cache-device2",
    "--expert-cache-device3",
    "--model", "--spec-draft-ngl", "--spec-draft-n-min", "--spec-draft-p-min",
    "-m", "-ngl", "-c", "-np", "-b", "-ub", "-fa", "-ctk", "-ctv", "-t", "-tb",
    "-ot", "--moe-cache-mib", "--moe-cache-cpu-share", "--chat-template-file",
    "--reasoning-format", "--reasoning-effort",
    "-md", "--model-draft", "--spec-draft-model", "--spec-type", "-otd",
    "--spec-draft-n-max", "--spec-draft-n-ubatch", "--spec-draft-sampling",
    "--spec-ngram-mod-n-match", "--spec-ngram-mod-n-min", "--spec-ngram-mod-n-max",
    "-ctkd", "-ctvd", "-lm", "-fitt", "-fitc", "--poll", "--prio", "--override-kv", "-fit", "-ngld",
    "-mg", "--main-gpu", "-sm", "--split-mode", "-ts", "--tensor-split",
    "-dev", "--device", "-ncffn", "--n-cpu-ffn",
}


def _get_arg(args: list[str], flag: str, default: str | None = None) -> str | None:
    if flag in args:
        idx = args.index(flag)
        if idx + 1 < len(args):
            return str(args[idx + 1])
    return default


def _set_arg(args: list[str], flag: str, value: str | None) -> None:
    """Set `--flag value` (value=str), toggle boolean `--flag` (value=''), or remove (value=None)."""
    out: list[str] = []
    i = 0
    found = False
    while i < len(args):
        if args[i] == flag:
            found = True
            has_val = flag in _VALUE_FLAGS and i + 1 < len(args) and not str(args[i + 1]).startswith("--")
            if value is not None:
                out.append(flag)
                if value != "":
                    out.append(str(value))
            i += 2 if has_val else 1
            continue
        out.append(args[i])
        i += 1
    if not found and value is not None:
        out.append(flag)
        if value != "":
            out.append(str(value))
    args[:] = out


def _infer_preset_kind(cfg: dict[str, Any], cfg_path: Path | None) -> str:
    if cfg.get("qwen4_preset") in ("focus", "hyper", "turbo", "lossless"):
        return cfg["qwen4_preset"]
    stem = (cfg_path.stem.lower() if cfg_path else "")
    if "focus" in stem:
        return "focus"
    if "lossless" in stem:
        return "lossless"
    if "turbo" in stem:
        return "turbo"
    if "hyper" in stem:
        return "hyper"
    env = cfg.get("env") or {}
    args = [str(a) for a in (cfg.get("args") or [])]
    if _get_arg(args, "--draft") == "dflash2":
        rp_val = 0.0
        try:
            rp_val = float(env.get("WIZZA_ROUTE_PRIOR", 0) or 0)
        except (TypeError, ValueError):
            rp_val = 0.0
        if rp_val <= 0.0:
            return "focus" if env.get("WIZZA_GDN_TC") == "1" else "lossless"
    try:
        rp = float(env.get("WIZZA_ROUTE_PRIOR", 0))
        if rp >= 2.0:
            return "turbo"
    except (TypeError, ValueError):
        pass
    return "hyper"


def _pick_primary_gpu(gpus: list[GpuDeviceInfo], preferred_idx: int | None) -> tuple[GpuDeviceInfo | None, list[int]]:
    """Select the strongest supported NVIDIA GPU (cc >= 75) and list usable peer GPUs."""
    if not gpus:
        return None, []
    supported = [g for g in gpus if g.cc >= 75]
    pool = supported if supported else gpus
    # Do not put a busy card ahead of a usable one solely because its label says 24 GB.
    def capacity(g: GpuDeviceInfo) -> int:
        return int(_tier_memory(g) * 1024)
    ranked = sorted(pool, key=lambda g: (capacity(g), g.cc, -g.index), reverse=True)
    primary = ranked[0]
    if preferred_idx is not None:
        for g in pool:
            if g.index == preferred_idx and capacity(g) >= capacity(primary) - 512:
                primary = g
                break
    peers = [g.index for g in ranked if g.index != primary.index and g.cc >= 75 and not g.is_uma and capacity(g) >= 5500][:3]
    return primary, peers


# ---------------------------------------------------------------------------
# Fast GGUF Model Spec Inspector & Real VRAM Budget Solver (AutoTune v3)
# ---------------------------------------------------------------------------
_GGUF_SCALAR_SIZES: dict[int, int] = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_GGUF_SCALAR_FMT: dict[int, str] = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
    6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
}
_SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.I)
# GGML tensor types accelerated by llama.cpp AVX-512/AVX2/NEON CPU_REPACK: Q4_0=2, Q4_K=12, IQ4_XS=23
_CPU_REPACK_GGML_TYPES: frozenset[int] = frozenset({2, 12, 23})
_KV_BYTES_PER_ELEM: dict[str, float] = {
    "f32": 4.0,
    "f16": 2.0,
    "bf16": 2.0,
    "f8_e4m3": 1.0,
    "q8_0": 34.0 / 32.0,
    "q4_0": 18.0 / 32.0,
    "q4_1": 20.0 / 32.0,
    "iq4_nl": 18.0 / 32.0,
}


@dataclass
class GgufModelSpec:
    path: Path
    arch: str = "unknown"
    name: str = ""
    file_type: int = -1
    block_count: int = 0
    nextn_predict_layers: int = 0
    expert_count: int = 0
    expert_used: int = 0
    context_length: int = 32768
    embedding_length: int = 0
    head_count: int = 0
    head_count_kv_per_layer: list[int] = field(default_factory=list)
    key_length: int = 128
    value_length: int = 128
    sliding_window: int = 0
    swa_mask: list[bool] = field(default_factory=list)
    ssm_layer_count: int = 0
    shard_count: int = 1
    total_gib: float = 0.0
    token_embd_gib: float = 0.0
    non_expert_gib: float = 0.0
    # Dense CPU_REPACK eligible FFN blocks: (block_idx, total_ffn_gib)
    repack_ffn_blocks: list[tuple[int, float]] = field(default_factory=list)
    # Blocks with only a subset of FFN weights repack-eligible: (block_idx, subset_gib, tensor_suffixes)
    repack_partial_blocks: list[tuple[int, float, tuple[str, ...]]] = field(default_factory=list)
    is_ple_only: bool = False
    is_dflash_draft: bool = False
    base_name: str = ""
    vocab_size: int = 0
    draft_block_size: int = 0
    draft_layers: tuple[int, ...] = ()
    selector_rank: int = 0
    selector_top_k: int = 0
    selector_prev: tuple[int, ...] = ()
    selector_next: tuple[int, ...] = ()
    draft_fc: tuple[int, ...] = ()
    dense_types: tuple[int, ...] = ()
    mixed_expert_gate_up: bool = False
    recurrent_layers: list[bool] = field(default_factory=list)
    full_attention_interval: int = 4

    @property
    def is_moe(self) -> bool:
        return self.expert_count > 0

    @property
    def swa_layer_count(self) -> int:
        return sum(1 for x in self.swa_mask if x)


_GGUF_SPEC_CACHE: dict[tuple, GgufModelSpec] = {}


def _skip_gguf_string_array(fh: Any, count: int) -> None:
    """Fast buffered skip of large GGUF string arrays (e.g. 300K+ BPE merges) without truncation."""
    if count <= 0:
        return
    buf = bytearray()
    pos = 0
    rem = count
    chunk_sz = 4 * 1024 * 1024
    while rem > 0:
        avail = len(buf) - pos
        if avail < 8:
            if pos > 0:
                del buf[:pos]
                pos = 0
            more = fh.read(chunk_sz)
            if not more:
                return
            buf.extend(more)
            avail = len(buf)
            if avail < 8:
                return
        slen = int.from_bytes(buf[pos : pos + 8], "little")
        need = 8 + slen
        if pos + need <= len(buf):
            pos += need
            rem -= 1
        else:
            # Seek past the unread tail of this string directly
            skip_beyond = need - (len(buf) - pos)
            buf.clear()
            pos = 0
            fh.seek(skip_beyond, 1)
            rem -= 1
    # Rewind any over-read bytes in buf back to the exact end of the array
    unread = len(buf) - pos
    if unread > 0:
        fh.seek(-unread, 1)


def _scan_shard_tensors(
    shard_path: Path,
    *,
    read_kv: bool = False,
    directory: dict | None = None,
) -> tuple[dict[str, Any], int, list[tuple[str, int, int]]]:
    """Read GGUF KV metadata (optional) and (tensor_name, ggml_type, exact_byte_size) from one shard."""
    kv_wanted: dict[str, Any] = {}
    tensor_rows: list[tuple[str, int, int]] = []
    n_tensors = 0
    fsize = shard_path.stat().st_size
    with shard_path.open("rb") as fh:
        hdr = fh.read(24)
        if len(hdr) < 24 or hdr[:4] != b"GGUF":
            return kv_wanted, 0, tensor_rows
        _magic, _ver, n_tensors, n_kv = struct.unpack("<4sIQQ", hdr)

        if _ver not in (2, 3) or n_tensors > fsize // 32 or n_kv > fsize // 13:
            raise ValueError("Invalid GGUF header")

        def rstr(skip: bool = False) -> str:
            raw_n = fh.read(8)
            if len(raw_n) < 8:
                return ""
            n = struct.unpack("<Q", raw_n)[0]
            if skip or n > 16 * 1024 * 1024:
                fh.seek(n, 1)
                return ""
            return fh.read(n).decode("utf-8", errors="replace")

        def read_val(t: int, keep: bool) -> Any:
            if t == 8:
                return rstr(skip=not keep)
            if t == 9:
                raw_ah = fh.read(12)
                if len(raw_ah) < 12:
                    return None
                et, cnt = struct.unpack("<IQ", raw_ah)
                if cnt > fsize or (et not in _GGUF_SCALAR_SIZES and et != 8):
                    raise ValueError("Invalid or unsupported GGUF array")
                if et in _GGUF_SCALAR_SIZES:
                    sz = _GGUF_SCALAR_SIZES[et]
                    if keep and cnt <= 512:
                        raw_arr = fh.read(sz * cnt)
                        if len(raw_arr) == sz * cnt:
                            return list(struct.unpack("<" + _GGUF_SCALAR_FMT[et][1] * cnt, raw_arr))
                        return None
                    fh.seek(sz * cnt, 1)
                    return None
                _skip_gguf_string_array(fh, cnt)
                return None
            sz = _GGUF_SCALAR_SIZES.get(t)
            if not sz:
                raise ValueError("Unsupported GGUF metadata type")
            if not keep:
                fh.seek(sz, 1)
                return None
            b = fh.read(sz)
            if len(b) < sz:
                return None
            return struct.unpack(_GGUF_SCALAR_FMT[t], b)[0]

        for _ in range(n_kv):
            k = rstr()
            raw_vt = fh.read(4)
            if len(raw_vt) < 4:
                return kv_wanted, n_tensors, tensor_rows
            vt = struct.unpack("<I", raw_vt)[0]
            keep = read_kv and (not k.startswith("tokenizer.")) and (
                k in ("general.architecture", "general.name", "general.type", "general.file_type",
                      "general.base_model.0.name", "dflash.block_size", "dflash.target_layers",
                      "dflash.selector_rank", "dflash.selector_top_k", "dflash2.block_size",
                      "dflash2.target_layers", "dflash2.selector_rank", "dflash2.selector_top_k")
                or any(
                    k.endswith(suf)
                    for suf in (
                        ".block_count",
                        ".nextn_predict_layers",
                        ".expert_count",
                        ".expert_used_count",
                        ".context_length",
                        ".embedding_length",
                        ".attention.head_count",
                        ".attention.head_count_kv",
                        ".attention.key_length",
                        ".attention.value_length",
                        ".attention.sliding_window",
                        ".attention.sliding_window_pattern",
                        ".attention.recurrent_layers",
                        ".full_attention_interval",
                    )
                )
            )
            keep |= k in ("general.alignment", "split.no", "split.count", "split.tensors.count")
            if directory is not None and directory.get("index_metadata"):
                start = fh.tell()
                v = read_val(vt, keep=keep)
                meta = directory.setdefault("metadata", {})
                if k in meta or fh.tell() > fsize:
                    raise ValueError("Invalid GGUF metadata entry")
                meta[k] = (vt, start, fh.tell())
            else:
                v = read_val(vt, keep=keep)
            if keep:
                kv_wanted[k] = v

        raw_tensors: list[tuple[str, int, int]] = []
        if directory is not None:
            directory.update(start=fh.tell(), records={})
        for _ in range(n_tensors):
            entry = fh.tell()
            tname = rstr()
            raw_nd = fh.read(4)
            if len(raw_nd) < 4:
                break
            nd = struct.unpack("<I", raw_nd)[0]
            if not 1 <= nd <= 4:
                raise ValueError("Invalid tensor dimensions")
            if tname in ("token_embd.weight", "output.weight", "selector_predecessor.weight",
                         "selector_successor.weight", "fc.weight"):
                kv_wanted["shape:"+tname] = struct.unpack("<"+"Q"*nd, fh.read(8*nd))
            else:
                fh.seek(8 * nd, 1)
            raw_to = fh.read(12)
            if len(raw_to) < 12:
                break
            ttype, toff = struct.unpack("<IQ", raw_to)
            raw_tensors.append((tname, ttype, toff))

            if directory is not None:
                if not tname or tname in directory["records"] or "\ufffd" in tname:
                    raise ValueError("Invalid or repeated tensor name")
                directory["records"][tname] = (entry, fh.tell() - 8, toff)

        alignment = int(kv_wanted.get("general.alignment", 32))
        if alignment < 1 or alignment > 1048576 or alignment & (alignment - 1):
            raise ValueError("Bad GGUF alignment")
        data_start = (fh.tell() + alignment - 1) & -alignment
        if directory is not None:
            directory.update(end=fh.tell(), data=data_start, alignment=alignment)
        if raw_tensors:
            raw_tensors.sort(key=lambda x: x[2])
            data_bytes = max(0, fsize - data_start)
            for idx, (tname, ttype, toff) in enumerate(raw_tensors):
                next_off = raw_tensors[idx + 1][2] if idx + 1 < len(raw_tensors) else data_bytes
                tensor_rows.append((tname, ttype, max(0, next_off - toff)))

    return kv_wanted, n_tensors, tensor_rows


def inspect_gguf_spec(path: Path) -> GgufModelSpec:
    """Inspect any GGUF (single or multi-shard) in ~5-40 ms: architecture, exact KV geometry & per-block tensor types."""
    spec = GgufModelSpec(path=path, name=path.stem)
    if not path.is_file():
        return spec

    shards: list[Path] = []
    m = _SHARD_RE.search(path.name)
    if m:
        total_shards = int(m.group(2))
        prefix = path.name[: m.start()]
        for s_idx in range(1, total_shards + 1):
            cand = path.parent / f"{prefix}-{s_idx:05d}-of-{total_shards:05d}.gguf"
            if cand.is_file():
                shards.append(cand)
    if not shards:
        shards = [path]

    stamps = [(p.resolve(), p.stat()) for p in shards]
    cache_key = tuple((str(p), st.st_size, st.st_mtime_ns, st.st_ino) for p, st in stamps)
    cached = _GGUF_SPEC_CACHE.get(cache_key)
    if cached is not None:
        return cached
    spec.shard_count = len(shards)
    tot_bytes = sum(st.st_size for _, st in stamps)
    spec.total_gib = round(tot_bytes / (1024**3), 3)

    try:
        kv_wanted, n_tensors_first, all_tensors = _scan_shard_tensors(shards[0], read_kv=True)
        for extra_shard in shards[1:]:
            try:
                _kv2, _nt2, t2 = _scan_shard_tensors(extra_shard, read_kv=False)
                all_tensors.extend(t2)
                kv_wanted.update({k: v for k, v in _kv2.items() if k.startswith("shape:")})
            except Exception:
                pass

        arch = str(kv_wanted.get("general.architecture") or "unknown").strip()
        spec.arch = arch
        if kv_wanted.get("general.name"):
            spec.name = str(kv_wanted["general.name"]).strip()
        if kv_wanted.get("general.file_type") is not None:
            spec.file_type = int(kv_wanted["general.file_type"])

        spec.block_count = int(kv_wanted.get(f"{arch}.block_count") or 0)
        if not 0 <= spec.block_count <= 65536:
            spec.block_count = 0
            raise ValueError("Invalid GGUF block count")
        if (arch == "qwen4exp" and spec.block_count == 41
                and kv_wanted.get("qwen4exp.nextn_predict_layers") == 1
                and any(name == "blk.40.nextn.eh_proj.weight" for name, _, _ in all_tensors)):
            spec.nextn_predict_layers = 1
        spec.expert_count = int(kv_wanted.get(f"{arch}.expert_count") or 0)
        spec.expert_used = int(kv_wanted.get(f"{arch}.expert_used_count") or 0)
        spec.context_length = int(kv_wanted.get(f"{arch}.context_length") or 32768)
        spec.embedding_length = int(kv_wanted.get(f"{arch}.embedding_length") or 0)
        raw_hc = kv_wanted.get(f"{arch}.attention.head_count")
        spec.head_count = int(raw_hc[0] if isinstance(raw_hc, list) and raw_hc else (raw_hc or 0))

        # Per-layer KV heads (scalar or per-layer list like NemoChonk/Mamba-hybrid)
        raw_kv = kv_wanted.get(f"{arch}.attention.head_count_kv")
        n_blk = spec.block_count
        if isinstance(raw_kv, list) and raw_kv:
            kv_list = [int(x) for x in raw_kv]
            if n_blk > 0 and len(kv_list) < n_blk:
                kv_list.extend([kv_list[-1]] * (n_blk - len(kv_list)))
            spec.head_count_kv_per_layer = kv_list[:n_blk] if n_blk > 0 else kv_list
        else:
            scalar_kv = int(raw_kv) if raw_kv is not None else (spec.head_count or 8)
            spec.head_count_kv_per_layer = [scalar_kv] * n_blk
        spec.ssm_layer_count = sum(1 for h in spec.head_count_kv_per_layer if h == 0)

        default_hdim = (spec.embedding_length // spec.head_count) if (spec.embedding_length and spec.head_count) else 128
        raw_kl = kv_wanted.get(f"{arch}.attention.key_length")
        raw_vl = kv_wanted.get(f"{arch}.attention.value_length")
        spec.key_length = int(raw_kl or default_hdim or 128)
        spec.value_length = int(raw_vl or spec.key_length or 128)

        spec.sliding_window = int(kv_wanted.get(f"{arch}.attention.sliding_window") or 0)
        recurrent = kv_wanted.get(f"{arch}.attention.recurrent_layers")
        if isinstance(recurrent, list):
            spec.recurrent_layers = [bool(x) for x in recurrent]
        spec.full_attention_interval = max(1, int(kv_wanted.get(f"{arch}.full_attention_interval") or 4))
        swp = kv_wanted.get(f"{arch}.attention.sliding_window_pattern")
        if spec.sliding_window > 0 and n_blk > 0:
            if isinstance(swp, list) and swp:
                mask = [bool(x) for x in swp[:n_blk]]
                if len(mask) < n_blk:
                    mask.extend([False] * (n_blk - len(mask)))
                spec.swa_mask = mask
            elif isinstance(swp, int) and swp > 1:
                # Gemma-3 style period N: every N-th layer is full attention, others are SWA
                spec.swa_mask = [((i + 1) % swp) != 0 for i in range(n_blk)]
            else:
                spec.swa_mask = [True] * n_blk
        else:
            spec.swa_mask = [False] * n_blk

        if n_tensors_first <= 4 and spec.block_count == 0:
            spec.is_ple_only = True
        spec.is_dflash_draft = arch.lower() in ("dflash", "dflash2") or (
            arch != "muse-glimmer" and path.name.lower().startswith("dflash-"))

        spec.base_name = str(kv_wanted.get("general.base_model.0.name") or "")
        if spec.name.casefold() == "conversion input":
            spec.name = spec.base_name.strip() or path.stem
        # The 40-layer worker uses one expert kernel type for both gate and up.
        # Only inspect the trunk, not the optional NextN prediction layer.
        if arch == "qwen4exp" and spec.block_count - spec.nextn_predict_layers == 40:
            types = {n: t for n, t, _ in all_tensors if n.endswith((".ffn_gate_exps.weight", ".ffn_up_exps.weight"))}
            for layer in range(40):
                gate = types.get(f"blk.{layer}.ffn_gate_exps.weight")
                up = types.get(f"blk.{layer}.ffn_up_exps.weight")
                if gate is not None and up is not None and gate != up:
                    spec.mixed_expert_gate_up = True
                    break
        embedding = kv_wanted.get("shape:token_embd.weight") or kv_wanted.get("shape:output.weight")
        if embedding and len(embedding) >= 2:
            spec.vocab_size = embedding[1]
        if spec.is_dflash_draft:
            spec.draft_block_size = int(kv_wanted.get(f"{arch}.block_size") or 0)
            spec.draft_layers = tuple(kv_wanted.get(f"{arch}.target_layers") or ())
            spec.selector_rank = int(kv_wanted.get(f"{arch}.selector_rank") or 0)
            spec.selector_top_k = int(kv_wanted.get(f"{arch}.selector_top_k") or 0)
            spec.selector_prev = kv_wanted.get("shape:selector_predecessor.weight", ())[:2]
            spec.selector_next = kv_wanted.get("shape:selector_successor.weight", ())[:2]
            spec.draft_fc = kv_wanted.get("shape:fc.weight", ())[:2]
        spec.dense_types = tuple(sorted({tt for name, tt, _ in all_tensors if name.startswith("blk.") and
            name.endswith((".ffn_up.weight", ".ffn_gate.weight", ".ffn_down.weight", ".attn_q.weight",
                           ".attn_k.weight", ".attn_v.weight", ".attn_gate.weight", ".attn_output.weight"))}))

        # Exact per-tensor breakdown: token_embd, non_expert, and per-block Dense CPU_REPACK FFN eligibility
        emb_bytes = 0
        non_exp_bytes = 0
        blk_ffn: dict[int, dict[str, tuple[int, int]]] = {}
        for tname, ttype, tbytes in all_tensors:
            if tname == "token_embd.weight":
                emb_bytes += tbytes
            is_exp_tensor = ("_exps." in tname) or (".experts." in tname) or ("exps.weight" in tname)
            if not is_exp_tensor:
                non_exp_bytes += tbytes
            parts = tname.split(".")
            if (
                len(parts) == 4
                and parts[0] == "blk"
                and parts[1].isdigit()
                and parts[2] in ("ffn_gate", "ffn_up", "ffn_down")
                and parts[3] == "weight"
            ):
                bi = int(parts[1])
                blk_ffn.setdefault(bi, {})[parts[2]] = (tbytes, ttype)

        spec.token_embd_gib = round(emb_bytes / (1024**3), 3)
        spec.non_expert_gib = round(non_exp_bytes / (1024**3), 3) if non_exp_bytes > 0 else spec.total_gib

        repack_full: list[tuple[int, float]] = []
        repack_part: list[tuple[int, float, tuple[str, ...]]] = []
        for bi, tmap in sorted(blk_ffn.items()):
            repack_keys = [k for k, (_sz, tt) in tmap.items() if tt in _CPU_REPACK_GGML_TYPES]
            if len(repack_keys) == len(tmap) and len(tmap) >= 2:
                sz_gib = sum(sz for sz, _tt in tmap.values()) / (1024**3)
                repack_full.append((bi, round(sz_gib, 4)))
            elif repack_keys:
                # Only use partial repack for gate+up (clean regex `ffn_(gate|up)`) or matching subset
                sz_gib = sum(tmap[k][0] for k in repack_keys) / (1024**3)
                repack_part.append((bi, round(sz_gib, 4), tuple(sorted(repack_keys))))
        spec.repack_ffn_blocks = repack_full
        spec.repack_partial_blocks = repack_part
    except Exception:
        pass

    if cache_key is not None:
        _GGUF_SPEC_CACHE[cache_key] = spec
    return spec


def estimate_kv_gib(
    spec: GgufModelSpec,
    ctx: int,
    kv_type: str = "q8_0",
    *,
    draft_spec: GgufModelSpec | None = None,
    draft_kv_type: str | None = None,
) -> float:
    """Compute exact KV cache + recurrent SSM state footprint in GiB from GGUF layer geometry."""
    bpe = _KV_BYTES_PER_ELEM.get(kv_type.lower(), 1.0625)
    total_bytes = 0.0
    n_blk = max(spec.block_count, len(spec.head_count_kv_per_layer))
    if n_blk > 0:
        kv_heads = spec.head_count_kv_per_layer or [8] * n_blk
        swa_mask = spec.swa_mask if len(spec.swa_mask) >= n_blk else [False] * n_blk
        kv_dim = spec.key_length + spec.value_length
        for i in range(n_blk):
            n_kv = kv_heads[i] if i < len(kv_heads) else kv_heads[-1]
            if n_kv <= 0:
                continue
            eff_ctx = min(ctx, spec.sliding_window) if (spec.sliding_window > 0 and swa_mask[i]) else ctx
            total_bytes += eff_ctx * n_kv * kv_dim * bpe
        # Mamba / GDN / SSM recurrent state overhead (~8 MiB per SSM layer)
        total_bytes += spec.ssm_layer_count * (8 * 1024 * 1024)
    else:
        # Fallback when header metadata unavailable
        total_bytes = ctx * 32 * 8 * 256 * bpe

    if draft_spec is not None and draft_spec.block_count > 0:
        d_kv_type = (draft_kv_type or kv_type).lower()
        total_bytes += estimate_kv_gib(draft_spec, ctx, d_kv_type) * (1024**3)
    return round(total_bytes / (1024**3), 3)


def _compute_gpu_usable_vram(g: GpuDeviceInfo, warnings: list[str], *, platform_override: str | None = None) -> float:
    """Compute safe usable VRAM (GiB) respecting Windows WDDM cliff, UMA OS reserve, and active background VRAM usage."""
    plat = platform_override or sys.platform
    if g.is_uma:
        os_reserve = max(12.0, g.vram_total_gib * 0.10)
        return round(max(0.0, g.vram_total_gib - os_reserve), 2)
    wddm_margin = 0.55 if plat == "win32" else 0.30
    usable = max(0.0, g.vram_total_gib - wddm_margin)
    if g.vram_free_mib > 0 and g.vram_total_mib > 0:
        pre_used = g.vram_total_gib - g.vram_free_gib
        # Windows DWM/browser idle pages (~0.8-2.5 GiB) are reclaimed by CUDA, so only tighten when >3.0 GiB is actively occupied
        if pre_used > 3.0:
            tight = max(0.5, g.vram_free_gib + 0.35 - wddm_margin)
            if tight < usable - 0.5:
                warnings.append(
                    f"GPU #{g.index} has {pre_used:.1f} GiB VRAM occupied before launch -> tightening VRAM budget to {tight:.1f} GiB"
                )
                usable = tight
    return round(usable, 2)


def _compute_workspace_gib(ub: int, has_draft: bool, n_gpus: int = 1) -> float:
    """Estimate CUDA context + FlashAttn compute graph workspace in GiB."""
    base = 0.50 + 0.15 * max(0, n_gpus - 1)
    if ub <= 256:
        batch = 0.20
    elif ub <= 512:
        batch = 0.40
    elif ub <= 1024:
        batch = 0.65
    else:
        batch = 1.00
    draft_ws = 0.15 if has_draft else 0.0
    return round(base + batch + draft_ws, 3)


def _format_surgical_ot(
    offload_embd: bool,
    full_blocks: list[int],
    partial_groups: dict[tuple[str, ...], list[int]],
) -> str | None:
    """Build compact llama.cpp `-ot` regex offloading token_embd + exact CPU_REPACK FFN blocks."""
    parts: list[str] = []
    if offload_embd:
        parts.append(r"token_embd\.weight=CPU")
    if full_blocks:
        ids = "|".join(str(b) for b in sorted(full_blocks))
        parts.append(rf"blk\.({ids})\.ffn_(gate|up|down)\.weight=CPU")
    for keys, blks in sorted(partial_groups.items()):
        if not blks:
            continue
        ids = "|".join(str(b) for b in sorted(blks))
        suffixes = "|".join(k.replace("ffn_", "") for k in keys)
        parts.append(rf"blk\.({ids})\.ffn_({suffixes})\.weight=CPU")
    return ",".join(parts) if parts else None


def _strip_draft_args(args: list[str]) -> None:
    """Remove speculative draft model flags and switch cleanly to lightweight ngram-mod."""
    for fl in (
        "-md", "--model-draft", "--spec-draft-model",
        "-ngld", "--spec-draft-n-max", "--spec-draft-n-ubatch",
        "--spec-draft-cpu-moe", "-otd", "-ctkd", "-ctvd",
    ):
        _set_arg(args, fl, None)
    _set_arg(args, "--spec-type", "ngram-mod")
    if _get_arg(args, "--spec-ngram-mod-n-match") is None:
        _set_arg(args, "--spec-ngram-mod-n-match", "6")
        _set_arg(args, "--spec-ngram-mod-n-min", "4")
        _set_arg(args, "--spec-ngram-mod-n-max", "12")


def _resolve_model_path(raw: str | None, wizza_root: Path) -> Path | None:
    if not raw:
        return None
    p = Path(raw)
    if not p.is_absolute():
        p = (wizza_root / p).resolve()
    return p


def _has_native_nemo(root: Path) -> bool:
    from wizza_nemo import NATIVE
    return (root / NATIVE).is_file()


MUSE_NATIVE_REL = Path("bin/muse-native-v2") / ("muse.dll" if os.name == "nt" else "muse.so")
_QWEN4_NATIVE_REL = Path("bin/qwen4-native-v2") / ("qwen4.dll" if os.name == "nt" else "qwen4.so")


def _has_native_muse(root: Path) -> bool:
    return (root / MUSE_NATIVE_REL).is_file()


def select_qwen_pipeline(cfg, root, env):
    """Resolve a locally qualified Qwen/FlashNext build once, before spawning the host."""
    fam = cfg.get("family")
    if cfg.get("engine_kind") != "qwen4_native" or fam not in ("qwen4", "flashnext"):
        return False
    if "WIZZA_Q4_PIPELINE" in env or env.get("WIZZA_Q4_KV", "f16") != "f16":
        return False
    plugin = root / _QWEN4_NATIVE_REL.with_name("qwen4-pipeline" + _QWEN4_NATIVE_REL.suffix)
    # Qualification follows a specific build and model family. A newly compiled
    # experimental DLL must not silently become the regular engine without a matching marker.
    marker = plugin.with_suffix(plugin.suffix + f".{fam}.sha256")
    try:
        expected = marker.read_text("ascii").strip()
        if len(expected) != 64:
            return False
        import hashlib
        h = hashlib.sha256()
        with plugin.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        if h.hexdigest() != expected:
            return False
    except (OSError, UnicodeError):
        return False
    cfg["exe"] = plugin.relative_to(root).as_posix()
    env["WIZZA_Q4_PIPELINE"] = "1"
    return True


def _has_native_qwen4(root: Path) -> bool:
    return (root / _QWEN4_NATIVE_REL).is_file()


def _auto_tune_qwen4_native(
    cfg: dict[str, Any],
    args: list[str],
    wizza_root: Path,
    hw: HardwareProfile,
    changes: list[str],
    warnings: list[str],
    model_spec: GgufModelSpec | None = None,
    enabled: bool = True,
) -> tuple[dict[str, Any], AutoTuneReport]:
    """Configure 100% Wizza Native Qwen4 (40L) & Flash Next (48L) (`bin/qwen4-native-v2/qwen4.{dll,so}`)."""
    target_raw = cfg.get("qwen4_target") or _get_arg(args, "--native") or _get_arg(args, "-m") or _get_arg(args, "--model")
    target_path = _resolve_model_path(target_raw, wizza_root) if target_raw else None
    if not target_path or not target_path.is_file():
        raise FileNotFoundError(f"Missing Qwen4/FlashNext target GGUF: {target_raw}")
    spec = model_spec or inspect_gguf_spec(target_path)
    trunk = int(spec.block_count or 40) - int(getattr(spec, "nextn_predict_layers", 0) or 0)
    is_flash = trunk >= 48
    fam_tag = "flashnext" if is_flash else "qwen4"
    fam_dir = _library.library(wizza_root) / "_shared" / ("qwen38-flashnext" if is_flash else "qwen4-35b-a3b")

    primary, peers = _pick_primary_gpu(hw.gpus, int(cfg.get("gpu") or 0)) if hw.gpus else (None, [])
    vram_gib = primary.vram_total_gib if primary else 12.0
    ram_gib = float(hw.ram_total_gib or 0.0)
    cc = primary.cc if primary else 89
    is_low_vram = vram_gib < 10.0
    is_low_ram = ram_gib < 20.0
    is_high_vram = vram_gib >= 20.0
    if is_low_vram:
        default_ctx = 32768 if (is_flash and is_low_ram) else 65536
    elif is_high_vram:
        default_ctx = 262144
    else:
        default_ctx = 131072 if is_flash else 262144
    req_ctx = int(cfg.get("qwen4_native_ctx") or min(int(cfg.get("max_context") or default_ctx), default_ctx))
    if spec.context_length:
        if cfg.get("qwen4_native_ctx") and req_ctx > int(spec.context_length):
            raise ValueError("Requested Qwen context exceeds GGUF limit")
        req_ctx = min(req_ctx, int(spec.context_length))

    prof = cfg.get("expert_profile")
    if not prof:
        for cand in (target_path.parent / "expert-profile.bin", fam_dir / "expert-profile.bin"):
            if cand.is_file():
                prof = str(cand)
                break
    df_pack = cfg.get("dflash2_pack") or (str(fam_dir / "dflash2" / "dflash2-q4.pack") if (fam_dir / "dflash2" / "dflash2-q4.pack").is_file() else None)
    dv_path = cfg.get("draft_vocab")
    if not dv_path:
        for cand in (fam_dir / "draft_vocab.bin", fam_dir / "mtp" / "draft_vocab.bin"):
            if cand.is_file():
                dv_path = str(cand)
                break

    pack_dir = cfg.get("pack_dir")
    if not pack_dir:
        for cand in (target_path.parent / "pack", target_path.parent.parent / "pack"):
            if (cand / "dense.bin").is_file() and (cand / "index.txt").is_file():
                pack_dir = str(cand)
                break

    draft_env = str((cfg.get("env") or {}).get("WIZZA_QWEN4_DFLASH2",
                    os.getenv("WIZZA_QWEN4_DFLASH2", ""))).strip().lower()
    disable_draft = bool(cfg.get("disable_qwen_draft")) or draft_env in ("off","false","no","0")
    draft_reason = ""
    deferred_pack = None
    if not is_flash:
        # Resolve once before host inspection, including re-opening old AUTO
        # presets with absent, stale or still-unpacked sidecars.
        tools_dir = str(Path(__file__).resolve().parents[1] / "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        import wizza_qwen4 as q4
        custom = _resolve_model_path(cfg.get("dflash2_pack"), wizza_root)
        stock = fam_dir / "dflash2" / "dflash2-q4.pack"
        external = custom is not None and custom.resolve() != stock.resolve()
        assets, draft_reason = q4.startup_assets(
            wizza_root, _library.library(wizza_root), draft=not disable_draft and not external)
        if not prof and assets["expert_profile"]:
            prof = str(assets["expert_profile"])
        if not disable_draft:
            if external:
                # Keep a caller-specified path for later resolution. Never
                # silently substitute stock weights for a missing custom file.
                deferred_pack = cfg["dflash2_pack"]
                assets["dflash2_path"] = custom if q4.valid_draft(custom) else None
            vocab = _resolve_model_path(dv_path, wizza_root)
            if vocab and vocab.is_file() and vocab.resolve() != (fam_dir / "draft_vocab.bin").resolve():
                assets["draft_vocab"] = vocab if q4.valid_vocab(vocab) else None
            df_pack, dv_path = assets["dflash2_path"], assets["draft_vocab"]
            if not draft_reason and pack_dir:
                df_pack, dv_path, draft_reason = q4.resolve_draft(
                    wizza_root, _resolve_model_path(pack_dir, wizza_root) / "tokenizer", assets)
            if draft_reason or not df_pack or not dv_path:
                draft_reason = draft_reason or "incomplete DFlash2 files"
                warnings.append(f"Qwen4 Direct · {draft_reason}")
                disable_draft = True
            else:
                df_pack, dv_path = str(df_pack), str(dv_path)
    if disable_draft:
        df_pack = dv_path = None
    label = f"Wizza {'FlashNext' if is_flash else 'Qwen4'} CUDA · {'DFlash2' if df_pack else 'Direct'}{' · AutoPack' if pack_dir else ''}"
    cfg = dict(cfg)
    env = {str(k): str(v) for k, v in (cfg.get("env") or {}).items()}
    if enabled and primary and primary.cc >= 75:
        env.setdefault("WIZZA_GPU_CC", str(cc))
        env.setdefault("WIZZA_SM89_PERF", "1" if cc == 89 else "0")
        env.setdefault("WIZZA_L2_PF", "1" if cc in (89, 90) else "0")
        env.setdefault("WIZZA_GDN_TC", "1" if cc >= 80 else "0")
        env.setdefault("WIZZA_RTX_PROFILE", os.getenv("WIZZA_RTX_PROFILE") or "micro")
        rtx_profile = env["WIZZA_RTX_PROFILE"].strip().lower()
        if rtx_profile == "micro":
            if is_low_vram:
                env.setdefault("WIZZA_RTX_TARGET_ROWS", "8")
                env.setdefault("WIZZA_VRAM_RESERVE_MIB", "448")
                env.setdefault("WIZZA_PREFILL_LEND_PCT", "95")
            else:
                env.setdefault("WIZZA_RTX_TARGET_ROWS", "16")
            env.setdefault("WIZZA_FUSE_HITS", "1")
            env.setdefault("WIZZA_VERIFY_ROW_BITS", "1")
            env.setdefault("WIZZA_VERIFY_COLD_ONLY", "1")
            env.setdefault("WIZZA_VERIFY_EARLY_CPU", "2")
            env.setdefault("WIZZA_V3_UNION", "1")
            env.setdefault("WIZZA_DF2_CHAIN_FULL", "1")
            env.setdefault("WIZZA_FUSE_WAIT", "1")
            if is_low_ram:
                env.setdefault("WIZZA_PLE_IO", "direct")
                env.setdefault("WIZZA_PLE_BG_WARM", "0")
                env.setdefault("WIZZA_CONV_CACHE_MIB", "512")
                env.setdefault("WIZZA_CONV_MIN_FREE_MIB", "2048")
            if is_flash:
                # 48L IQ2_XS keeps its neural DFlash2 window intact while taking micro miss-overlap & M12/M16 chaining.
                env.setdefault("WIZZA_V3_VERIFY_WINDOW", "0")
                if cc >= 80:
                    env.setdefault("WIZZA_GDN_TC_NP", "2")
                if vram_gib >= 10.5:
                    free_ok = (primary.vram_free_mib < 0) or (primary.vram_free_mib >= primary.vram_total_mib * 0.78)
                    env.setdefault("WIZZA_MICRO_FLASH_RESERVE_MIB", "512" if free_ok else "640")
                if ram_gib >= 60.0:
                    env.setdefault("WIZZA_MICRO_FLASH_PLE_IO", "mmap")
            else:
                env.setdefault("WIZZA_V3_VERIFY_WINDOW", "1")
                if ram_gib >= 48.0 and vram_gib >= 10.5:
                    free_ok = (primary.vram_free_mib < 0) or (primary.vram_free_mib >= primary.vram_total_mib * 0.80)
                    env.setdefault("WIZZA_MICRO_Q4_PLE_IO", "ram")
                    env.setdefault("WIZZA_MICRO_Q4_RESERVE_MIB", "480" if free_ok else "512")
                    env.setdefault("WIZZA_DRAFT_CONF", "0.26")
        if len(peers) >= 1:
            env.setdefault("WIZZA_Q4_PEER", "auto")
    else:
        rtx_profile = env.get("WIZZA_RTX_PROFILE", "balanced")
    ple_label = env.get("WIZZA_PLE_IO") or (
        env.get("WIZZA_MICRO_FLASH_PLE_IO", "direct-mmap")
        if is_flash
        else env.get("WIZZA_MICRO_Q4_PLE_IO", "direct-mmap")
    )
    cfg.update(
        engine_kind="qwen4_native",
        family=fam_tag,
        arch="qwen4exp",
        block_count=trunk,
        exe=(_QWEN4_NATIVE_REL.with_name("qwen4-pipeline" + _QWEN4_NATIVE_REL.suffix)
             if os.getenv("WIZZA_Q4_PIPELINE") == "1" else _QWEN4_NATIVE_REL).as_posix(),
        qwen4_target=str(target_path),
        # Same precedence as qwen4_config.cuh, even when the tokenizer comes from Auto Pack.
        recurrent_layers=getattr(spec, "recurrent_layers", []),
        full_attention_interval=getattr(spec, "full_attention_interval", 4),
        pack_dir=pack_dir,
        expert_profile=prof,
        dflash2_pack=deferred_pack or df_pack,
        disable_qwen_draft=disable_draft,
        draft_reason=draft_reason,
        auto_tune=enabled,
        draft_vocab=dv_path,
        qwen4_native_ctx=req_ctx,
        max_context=req_ctx,
        drafter_label=label,
        rtx_profile=rtx_profile,
        env=env,
        log=f"logs/{fam_tag}.log",
        args=["-m", str(target_path), "-c", str(req_ctx)],
        uses_llamacpp=False,
        native_qwen4=True,
    )
    changes.append(
        f"100% Wizza Native {fam_tag} CUDA ({trunk}L, profile={rtx_profile}) · "
        f"{'AutoPack BF16-Vec8 · ' if pack_dir else ''}30 formats · "
        + (f"M{env.get('WIZZA_RTX_TARGET_ROWS', '8' if is_low_vram else '16')} verify + CPU overlap" if df_pack else "target only")
    )
    rep = AutoTuneReport(
        enabled=enabled,
        preset_kind=fam_tag,
        vram_tier=f"{round(vram_gib)}GB" if primary else "unknown",
        ram_tier=f"{int(hw.ram_total_gib)}GB-RAM",
        arch_tier=primary.arch_label if primary else "CUDA",
        primary_gpu_index=primary.index if primary else 0,
        multi_gpu_indices=list(peers),
        cuda_source=hw.cuda_source,
        kv_mode=({"int8":"int8","auto-int8":"auto-int8"}.get(os.getenv("WIZZA_Q4_KV",""),"int8")
                 if os.getenv("WIZZA_Q4_PIPELINE") == "1" else "int8"),
        max_context=req_ctx,
        prefill_chunk=("auto:8192" if vram_gib < 11.0 else (("auto:24576" if is_flash else "auto:32768") if vram_gib >= 23.0 else ("auto:16384" if is_flash else "auto:24576"))),
        prefill_ring=(f"RTX-{rtx_profile.upper()} M{env.get('WIZZA_RTX_TARGET_ROWS', '8' if is_low_vram else '16')}" if df_pack else "Direct"),
        drafter_label=label,
        gdn_tc_label=(f"GDN-TC NP={env.get('WIZZA_GDN_TC_NP', '2')} + V3 Union" if cc >= 80 else "DP4A + V3 Union"),
        ple_io=ple_label,
        conv_cache_mib=int(env.get("WIZZA_CONV_CACHE_MIB", "0")),
        changes=changes,
        warnings=warnings,
        hardware=hw,
    )
    return cfg, rep


def _auto_tune_universal_gguf(
    cfg: dict[str, Any],
    args: list[str],
    env: dict[str, str],
    wizza_root: Path,
    hw: HardwareProfile,
    enabled: bool,
    changes: list[str],
    warnings: list[str],
    *,
    model_spec: GgufModelSpec | None = None,
    draft_spec: GgufModelSpec | None = None,
) -> tuple[dict[str, Any], AutoTuneReport]:
    """
    AutoTune v3 — Real VRAM Budget Solver for Universal GGUF (`wizza-gguf.exe`).
    Reads exact model/draft size, MoE vs Dense, KV geometry (GQA/SWA/SSM), and per-block CPU_REPACK types
    to compute zero-OOM, peak-speed allocation across 1..N GPUs (8 GB -> 128 GB DGX Spark UMA).
    """
    primary, peers = _pick_primary_gpu(hw.gpus, int(cfg.get("gpu") or 0)) if hw.gpus else (None, [])
    phys_threads = max(4, hw.logical_cores // 2) if hw.logical_cores >= 8 else max(2, hw.logical_cores)
    if primary and primary.is_dgx_spark:
        phys_threads = max(4, min(16, hw.logical_cores))

    model_path = _resolve_model_path(_get_arg(args, "-m") or _get_arg(args, "--model"), wizza_root)
    nemo_engine = os.getenv("WIZZA_NEMO_ENGINE", "auto").strip().lower() or "auto"
    if cfg.get("family") == "nemochonk":
        if nemo_engine not in ("auto", "native", "cuda", "hypercore", "legacy", "compat-auto", "hybrid"):
            raise ValueError("Unknown WIZZA_NEMO_ENGINE. Select native for Wizza Nano.")
        override = _resolve_model_path(os.getenv("WIZZA_NEMO_TARGET"), wizza_root)
        if override and (model_path is None or model_path.resolve() != override.resolve()):
            if not override.is_file():
                raise ValueError("Missing Nemo target GGUF")
            model_path = override
            model_spec = None
            _set_arg(args, "--model", None)
            _set_arg(args, "-m", str(override))
            cfg.update(model_name="wizza/" + override.stem.lower(), aliases=[], arch="nemochonk",
                       engine_brand="WIZZA ENGINE — NemoChonk " + override.stem)
    draft_path = _resolve_model_path(
        _get_arg(args, "-md") or _get_arg(args, "--model-draft") or _get_arg(args, "--spec-draft-model"),
        wizza_root,
    )
    if model_spec is None and model_path is not None and model_path.is_file():
        model_spec = inspect_gguf_spec(model_path)
    if draft_spec is None and draft_path is not None and draft_path.is_file():
        draft_spec = inspect_gguf_spec(draft_path)

    if model_spec is None:
        # Synthetic/missing file fallback
        model_spec = GgufModelSpec(
            path=model_path or Path("model.gguf"),
            arch=str(cfg.get("family") or "unknown"),
            expert_count=512 if str(cfg.get("family") or "").lower() == "nemochonk" else 0,
            total_gib=0.0,
        )

    muse = model_spec.arch == "muse-glimmer" and not model_spec.is_moe
    requested = 0
    explicit = cfg.get("desktop_context")
    if explicit is not None and not (muse or model_spec.arch == "nemochonk"):
        raise ValueError("Unsupported model for desktop context")
    if muse or explicit is not None:
        raw = explicit if explicit is not None else os.environ.get("WIZZA_MUSE_CONTEXT", cfg.get("muse_context"))
        if raw is not None:
            choices = (8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576)
            if str(raw) not in {str(n) for n in choices}:
                raise ValueError("Unsupported context length")
            requested = int(raw)
            if not model_spec.context_length or requested > model_spec.context_length:
                raise ValueError(f"Requested context {requested} exceeds GGUF limit {model_spec.context_length}")
            cfg["max_context"] = requested
            if muse:
                cfg["muse_context"] = requested
            _set_arg(args, "-c", str(requested))
            _set_arg(args, "-np", "1")
            _set_arg(args, "--no-context-shift", "")
            if draft_spec and 0 < draft_spec.context_length < requested:
                _strip_draft_args(args)
                _set_arg(args, "--spec-draft-sampling", None)
                draft_spec = None
                warnings.append("Draft context too short. Using target only.")
            changes.append(f"{model_spec.arch}: fixed {requested:,} token context, one slot")

    is_spark_uma = bool(primary and (primary.is_dgx_spark or (primary.is_uma and primary.vram_total_gib >= 48.0)))
    # The standalone decoder owns its CUDA graph, Auto Pack and exact expert cache.
    # Never dispatch to a GGUF worker after selecting this backend.
    if cfg.get("family") == "nemochonk":
        if not _has_native_nemo(wizza_root):
            raise ValueError("Missing Wizza Nano CUDA library. Build native-v2/nemo/build.py")
        if not primary or primary.cc < 75:
            raise ValueError("Nemo Native v2 needs a visible CUDA GPU with SM 75 or newer")
        if not model_path or not model_path.is_file() or model_spec.arch != "nemochonk":
            raise ValueError("Expected NemoChonk Nano GGUF")
        vram_gib = primary.vram_total_gib
        if not cfg.get("max_context"):
            if vram_gib < 10.0:
                default_ctx = 32768
            elif vram_gib < 20.0:
                default_ctx = 131072
            else:
                default_ctx = 262144 if hw.ram_total_gib >= 48.0 else 131072
            ctx = default_ctx
            if model_spec.context_length:
                ctx = min(ctx, int(model_spec.context_length))
        else:
            ctx = int(cfg["max_context"])
        choice = os.getenv("WIZZA_NEMO_DRAFT", "pack")
        draft = None
        mode = os.getenv("WIZZA_NEMO_DFLASH2", "auto").strip().lower()
        if mode == "hybrid" or (nemo_engine == "hybrid" and mode == "auto"):
            mode = "1"
        race = enabled and mode in ("", "auto")
        if race or mode == "1":
            draft = "pack" if choice == "pack" else str((wizza_root / choice).resolve())
        label = "DFlash2 · target verification" if draft else "Target only"
        if race:
            label = "Auto · Direct vs DFlash2"
        from wizza_nemo import NATIVE
        verify_only = (not cfg.get("nemo_autopack", True) or
                       os.getenv("WIZZA_NEMO_AUTOPACK", "1").strip().lower() in ("0", "off", "false", "no"))
        nemo_env = {str(k): str(v) for k, v in (cfg.get("env") or {}).items()}
        nemo_env.setdefault("WIZZA_RTX_PROFILE", os.getenv("WIZZA_RTX_PROFILE") or "micro")
        nemo_env.setdefault("WIZZA_NEMO_KV", os.getenv("WIZZA_NEMO_KV") or "auto")
        nemo_env.setdefault("WIZZA_NEMO_LOOKAHEAD", os.getenv("WIZZA_NEMO_LOOKAHEAD") or "0")
        nemo_env.setdefault("WIZZA_NEMO_PREFILL_MAX", os.getenv("WIZZA_NEMO_PREFILL_MAX") or ("16" if vram_gib < 10.0 else "32"))
        nemo_env.setdefault("WIZZA_NEMO_STREAM_PREFILL", os.getenv("WIZZA_NEMO_STREAM_PREFILL") or "auto")
        nemo_env.setdefault("WIZZA_NEMO_CPU_SPLIT", os.getenv("WIZZA_NEMO_CPU_SPLIT") or "auto")
        nemo_env.setdefault("WIZZA_NEMO_SUFFIX_CHAIN", os.getenv("WIZZA_NEMO_SUFFIX_CHAIN") or "0")
        if len(peers) >= 1:
            nemo_env.setdefault("WIZZA_NEMO_PEER_DEVICE", str(peers[0]))
            nemo_env.setdefault("WIZZA_NEMO_PEER_AUTO", "1")
            nemo_env.setdefault("WIZZA_NEMO_GPUS", f"{primary.index},{peers[0]}")
        nemo_hw = [primary.name, primary.uuid, primary.cc, primary.vram_total_mib,
                   primary.vram_free_mib // 2048, primary.pcie_gen, primary.pcie_width,
                   hw.cpu_brand, hw.logical_cores, round(hw.ram_total_gib)]
        if peers:
            by_idx = {g.index: g for g in hw.gpus}
            nemo_hw.append([[idx, by_idx[idx].uuid, by_idx[idx].cc, by_idx[idx].vram_total_mib] for idx in peers if idx in by_idx])
        cfg.update(nemo_race=race, nemo_verify_pack=verify_only, nemo_runtime="wizza-nano-1",
                   nemo_hardware=nemo_hw,
                   engine_kind="nemo_native", exe=NATIVE.as_posix(),
                   nemo_target=str(model_path), nemo_draft=draft, max_context=ctx,
                   rtx_profile=nemo_env["WIZZA_RTX_PROFILE"], env=nemo_env,
                   drafter_label=label, args=["-m", str(model_path), "-c", str(ctx)])
        if nemo_env["WIZZA_NEMO_KV"] == "auto":
            kv_desc = "Q4_0/auto KV" if (vram_gib < 10.0 and ctx >= 16384) else "Q8_0/auto KV"
        else:
            kv_desc = f"{nemo_env['WIZZA_NEMO_KV'].upper()} KV"
        pf_disp = nemo_env["WIZZA_NEMO_STREAM_PREFILL"]
        if pf_disp == "auto":
            # The CUDA loader finalizes this ceiling after allocating the target.
            ceiling = 512 if vram_gib < 10.0 else (4096 if (vram_gib >= 20.0 or ctx >= 6144) else 2048)
            pf_disp = f"auto (up to {min(ceiling,ctx)})"
        tc_lbl = "INT8 TC + AVX-512 VNNI Split" if primary.cc >= 80 else "DP4A + AVX-512 VNNI Split"
        changes.append(f"Wizza Nano (profile={nemo_env['WIZZA_RTX_PROFILE']}) · stream prefill {pf_disp} · {tc_lbl} · {kv_desc}")
        return cfg, AutoTuneReport(
            enabled=True, preset_kind="nemochonk", vram_tier=f"{round(vram_gib)}GB",
            ram_tier=f"{int(hw.ram_total_gib)}GB-RAM", arch_tier=primary.arch_label,
            primary_gpu_index=primary.index, multi_gpu_indices=list(peers), cuda_source=hw.cuda_source,
            kv_mode=nemo_env["WIZZA_NEMO_KV"], max_context=ctx, prefill_chunk=pf_disp,
            prefill_ring=f"RTX-{nemo_env['WIZZA_RTX_PROFILE'].upper()}",
            drafter_label=label, gdn_tc_label=tc_lbl, ple_io="none", conv_cache_mib=0,
            changes=changes, warnings=warnings, hardware=hw)

    muse_engine = os.getenv("WIZZA_MUSE_ENGINE", "auto").strip().lower() or "auto"
    allow_legacy_llama = os.getenv("WIZZA_LEGACY_LLAMACPP", "0").strip().lower() in ("1", "true", "yes")
    if cfg.get("engine_kind") == "muse_native":
        if not muse or not model_path or not model_path.is_file():
            raise ValueError("Expected a local Muse Glimmer GGUF")
        muse_engine, allow_legacy_llama = "native", False
    if muse and model_path and model_path.is_file() and muse_engine in ("auto", "native", "wizza"):
        if not _has_native_muse(wizza_root):
            if not allow_legacy_llama:
                raise ValueError("Missing Wizza Muse Native CUDA library. Build native-v2/muse/build.py (llama.cpp fallback disabled)")
        elif not primary or primary.cc < 75:
            if not allow_legacy_llama:
                raise ValueError("Wizza Muse Native v2 requires a visible CUDA GPU with SM 75 or newer (llama.cpp fallback disabled)")
        else:
            vram_gib = primary.vram_total_gib
            if cfg.get("max_context") or cfg.get("muse_context"):
                ctx = int(cfg.get("max_context") or cfg.get("muse_context"))
            elif vram_gib < 7.0:
                ctx = 16384
            elif vram_gib < 10.0:
                ctx = 32768
            elif vram_gib < 20.0:
                ctx = 65536
            elif vram_gib >= 32.0:
                ctx = 262144
            else:
                ctx = 131072
            if model_spec.context_length:
                ctx = min(ctx, model_spec.context_length)
            if ctx > 262144 and not allow_legacy_llama:
                raise ValueError(f"Requested Muse context {ctx} exceeds Wizza Native v2 limit 262144")
            if ctx <= 262144:
                df_mode = os.getenv("WIZZA_MUSE_DFLASH2", "auto").strip().lower()
                chosen_draft: Path | None = None
                if df_mode not in ("0", "off", "false", "no"):
                    env_draft = os.getenv("WIZZA_MUSE_DRAFT", "").strip()
                    builtin_mixed = _library.draft_file("muse-dflash2-v1.gguf")
                    if env_draft:
                        cand = _resolve_model_path(env_draft, wizza_root)
                        if cand and cand.is_file():
                            chosen_draft = cand
                    elif builtin_mixed.is_file() and os.getenv("WIZZA_MUSE_MIXED", "1") != "0":
                        chosen_draft = builtin_mixed
                    elif draft_path and draft_path.is_file():
                        chosen_draft = draft_path
                    elif cfg.get("muse_auto_draft"):
                        cand = _resolve_model_path(cfg["muse_auto_draft"], wizza_root)
                        if cand and cand.is_file():
                            chosen_draft = cand
                    if chosen_draft:
                        try:
                            from wizza_dflash_match import compatible
                            dspec = inspect_gguf_spec(chosen_draft)
                            if not compatible(model_spec, dspec) or (0 < dspec.context_length < ctx):
                                chosen_draft = None
                        except Exception:
                            chosen_draft = None
                muse_race = bool(enabled and chosen_draft and df_mode in ("", "auto"))
                if muse_race:
                    label = "Auto · Direct vs DFlash2"
                elif chosen_draft:
                    label = "Wizza Muse CUDA · DFlash2 (adaptive 3..15)"
                else:
                    label = "Wizza Muse CUDA · Direct"
                tc_lbl = "INT8 TC" if primary.cc >= 80 else "DP4A"
                muse_env = {str(k): str(v) for k, v in (cfg.get("env") or {}).items()}
                muse_env.setdefault("WIZZA_RTX_PROFILE", os.getenv("WIZZA_RTX_PROFILE") or "micro")
                if len(peers) >= 1:
                    muse_env.setdefault("WIZZA_MUSE_TP", "2")
                    muse_env.setdefault("WIZZA_MUSE_GPUS", f"{primary.index},{peers[0]}")
                kv_pref = os.getenv("WIZZA_MUSE_KV", muse_env.get("WIZZA_MUSE_KV", "auto")).strip().lower()
                if kv_pref == "auto":
                    kv_selected = "q8_0" if ((vram_gib < 10.0 and ctx >= 16384) or (vram_gib < 20.0 and ctx > 65536)) else "f16"
                elif kv_pref in ("q8", "q8_0", "int8"):
                    kv_selected = "q8_0"
                else:
                    kv_selected = "f16"
                muse_env["WIZZA_MUSE_KV"] = kv_selected
                kv_lbl = "Q8_0" if kv_selected == "q8_0" else "FP16"
                muse_hw = [primary.name, primary.uuid, primary.cc, primary.vram_total_mib,
                           primary.vram_free_mib // 2048, primary.pcie_gen, primary.pcie_width,
                           hw.cpu_brand, hw.logical_cores, round(hw.ram_total_gib)]
                if peers:
                    by_idx = {g.index: g for g in hw.gpus}
                    muse_hw.append([[idx, by_idx[idx].uuid, by_idx[idx].cc, by_idx[idx].vram_total_mib] for idx in peers if idx in by_idx])
                cfg.update(
                    engine_kind="muse_native",
                    exe=MUSE_NATIVE_REL.as_posix(),
                    muse_target=str(model_path),
                    muse_draft=str(chosen_draft) if chosen_draft else None,
                    muse_race=muse_race,
                    muse_hardware=muse_hw,
                    muse_runtime="wizza-muse-1",
                    native_muse=True,
                    max_context=ctx,
                    rtx_profile=muse_env["WIZZA_RTX_PROFILE"],
                    env=muse_env,
                    drafter_label=label,
                    args=["-m", str(model_path), "-c", str(ctx)],
                )
                changes.append(f"100% Wizza Muse CUDA v2 (profile={muse_env['WIZZA_RTX_PROFILE']}) · {tc_lbl} · CUDA graphs · Elastic Paged {kv_lbl} KV")
                return cfg, AutoTuneReport(
                    enabled=True, preset_kind="muse-glimmer", vram_tier=f"{round(vram_gib)}GB",
                    ram_tier=f"{int(hw.ram_total_gib)}GB-RAM", arch_tier=primary.arch_label,
                    primary_gpu_index=primary.index, multi_gpu_indices=list(peers), cuda_source=hw.cuda_source,
                    kv_mode=kv_selected, max_context=ctx, prefill_chunk="64",
                    prefill_ring=f"RTX-{muse_env['WIZZA_RTX_PROFILE'].upper()} Graph",
                    drafter_label=label, gdn_tc_label=tc_lbl, ple_io="none", conv_cache_mib=0,
                    changes=changes, warnings=warnings, hardware=hw)

    if not enabled or primary is None:
        if enabled and primary is None:
            warnings.append("NVML unavailable — keeping static Universal GGUF config defaults")
        if _get_arg(args, "-t") is None:
            _set_arg(args, "-t", str(phys_threads))
        if _get_arg(args, "-tb") is None:
            _set_arg(args, "-tb", str(phys_threads))
        cfg["args"] = args
        cfg["env"] = env
        rep = AutoTuneReport(
            enabled=False,
            preset_kind=str(cfg.get("family") or model_spec.arch or "gguf"),
            vram_tier="manual",
            ram_tier=f"{int(hw.ram_total_gib)}GB-RAM",
            arch_tier=primary.arch_label if primary else "CPU",
            primary_gpu_index=primary.index if primary else 0,
            multi_gpu_indices=[],
            cuda_source=hw.cuda_source,
            kv_mode=_get_arg(args, "-ctk", "q8_0") or "q8_0",
            max_context=int(cfg.get("max_context") or _get_arg(args, "-c", "32768") or 32768),
            prefill_chunk=f"ub={_get_arg(args, '-ub', '512')}",
            prefill_ring=f"t={_get_arg(args, '-t', str(phys_threads))} spec={_get_arg(args, '--spec-type', 'none') or 'none'}",
            drafter_label=str(cfg.get("drafter_label") or "Universal GGUF"),
            gdn_tc_label="FlashAttn + Manual Config",
            ple_io="mmap",
            conv_cache_mib=0,
            changes=changes,
            warnings=warnings,
            hardware=hw,
        )
        return cfg, rep

    if primary.cc < 75 and not primary.arch:
        warnings.append(f"GPU {primary.name} (sm_{primary.cc}) is older than Turing (sm_75); verify CUDA compatibility")

    # 1. Compute single-GPU vs multi-GPU effective usable VRAM
    ordinal = hw.gpus.index(primary) if "CUDA_VISIBLE_DEVICES" in env or "CUDA_VISIBLE_DEVICES" in os.environ else primary.index
    primary_usable = _compute_gpu_usable_vram(primary, warnings)
    model_gib = model_spec.total_gib
    draft_gib = draft_spec.total_gib if draft_spec is not None else 0.0
    is_dflash = bool(draft_spec is not None and draft_spec.is_dflash_draft)
    is_mtp = bool(draft_spec is not None and not is_dflash)
    has_draft = draft_spec is not None
    spec_ctx_cap = model_spec.context_length if model_spec.context_length > 0 else 131072
    cur_ctx = int(_get_arg(args, "-c") or cfg.get("max_context") or 32768)

    # Check if single GPU already fits with comfortable margin; otherwise engage multi-GPU tensor-split
    quick_kv = estimate_kv_gib(model_spec, requested or min(32768, spec_ctx_cap), "bf16" if requested else "q8_0", draft_spec=draft_spec if is_dflash else None)
    single_need = model_gib + (draft_gib if is_dflash else 0.0) + quick_kv + _compute_workspace_gib(256, has_draft, 1) + 0.35
    active_gpus: list[GpuDeviceInfo] = [primary]
    multi_gpu_indices: list[int] = []
    if (
        peers
        and cfg.get("multi_gpu", True) is not False
        and (not is_spark_uma)
        and model_gib > 0.1
        and (single_need - model_spec.token_embd_gib) > primary_usable
    ):
        peer_objs = [g for i in peers if (g := hw.device(i)) is not None]
        active_gpus = [primary, *peer_objs]
        multi_gpu_indices = [g.index for g in peer_objs]
        active_set = {g.index for g in active_gpus}
        usable_map = {g.index: _compute_gpu_usable_vram(g, warnings) for g in active_gpus}
        effective_vram = round(sum(usable_map.values()), 2)
        split_weights = [str(max(1, int(round(usable_map[g.index])))) if g.index in active_set else "0" for g in hw.gpus]
        _set_arg(args, "-sm", "layer")
        _set_arg(args, "-mg", str(ordinal))
        _set_arg(args, "-ts", ",".join(split_weights))
        changes.append(
            f"Multi-GPU tensor-split ({len(active_gpus)} GPUs, {effective_vram:.1f} GiB usable) -> -sm layer -mg {ordinal} -ts {','.join(split_weights)}"
        )
    else:
        effective_vram = primary_usable
        if len(hw.gpus) > 1 or primary.index != 0:
            _set_arg(args, "-sm", "none")
            _set_arg(args, "-mg", str(ordinal))
            _set_arg(args, "-ts", None)
            if primary.index != 0:
                changes.append(f"Primary GPU auto-selected -> GPU #{primary.index} ({primary.name})")
        else:
            _set_arg(args, "-sm", None)
            _set_arg(args, "-mg", None)
            _set_arg(args, "-ts", None)
    cfg["gpu"] = primary.index

    # 2. Solve exact VRAM budget: Regime 1 (Full-GPU) vs Regime 2 (MoE-Cache-Spill) vs Regime 3 (Dense-Surgical/Fit-Spill)
    n_active = len(active_gpus)
    bf16_ok = all(g.cc >= 80 or g.cc == 0 for g in active_gpus)
    dense_kv_order = ["bf16", "q8_0", "q4_0"] if bf16_ok else ["f16", "q8_0", "q4_0"]
    if muse:
        # Preserve the full-precision cache. Reduce residency or context first.
        dense_kv_order = dense_kv_order[:1]
    moe_kv_order = ["q8_0", "q4_0"]
    safe_buf = 0.35

    # Helper to test if Full-GPU Resident fits for a candidate (ctx, kv_type, ub, offload_embd)
    def _full_gpu_headroom(ctx_cand: int, kv_cand: str, ub_cand: int, offload_embd: bool, include_draft: bool) -> float:
        m_vram = max(0.0, model_gib - (model_spec.token_embd_gib if offload_embd else 0.0))
        d_vram = draft_gib if (include_draft and has_draft) else 0.0
        kv_vram = estimate_kv_gib(
            model_spec,
            ctx_cand,
            kv_cand,
            draft_spec=draft_spec if (include_draft and has_draft) else None,
            draft_kv_type=kv_cand,
        )
        ws = _compute_workspace_gib(ub_cand, include_draft and has_draft, n_active)
        return round(effective_vram - (m_vram + d_vram + kv_vram + ws), 3)

    # When the default draft would push a Muse pair off GPU, retry with a
    # compatible draft that fits the same context, KV precision and batch.
    if (muse and is_dflash and draft_path and cfg.get("muse_auto_draft")
            and _resolve_model_path(cfg["muse_auto_draft"], wizza_root) == draft_path
            and _get_arg(args, "-md") and model_path and model_path.is_file()):
        ctx = requested or cur_ctx
        def draft_room(candidate):
            kv = estimate_kv_gib(model_spec, ctx, dense_kv_order[0],
                                 draft_spec=candidate, draft_kv_type=dense_kv_order[0])
            return (effective_vram - model_gib + model_spec.token_embd_gib - candidate.total_gib
                    - kv - _compute_workspace_gib(256, True, n_active))
        if draft_room(draft_spec) < safe_buf:
            from wizza_dflash_match import draft_groups
            for group in draft_groups(model_path, wizza_root):
                candidates = [inspect_gguf_spec(p) for _, p in group]
                fits = [d for d in candidates if (not d.context_length or d.context_length >= ctx)
                        and draft_room(d) >= safe_buf]
                if fits:
                    draft_spec = max(fits, key=lambda d: d.total_gib)
                    draft_gib = draft_spec.total_gib
                    draft_path = draft_spec.path
                    _set_arg(args, "-md", str(draft_path))
                    _set_arg(args, "--spec-draft-n-max", str(draft_spec.draft_block_size - 1))
                    _set_arg(args, "--spec-draft-n-ubatch", str(draft_spec.draft_block_size))
                    changes.append(f"Muse: selected {draft_path.name} to keep the full window resident")
                    break

    # Try Regime 1: 100% Full-GPU Resident (all transformer layers in VRAM!)
    full_plan: dict[str, Any] | None = None
    if model_gib > 0.0:
        if is_spark_uma or effective_vram >= 60.0:
            ctx_ladder = [262144, 131072, 65536, 32768]
        elif effective_vram >= 22.0:
            ctx_ladder = [131072, 65536, 32768, 16384] if (model_spec.is_moe or cur_ctx >= 65536) else [65536, 32768, 16384]
        elif effective_vram >= 14.5:
            ctx_ladder = [131072, 65536, 32768, 16384] if (model_spec.is_moe and cur_ctx >= 65536) else [65536, 32768, 16384]
        else:
            ctx_ladder = [max(cur_ctx, 32768), 32768, 16384, 8192]
        # Filter & deduplicate context ladder within model native limit
        ctx_candidates: list[int] = []
        if requested:
            ctx_ladder = [requested]
        for c_val in ctx_ladder:
            clamped = min(c_val, spec_ctx_cap)
            if clamped >= 4096 and clamped not in ctx_candidates:
                ctx_candidates.append(clamped)
        if not ctx_candidates:
            ctx_candidates = [min(32768, max(4096, spec_ctx_cap))]

        kv_order = dense_kv_order if (not model_spec.is_moe or is_dflash) else moe_kv_order
        emb_options = [False, True] if (model_spec.token_embd_gib >= 0.15 and not is_spark_uma) else [False]
        min_good_ctx = min(32768, spec_ctx_cap)
        high_prec_kvs = [k for k in kv_order if k != "q4_0"]
        good_ctxs = [c for c in ctx_candidates if c >= min_good_ctx] or ctx_candidates

        def _try_full_plan(ctx_cand: int, kv_cand: str, off_emb: bool) -> dict[str, Any] | None:
            hr256 = _full_gpu_headroom(ctx_cand, kv_cand, 256, off_emb, include_draft=True)
            if hr256 < safe_buf:
                return None
            if is_spark_uma or hr256 >= 10.0:
                ub_pick = 2048 if not model_spec.is_moe else 4096
                b_pick = 4096
                nmax_pick = 15
            elif hr256 >= 4.0:
                ub_pick = 1024 if (model_spec.is_moe or hr256 >= 6.0) else 512
                b_pick = 2048
                nmax_pick = 15
            elif hr256 >= 1.2:
                ub_pick = 512
                b_pick = 2048
                nmax_pick = 7
            else:
                ub_pick = 256
                b_pick = 2048
                nmax_pick = 5
            hr_final = _full_gpu_headroom(ctx_cand, kv_cand, ub_pick, off_emb, include_draft=True)
            if hr_final < safe_buf:
                ub_pick = 256
                hr_final = hr256
            return {
                "ctx": ctx_cand,
                "kv": kv_cand,
                "ub": ub_pick,
                "b": b_pick,
                "offload_embd": off_emb,
                "nmax": nmax_pick,
                "headroom": hr_final,
            }

        # Pass 1 (Quality-First): preserve high-precision KV (BF16/F16/Q8_0) & >=32K context using zero-cost token_embd->CPU if needed
        for kv_cand in high_prec_kvs:
            for ctx_cand in good_ctxs:
                for off_emb in emb_options:
                    full_plan = _try_full_plan(ctx_cand, kv_cand, off_emb)
                    if full_plan is not None:
                        break
                if full_plan is not None:
                    break
            if full_plan is not None:
                break
        # Pass 2 (Tight-VRAM Fallback): allow Q4_0 KV or shorter context (<32K) before falling back to CPU spill
        if full_plan is None:
            for ctx_cand in ctx_candidates:
                for kv_cand in kv_order:
                    for off_emb in emb_options:
                        full_plan = _try_full_plan(ctx_cand, kv_cand, off_emb)
                        if full_plan is not None:
                            break
                    if full_plan is not None:
                        break
                if full_plan is not None:
                    break

    regime = "Full-GPU-Resident"
    gdn_label = "FlashAttn + Full-GPU"

    if full_plan is not None:
        # ---- REGIME 1: 100% FULL-GPU RESIDENT (Dense OR MoE!) ----
        # A measured per-model limit can shorten a round; never grow the
        # solver's window, or override a spill / multi-GPU fallback.
        limits = cfg.get("draft_max_by_gpu")
        if not muse and is_dflash and not multi_gpu_indices and isinstance(limits, dict):
            limit = limits.get(primary.name)
            if type(limit) is int and 0 < limit < full_plan["nmax"]:
                changes.append(f"DFlash-2: {primary.name} draft limit {full_plan['nmax']} -> {limit}")
                full_plan["nmax"] = limit
        if muse and is_dflash:
            # FP32 target hidden states for the DFlash feature projection.
            # Allocate up to 1/32 of remaining headroom to this transient buffer.
            tap_bytes = len(draft_spec.draft_layers) * model_spec.embedding_length * 4
            if tap_bytes:
                budget = max(1, int(full_plan["headroom"] * (1 << 30) / 32 / tap_bytes))
                batch = min(full_plan["ub"], max(draft_spec.draft_block_size, 1 << (budget.bit_length() - 1)))
                full_plan["b"] = full_plan["ub"] = batch
                changes.append(f"Muse DFlash-2: {tap_bytes} B/token capture, batch {batch}")
            if "-lm" in args and "--load-mode" not in args:
                _set_arg(args, "--load-mode", _get_arg(args, "-lm"))
            if hw.ram_avail_gib > (model_gib + draft_gib) * 1.25 and "--load-mode" not in args and not is_spark_uma:
                _set_arg(args, "--load-mode", "none")
        for fl in ("--moe-cache-fit", "--moe-cache-mib", "--moe-cache-cpu-share", "--no-host", "-lm", "-fitt", "-ncffn"):
            _set_arg(args, fl, None)
        _set_arg(args, "-ngl", "99")
        if full_plan["offload_embd"]:
            _set_arg(args, "-ot", r"token_embd\.weight=CPU")
        else:
            _set_arg(args, "-ot", None)
        # Keep -fit off when tight (<1.8 GiB headroom) so default -fitt 1024 never trims layers needlessly
        if full_plan["headroom"] < 1.8 and not is_spark_uma:
            _set_arg(args, "-fit", "off")
        else:
            _set_arg(args, "-fit", "on")
            _set_arg(args, "-fitt", "512")

        _set_arg(args, "-c", str(full_plan["ctx"]))
        _set_arg(args, "-b", str(full_plan["b"]))
        _set_arg(args, "-ub", str(full_plan["ub"]))
        _set_arg(args, "-ctk", full_plan["kv"])
        _set_arg(args, "-ctv", full_plan["kv"])
        cfg["max_context"] = full_plan["ctx"]

        if has_draft:
            _set_arg(args, "-ngld", "99")
            if is_dflash:
                _set_arg(args, "--spec-draft-n-max", str(full_plan["nmax"]))
                _set_arg(args, "-ctkd", full_plan["kv"])
                _set_arg(args, "-ctvd", full_plan["kv"])
            elif is_mtp and full_plan["headroom"] >= 3.0:
                _set_arg(args, "--spec-draft-cpu-moe", None)
                _set_arg(args, "-otd", None)

        # Full-GPU uses ~1-2% CPU -> light thread cap + zero polling = silent, lag-free desktop!
        light_t = min(phys_threads, 8) if not is_spark_uma else phys_threads
        _set_arg(args, "-t", str(light_t))
        _set_arg(args, "-tb", str(light_t))
        _set_arg(args, "--poll", "0")
        _set_arg(args, "--prio", "0")

        kv_up = full_plan["kv"].upper()
        if is_spark_uma:
            v_tier = "DGX-Spark-128GB-UMA"
        elif multi_gpu_indices:
            v_tier = f"Multi-GPU-Resident ({n_active}x GPU · {effective_vram:.0f}G)"
        else:
            v_tier = f"Full-GPU-Resident ({model_gib:.1f}G/{effective_vram:.1f}G)"

        if is_dflash:
            cfg["drafter_label"] = f"DFlash-2 Q4_0 + N-Gram + 100% Full-GPU {kv_up} KV"
            gdn_label = f"FlashAttn + Full-GPU {kv_up} KV + DFlash-2 (n-max={full_plan['nmax']})"
        elif is_mtp:
            cfg["drafter_label"] = f"MTP + N-Gram + 100% Full-GPU {kv_up} KV"
            gdn_label = f"FlashAttn + Full-GPU {kv_up} KV + MTP"
        else:
            cfg["drafter_label"] = f"100% Full-GPU CUDA FlashAttn + {kv_up} KV"
            gdn_label = f"FlashAttn + 100% Full-GPU ({kv_up} KV)"

        emb_note = " (token_embd->CPU)" if full_plan["offload_embd"] else ""
        df_note = f", DFlash-2 n-max={full_plan['nmax']}" if is_dflash else ""
        changes.append(
            f"VRAM Solver [Full-GPU]: {model_gib:.1f} GiB fits in {effective_vram:.1f} GiB{emb_note} -> "
            f"-ngl 99, {full_plan['ctx'] // 1024}K {kv_up} KV, -ub {full_plan['ub']}{df_note} "
            f"(~{full_plan['headroom']:.2f} GiB headroom, --poll 0)"
        )

    elif model_spec.is_moe:
        # ---- REGIME 2: MoE-CACHE-SPILL (In-Graph GPU MoE Cache + RAM-aware Pinned DMA) ----
        regime = "MoE-Cache-Spill"
        for fl in ("--no-host", "-ot", "-fit", "-ncffn"):
            _set_arg(args, fl, None)
        _set_arg(args, "-ngl", "99")
        _set_arg(args, "--moe-cache-fit", "")
        _set_arg(args, "--moe-cache-cpu-share", "0.00")
        fitt_mib = 768 if effective_vram >= 22.0 else 512
        _set_arg(args, "-fitt", str(fitt_mib))

        # Choose KV precision & context so KV never starves the GPU MoE Expert Cache (cap KV <= 18% of VRAM)
        kv_budget = max(0.85, effective_vram * 0.18)
        kv_pick = "q8_0" if effective_vram >= 9.5 else "q4_0"
        ctx_pick = min(16384, spec_ctx_cap)
        for c_cand in ([requested] if requested else [131072, 65536, 32768, 16384, 8192]):
            clamped = min(c_cand, spec_ctx_cap)
            if clamped < 4096:
                continue
            if requested or estimate_kv_gib(model_spec, clamped, kv_pick) <= kv_budget:
                ctx_pick = clamped
                break
        else:
            kv_pick = "q4_0"
            for c_cand in [32768, 16384, 8192, 4096]:
                clamped = min(c_cand, spec_ctx_cap)
                if estimate_kv_gib(model_spec, clamped, kv_pick) <= kv_budget:
                    ctx_pick = clamped
                    break
        kv_used = estimate_kv_gib(model_spec, ctx_pick, kv_pick)
        moe_cache_budget = max(0.0, effective_vram - model_spec.non_expert_gib - kv_used - 0.90)
        if requested and kv_used > kv_budget:
            # Leave room for the requested KV window even when the dense layers alone
            # no longer fit. A fixed -ngl 99 disables the worker's layer fallback.
            _set_arg(args, "-ngl", "auto")
            _set_arg(args, "-fit", "on")
            changes.append("Long context: let the worker fit layers across GPU and host RAM")

        # RAM-aware Pinned DMA (-lm none) vs safe mmap (-lm auto)
        ram_needed = max(model_gib + 8.0, model_gib * 1.15)
        use_pinned = (not is_spark_uma) and (hw.ram_total_gib >= ram_needed) and (hw.ram_avail_gib >= model_gib + 2.0)
        _set_arg(args, "-lm", "none" if use_pinned else "auto")
        if model_gib > hw.ram_total_gib * 0.92:
            warnings.append(
                f"Model ({model_gib:.1f} GiB) approaches/exceeds host RAM ({hw.ram_total_gib:.0f} GiB) -> using mmap streaming (-lm auto)"
            )

        # Keep MTP/DFlash drafter only if MoE GPU cache still has >= 10 GiB after draft
        dropped_draft = False
        if has_draft and (effective_vram < 22.0 or (moe_cache_budget - draft_gib) < 10.0):
            _strip_draft_args(args)
            has_draft = False
            is_dflash = False
            is_mtp = False
            dropped_draft = True
        elif not has_draft and _get_arg(args, "--spec-type") is None:
            _set_arg(args, "--spec-type", "ngram-mod")
            _set_arg(args, "--spec-ngram-mod-n-match", "6")
            _set_arg(args, "--spec-ngram-mod-n-min", "4")
            _set_arg(args, "--spec-ngram-mod-n-max", "12")

        ub_pick = 1024 if effective_vram >= 30.0 else (512 if effective_vram >= 14.5 else 256)
        _set_arg(args, "-c", str(ctx_pick))
        _set_arg(args, "-b", "2048")
        _set_arg(args, "-ub", str(ub_pick))
        _set_arg(args, "-ctk", kv_pick)
        _set_arg(args, "-ctv", kv_pick)
        cfg["max_context"] = ctx_pick
        _set_arg(args, "-t", str(phys_threads))
        _set_arg(args, "-tb", str(phys_threads))
        # High-priority polling only when fast In-Graph GPU MoE cache + pinned DMA is active on >=10 GiB VRAM
        if use_pinned and effective_vram >= 10.0:
            _set_arg(args, "--poll", "100")
            _set_arg(args, "--prio", "2")
        else:
            _set_arg(args, "--poll", "0")
            _set_arg(args, "--prio", "0")

        v_tier = (
            f"Multi-GPU-MoE-Cache ({n_active}x GPU · {effective_vram:.0f}G)"
            if multi_gpu_indices
            else f"MoE-Cache-Spill ({model_gib:.1f}G->{effective_vram:.1f}G)"
        )
        dma_lbl = "Pinned DMA" if use_pinned else "MMap Safe"
        if has_draft:
            cfg["drafter_label"] = f"In-Graph GPU MoE Cache + {dma_lbl} + {'DFlash-2' if is_dflash else 'MTP'}"
        else:
            cfg["drafter_label"] = f"In-Graph GPU MoE Cache + {dma_lbl} + N-Gram"
        gdn_label = f"FlashAttn + In-Graph MoE Cache (~{moe_cache_budget:.1f}G VRAM, {dma_lbl})"
        drop_note = " (dropped draft to maximize GPU MoE cache)" if dropped_draft else ""
        changes.append(
            f"VRAM Solver [MoE-Cache]: {model_gib:.1f} GiB MoE on {effective_vram:.1f} GiB -> "
            f"--moe-cache-fit (~{moe_cache_budget:.1f} GiB GPU cache), -lm {'none' if use_pinned else 'auto'}, "
            f"{ctx_pick // 1024}K {kv_pick.upper()} KV, -ub {ub_pick}{drop_note}"
        )

    else:
        # ---- REGIME 3: DENSE-SPILL (Surgical CPU_REPACK FFN Offload or Live -fit on -ngl auto, Zero OOM, Zero Lag!) ----
        regime = "Dense-Spill"
        for fl in ("--moe-cache-fit", "--moe-cache-mib", "--moe-cache-cpu-share", "-ncffn"):
            _set_arg(args, fl, None)

        has_repack = bool(model_spec.repack_ffn_blocks or model_spec.repack_partial_blocks)
        # On tiny VRAM (<= 9.5 GiB) or when a heavy GPU draft steals >22% of VRAM on a non-repackable spill,
        # drop the heavy draft so maximum target layers remain on GPU (zero OOM + much faster decode!).
        dropped_draft = False
        if has_draft and (
            # The DFlash context needs its target during creation. Native fit
            # cannot measure that pair, so on a long-context spill avoid paging
            # the draft through Windows shared GPU memory.
            (requested > 32768 and is_dflash)
            or (effective_vram <= 9.5 and (model_gib + draft_gib) > effective_vram)
            or ((not has_repack) and draft_gib > effective_vram * 0.22)
        ):
            _strip_draft_args(args)
            has_draft = False
            is_dflash = False
            is_mtp = False
            draft_gib = 0.0
            dropped_draft = True

        # The opt-in preset trades KV precision for residency only on a
        # single-device Muse spill. Full-GPU plans retain the original cache.
        fast_long = (requested == 262144 and not has_draft and n_active == 1
                     and not primary.is_uma and primary.cc >= 75
                     and (cfg.get("muse_fast_256k") is True or os.getenv("WIZZA_MUSE_FAST_256K") == "1"))
        if fast_long:
            dense_kv_order = ["q8_0"]
            warnings.append("Muse 256K Fast uses Q8_0 KV. Model weights are unchanged. Answers may differ.")

        # Keep KV compact so maximum Dense layers stay on GPU
        kv_budget = max(0.60, effective_vram * 0.10)
        if effective_vram >= 22.0:
            ctx_opts = [49152, 32768, 16384, 8192]
        elif effective_vram >= 14.5:
            ctx_opts = [49152, 32768, 16384, 8192]
        elif effective_vram >= 10.5:
            ctx_opts = [32768, 16384, 8192]
        else:
            ctx_opts = [16384, 8192, 4096]
        if requested:
            ctx_opts = [requested]
        kv_pick = dense_kv_order[0]
        ctx_pick = min(ctx_opts[-1], spec_ctx_cap)
        found_kv = False
        for kv_c in dense_kv_order:
            for c_c in ctx_opts:
                clamped = min(c_c, spec_ctx_cap)
                if clamped < 4096:
                    continue
                kv_sz = estimate_kv_gib(
                    model_spec,
                    clamped,
                    kv_c,
                    draft_spec=draft_spec if has_draft else None,
                    draft_kv_type=kv_c,
                )
                if kv_sz <= kv_budget:
                    kv_pick = kv_c
                    ctx_pick = clamped
                    found_kv = True
                    break
            if found_kv:
                break

        ub_pick = 128 if fast_long else (512 if effective_vram >= 14.5 else 256)
        kv_used = estimate_kv_gib(
            model_spec,
            ctx_pick,
            kv_pick,
            draft_spec=draft_spec if has_draft else None,
            draft_kv_type=kv_pick,
        )
        ws = _compute_workspace_gib(ub_pick, has_draft, n_active)
        total_need = model_gib + draft_gib + kv_used + ws
        deficit = max(0.0, total_need - (effective_vram - safe_buf))

        # With a fixed Muse window native fit needs an empty tensor override
        # list to place layers and KV together. A manual -ot makes it abort.
        offload_embd = not requested and model_spec.token_embd_gib >= 0.05
        rem_deficit = max(0.0, deficit - (model_spec.token_embd_gib if offload_embd else 0.0))
        chosen_full: list[int] = []
        chosen_partial: dict[tuple[str, ...], list[int]] = {}
        repack_covered = 0.0

        if not requested and rem_deficit > 0.05 and has_repack:
            # Prefer middle/early repack blocks >= 6 first (preserving sensitive first layers on GPU), then < 6
            ordered_full = sorted(model_spec.repack_ffn_blocks, key=lambda x: (0 if x[0] >= 6 else 1, x[0]))
            for bi, ffn_gib in ordered_full:
                if repack_covered >= rem_deficit + 0.15:
                    break
                chosen_full.append(bi)
                repack_covered += ffn_gib
            if repack_covered < rem_deficit + 0.15 and model_spec.repack_partial_blocks:
                ordered_part = sorted(model_spec.repack_partial_blocks, key=lambda x: (0 if x[0] >= 6 else 1, x[0]))
                for bi, part_gib, keys in ordered_part:
                    if repack_covered >= rem_deficit + 0.15:
                        break
                    chosen_partial.setdefault(keys, []).append(bi)
                    repack_covered += part_gib

        ot_str = _format_surgical_ot(offload_embd, chosen_full, chosen_partial)
        _set_arg(args, "-ot", ot_str)

        used_repack = bool(chosen_full or chosen_partial)
        if used_repack:
            _set_arg(args, "--no-host", "")
        else:
            _set_arg(args, "--no-host", None)

        # Leave global attention and its entire long KV on the GPU when
        # offloading only the initial sliding-window layers makes that feasible.
        prefix = 0
        if (fast_long and model_spec.sliding_window and model_spec.block_count > 0
                and len(model_spec.swa_mask) == model_spec.block_count
                and False in model_spec.swa_mask):
            local = model_spec.swa_mask.index(False)
            core = model_gib - model_spec.token_embd_gib
            need = core * (model_spec.block_count - local) / model_spec.block_count + kv_used + ws
            if local and 0 < core and need <= min(primary.vram_free_gib, effective_vram - safe_buf):
                prefix = local
        margin = 1536 if fast_long else 512
        _set_arg(args, "-fit", "off" if prefix else "on")
        _set_arg(args, "-fitt", None if prefix else str(margin))
        _set_arg(args, "-ngl", str(model_spec.block_count + 1 - prefix) if prefix else "auto")
        if fast_long and hw.ram_avail_gib > model_gib * 1.5 and "--load-mode" not in args:
            _set_arg(args, "--load-mode", "none")

        _set_arg(args, "-c", str(ctx_pick))
        _set_arg(args, "-b", str(ub_pick) if requested else "2048")
        _set_arg(args, "-ub", str(ub_pick))
        _set_arg(args, "-ctk", kv_pick)
        _set_arg(args, "-ctv", kv_pick)
        cfg["max_context"] = ctx_pick
        if has_draft:
            _set_arg(args, "-ngld", "99")
            if is_dflash:
                _set_arg(args, "--spec-draft-n-max", "7" if effective_vram >= 15.0 else "5")
                _set_arg(args, "-ctkd", kv_pick)
                _set_arg(args, "-ctvd", kv_pick)

        # Mandatory Anti-Lag CPU Policy for Dense CPU spill: ~50% cores, normal priority, zero busy-poll!
        safe_t = max(4, min(phys_threads, hw.logical_cores // 2)) if hw.logical_cores >= 8 else max(2, hw.logical_cores)
        _set_arg(args, "-t", str(safe_t))
        _set_arg(args, "-tb", str(safe_t))
        _set_arg(args, "--poll", "0")
        _set_arg(args, "--prio", "0")
        if model_gib > hw.ram_total_gib * 0.85 or (deficit + 6.0) > hw.ram_total_gib:
            _set_arg(args, "-lm", "auto")
            warnings.append(
                f"Dense spill ({deficit:.1f} GiB) on {hw.ram_total_gib:.0f} GiB RAM -> enforced -lm auto (mmap safety)"
            )
        else:
            _set_arg(args, "-lm", None)

        kv_up = kv_pick.upper()
        n_repack_blks = len(chosen_full) + sum(len(v) for v in chosen_partial.values())
        if used_repack:
            v_tier = f"Dense-Repack-Spill ({model_gib:.1f}G->{effective_vram:.1f}G)"
            gdn_label = f"FlashAttn + {kv_up} KV + AVX-512 CPU_REPACK ({n_repack_blks} FFN blks)"
            cfg["drafter_label"] = (
                f"DFlash-2 Q4_0 + N-Gram + Surgical CPU_REPACK ({kv_up} KV)"
                if is_dflash
                else f"Surgical CPU_REPACK + {kv_up} KV + N-Gram"
            )
            changes.append(
                f"VRAM Solver [Dense-Repack]: deficit {deficit:.1f} GiB -> offloaded token_embd + {n_repack_blks} CPU_REPACK FFN blocks "
                f"(~{repack_covered + (model_spec.token_embd_gib if offload_embd else 0.0):.1f} GiB), -fit on -ngl auto, {ctx_pick // 1024}K {kv_up} KV, --poll 0 -t {safe_t}"
            )
        elif prefix:
            v_tier = f"Muse 256K Fast ({prefix} local layers on CPU)"
            gdn_label = "FlashAttn + Q8_0 KV + global attention on GPU"
            cfg["muse_cpu_prefix"] = prefix
            cfg["drafter_label"] = "N-Gram" if _get_arg(args, "--spec-type") == "ngram-mod" else "Off"
            changes.append(f"Muse: {prefix} leading sliding-window layers on CPU, all global layers on GPU")
        else:
            v_tier = f"Dense-Fit-Spill ({model_gib:.1f}G->{effective_vram:.1f}G)"
            gdn_label = f"FlashAttn + Live Auto-Fit ({kv_up} KV · Zero-OOM)"
            cfg["drafter_label"] = (
                f"DFlash-2 Q4_0 + Auto-Fit Spill ({kv_up} KV)"
                if is_dflash
                else f"Auto-Fit GPU/CPU Spill ({kv_up} KV · Zero-OOM)"
            )
            drop_note = " (dropped heavy draft to keep max target layers on GPU)" if dropped_draft else ""
            changes.append(
                f"VRAM Solver [Dense-AutoFit]: {total_need:.1f} GiB required (deficit {deficit:.1f} GiB) -> "
                f"-fit on -fitt {margin} -ngl auto, {ctx_pick // 1024}K {kv_up} KV, --poll 0 -t {safe_t}{drop_note}"
            )

    if muse:
        if is_dflash:
            width = min(draft_spec.draft_block_size - 1, int(_get_arg(args, "--spec-draft-n-max") or 1))
            _set_arg(args, "--spec-draft-n-max", str(width))
            _set_arg(args, "--spec-draft-n-ubatch", str(draft_spec.draft_block_size))
            cfg["drafter_label"] = f"Muse · DFlash-2 up to {width} · {kv_up} KV"
            if full_plan and not multi_gpu_indices:
                cfg["muse_resident"] = True
        else:
            _set_arg(args, "--spec-draft-sampling", None)
            if requested and _get_arg(args, "--spec-type") == "ngram-mod":
                _set_arg(args, "--spec-ngram-mod-n-match", "16")
            if requested > 32768 and full_plan is None and dropped_draft:
                changes.append("Muse: reserving GPU memory for the long window, using N-Gram without DFlash-2")
            else:
                changes.append("Muse: no compatible resident DFlash-2, keeping target verification")
    cfg["args"] = args
    cfg["env"] = env
    r_tier = (
        "128GB-Unified-LPDDR5X"
        if is_spark_uma
        else ("64GB-DDR5" if hw.ram_total_gib >= 48.0 else f"{int(hw.ram_total_gib)}GB-RAM")
    )
    max_ctx = int(cfg.get("max_context") or _get_arg(args, "-c", "32768") or 32768)
    spec_t = _get_arg(args, "--spec-type", "none") or "none"
    rep = AutoTuneReport(
        enabled=True,
        preset_kind=str(cfg.get("family") or model_spec.arch or "gguf"),
        vram_tier=v_tier,
        ram_tier=r_tier,
        arch_tier=primary.arch_label,
        primary_gpu_index=primary.index,
        multi_gpu_indices=multi_gpu_indices,
        gpu_transport="layer split" if multi_gpu_indices else "single",
        cuda_source=hw.cuda_source,
        kv_mode=_get_arg(args, "-ctk", "q8_0") or "q8_0",
        max_context=max_ctx,
        prefill_chunk=f"ub={_get_arg(args, '-ub', '512')}",
        prefill_ring=f"t={_get_arg(args, '-t', str(phys_threads))} spec={spec_t}",
        drafter_label=str(cfg.get("drafter_label") or "Universal GGUF"),
        gdn_tc_label=gdn_label,
        ple_io="mmap" if (_get_arg(args, "-lm") != "none") else "pinned",
        conv_cache_mib=0,
        changes=changes,
        warnings=warnings,
        hardware=hw,
    )
    return cfg, rep


def _qwen4_expert_bytes(pack: Path | None) -> int:
    """Validate all 40 native layer spans. Never estimate from a quant label."""
    if pack is None:
        return 0
    try:
        index = pack / "native_experts.txt"
        if index.stat().st_size > 65536:
            return 0
        header, *rows = index.read_text(encoding="utf-8-sig").splitlines()
        spec = re.search(r"n_expert 256, total (\d+)", header)
        if not spec or len(rows) != 40:
            return 0
        total = 0
        for layer, row in enumerate(rows):
            number, gu, down, offset, stride, gate, up, proj = map(int, row.split()[:8])
            if (layer != number or offset != total or stride <= 0 or stride > 16 << 20
                    or min(gu, down, gate, up, proj) < 0):
                return 0
            total += stride * 256
        return total if total == int(spec[1]) else 0
    except (OSError, ValueError):
        return 0


def mixed_capacity(pack, profile, budget_bytes, guard=0):
    """Count real resident slots in profile order before the native free-memory clamp."""
    if not _qwen4_expert_bytes(pack) or guard < 0 or not profile:
        return None
    try:
        rows = (pack / "native_experts.txt").read_text(encoding="utf-8-sig").splitlines()[1:]
        sizes = [int(row.split()[4]) for row in rows]
        with profile.open("rb") as stream:
            magic, version, layers, experts, limit, count = struct.unpack("<4s5I", stream.read(24))
            if ((magic, version, layers, experts) != (b"STRP", 1, len(rows), 256)
                    or not 0 < count <= limit <= layers * experts):
                return None
            data = stream.read(count * 4)
        if len(data) != count * 4:
            return None
        order = list(struct.iter_unpack("<HH", data))
        if len(set(order)) != count or any(l >= layers or e >= experts for l, e in order):
            return None
        unit = (max(sizes) + 255) & ~255
        units = min(count, budget_bytes // unit)
        used = slots = 0
        for layer, _ in order:
            stride = (sizes[layer] + guard + 255) & ~255
            if used + stride > units * unit:
                break
            used += stride
            slots += 1
        return units, slots, used
    except (OSError, ValueError, IndexError, struct.error):
        return None


def _cache_budget(cfg, root, pack, mib, changes):
    args = cfg["args"]
    if (mib <= 0 or _get_arg(args, "--expert-cache") != "auto"
            or any(os.getenv(k, cfg["env"].get(k, "0")) != "0" for k in
                   ("WIZZA_MMQ_DIRECT", "WIZZA_EXPERT_NIBBLE"))):
        return False
    profile = _resolve_model_path(_get_arg(args, "--expert-profile"), root)
    result = mixed_capacity(pack, profile, int(mib * 2**20))
    if not result:
        return False
    units, slots, used = result
    if not 1 < units <= slots < 10240:
        return False
    _set_arg(args, "--expert-cache", str(units))
    changes.append(f"Mixed profile: {units} max-size units, up to {slots} slots "
                   f"({used / 2**20:.1f} MiB) before native memory checks")
    return True


def _stable_qwen4_schedule(cfg, gpu, root, changes):
    """Build the guarded IQ4_XS candidate for migration or a fresh timing trial."""
    env, args = cfg["env"], cfg["args"]
    if (os.environ.get("WIZZA_ADA_STABLE", env.get("WIZZA_ADA_STABLE", "1")) == "0"
            or Path(cfg.get("exe", "")).name.lower() not in (
                ("wizza-engine", "wizza-engine-allbits", "wizza-engine-allbits.exe") if sys.platform.startswith("linux")
                else ("wizza-engine-allbits.exe",))
            or any(k in os.environ or k in env for k in (
                "WIZZA_PREFILL_CPU_SHARE", "WIZZA_DF2_PHASE", "WIZZA_DF2_ADAPTIVE",
                "WIZZA_SPEC_FIXED", "WIZZA_SPEC_FIXED_TABLE", "WIZZA_DETERMINISTIC"))
            or "--draft-costs" in args or _get_arg(args, "--expert-cache") != "auto"
            or _get_arg(args, "--kv") != "int8" or "--kv-grow" not in args
            or _get_arg(args, "--max-context") != "262144"
            or _get_arg(args, "--vram-reserve-mib") != "512" or root is None):
        return
    pack = _resolve_model_path(_get_arg(args, "--pack"), root)
    if pack is None or _qwen4_expert_bytes(pack) != 18622709760:
        return
    # The native allocator prices a numeric budget in largest-blob units.
    # Do not force residency under desktop pressure or on other quant layouts.
    # 2,800 x 2,162,688 bytes held 3,329 mixed experts on the measured profile.
    if gpu.vram_free_mib < 10480:
        return
    try:
        rows = [r.split() for r in (pack / "native_experts.txt").read_text(
            encoding="utf-8-sig").splitlines() if r.strip() and not r.startswith("#")]
        if len(rows) != 40 or {int(r[4]) for r in rows} != {1703936, 2162688}:
            return
    except (OSError, ValueError, IndexError):
        return
    if not _cache_budget(cfg, root, pack, 5775, changes):
        return
    # Freeze the two independent timing inputs: the prefill CPU share and
    # speculative window decisions (phase controller and suffix cost table).
    # Historical medians in ms for widths 1..8, used only to match the old fingerprint.
    env.update(WIZZA_PREFILL_CPU_SHARE="0", WIZZA_DF2_PHASE="0",
               WIZZA_SPEC_FIXED="1",
               WIZZA_SPEC_FIXED_TABLE="12.45,13.88,14.96,16.4,18.05,19.85,21.95,22.96")
    changes.append("Qwen4 IQ4_XS: GPU prefill, measured DFlash2 costs")


def _rtx_schedule(cfg, raw, hw, gpu, calibration, changes, *, flash, root=None):
    """Apply the measured model-specific schedule after calibration and hardware checks."""
    env, args = cfg["env"], cfg["args"]
    # Flash stays opt-in. It finished sooner but regressed in pooled decode.
    default = "1" if raw.get("_auto_ada") and not flash else "0"
    mode = os.environ.get("WIZZA_ADA_SCHEDULE", env.get("WIZZA_ADA_SCHEDULE", default))
    if mode != "1" or calibration != "hardware plan" or os.environ.get("WIZZA_CALIBRATION") == "0":
        return
    if (gpu.cc < 75 or gpu.cc not in ARCH_FAMILIES or gpu.is_uma or hw.l3_cores < 3
            or hw.is_hybrid_intel):
        return
    # Keep an existing verified profile only on the installation that measured it.
    # Fresh machines start with their native plan and race candidates at service startup.
    migrate = raw.get("_auto_ada") and not flash and "WIZZA_ADA_SCHEDULE" not in env and (
        "WIZZA_ADA_SCHEDULE" not in os.environ)
    target = cfg
    cfg = copy.deepcopy(cfg)
    env, args = cfg["env"], cfg["args"]
    pending = []
    if (any(k in os.environ or k in env for k in ("WIZZA_DETERMINISTIC", "WIZZA_HOST_CORE",
            "WIZZA_POOL_WORKERS", "WIZZA_SPEC_FIXED", "WIZZA_PCIE_FRAC"))
            or os.environ.get("WIZZA_RTX_MODE", env.get("WIZZA_RTX_MODE", "auto")) != "auto"
            or set(raw.get("args", ())).intersection({"--host-core", "--pool-workers", "--pool-affinity",
                "--deterministic", "--no-host-worker", "--resident-experts"})
            or env.get("WIZZA_VERIFY_DEVICE_HITS") != "1"):
        return
    required = {"--pcie-frac": "0", "--expert-cache": "auto", "--draft": "dflash2",
                "--spec": "8", "--draft-cap": "8", "--host-core": "last", "--pool-workers": str(hw.l3_cores),
                "--draft-conf": "0.30" if flash else "0.32"}
    if any(_get_arg(args, k) != val for k, val in required.items()):
        return
    source = Path(str(_get_arg(args, "--native") or "")).name.upper()
    family, quant = ("FLASH", "IQ2_XS") if flash else ("QWEN4", "IQ4_XS")
    if family not in source or quant not in source or not source.endswith(".GGUF"):
        return
    if raw.get("_auto_ada"):
        base = "wizza-flashnext" if flash else "wizza-engine-direct"
        if (root is None or Path(cfg["exe"]).stem != base or len(hw.gpus) != 1
                or gpu.vram_free_mib < 0.82 * gpu.vram_total_mib or hw.ram_avail_gib < (40 if flash else 28)):
            return
        # Defer format probing until after the hardware, opt-out and calibration guards.
        if __package__:
            from .wizza_router import verified_allbits
        else:
            from wizza_router import verified_allbits
        native = _resolve_model_path(_get_arg(args, "--native"), root)
        alt = verified_allbits(root, native, flash) if native is not None else None
        if not alt:
            return
        cfg["exe"] = alt
        pending.append("Verified native runtime " + alt)
    # The native host also drains expert jobs. Count it in the shared L3 budget.
    _set_arg(args, "--host-core", "first")
    _set_arg(args, "--pool-workers", str(hw.l3_cores - 1))
    # Lower the initial cumulative draft-confidence cutoff. The existing cost
    # controller still adjusts it online and the target checks every proposal.
    confidence = "0.28" if flash else "0.20"
    _set_arg(args, "--draft-conf", confidence)
    pending.append(f"DFlash2 · host and {hw.l3_cores - 1} workers, draft confidence {confidence}")
    if migrate:
        _stable_qwen4_schedule(cfg, gpu, root, pending)
        if __package__:
            from .wizza_decode_tune import previous_measurement
        else:
            from wizza_decode_tune import previous_measurement
        if not previous_measurement(cfg, hw, gpu, root):
            return
        pending.append("Retained previously measured local baseline")
    target["args"][:] = args
    target["env"].update(env)
    if "exe" in cfg:
        target["exe"] = cfg["exe"]
    changes.extend(pending)


def target_only(cfg, report):
    """Keep placement and sampling, remove all sources of speculative proposals."""
    for flag in ("--mtp", "--mtp-q4", "--mtp-draft-vocab", "--draft", "--draft-model",
                 "--draft-tap", "--draft-fallback", "--draft-cap", "--draft-conf",
                 "--draft-mtp-spec", "--draft-mtp-min-p", "--spec", "--spec-min-p",
                 "--lookup-chain", "--lookup-max-t", "--lookup-sizes"):
        _set_arg(cfg["args"], flag, None)
    # Native IQ --serve requires at least two allocated rows even when
    # draft_on is false. Explicitly disable its default suffix matcher.
    _set_arg(cfg["args"], "--spec", "2")
    _set_arg(cfg["args"], "--suffix-draft", "0")
    cfg["drafting"] = "none"
    cfg["drafter_label"] = "Native target only"
    cfg["engine_brand"] = cfg.get("engine_brand", "Wizza").replace(" DFLASH2", "")
    cfg["env"].update(WIZZA_DRAFT_AUTO_LANG="0", WIZZA_CHRONO_SUFFIX="0")
    report.drafter_label = "Native target only"
    report.adaptive_draft = False


def _rtx_plan(cfg, primary, root, changes, warnings, use_calibration):
    """Focus on one RTX. No sampling, context or speculative policy changes in auto."""
    env, args = cfg["env"], cfg["args"]
    if (primary.cc not in (75, 86, 89, 120)
            or _get_arg(args, "--draft") != "dflash2" or primary.is_uma):
        return
    mode = os.environ.get("WIZZA_RTX_MODE", env.get("WIZZA_RTX_MODE", "auto")).lower()
    if mode not in ("auto", "trial", "consistent"):
        return
    pack = _resolve_model_path(_get_arg(args, "--pack"), root)
    size = _qwen4_expert_bytes(pack)
    if not size:
        return
    changes.append(f"RTX sm_{primary.cc} · {size / 2**30:.2f} GiB of routed experts, "
                   "native allocator checks each profile slot against free VRAM")
    # Turing has a separate kernel set. Never advertise K-down there.
    if primary.cc == 75:
        env.pop("WIZZA_KDOWN", None)
    elif primary.cc >= 80:
        for key in ("WIZZA_PF_FUSED", "WIZZA_PF_FUSED_KQ", "WIZZA_KDOWN"):
            if key in os.environ:
                env[key] = os.environ[key]
            else:
                env.setdefault(key, "1")
    if mode == "consistent":
        _set_arg(args, "--pcie-frac", "1")
        env.update(WIZZA_DETERMINISTIC="1", WIZZA_PREFILL_CPU_SHARE="0",
                   WIZZA_SPEC_FIXED="1", WIZZA_ADAPT_FETCH="0", WIZZA_RTX_EXPERT_TUNE="0")
        if _get_arg(args, "--expert-cache") == "auto":
            budget = min(primary.vram_total_mib - 7168, primary.vram_free_mib - 5120)
            if not _cache_budget(cfg, root, pack, budget, changes):
                warnings.append("Mixed profile unavailable or guarded, retaining native cache sizing")
        changes.append("RTX consistency diagnostic · fixed draft costs and GPU expert misses")
        return
    if not use_calibration or os.environ.get("WIZZA_CALIBRATION") == "0":
        return
    if any(k in os.environ or k in env for k in
           ("WIZZA_EXP_MODE", "WIZZA_RTX_EXPERT_TUNE", "WIZZA_DETERMINISTIC",
            "WIZZA_OLD_IQ_MMVQ", "WIZZA_EXPERT_NIBBLE")) or "--deterministic" in args:
        return
    # The server compares complete workers after final placement and draft selection.
    # The layout probe inside Allbits alone cannot select a faster executable.
    env["WIZZA_RTX_EXPERT_TUNE"] = "1"


def _measure_hypercore_sizes(args: list[str], wizza_root: Path) -> tuple[float, float]:
    """Return (vram_resident_need_gib, total_ram_need_gib) from real HyperCore --native / --pack / --ple-gguf files."""
    native_p = _resolve_model_path(_get_arg(args, "--native"), wizza_root)
    pack_p = _resolve_model_path(_get_arg(args, "--pack"), wizza_root)
    ple_p = _resolve_model_path(_get_arg(args, "--ple-gguf"), wizza_root)
    native_gib = 0.0
    if native_p is not None and native_p.is_file():
        native_gib = native_p.stat().st_size / (1024**3)
    dense_gib = 0.0
    if pack_p is not None and (pack_p / "dense.bin").is_file():
        dense_gib = (pack_p / "dense.bin").stat().st_size / (1024**3)
    ple_gib = 0.0
    if ple_p is not None and ple_p.is_file() and not (
            native_p and native_p.is_file() and ple_p.samefile(native_p)):
        ple_gib = ple_p.stat().st_size / (1024**3)
    if native_gib <= 0.1:
        return 0.0, 0.0
    # Full GPU-resident needs native experts + dense trunk + ~3.0 GiB KV/draft/CUDA scratch
    vram_need = round(native_gib + dense_gib + 3.0, 2)
    # A split Atomic pack may include PLE in shard 1 and experts in later shards.
    # Count the actual experts and packed projections separately from host-only PLE.
    proj = _resolve_model_path(_get_arg(args, "--native-dense-gguf"), wizza_root)
    if proj and proj.name == "native_projections.bin" and proj.is_file() and proj.parent == pack_p:
        experts = _qwen4_expert_bytes(pack_p)
        if experts and dense_gib > 0 and proj.stat().st_size:
            vram_need = round((experts + proj.stat().st_size) / 2**30 + dense_gib + 3.0, 2)
    ram_need = round(native_gib + dense_gib + ple_gib, 2)
    return vram_need, ram_need


# ---------------------------------------------------------------------------
# Adaptive Resource Allocation Engine
# ---------------------------------------------------------------------------
def _tier_memory(gpu: GpuDeviceInfo) -> float:
    # Native allocator checks current free bytes again after CUDA initialization.
    # Account for other processes without charging normal desktop use twice.
    if gpu.vram_free_mib < 0 or gpu.is_uma:
        return gpu.vram_total_gib
    return min(gpu.vram_total_gib, gpu.vram_free_gib + 1.5)


def auto_tune_config(
    raw_cfg: dict[str, Any],
    wizza_root: Path,
    cfg_path: Path | None = None,
    hw: HardwareProfile | None = None,
    *,
    model_spec: GgufModelSpec | None = None,
    draft_spec: GgufModelSpec | None = None,
    hc_vram_need_gib: float | None = None,
    hc_ram_need_gib: float | None = None,
    use_calibration: bool = True,
) -> tuple[dict[str, Any], AutoTuneReport]:
    """
    Return a deep-copied, hardware-adapted config plus a human/API-readable AutoTuneReport.

    Disable auto-tuning via `cfg["auto_tune"] = false` or environment `WIZZA_AUTOTUNE=0`.
    """
    if raw_cfg.get("model_selector") == "muse-glimmer":
        from wizza_router import build_auto_config
        resolved, _, _ = build_auto_config("muse", wizza_root, hw=hw,
                                            auto_pack=raw_cfg.get("dense_autopack", True))
        raw_cfg = {**resolved, **{k: v for k, v in raw_cfg.items() if k != "model_selector"}}
    cfg = copy.deepcopy(raw_cfg)
    preset = _infer_preset_kind(cfg, cfg_path)
    env_flag = os.environ.get("WIZZA_AUTOTUNE", "").strip().lower()
    enabled = (cfg.get("auto_tune", True) is not False) and (env_flag not in ("0", "false", "off", "no"))

    if hw is None:
        hw = probe_hardware(wizza_root, list(cfg.get("lib_dirs") or []))

    # Always refresh portable CUDA lib_dirs even if auto_tune is disabled
    if hw.cuda_lib_dirs:
        cfg["lib_dirs"] = list(hw.cuda_lib_dirs)

    args = [str(a) for a in (cfg.get("args") or [])]
    env: dict[str, str] = {str(k): str(v) for k, v in (cfg.get("env") or {}).items()}
    changes: list[str] = []
    warnings: list[str] = []

    if cfg.get("draft_reason"):
        warnings.append("Qwen4 DFlash2 unavailable: " + cfg["draft_reason"])
    cfg.pop("_auto_remote", None)
    cfg.pop("_require_p2p", None)
    amd = any(g.arch for g in hw.gpus)
    visible = (wizza_amd.visible_mask(env, os.environ) if amd
               else env.get("CUDA_VISIBLE_DEVICES", os.getenv("CUDA_VISIBLE_DEVICES")))
    if visible is not None:
        # A native --gpu argument replaces the CUDA or HIP visibility mask before GPU init.
        # Keep the caller's access boundary, including when tuning is disabled.
        _set_arg(args, "--gpu", None)
        cfg["args"] = args
        if enabled:
            hw = copy.copy(hw)
            hw.gpus = hw.visible_gpus(env)
            if not hw.gpus:
                enabled = False
                warnings.append(f"Unresolved {'HIP' if amd else 'CUDA'} visibility mask. Automatic placement disabled.")
            else:
                cfg["gpu"] = hw.gpus[0].index

    ek_low = str(cfg.get("engine_kind") or "").lower()
    exe_low = str(cfg.get("exe") or "").lower()
    is_qwen4_target = (
        ek_low == "qwen4_native"
        or (
            ek_low not in ("llamacpp", "nemo_native", "muse_native")
            and (
                str(cfg.get("arch") or "").lower() in ("qwen4exp", "qwen4exp_q4_lite")
                or "wizza-engine" in exe_low
                or "wizza-flashnext" in exe_low
            )
        )
    )
    native_family = cfg.get("family") in ("nemochonk", "muse-glimmer") or is_qwen4_target
    if native_family:
        # Never widen a caller's mask, even if probing was disabled or failed.
        for key in ("host_gpu_uuid","host_gpu_mask","host_peer_probe","host_nvlink_confirmed","host_device_id",
                    "host_visible_candidates","host_physical_gpu"):
            cfg.pop(key,None)
        if visible is not None:
            cfg["host_gpu_mask"]=visible
    if native_family and enabled and hw.gpus and os.getenv("WIZZA_RUNTIME_HOST", "auto").strip().lower() not in ("0", "off", "false"):
        from wizza_host_policy import select_device
        selected = select_device(hw.gpus, visible is not None, cfg.get("gpu"))
        if selected is None:
            raise ValueError("No supported visible GPU for native host")
        cfg["host_visible_candidates"] = len(hw.gpus)
        cfg["host_physical_gpu"] = selected.index
        if selected.uuid:
            cfg["host_device_id"] = [selected.uuid, selected.cc, selected.vram_total_mib,
                                     hw.cpu_brand, hw.logical_cores, round(hw.ram_total_gib)]
        if len(hw.gpus) > 1 and visible is None:
            if not selected.uuid:
                raise ValueError("Multiple devices without UUIDs. Select one via CUDA_VISIBLE_DEVICES.")
            cfg["host_gpu_uuid"] = selected.uuid
        if visible is not None:
            cfg["host_gpu_mask"] = visible
        if len(hw.gpus) > 1:
            # Respect a caller's explicit single-GPU selection. A mask is
            # already in logical device order and must never be widened.
            mode = env.get("WIZZA_Q4_P2P",os.getenv("WIZZA_Q4_P2P","auto")).strip().lower()
            allowed = (is_qwen4_target and mode in ("1","auto") and
                       (visible is not None or cfg.get("gpu") is None))
            peers = [g for g in hw.gpus if g.index!=selected.index and g.cc>=75 and g.uuid]
            confirmed = bool(allowed and peers and all(wizza_devices.nvlink(selected,g) for g in peers))
            # Unknown topology only probes after explicit opt-in. The DLL
            # still requires a passing CUDA data check and measured throughput.
            if allowed and (mode=="1" or confirmed):
                if visible is None:
                    cfg["host_gpu_uuid"]=",".join([selected.uuid,*(g.uuid for g in peers)])
                cfg["host_peer_probe"]=True
                cfg["host_nvlink_confirmed"]=confirmed and len(peers)==len(hw.gpus)-1
                changes.append(f"Native GPU #{selected.index}, testing peer storage at load")
            else:
                changes.append(f"Native host uses GPU #{selected.index} only. Remote execution inactive.")
            hw = copy.copy(hw)
            hw.gpus = [selected]
            cfg["gpu"] = selected.index
    if is_qwen4_target and _has_native_qwen4(wizza_root):
        return _auto_tune_qwen4_native(cfg, args, wizza_root, hw, changes, warnings, model_spec=model_spec, enabled=enabled)

    if ek_low in ("llamacpp", "muse_native"):
        return _auto_tune_universal_gguf(
            cfg,
            args,
            env,
            wizza_root,
            hw,
            enabled,
            changes,
            warnings,
            model_spec=model_spec,
            draft_spec=draft_spec,
        )

    def _drop_cuda_tuning() -> None:
        # The child env is os.environ updated with cfg env, so a dropped key also lets the user's value through.
        for k in wizza_amd.CUDA_TUNING_KEYS:
            env.pop(k, None)

    if not enabled or not hw.gpus:
        if amd:
            _drop_cuda_tuning()
            cfg["env"] = env
            masked = hw.visible_gpus(env) if visible is not None else []
            if masked:
                cfg["gpu"] = masked[0].index  # Telemetry follows the card the mask leaves to the engine.
        if enabled and not hw.gpus:
            warnings.append("NVML unavailable — keeping static config defaults")
        rep = AutoTuneReport(
            enabled=enabled and bool(hw.gpus),
            preset_kind=preset,
            vram_tier="manual",
            ram_tier="manual",
            arch_tier="manual",
            primary_gpu_index=int(cfg.get("gpu") or 0),
            multi_gpu_indices=[],
            cuda_source=hw.cuda_source,
            kv_mode=_get_arg(args, "--kv", "int8") or "int8",
            max_context=int(_get_arg(args, "--max-context", "262144") or 262144),
            prefill_chunk=_get_arg(args, "--prefill", "auto:16384") or "auto:16384",
            prefill_ring=env.get("WIZZA_PREFILL_RING", "auto"),
            drafter_label=(("Hybrid MTP+DFlash2" if "--mtp" in args else "DFlash2")
                           if "--draft-model" in args else ("Native MTP" if "--mtp" in args else "Native target only")),
            gdn_tc_label=f"NP={env.get('WIZZA_GDN_TC_NP', '3')}" if env.get("WIZZA_GDN_TC") == "1" else "off",
            ple_io=_get_arg(args, "--ple-io", "mmap") or "mmap",
            conv_cache_mib=int(_get_arg(args, "--conversation-cache-mib", "6144") or 6144),
            changes=changes,
            warnings=warnings,
            hardware=hw,
        )
        return cfg, rep

    original_args = args.copy()
    # Measure real HyperCore native/pack/PLE file footprint so heavier quants (e.g. Q8_0) & multi-GPU scale accurately
    meas_vram_need, meas_ram_need = _measure_hypercore_sizes(args, wizza_root)
    layout = cfg.get("_flash_layout")
    if layout and "flashnext" in str(cfg.get("exe", "")).lower():
        dense = _resolve_model_path(_get_arg(args, "--pack"), wizza_root)
        if dense and (dense / "dense.bin").is_file():
            weights = (layout["expert_bytes"] + (dense / "dense.bin").stat().st_size) / (1024**3)
            meas_vram_need = round(weights + 3, 2)
            meas_ram_need = round(weights + layout["ple_bytes"] / (1024**3), 2)
    hc_vram_need = hc_vram_need_gib if hc_vram_need_gib is not None else meas_vram_need
    hc_ram_need = hc_ram_need_gib if hc_ram_need_gib is not None else meas_ram_need

    # Pick the primary GPU and optional peer caches before computing tier sizes.
    pref_gpu = cfg.get("gpu")
    devices = hw.gpus
    binary_name = str(cfg.get("exe", "")).lower()
    legacy_codes = {"flashnext-maxwell": (50, 52, 53),
                    "flashnext-legacy": (60, 61, 62, 70, 72)}.get(Path(binary_name).parent.name)
    if legacy_codes:
        devices = [g for g in devices if g.cc in legacy_codes]
        if not devices:
            raise ValueError("No visible GPU compatible with the selected Flash Next legacy executable")
    primary, peers = _pick_primary_gpu(devices, int(pref_gpu) if pref_gpu is not None else None)
    assert primary is not None
    cfg["gpu"] = primary.index
    v_gib = _tier_memory(primary)
    if v_gib < primary.vram_total_gib:
        warnings.append(f"GPU #{primary.index}: {primary.vram_free_gib:.1f} GiB free. Using the {v_gib:.1f} GiB planning tier.")
    if v_gib < 5.5:
        warnings.append("Very little GPU memory available. Free VRAM or choose a smaller model before launch.")
    primary_overflows = v_gib < (hc_vram_need if hc_vram_need > 0.1 else 29.0)
    placement = {"--peer-device", "--layer-split", "--expert-cache-device1",
                 "--expert-cache-device2", "--expert-cache-device3"}
    if placement.intersection(args):
        # Leave an explicit native layout alone, never append a competing cache.
        peers = []
    elif (amd and visible is None) or primary.index != 0 or len(hw.gpus) > 1:
        if not (cfg.get("multi_gpu", True) is not False and primary_overflows and not primary.is_uma):
            peers = []
        ordered = [primary, *(hw.device(i) for i in peers)]
        if visible is None:
            _set_arg(args, "--gpu", ",".join(g.uuid or str(g.index) for g in ordered))
        elif len(hw.gpus) > 1:
            # Reorder only inside the original mask, using stable physical UUIDs.
            env["CUDA_VISIBLE_DEVICES"] = ",".join(g.uuid or str(g.index) for g in ordered)
        if peers:
            for slot_i in range(1, len(peers) + 1):
                _set_arg(args, f"--expert-cache-device{slot_i}", "auto")
            _set_arg(args, "--remote-expert-opt", "")
            peer_vram = sum(g.vram_total_gib for g in ordered[1:])
            changes.append(f"Multi-GPU: +{len(peers)} peer cache GPU(s) (+{peer_vram:.0f} GiB VRAM)")
            cfg["_auto_remote"] = True
        else:
            changes.append(f"Primary GPU auto-selected -> GPU #{primary.index} ({primary.name})")
    else:
        peers = []

    legacy_flash = bool(legacy_codes)
    if primary.cc < 75 and not legacy_flash and not amd:
        warnings.append(f"GPU {primary.name} (sm_{primary.cc}) is older than Turing (sm_75); binary targets sm_75-sm_121")

    # 2. GPU Architecture Kernel Profile (sm_75 / sm_80 / sm_86 / sm_87 / sm_89 / sm_90 / sm_100 / sm_120 / sm_121 DGX Spark)
    cc = primary.cc
    for k in SM_PERF_KEYS:
        env.pop(k, None)
    # Clear stale arch-specific toggles from base config before applying the exact host architecture profile
    env.pop("WIZZA_PF_FUSED_SM75", None)
    env.pop("WIZZA_PREFILL_NVFP4", None)
    env.pop("WIZZA_UMA_DROP_PAGES", None)
    env.pop("WIZZA_UMA_RESERVE_GIB", None)

    def _apply_gdn_tc_policy() -> None:
        if preset == "turbo":
            env["WIZZA_GDN_TC"] = "1"
            env["WIZZA_GDN_TC_NP"] = "1"
        elif preset in ("hyper", "focus"):
            env["WIZZA_GDN_TC"] = "1"
            env["WIZZA_GDN_TC_NP"] = "2"
        else:
            env.pop("WIZZA_GDN_TC", None)
            env.pop("WIZZA_GDN_TC_NP", None)

    if amd:
        arch_tier = primary.arch_label
    elif cc == 121 or primary.is_dgx_spark:
        # NVIDIA DGX Spark (Blackwell GB10, sm_121, 128 GB Unified LPDDR5X): measured BW-7 + Wizza HyperCore stack
        arch_tier = f"Blackwell GB10 · DGX Spark (sm_{cc})"
        env["WIZZA_SM121_PERF"] = "1"
        env["WIZZA_QFUSE"] = "1"
        env["WIZZA_PF_FUSED"] = "1"
        env["WIZZA_PF_FUSED_KQ"] = "1"
        env["WIZZA_HC_UPMIX"] = "1"
        env["WIZZA_SIDE_MIXER"] = "2"
        env["WIZZA_SPEC_COST"] = "1"
        env["WIZZA_EXP_MODE"] = "8"
        env["WIZZA_Q80_ROWS1"] = "1"
        env["WIZZA_PREFILL_NVFP4"] = "w4a4"
        env["WIZZA_UMA_DROP_PAGES"] = "1"
        env["WIZZA_ROUTE_WIN"] = "1"
        env["WIZZA_ADAPT_NOWAIT"] = "0"
        env["WIZZA_VERIFY_ASYNC_LAUNCH"] = "1"
        env["WIZZA_SPEC_PROB_GATE"] = "top"
        env["WIZZA_SELECT_TWO_PASS"] = "1"
        env["WIZZA_DF2_GEMM_TC"] = "1"
        env["WIZZA_DF2_EARLY_LAUNCH"] = "1"
        env.pop("WIZZA_L2_PF", None)  # Avoid L2 prefetch contention on Blackwell
        _apply_gdn_tc_policy()
        changes.append("DGX Spark GB10 (sm_121): QFUSE=1 + PF_FUSED/KQ + NVFP4 w4a4 + UMA page-drop active")
    elif cc == 120:
        # NVIDIA RTX 50 Series / RTX PRO Blackwell (sm_120): QFUSE=1 + NVFP4 w4a4 + NO L2_PF (#6431)
        arch_tier = "Blackwell (sm_120)"
        env["WIZZA_SM120_PERF"] = "1"
        env["WIZZA_QFUSE"] = "1"
        env["WIZZA_PREFILL_NVFP4"] = "w4a4"
        env["WIZZA_ROUTE_WIN"] = "1"
        env["WIZZA_ADAPT_NOWAIT"] = "0"
        env["WIZZA_VERIFY_ASYNC_LAUNCH"] = "1"
        env["WIZZA_SPEC_PROB_GATE"] = "top"
        env["WIZZA_SELECT_TWO_PASS"] = "1"
        env["WIZZA_DF2_GEMM_TC"] = "1"
        env["WIZZA_DF2_EARLY_LAUNCH"] = "1"
        env.pop("WIZZA_L2_PF", None)  # #6431: L2_PF regressed sm_120 decode by 8-12%
        _apply_gdn_tc_policy()
        changes.append("Blackwell sm_120 (RTX 50 / PRO): QFUSE=1 + NVFP4 w4a4 + L2_PF=off (avoids #6431 regression)")
    elif cc in (100, 103) or (cc in (101, 110) and "flashnext" in str(cfg.get("exe", "")).lower()):
        # NVIDIA Blackwell Datacenter (B100 / B200 / GB200: sm_100 / sm_103)
        arch_tier = f"Blackwell Datacenter (sm_{cc})"
        env["WIZZA_SM100_PERF"] = "1"
        env["WIZZA_QFUSE"] = "1"
        env["WIZZA_PF_FUSED"] = "1"
        env["WIZZA_PF_FUSED_KQ"] = "1"
        env["WIZZA_PREFILL_NVFP4"] = "w4a4"
        env["WIZZA_ROUTE_WIN"] = "1"
        env["WIZZA_ADAPT_NOWAIT"] = "0"
        env["WIZZA_VERIFY_ASYNC_LAUNCH"] = "1"
        env["WIZZA_SPEC_PROB_GATE"] = "top"
        env["WIZZA_SELECT_TWO_PASS"] = "1"
        env["WIZZA_DF2_GEMM_TC"] = "1"
        env["WIZZA_DF2_EARLY_LAUNCH"] = "1"
        env.pop("WIZZA_L2_PF", None)
        _apply_gdn_tc_policy()
        changes.append(f"Blackwell Datacenter sm_{cc}: QFUSE=1 + PF_FUSED/KQ + NVFP4 w4a4 + full-HBM profile")
    elif cc == 90:
        # NVIDIA Hopper (H100 / H200: sm_90)
        arch_tier = "Hopper (sm_90)"
        env["WIZZA_SM90_PERF"] = "1"
        env["WIZZA_QFUSE"] = "0"
        env["WIZZA_PF_FUSED"] = "1"
        env["WIZZA_PF_FUSED_KQ"] = "1"
        env["WIZZA_ROUTE_WIN"] = "1"
        env["WIZZA_ADAPT_NOWAIT"] = "0"
        env["WIZZA_VERIFY_ASYNC_LAUNCH"] = "1"
        env["WIZZA_SPEC_PROB_GATE"] = "top"
        env["WIZZA_SELECT_TWO_PASS"] = "1"
        env["WIZZA_DF2_GEMM_TC"] = "1"
        env["WIZZA_DF2_EARLY_LAUNCH"] = "1"
        env.pop("WIZZA_L2_PF", None)
        _apply_gdn_tc_policy()
        changes.append("Hopper sm_90 (H100/H200): PF_FUSED/KQ + 128-row fused tiles + HBM3 profile")
    elif cc == 89:
        # NVIDIA Ada Lovelace (RTX 4060-4090 / L4 / L40S / RTX 6000 Ada: sm_89)
        arch_tier = "Ada Lovelace (sm_89)"
        env["WIZZA_SM89_PERF"] = "1"
        env["WIZZA_QFUSE"] = "0"
        env["WIZZA_ROUTE_WIN"] = "1"
        env["WIZZA_ADAPT_NOWAIT"] = "0"
        env["WIZZA_VERIFY_ASYNC_LAUNCH"] = "1"
        env["WIZZA_L2_PF"] = "1"
        env["WIZZA_SPEC_PROB_GATE"] = "top"
        env["WIZZA_SELECT_TWO_PASS"] = "1"
        env["WIZZA_DF2_GEMM_TC"] = "1"
        env["WIZZA_DF2_EARLY_LAUNCH"] = "1"
        _apply_gdn_tc_policy()
    elif cc in (80, 86, 87):
        # NVIDIA Ampere (A100/A30 sm_80 | RTX 3060-3090 Ti / A4000-A6000 sm_86 | Jetson Orin sm_87)
        arch_tier = f"Ampere (sm_{cc})" if cc != 87 else "Ampere Orin (sm_87)"
        env["WIZZA_SM80_PERF" if cc == 80 else "WIZZA_SM86_PERF"] = "1"
        env["WIZZA_QFUSE"] = "0"
        env["WIZZA_ROUTE_WIN"] = "1"
        env["WIZZA_ADAPT_NOWAIT"] = "0"
        env["WIZZA_VERIFY_ASYNC_LAUNCH"] = "1"
        env["WIZZA_SPEC_PROB_GATE"] = "top"
        env["WIZZA_SELECT_TWO_PASS"] = "1"
        env["WIZZA_DF2_GEMM_TC"] = "1"
        env["WIZZA_DF2_EARLY_LAUNCH"] = "1"
        env.pop("WIZZA_L2_PF", None)  # Avoid PCIe-streaming regression on Ampere
        _apply_gdn_tc_policy()
        changes.append(f"Ampere sm_{cc}: QFUSE=0 + 128-row staged fused prefill + exact GR_UP75 decode stack")
    elif cc == 75:
        arch_tier = "Turing (sm_75)"
        env["WIZZA_SM75_PERF"] = "1"
        env["WIZZA_PF_FUSED_SM75"] = "1"
        env["WIZZA_PF_FUSED_KQ"] = "1"
        env["WIZZA_ROUTE_WIN"] = "1"
        env["WIZZA_ADAPT_NOWAIT"] = "0"
        env["WIZZA_VERIFY_ASYNC_LAUNCH"] = "1"
        env["WIZZA_DF2_EARLY_LAUNCH"] = "1"
        env["WIZZA_SPEC_PROB_GATE"] = "top"
        env.pop("WIZZA_QFUSE", None)
        env.pop("WIZZA_L2_PF", None)
        env.pop("WIZZA_GDN_TC", None)
        env.pop("WIZZA_GDN_TC_NP", None)
        env.pop("WIZZA_SELECT_TWO_PASS", None)
        changes.append(f"Turing sm_{cc}: m8n8k16 INT8 Tensor-Core fused prefill (PF_FUSED_SM75=1) + safe Turing decode")
    else:
        arch_tier = f"CUDA (sm_{cc}, unclassified)"
        for k in ("WIZZA_QFUSE", "WIZZA_L2_PF", "WIZZA_GDN_TC", "WIZZA_GDN_TC_NP",
                  "WIZZA_PF_FUSED", "WIZZA_PF_FUSED_KQ", "WIZZA_KDOWN", "WIZZA_DF2_GEMM_TC"):
            env.pop(k, None)
        if legacy_flash:
            family = {5:"Maxwell", 6:"Pascal", 7:"Volta"}[cc//10]
            arch_tier = f"{family} (sm_{cc}, legacy)"
            for key in ("WIZZA_DF2_EARLY_LAUNCH", "WIZZA_SELECT_TWO_PASS", "WIZZA_VERIFY_ASYNC_LAUNCH"):
                env.pop(key, None)
            changes.append("Legacy CUDA runtime with conservative draft scheduling")
        else:
            warnings.append("No validated architecture profile. Native CUDA support is required.")

    # 3. VRAM & UMA Tier Allocation (DGX Spark UMA / 6-8GB / 10-14GB / 16-20GB / 24-28GB / 32GB+ / 64GB+)
    is_flashnext = (
        "flashnext" in str(cfg.get("exe") or "").lower()
        or "flashnext" in str(cfg.get("model_name") or "").lower()
        or "flash-next" in str(cfg.get("model_name") or "").lower()
    )
    is_spark_uma = primary.is_dgx_spark or (primary.is_uma and v_gib >= 48.0)
    is_pcie5_x16 = (primary.pcie_gen >= 5 and primary.pcie_width >= 16 and not primary.is_uma)
    env["WIZZA_PF_HC_REGION"] = "1"
    # Wizza v2.2 HyperCore lossless defaults (all NVIDIA CUDA series sm_75..sm_121):
    # Zero-VRAM indexed Q8_0 draft head + 1,024 dynamic context rows + pruned VRAM codebooks +
    # zero-D2H prefill-warmed expert cache + context-gated async early KV prefetch.
    env.setdefault("WIZZA_DF2_INDEXED_HEAD", "1")
    env.setdefault("WIZZA_DF2_CB_HOST", "1")
    env.setdefault("WIZZA_DF2_CB_PRUNED_VRAM", "1")
    env.setdefault("WIZZA_DF2_CTX_ROWS", "1024")
    env.setdefault("WIZZA_PREFILL_WARM_CACHE", "1")
    env.setdefault("WIZZA_KV_EARLY_PF", "1")
    env.pop("WIZZA_KV_SPILL_MIB", None)
    env.pop("WIZZA_PREFILL_STREAM_MIN", None)
    env.pop("WIZZA_BRANCH", None)

    if is_flashnext and is_spark_uma:
        # PLE is handled separately. Reserve unified memory for the host
        # before deciding whether to declare full expert residency.
        budget = max(0.0, min(v_gib - 12, primary.vram_free_gib
                               if primary.vram_free_mib > 0 else v_gib - 12))
        if hc_vram_need <= .1 or budget < hc_vram_need:
            is_spark_uma = False
            env["WIZZA_UMA_RESERVE_GIB"] = "12"
            v_gib = max(0.0, budget)
            warnings.append("Unified memory is below the full Flash Next estimate. Planning a smaller cache.")
    if v_gib < 10.5 and not is_spark_uma:
        # A large fixed resident KV allocation can exhaust an already busy card.
        _set_arg(args, "--kv-resident", None)
    if is_spark_uma:
        # NVIDIA DGX Spark GB10 (128 GB Unified LPDDR5X) or large-UMA Grace/Orin: 100% resident MoE + OS headroom
        vram_tier = "DGX-Spark-128GB-UMA" if primary.is_dgx_spark else f"{int(round(v_gib))}GB-Unified-UMA"
        kv_mode = "int8"
        max_ctx = 131072 if is_flashnext else 262144
        _set_arg(args, "--kv", kv_mode)
        _set_arg(args, "--kv-resident", "32768")
        _set_arg(args, "--max-context", str(max_ctx))
        _set_arg(args, "--vram-reserve-mib", "4096")
        _set_arg(args, "--prefill", "auto:32768")
        env["WIZZA_UMA_RESERVE_GIB"] = "12"
        env["WIZZA_PREFILL_LEND_PCT"] = "85"
        env.pop("WIZZA_PREFILL_RING", None)
        # 100% of experts (both Qwen4 10,240 and Flash-Next 24,576) fit in 128 GB UMA -> zero routing bias or miss pruning!
        for k in ("WIZZA_ROUTE_PRIOR", "WIZZA_ROUTE_PRIOR_MIN_RANK", "WIZZA_TOPP_ENERGY", "WIZZA_TOPP_MIN_K", "WIZZA_TOPP_COALESCE"):
            env.pop(k, None)
        _set_arg(args, "--pcie-frac", "0")
        env["WIZZA_VERIFY_DEVICE_HITS"] = "1"
        changes.append(
            f"UMA ({v_gib:.0f} GiB unified): estimated full expert residency, 32K KV resident, 12 GiB OS reserve"
        )
    elif v_gib < 10.5:
        # 6-8 GB GPU (RTX 2060/2070/2080 8GB, 3060 Ti, 3070, 4060, 4060 Ti 8GB, 5060 8GB)
        vram_tier = "6-8GB-Compact"
        # Under temporary pressure preserve the normal precision of larger cards.
        kv_mode = "int8" if primary.vram_total_gib >= 10.5 else "q4_0"
        max_ctx = 65536 if v_gib < 7.5 else 131072
        reserve_mib = 640 if v_gib < 7.5 else 768
        _set_arg(args, "--kv", kv_mode)
        _set_arg(args, "--max-context", str(max_ctx))
        _set_arg(args, "--vram-reserve-mib", str(reserve_mib))
        _set_arg(args, "--prefill", "auto:8192")
        env["WIZZA_PREFILL_RING"] = "64"
        env["WIZZA_PREFILL_LEND_PCT"] = "90"
        # Free ~562 MiB by using DFlash2 Q4 solo so GPU MoE expert cache stays healthy
        _set_arg(args, "--mtp", None)
        _set_arg(args, "--mtp-q4", None)
        _set_arg(args, "--draft", "dflash2")
        _set_arg(args, "--draft-fallback", "none")
        _set_arg(args, "--draft-mtp-spec", None)
        _set_arg(args, "--draft-mtp-min-p", None)
        _set_arg(args, "--pcie-frac", None)
        env.pop("WIZZA_DRAFT_AUTO_LANG", None)
        env.pop("WIZZA_VERIFY_DEVICE_HITS", None)
        changes.append(
            f"VRAM {v_gib:.1f} GiB -> Compact tier: KV {kv_mode} ({max_ctx//1024}K), prefill auto:8192"
        )
    elif v_gib < 14.5:
        # 10-14 GB GPU (RTX 2080 Ti 11GB, 3060 12GB, 3080 10/12GB, 4070, 4070 SUPER, 4070 Ti, 5070 12GB)
        vram_tier = "12GB-SweetSpot"
        kv_mode = "int8"
        if is_flashnext:
            max_ctx = 131072
            _set_arg(args, "--kv", kv_mode)
            _set_arg(args, "--max-context", str(max_ctx))
            _set_arg(args, "--vram-reserve-mib", "704")
            _set_arg(args, "--prefill", "auto:16384")
            env["WIZZA_PREFILL_LEND_PCT"] = "90"
            env.pop("WIZZA_PREFILL_RING", None)
            # Default PCIe sharing. A measured or topology-specific schedule can override it.
            _set_arg(args, "--pcie-frac", None)
            env.pop("WIZZA_VERIFY_DEVICE_HITS", None)
        else:
            max_ctx = 262144
            _set_arg(args, "--kv", kv_mode)
            _set_arg(args, "--max-context", str(max_ctx))
            reserve_q4 = "768" if preset in ("focus", "lossless") else ("896" if preset == "turbo" else "960")
            _set_arg(args, "--vram-reserve-mib", reserve_q4)
            _set_arg(args, "--prefill", "auto:24576")
            env["WIZZA_PREFILL_LEND_PCT"] = "95"
            if preset == "lossless":
                env.pop("WIZZA_SPEC_COST", None)
            env.pop("WIZZA_PREFILL_RING", None)  # dynamic 512-slot PCIe streaming ring
            if preset == "focus":
                # Focus v2.2: exact unbiased router + zero-VRAM Indexed Q8_0 DFlash2 + WDDM-safe 768 MiB reserve
                env["WIZZA_ROUTE_PRIOR"] = "0"
                env["WIZZA_TOPP_ENERGY"] = "0"
                env["WIZZA_TOPP_COALESCE"] = "0"
                env["WIZZA_DRAFT_AUTO_LANG"] = "0"
                env["WIZZA_DRAFT_KEEP"] = "0"
                _set_arg(args, "--mtp", None)
                _set_arg(args, "--mtp-q4", None)
                _set_arg(args, "--draft-mtp-spec", None)
                _set_arg(args, "--draft-mtp-min-p", None)
                _set_arg(args, "--draft", "dflash2")
                _set_arg(args, "--draft-fallback", "none")
                _set_arg(args, "--spec", "8")
                _set_arg(args, "--draft-cap", "8")
                _set_arg(args, "--draft-conf", "0.32")
            if preset != "lossless":
                if is_pcie5_x16 and hw.logical_cores <= 16:
                    # PCIe 5.0 x16 (~52 GB/s) outpaces mid-range CPUs: let dynamic PCIe/CPU splitter run
                    _set_arg(args, "--pcie-frac", None)
                    env.pop("WIZZA_VERIFY_DEVICE_HITS", None)
                    changes.append("PCIe 5.0 x16 detected: dynamic PCIe+CPU miss streaming enabled (~52 GB/s link)")
                else:
                    _set_arg(args, "--pcie-frac", "0")
                    env["WIZZA_VERIFY_DEVICE_HITS"] = "1"
    elif v_gib < 21.5:
        # 16-20 GB GPU (RTX 4060 Ti 16GB, 4070 Ti SUPER, 4080/S, 5060 Ti 16GB, 5070 Ti, 5080, A4000)
        vram_tier = "16GB-High"
        kv_mode = "int8"
        max_ctx = 131072 if is_flashnext else 262144
        _set_arg(args, "--kv", kv_mode)
        _set_arg(args, "--max-context", str(max_ctx))
        _set_arg(args, "--vram-reserve-mib", "768" if (is_flashnext or preset == "focus") else "1024")
        _set_arg(args, "--prefill", "auto:24576")
        env["WIZZA_PREFILL_LEND_PCT"] = "92"
        env.pop("WIZZA_PREFILL_RING", None)  # dynamic 512-slot PCIe streaming ring
        if is_flashnext:
            _set_arg(args, "--pcie-frac", None)
            env.pop("WIZZA_VERIFY_DEVICE_HITS", None)
            if preset not in ("lossless", "focus"):
                env["WIZZA_ROUTE_PRIOR"] = "1.8"
                env["WIZZA_ROUTE_PRIOR_MIN_RANK"] = "3"
                env["WIZZA_TOPP_ENERGY"] = "0.88"
                env["WIZZA_TOPP_MIN_K"] = "4"
        elif preset == "focus":
            env["WIZZA_ROUTE_PRIOR"] = "0"
            env["WIZZA_TOPP_ENERGY"] = "0"
            env["WIZZA_TOPP_COALESCE"] = "0"
            _set_arg(args, "--pcie-frac", "0")
            env["WIZZA_VERIFY_DEVICE_HITS"] = "1"
        elif preset != "lossless":
            if is_pcie5_x16 and hw.logical_cores <= 16:
                _set_arg(args, "--pcie-frac", None)
                env.pop("WIZZA_VERIFY_DEVICE_HITS", None)
            else:
                _set_arg(args, "--pcie-frac", "0")
                env["WIZZA_VERIFY_DEVICE_HITS"] = "1"
            # 16GB holds ~4,500-5,000+ experts (96-98% hit) -> lighter routing bias & tighter Top-p energy for higher quality
            env["WIZZA_ROUTE_PRIOR"] = "1.2" if preset == "turbo" else "0.9"
            env["WIZZA_ROUTE_PRIOR_MIN_RANK"] = "4"
            env["WIZZA_TOPP_ENERGY"] = "0.92"
            env["WIZZA_TOPP_MIN_K"] = "5"
        changes.append(
            f"VRAM {v_gib:.1f} GiB -> 16GB High tier: auto:24576, expanded GPU MoE cache (~96-98% hit)"
            + (", exact unbiased router" if preset in ("focus", "lossless") else ", gentle bias")
        )
    elif v_gib < 29.0:
        # 24-28 GB GPU (RTX 3090/3090 Ti, RTX 4090, RTX A5000, L4)
        vram_tier = "24GB-Enthusiast"
        kv_mode = "int8"
        max_ctx = 131072 if is_flashnext else 262144
        _set_arg(args, "--kv", kv_mode)
        _set_arg(args, "--kv-resident", "24576")
        _set_arg(args, "--max-context", str(max_ctx))
        _set_arg(args, "--vram-reserve-mib", "1024" if (is_flashnext or preset == "focus") else "1280")
        _set_arg(args, "--prefill", "auto:32768")
        env["WIZZA_PREFILL_LEND_PCT"] = "90"
        env.pop("WIZZA_PREFILL_RING", None)  # full 512-slot PCIe ring
        total_hc_vram = v_gib + sum(_tier_memory(g) for g in hw.gpus if g.index in peers)
        hc_fits_full = (total_hc_vram >= hc_vram_need) if hc_vram_need > 0.1 else (bool(peers) and total_hc_vram >= 44.0)
        if hc_fits_full:
            # Multi-GPU peer cache (e.g. 2x 4090 = 48 GiB) fits 100% of experts -> exact unbiased router!
            for k in ("WIZZA_ROUTE_PRIOR", "WIZZA_ROUTE_PRIOR_MIN_RANK", "WIZZA_TOPP_ENERGY", "WIZZA_TOPP_MIN_K", "WIZZA_TOPP_COALESCE"):
                env.pop(k, None)
            _set_arg(args, "--pcie-frac", "0")
            env["WIZZA_VERIFY_DEVICE_HITS"] = "1"
            vram_tier = "Multi-GPU-FullResident" if peers else "24GB-FullResident"
            changes.append(
                f"VRAM {total_hc_vram:.1f} GiB >= {hc_vram_need:.1f} GiB model need -> 100% Full-Resident exact unbiased router"
            )
        elif is_flashnext or (hc_vram_need > v_gib + 6.0):
            _set_arg(args, "--pcie-frac", None)
            env.pop("WIZZA_VERIFY_DEVICE_HITS", None)
            if preset not in ("lossless", "focus"):
                env["WIZZA_ROUTE_PRIOR"] = "1.4"
                env["WIZZA_ROUTE_PRIOR_MIN_RANK"] = "4"
                env["WIZZA_TOPP_ENERGY"] = "0.90"
                env["WIZZA_TOPP_MIN_K"] = "4"
            changes.append(f"VRAM {v_gib:.1f} GiB -> 24GB Enthusiast tier: prefill auto:32768, 24K KV resident, tail-miss routing")
        else:
            _set_arg(args, "--pcie-frac", "0")
            env["WIZZA_VERIFY_DEVICE_HITS"] = "1"
            if preset == "focus":
                env["WIZZA_ROUTE_PRIOR"] = "0"
                env["WIZZA_TOPP_ENERGY"] = "0"
                env["WIZZA_TOPP_COALESCE"] = "0"
            elif preset != "lossless":
                # >85-95% of Qwen4 experts sit in VRAM -> ultra-mild bias for near-lossless quality at max speed
                env["WIZZA_ROUTE_PRIOR"] = "0.8" if preset == "turbo" else "0.5"
                env["WIZZA_ROUTE_PRIOR_MIN_RANK"] = "5"
                env["WIZZA_TOPP_ENERGY"] = "0.95"
                env["WIZZA_TOPP_MIN_K"] = "6"
            changes.append(
                f"VRAM {v_gib:.1f} GiB -> 24GB Enthusiast tier: prefill auto:32768, 24K KV resident"
                + (", exact unbiased router" if preset in ("focus", "lossless") else ", ultra-mild bias")
            )
    else:
        # 32 GB+ GPU (RTX 5090 32GB, RTX 6000 Ada 48GB, A100 40/80GB, H100/H200 80/141GB, B100/B200 180GB, RTX PRO 6000 96GB)
        total_hc_vram = v_gib + sum(_tier_memory(g) for g in hw.gpus if g.index in peers)
        is_datacenter_vram = (total_hc_vram >= 60.0)
        hc_fits_full = (
            (total_hc_vram >= hc_vram_need)
            if hc_vram_need > 0.1
            else ((not is_flashnext) or is_datacenter_vram)
        )
        vram_tier = (
            "64GB+-Datacenter-FullResident"
            if (is_datacenter_vram and hc_fits_full)
            else ("32GB+-FullResident" if hc_fits_full else "32-48GB-TailCache")
        )
        kv_mode = "int8"
        max_ctx = 131072 if is_flashnext else 262144
        _set_arg(args, "--kv", kv_mode)
        _set_arg(args, "--kv-resident", "65536" if is_datacenter_vram else "32768")
        _set_arg(args, "--max-context", str(max_ctx))
        _set_arg(args, "--vram-reserve-mib", "2048" if is_datacenter_vram else "1536")
        _set_arg(args, "--prefill", "auto:32768")
        env["WIZZA_PREFILL_LEND_PCT"] = "90"
        env.pop("WIZZA_PREFILL_RING", None)  # full 512-slot ring
        if not hc_fits_full:
            # Heavy quant (e.g. Q8_0) or 48L Flash-Next exceeds single 32-48 GB card -> keep mild tail bias & auto PCIe
            _set_arg(args, "--pcie-frac", None)
            env["WIZZA_VERIFY_DEVICE_HITS"] = "1"
            if preset not in ("lossless", "focus"):
                env["WIZZA_ROUTE_PRIOR"] = "1.0"
                env["WIZZA_ROUTE_PRIOR_MIN_RANK"] = "5"
                env["WIZZA_TOPP_ENERGY"] = "0.93"
                env["WIZZA_TOPP_MIN_K"] = "5"
            need_s = f"{hc_vram_need:.1f} GiB" if hc_vram_need > 0.1 else "model"
            changes.append(
                f"VRAM {total_hc_vram:.1f} GiB < {need_s} need -> Tail-Cache tier: prefill auto:32768, 32K KV resident"
                + (", exact unbiased router" if preset in ("focus", "lossless") else ", mild tail bias")
            )
        else:
            # 100% of MoE experts fit in VRAM -> zero need for routing prior bias or Top-p miss pruning!
            for k in ("WIZZA_ROUTE_PRIOR", "WIZZA_ROUTE_PRIOR_MIN_RANK", "WIZZA_TOPP_ENERGY", "WIZZA_TOPP_MIN_K", "WIZZA_TOPP_COALESCE"):
                env.pop(k, None)
            _set_arg(args, "--pcie-frac", "0")
            env["WIZZA_VERIFY_DEVICE_HITS"] = "1"
            changes.append(
                f"VRAM {total_hc_vram:.1f} GiB -> Full-Resident tier: 100% experts in VRAM, prefill auto:32768, unbiased exact router"
            )

    # 4. System RAM Tier Allocation (DGX Spark UMA / 16GB / 32GB / 64GB / 96GB+) — size-aware for heavy quants
    r_gib = hw.ram_total_gib
    if not primary.is_uma and 0 <= hw.ram_avail_gib < r_gib * 0.5:
        r_gib = min(r_gib, hw.ram_avail_gib + 4.0)
        warnings.append(f"Host memory pressure: {hw.ram_avail_gib:.1f} GiB available. Reducing host cache budget.")
    need_direct_ple = is_flashnext or (hc_ram_need > 0.1 and hc_ram_need > r_gib * 0.85)
    if is_spark_uma:
        ram_tier = f"{int(round(r_gib))}GB-Unified-LPDDR5X"
        ple_io = "mmap"  # Never double-copy into RAM on unified memory
        conv_mib = 12288
        min_free_mib = 12288
        _set_arg(args, "--ple-io", ple_io)
        _set_arg(args, "--ram-keep-gib", None)
        _set_arg(args, "--resident-experts", None)
        _set_arg(args, "--conversation-cache-mib", str(conv_mib))
        _set_arg(args, "--conversation-cache-min-free-mib", str(min_free_mib))
    elif r_gib < 21.0:
        ram_tier = "16GB-LowRAM"
        ple_io = "direct"
        conv_mib = 0
        min_free_mib = 2048
        _set_arg(args, "--ple-io", ple_io)
        # One resident CPU arena backs GPU cache misses. Its default 4 GiB
        # headroom is expensive when the bank is larger than physical RAM.
        # Keep the conservative reserve under memory pressure or with overrides.
        keep = 4.0
        if (not is_flashnext and not peers and "--draft-model" in original_args
                and "--expert-profile" in args and "--native" in args
                and primary.cc >= 75 and primary.vram_total_gib < 10.5
                and 14 <= hw.ram_total_gib < 21
                and hw.ram_total_gib * .60 <= hw.ram_avail_gib <= hw.ram_total_gib
                and not any(key in os.environ or key in env for key in
                            ("WIZZA_RESIDENT_HEADROOM_GIB", "WIZZA_RAM_KEEP_GIB"))
                and not set(original_args).intersection(("--ram-keep-gib", "--resident-budget-gib", "--ram-experts-gb"))):
            # Leave at least 2.75 GiB after placement. The worker measures
            # available memory again after trunk/KV allocation, before pinning.
            keep = round(max(2.75, min(4., (hw.ram_total_gib - hw.ram_avail_gib) * .625)), 2)
            env["WIZZA_RESIDENT_HEADROOM_GIB"] = str(keep)
            changes.append(f"Exact Qwen4 expert cache: reserve {keep:g} GiB of available RAM")
            if sys.platform.startswith("linux") and "WIZZA_IO_PF_SCHED" not in os.environ:
                # Limit only speculative disk reads, never routed experts. Native
                # scheduling adapts the budget to measured bandwidth and useful hits.
                env.setdefault("WIZZA_IO_PF_SCHED", "1")
        if "--ram-keep-gib" not in original_args:
            _set_arg(args, "--ram-keep-gib", f"{keep:g}")
        _set_arg(args, "--resident-experts", "")
        _set_arg(args, "--conversation-cache-mib", str(conv_mib))
        _set_arg(args, "--conversation-cache-min-free-mib", str(min_free_mib))
        warnings.append(
            f"Low system RAM ({r_gib:.1f} GiB): using resident experts + direct PLE I/O. Cold experts may require disk reads."
        )
        changes.append("RAM <=20 GiB -> Low-RAM resident mode + direct PLE I/O + conv-cache off")
    elif r_gib < 39.0:
        ram_tier = "32GB-Balanced"
        ple_io = "direct" if need_direct_ple else "mmap"
        conv_mib = 1024 if need_direct_ple else 2048
        min_free_mib = 4096
        _set_arg(args, "--ple-io", ple_io)
        _set_arg(args, "--ram-keep-gib", "6")
        _set_arg(args, "--resident-experts", None)
        _set_arg(args, "--conversation-cache-mib", str(conv_mib))
        _set_arg(args, "--conversation-cache-min-free-mib", str(min_free_mib))
        changes.append(f"RAM {r_gib:.1f} GiB -> 32GB Balanced: --ple-io {ple_io}, conv-cache {conv_mib} MiB")
    elif r_gib < 84.0:
        ram_tier = "64GB-Performance"
        ple_io = "direct" if need_direct_ple else "mmap"
        conv_mib = 2048 if need_direct_ple else 6144
        min_free_mib = 6144 if need_direct_ple else 8192
        _set_arg(args, "--ple-io", ple_io)
        _set_arg(args, "--ram-keep-gib", None)
        _set_arg(args, "--resident-experts", None)
        _set_arg(args, "--conversation-cache-mib", str(conv_mib))
        _set_arg(args, "--conversation-cache-min-free-mib", str(min_free_mib))
    else:
        ram_tier = "96GB+-Workstation"
        ple_io = "mmap" if need_direct_ple else "ram"
        conv_mib = 12288
        min_free_mib = 12288
        _set_arg(args, "--ple-io", ple_io)
        _set_arg(args, "--ram-keep-gib", None)
        _set_arg(args, "--resident-experts", None)
        _set_arg(args, "--conversation-cache-mib", str(conv_mib))
        _set_arg(args, "--conversation-cache-min-free-mib", str(min_free_mib))
        changes.append(f"RAM {r_gib:.1f} GiB -> Workstation tier: --ple-io {ple_io}, conv-cache 12 GiB")

    # 5. CPU Topology Affinity & Focus Worker Pinning (eliminates OS scheduling jitter on CPU MoE misses)
    if hw.is_hybrid_intel:
        _set_arg(args, "--pool-affinity", _get_arg(original_args, "--pool-affinity", "auto"))
        changes.append(f"Hybrid Intel CPU ({hw.cpu_brand}) -> --pool-affinity auto (P-cores prioritized)")
    phys_c = hw.physical_cores or (hw.logical_cores // 2 if hw.logical_cores >= 8 else hw.logical_cores)
    phys_c = max(1, min(phys_c, hw.logical_cores) - 1)  # reserve one host core
    pool_w = min(12 if is_spark_uma else 8, phys_c)
    if preset in ("focus", "lossless") or _get_arg(args, "--pool-workers") is not None:
        _set_arg(args, "--host-core", "last")
        _set_arg(args, "--pool-workers", str(pool_w))

    # VRAM tiers may disable MTP, but cannot invent a DFlash2 pack on a bare install.
    no_df2 = not is_flashnext and "--draft-model" not in original_args
    if no_df2:
        for flag in ("--draft", "--draft-fallback", "--mtp", "--mtp-q4", "--spec", "--draft-cap", "--draft-conf"):
            _set_arg(args, flag, _get_arg(original_args, flag))
        env.pop("WIZZA_DRAFT_AUTO_LANG", None)
    if amd:
        _drop_cuda_tuning()
        # HIP allocates past the plan while it reads a long prompt: on an RX 9070 XT driving a desktop, 1536 MiB
        # left 257 MiB free at the peak and 2048 MiB leaves 769, at the same speed within run-to-run variation.
        if int(_get_arg(args, "--vram-reserve-mib") or 0) < 2048:
            _set_arg(args, "--vram-reserve-mib", "2048")
            changes.append("AMD: 2048 MiB of VRAM kept free")
    cfg["args"] = args
    cfg["env"] = env

    # The elastic KV allocator yields cache slots as the context grows.
    # On a lightly occupied 12 GiB desktop GPU the native allocator also
    # budgets the draft head and post-cache buffers separately. Keep the
    # standard desktop margin for busy or unknown devices and static KV.
    if (preset == "focus" and not is_flashnext and not peers and not no_df2
            and not primary.is_uma and 11.5 <= primary.vram_total_gib < 12.5 and primary.cc >= 89
            and primary.vram_free_mib >= primary.vram_total_mib * (.76 if primary.cc == 89 else .86)
            and "--kv-grow" in args and _get_arg(args, "--expert-cache") == "auto"
            and _get_arg(args, "--vram-reserve-mib") == "768"
            and "models/_shared/qwen4-35b-a3b/" in str(_get_arg(args, "--draft-model")).replace(chr(92), "/")):
        # The native allocator checks actual free VRAM after populating the
        # cache and shrinks it if needed. Preserve its 330 MiB auxiliary
        # budget plus at least 512 MiB. Step gently under desktop contention
        # on 12 GiB Ada instead of losing 256 MiB at a single cutoff.
        free_ratio = primary.vram_free_mib / primary.vram_total_mib
        steps = sum(free_ratio < threshold for threshold in (.78, .80, .82))
        margin = 512 + 64 * steps
        cfg["_elastic_margin"] = True
        _set_arg(args, "--vram-reserve-mib", str(margin))
        changes.append(f"Elastic KV: {margin} MiB desktop margin plus native draft and post-cache reserves "
                       f"({primary.vram_free_mib} MiB free before launch)")
    calibration = "not applicable"
    if ((preset == "focus" or is_flashnext) and not peers and primary.cc in ARCH_FAMILIES
            and primary.cc >= 75 and _get_arg(args, "--draft") == "dflash2"):
        if __package__:
            from .wizza_calibration import apply_calibration
        else:
            from wizza_calibration import apply_calibration
        calibration = (apply_calibration(cfg, hw, primary, wizza_root, changes, warnings, flash=is_flashnext)
                       if use_calibration else "bypassed")
    if (calibration == "hardware plan" and not is_flashnext and not peers and preset == "focus"
            and not hw.is_hybrid_intel and 6 <= hw.l3_cores < pool_w):
        # Avoid spanning a second CCD for a handful of cache misses. A measured plan takes precedence.
        _set_arg(args, "--pool-workers", str(hw.l3_cores))
        changes.append(f"MoE workers limited to one shared L3 domain ({hw.l3_cores} cores)")
    if (use_calibration and is_flashnext and cfg.get("_flash_assets")
            and calibration in ("hardware plan", "unavailable", "not applicable")
            and os.getenv("WIZZA_CALIBRATION") != "0" and (primary.cc in ARCH_FAMILIES or legacy_flash)):
        if __package__:
            from .wizza_calibration import schedule_flash
        else:
            from wizza_calibration import schedule_flash
        if schedule_flash(cfg, raw_cfg, hw, primary, budget_gib=v_gib, ram_gib=r_gib,
                          peers=peers, changes=changes):
            calibration = "hardware plan"
    if preset == "focus" and not is_flashnext and not peers and not no_df2:
        _rtx_plan(cfg, primary, wizza_root, changes, warnings, use_calibration)
    if use_calibration and not peers and (is_flashnext or (preset == "focus" and not no_df2)):
        _rtx_schedule(cfg, raw_cfg, hw, primary, calibration, changes, flash=is_flashnext, root=wizza_root)
    if no_df2:
        drafter_label = "Native MTP" if "--mtp" in args else "Native target only"
    elif preset == "focus":
        drafter_label = "DFlash2 Indexed Focus (Exact Router)"
    elif env.get("WIZZA_DRAFT_AUTO_LANG") == "1":
        drafter_label = "Hybrid MTP+DFlash2 Indexed"
    else:
        drafter_label = "DFlash2 Indexed"
    if is_flashnext and _get_arg(args, "--draft") == "dflash2":
        drafter_label = ("Flash Next DFlash2 Q4 · spec " + str(_get_arg(args, "--spec", "auto"))
                         + (" · lookup" if "--lookup-chain" in args else ""))
    if not is_flashnext:
        cfg["drafter_label"] = drafter_label
        cfg["drafting"] = ("dflash2" if not no_df2 else "mtp" if "--mtp" in args else "none")
    gdn_tc_label = (
        f"GDN-TC NP={env.get('WIZZA_GDN_TC_NP', '3')}"
        if env.get("WIZZA_GDN_TC") == "1"
        else ("GDN engine default" if amd else "GDN Bit-Exact")
    )
    prefill_chunk = _get_arg(args, "--prefill", "auto:16384") or "auto:16384"
    prefill_ring = env.get("WIZZA_PREFILL_RING", "auto")

    report = AutoTuneReport(
        enabled=True,
        preset_kind=preset,
        vram_tier=vram_tier,
        ram_tier=ram_tier,
        arch_tier=arch_tier,
        primary_gpu_index=primary.index,
        multi_gpu_indices=peers,
        gpu_transport="Remote Cache" if peers else ("manual" if placement.intersection(args) else "single"),
        pool_workers=int(_get_arg(args, "--pool-workers", "0") or 0) or None,
        calibration=calibration,
        adaptive_draft=env.get("WIZZA_DF2_ADAPTIVE") == "1",
        cuda_source=hw.cuda_source,
        kv_mode=kv_mode,
        max_context=max_ctx,
        prefill_chunk=prefill_chunk,
        prefill_ring=prefill_ring,
        drafter_label=drafter_label,
        gdn_tc_label=gdn_tc_label,
        ple_io=ple_io,
        conv_cache_mib=conv_mib,
        changes=changes,
        warnings=warnings,
        hardware=hw,
    )
    return cfg, report


def format_autotune_lines(rep: AutoTuneReport) -> list[str]:
    """Format clean Green-Lime-ready startup lines for the live CMD console."""
    lines: list[str] = []
    g = rep.hardware.device(rep.primary_gpu_index) or rep.hardware.primary_gpu
    if not rep.enabled or g is None:
        lines.append("[wizza] AUTOTUNE  Manual config mode (WIZZA_AUTOTUNE=0 or NVML offline)")
        for w in rep.warnings:
            lines.append(f"[wizza] WARN:     {w}")
        return lines

    gpu_extra = f" (+{len(rep.multi_gpu_indices)} peer GPU)" if rep.multi_gpu_indices else ""
    lines.append(
        f"[wizza] AUTOTUNE  Tier {rep.vram_tier} · {rep.arch_tier}  |  "
        f"{g.name} ({g.vram_total_gib:.1f} GiB, PCIe {g.pcie_gen}.0 x{g.pcie_width}){gpu_extra}"
    )
    lines.append(
        f"[wizza] AUTOTUNE  Host {rep.hardware.cpu_brand} ({rep.hardware.logical_cores}T)  |  "
        f"RAM {rep.hardware.ram_total_gib:.1f} GiB ({rep.hardware.ram_avail_gib:.1f} GiB free)  |  "
        f"{'HIP' if g.arch else 'CUDA'} {rep.cuda_source}"
    )
    lines.append(
        f"[wizza] AUTOTUNE  Plan [{rep.preset_kind.upper()}] {rep.drafter_label} · "
        f"KV {rep.kv_mode} ({rep.max_context // 1024}K) · Prefill {rep.prefill_chunk} (ring={rep.prefill_ring}) · "
        f"{rep.gdn_tc_label} · PLE {rep.ple_io} · ConvCache {rep.conv_cache_mib} MiB"
    )
    if rep.pool_workers:
        lines.append(f"[wizza] AUTOTUNE  Workers {rep.pool_workers} | Calibration {rep.calibration} | Adaptive draft {rep.adaptive_draft}")
    for ch in rep.changes:
        lines.append(f"[wizza] AUTOTUNE  + {ch}")
    for w in rep.warnings:
        lines.append(f"[wizza] WARN:     {w}")
    return lines


def _cli_main(argv: list[str] | None = None) -> int:
    import argparse
    import json

    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description="Wizza Engine v2.5.22 | Smart Auto-Hardware Tuner Diagnostic")
    ap.add_argument("--config", help="Path to a model recipe (default: local Qwen4)")
    ap.add_argument("--json", action="store_true", help="Print structured JSON report")
    ap.add_argument("--summary", action="store_true", help="Print compact 2-line hardware summary for CMD menu")
    ap.add_argument("--all-models", action="store_true", help="Show automatic plans for local model families")
    ap.add_argument("--all-presets", dest="all_models", action="store_true", help=argparse.SUPPRESS)
    ns = ap.parse_args(argv)

    if ns.all_models:
        from wizza_launcher import _print_all_presets_check
        _print_all_presets_check(False)
        return 0

    if ns.config:
        cfg_path = Path(ns.config)
        raw = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    else:
        from wizza_router import build_auto_config
        raw, cfg_path, _ = build_auto_config("qwen4", root, auto_pack=False)
    _tuned, rep = auto_tune_config(raw, root, cfg_path=cfg_path)
    if ns.json:
        print(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))
    elif ns.summary:
        g = rep.hardware.device(rep.primary_gpu_index) or rep.hardware.primary_gpu
        if g:
            extra = f" (+{len(rep.multi_gpu_indices)} GPU)" if rep.multi_gpu_indices else ""
            print(f"GPU    : {g.name} ({g.vram_total_gib:.1f} GiB · {g.arch or f'sm_{g.cc}'}){extra} | RAM {rep.hardware.ram_total_gib:.1f} GiB")
            print(f"AUTO   : Tier {rep.vram_tier} / {rep.ram_tier} · KV {rep.kv_mode} ({rep.max_context // 1024}K) · {'HIP' if g.arch else 'CUDA'} {rep.cuda_source}")
        else:
            print(f"GPU    : NVIDIA NVML not detected | RAM {rep.hardware.ram_total_gib:.1f} GiB")
            print(f"AUTO   : Fallback static config · CUDA {rep.cuda_source}")
    else:
        for ln in format_autotune_lines(rep):
            print(ln)
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
