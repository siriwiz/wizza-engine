"""AMD GPU discovery and telemetry on Linux from sysfs (KFD topology + amdgpu DRM)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

SYSFS = Path("/sys")

# Preset and AutoTune variables that tune CUDA kernels or their launch order. The engine picks its own
# AMD defaults (arch_defaults.cpp, gfx12_extra.hpp, native_dense.cpp) and an already-set variable wins over them.
CUDA_TUNING_KEYS = frozenset("WIZZA_" + name for name in (
    "SM70_PERF", "SM75_PERF", "SM80_PERF", "SM86_PERF", "SM89_PERF", "SM90_PERF", "SM100_PERF", "SM120_PERF",
    "SM121_PERF", "GDN_TC", "GDN_TC_NP", "PF_FUSED", "PF_FUSED_KQ", "PF_HC_REGION", "KDOWN", "SELECT_TWO_PASS",
    "QFUSE", "QIL", "LFUSE", "MEGAKERNEL", "FUSE_HITS", "FUSE_WAIT", "DEV_HITS_OVERLAP", "ROUTE_WIN",
    "VERIFY_ASYNC_LAUNCH", "L2_PF", "FUSED_PICK", "DF2_GEMM_TC", "DF2_HEAD_Q4", "DF2_EARLY_LAUNCH",
    "MTP_PRIORITY",
))

_PCIE_GEN = {"2.5": 1, "5.0": 2, "8.0": 3, "16.0": 4, "32.0": 5, "64.0": 6}


def arch_label(arch: str) -> str:
    return f"AMD ({arch})"


def visible_mask(env: dict[str, str], environ: Any) -> str | None:
    """The HIP device mask in physical HIP indices, or None. HIP_VISIBLE_DEVICES indexes within ROCR's list."""
    rocr, hip, cuda = (env.get(k, environ.get(k)) for k in
                       ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"))
    if hip is None:
        hip = cuda  # HIP reads the CUDA mask when its own is not set.
    if rocr is None or hip is None:
        return hip if rocr is None else rocr
    ids, first = rocr.split(","), hip.split(",")[0].strip()
    return ids[int(first)] if first.isdigit() and int(first) < len(ids) else ""


def visible(cards: list[Any], env: dict[str, str]) -> list[Any]:
    """The cards the mask leaves to the engine. Only the first masked device is used; an unknown one hides them all."""
    mask = visible_mask(env, os.environ)
    return list(cards) if mask is None else [g for g in cards if str(g.index) == mask.split(",")[0].strip()]


def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip()
    except (OSError, ValueError):
        return None


def _int(path: Path) -> int | None:
    value = _read(path)
    return int(value) if value and value.isdigit() else None


def _pcie_gen(path: Path) -> int | None:
    value = _read(path)  # "16.0 GT/s PCIe"
    return _PCIE_GEN.get(value.split()[0]) if value else None


def _pcie_link(device: Path, which: str) -> tuple[int | None, int | None]:
    """(generation, width) of the slowest hop up to the root port: the card's own switch hides the slot's link."""
    path = device.resolve()
    hops = [p for p in (path, *path.parents) if (p / f"{which}_link_speed").exists()]
    gens = [g for g in (_pcie_gen(p / f"{which}_link_speed") for p in hops) if g]
    widths = [w for w in (_int(p / f"{which}_link_width") for p in hops) if w]
    return min(gens, default=None), min(widths, default=None)


def _hwmon(device: Path, *names: str) -> int | None:
    for name in names:
        for path in device.glob(f"hwmon/hwmon*/{name}"):
            value = _int(path)
            if value is not None:
                return value
    return None


def _hip_devices(root: Path) -> list[tuple[str, Path | None, bool]]:
    """(gfx arch, DRM device dir, integrated) per KFD GPU node, so the list position is the HIP index."""
    nodes = root / "class/kfd/kfd/topology/nodes"
    devices: list[tuple[str, Path | None, bool]] = []
    for node in sorted((p for p in nodes.glob("*") if p.name.isdigit()), key=lambda p: int(p.name)):
        text = _read(node / "properties") or ""
        props = dict(line.split(None, 1) for line in text.splitlines() if " " in line)
        version = int(props.get("gfx_target_version", 0))
        if not int(props.get("simd_count", 0)) or not version:
            continue
        render = f"drm/renderD{props.get('drm_render_minor')}"
        device = next((d for d in (root / "class/drm").glob("card*/device") if (d / render).exists()), None)
        # amdgpu exposes the northbridge rail (in1, vddnb) on APUs only.
        integrated = device is not None and _hwmon(device, "in1_input") is not None
        devices.append((f"gfx{version // 10000}{version // 100 % 100:x}{version % 100:x}", device, integrated))
    return devices


def _name(arch: str, device: Path) -> str:
    ids = [(_read(device / key) or "").removeprefix("0x") for key in ("device", "revision")]
    return f"AMD Radeon {arch} [{':'.join(filter(None, ids))}]"


def probe_amd_gpus(root: Path | None = None) -> list[dict[str, Any]]:
    """Discrete AMD cards as GpuDeviceInfo fields. `index` is the HIP device index, integrated GPUs included."""
    gpus: list[dict[str, Any]] = []
    for index, (arch, device, integrated) in enumerate(_hip_devices(Path(root or SYSFS))):
        if device is None or integrated:
            continue
        total = _int(device / "mem_info_vram_total")
        if not total:
            continue
        used = _int(device / "mem_info_vram_used")
        gen, width = _pcie_link(device, "max")
        gpus.append(dict(
            index=index, name=_name(arch, device), cc_major=0, cc_minor=0, arch=arch,
            vram_total_mib=total // 1048576,
            vram_free_mib=-1 if used is None else (total - used) // 1048576,
            pcie_gen=gen or 4,
            pcie_width=width or 16,
        ))
    return gpus


class WizzaAmdTelemetry:
    """Same interface and telemetry keys as WizzaNvml; a value sysfs does not give is None."""

    def __init__(self, gpu_index: int = 0, root: Path | None = None) -> None:
        devices = _hip_devices(Path(root or SYSFS))
        arch, device, _ = devices[gpu_index] if 0 <= gpu_index < len(devices) else ("", None, False)
        self._device = device
        self._name = _name(arch, device) if device else "AMD GPU"
        self._arch = arch_label(arch)

    def ok(self) -> bool:
        return self._device is not None

    def name(self) -> str:
        return self._name

    def arch_label(self) -> str:
        return self._arch

    def read(self) -> dict[str, Any]:
        d = self._device
        if d is None:
            return {}
        used, total = _int(d / "mem_info_vram_used"), _int(d / "mem_info_vram_total")
        temp = _hwmon(d, "temp1_input")
        gen, width = _pcie_link(d, "current")
        power, limit = _hwmon(d, "power1_average", "power1_input"), _hwmon(d, "power1_cap")
        return {
            "mem_used": used,
            "mem_total": total,
            "mem_free": None if used is None or total is None else total - used,
            "util": _int(d / "gpu_busy_percent"),
            "temp": None if temp is None else temp // 1000,
            "power": None if power is None else power / 1e6,
            "power_limit": None if limit is None else limit / 1e6,
            "pcie_gen": gen,
            "pcie_gen_max": _pcie_link(d, "max")[0],
            "pcie_width": width,
            "pcie_tx_mb": None,
            "pcie_rx_mb": None,
        }
