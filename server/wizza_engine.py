"""
WIZZA ENGINE v2.5.22 | NATIVE PROCESS BRIDGE, NVML TELEMETRY & LOG PARSER
======================================================================
100% pure Wizza implementation using Python stdlib + ctypes (nvml.dll / kernel32.dll).
Zero dependency on external control packages.
"""
from __future__ import annotations

import collections
import ctypes
import json
import os
import queue
import re
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterator

if __package__:
    from .wizza_console import MuseBoot, dense_label, draft_label
    from .wizza_phases import CodeRows, PhaseMeter, draft_keys
else:
    from wizza_console import MuseBoot, dense_label, draft_label
    from wizza_phases import CodeRows, PhaseMeter, draft_keys


# ---------------------------------------------------------------------------
# Zero-dependency Windows System & NVIDIA NVML Telemetry
# ---------------------------------------------------------------------------
class WizzaWinSys:
    """Lightweight CPU and RAM telemetry via kernel32 or Linux procfs."""

    class _MEMSTAT(ctypes.Structure):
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

    class _FILETIME(ctypes.Structure):
        _fields_ = [("dwLowDateTime", ctypes.c_ulong), ("dwHighDateTime", ctypes.c_ulong)]

    def __init__(self) -> None:
        self._prev_idle = 0
        self._prev_total = 0
        self._last_cpu = 0.0
        self._lock = threading.Lock()

    def read(self) -> dict[str, Any]:
        out: dict[str, Any] = {"cpu_pct": self._last_cpu, "ram_used_gib": 0.0, "ram_total_gib": 0.0, "ram_pct": 0.0}
        if sys.platform.startswith("linux"):
            try:
                with open("/proc/meminfo", encoding="ascii") as fh:
                    info = {k: int(v.split()[0]) for k, v in (line.split(":", 1) for line in fh)
                            if k in ("MemTotal", "MemAvailable", "MemFree")}
                total = info["MemTotal"]
                used = total - (info["MemAvailable"] if "MemAvailable" in info else info["MemFree"])
                if total > 0 and 0 <= used <= total:
                    out.update(ram_total_gib=round(total / (1024**2), 2),
                               ram_used_gib=round(used / (1024**2), 2),
                               ram_pct=round(100 * used / total, 1))
            except (OSError, ValueError, IndexError, KeyError):
                pass
            try:
                with self._lock, open("/proc/stat", encoding="ascii") as fh:
                    fields = list(map(int, fh.readline().split()[1:9]))
                    # guest and guest_nice are already included in user and nice.
                    idle, total = fields[3] + fields[4], sum(fields)
                    delta = total - self._prev_total
                    if self._prev_total and delta > 0:
                        busy = 100 * (1 - (idle - self._prev_idle) / delta)
                        self._last_cpu = round(min(100, max(0, busy)), 1)
                    self._prev_idle, self._prev_total = idle, total
                    out["cpu_pct"] = self._last_cpu
            except (OSError, ValueError, IndexError):
                pass
            return out
        if sys.platform != "win32":
            return out
        try:
            k32 = ctypes.windll.kernel32
            ms = self._MEMSTAT()
            ms.dwLength = ctypes.sizeof(self._MEMSTAT)
            if k32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                tot = ms.ullTotalPhys / (1024**3)
                used = (ms.ullTotalPhys - ms.ullAvailPhys) / (1024**3)
                out["ram_total_gib"] = round(tot, 2)
                out["ram_used_gib"] = round(used, 2)
                out["ram_pct"] = round(100.0 * used / max(tot, 0.001), 1)
            idle, kern, user = self._FILETIME(), self._FILETIME(), self._FILETIME()
            if k32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kern), ctypes.byref(user)):
                ti = (idle.dwHighDateTime << 32) | idle.dwLowDateTime
                tt = ((kern.dwHighDateTime << 32) | kern.dwLowDateTime) + ((user.dwHighDateTime << 32) | user.dwLowDateTime)
                with self._lock:
                    if self._prev_total > 0:
                        di, dt = ti - self._prev_idle, tt - self._prev_total
                        if dt > 0:
                            self._last_cpu = round(max(0.0, min(100.0, 100.0 * (1.0 - di / dt))), 1)
                    self._prev_idle, self._prev_total = ti, tt
                    out["cpu_pct"] = self._last_cpu
        except Exception:
            pass
        return out


class WizzaNvml:
    """Read NVIDIA telemetry from the driver on Windows and Linux."""

    class _MemInfo(ctypes.Structure):
        _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]

    class _Util(ctypes.Structure):
        _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]

    def __init__(self, gpu_index: int = 0) -> None:
        self._lib: Any = None
        self._handle: Any = None
        self._name: str = "NVIDIA GPU"
        self._arch: str = "NVIDIA CUDA"
        self._ok = False
        try:
            candidates = ["libnvidia-ml.so.1"] if sys.platform.startswith("linux") else [
                r"C:\Windows\System32\nvml.dll",
                r"C:\Program Files\NVIDIA Corporation\NVSMI\nvml.dll",
                "nvml.dll",
            ]
            for path in candidates:
                if path in ("nvml.dll", "libnvidia-ml.so.1") or os.path.isfile(path):
                    try:
                        self._lib = ctypes.CDLL(path)
                        break
                    except OSError:
                        continue
            if self._lib is None:
                return
            if self._lib.nvmlInit_v2() != 0:
                return
            h = ctypes.c_void_p()
            if self._lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(gpu_index), ctypes.byref(h)) != 0:
                return
            self._handle = h
            buf = ctypes.create_string_buffer(128)
            if self._lib.nvmlDeviceGetName(self._handle, buf, ctypes.c_uint(128)) == 0:
                self._name = buf.value.decode("utf-8", errors="replace")
            try:
                maj = ctypes.c_int()
                mn = ctypes.c_int()
                if self._lib.nvmlDeviceGetCudaComputeCapability(self._handle, ctypes.byref(maj), ctypes.byref(mn)) == 0:
                    cc = maj.value * 10 + mn.value
                    fam = {
                        75: "Turing",
                        80: "Ampere",
                        86: "Ampere",
                        87: "Ampere Orin",
                        89: "Ada Lovelace",
                        90: "Hopper",
                        100: "Blackwell Datacenter",
                        103: "Blackwell Ultra",
                        120: "Blackwell",
                        121: "Blackwell GB10 (DGX Spark)",
                    }.get(cc, "NVIDIA CUDA")
                    self._arch = f"{fam} (sm_{cc})"
            except Exception:
                pass
            self._ok = True
        except Exception:
            self._ok = False

    def ok(self) -> bool:
        return self._ok

    def name(self) -> str:
        return self._name

    def arch_label(self) -> str:
        return self._arch

    def read(self) -> dict[str, Any]:
        if not self._ok or not self._lib or not self._handle:
            return {}
        out: dict[str, Any] = {}
        try:
            mem = self._MemInfo()
            if self._lib.nvmlDeviceGetMemoryInfo(self._handle, ctypes.byref(mem)) == 0:
                out["mem_used"] = int(mem.used)
                out["mem_total"] = int(mem.total)
                out["mem_free"] = int(mem.free)
            util = self._Util()
            if self._lib.nvmlDeviceGetUtilizationRates(self._handle, ctypes.byref(util)) == 0:
                out["util"] = int(util.gpu)
            temp = ctypes.c_uint()
            if self._lib.nvmlDeviceGetTemperature(self._handle, ctypes.c_uint(0), ctypes.byref(temp)) == 0:
                out["temp"] = int(temp.value)
            pwr = ctypes.c_uint()
            if self._lib.nvmlDeviceGetPowerUsage(self._handle, ctypes.byref(pwr)) == 0:
                out["power"] = pwr.value / 1000.0
            plim = ctypes.c_uint()
            if self._lib.nvmlDeviceGetPowerManagementLimit(self._handle, ctypes.byref(plim)) == 0:
                out["power_limit"] = plim.value / 1000.0
            gen = ctypes.c_uint()
            if self._lib.nvmlDeviceGetCurrPcieLinkGeneration(self._handle, ctypes.byref(gen)) == 0:
                out["pcie_gen"] = int(gen.value)
            max_gen = ctypes.c_uint()
            if self._lib.nvmlDeviceGetMaxPcieLinkGeneration(self._handle, ctypes.byref(max_gen)) == 0:
                out["pcie_gen_max"] = int(max_gen.value)
            width = ctypes.c_uint()
            if self._lib.nvmlDeviceGetCurrPcieLinkWidth(self._handle, ctypes.byref(width)) == 0:
                out["pcie_width"] = int(width.value)
            tx = ctypes.c_uint()
            rx = ctypes.c_uint()
            if self._lib.nvmlDeviceGetPcieThroughput(self._handle, ctypes.c_uint(0), ctypes.byref(tx)) == 0:
                out["pcie_tx_mb"] = tx.value / 1024.0
            if self._lib.nvmlDeviceGetPcieThroughput(self._handle, ctypes.c_uint(1), ctypes.byref(rx)) == 0:
                out["pcie_rx_mb"] = rx.value / 1024.0
        except Exception:
            pass
        return out


# ---------------------------------------------------------------------------
# Incremental Engine Log Telemetry Parser
# ---------------------------------------------------------------------------
class WizzaLogParser:
    """Incrementally parses wizza-engine.exe stderr log for Studio X-Ray telemetry."""

    RE_SERVE = re.compile(
        r"wizza serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read in ([\d.]+) ms \(([\d.]+) tok/s\), "
        r"(\d+) generated in ([\d.]+) ms \(([\d.]+) tok/s\), drafts accepted (\d+) of (\d+)"
    )
    RE_HIT = re.compile(
        r"decode expert cache hit rate: ([\d.]+)% \((\d+) hits / (\d+) lookups\)"
        r"(?:; (\d+) more read by the GPU over PCIe.*? \(([\d.]+)% of all (\d+) routed\))?"
    )
    RE_SUFFIX = re.compile(r"suffix drafts: (\d+) windows, (\d+) of (\d+) drafts accepted")
    RE_ARENA = re.compile(r"^wizza generate: loaded ([\d.]+) GiB at ")
    RE_PROFILE = re.compile(r"(\d+) ranked pairs, built for \d+ slots")
    RE_CACHE = re.compile(r"expert cache (\d+) slots, ([\d.]+) GiB of VRAM")
    RE_KV_INIT = re.compile(r"elastic K/V: (\d+) of (\d+) cells in VRAM \(([\d.]+) of ([\d.]+) GiB\)")
    RE_KV_GROW = re.compile(r"K/V grown to (\d+) cells \(([\d.]+) GiB\).*?\((\d+) of (\d+) slots hold experts\)")
    RE_KV_TRIM = re.compile(r"K/V trimmed to (\d+) cells(?:; (\d+) slots back to the expert cache)?")
    RE_PCIE = re.compile(r"PCIe probe: ([\d.]+) GB/s host->device")
    RE_MTP = re.compile(r"wizza mtp: draft layer loaded \(([^)]+)\), (\d+) MiB of VRAM")
    RE_MTP_Q4 = re.compile(r"draft head over (\d+) tokens as Q4_0 \(([\d.]+) MiB read per step, was ([\d.]+)\)")
    RE_PROMPT_KERN = re.compile(r"wizza: prompt kernels: (.+)")
    RE_PARK = re.compile(r"conversation cache: parked (\d+) tokens in ([\d.]+) ms; parked=(\d+) bytes=(\d+)")
    RE_RESTORE = re.compile(r"conversation cache: restored (\d+) tokens.*? in ([\d.]+) ms")
    RE_WARM = re.compile(r"window warm-up: ms per width ([^,]+), total (\d+) ms")
    RE_VRAM_FREE = re.compile(r"(\d+) MiB of VRAM free with everything loaded")
    # A complete VirtualAlloc large-page arena does not include a percentage.
    RE_FULL_LP = re.compile(r"expert arena: .*?\blarge pages \(2097152 B\)")
    RE_LP = re.compile(r"chunked large pages \((\d+) of (\d+) MiB, ([\d.]+)% on 2097152 B pages\)")
    RE_GRAPH_CAP = re.compile(r"captured the (\d+)-token window.*? in ([\d.]+) ms")

    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path
        self._offset = 0
        self._lock = threading.Lock()
        self.live_mirror = False
        self._recent_logs: collections.deque[str] = collections.deque(maxlen=64)
        self._decode_samples: collections.deque[float] = collections.deque(maxlen=40)
        self._prefill_samples: collections.deque[float] = collections.deque(maxlen=40)
        self.state: dict[str, Any] = self._fresh_state()

    @staticmethod
    def _fresh_state() -> dict[str, Any]:
        return {
            "expert_slots_total": 10240,
            "expert_slots_active": 0,
            "expert_cache_gib": 0.0,
            "expert_hit_rate_pct": 0.0,
            "expert_pcie_share_pct": 0.0,
            "expert_cpu_share_pct": 0.0,
            "kv_cells_active": 16384,
            "kv_cells_max": 262144,
            "kv_gib": 0.21,
            "kv_max_gib": 2.84,
            "pcie_bw_gbs": 26.9,
            "mtp_format": "",
            "mtp_vram_mib": 0,
            "mtp_draft_vocab": 0,
            "mtp_head_mib": 0.0,
            "prompt_kernels_line": "40/40 fused CUDA Q4_K + Q5_K kernels",
            "large_pages_pct": 0.0,
            "vram_free_loaded_mib": 0,
            "warmup_ms": 0,
            "warmup_widths": "",
            "requests_total": 0,
            "last_prompt_tokens": 0,
            "last_reused_tokens": 0,
            "last_prefill_tok_s": 0.0,
            "last_decode_tok_s": 0.0,
            "last_decode_tokens": 0,
            "last_draft_accepted": 0,
            "last_draft_offered": 0,
            "last_draft_accept_pct": 0.0,
            "suffix_windows": 0,
            "suffix_accepted": 0,
            "suffix_offered": 0,
            "conv_parked_count": 0,
            "conv_parked_mib": 0.0,
            "conv_last_restore_ms": 0.0,
            "median_decode_tok_s": 0.0,
            "peak_decode_tok_s": 0.0,
            "peak_prefill_tok_s": 0.0,
            "recent_requests": [],
            "recent_logs": [],
        }

    def poll(self, *, compact: bool = False) -> dict[str, Any]:
        with self._lock:
            if self.log_path.is_file():
                try:
                    sz = self.log_path.stat().st_size
                    if sz < self._offset:
                        self._offset = 0
                    if sz > self._offset:
                        with self.log_path.open("rb") as fh:
                            fh.seek(self._offset)
                            chunk = fh.read()
                            self._offset = fh.tell()
                        for raw in chunk.decode("utf-8", errors="replace").splitlines():
                            self._ingest(raw)
                except OSError:
                    pass
            snap = dict(self.state)
            if not compact:
                snap["recent_logs"] = list(self._recent_logs)
                snap["recent_requests"] = list(self.state["recent_requests"][-12:])
            else:
                snap["recent_logs"] = []
                snap["recent_requests"] = list(self.state["recent_requests"][-6:])
            return snap

    @staticmethod
    def _clean_log_line(line: str) -> str:
        return re.sub(
            r"^wizza(?: ([\w -]+))?: ",
            lambda m: "Wizza · " + (m.group(1) or "Native").capitalize() + "  ",
            line,
        )

    def _ingest(self, line: str) -> None:
        s = self.state
        stripped = line.strip()
        if not stripped:
            return
        if "[wizza] " in line and "engine started:" in line:
            self._recent_logs.clear()
            self._decode_samples.clear()
            self._prefill_samples.clear()
            self.state = self._fresh_state()
            s = self.state
            self._recent_logs.append("Wizza HyperCore native engine booted")
            return

        if any(k in stripped for k in ("wizza ", "wizza:", "wizza-", "decode expert cache", "expert cache ", "elastic K/V", "DFlash2", "large pages")):
            self._recent_logs.append(self._clean_log_line(stripped))

        m = self.RE_SERVE.search(stripped)
        if m:
            prompt_tot, reused, read_n = int(m.group(1)), int(m.group(2)), int(m.group(3))
            pf_ms, pf_tps = float(m.group(4)), float(m.group(5))
            gen_n, dec_ms, dec_tps = int(m.group(6)), float(m.group(7)), float(m.group(8))
            acc, off = int(m.group(9)), int(m.group(10))
            s["requests_total"] += 1
            s["last_prompt_tokens"] = prompt_tot
            s["last_reused_tokens"] = reused
            s["last_prefill_tok_s"] = round(pf_tps, 1)
            s["last_decode_tok_s"] = round(dec_tps, 1)
            s["last_decode_tokens"] = gen_n
            s["last_draft_accepted"] = acc
            s["last_draft_offered"] = off
            s["last_draft_accept_pct"] = round(100.0 * acc / off, 1) if off > 0 else 0.0
            if gen_n >= 8 and dec_tps > 1.0:
                self._decode_samples.append(dec_tps)
                s["median_decode_tok_s"] = round(statistics.median(self._decode_samples), 2)
                s["peak_decode_tok_s"] = round(max(self._decode_samples), 2)
            if read_n >= 8 and pf_tps > 1.0:
                self._prefill_samples.append(pf_tps)
                s["peak_prefill_tok_s"] = round(max(self._prefill_samples), 1)
            s["recent_requests"].append({
                "ts": time.strftime("%H:%M:%S"),
                "prompt": prompt_tot,
                "reused": reused,
                "prefill_ms": round(pf_ms, 1),
                "prefill_tok_s": round(pf_tps, 1),
                "generated": gen_n,
                "decode_ms": round(dec_ms, 1),
                "decode_tok_s": round(dec_tps, 1),
                "draft_pct": s["last_draft_accept_pct"],
            })
            if len(s["recent_requests"]) > 24:
                s["recent_requests"] = s["recent_requests"][-24:]
            return

        m = self.RE_HIT.search(stripped)
        if m:
            hit_pct = float(m.group(1))
            pcie_pct = float(m.group(5)) if m.group(5) is not None else 0.0
            s["expert_hit_rate_pct"] = hit_pct
            s["expert_pcie_share_pct"] = pcie_pct
            s["expert_cpu_share_pct"] = round(max(0.0, 100.0 - hit_pct - pcie_pct), 1)
            return

        m = self.RE_SUFFIX.search(stripped)
        if m:
            s["suffix_windows"], s["suffix_accepted"], s["suffix_offered"] = int(m.group(1)), int(m.group(2)), int(m.group(3))
            return

        m = self.RE_ARENA.search(stripped)
        if m:
            s["expert_host_gib"] = float(m.group(1))
            return

        m = self.RE_PROFILE.search(stripped)
        if m:
            s["expert_slots_total"] = int(m.group(1))
            return

        m = self.RE_CACHE.search(stripped)
        if m:
            s["expert_slots_active"] = s["expert_cache_capacity"] = int(m.group(1))
            s["expert_cache_gib"] = float(m.group(2))
            return

        m = self.RE_KV_INIT.search(stripped)
        if m:
            s["kv_cells_active"], s["kv_cells_max"] = int(m.group(1)), int(m.group(2))
            s["kv_gib"], s["kv_max_gib"] = float(m.group(3)), float(m.group(4))
            return

        m = self.RE_KV_GROW.search(stripped)
        if m:
            s["expert_cache_capacity"] = int(m.group(4))
            s["kv_cells_active"], s["kv_gib"], s["expert_slots_active"] = int(m.group(1)), float(m.group(2)), int(m.group(3))
            if self.live_mirror:
                print(
                    f"[wizza] {time.strftime('%H:%M:%S')}  KV      grown to {int(m.group(1)):,} cells ({m.group(2)} GiB)  |  "
                    f"{m.group(3)}/{m.group(4)} expert slots active",
                    flush=True,
                )
            return

        m = self.RE_KV_TRIM.search(stripped)
        if m:
            s["kv_cells_active"] = int(m.group(1))
            if m.group(2) and s.get("expert_cache_capacity"):
                s["expert_slots_active"] = min(s["expert_cache_capacity"],
                                              s["expert_slots_active"] + int(m.group(2)))
            if self.live_mirror:
                print(f"[wizza] {time.strftime('%H:%M:%S')}  KV      trimmed to {int(m.group(1)):,} cells", flush=True)
            return

        m = self.RE_PCIE.search(stripped)
        if m:
            s["pcie_bw_gbs"] = float(m.group(1))
            return

        m = self.RE_MTP.search(stripped)
        if m:
            s["mtp_format"], s["mtp_vram_mib"] = m.group(1), int(m.group(2))
            return

        m = self.RE_MTP_Q4.search(stripped)
        if m:
            s["mtp_draft_vocab"], s["mtp_head_mib"] = int(m.group(1)), float(m.group(2))
            return

        m = self.RE_PROMPT_KERN.search(stripped)
        if m:
            s["prompt_kernels_line"] = m.group(1).strip()
            return

        if self.RE_FULL_LP.search(stripped):
            s["large_pages_pct"] = 100.0
            return
        m = self.RE_LP.search(stripped)
        if m:
            s["large_pages_pct"] = float(m.group(3))
            return

        m = self.RE_PARK.search(stripped)
        if m:
            s["conv_parked_count"] = int(m.group(3))
            s["conv_parked_mib"] = round(int(m.group(4)) / 1048576.0, 1)
            if self.live_mirror:
                print(
                    f"[wizza] {time.strftime('%H:%M:%S')}  CACHE   conversation parked: {m.group(1)} tok in {m.group(2)} ms "
                    f"({s['conv_parked_mib']:.1f} MiB total, {m.group(3)} parked)",
                    flush=True,
                )
            return

        m = self.RE_RESTORE.search(stripped)
        if m:
            s["conv_last_restore_ms"] = float(m.group(2))
            if self.live_mirror:
                print(
                    f"[wizza] {time.strftime('%H:%M:%S')}  CACHE   conversation restored: {m.group(1)} tok in {m.group(2)} ms",
                    flush=True,
                )
            return

        m = self.RE_GRAPH_CAP.search(stripped)
        if m:
            if self.live_mirror:
                print(
                    f"[wizza] {time.strftime('%H:%M:%S')}  GRAPH   captured {m.group(1)}-token CUDA verify graph in {m.group(2)} ms",
                    flush=True,
                )
            return

        m = self.RE_WARM.search(stripped)
        if m:
            s["warmup_widths"], s["warmup_ms"] = m.group(1).strip(), int(m.group(2))
            return

        m = self.RE_VRAM_FREE.search(stripped)
        if m:
            s["vram_free_loaded_mib"] = int(m.group(1))


# ---------------------------------------------------------------------------
# Native wizza-engine.exe --serve Subprocess Bridge
# ---------------------------------------------------------------------------
class EngineError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        status_code: int = 503,
        error_type: str = "server_error",
        error_code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_type = error_type
        self.error_code = error_code


def safe_remote_args(args, features):
    """Old workers assume top-10. Keep helper caches without their unsafe reduction."""
    if "--remote-expert-opt" not in args or "remote-topk-v1" in features:
        return args
    print("[wizza] Remote Cache: legacy worker, disabling --remote-expert-opt. "
          "Update the CUDA worker to enable model-specific routing.", file=sys.stderr, flush=True)
    return [a for a in args if a != "--remote-expert-opt"]


def native_draft_status(log, args, quant="Q4"):
    """Only count positive startup messages, never CLI paths or a previous process."""
    df2 = any(line.startswith(("wizza serve: DFlash2 drafter on (", "wizza generate: DFlash2 drafter on ("))
              for line in log.splitlines())
    mtp = any(line.startswith("wizza mtp: draft layer loaded (") for line in log.splitlines())
    if df2:
        return ("Hybrid MTP + " if mtp else "") + "DFlash2 " + quant
    if mtp:
        return "Native MTP"
    if "--draft-model" in args or "--mtp" in args:
        return "Unconfirmed"
    return "Native target only"


class WizzaEngineBridge:
    """Manages the resident wizza-engine.exe --serve process over stdin/stdout pipe."""

    _PATH_FLAGS = {
        "--pack",
        "--native",
        "--native-dense-gguf",
        "--ple-gguf",
        "--expert-profile",
        "--mtp",
        "--mtp-draft-vocab",
        "--draft-model",
        "--conversation-spill-dir",
    }

    @staticmethod
    def _resolve_path(val: str, root: Path) -> str:
        p = Path(val)
        return str(p if p.is_absolute() else (root / p).resolve())

    def __init__(self, cfg: dict[str, Any], log_path: Path) -> None:
        self.cfg = cfg
        root = Path(__file__).resolve().parents[1]
        self.exe = self._resolve_path(str(cfg["exe"]), root)
        if sys.platform != "win32" and self.exe.lower().endswith(".exe") and not os.path.isfile(self.exe):
            alt = self.exe[:-4]
            if os.path.isfile(alt):
                self.exe = alt
        raw_args = list(cfg.get("args") or [])
        if "--remote-expert-opt" in raw_args:
            tools = str(root / "tools")
            if tools not in sys.path:
                sys.path.insert(0, tools)
            from wizza_qwen4 import pack_features
            raw_args = safe_remote_args(raw_args, pack_features(Path(self.exe)))
        # The launcher already verified and staged these files. Keep AutoPack,
        # NumPy and per-session profiling out of a normal inference process.
        # Support standalone server configs from older installs on first use.
        helpers = [v for v in raw_args if "_shared/qwen4-35b-a3b/" in str(v).replace(chr(92), "/")]
        if helpers and any(not (root / v).is_file() for v in helpers):
            tools = str(root / "tools")
            if tools not in sys.path:
                sys.path.insert(0, tools)
            from wizza_qwen4 import shared_assets
            shared_assets(root, bootstrap=True)
        resolved_args: list[str] = []
        i = 0
        while i < len(raw_args):
            tok = str(raw_args[i])
            resolved_args.append(tok)
            if tok in self._PATH_FLAGS and i + 1 < len(raw_args):
                resolved_args.append(self._resolve_path(str(raw_args[i + 1]), root))
                i += 2
                continue
            i += 1
        self.args = resolved_args
        raw_cwd = str(cfg.get("cwd") or ".")
        self.cwd = self._resolve_path(raw_cwd, root)
        self.log_path = log_path
        self.max_context = self._parse_max_ctx(self.args)
        self.env_cfg: dict[str, str] = {str(k): str(v) for k, v in (cfg.get("env") or {}).items()}
        self.lib_dirs: list[str] = list(cfg.get("lib_dirs") or [])
        self.auto_lang_drafter = self.env_cfg.get("WIZZA_DRAFT_AUTO_LANG") == "1"
        self.native_drafter = "Unconfirmed"
        self.phase_supported = False
        self.hold_supported = False
        self.code_rows = None

        self.proc: subprocess.Popen[str] | None = None
        self._log_fh: Any = None
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._pump_thr: threading.Thread | None = None
        self._req_lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._state_lock = threading.Lock()

        self.loaded = False
        self.closing = False
        self.gen_id = 0
        self.info: dict[str, str] = {}
        self.last_done: dict[str, Any] = {}
        self._queued = 0
        self._requests_hist: collections.deque[dict[str, Any]] = collections.deque(maxlen=24)
        self._live: dict[str, Any] = {
            "state": "loading",
            "queued": 0,
            "prompt_tokens": 0,
            "prompt_read": 0,
            "prompt_total": 0,
            "reused": 0,
            "generated": 0,
            "elapsed_s": 0.0,
            "max_tokens": 0,
            "tok_s": None,
            "prefill_tok_s_mean": None,
            "phase": None,
        }

    @staticmethod
    def _parse_max_ctx(args: list[str]) -> int:
        for flag in ("--max-context", "--max-ctx", "--context"):
            if flag in args:
                idx = args.index(flag)
                if idx + 1 < len(args):
                    try:
                        return int(args[idx + 1])
                    except ValueError:
                        pass
        return 262144

    def _build_env(self) -> dict[str, str]:
        env = dict(os.environ)
        env.update(self.env_cfg)
        dirs = [d for d in self.lib_dirs if os.path.isdir(d)]
        if dirs:
            env["PATH"] = os.pathsep.join(dirs + ([env["PATH"]] if env.get("PATH") else []))
            if sys.platform != "win32":
                env["LD_LIBRARY_PATH"] = os.pathsep.join(
                    dirs + ([env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH") else [])
                )
        return env

    def _narrate_startup(self, start_offset: int, done_ev: threading.Event) -> None:
        t0 = time.monotonic()
        last_say = t0
        said: set[str] = set()
        pos = start_offset

        def say(key: str, msg: str) -> None:
            nonlocal last_say
            if key not in said:
                said.add(key)
                last_say = time.monotonic()
                print(msg, flush=True)

        def _scan_once() -> None:
            nonlocal pos
            if not self.log_path.is_file():
                return
            with self.log_path.open("rb") as fh:
                fh.seek(pos)
                chunk = fh.read()
            if b"\n" not in chunk:
                return
            cut = chunk.rfind(b"\n") + 1
            pos += cut
            for line in chunk[:cut].decode("utf-8", errors="replace").splitlines():
                s = line.strip()
                if "native projection matrices" in s:
                    say("dense", f"[wizza] boot 2/6  dense weights ready: {s.split('generate:', 1)[-1].strip()}")
                elif "wizza mtp: draft layer loaded" in s:
                    detail = s.split("loaded ", 1)[1].strip()
                    say("mtp", f"[wizza] boot 2/6  HyperMTP draft layer ready: {detail}")
                elif "PLE on" in s:
                    say("ple", "[wizza] boot 2/6  " + s.split("generate:", 1)[-1].strip())
                elif "chunked large pages" in s or WizzaLogParser.RE_FULL_LP.search(s):
                    info = s.split("expert arena:", 1)[-1].strip()
                    say("lp", f"[wizza] boot 3/6  2MB Large Pages active: {info}")
                elif " loaded " in s and "GiB at" in s:
                    detail = s.split(" loaded ", 1)[1].strip()
                    say("loaded", f"[wizza] boot 3/6  experts loaded: {detail} ({time.monotonic() - t0:.1f} s)")
                elif "expert cache " in s and " slots, " in s and "auto" not in s:
                    detail = s.split("expert cache ", 1)[1].split(";")[0].replace(" slots,", " experts,").strip()
                    say("cache", f"[wizza] boot 4/6  GPU MoE cache filled: {detail} (R4 GPU hit path ON)")
                elif "elastic K/V:" in s:
                    detail = s.split("elastic K/V:", 1)[1].split(";")[0].strip()
                    say("kv", f"[wizza] boot 5/6  Elastic INT8 K/V ready: {detail}")
                elif "DFlash2 drafter on" in s:
                    say("df2", "[wizza] boot 6/6  DFlash2 drafter ready · " + s.split("); ")[-1])
                elif "WIZZA_VERIFY_DEVICE_HITS=1" in s:
                    say("dh", "[wizza] boot 6/6  DeviceHits ON (--pcie-frac 0, zero PCIe flag spins)")
                elif "MiB of VRAM free with everything loaded" in s:
                    detail = s.split("serve:", 1)[-1].strip()
                    say("vram", f"[wizza] boot 6/6  {detail} (boot {time.monotonic() - t0:.1f} s)")

        say("weights", "[wizza] boot 1/6  reading trunk dense & Q8_0 weights into VRAM ...")
        while not done_ev.wait(0.20):
            try:
                _scan_once()
            except OSError:
                pass
            if time.monotonic() - last_say > 10.0:
                last_say = time.monotonic()
                print(f"[wizza] still initializing ({time.monotonic() - t0:.0f} s) ...", flush=True)
        try:
            _scan_once()
        except OSError:
            pass

    def _stdout_pump(self, proc: subprocess.Popen[str]) -> None:
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                self._lines.put(line.rstrip("\r\n"))
        except Exception:
            pass
        finally:
            self._lines.put(None)

    def start(self, ready_timeout_s: float = 300.0) -> None:
        self.native_drafter = "Unconfirmed"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        start_offset = self.log_path.stat().st_size if self.log_path.is_file() else 0
        self._log_fh = self.log_path.open("a", encoding="utf-8", errors="replace", buffering=1)
        cmd = [self.exe, "--serve", *self.args]
        self._log_fh.write(f"[wizza] {time.strftime('%Y-%m-%d %H:%M:%S')} engine started: {' '.join(cmd)}\n")
        self._log_fh.flush()

        version = "v3" if self.env_cfg.get("WIZZA_V3_UNION") == "1" else "v2.3"
        print(f"[wizza-hypercore] Launching native HyperCore {version} ({len(self.args)} precision args)", flush=True)
        self._lines = queue.Queue()
        creation = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        if sys.platform == "win32" and os.environ.get("WIZZA_NO_PRIO", "0") != "1":
            # Prevent normal-priority background desktop apps from preempting barrier-synced expert pool workers
            creation |= getattr(subprocess, "ABOVE_NORMAL_PRIORITY_CLASS", 0x00008000)
        self.proc = subprocess.Popen(
            cmd,
            cwd=self.cwd,
            env=self._build_env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._log_fh,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=creation,
        )
        self._pump_thr = threading.Thread(target=self._stdout_pump, args=(self.proc,), name="wizza-pump", daemon=True)
        self._pump_thr.start()

        done_ev = threading.Event()
        narr = threading.Thread(target=self._narrate_startup, args=(start_offset, done_ev), name="wizza-narr", daemon=True)
        narr.start()

        deadline = time.monotonic() + ready_timeout_s
        try:
            while time.monotonic() < deadline:
                try:
                    line = self._lines.get(timeout=0.5)
                except queue.Empty:
                    if self.proc.poll() is not None:
                        raise EngineError(f"{Path(self.exe).name} exited during boot (code {self.proc.returncode})")
                    continue
                if line is None:
                    raise EngineError(f"{Path(self.exe).name} closed stdout during boot (code {self.proc.poll()})")
                if line.startswith("INFO "):
                    for part in line[5:].split():
                        if "=" in part:
                            k, v = part.split("=", 1)
                            self.info[k] = v
                elif line.startswith("READY"):
                    with self.log_path.open("rb") as boot:
                        boot.seek(start_offset)
                        startup = boot.read().decode("utf8", "replace")
                    if self.cfg.get("_require_p2p"):
                        from wizza_multigpu import direct_ready
                        if not direct_ready(startup):
                            raise EngineError("Native peer cache did not confirm direct P2P")
                    self.native_drafter = native_draft_status(startup, self.args, self.cfg.get("_df2_quant") or "Q4")
                    if "--draft-model" in self.args and "DFlash2" not in self.native_drafter:
                        print(f"[wizza] WARN: DFlash2 was requested but the worker reported {self.native_drafter}. Check {self.log_path}", flush=True)
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        self.max_context = int(parts[1])
                    self.hold_supported = "hold" in parts
                    self.phase_supported = "df2phase" in parts and "--draft-model" in self.args
                    self.loaded = True
                    self.gen_id += 1
                    with self._state_lock:
                        self._live["state"] = "idle"
                    return
                elif line.startswith("ERR "):
                    raise EngineError(f"Engine boot error: {line[4:]}")
            raise TimeoutError(f"{Path(self.exe).name} did not emit READY within {ready_timeout_s:.0f}s")
        finally:
            done_ev.set()
            narr.join(timeout=1.5)

    def stop(self) -> None:
        self.closing = True
        self.loaded = False
        p = self.proc
        self.proc = None
        if p is not None:
            try:
                if p.stdin:
                    p.stdin.close()
            except Exception:
                pass
            try:
                p.wait(timeout=5.0)
            except Exception:
                try:
                    p.terminate()
                    p.wait(timeout=3.0)
                except Exception:
                    try:
                        p.kill()
                    except Exception:
                        pass
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except Exception:
                pass
            self._log_fh = None

    def _send_line(self, text: str) -> None:
        p = self.proc
        if p is None or p.stdin is None or p.poll() is not None:
            raise EngineError(f"{Path(self.exe).name} is not running")
        with self._write_lock:
            p.stdin.write(text + "\n")
            p.stdin.flush()

    @staticmethod
    def _format_sampling_keys(sampling: dict[str, Any]) -> str:
        keys: list[str] = []
        t = sampling.get("temperature")
        if isinstance(t, (int, float)) and not isinstance(t, bool) and float(t) > 0.0:
            keys.append(f"temperature={float(t)!r}")
        tp = sampling.get("top_p")
        if isinstance(tp, (int, float)) and not isinstance(tp, bool) and 0.0 < float(tp) < 1.0:
            keys.append(f"top_p={float(tp)!r}")
        tk = sampling.get("top_k")
        if isinstance(tk, int) and not isinstance(tk, bool) and tk >= 0:
            keys.append(f"top_k={tk if 1 <= tk <= 64 else 64}")
        mp = sampling.get("min_p")
        if isinstance(mp, (int, float)) and not isinstance(mp, bool) and 0.0 < float(mp) <= 1.0:
            keys.append(f"min_p={float(mp)!r}")
        pen_on = False
        for src_k, wire_k, neutral in (
            ("repetition_penalty", "penalty_repeat", 1.0),
            ("frequency_penalty", "penalty_freq", 0.0),
            ("presence_penalty", "penalty_present", 0.0),
        ):
            v = sampling.get(src_k)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) != neutral:
                keys.append(f"{wire_k}={float(v)!r}")
                pen_on = True
        if pen_on:
            pln = sampling.get("penalty_last_n")
            keys.append(f"penalty_last_n={pln if isinstance(pln, int) and pln > 0 else 64}")
        seed = sampling.get("seed")
        if isinstance(seed, int) and not isinstance(seed, bool) and seed > 0:
            keys.append(f"seed={seed}")
        draft = sampling.get("draft")
        if draft in ("mtp", "dflash2"):
            keys.append(f"draft={draft}")
        lb = sampling.get("logit_bias")
        if isinstance(lb, dict) and lb:
            pairs = []
            for k, v in lb.items():
                try:
                    pairs.append(f"{int(k)}:{float(v):.4f}")
                except (ValueError, TypeError):
                    pass
            if pairs:
                keys.append("logit_bias=" + ",".join(pairs))
        return (" " + " ".join(keys)) if keys else ""

    _CODE_MATH_RE = re.compile(
        r"(?:\b(?:html|css|js|javascript|typescript|tsx|jsx|python|py|sql|json|yaml|toml|xml|"
        r"bash|powershell|cmd|cuda|cpp|c\+\+|rust|golang|java|kotlin|swift|react|nextjs|next\.js|"
        r"tailwind|docker|git|api|regex|script|code|bug|fix|debug|refactor|function|class|struct|"
        r"test|benchmark|config|shader|svg|canvas|math|calc|calculate|solve|equation)\b|"
        r"โค้ด|เขียนโปรแกรม|สร้างเว็บ|สร้างหน้าเว็บ|หน้าเว็บ|เว็บ|แก้บั๊ก|บั๊ก|สคริปต์|ฟังก์ชัน|คำนวณ|สมการ|คณิต|"
        r"```|</?[a-z]+>|\d+\s*[\*×/\+\-]\s*\d+)",
        re.I,
    )
    _THAI_PROSE_RE = re.compile(
        r"(?:บทความ|นิยาย|เรื่องสั้น|เรียงความ|กลอน|กวี|แปลเป็นไทย|เนื้อหาภาษาไทยล้วน|เล่าเรื่อง|เขียนจดหมาย|สรุปข่าว)",
        re.I,
    )

    def telemetry_overlay(self):
        label = self.native_drafter if self.loaded else "Offline"
        return {"drafter": label, "draft_reason": self.cfg.get("draft_reason", ""),
                "dflash2_loaded": "DFlash2" in label, "mtp_loaded": "MTP" in label}

    def bind_code_rows(self, tokenizer):
        if "--draft-model" in self.args and "--mtp-draft-vocab" in self.args:
            path = self.args[self.args.index("--mtp-draft-vocab") + 1]
            self.code_rows = CodeRows(tokenizer, Path(self.cwd) / path)

    def choose_drafter(
        self,
        prompt_tail_text: str,
        *,
        has_tools: bool = False,
        thinking_on: bool = False,
    ) -> tuple[str | None, str]:
        """Content-Aware Hybrid Auto-Drafter.

        Returns `(drafter_name, reason_label)`:
          - English / non-Thai -> `dflash2`
          - Thai + pure prose/article (no code/math) -> `mtp` (higher accept & cleanest Thai)
          - Thai + code/HTML/math/tools/thinking -> `dflash2` (+40-50% faster on structured output)
          - General Thai chat/explanation -> `mtp`
        """
        if not self.auto_lang_drafter:
            return None, "Auto"
        thai_n = sum(1 for ch in prompt_tail_text if "\u0e00" <= ch <= "\u0e7f")
        if thai_n < 4:
            return "dflash2", f"DFlash2 {self.cfg.get('_df2_quant', 'Q4')}"
        wants_code_math = bool(self._CODE_MATH_RE.search(prompt_tail_text))
        wants_prose = bool(self._THAI_PROSE_RE.search(prompt_tail_text))
        if wants_prose and not wants_code_math:
            return "mtp", "MTP (Thai Prose)"
        if wants_code_math or has_tools or thinking_on:
            return "dflash2", f"DFlash2 {self.cfg.get('_df2_quant', 'Q4')} (Thai+Code/Think)"
        return "mtp", "MTP (Thai)"

    def model_state_snapshot(self) -> dict[str, Any]:
        with self._state_lock:
            view = dict(self._live)
            view["queued"] = self._queued
            view["gen"] = self.gen_id
            view["requests"] = list(self._requests_hist)[:6]
            view["sampled_at"] = time.time()
            return view

    def generate(
        self,
        prompt_ids: list[int],
        max_new: int,
        sampling: dict[str, Any],
        cancel_ev: threading.Event | None = None,
        *,
        prompt_tail_text: str = "",
        has_tools: bool = False,
        thinking_on: bool = False,
        meter: PhaseMeter | None = None,
        thinking_limit: int | None = None,
        image_file: str | None = None,
    ) -> Iterator[int]:
        """Stream generated token IDs from wizza-engine.exe (FIFO serialized)."""
        if not self.loaded or self.proc is None or self.proc.poll() is not None:
            raise EngineError("Engine is not ready")

        with self._state_lock:
            self._queued += 1
        try:
            with self._req_lock:
                with self._state_lock:
                    self._queued = max(0, self._queued - 1)
                if cancel_ev is not None and cancel_ev.is_set():
                    return

                samp = dict(sampling or {})
                chosen_draft = samp.get("draft")
                draft_lbl = "MTP (Forced)" if chosen_draft == "mtp" else (f"DFlash2 {self.cfg.get('_df2_quant', 'Q4')} (Forced)" if chosen_draft == "dflash2" else "Auto")
                if not chosen_draft:
                    auto_d, auto_lbl = self.choose_drafter(
                        prompt_tail_text,
                        has_tools=has_tools,
                        thinking_on=thinking_on,
                    )
                    if auto_d:
                        samp["draft"] = auto_d
                        chosen_draft = auto_d
                        draft_lbl = auto_lbl

                max_new = max(1, min(int(max_new), max(1, self.max_context - len(prompt_ids) - 8)))
                keys_str = self._format_sampling_keys(samp)
                meter = meter or PhaseMeter(thinking_on, -1)
                keys_str += draft_keys(self, prompt_tail_text, thinking_on, meter.end_id, chosen_draft)
                if not self.auto_lang_drafter or not chosen_draft:
                    draft_lbl = self.native_drafter
                if thinking_on and thinking_limit and self.hold_supported and meter.end_id >= 0:
                    # The native verifier bounds its commit at the hold, even within a draft window.
                    # Reaching </think> normally cancels the hold without another prefill.
                    keys_str += f" hold={thinking_limit}:{meter.end_id}"
                ids_csv = ",".join(str(int(t)) for t in prompt_ids)
                req_line = (f"GENI {max_new}{keys_str} {image_file} {ids_csv}" if image_file
                            else f"GEN {max_new}{keys_str} {ids_csv}")

                temp_val = float(samp.get("temperature") or 0.0)
                samp_parts = [f"temp={temp_val:g}" + (" (greedy)" if temp_val <= 0.0 else "")]
                if temp_val > 0.0:
                    if samp.get("top_p") is not None:
                        samp_parts.append(f"top_p={float(samp['top_p']):g}")
                    if samp.get("top_k") is not None:
                        samp_parts.append(f"top_k={int(samp['top_k'])}")
                    if float(samp.get("presence_penalty") or 0.0) != 0.0:
                        samp_parts.append(f"pen={float(samp['presence_penalty']):g}")
                ts_now = time.strftime("%H:%M:%S")
                print(
                    f"[wizza] {ts_now}  REQ     prompt={len(prompt_ids)} tok  max_new={max_new}  "
                    f"{' '.join(samp_parts)}  drafter={draft_lbl}",
                    flush=True,
                )

                t_start = time.perf_counter()
                t_first: float | None = None
                gen_cnt = 0
                reused = 0
                pp_read = 0
                pp_tps: float | None = None
                finish = "stop"
                stop_sent = False

                meter.start(t_start, thinking_on)
                with self._state_lock:
                    self._live.update(
                        **meter.snapshot(),
                        state="reading",
                        prompt_tokens=len(prompt_ids),
                        prompt_read=0,
                        prompt_total=len(prompt_ids),
                        reused=0,
                        generated=0,
                        elapsed_s=0.0,
                        max_tokens=max_new,
                        tok_s=None,
                        prefill_tok_s_mean=None,
                        phase="thinking" if thinking_on else "answering",
                    )

                def _parse_done(raw_line: str) -> dict[str, Any]:
                    nonlocal finish, reused
                    parts = raw_line.split()
                    # DONE produced prompt_n prompt_ms decode_ms finish acc off reused [hits look ram_r file_r file_mb read_n ...]
                    info: dict[str, Any] = {"raw": raw_line}
                    if len(parts) >= 9:
                        try:
                            info.update(
                                produced=int(parts[1]),
                                prompt_tokens=int(parts[2]),
                                prompt_ms=float(parts[3]),
                                decode_ms=float(parts[4]),
                                finish=parts[5],
                                draft_accepted=int(parts[6]),
                                draft_offered=int(parts[7]),
                                reused=int(parts[8]),
                            )
                            finish = parts[5]
                            reused = int(parts[8])
                            if len(parts) >= 11:
                                info["hits"] = int(parts[9])
                                info["lookups"] = int(parts[10])
                            if len(parts) >= 15:
                                info["read_n"] = int(parts[14])
                        except ValueError:
                            pass
                    return info

                self.last_done = {}
                done_seen = False
                had_err = False
                self._send_line(req_line)
                try:
                    while True:
                        if cancel_ev is not None and cancel_ev.is_set() and not stop_sent:
                            try:
                                self._send_line("STOP")
                            except Exception:
                                pass
                            stop_sent = True

                        try:
                            line = self._lines.get(timeout=0.25)
                        except queue.Empty:
                            if self.proc is None or self.proc.poll() is not None:
                                raise EngineError(f"{Path(self.exe).name} terminated unexpectedly")
                            continue

                        if line is None:
                            raise EngineError(f"{Path(self.exe).name} closed stdout mid-request")

                        if line.startswith("T "):
                            tid = int(line[2:].strip())
                            now = time.perf_counter()
                            meter.token(tid, now)
                            if t_first is None:
                                t_first = now
                            gen_cnt += 1
                            dt = now - t_first
                            cur_tps = round((gen_cnt - 1) / dt, 2) if gen_cnt > 1 and dt > 0.001 else None
                            with self._state_lock:
                                self._live.update(
                                    **meter.snapshot(),
                                    phase="thinking" if meter.thinking else "answering",
                                    state="generating",
                                    generated=gen_cnt,
                                    elapsed_s=round(now - t_start, 2),
                                    tok_s=cur_tps,
                                )
                            if not stop_sent:
                                yield tid
                            continue

                        if line.startswith("RESUME "):
                            try:
                                reused = int(line[7:].strip())
                                with self._state_lock:
                                    self._live["reused"] = reused
                            except ValueError:
                                pass
                            continue

                        if line.startswith("PP "):
                            parts = line.split()
                            if len(parts) >= 5:
                                try:
                                    pp_read = int(parts[1])
                                    pp_tot = int(parts[2])
                                    pp_tps = float(parts[4])
                                    with self._state_lock:
                                        self._live.update(
                                            state="reading",
                                            prompt_read=pp_read,
                                            prompt_total=pp_tot,
                                            prefill_tok_s_mean=pp_tps,
                                        )
                                    if pp_tot >= 512:
                                        pct = 100.0 * pp_read / max(1, pp_tot)
                                        print(
                                            f"[wizza] {time.strftime('%H:%M:%S')}  PREFILL  "
                                            f"{pp_read}/{pp_tot} tok ({pct:.0f}%)  {pp_tps:.1f} tok/s",
                                            flush=True,
                                        )
                                except ValueError:
                                    pass
                            continue

                        if line.startswith("DONE "):
                            self.last_done = _parse_done(line)
                            done_seen = True
                            break

                        if line.startswith("ERR "):
                            done_seen = True
                            had_err = True
                            raise EngineError(line[4:])
                finally:
                    # If caller broke out early (e.g. EOS / stop sequence / client disconnect), drain until DONE
                    if not done_seen and self.proc is not None and self.proc.poll() is None:
                        if not stop_sent:
                            try:
                                self._send_line("STOP")
                            except Exception:
                                pass
                        drain_end = time.monotonic() + 10.0
                        while time.monotonic() < drain_end:
                            try:
                                l = self._lines.get(timeout=0.2)
                            except queue.Empty:
                                if self.proc is None or self.proc.poll() is not None:
                                    break
                                continue
                            if l is None:
                                break
                            if l.startswith("DONE "):
                                self.last_done = _parse_done(l)
                                done_seen = True
                                break
                            if l.startswith("ERR "):
                                had_err = True
                                break

                    total_s = round(time.perf_counter() - t_start, 2)
                    p_ms = float(self.last_done.get("prompt_ms") or 0.0)
                    d_ms = float(self.last_done.get("decode_ms") or 0.0)
                    prod_n = int(self.last_done.get("produced") or gen_cnt)
                    d_tps = round(prod_n / (d_ms / 1000.0), 2) if prod_n > 0 and d_ms > 0 else 0.0
                    if not had_err and (done_seen or gen_cnt > 0):
                        read_n = int(self.last_done.get("read_n") or max(0, len(prompt_ids) - reused))
                        pf_tps = round(read_n / (p_ms / 1000.0), 1) if read_n > 0 and p_ms > 0 else 0.0
                        ttft_ms = round((t_first - t_start) * 1000.0, 1) if t_first is not None else round(p_ms, 1)
                        acc = int(self.last_done.get("draft_accepted") or 0)
                        off = int(self.last_done.get("draft_offered") or 0)
                        acc_str = f"  draft={acc}/{off} ({100.0 * acc / off:.0f}%)" if off > 0 else ""
                        hits = int(self.last_done.get("hits") or 0)
                        look = int(self.last_done.get("lookups") or 0)
                        hit_str = f"  cache={100.0 * hits / look:.1f}% hit" if look > 0 else ""
                        reuse_str = f"  reused={reused}" if reused > 0 else ""
                        pf_str = f"  prefill={pf_tps:.1f} tok/s" if pf_tps > 0 else ""
                        print(
                            f"[wizza] {time.strftime('%H:%M:%S')}  DONE    gen={prod_n} tok  "
                            f"decode={d_tps:.1f} tok/s{pf_str}  TTFT={ttft_ms:.0f} ms{reuse_str}{acc_str}{hit_str}  "
                            f"({finish})",
                            flush=True,
                        )
                    rec = {
                        "time": time.strftime("%H:%M:%S"),
                        "gen": self.gen_id,
                        "finish": finish,
                        "prompt_total": len(prompt_ids),
                        "prompt_tokens": len(prompt_ids),
                        "reused": reused,
                        "prompt_read": max(0, len(prompt_ids) - reused),
                        "prompt_ms": round(p_ms, 1),
                        **meter.snapshot(),
                        "output_tokens": gen_cnt,
                        "first_engine_token_s": round((t_first - t_start), 3) if t_first else total_s,
                        "decode_tok_s": d_tps,
                        "duration_s": total_s,
                        "reasoning_recoveries": 0,
                    }
                    with self._state_lock:
                        meter.finish_pass(rec, d_ms, time.perf_counter(), self._requests_hist)
                        self._live.update(state="idle", phase=None, tok_s=None)
        finally:
            pass


# ---------------------------------------------------------------------------
# Generic llama.cpp Server Bridge (Mistral 5 Nano & Multi-Model GGUF Template)
# ---------------------------------------------------------------------------
class WizzaLlamaCppBridge:
    """
    Drop-in engine bridge for configs with `"engine_kind": "llamacpp"`.
    Runs a native CUDA/AVX-512 llama-server binary (e.g. bin/wizza-mistral5.exe)
    on an ephemeral loopback port and exposes the exact same streaming + telemetry
    interface as WizzaEngineBridge so Wizza Studio, OpenAI API, and Anthropic API
    work seamlessly without altering Qwen4 HyperCore.
    """

    def __init__(self, cfg: dict[str, Any], log_path: Path) -> None:
        self.cfg = cfg
        self.log_path = log_path
        self.wizza_root = Path(__file__).resolve().parents[1]
        self.cwd = (self.wizza_root / str(cfg.get("cwd") or ".")).resolve()
        exe_raw = Path(str(cfg.get("exe") or "bin/wizza-gguf.exe"))
        self.exe = exe_raw if exe_raw.is_absolute() else (self.wizza_root / exe_raw).resolve()
        if sys.platform != "win32" and self.exe.suffix.lower() == ".exe" and not self.exe.is_file():
            alt = self.exe.with_suffix("")
            if alt.is_file():
                self.exe = alt
        self.args: list[str] = [str(a) for a in (cfg.get("args") or [])]
        self.env_extra: dict[str, str] = {str(k): str(v) for k, v in (cfg.get("env") or {}).items()}
        self.lib_dirs: list[str] = [str(d) for d in (cfg.get("lib_dirs") or ["bin"])]
        self.max_context = int(cfg.get("max_context") or self._arg_int("-c", self._arg_int("--ctx-size", 32768)))
        self.auto_lang_drafter = False
        self.loaded = False
        self.proc: subprocess.Popen[bytes] | None = None
        self.internal_port: int = 0
        self.last_done: dict[str, Any] = {}
        self._gen_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self._log_fp: Any = None
        self._log_thr: threading.Thread | None = None
        self._requests_hist: collections.deque[dict[str, Any]] = collections.deque(maxlen=40)
        self._decode_hist: collections.deque[float] = collections.deque(maxlen=40)
        self._prefill_hist: collections.deque[float] = collections.deque(maxlen=40)
        self._recent_logs: collections.deque[str] = collections.deque(maxlen=64)
        self._recent_requests: collections.deque[dict[str, Any]] = collections.deque(maxlen=24)
        self._host_expert_mib = None
        self._moe_cache_mib = self._arg_int("--moe-cache-mib", 0)
        self._moe_compute_cache_mib = 0
        self._kv_mib = 0
        self._requests_total = 0
        self._last_decode_tps = 0.0
        self._last_prefill_tps = 0.0
        self._last_prompt_tokens = 0
        self._last_reused_tokens = 0
        self._last_decode_tokens = 0
        self._last_draft_accepted = 0
        self._last_draft_offered = 0
        self._last_draft_accept_pct = 0.0
        self._has_mtp = any(a in ("-md", "--model-draft", "--spec-draft-model") for a in self.args)
        self._muse_policy = None
        self._muse = cfg.get("family") == "muse-glimmer"
        self._active_ctx = self.max_context
        if (cfg.get("muse_elastic_kv") and not cfg.get("muse_context") and self.max_context >= 8192
                and self._arg_int("-c", 0) == self.max_context and self._arg_int("-np", 0) == 1):
            self._active_ctx = self.max_context // 2
        self._gen_id = 0
        self._live: dict[str, Any] = {
            "state": "loading",
            "phase": "boot",
            "gen": 0,
            "queued": 0,
            "prompt_total": 0,
            "prompt_read": 0,
            "reused": 0,
            "generated": 0,
            "elapsed_s": 0.0,
            "tok_s": None,
            "prefill_tok_s_mean": 0.0,
        }

    def _arg_int(self, flag: str, default: int) -> int:
        try:
            idx = self.args.index(flag)
            return int(self.args[idx + 1])
        except Exception:
            return default

    def _pick_free_port(self) -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])

    def _resolve_args(self) -> list[str]:
        path_flags = {"-m", "--model", "--mmproj", "-md", "--model-draft", "--spec-draft-model", "--chat-template-file"}
        out: list[str] = []
        i = 0
        while i < len(self.args):
            a = self.args[i]
            if a in path_flags and i + 1 < len(self.args):
                p = Path(self.args[i + 1])
                resolved = p if p.is_absolute() else (self.wizza_root / p).resolve()
                out.extend([a, str(resolved)])
                i += 2
            else:
                out.append(a)
                i += 1
        return out

    def _pump_logs(self) -> None:
        assert self.proc is not None and self.proc.stdout is not None
        t0 = time.monotonic()
        said: set[str] = set()
        boot = MuseBoot(self.cfg, self._active_ctx) if self._muse else None
        if boot:
            boot.emit(1)
        host_exp_mib = 0
        cpu_share_pct = 0
        lm_mode = "none"
        threads_n = self._arg_int("-t", 12)

        def say_once(key: str, msg: str) -> None:
            if not boot and key not in said:
                said.add(key)
                print(msg, flush=True)

        re_host_exp = re.compile(r"(\d+)\s+MiB\s+of\s+experts\s+in\s+the\s+CPU")
        re_cache = re.compile(r"--moe-cache-mib\s*[:\s]+(\d+)")
        re_share = re.compile(r"--moe-cache-cpu-share\s*[:\s]+([\d.]+)")
        re_lm = re.compile(r"--load-mode\s*[:\s]+(\w+)")
        re_comp = re.compile(r"keeps\s+(\d+)\s+MiB\s+of\s+experts")
        re_ctx = re.compile(r"-\s+(\d+)\s+context\s+-")
        re_thr = re.compile(r"n_threads\s*=\s*(\d+)")
        re_ngen = re.compile(r"n_gen\s*=\s*(\d+),\s*tg\s*=\s*([\d.]+)\s*t/s,\s*tg_3s\s*=\s*([\d.]+)\s*t/s")
        re_err_real = re.compile(r"\b(?:cuda(?:Malloc|Error)|out of memory|failed to load|fatal|segmentation fault|cannot open)\b", re.I)

        for raw in iter(self.proc.stdout.readline, b""):
            line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            if self._log_fp is not None:
                try:
                    self._log_fp.write(line + "\n")
                    self._log_fp.flush()
                except Exception:
                    pass

            if boot and boot.next_step <= 6:
                boot.observe(line, time.monotonic() - t0)
            m_he = re_host_exp.search(line)
            if m_he:
                host_exp_mib = int(m_he.group(1))
                with self._state_lock:
                    self._host_expert_mib = host_exp_mib
            m_sh = re_share.search(line)
            if m_sh:
                try:
                    cpu_share_pct = int(round(float(m_sh.group(1)) * 100.0))
                except ValueError:
                    pass
            m_lm = re_lm.search(line)
            if m_lm:
                lm_mode = m_lm.group(1)
            m_cp = re_comp.search(line)
            if m_cp:
                with self._state_lock:
                    self._moe_compute_cache_mib = int(m_cp.group(1))
            m_kv = re_ctx.search(line)
            if m_kv:
                with self._state_lock:
                    self._kv_mib = int(m_kv.group(1))
            m_c = re_cache.search(line)
            if m_c:
                c_mib = int(m_c.group(1))
                with self._state_lock:
                    self._moe_cache_mib = c_mib
                dma_txt = "Pinned DMA" if lm_mode == "none" else f"mmap ({lm_mode})"
                exp_txt = f" ({host_exp_mib:,} MiB host experts, {cpu_share_pct}% CPU miss, {dma_txt})" if host_exp_mib else f" ({dma_txt})"
                msg = f"[wizza] boot 2/4  GPU MoE cache ready: {c_mib:,} MiB VRAM{exp_txt}"
                with self._state_lock:
                    self._recent_logs.append(f"Wizza · GGUF  GPU MoE cache {c_mib:,} MiB ({dma_txt})")
                say_once("cache", msg)
                continue

            if "common_speculative_impl_draft_dflash: adding speculative" in line:
                say_once(
                    "dflash",
                    "[wizza] boot 2/4  DFlash-2 drafter ready: GPU block-diffusion (n-max="
                    + str(self._arg_int("--spec-draft-n-max", 3))
                    + (", N-Gram hybrid)" if any("ngram-mod" in x for x in self.args) else ")"),
                )
                with self._state_lock:
                    self._recent_logs.append("Wizza · GGUF  DFlash-2 drafter loaded on GPU")
                continue

            m_th = re_thr.search(line)
            if m_th:
                threads_n = int(m_th.group(1))
                kv_t = "Q8_0"
                if "-ctk" in self.args:
                    idx = self.args.index("-ctk")
                    if idx + 1 < len(self.args):
                        kv_t = self.args[idx + 1].upper()
                kv_mib_txt = f" ({self._kv_mib} MiB)" if self._kv_mib else ""
                repack_txt = " + AVX-512 CPU_REPACK" if "--no-host" in self.args else ""
                msg = f"[wizza] boot 3/4  CUDA FlashAttn + {kv_t} K/V ready: {self._active_ctx:,} ctx{kv_mib_txt}{repack_txt} ({threads_n} CPU threads)"
                with self._state_lock:
                    self._recent_logs.append(f"Wizza · GGUF  FlashAttn + {kv_t} K/V ({self._active_ctx:,} ctx)")
                say_once("kv", msg)
                continue

            if "server_run_i: model loaded" in line or "listening on http://" in line:
                dt = time.monotonic() - t0
                msg = f"[wizza] boot 4/4  model ready: Universal GGUF online on internal loopback (boot {dt:.1f} s)"
                with self._state_lock:
                    name = dense_label(self.cfg) if self._muse else "Universal GGUF"
                    self._recent_logs.append(f"Wizza · GGUF  {name} ready ({dt:.1f} s)")
                say_once("ready", msg)
                continue

            m_ng = re_ngen.search(line)
            if m_ng:
                ng, tg_avg, tg_3s = int(m_ng.group(1)), float(m_ng.group(2)), float(m_ng.group(3))
                print(
                    f"[wizza] {time.strftime('%H:%M:%S')}  GEN     {ng:,} tok  {tg_avg:.1f} tok/s  (live {tg_3s:.1f} tok/s)",
                    flush=True,
                )
                continue

            if "send_error:" in line and "exceeds the available context size" in line:
                detail = line.split("error:", 1)[-1].strip()
                with self._state_lock:
                    self._recent_logs.append(f"Wizza · GGUF  WARN: {detail[:150]}")
                print(f"[wizza-gguf] WARN: {detail[:180]}", flush=True)
                continue

            if re_err_real.search(line):
                with self._state_lock:
                    self._recent_logs.append(f"Wizza · GGUF  ERROR: {line[:150]}")
                print(f"[wizza-gguf] ERROR: {line[:180]}", flush=True)

    def _reload_muse(self, cfg):
        """Switch qualified plans under the generation lock before dispatch."""
        self.stop()
        if self._log_thr is not None:
            self._log_thr.join(timeout=2)
        self.cfg = dict(cfg)
        self.args = list(cfg["args"])
        self.env_extra = dict(cfg["env"])
        self._has_mtp = "-md" in self.args
        self._active_ctx = self.max_context
        self._start_once(120)
        self.loaded = True

    def _ensure_muse_context(self, body: bytes, max_new: int) -> None:
        """Called under _gen_lock. Grow once, before dispatch, never clip the user's request."""
        if self._active_ctx >= self.max_context:
            return
        if max_new < self._active_ctx:
            try:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{self.internal_port}/v1/chat/completions/input_tokens",
                    data=body, headers={"Content-Type": "application/json"})
                with self._opener.open(req, timeout=10) as r:
                    n = json.load(r)["input_tokens"]
                # Keep space for the speculative block and template boundary.
                if type(n) is int and 0 < n <= self._active_ctx - max_new - max(32, self._arg_int("--spec-draft-n-ubatch", 0) + 1):
                    return
            except (OSError, KeyError, TypeError, ValueError):
                pass  # Older tokenizers must never lead to silent truncation.
        previous = self._active_ctx
        print(f"[wizza] KV      Growing Muse KV from {previous} to {self.max_context}. Rebuilding prompt cache.", flush=True)
        self.stop()
        if self._log_thr is not None:
            self._log_thr.join(timeout=2)
        self._active_ctx = self.max_context
        try:
            self._start_once(300)
        except Exception as exc:
            self.stop()
            if self._log_thr is not None:
                self._log_thr.join(timeout=2)
            self._active_ctx = previous
            self._start_once(300)
            self.loaded = True
            raise EngineError("Cannot expand Muse KV. Previous capacity restored, request was not truncated.") from exc
        self.loaded = True

    def _muse_probe_baseline(self, pf: float, tg: float) -> bool:
        """Compare only like-for-like starts. A cold device has no speed expectation."""
        profile = self.cfg.get("muse_probe_profile")
        if not profile or min(pf, tg) <= 0:
            return False
        path = Path(profile)
        try:
            samples = json.loads(path.read_bytes())
            if not isinstance(samples, list):
                return False
            samples = [(float(p), float(t)) for p, t in samples[-7:] if p > 0 and t > 0]
        except (OSError, TypeError, ValueError, OverflowError):
            samples = []
        if samples and pf < statistics.median(p for p, t in samples) / 2 and tg < statistics.median(t for p, t in samples) / 2:
            return True
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps(samples[-6:] + [(pf, tg)]), encoding="utf-8")
            tmp.replace(path)
        except OSError:
            pass
        return False

    def _muse_probe_slow(self) -> bool:
        """Check prefill AND decode. Ignore unavailable metrics, timeouts and cold graphs."""
        body = json.dumps(dict(prompt="A short test. " * 32, n_predict=12, temperature=0,
                               seed=42, ignore_eos=True, stream=False, cache_prompt=False)).encode()
        for trial in range(2):
            try:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{self.internal_port}/completion", data=body,
                    headers={"Content-Type": "application/json"})
                with self._opener.open(req, timeout=12) as r:
                    t = json.load(r)["timings"]
                pf, tg = float(t["prompt_per_second"]), float(t["predicted_per_second"])
                print(f"[wizza] AUTOTUNE  Startup probe {trial+1} · Prefill {pf:.1f} tok/s  |  Decode {tg:.1f} tok/s", flush=True)
                if not self._muse_probe_baseline(pf, tg):
                    return False
            except (OSError, ValueError, KeyError, TypeError) as exc:
                print(f"[wizza] WARN: Muse startup probe unavailable ({type(exc).__name__})", flush=True)
                return False
        return True

    def start(self, ready_timeout_s: float = 300.0) -> None:
        deadline = time.monotonic() + max(30.0, ready_timeout_s)
        for attempt in range(2):
            self._start_once(max(0.0, deadline - time.monotonic()))
            if not self.cfg.get("muse_start_probe") or not self._muse_probe_slow():
                break
            if attempt or deadline - time.monotonic() < 30:
                print("[wizza] WARN: Muse is still slow. Check VRAM pressure and competing GPU workloads.", flush=True)
                break
            print("[wizza] WARN: Muse startup unusually slow twice. Reloading this worker once.", flush=True)
            self.stop()
            if self._log_thr is not None:
                self._log_thr.join(timeout=2)
            time.sleep(1)
        self.loaded = True
        with self._state_lock:
            self._live.update(state="idle", phase=None)

    def _start_once(self, ready_timeout_s: float) -> None:
        if not self.exe.is_file():
            raise EngineError(f"Engine binary not found: {self.exe}")
        self.internal_port = self._pick_free_port()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_fp = self.log_path.open("a", encoding="utf-8")

        env = dict(os.environ)
        env.update(self.env_extra)
        extra_paths: list[str] = []
        for d in self.lib_dirs:
            p = Path(d)
            rp = p if p.is_absolute() else (self.wizza_root / p).resolve()
            if rp.is_dir():
                extra_paths.append(str(rp))
        if extra_paths:
            env["PATH"] = os.pathsep.join(extra_paths) + os.pathsep + env.get("PATH", "")

        if sys.platform.startswith("linux"):
            # Use the exact .so set installed beside this worker, even after relocation.
            dirs = [str(self.exe.resolve().parent), *extra_paths]
            if env.get("LD_LIBRARY_PATH"):
                dirs.append(env["LD_LIBRARY_PATH"])
            env["LD_LIBRARY_PATH"] = os.pathsep.join(dirs)
        resolved_args = self._resolve_args()
        if self._active_ctx < self.max_context:
            resolved_args[resolved_args.index("-c") + 1] = str(self._active_ctx)
        cmd = [
            str(self.exe),
            "--host", "127.0.0.1",
            "--port", str(self.internal_port),
            *resolved_args,
        ]
        if not self._muse:
            print(f"[wizza-gguf] Launching Universal GGUF runtime ({self.exe.name}, {len(resolved_args)} precision args)", flush=True)
            kv_lbl = resolved_args[resolved_args.index("-ctk") + 1].upper() if ("-ctk" in resolved_args and resolved_args.index("-ctk") + 1 < len(resolved_args)) else "Q8_0"
            has_md = ("-md" in resolved_args) or ("--model-draft" in resolved_args)
            ngl_v = resolved_args[resolved_args.index("-ngl") + 1] if ("-ngl" in resolved_args and resolved_args.index("-ngl") + 1 < len(resolved_args)) else "99"
            if "--moe-cache-fit" in resolved_args or "--moe-cache-mib" in resolved_args:
                b1_msg = "[wizza] boot 1/4  sizing In-Graph GPU MoE cache & loading weights into VRAM ..."
            elif "--no-host" in resolved_args:
                b1_msg = f"[wizza] boot 1/4  loading Surgical GPU layers, {kv_lbl} KV & AVX-512 CPU_REPACK ..."
            elif ngl_v == "auto":
                b1_msg = f"[wizza] boot 1/4  auto-fitting max GPU layers & {kv_lbl} KV into VRAM (Zero-OOM) ..."
            elif has_md:
                b1_msg = f"[wizza] boot 1/4  loading 100% Full-GPU layers, {kv_lbl} KV & speculative drafter into VRAM ..."
            else:
                b1_msg = f"[wizza] boot 1/4  loading 100% Full-GPU layers & {kv_lbl} KV into VRAM ..."
            print(b1_msg, flush=True)
        creation = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(self.cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            creationflags=creation,
        )
        self._log_thr = threading.Thread(target=self._pump_logs, name="wizza-llamacpp-log", daemon=True)
        self._log_thr.start()

        deadline = time.monotonic() + max(30.0, ready_timeout_s)
        health_url = f"http://127.0.0.1:{self.internal_port}/health"
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise EngineError(f"{self.exe.name} exited early with code {self.proc.returncode}")
            try:
                with self._opener.open(health_url, timeout=2.0) as resp:
                    if resp.status == 200:
                        if self.cfg.get("desktop_context") or (self._muse and self.cfg.get("muse_context")):
                            url = f"http://127.0.0.1:{self.internal_port}/props"
                            with self._opener.open(url, timeout=5) as props:
                                actual = json.load(props).get("default_generation_settings", {}).get("n_ctx")
                            if actual != self._active_ctx:
                                raise EngineError(f"Requested {self._active_ctx} tokens, worker reported {actual}")
                        return
            except EngineError:
                self.stop()
                raise
            except Exception:
                pass
            time.sleep(0.5)
        self.stop()
        raise EngineError(f"Timed out waiting for {self.exe.name} readiness after {ready_timeout_s:.0f}s")

    def stop(self) -> None:
        self.loaded = False
        if self.proc is not None:
            try:
                if self.proc.poll() is None:
                    self.proc.terminate()
                    try:
                        self.proc.wait(timeout=8.0)
                    except subprocess.TimeoutExpired:
                        self.proc.kill()
                        self.proc.wait(timeout=5.0)
            except Exception:
                pass
            self.proc = None
        if self._log_fp is not None:
            try:
                self._log_fp.close()
            except Exception:
                pass
            self._log_fp = None

    def model_state_snapshot(self) -> dict[str, Any]:
        with self._state_lock:
            snap = dict(self._live)
            snap["requests"] = list(self._requests_hist)
            return snap

    def telemetry_overlay(self) -> dict[str, Any]:
        with self._state_lock:
            med = round(statistics.median(self._decode_hist), 2) if self._decode_hist else 0.0
            peak = round(max(self._decode_hist), 2) if self._decode_hist else 0.0
            peak_pf = round(max(self._prefill_hist), 1) if self._prefill_hist else 0.0
            tot_cache_mib = self._moe_cache_mib + self._moe_compute_cache_mib
            cache_gib = round(tot_cache_mib / 1024.0, 2) if tot_cache_mib > 0 else 0.0
            kv_gib = round(self._kv_mib / 1024.0, 2) if self._kv_mib > 0 else 0.22
            result = {
                "requests_total": self._requests_total,
                "last_decode_tok_s": self._last_decode_tps,
                "median_decode_tok_s": med,
                "peak_decode_tok_s": peak,
                "last_prefill_tok_s": self._last_prefill_tps,
                "peak_prefill_tok_s": peak_pf,
                "last_prompt_tokens": self._last_prompt_tokens,
                "last_reused_tokens": self._last_reused_tokens,
                "last_decode_tokens": self._last_decode_tokens,
                "last_draft_accepted": self._last_draft_accepted,
                "last_draft_offered": self._last_draft_offered,
                "last_draft_accept_pct": self._last_draft_accept_pct,
                "kv_cells_active": self._active_ctx,
                "kv_cells_max": self.max_context,
                "kv_gib": kv_gib,
                "kv_max_gib": kv_gib,
                "expert_host_gib": self._host_expert_mib / 1024 if self._host_expert_mib is not None else None,
                "expert_slots_total": 28,
                "expert_slots_active": 28 if self._moe_cache_mib > 0 else 0,
                "expert_cache_gib": cache_gib,
                "mtp_format": "Wizza-Q4 MTP (Q4_K + IQ4_NL) + N-Gram" if self._has_mtp else "In-Graph MoE Cache + N-Gram (100% Lossless)",
                "mtp_vram_mib": 510 if self._has_mtp else 0,
                "mtp_draft_vocab": 262144 if self._has_mtp else 0,
                "mtp_head_mib": 432.0 if self._has_mtp else 0.0,
                "prompt_kernels_line": f"CUDA FlashAttn + In-Graph GPU MoE Cache ({cache_gib:.2f} GiB) + Pinned DMA",
                "drafter": str(self.cfg.get("drafter_label") or "In-Graph GPU MoE Cache + Pinned DMA + N-Gram"),
                "recent_requests": list(self._recent_requests),
                "recent_logs": list(self._recent_logs),
            }
            if self.cfg.get("family") == "nemochonk" and any("draft-dflash2" in v.split(",") for v in self.args):
                result.update(mtp_format=result["drafter"], mtp_vram_mib=0,
                              mtp_draft_vocab=262144, mtp_head_mib=0.0)
            if self._muse:
                result.update(expert_slots_total=0, expert_slots_active=0, expert_cache_gib=0.0,
                              mtp_format="", mtp_vram_mib=0, mtp_draft_vocab=0, mtp_head_mib=0.0,
                              prompt_kernels_line=dense_label(self.cfg), drafter=draft_label(self.cfg))
            return result

    def chat_stream(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int,
        sampling: dict[str, Any],
        tools: list[dict[str, Any]] | None = None,
        reasoning_effort: Any = None,
        enable_thinking: Any = None,
        stops: list[str] | None = None,
        requested_thinking_budget: int | None = None,
        cancel_ev: threading.Event | None = None,
    ) -> Iterator[tuple[str, Any]]:
        if not self.loaded:
            raise EngineError("Backend engine is not loaded")

        norm_msgs: list[dict[str, Any]] = []
        for m in messages:
            if not isinstance(m, dict):
                continue
            nm = dict(m)
            if isinstance(nm.get("tool_calls"), list):
                fixed_tcs = []
                for tc in nm["tool_calls"]:
                    if not isinstance(tc, dict):
                        continue
                    tc2 = dict(tc)
                    fn = dict(tc2.get("function") or {})
                    if not isinstance(fn.get("arguments"), str):
                        fn["arguments"] = json.dumps(fn.get("arguments") or {}, ensure_ascii=False)
                    tc2["function"] = fn
                    fixed_tcs.append(tc2)
                nm["tool_calls"] = fixed_tcs
            norm_msgs.append(nm)

        payload: dict[str, Any] = {
            "model": str(self.cfg.get("model_name") or "wizza/mistral5-nano"),
            "messages": norm_msgs,
            "max_tokens": max(1, min(int(max_tokens), self.max_context)),
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        for k in ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "seed"):
            if k in sampling and sampling[k] is not None:
                payload[k] = sampling[k]
        if "repetition_penalty" in sampling and sampling["repetition_penalty"] is not None:
            payload["repeat_penalty"] = sampling["repetition_penalty"]
        if tools:
            payload["tools"] = tools
        if stops:
            payload["stop"] = stops

        family = str(self.cfg.get("family") or "").lower()
        eff_raw = str(reasoning_effort).strip().lower() if reasoning_effort is not None else ""
        disable_think = (enable_thinking is False) or eff_raw in ("none", "off", "0", "false")
        if family == "nemochonk":
            eff_map = {"low": "low", "medium": "high", "high": "high", "max": "max"}
            tmpl_eff = eff_map.get(eff_raw, "low")
            payload["chat_template_kwargs"] = {"reasoning_effort": tmpl_eff}
            if disable_think:
                payload["reasoning_budget"] = 0
        elif family == "muse-glimmer":
            eff_map = {
                "none": "low", "off": "low", "0": "low", "false": "low",
                "low": "low", "medium": "medium", "high": "high", "max": "xhigh", "xhigh": "xhigh",
            }
            tmpl_eff = "low" if disable_think else eff_map.get(eff_raw, "low")
            payload["chat_template_kwargs"] = {"reasoning_effort": tmpl_eff}
            if disable_think:
                payload["reasoning_budget"] = 0
                # Muse has no "off" template level. A non-empty assistant prefill
                # opens its user-facing channel. Keep the original history for tools,
                # caller-supplied continuations, and requests with reasoning enabled.
                if (
                    self.cfg.get("direct_answer_prefill") is True
                    and not tools and norm_msgs and norm_msgs[-1].get("role") == "user"
                    # The assistant prefix can echo the prompt in Thai.
                    # Use only for plain English/ASCII text, never tool transcripts.
                    and all(
                        m.get("role") in ("system", "developer", "user", "assistant")
                        and not m.get("tool_calls")
                        and isinstance(m.get("content"), str) and m["content"].isascii()
                        for m in norm_msgs
                    )
                ):
                    payload["messages"] = [*norm_msgs, {"role": "assistant", "content": "\n"}]
        else:
            if reasoning_effort is not None:
                payload["reasoning_effort"] = reasoning_effort
            if disable_think:
                payload["reasoning_budget"] = 0

        if requested_thinking_budget and not disable_think and payload.get("reasoning_budget") != 0:
            payload["reasoning_budget"] = min(max_tokens, requested_thinking_budget)
        if self._muse:
            # Internal SSE progress keeps long prefills visible and the connection active.
            payload["return_progress"] = True
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        with self._gen_lock:
            t_start = time.perf_counter()
            if self._muse_policy:
                self._muse_policy.before_request(self, body, norm_msgs)
            self._ensure_muse_context(body, payload["max_tokens"])
            req = urllib.request.Request(
                f"http://127.0.0.1:{self.internal_port}/v1/chat/completions",
                data=body, headers={"Content-Type": "application/json"}, method="POST")
            self._gen_id += 1
            gid = self._gen_id
            if "temperature" in payload and payload["temperature"] is not None:
                temp_val = float(payload["temperature"])
                samp_parts = [f"temp={temp_val:g}" + (" (greedy)" if temp_val <= 0.0 else "")]
            else:
                temp_val = 0.8
                samp_parts = ["temp=default(0.8)"]
            if temp_val > 0.0:
                if payload.get("top_p") is not None:
                    samp_parts.append(f"top_p={float(payload['top_p']):g}")
                if payload.get("top_k") is not None:
                    samp_parts.append(f"top_k={int(payload['top_k'])}")
            draft_lbl = draft_label(self.cfg) if self._muse else str(self.cfg.get("drafter_label") or "In-Graph MoE Cache + N-Gram")
            print(
                f"[wizza] {time.strftime('%H:%M:%S')}  REQ     msgs={len(norm_msgs)}  max_new={payload['max_tokens']}  "
                f"{' '.join(samp_parts)}  drafter={draft_lbl}",
                flush=True,
            )
            t_first: float | None = None
            gen_cnt = 0
            reasoning_cnt = 0
            prompt_tok = 0
            prompt_read_n: int | None = None
            comp_tok = 0
            cached_tok = 0
            pf_tps = 0.0
            dec_tps = 0.0
            pf_ms = 0.0
            draft_acc = 0
            draft_off = 0
            finish_reason = "stop"
            tool_calls_map: dict[int, dict[str, Any]] = {}
            meta_emitted = False

            with self._state_lock:
                self._live.update(
                    state="reading",
                    phase="prefill",
                    gen=gid,
                    generated=0,
                    elapsed_s=0.0,
                    tok_s=None,
                    max_tokens=payload["max_tokens"],
                    prompt_total=0, prompt_tokens=0, prompt_read=0, reused=0,
                    prefill_tok_s_mean=0.0,
                )

            try:
                with self._opener.open(req, timeout=600.0) as resp:
                    for raw in resp:
                        if cancel_ev is not None and cancel_ev.is_set():
                            break
                        line = raw.decode("utf-8", errors="replace").strip()
                        if not line or not line.startswith("data:"):
                            continue
                        data_s = line[5:].strip()
                        if data_s == "[DONE]":
                            break
                        try:
                            obj = json.loads(data_s)
                        except Exception:
                            continue

                        progress = obj.get("prompt_progress")
                        if self._muse and isinstance(progress, dict):
                            prompt_tok = int(progress.get("total") or 0)
                            done = int(progress.get("processed") or 0)
                            cached_tok = int(progress.get("cache") or 0)
                            ms = float(progress.get("time_ms") or 0)
                            rate = max(0, done - cached_tok) * 1000 / ms if ms > 0 else 0.0
                            with self._state_lock:
                                self._live.update(prompt_total=prompt_tok, prompt_tokens=prompt_tok,
                                                  prompt_read=done, reused=cached_tok,
                                                  elapsed_s=round(time.perf_counter() - t_start, 2),
                                                  prefill_tok_s_mean=round(rate, 1))
                            # Progress frames have no generated token. Do not forward role-only deltas.
                            continue
                        if isinstance(obj.get("usage"), dict):
                            u = obj["usage"]
                            prompt_tok = int(u.get("prompt_tokens") or prompt_tok)
                            comp_tok = int(u.get("completion_tokens") or comp_tok)
                            pd = u.get("prompt_tokens_details") or {}
                            if isinstance(pd, dict) and pd.get("cached_tokens"):
                                cached_tok = int(pd["cached_tokens"])
                        if isinstance(obj.get("timings"), dict):
                            tm = obj["timings"]
                            if tm.get("prompt_n") is not None:
                                prompt_read_n = int(tm["prompt_n"])
                            if tm.get("cache_n") is not None:
                                cached_tok = int(tm["cache_n"])
                            if tm.get("predicted_n"):
                                comp_tok = int(tm["predicted_n"])
                            if tm.get("prompt_ms"):
                                pf_ms = float(tm["prompt_ms"])
                            if tm.get("prompt_per_second"):
                                pf_tps = float(tm["prompt_per_second"])
                            if tm.get("predicted_per_second"):
                                dec_tps = float(tm["predicted_per_second"])
                            if tm.get("draft_n_accepted") is not None:
                                draft_acc = int(tm["draft_n_accepted"])
                            if tm.get("draft_n") is not None:
                                draft_off = int(tm["draft_n"])

                        choices = obj.get("choices") or []
                        if not choices:
                            continue
                        ch0 = choices[0]
                        if ch0.get("finish_reason"):
                            finish_reason = str(ch0["finish_reason"])
                        delta = ch0.get("delta") or {}

                        if not meta_emitted:
                            meta_emitted = True
                            yield ("meta", {"prompt_tokens": prompt_tok, "thinking_on": not disable_think})

                        rc = delta.get("reasoning_content")
                        if rc:
                            now = time.perf_counter()
                            if t_first is None:
                                t_first = now
                            gen_cnt += 1
                            reasoning_cnt += 1
                            dt = now - t_first
                            cur_tps = round((gen_cnt - 1) / dt, 2) if gen_cnt > 1 and dt > 0.005 else None
                            with self._state_lock:
                                self._live.update(state="generating", phase="decode", generated=gen_cnt, elapsed_s=round(now - t_start, 2), tok_s=cur_tps)
                            yield ("reasoning", str(rc))

                        ct = delta.get("content")
                        if ct:
                            now = time.perf_counter()
                            if t_first is None:
                                t_first = now
                            gen_cnt += 1
                            dt = now - t_first
                            cur_tps = round((gen_cnt - 1) / dt, 2) if gen_cnt > 1 and dt > 0.005 else None
                            with self._state_lock:
                                self._live.update(state="generating", phase="decode", generated=gen_cnt, elapsed_s=round(now - t_start, 2), tok_s=cur_tps)
                            yield ("content", str(ct))

                        if isinstance(delta.get("tool_calls"), list):
                            for tc in delta["tool_calls"]:
                                idx = int(tc.get("index") or 0)
                                entry = tool_calls_map.setdefault(
                                    idx,
                                    {
                                        "index": idx,
                                        "id": tc.get("id") or f"call_wizza_{gid}_{idx}",
                                        "type": "function",
                                        "function": {"name": "", "arguments": ""},
                                    },
                                )
                                if tc.get("id"):
                                    entry["id"] = tc["id"]
                                fn = tc.get("function") or {}
                                if fn.get("name"):
                                    entry["function"]["name"] += str(fn["name"])
                                if fn.get("arguments"):
                                    entry["function"]["arguments"] += str(fn["arguments"])
            except urllib.error.HTTPError as he:
                raw_body = he.read().decode("utf-8", errors="replace")
                msg = raw_body[:300]
                err_type = "invalid_request_error" if 400 <= he.code < 500 else "server_error"
                err_code: str | None = None
                try:
                    jerr = json.loads(raw_body)
                    eo = jerr.get("error") if isinstance(jerr, dict) else None
                    if isinstance(eo, dict):
                        msg = str(eo.get("message") or msg)
                        bt = str(eo.get("type") or "").lower()
                        if "exceed_context_size" in bt or "exceeds the available context size" in msg.lower():
                            err_code = "context_length_exceeded"
                            msg = f"This model's maximum context length is {self.max_context} tokens. {msg}"
                    elif isinstance(eo, str):
                        msg = eo
                except Exception:
                    if "exceeds the available context size" in msg.lower():
                        err_code = "context_length_exceeded"
                raise EngineError(
                    msg,
                    status_code=he.code,
                    error_type=err_type,
                    error_code=err_code,
                ) from he
            finally:
                total_s = round(time.perf_counter() - t_start, 2)
                out_n = comp_tok or gen_cnt
                if dec_tps <= 0.0 and t_first is not None and out_n > 1:
                    dec_dt = time.perf_counter() - t_first
                    if dec_dt > 0.005:
                        dec_tps = round((out_n - 1) / dec_dt, 2)
                dec_tps = round(dec_tps, 2)
                pf_tps = round(pf_tps, 1)
                ttft_ms = round((t_first - t_start) * 1000.0, 1) if t_first is not None else round(pf_ms, 1)
                draft_pct = round(100.0 * draft_acc / draft_off, 1) if draft_off > 0 else 0.0
                if out_n > 0:
                    pf_str = f"  prefill={pf_tps:.1f} tok/s" if pf_tps > 0 else ""
                    acc_str = f"  draft={draft_acc}/{draft_off} ({draft_pct:.0f}%)" if draft_off > 0 else ""
                    print(
                        f"[wizza] {time.strftime('%H:%M:%S')}  DONE    gen={out_n} tok  "
                        f"decode={dec_tps:.1f} tok/s{pf_str}  TTFT={ttft_ms:.0f} ms{acc_str}  ({finish_reason})",
                        flush=True,
                    )
                prompt_read = prompt_read_n if prompt_read_n is not None else max(0, prompt_tok - cached_tok)
                prompt_total = max(prompt_tok, prompt_read + cached_tok)
                rec = {
                    "time": time.strftime("%H:%M:%S"),
                    "gen": gid,
                    "finish": finish_reason,
                    "prompt_total": prompt_total,
                    "prompt_tokens": prompt_total,
                    "reused": cached_tok,
                    "prompt_read": prompt_read,
                    "prompt_ms": round(pf_ms, 1),
                    "output_tokens": out_n,
                    "first_engine_token_s": round((t_first - t_start), 3) if t_first else total_s,
                    "decode_tok_s": dec_tps,
                    "duration_s": total_s,
                    "reasoning_recoveries": 0,
                }
                with self._state_lock:
                    self._requests_total += 1
                    self._last_decode_tps = dec_tps
                    self._last_prefill_tps = pf_tps
                    self._last_prompt_tokens = prompt_total
                    self._last_reused_tokens = cached_tok
                    self._last_decode_tokens = out_n
                    self._last_draft_accepted = draft_acc
                    self._last_draft_offered = draft_off
                    self._last_draft_accept_pct = draft_pct
                    if dec_tps > 0 and out_n >= 4:
                        self._decode_hist.append(dec_tps)
                    if pf_tps > 0 and prompt_read >= 8:
                        self._prefill_hist.append(pf_tps)
                    self._requests_hist.appendleft(rec)
                    self._recent_requests.append({
                        "ts": rec["time"],
                        "prompt": prompt_total,
                        "reused": cached_tok,
                        "prefill_ms": round(pf_ms, 1),
                        "prefill_tok_s": pf_tps,
                        "generated": out_n,
                        "decode_ms": round(total_s * 1000.0, 1),
                        "decode_tok_s": dec_tps,
                        "draft_pct": draft_pct,
                    })
                    self._live.update(state="idle", phase=None, tok_s=None)

            tool_calls = [tool_calls_map[k] for k in sorted(tool_calls_map)]
            if tool_calls and finish_reason == "stop":
                finish_reason = "tool_calls"
            yield (
                "done",
                {
                    "finish_reason": finish_reason,
                    "prompt_tokens": prompt_total,
                    "completion_tokens": comp_tok or gen_cnt,
                    "cached_tokens": cached_tok,
                    "reasoning_tokens": reasoning_cnt,
                    "reasoning_recoveries": 0,
                    "tool_calls": tool_calls,
                },
            )
