"""
WIZZA ENGINE v2.5.22 | STANDALONE HYPERCORE GATEWAY & STUDIO SERVER
================================================================
100% Pure Wizza Python Server (stdlib + regex + jinja2).
Zero dependency on external control packages or AppData runtimes.

Endpoints:
  - OpenAI    : GET /v1/models, POST /v1/chat/completions, POST /v1/completions, POST /v1/responses
  - Anthropic : POST /v1/messages (Claude Code compatible: streaming, thinking, tools)
  - Wizza API : GET /health, GET /metrics, GET /api/wizza/telemetry, GET /api/wizza/architecture,
                GET|POST /api/wizza/benchmark, GET / & /wizza-assets/* (Web Chat Studio)
"""
from __future__ import annotations

import argparse
import atexit
import collections
import ctypes
import json
import os
import queue
import re
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

WIZZA_ROOT = Path(__file__).resolve().parents[1]
SERVER_DIR = Path(__file__).resolve().parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

import wizza_vision
from wizza_amd import WizzaAmdTelemetry
from wizza_autotune import AutoTuneReport, auto_tune_config
from wizza_console import console_plan, dense_label, draft_label, option, placement
from wizza_engine import EngineError, WizzaEngineBridge, WizzaLlamaCppBridge, WizzaLogParser, WizzaNvml, WizzaWinSys
from wizza_router import build_auto_config, refresh_qwen4_recipe
from wizza_phases import PhaseMeter, language
from wizza_tokenizer import StreamUtf8Decoder, WizzaTokenizer, parse_qwen4_tool_calls

WEB_DIR = WIZZA_ROOT / "web"
BENCH_FILE = WIZZA_ROOT / "benchmarks" / "latest-benchmark.json"
_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
}

ARCHITECTURE_SPEC = {
    "engine": "WIZZA ENGINE",
    "codename": "HYPERCORE v2.3",
    "target_model": "Qwen4-35B-A3B (IQ4_XS + Q5_1 Exact PLE + Adaptive Hybrid MTP/DFlash2)",
    "model_params": {
        "total_parameters": "35B (Mixture-of-Experts + Per-Layer N-Gram Embedding)",
        "active_parameters": "3.0B active per token",
        "layers": "40 Hybrid Trunk Layers (10 QSA Sparse Attention + 30 GDN Gated DeltaNet) + Hybrid Auto-Drafter",
        "routed_experts": "10,240 trunk experts (256/layer, top-8 routed) + 2MB Large-Page Expert Arena",
        "native_context": "262,144 tokens configured (1M architectural ceiling)",
        "vocab_size": "248,320 verifier vocab / 72,058 Multilingual + Code Q4_0 shared draft head",
    },
    "pillars": [
        {
            "id": "P1",
            "code": "Hybrid Auto-Drafter",
            "title": "Adaptive Script-Aware Speculation (MTP + DFlash2)",
            "detail": "Dynamically dispatches multilingual and non-Latin script prompts to HyperMTP while routing code, JSON, math, and Latin workloads to RadixArk DFlash2 Q4 (block-input taps, 79.2 MiB Q4_0 draft head) with exact Leviathan rejection sampling.",
            "gain": "Up to 369 tok/s JSON · 283 tok/s Python",
        },
        {
            "id": "P2",
            "code": "Zero-Stall Overlap",
            "title": "Async Early DFlash2 Launch",
            "detail": "Launches DFlash2 on a dedicated high-priority CUDA stream immediately after verify sync, overlapping speculative drafting with KV/GDN commit, token emission, and background cache adaptation.",
            "gain": "-0.3 to -0.5 ms/window",
        },
        {
            "id": "P3",
            "code": "Tensor-Core Prefill",
            "title": "Single-Chunk 16K + Chunked GDN-TC & Two-Pass QSA",
            "detail": "Combines bit-exact shared hyper-connection scratch (WIZZA_PF_HC_REGION) with 95% VRAM cache lending to ingest 16,384 tokens in a single pass, accelerated by Tensor-Core chunked GDN recurrence and exact two-pass QSA block scoring.",
            "gain": "5,330–5,590 tok/s @ 16K · 3.0s TTFT",
        },
        {
            "id": "P4",
            "code": "Smart Auto-Tuner",
            "title": "Zero-Config Adaptive Hardware Allocator",
            "detail": "Probes NVIDIA GPU architecture (sm_75–sm_121 including RTX 20/30/40/50, A100, H100/H200, B100/B200, and DGX Spark GB10 128 GB UMA), VRAM/UMA tier (8 GB–180 GB), PCIe 5.0 links, multi-GPU peer caches, system RAM, and x86/ARM64 Grace CPU topology before boot.",
            "gain": "Plug-and-play · 8 GB to 180 GB & DGX Spark",
        },
        {
            "id": "P5",
            "code": "Windows 2MB Arena",
            "title": "Contiguous Chunked 2MB Large Pages",
            "detail": "Maps up to ~90% of the 17.8 GiB host MoE expert arena onto 2MB physical large pages via VirtualAlloc2 placeholder + 64 MiB SEC_LARGE_PAGES views, eliminating TLB thrash on high-bandwidth DDR5.",
            "gain": "+40% CPU DDR5 expert bandwidth",
        },
        {
            "id": "P6",
            "code": "On-Device Hit Plan",
            "title": "Rank-Protected Routing + DeviceHits",
            "detail": "Protects top-2 primary experts (100% unbiased logits) while boosting resident ranks 2–7 to sustain 93–97% GPU hit rate, enabling zero-spin on-device hit planning (--pcie-frac 0).",
            "gain": "-2.0 ms/window · 95% GPU hit",
        },
        {
            "id": "P7",
            "code": "Multi-Series Kernels",
            "title": "NVIDIA sm_75–sm_121 CUDA + AVX-512 / ARM64 Grace",
            "detail": "Single fat binary shipping native CUDA cubins across Turing (RTX 20), Ampere (RTX 30 / A100), Ada (RTX 40), Hopper (H100 / H200), Blackwell (B100 / B200 / RTX 50), and DGX Spark GB10 (sm_121 + PTX forward-compatibility) paired with AVX2/AVX-512 VNNI and ARM64 Grace host support.",
            "gain": "7 NVIDIA generations + DGX Spark GB10",
        },
        {
            "id": "P8",
            "code": "Elastic Context",
            "title": "Dynamic INT8 / Q4_0 K/V + Mapped Q5_1 PLE",
            "detail": "Elastic K/V cache initializes at 16K cells and dynamically scales up to 262,144 tokens by trading expert slots on demand with automatic post-request trimming, paired with memory-mapped or RAM-locked Q5_1 per-layer n-gram embeddings.",
            "gain": "Up to 262K context · Auto-Trim",
        },
        {
            "id": "P9",
            "code": "Reasoning Guard",
            "title": "3-Layer Loop Recovery & Model-Card Sampling",
            "detail": "Detects degenerate reasoning loops in real time via n-gram repetition, sliding-window, and structural checks (0% false positives on long coding sessions), closing runaway thinking cleanly while enforcing Qwen4 model-card sampling defaults.",
            "gain": "0% FP · Halts 43K loops at 1.5K tok",
        },
        {
            "id": "P10",
            "code": "Standalone Gateway",
            "title": "Pure Wizza OpenAI / Anthropic API & Studio",
            "detail": "Zero-dependency Python gateway featuring native BPE tokenizer, Qwen4 Jinja2 chat template, OpenAI & Anthropic SSE streaming, ctypes NVML telemetry, Web Chat Studio, and TrueColor Green–Lime live console.",
            "gain": "100% Pure Wizza · Zero external deps",
        },
    ],
    "baselines": {
        "v1_baseline_mean_tok_s": 106.35,
        "v2_lossless_mean_tok_s": 120.95,
        "v2_hyper_mean_tok_s": 137.26,
        "v2_turbo_mean_tok_s": 142.06,
        "v2_turbo_prefill_16k_tok_s": 5332.0,
        "v2_turbo_prefill_16k_ttft_s": 3.08,
    },
}


# ---------------------------------------------------------------------------
# 24-bit TrueColor RGB Green -> Neon Lime Console Styling
# ---------------------------------------------------------------------------
def _enable_win_ansi() -> bool:
    if sys.platform != "win32":
        return True
    try:
        k32 = ctypes.windll.kernel32
        # Only configure output. Leave the user's QuickEdit preference intact.
        ok = False
        for std_id in (-11, -12):
            h = k32.GetStdHandle(std_id)
            if not h or h == ctypes.c_void_p(-1).value:
                continue
            mode = ctypes.c_uint32()
            if k32.GetConsoleMode(h, ctypes.byref(mode)):
                if k32.SetConsoleMode(h, mode.value | 0x0004):
                    ok = True
        return ok
    except Exception:
        return False


def _rgb(r: int, g: int, b: int, bold: bool = False) -> str:
    return f"\x1b[{'1;' if bold else ''}38;2;{r};{g};{b}m"


def _lerp_rgb(c0: tuple[int, int, int], c1: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    return (
        int(c0[0] + (c1[0] - c0[0]) * t + 0.5),
        int(c0[1] + (c1[1] - c0[1]) * t + 0.5),
        int(c0[2] + (c1[2] - c0[2]) * t + 0.5),
    )


def _grad_text(
    text: str,
    stops: tuple[tuple[int, int, int], ...] = ((0, 200, 95), (85, 245, 45), (205, 255, 25)),
    bold: bool = False,
) -> str:
    n = len(text)
    if n == 0:
        return ""
    if n == 1:
        r, g, b = stops[0]
        return f"{_rgb(r, g, b, bold)}{text}\x1b[0m"
    segs = len(stops) - 1
    out: list[str] = []
    denom = float(max(1, n - 1))
    for i, ch in enumerate(text):
        if ch == " ":
            out.append(" ")
            continue
        pos = (i / denom) * segs
        idx = min(segs - 1, int(pos))
        r, g, b = _lerp_rgb(stops[idx], stops[idx + 1], pos - idx)
        out.append(f"{_rgb(r, g, b, bold)}{ch}")
    out.append("\x1b[0m")
    return "".join(out)


import wizza_native_display as display


class _WizzaConsoleStream:
    """Colorizes live Wizza HyperCore console output in TrueColor Green-Lime."""

    _RE_WIZZA_TAG = re.compile(r"(\[wizza(?:-hypercore|-gguf|-ctl)?\])")
    _RE_TIME = re.compile(r"(\b\d{2}:\d{2}:\d{2}\b)")
    _RE_BOOT = re.compile(r"(\bboot\s+\d/\d\b)")
    _RE_URL = re.compile(r"(https?://[^\s,)\]]+)")
    _RE_TPS = re.compile(r"(\b\d+(?:\.\d+)?\s*(?:tok/s|t/s)\b)")
    _RE_HIT = re.compile(r"(\b\d+(?:\.\d+)?%\s*hit\b)")
    _RE_THERM = re.compile(r"(\b\d+(?:\.\d+)?(?:°C|W)(?=\s|$|\|))")
    _RE_SIZE = re.compile(r"(\b\d[\d,]*(?:\.\d+)?\s*(?:GiB|MiB|GB/s|GiB/s|MB/s|ms)\b)")
    _RE_BADGE_LIME = re.compile(r"\b(DONE|ONLINE|READY|BENCH|AUTOTUNE|TUNE|BOOT|LOAD)\b")
    _RE_BADGE_MINT = re.compile(r"\b(REQ|GEN|DRAFT|ROUTER|LIVE|PREFILL|POST|GET|STUDIO|API|MODEL|MEMORY|ENGINE|DENSE|LOGS|KV|CACHE|GRAPH|MOE)\b")
    _RE_BADGE_AMBER = re.compile(r"\b(RECOVER)\b")
    _RE_TECH = re.compile(
        r"\b(Dense v2|DFlash2(?:\s+Q4)?|DFlash-2(?:\s+Q4_0)?|HyperMTP|MTP(?:\s+\(Thai\))?|DeviceHits|AVX-512|sm_\d+|"
        r"2MB\s+Large\s+Pages|INT8|BF16|F16|Q8_0|Q6_K|Q4_K_M|Q4_K|Q4_0|IQ4_XS|IQ4_NL|IQ2_XXS|IQ2_XS|IQ2_S|IQ2_M|K8V4|GDN-TC|"
        r"In-Graph(?:\s+GPU)?\s+MoE\s+Cache|GPU\s+MoE\s+Cache|Pinned\s+DMA|CUDA_Host|CPU_REPACK|"
        r"FlashAttn|N-Gram|Universal\s+GGUF|CUDA|PCIe\s+\d\.\d\s+x\d+|R4|"
        r"Turing|Ampere|Ada\s+Lovelace|Hopper|Blackwell(?:\s+GB10)?|DGX\s+Spark|"
        r"RTX\s+\d{4}(?:\s+(?:Ti|SUPER))?|A100|H100|H200|B100|B200|GB10|GB200)\b"
    )
    _RE_DONE = re.compile(
        r"(\bdone:|\bready:|\bexperts loaded:|\bdense weights ready:|\bGPU MoE cache filled:|"
        r"\bGPU MoE cache ready:|\bElastic INT8 K/V ready:|\bCUDA FlashAttn \+ (?:Q8_0|BF16|Q4_0|F16) K/V ready:|"
        r"\bDFlash-2 drafter ready:|\bmodel ready:)"
    )
    _RE_WARN = re.compile(r"(\bWARNING:|\bWARN\b:?|\bHTTP\s+4\d\d\b)")
    _RE_ERR = re.compile(r"(\bERROR\b:?|\bERR\b|\bFAILED\b|\bTraceback\b|\bHTTP\s+5\d\d\b)")

    _TAG_WIZZA_GRAD = _grad_text("[wizza]", ((0, 215, 100), (140, 255, 45), (210, 255, 30)), bold=True)
    _TAG_HC_GRAD = _grad_text("[wizza-hypercore]", ((0, 195, 110), (105, 250, 50), (215, 255, 35)), bold=True)
    _TAG_GGUF_GRAD = _grad_text("[wizza-gguf]", ((0, 205, 130), (95, 250, 65), (205, 255, 35)), bold=True)

    def __init__(self, wrapped, use_color: bool, async_mode: bool = False) -> None:
        self._raw = wrapped
        self._color = use_color
        self._buf = ""
        self._lock = threading.Lock()
        self._async = async_mode
        self._q: queue.Queue[str | None] | None = None
        self._writer_thr: threading.Thread | None = None
        if self._async:
            self._q = queue.Queue(maxsize=1024)
            self._writer_thr = threading.Thread(target=self._writer_loop, name="wizza-console", daemon=True)
            self._writer_thr.start()
            atexit.register(self._drain_on_exit)

    def _writer_loop(self) -> None:
        assert self._q is not None
        while True:
            item = self._q.get()
            if item is None:
                return
            try:
                self._raw.write(item)
                if self._q.empty():
                    self._raw.flush()
            except Exception:
                pass

    def _emit_styled(self, text: str) -> None:
        if not self._async or self._q is None:
            self._raw.write(text)
            return
        try:
            self._q.put_nowait(text)
        except queue.Full:
            # Terminal paused/frozen (e.g. Pause/Break or Mark): drop oldest line, NEVER block HTTP/model!
            try:
                self._q.get_nowait()
            except queue.Empty:
                pass
            try:
                self._q.put_nowait(text)
            except queue.Full:
                pass

    def _drain_on_exit(self) -> None:
        if not self._async or self._q is None or self._writer_thr is None:
            return
        try:
            self.flush()
            self._q.put_nowait(None)
            self._writer_thr.join(timeout=0.5)
        except Exception:
            pass

    def _style_line(self, line: str) -> str:
        if not self._color or "\x1b[" in line:
            return line
        if self._RE_ERR.search(line):
            line = self._RE_WIZZA_TAG.sub("\x1b[1;38;2;255;85;85m\\1\x1b[0m", line)
            return self._RE_ERR.sub("\x1b[1;38;2;255;85;85m\\1\x1b[0m", line)
        if self._RE_WARN.search(line):
            line = self._RE_WIZZA_TAG.sub("\x1b[1;38;2;255;215;60m\\1\x1b[0m", line)
            return self._RE_WARN.sub("\x1b[1;38;2;255;215;60m\\1\x1b[0m", line)
        line = self._RE_WIZZA_TAG.sub(
            lambda m: (
                self._TAG_HC_GRAD if "hypercore" in m.group(1)
                else (self._TAG_GGUF_GRAD if "gguf" in m.group(1) else self._TAG_WIZZA_GRAD)
            ),
            line,
        )
        line = self._RE_URL.sub("\x1b[1;38;2;120;255;165m\\1\x1b[0m", line)
        line = self._RE_TIME.sub("\x1b[38;2;90;155;105m\\1\x1b[0m", line)
        line = self._RE_BOOT.sub("\x1b[1;38;2;65;235;125m\\1\x1b[0m", line)
        line = self._RE_BADGE_LIME.sub("\x1b[1;38;2;205;255;35m\\1\x1b[0m", line)
        line = self._RE_BADGE_MINT.sub("\x1b[1;38;2;70;240;145m\\1\x1b[0m", line)
        line = self._RE_BADGE_AMBER.sub("\x1b[1;38;2;255;215;60m\\1\x1b[0m", line)
        line = self._RE_DONE.sub("\x1b[1;38;2;150;255;50m\\1\x1b[0m", line)
        line = self._RE_TPS.sub("\x1b[1;38;2;215;255;40m\\1\x1b[0m", line)
        line = self._RE_HIT.sub("\x1b[1;38;2;55;240;140m\\1\x1b[0m", line)
        line = self._RE_THERM.sub("\x1b[1;38;2;175;255;85m\\1\x1b[0m", line)
        line = self._RE_TECH.sub("\x1b[38;2;165;255;65m\\1\x1b[0m", line)
        line = self._RE_SIZE.sub("\x1b[38;2;115;235;125m\\1\x1b[0m", line)
        return line

    def write(self, data: str) -> int:
        if not data:
            return 0
        with self._lock:
            self._buf += data
            while "\n" in self._buf:
                line, self._buf = self._buf.split("\n", 1)
                display.observe(line)
                self._emit_styled(self._style_line(line) + "\n")
            if self._buf and "\r" in self._buf:
                self._emit_styled(self._style_line(self._buf))
                self._buf = ""
        return len(data)

    def flush(self) -> None:
        with self._lock:
            if self._buf:
                self._emit_styled(self._style_line(self._buf))
                self._buf = ""
            if not self._async:
                self._raw.flush()

    def isatty(self) -> bool:
        try:
            return bool(self._raw.isatty())
        except Exception:
            return False

    def __getattr__(self, name: str):
        return getattr(self._raw, name)


def _install_wizza_console() -> bool:
    no_color = bool(os.environ.get("NO_COLOR"))
    force_color = os.environ.get("WIZZA_COLOR", "").strip().lower() in ("1", "true", "yes", "on")
    ansi_ok = _enable_win_ansi()
    try:
        is_tty = bool(sys.stdout.isatty())
    except Exception:
        is_tty = False
    use_color = (not no_color) and (force_color or (is_tty and ansi_ok))
    if not isinstance(sys.stdout, _WizzaConsoleStream):
        sys.stdout = _WizzaConsoleStream(sys.stdout, use_color, async_mode=is_tty)
    if not isinstance(sys.stderr, _WizzaConsoleStream):
        sys.stderr = _WizzaConsoleStream(sys.stderr, use_color, async_mode=is_tty)
    return use_color


def _print_wizza_logo(use_color: bool) -> None:
    banner_lines = [
        "  ██╗    ██╗██╗███████╗███████╗ █████╗     ███████╗███╗   ██╗ ██████╗ ██╗███╗   ██╗███████╗",
        "  ██║    ██║██║╚══███╔╝╚══███╔╝██╔══██╗    ██╔════╝████╗  ██║██╔════╝ ██║████╗  ██║██╔════╝",
        "  ██║ █╗ ██║██║  ███╔╝   ███╔╝ ███████║    █████╗  ██╔██╗ ██║██║  ███╗██║██╔██╗ ██║█████╗  ",
        "  ██║███╗██║██║ ███╔╝   ███╔╝  ██╔══██║    ██╔══╝  ██║╚██╗██║██║   ██║██║██║╚██╗██║██╔══╝  ",
        "  ╚███╔███╔╝██║███████╗███████╗██║  ██║    ███████╗██║ ╚████║╚██████╔╝██║██║ ╚████║███████╗",
        "   ╚══╝╚══╝ ╚═╝╚══════╝╚══════╝╚═╝  ╚═╝    ╚══════╝╚═╝  ╚═══╝ ╚═════╝ ╚═╝╚═╝  ╚═══╝╚══════╝",
    ]
    print()
    if use_color:
        rows = len(banner_lines)
        for row_i, line in enumerate(banner_lines):
            vy = row_i / max(1, rows - 1)
            c_left = _lerp_rgb((0, 175, 85), (30, 230, 95), vy)
            c_mid = _lerp_rgb((45, 230, 65), (145, 255, 35), vy)
            c_right = _lerp_rgb((150, 255, 30), (225, 255, 55), vy)
            print(_grad_text(line, (c_left, c_mid, c_right), bold=True))
    else:
        print("\n".join(banner_lines))
    sys.stdout.flush()


def _print_wizza_banner(cfg_path: Path, cfg: dict[str, Any], host: str, port: int, use_color: bool) -> None:
    env = cfg.get("env") or {}
    args = cfg.get("args") or []
    disp_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    prior = env.get("WIZZA_ROUTE_PRIOR", "0")
    min_rank = env.get("WIZZA_ROUTE_PRIOR_MIN_RANK", "0")
    is_universal = str(cfg.get("engine_kind") or "").lower() == "llamacpp"
    is_muse = cfg.get("family") == "muse-glimmer"
    if cfg.get("engine_kind") == "nemo_native":
        drafter_desc = cfg["drafter_label"]
        route_desc = "100% Wizza Nano CUDA v2 · CUDA graphs · FP16 KV · automatic expert cache"
    elif cfg.get("engine_kind") == "muse_native":
        drafter_desc = cfg.get("drafter_label") or "Wizza Muse CUDA"
        route_desc = "100% Wizza Muse CUDA v2 · INT8 Tensor Core · CUDA Graphs · Elastic Paged FP16 KV"
    elif cfg.get("engine_kind") == "qwen4_native":
        drafter_desc = cfg.get("drafter_label") or "Wizza Qwen4/FlashNext CUDA"
        route_desc = "100% Wizza Native CUDA v2 · 30 formats · Fused GDN+QSA+PLE · Adaptive expert cache"
    elif is_muse:
        drafter_desc = draft_label(cfg)
        kv = option(args, "-ctk", "--cache-type-k", default="auto").upper()
        route_desc = f"{dense_label(cfg)} · {placement(cfg)} · {kv} KV"
    elif is_universal:
        drafter_desc = str(cfg.get("drafter_label") or "In-Graph GPU MoE Cache + Pinned DMA + N-Gram")
        kv_t = args[args.index("-ctk") + 1].upper() if ("-ctk" in args and args.index("-ctk") + 1 < len(args)) else "Q8_0"
        ngl_v = args[args.index("-ngl") + 1] if ("-ngl" in args and args.index("-ngl") + 1 < len(args)) else "99"
        sm_v = args[args.index("-sm") + 1] if ("-sm" in args and args.index("-sm") + 1 < len(args)) else "none"
        mg_txt = "Multi-GPU " if sm_v == "layer" else ""
        if "--moe-cache-fit" in args or "--moe-cache-mib" in args:
            lm_v = args[args.index("-lm") + 1] if ("-lm" in args and args.index("-lm") + 1 < len(args)) else "auto"
            cs_v = args[args.index("--moe-cache-cpu-share") + 1] if ("--moe-cache-cpu-share" in args and args.index("--moe-cache-cpu-share") + 1 < len(args)) else "0.00"
            dma_lbl = "Pinned DMA" if lm_v == "none" else f"mmap ({lm_v})"
            route_desc = f"{mg_txt}In-Graph CUDA MoE Cache (100% Lossless · {dma_lbl} · cpu_share={cs_v})"
        elif "-ot" in args and "--no-host" in args:
            route_desc = f"{mg_txt}Surgical GPU + AVX-512 CPU_REPACK (100% Lossless · {kv_t} KV · Low-CPU)"
        elif ngl_v == "auto":
            route_desc = f"{mg_txt}Live Auto-Fit GPU/CPU Spill ({kv_t} KV · Zero-OOM · Low-CPU)"
        else:
            route_desc = f"100% {mg_txt}Full-GPU CUDA FlashAttn ({kv_t} KV · Zero CPU Offload · ~2% CPU)"
    elif env.get("WIZZA_DRAFT_AUTO_LANG") == "1":
        drafter_desc = "Hybrid Auto (Thai -> MTP | Code/EN -> DFlash2 Q4)"
        route_desc = (
            f"Rank-Protected PRIOR={prior} (top-{min_rank} exact) + DeviceHits"
            if float(prior or 0) > 0
            else "100% Lossless Exact Router"
        )
    elif "--draft" in args and "dflash2" in args:
        is_focus_p = "focus" in cfg_path.stem.lower() or (float(prior or 0) <= 0 and env.get("WIZZA_GDN_TC") == "1")
        drafter_desc = "DFlash2 Q4 Focus (Exact Router · Zero Bias)" if is_focus_p else "DFlash2 Q4 Solo (100% Lossless)"
        route_desc = (
            f"Rank-Protected PRIOR={prior} (top-{min_rank} exact) + DeviceHits"
            if float(prior or 0) > 0
            else "100% Lossless Exact Router (Zero Bias · Zero Pruning)"
        )
    else:
        drafter_desc = "Native MTP" if "--mtp" in args else "Native target only"
        route_desc = (
            f"Rank-Protected PRIOR={prior} (top-{min_rank} exact) + DeviceHits"
            if float(prior or 0) > 0
            else "100% Lossless Exact Router"
        )
    if cfg.get("_df2_quant"):
        drafter_desc = cfg["drafter_label"]
    preset_tag = "MUSE GLIMMER" if is_muse else cfg_path.stem.upper()
    backend = dense_label(cfg).upper() if is_muse else ("GGUF" if is_universal else "HYPERCORE")
    sub = f"  [ WIZZA ENGINE v2.5.22 // {backend} // NVIDIA CUDA ]"
    model = cfg.get("model_name") or cfg.get("family") or "Local model"
    fields = [
        ("Preset", preset_tag),
        ("Model", model),
        ("Drafter", drafter_desc),
        ("Routing", route_desc),
        ("Studio", f"http://{disp_host}:{port}/   |   OpenAI API: http://{disp_host}:{port}/v1"),
    ]
    rule = "  " + ("─" * 89)
    if use_color:
        colors = [(190, 255, 35), (235, 255, 235), (145, 255, 75), (90, 245, 130), (190, 255, 35)]
        reset = "\x1b[0m"
        print(_grad_text(sub, ((0, 200, 105), (110, 250, 50), (210, 255, 35)), bold=True))
        print(_grad_text(rule, ((0, 145, 75), (75, 220, 55), (190, 255, 35))))
        for (name, value), rgb in zip(fields, colors):
            print(f"  {_rgb(0, 215, 110, bold=True)}{name:8}:{reset} {_rgb(*rgb, bold=True)}{value}{reset}")
        print(_grad_text(rule, ((190, 255, 35), (75, 220, 55), (0, 145, 75))), flush=True)
    else:
        print(sub)
        print(rule)
        for name, value in fields:
            print(f"  {name:8}: {value}")
        print(rule, flush=True)


# ---------------------------------------------------------------------------
# Built-in Live Streaming Benchmark Runner
# ---------------------------------------------------------------------------
def _stream_local_chat(base_url: str, model: str, prompt: str, max_tokens: int) -> dict[str, Any]:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
        "reasoning_effort": "none",
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    first = last = None
    chunks: list[str] = []
    usage: dict[str, Any] = {}
    finish = "stop"
    with _LOCAL_OPENER.open(req, timeout=180) as resp:
        for raw in resp:
            if not raw.startswith(b"data:"):
                continue
            pay = raw[5:].strip()
            if pay == b"[DONE]":
                break
            row = json.loads(pay.decode("utf-8", errors="replace"))
            if row.get("usage"):
                usage = row["usage"]
            for ch in row.get("choices") or []:
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
                tok = (ch.get("delta") or {}).get("content") or ""
                if tok:
                    now = time.perf_counter() - t0
                    if first is None:
                        first = now
                    last = now
                    chunks.append(tok)
    gen = int(usage.get("completion_tokens") or 0)
    tps = round((gen - 1) / (last - first), 2) if gen > 1 and first is not None and last is not None and last > first else 0.0
    return {
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": gen,
        "ttft_ms": round((first or 0.0) * 1000.0, 1),
        "decode_tok_s": tps,
        "finish_reason": finish,
        "preview": "".join(chunks)[:200],
    }


def run_wizza_benchmark(base_url: str, model: str, mode: str = "quick") -> dict[str, Any]:
    n_tok = 256 if mode == "standard" else 128
    chk = _stream_local_chat(base_url, model, "17 times 23. Only output the number.", 24)
    runs: list[dict[str, Any]] = []
    for label, prompt, lim in (
        ("Thai · HyperMTP Auto", "อธิบายประโยชน์ของ GPU L2 cache เป็นภาษาไทยชัดเจน 5 ข้อสั้นๆ", n_tok),
        ("English · DFlash2 Auto", "Write a concise guide on GPU memory hierarchies and warp scheduling. No preamble.", n_tok),
        ("Python Code · DFlash2 Auto", "Write a clean thread-safe Python LRU cache class with type hints. Start with imports.", max(n_tok, 160)),
    ):
        r = _stream_local_chat(base_url, model, prompt, lim)
        r["suite"] = label
        runs.append(r)

    speeds = [r["decode_tok_s"] for r in runs if r["decode_tok_s"] > 0]
    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "arithmetic_391_verified": "391" in chk.get("preview", ""),
        "runs": runs,
        "median_prose_tok_s": round(statistics.median(speeds), 2) if speeds else 0.0,
        "peak_tok_s": round(max(speeds), 2) if speeds else 0.0,
        "best_ttft_ms": min((r["ttft_ms"] for r in runs), default=0.0),
        "baselines": ARCHITECTURE_SPEC["baselines"],
    }
    try:
        BENCH_FILE.parent.mkdir(parents=True, exist_ok=True)
        BENCH_FILE.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass
    return report


# ---------------------------------------------------------------------------
# Request Generation Helpers (Sampling Defaults + Loop Recovery + Stops)
# ---------------------------------------------------------------------------
# Explicit opt-in only. These are the upstream thinking parameters, not a
# change to existing Focus defaults or to caller-specified sampling values.
QWEN4_NATIVE_THINKING = {
    "temperature": 1.0, "top_p": 0.95, "top_k": 20,
    "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0,
}
QWEN4_SAMPLING_THINKING: dict[str, Any] = {
    "temperature": 0.7,
    "top_p": 0.90,
    "top_k": 20,
    "presence_penalty": 0.0,
}
QWEN4_SAMPLING_DIRECT: dict[str, Any] = {
    "temperature": 0.7,
    "top_p": 0.85,
    "top_k": 20,
    "presence_penalty": 0.4,
}
QWEN4_SAMPLING_DIRECT_THAI: dict[str, Any] = {
    "temperature": 0.6,
    "top_p": 0.85,
    "top_k": 20,
    "presence_penalty": 0.0,
}
LOOP_CHECK_EVERY = 128
REPEAT_TOKEN_STOP_THINK = 128
REPEAT_TOKEN_STOP_CONTENT = 256


def _has_thai_text(text: str, threshold: int = 4) -> bool:
    n = 0
    for ch in text:
        if "\u0e00" <= ch <= "\u0e7f":
            n += 1
            if n >= threshold:
                return True
    return False


def _extract_last_user_text(messages: list[dict[str, Any]]) -> str:
    """Return text of the most recent user message (stripping appended <system-reminder> blocks)."""
    for msg in reversed(messages or []):
        if not isinstance(msg, dict) or msg.get("role") != "user":
            continue
        content = msg.get("content")
        parts: list[str] = []
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for b in content:
                if isinstance(b, dict) and isinstance(b.get("text"), str):
                    parts.append(b["text"])
        raw = "\n".join(parts)
        cleaned = re.sub(r"<system-reminder>.*?</system-reminder>", " ", raw, flags=re.S | re.I)
        if cleaned.strip():
            return cleaned
    return ""


def _apply_qwen4_sampling_defaults(
    sampling: dict[str, Any], thinking_on: bool, *, is_thai: bool = False, native: bool = False
) -> dict[str, Any]:
    """Fill absent sampling params with Qwen4 defaults while preventing toxic presence_penalty on Thai."""
    out = dict(sampling or {})
    # Respect explicit greedy requests (temperature <= 0), e.g. deterministic benchmarks/tests
    if "temperature" in out and isinstance(out["temperature"], (int, float)) and not isinstance(out["temperature"], bool):
        if float(out["temperature"]) <= 0.0:
            return out
    if thinking_on:
        defaults = QWEN4_NATIVE_THINKING if native else QWEN4_SAMPLING_THINKING
    else:
        defaults = QWEN4_SAMPLING_DIRECT_THAI if is_thai else QWEN4_SAMPLING_DIRECT
    for k, v in defaults.items():
        if k not in out or out[k] is None:
            out[k] = v
    # Thai subword tokens repeat heavily; high presence_penalty causes CJK/Viet/ASCII token corruption
    if not native and is_thai and isinstance(out.get("presence_penalty"), (int, float)) and float(out["presence_penalty"]) > 0.25:
        out["presence_penalty"] = 0.0
    return out


def detect_reasoning_loop(text: str, *, high_precision: bool = False) -> tuple[bool, float, str]:
    """Pure-Wizza 4-layer repetitive reasoning detector (fast motif + periodic + n-gram coverage).

    Returns (is_loop, coverage_score, rule_name).
    """
    if len(text) < 400:
        return False, 0.0, ""
    # Layer 1a: Fast short-motif spiral detector (catches `"lessness" -> "lessness" -> ...` in <150 tokens)
    short_tail = text[-600:].lower()
    m_spiral = re.search(r"(.{3,64}?)(?:\s*[→\->,:;\n]+\s*\1){7,}", short_tail)
    if m_spiral:
        return True, 1.0, "short-motif-spiral"

    if len(text) < 1200:
        return False, 0.0, ""
    # Layer 1b: Periodic character tail (cycles of length 1..64 over last 2,048 chars)
    tail = text[-2048:].lower()
    if len(tail) == 2048 and any(tail[p:] == tail[:-p] for p in range(1, 65)):
        return True, 1.0, "periodic-tail"

    chars, count = (32768, 6000) if high_precision else (240000, 30000)
    words = re.findall(r"\w+|[^\w\s]", text[-chars:].lower())[-count:]
    # Repeated formulas, labels and case tables are common in valid derivations.
    # Require high coverage of the recent tail before closing the thinking phase.
    if len(words) >= 600:
        w10, win_s = 10, 600
        sub = words[-4000:]
        g10 = [tuple(sub[i : i + w10]) for i in range(len(sub) - w10 + 1)]
        c10 = collections.Counter(g10)
        off_s = max(0, len(sub) - win_s)
        cov_s: set[int] = set()
        for i in range(off_s, len(g10)):
            if c10[g10[i]] >= 4:
                cov_s.update(range(i, i + w10))
        ratio_s = len(cov_s) / max(1, len(sub) - off_s)
        if ratio_s >= (0.75 if high_precision else 0.40):
            return True, ratio_s, "fast-tail-4x"

    # A long loop must dominate the recent 2,000 words, not just one paragraph.
    if len(words) >= 2000:
        w12, win_l = 12, 2000
        g12 = [tuple(words[i : i + w12]) for i in range(len(words) - w12 + 1)]
        c12 = collections.Counter(g12)
        start_l = len(words) - win_l
        cov_l: set[int] = set()
        for i in range(start_l, len(g12)):
            if c12[g12[i]] >= 3:
                cov_l.update(range(i, i + w12))
        ratio_l = len(cov_l) / max(1, len(words) - start_l)
        if ratio_l >= (0.70 if high_precision else 0.25):
            return True, ratio_l, "window-2k-3x"

    return False, 0.0, ""


def _extract_sampling(body: dict[str, Any]) -> dict[str, Any]:
    samp: dict[str, Any] = {}
    for k in (
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "repetition_penalty",
        "frequency_penalty",
        "presence_penalty",
        "penalty_last_n",
        "seed",
        "logit_bias",
    ):
        if k in body and body[k] is not None:
            samp[k] = body[k]
    if isinstance(body.get("draft"), str) and body["draft"] in ("mtp", "dflash2"):
        samp["draft"] = body["draft"]
    return samp


def _output_limit(context: int, requested: Any) -> int:
    """Default across API adapters. Explicit positive request limits take precedence."""
    # Some clients serialize a positive integer as a JSON string.
    if isinstance(requested, str) and requested.strip().isdecimal() and len(requested.strip()) <= 18:
        requested = int(requested)
    if isinstance(requested, (int, float)) and not isinstance(requested, bool) and 1 <= requested < float("inf"):
        return int(requested)
    return max(1, context)


def _reasoning_budget(body, default=None):
    """Optional upper bound on thinking only. Never reduce the output allowance."""
    for obj, key in ((body, "reasoning_budget_tokens"), (body.get("reasoning"), "budget_tokens"),
                     (body.get("thinking"), "budget_tokens"),
                     (body.get("chat_template_kwargs"), "reasoning_budget_tokens")):
        if isinstance(obj, dict) and obj.get(key) is not None:
            value = obj[key]
            if type(value) is not int or value <= 0:
                raise ValueError("reasoning_budget_tokens must be a positive integer")
            return value
    return default


def _completion_details(meta):
    # Forced template tokens use context but are not sampled reasoning.
    inserted = int(meta.get("server_inserted_tokens") or 0)
    details = {"reasoning_tokens": max(0, int(meta.get("reasoning_tokens") or 0) - inserted)}
    if inserted:
        details["server_inserted_tokens"] = inserted
    return details


def _thinking_limit(output: int) -> int:
    # A proportional reserve avoids a fixed reasoning cap on large contexts.
    # A short turn still needs room for the delimiter and a useful answer.
    return max(0, output - max(16, (output + 2) // 3))


# Additional guidance is opt-in and never overrides a caller's system or tool policy.
_CODE_REVIEW = (
    "Solve directly. Keep private analysis brief: a compact algorithm sketch, its invariant, "
    "one concrete edge case. No draft implementation or repeated deliberation. "
    "Distinguish which input fields are ignored from which records are counted. "
    "Check ties numerically when required. Use clear names and simple data structures. "
    "Once the plan works, immediately write the requested output."
)
_STATE_CHANGES = re.compile(
    r"\b(?:updates?|assigns?|overwrites?|mutations?|increments?|decrements?)\b", re.I
)


def _review_instruction(text: str) -> str:
    if not _STATE_CHANGES.search(text[:8192]):
        return _CODE_REVIEW
    return _CODE_REVIEW + (
        " For mutable aggregates destructure input records by position and a pure merge returning a fresh value. "
        "Reuse it in construction, updates and reads. On equal keys combine contributions "
        "from both sides, including counts, even when choosing one representative. A bulk overwrite must "
        "recompute every field for the entire affected span, including counts and positions. "
        "Use mutually exclusive pending actions: either compose a change into an earlier "
        "replacement or queue it separately, never both. Verify each action applies exactly once."
    )


# Only for explicit requests for unformatted code. Buffer the possible closing
# fence across token boundaries. Keep embedded literals and avoid buffering a complete answer.
_NO_MARKDOWN = re.compile(
    r"\b(?:no|without)\s+(?:(?:explanations?|examples?|imports?|prose|comments?)"
    r"(?:,\s*|\s+)(?:(?:and|or)\s+)?)*(?:markdown|code fences?)\b", re.I
)
_CODE_SUFFIX = re.compile(r"[};][ \t\r\n]{0,24}\n(`{1,3}[ \t\r\n]{0,16})\Z")


class _StalledReview:
    """One bounded detector for exact line cycles during a private code review."""

    def __init__(self):
        self.lines = collections.deque(maxlen=1024)
        self.nlines = 0
        self.line = ""
        self.previous = ""
        self.count = 0
        self.oversize = False

    def feed(self, text: str) -> bool:
        for part in text.splitlines(keepends=True):
            if not self.oversize:
                self.line += part
                self.oversize = len(self.line) > 1024
            if not part.endswith("\n"):
                continue
            line = self.line.strip()
            if self.oversize or (line and len(line) < 20):
                self.previous = ""
                self.count = 0
            elif line:
                self.count = self.count + 1 if line == self.previous else 1
                self.previous = line
            if self.oversize:
                self.lines.clear()
            elif line:
                self.lines.append(line)
                self.nlines += 1
                if self.nlines % 16 == 0 and self._repeating_block():
                    return True
            self.line = ""
            self.oversize = False
        return self.count >= 16

    def _repeating_block(self) -> bool:
        # Check only completed lines. Four identical blocks, never a similarity score.
        lines = list(self.lines)
        for size in range(8, len(lines) // 4 + 1):
            if lines[-1] != lines[-size - 1]:
                continue
            block = lines[-size:]
            if sum(map(len, block)) >= 2048 and lines[-4 * size:] == block * 4:
                return True
        return False


class _RawCodeTail:
    """Stream raw code, handling JS/TS wrappers and orphan closing fences."""

    _OPEN = re.compile(r"^\s{0,16}```(?:js|javascript|ts|typescript)[ \t]*\r?\n", re.I)
    _END = re.compile(r"\n(`{1,3}[ \t\r\n]{0,16})\Z")

    def __init__(self):
        self.history = ""
        self.pending = ""
        self.disabled = False
        self.start = True
        self.wrapped = False

    def feed(self, chunk: str) -> str:
        if self.disabled:
            return chunk
        text = self.pending + chunk
        self.pending = ""
        if self.start:
            if len(text) <= 48 and (not text.strip() or (
                    text.lstrip().startswith("`") and "\n" not in text.lstrip())):
                self.pending = text
                return ""
            self.start = False
            opening = self._OPEN.match(text)
            if opening:
                text = text[opening.end():]
                self.wrapped = True
        suffix = self._END if self.wrapped else _CODE_SUFFIX
        match = suffix.search(self.history + text)
        if match:
            self.pending = match[1]
            text = text[:-len(self.pending)]
        recent = self.history + text
        if not self.wrapped and "```" in recent:
            self.disabled = True
            text += self.pending
            self.pending = ""
        self.history = recent[-48:]
        return text

    def finish(self) -> str:
        if not self.start and self.pending.rstrip() == "```":
            if not self.wrapped:
                print("[wizza] Omitted unmatched terminal Markdown fence in raw code", flush=True)
            return ""
        return self.pending


def _review_code(messages, tools, effort):
    if effort != "xhigh" or tools or not messages or messages[0].get("role") != "user":
        return False
    if any(m.get("role") not in ("assistant", "user") for m in messages):
        return False
    # Prior code in the conversation is not evidence of a code request now.
    if messages[-1].get("role") != "user":
        return False
    text = messages[-1].get("content")
    return isinstance(text, str) and bool(language(text[:8192]))


def _request_effort(body: dict[str, Any]) -> Any:
    """Support both flat chat options and the Responses reasoning object."""
    for options, key in ((body, "reasoning_effort"), (body.get("reasoning"), "effort"),
                         (body.get("chat_template_kwargs"), "reasoning_effort")):
        if isinstance(options, dict) and options.get(key) is not None:
            return options[key]
    return None


def _message_thinking(body: dict[str, Any]) -> bool | None:
    """Respect explicit Messages thinking switches and standalone effort settings."""
    opts = body.get("thinking")
    if isinstance(opts, dict) and opts.get("type") in ("enabled", "disabled"):
        return opts["type"] == "enabled"
    return None if _request_effort(body) is not None else False


def _parse_stop_list(raw_stop: Any) -> list[str]:
    if isinstance(raw_stop, str) and raw_stop:
        return [raw_stop]
    if isinstance(raw_stop, list):
        return [s for s in raw_stop if isinstance(s, str) and s]
    return []


def _find_stop(buf: str, stops: list[str]) -> tuple[int, str | None]:
    best = -1
    matched: str | None = None
    for s in stops:
        idx = buf.find(s)
        if idx >= 0 and (best < 0 or idx < best):
            best = idx
            matched = s
    return best, matched


def _holdback_len(buf: str, triggers: list[str]) -> int:
    """Return length of trailing suffix of `buf` that could start any trigger string."""
    max_hold = 0
    blen = len(buf)
    for t in triggers:
        tlen = len(t)
        lim = min(blen, tlen - 1)
        for k in range(lim, max_hold, -1):
            if buf.endswith(t[:k]):
                max_hold = k
                break
    return max_hold


def _active_architecture(rt):
    if rt.engine_kind not in ("nemo_native", "muse_native", "qwen4_native"):
        return ARCHITECTURE_SPEC
    data = rt.engine.telemetry_overlay() if rt.engine.loaded else {}
    types = data.get("layer_types") or []
    experts = data.get("moe_layers") or []
    counts = collections.Counter(types)
    summary = ", ".join(f"{n} {kind}" for kind, n in counts.items())
    params = {
        "layers": f"{len(types)} target layers ({summary})" if types else "Unavailable",
        "layer_types": types, "moe_layers": experts,
        "routed_experts": (f"{len(experts)} MoE layers" if experts else "Dense") if types else "Unavailable",
        "native_context": f"{rt.engine.max_context:,} tokens configured",
    }
    # The static reference describes an older Qwen4 setup, not the live target.
    return dict(engine=ARCHITECTURE_SPEC["engine"], codename="Wizza Native v2",
                target_model=rt.model, model_params=params, pillars=[],
                baselines=ARCHITECTURE_SPEC["baselines"], reference=ARCHITECTURE_SPEC)


def _active_tune(rt):
    if rt.autotune is None:
        return None
    data = rt.autotune.to_dict()
    if hasattr(rt.engine, "native_drafter"):
        data["plan"]["drafter"] = rt.engine.native_drafter
        data["plan"]["draft_reason"] = rt.engine.cfg.get("draft_reason", "")
    policy = getattr(rt.engine, "_muse_policy", None)
    if policy:
        cfg = rt.engine.cfg
        plan = data["plan"]
        plan.update(prefill="ub=" + option(cfg["args"], "-ub"),
                    drafter=draft_label(cfg), gdn_tc=dense_label(cfg) + " · " + placement(cfg),
                    adaptive_draft=cfg["env"].get("WIZZA_MUSE_ADAPT") == "1",
                    calibration="Muse paired probes", cold_input_threshold=policy.threshold)
    return data


class _WizzaServerRuntime:
    """Shared application state for the HTTP gateway."""

    def __init__(
        self,
        cfg: dict[str, Any],
        cfg_path: Path,
        host: str,
        port: int,
        autotune: AutoTuneReport | None = None,
    ) -> None:
        self.cfg = cfg
        self.cfg_path = cfg_path
        self.host = host
        self.port = port
        self.autotune = autotune
        self.engine_kind = str(cfg.get("engine_kind") or "wizza").lower()
        self.family = str(cfg.get("family") or ("nemochonk" if self.engine_kind == "llamacpp" else "qwen4"))
        self.model = str(cfg.get("model_name") or "wizza/qwen4-35b-a3b-uncensored")
        self.aliases = list(cfg.get("aliases") or [])
        self.default_thinking_budget = _reasoning_budget(cfg)
        self.default_effort = str(cfg.get("effort") or cfg.get("reasoning_effort") or "off")
        # Flash-Next can share the qwen4exp backend and default family.
        self.qwen4_profile = self.family == "qwen4" and (
            cfg.get("arch") == "qwen4exp_q4_lite" or
            bool(re.search(r"(?:^|/)qwen4(?:$|[-/])", self.model, re.I))
        )
        self.xhigh_code_review = cfg.get("xhigh_code_review", False) is True and self.qwen4_profile
        raw_rec = cfg.get("reasoning_loop_recovery", "recover")
        if raw_rec is True:
            self.loop_recovery: str | bool = "recover"
        elif raw_rec in ("recover", "stop"):
            self.loop_recovery = str(raw_rec)
        else:
            self.loop_recovery = False
        self.api_key = str(os.environ.get("WIZZA_API_KEY") or cfg.get("api_key") or "").strip()

        if self.engine_kind in ("nemo_native", "muse_native", "qwen4_native"):
            self.tok = None
        elif self.engine_kind == "llamacpp":
            self.tok: WizzaTokenizer | None = None
            if self.family != "muse-glimmer":
                print("[wizza] native GGUF tokenizer + Jinja template active (handled by backend)", flush=True)
        else:
            # Self-healing Auto-Pack: if --pack is missing/corrupt/stale for --native, rebuild automatically in ~3-8s
            _args = cfg.get("args") or []
            if "--pack" in _args and "--native" in _args:
                _pi = _args.index("--pack")
                _ni = _args.index("--native")
                if _pi + 1 < len(_args) and _ni + 1 < len(_args):
                    _p_raw = Path(str(_args[_pi + 1]))
                    _n_raw = Path(str(_args[_ni + 1]))
                    _p_abs = _p_raw if _p_raw.is_absolute() else (WIZZA_ROOT / _p_raw).resolve()
                    _n_abs = _n_raw if _n_raw.is_absolute() else (WIZZA_ROOT / _n_raw).resolve()
                    if _n_abs.is_file():
                        _tools = WIZZA_ROOT / "tools"
                        if _tools.is_dir() and str(_tools) not in sys.path:
                            sys.path.insert(0, str(_tools))
                        from wizza_autopack import ensure_wizza_pack, pack_is_valid

                        if not pack_is_valid(_p_abs, _n_abs)[0]:
                            # A repaired view pack must not materialize a second GGUF.
                            from wizza_qwen4 import pack_features, view_capability
                            binary = WIZZA_ROOT / cfg["exe"]
                            views = ("--native-dense-gguf" in _args
                                     and (WIZZA_ROOT / _args[_args.index("--native-dense-gguf") + 1]).resolve() == _n_abs.resolve()
                                     and view_capability(_n_abs) in pack_features(binary))
                            ensure_wizza_pack(_n_abs, _p_abs, direct_views=views, allow_projection_copy=not views, log=lambda m: print(m, flush=True))

            tok_dir = cfg.get("tokenizer")
            if not tok_dir:
                pack = None
                args = cfg.get("args") or []
                if "--pack" in args:
                    p_arg = Path(args[args.index("--pack") + 1])
                    pack = (p_arg if p_arg.is_absolute() else (WIZZA_ROOT / p_arg).resolve()) / "tokenizer"
                tok_dir = str(pack) if pack else ""
            else:
                tp = Path(str(tok_dir))
                tok_dir = str(tp if tp.is_absolute() else (WIZZA_ROOT / tp).resolve())
            t0 = time.perf_counter()
            self.tok = WizzaTokenizer(tok_dir)
            print(
                f"[wizza] tokenizer ready ({self.tok.vocab_size:,} vocab, {(time.perf_counter() - t0) * 1000:.0f} ms)",
                flush=True,
            )

        from wizza_model_logger import WizzaModelLogger, model_log_path, resolve_log_channel
        log_channel = resolve_log_channel(
            self.family, arch=cfg.get("arch"), model_name=self.model, block_count=cfg.get("block_count")
        )
        raw_log = cfg.get("log")
        if self.engine_kind in ("nemo_native", "muse_native", "qwen4_native"):
            self.log_path = model_log_path(log_channel, WIZZA_ROOT / "logs")
        elif raw_log:
            lp = Path(str(raw_log))
            self.log_path = lp if lp.is_absolute() else (WIZZA_ROOT / lp).resolve()
        else:
            self.log_path = model_log_path(log_channel, WIZZA_ROOT / "logs")
        self.runtime_logger = WizzaModelLogger("runtime", log_dir=self.log_path.parent)
        self.model_logger = WizzaModelLogger(log_channel, log_dir=self.log_path.parent)
        self.log_parser = WizzaLogParser(self.log_path)
        self.win_sys = WizzaWinSys()
        self.nvml = WizzaNvml(int(cfg.get("gpu") or 0))
        if not self.nvml.ok() and sys.platform.startswith("linux"):
            amd_smi = WizzaAmdTelemetry(int(cfg.get("gpu") or 0))
            if amd_smi.ok():
                self.nvml = amd_smi
        self.gpu_name = self.nvml.name() if self.nvml.ok() else "NVIDIA CUDA GPU"
        self.gpu_arch = self.nvml.arch_label() if self.nvml.ok() else "NVIDIA CUDA"
        from wizza_host_policy import use_host
        native = self.engine_kind in ("nemo_native", "muse_native", "qwen4_native")
        hosted = native and use_host(cfg)
        if native and not hosted:
            self.runtime_logger.info("native_in_process", family=self.family, context=cfg["max_context"],
                                     mode=os.getenv("WIZZA_RUNTIME_HOST", "auto"))
            print("[wizza] Native in-process mode (local A/B or manual selection)", flush=True)
        if hosted:
            from wizza_runtime_client import RuntimeClient
            self.engine = RuntimeClient(cfg, self.log_path)
        elif self.engine_kind == "nemo_native":
            sys.path.insert(0, str(WIZZA_ROOT / "native-v2/nemo"))
            from nemo_native_bridge import NativeNemo
            self.engine = NativeNemo(cfg, self.log_path)
        elif self.engine_kind == "muse_native":
            sys.path.insert(0, str(WIZZA_ROOT / "native-v2/muse"))
            from muse_native_bridge import NativeMuse
            self.engine = NativeMuse(cfg, self.log_path)
        elif self.engine_kind == "qwen4_native":
            sys.path.insert(0, str(WIZZA_ROOT / "native-v2/qwen4"))
            from qwen4_native_bridge import NativeQwen4
            self.engine = NativeQwen4(cfg, self.log_path)
        elif self.engine_kind == "llamacpp":
            self.engine: Any = WizzaLlamaCppBridge(cfg, self.log_path)
        else:
            self.engine = WizzaEngineBridge(cfg, self.log_path)
            self.engine.bind_code_rows(self.tok)

        self.vision_error = (
            "Image input requires the native Qwen4 runtime. Current backend is llama.cpp."
            if self.engine_kind == "llamacpp" else
            "Image input requires a Qwen4 35B A3B profile." if not self.qwen4_profile else
            wizza_vision.unavailable_reason(self.tok)
        )
        self.images = not self.vision_error
        if self.images:
            wizza_vision.projector_status()
            if "--vision" not in self.engine.args:
                self.engine.args.append("--vision")

        self.series_lock = threading.Lock()
        self.gpu_series: dict[str, collections.deque[float]] = {
            "decode": collections.deque(maxlen=60),
            "util": collections.deque(maxlen=60),
            "vram_pct": collections.deque(maxlen=60),
            "power": collections.deque(maxlen=60),
            "pcie_rx": collections.deque(maxlen=60),
        }
        self._stop_ev = threading.Event()
        self._sample_thr = threading.Thread(target=self._sample_loop, name="wizza-telemetry", daemon=True)
        self._sample_thr.start()

    def _sample_loop(self) -> None:
        while not self._stop_ev.wait(0.95):
            try:
                g = self.nvml.read() if self.nvml.ok() else {}
                self.log_parser.poll(compact=True)
                ms = self.engine.model_state_snapshot()
                with self.series_lock:
                    self.gpu_series["decode"].append(float(ms.get("tok_s") or 0.0))
                    if g:
                        self.gpu_series["util"].append(float(g.get("util") or 0.0))
                        tot = float(g.get("mem_total") or 1.0)
                        self.gpu_series["vram_pct"].append(round(100.0 * float(g.get("mem_used") or 0.0) / tot, 1))
                        self.gpu_series["power"].append(round(float(g.get("power") or 0.0), 1))
                        self.gpu_series["pcie_rx"].append(round(float(g.get("pcie_rx_mb") or 0.0), 1))
            except Exception:
                pass

    def shutdown(self) -> None:
        self._stop_ev.set()
        self.engine.stop()

    def generate_chat_stream(self, messages, **options):
        if not wizza_vision.has_images(messages):
            yield from self._chat_stream(messages, **options)
            return
        if not getattr(self, "images", False):
            raise EngineError(getattr(self, "vision_error", "Vision unavailable for this model."),
                              status_code=400, error_type="invalid_request_error")
        import contextlib
        with contextlib.ExitStack() as stack:
            try:
                prepared, path = stack.enter_context(wizza_vision.prepare(messages, self.engine.cwd))
            except (ValueError, OSError, TimeoutError, subprocess.TimeoutExpired) as exc:
                raise EngineError(str(exc), status_code=400, error_type="invalid_request_error") from exc
            yield from self._chat_stream(prepared, image_file=path, **options)

    def _chat_stream(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int,
        sampling: dict[str, Any],
        tools: list[dict[str, Any]] | None = None,
        reasoning_effort: Any = None,
        enable_thinking: Any = None,
        requested_thinking_budget: int | None = None,
        image_file: str | None = None,
        qwen4_native: bool = False,
        buffered: bool = False,
        wizza_progress: bool = False,
        stops: list[str] | None = None,
        cancel_ev: threading.Event | None = None,
    ):
        """Yields structured events: ('meta', {...}), ('reasoning', str), ('content', str), ('done', {...})."""
        if requested_thinking_budget is None:
            requested_thinking_budget = getattr(self, "default_thinking_budget", None)
        if self.engine_kind in ("llamacpp", "nemo_native", "muse_native", "qwen4_native"):
            yield from self.engine.chat_stream(
                messages,
                max_tokens=max_tokens,
                sampling=sampling,
                tools=tools,
                reasoning_effort=reasoning_effort,
                enable_thinking=enable_thinking,
                requested_thinking_budget=requested_thinking_budget,
                stops=stops,
                cancel_ev=cancel_ev,
                **({"wizza_progress": True} if wizza_progress and self.engine_kind == "qwen4_native" else {}),
                **({"_host_buffered": buffered} if getattr(self.engine, "supports_buffered", False) else {}),
            )
            return
        assert self.tok is not None
        prompt_text, prompt_ids, thinking_on = self.tok.render_chat_prompt(
            messages,
            tools=tools,
            reasoning_effort=reasoning_effort,
            enable_thinking=enable_thinking,
            default_effort=self.default_effort,
        )
        effort, _ = WizzaTokenizer._normalize_effort(reasoning_effort, enable_thinking, self.default_effort)
        # Native thinking uses the pack's chat template without Wizza's
        # code-review injection, output rewrites, or n-gram early exit.
        # Preserve the answer reserve, explicit limits, stops and cancellation.
        qwen4 = getattr(self, "qwen4_profile", False)
        native = qwen4_native is True and thinking_on and qwen4
        code_tail = None
        stalled = None
        if (not native and getattr(self, "xhigh_code_review", False) and thinking_on and max_tokens >= 512
                and _review_code(messages, tools, effort)):
            request_text = _extract_last_user_text(messages)
            reviewed = self.tok.render_chat_prompt(
                [{"role": "system", "content": _review_instruction(request_text)}, *messages],
                tools=tools, reasoning_effort=reasoning_effort, enable_thinking=enable_thinking,
                default_effort=self.default_effort,
            )
            # Never push out user tokens or reduce the available generation budget.
            if len(reviewed[1]) + max_tokens + 8 <= self.engine.max_context:
                prompt_text, prompt_ids, thinking_on = reviewed
                if self.loop_recovery == "recover":
                    stalled = _StalledReview()
                if not stops and _NO_MARKDOWN.search(request_text[:8192]):
                    code_tail = _RawCodeTail()
                print(f"[wizza] {time.strftime('%H:%M:%S')}  Extra High code review enabled", flush=True)
        # Account for the native context guard before reserving any reasoning tokens.
        room = self.engine.max_context - len(prompt_ids) - 8
        if thinking_on and 0 < min(max_tokens, room) <= 16:
            prompt_text, prompt_ids, thinking_on = self.tok.render_chat_prompt(
                messages, tools=tools, reasoning_effort="none", enable_thinking=False,
                default_effort=self.default_effort,
            )
            room = self.engine.max_context - len(prompt_ids) - 8
        max_tokens = min(max_tokens, room)
        last_user_txt = _extract_last_user_text(messages)
        tail_txt = last_user_txt + "\n" + self.tok.decode(prompt_ids[-512:], skip_special=True)
        # Keep pure last-user text for content-aware drafter routing so English system prompts don't masquerade as code
        drafter_txt = last_user_txt if last_user_txt.strip() else tail_txt
        is_thai_req = _has_thai_text(tail_txt)
        native = native and thinking_on
        eff_sampling = _apply_qwen4_sampling_defaults(
            sampling, thinking_on, is_thai=is_thai_req, native=native,
        )
        if room <= 0:
            raise EngineError(
                f"This model's maximum context length is {self.engine.max_context} tokens. "
                f"However, your messages resulted in {len(prompt_ids)} tokens.",
                status_code=400,
                error_type="invalid_request_error",
                error_code="context_length_exceeded",
            )
        yield ("meta", {"prompt_tokens": len(prompt_ids), "thinking_on": thinking_on, "max_tokens": max_tokens})

        stop_list = list(stops or [])
        eos_ids = self.tok.eos_ids
        think_end_id = self.tok.think_end_id
        thinking_limit = _thinking_limit(max_tokens) if thinking_on else None
        if thinking_limit and type(requested_thinking_budget) is int and requested_thinking_budget > 0:
            thinking_limit = min(thinking_limit, requested_thinking_budget)
        meter = PhaseMeter(thinking_on, think_end_id, eos_ids)
        dec = StreamUtf8Decoder(self.tok)

        in_think = thinking_on
        in_tool_capture = False
        tool_buf = ""
        pending = ""
        gen_tokens = 0
        reasoning_tokens = 0
        inserted_tokens = 0
        finish_reason = "stop"
        has_tools = bool(tools)
        answered = False
        recovery_count = 0
        first_reused: int | None = None
        # Extra High may revisit a solution many times. Do not force a phase
        # change on repetition. Explicit limits, cancellation and EOS still apply.
        check_repetition = thinking_on and effort != "xhigh" and not native
        # Bound scan work on long derivations. Never rebuild the entire transcript.
        high_precision = qwen4 and effort == "high"
        reasoning_chunks = None
        if check_repetition and self.loop_recovery:
            reasoning_chunks = collections.deque(maxlen=8192) if high_precision else []
        next_loop_check = LOOP_CHECK_EVERY

        # Triggers to hold back in pending text buffer so partial tags/stops never leak
        triggers = list(stop_list)
        if in_think:
            triggers.append("</think>")
        if has_tools:
            triggers.append("<tool_call>")

        cur_prompt_ids = list(prompt_ids)
        generated_ids: list[int] = []

        while True:
            rem_max = max_tokens - gen_tokens
            if rem_max <= 0:
                finish_reason = "length"
                break

            pass_loop_recover = False
            resume_ids = []
            loop_cov = 0.0
            loop_why = ""
            pass_stopped_reason = "length"
            run_tok: int | None = None
            run_len = 0

            gen = self.engine.generate(
                cur_prompt_ids,
                rem_max,
                eff_sampling,
                cancel_ev,
                **({"image_file": image_file} if image_file else {}),
                prompt_tail_text=drafter_txt,
                has_tools=has_tools,
                thinking_on=in_think,
                meter=meter,
                thinking_limit=(thinking_limit - gen_tokens) if in_think and thinking_limit else None,
            )
            try:
                for tid in gen:
                    # Older executables can ignore hold. Stop before consuming additional text.
                    if in_think and thinking_limit and gen_tokens >= thinking_limit:
                        break
                    if tid in eos_ids:
                        pass_stopped_reason = "stop"
                        break
                    generated_ids.append(tid)
                    gen_tokens += 1
                    if tid == run_tok:
                        run_len += 1
                    else:
                        run_tok = tid
                        run_len = 1

                    if in_think and tid == think_end_id:
                        if pending:
                            yield ("reasoning", pending)
                            pending = ""
                        flushed = dec.flush()
                        if flushed:
                            yield ("reasoning", flushed)
                        in_think = False
                        triggers = list(stop_list) + (["<tool_call>"] if has_tools else [])
                        continue

                    piece = dec.push(tid)
                    if not piece:
                        if in_think:
                            reasoning_tokens += 1
                        continue

                    if in_think:
                        reasoning_tokens += 1
                        pending += piece
                        if "</think>" in pending:
                            meter.thinking = False
                            before, after = pending.split("</think>", 1)
                            if before:
                                yield ("reasoning", before)
                            in_think = False
                            triggers = list(stop_list) + (["<tool_call>"] if has_tools else [])
                            pending = after
                            if not pending:
                                continue
                        else:
                            hold = _holdback_len(pending, ["</think>"])
                            emit = pending[: len(pending) - hold] if hold else pending
                            pending = pending[len(pending) - hold :] if hold else ""
                            if emit:
                                if reasoning_chunks is not None:
                                    reasoning_chunks.append(emit)
                                yield ("reasoning", emit)

                            # Keep Extra High in the thinking phase. One exact-line stall
                            # may resume with a short cue, using the original total budget.
                            if (stalled is not None and stalled.feed(emit)
                                    and not pending and not dec.has_pending()
                                    and reasoning_tokens >= 1024 and thinking_limit):
                                stalled = None
                                cue = self.tok.encode(
                                    "\n\nThat point is settled. Continue with the next distinct step.\n",
                                    allow_special=False,
                                )
                                if cue and gen_tokens + len(cue) + 128 < thinking_limit:
                                    resume_ids = cue
                                    break

                            # Guard 1: Single-token runaway inside <think>
                            if check_repetition and run_len >= REPEAT_TOKEN_STOP_THINK and not pending and not dec.has_pending():
                                if self.loop_recovery == "recover" and not recovery_count and not answered:
                                    pass_loop_recover = True
                                    loop_cov = 1.0
                                    loop_why = f"token-run-{run_len}x"
                                    break
                                pass_stopped_reason = "repeat"
                                finish_reason = "length"
                                print(
                                    f"[wizza] {time.strftime('%H:%M:%S')}  WARN: repeated token {run_len}x inside thinking — stopping",
                                    flush=True,
                                )
                                break

                            # Guard 2: Multi-passage repetitive reasoning loop detector
                            if (
                                reasoning_chunks is not None
                                and not recovery_count
                                and not answered
                                and reasoning_tokens >= next_loop_check
                                and not pending
                                and not dec.has_pending()
                            ):
                                next_loop_check = reasoning_tokens + LOOP_CHECK_EVERY
                                is_loop, cov_val, why_val = detect_reasoning_loop(
                                    "".join(reasoning_chunks), high_precision=high_precision,
                                )
                                if is_loop:
                                    if self.loop_recovery == "recover":
                                        pass_loop_recover = True
                                        loop_cov = cov_val
                                        loop_why = why_val
                                        break
                                    pass_stopped_reason = "loop_stop"
                                    finish_reason = "length"
                                    print(
                                        f"[wizza] {time.strftime('%H:%M:%S')}  WARN: reasoning loop at {reasoning_tokens} tok "
                                        f"(cov={cov_val:.2f}, {why_val}) — stopping",
                                        flush=True,
                                    )
                                    break
                            continue

                    if in_tool_capture:
                        tool_buf += piece
                        if run_len >= REPEAT_TOKEN_STOP_CONTENT:
                            pass_stopped_reason = "repeat"
                            finish_reason = "length"
                            print(
                                f"[wizza] {time.strftime('%H:%M:%S')}  WARN: repeated token {run_len}x inside tool_call — stopping",
                                flush=True,
                            )
                            break
                        continue

                    pending += piece
                    if stop_list:
                        sidx, _ = _find_stop(pending, stop_list)
                        if sidx >= 0:
                            before = pending[:sidx]
                            pending = ""
                            if before:
                                if before.strip():
                                    answered = True
                                yield ("content", before)
                            pass_stopped_reason = "stop"
                            finish_reason = "stop"
                            break

                    if has_tools and "<tool_call>" in pending:
                        tidx = pending.find("<tool_call>")
                        before = pending[:tidx]
                        if before:
                            if before.strip():
                                answered = True
                            yield ("content", before)
                        tool_buf = pending[tidx:]
                        pending = ""
                        in_tool_capture = True
                        answered = True
                        continue

                    hold = _holdback_len(pending, triggers) if triggers else 0
                    emit = pending[: len(pending) - hold] if hold else pending
                    pending = pending[len(pending) - hold :] if hold else ""
                    if emit and code_tail is not None:
                        emit = code_tail.feed(emit)
                    if emit:
                        if emit.strip():
                            answered = True
                        yield ("content", emit)

                    if run_len >= REPEAT_TOKEN_STOP_CONTENT:
                        pass_stopped_reason = "repeat"
                        finish_reason = "length"
                        print(
                            f"[wizza] {time.strftime('%H:%M:%S')}  WARN: repeated token {run_len}x in content — stopping",
                            flush=True,
                        )
                        break
                else:
                    pass_stopped_reason = "length"
            finally:
                gen.close()
                if first_reused is None:
                    first_reused = int(self.engine.last_done.get("reused") or 0)

            if cancel_ev is not None and cancel_ev.is_set():
                break

            if resume_ids:
                # Account for the server-inserted cue, but do not expose it as model output.
                generated_ids.extend(resume_ids)
                gen_tokens += len(resume_ids)
                reasoning_tokens += len(resume_ids)
                inserted_tokens += len(resume_ids)
                cur_prompt_ids = list(prompt_ids) + generated_ids
                print("[wizza] REVIEW resumed after repeated identical lines", flush=True)
                continue

            # Seamless Qwen4 / Qwen3.8 recovery: close </think> cleanly and continue answer/tool_call on the warm KV cache
            should_close_continue = False
            close_suffix_ids: list[int] = []
            recover_msg = ""
            if in_think and thinking_limit and gen_tokens >= thinking_limit and not recovery_count:
                should_close_continue = True
                close_suffix_ids = self.tok.encode("\n</think>\n\n", allow_special=True)
                recover_msg = f"answer reserve reached at {gen_tokens} tokens — closing </think> & continuing"
            elif pass_loop_recover and not recovery_count:
                should_close_continue = True
                close_suffix_ids = self.tok.encode("\n</think>\n\n", allow_special=True)
                recover_msg = (
                    f"reasoning loop at {reasoning_tokens} tok (cov={loop_cov:.2f}, {loop_why}) "
                    "— closing </think> & continuing"
                )
            elif (
                pass_stopped_reason == "stop"
                and not answered
                and not recovery_count
                and self.loop_recovery == "recover"
                and (in_think or (thinking_on and reasoning_tokens > 0))
            ):
                should_close_continue = True
                if in_think:
                    close_suffix_ids = self.tok.encode("\n</think>\n\n", allow_special=True)
                    recover_msg = f"thinking ended without answer at {reasoning_tokens} tok — closing </think> & continuing"
                else:
                    # Model closed </think> then emitted immediate <|im_end|> with blank content
                    if generated_ids and generated_ids[-1] == think_end_id:
                        close_suffix_ids = self.tok.encode("\n\n", allow_special=False)
                    else:
                        close_suffix_ids = []
                    recover_msg = f"empty content after </think> at {reasoning_tokens} tok — continuing answer"

            if should_close_continue:
                flushed = dec.flush()
                if flushed:
                    pending += flushed
                if pending:
                    if in_think:
                        yield ("reasoning", pending)
                    elif pending.strip():
                        answered = True
                        yield ("content", pending)
                    pending = ""
                if answered:
                    finish_reason = "stop"
                    break
                if max_tokens - gen_tokens - len(close_suffix_ids) >= 8:
                    recovery_count += 1
                    print(f"[wizza] {time.strftime('%H:%M:%S')}  RECOVER {recover_msg}", flush=True)
                    # The native bridge groups passes by their shared PhaseMeter.
                    notify = getattr(self.engine, "note_reasoning_recovery", None)
                    if notify:
                        notify()
                    in_think = False
                    triggers = list(stop_list) + (["<tool_call>"] if has_tools else [])
                    if close_suffix_ids:
                        generated_ids.extend(close_suffix_ids)
                        gen_tokens += len(close_suffix_ids)
                        # Forced delimiters are hidden, never report them as visible output.
                        reasoning_tokens += len(close_suffix_ids)
                        inserted_tokens += len(close_suffix_ids)
                    cur_prompt_ids = list(prompt_ids) + generated_ids
                    continue
                finish_reason = "length"
                break

            if pass_stopped_reason == "stop":
                finish_reason = "stop"
            else:
                finish_reason = "length"
            break

        # Flush remaining UTF-8 bytes & buffers
        tail_piece = dec.flush()
        if tail_piece:
            if in_think:
                pending += tail_piece
            elif in_tool_capture:
                tool_buf += tail_piece
            else:
                pending += tail_piece

        if not in_think and code_tail is not None:
            pending = code_tail.feed(pending) + code_tail.finish()
        if pending:
            if in_think:
                yield ("reasoning", pending)
            else:
                if stop_list:
                    sidx, _ = _find_stop(pending, stop_list)
                    if sidx >= 0:
                        pending = pending[:sidx]
                if pending:
                    yield ("content", pending)

        tool_calls: list[dict[str, Any]] = []
        if tool_buf:
            cleaned, tool_calls = parse_qwen4_tool_calls(tool_buf, tools)
            if cleaned:
                yield ("content", cleaned)
            if tool_calls:
                finish_reason = "tool_calls"

        reused = first_reused if first_reused is not None else int(self.engine.last_done.get("reused") or 0)
        yield (
            "done",
            {
                "finish_reason": finish_reason,
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": gen_tokens,
                "cached_tokens": reused,
                "reasoning_tokens": reasoning_tokens,
                "server_inserted_tokens": inserted_tokens,
                "reasoning_recoveries": recovery_count,
                "tool_calls": tool_calls,
            },
        )


# ---------------------------------------------------------------------------
# HTTP Request Handler (OpenAI + Anthropic + Wizza Studio)
# ---------------------------------------------------------------------------
class _WizzaHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, addr: tuple[str, int], handler_cls, rt: _WizzaServerRuntime) -> None:
        self.rt = rt
        super().__init__(addr, handler_cls)


class WizzaHTTPHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        return  # Keep live Wizza console spotless (telemetry printed by engine)

    def _cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, X-API-Key, anthropic-version")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

    def _send_json(self, code: int, obj: Any) -> None:
        if code >= 400:
            lvl = "ERROR:" if code >= 500 else "WARN:"
            msg = ""
            if isinstance(obj, dict):
                err = obj.get("error")
                msg = str(err.get("message") if isinstance(err, dict) else (err or ""))[:120]
            print(
                f"[wizza] {time.strftime('%H:%M:%S')}  {lvl} HTTP {code}  {self.command} {self.path}  {msg}".rstrip(),
                flush=True,
            )
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self._cors_headers()
        try:
            self.end_headers()
            self.wfile.write(data)
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            # Closing Studio can cancel an in-flight telemetry poll.
            if not self.path.startswith("/api/wizza/telemetry"):
                raise
            self.close_connection = True

    def _send_text(self, code: int, text: str, ctype: str = "text/plain; charset=utf-8") -> None:
        data = text.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self._cors_headers()
        self.end_headers()
        self.wfile.write(data)

    def _read_json(self) -> dict[str, Any]:
        te = (self.headers.get("Transfer-Encoding") or "").lower()
        if "chunked" in te:
            chunks: list[bytes] = []
            while True:
                line = self.rfile.readline()
                if not line:
                    break
                sz_str = line.split(b";", 1)[0].strip()
                if not sz_str:
                    continue
                sz = int(sz_str, 16)
                if sz == 0:
                    self.rfile.readline()
                    break
                chunks.append(self.rfile.read(sz))
                self.rfile.readline()
            raw = b"".join(chunks)
            return json.loads(raw.decode("utf-8")) if raw else {}
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(raw.decode("utf-8")) if raw else {}

    def _check_auth(self) -> bool:
        key = self.server.rt.api_key  # type: ignore[attr-defined]
        if not key:
            return True
        auth = self.headers.get("Authorization") or ""
        xkey = self.headers.get("x-api-key") or self.headers.get("X-API-Key") or ""
        if auth == f"Bearer {key}" or xkey == key:
            return True
        self._send_json(401, {"error": {"message": "Unauthorized", "type": "authentication_error"}})
        return False

    def _serve_file(self, path: Path) -> None:
        if not path.is_file():
            self._send_json(404, {"error": {"message": "Not found"}})
            return
        data = path.read_bytes()
        ctype = CONTENT_TYPES.get(path.suffix.lower(), "application/octet-stream")
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self._cors_headers()
        self.end_headers()
        self.wfile.write(data)

    def _start_sse(self) -> None:
        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self._cors_headers()
        self.end_headers()

    def _sse_send(self, payload: str) -> None:
        self.wfile.write(payload.encode("utf-8"))
        self.wfile.flush()

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Content-Length", "0")
        self._cors_headers()
        self.end_headers()

    def do_GET(self) -> None:
        rt: _WizzaServerRuntime = self.server.rt  # type: ignore[attr-defined]
        parsed = urlsplit(self.path)
        p = parsed.path
        qs = parse_qs(parsed.query)

        if p in ("/", "/index.html"):
            self._serve_file(WEB_DIR / "index.html")
            return

        if p.startswith("/wizza-assets/"):
            rel = p[len("/wizza-assets/") :].lstrip("/")
            target = (WEB_DIR / rel).resolve()
            if str(target).startswith(str(WEB_DIR.resolve())) and target.is_file():
                self._serve_file(target)
                return
            self._send_json(404, {"error": {"message": "Asset not found"}})
            return

        if p == "/health":
            ready = rt.images and wizza_vision.projector_status()
            self._send_json(200, {
                "status": "ok",
                "max_context": rt.engine.max_context,
                "model": rt.model,
                "family": rt.family,
                "images": bool(ready),
                "vision_verifying": ready is None,
                "vision_setup": rt.images and not ready,
                "vision_error": getattr(rt, "vision_error", "") or ("Projector missing or checksum mismatch." if rt.images and ready is False else None),
                "vision_tokenizer_repaired": bool(getattr(getattr(rt, "tok", None), "vision_repaired", False)),
                "vision_bytes": wizza_vision.download_bytes() if rt.images else 0,
                "api_key": bool(rt.api_key),
                "image_generation": False,
                "loaded": rt.engine.loaded,
                "service": "wizza",
            })
            return

        if p == "/v1/models":
            if not self._check_auth():
                return
            now = int(time.time())
            # Accept aliases on requests without advertising duplicate models to clients.
            print(
                f"[wizza] {time.strftime('%H:%M:%S')}  GET     /v1/models  -> 200 (1 model)",
                flush=True,
            )
            ctx = rt.engine.max_context
            self._send_json(200, {
                "object": "list",
                "data": [{"id": rt.model, "object": "model", "created": now, "owned_by": "wizza-hypercore",
                          "max_model_len": ctx, "context_length": ctx,
                          "max_context_length": ctx, "meta": {"n_ctx": ctx}}],
            })
            return

        if p == "/metrics":
            eng = rt.log_parser.poll(compact=True)
            if hasattr(rt.engine, "telemetry_overlay"):
                eng = {**eng, **rt.engine.telemetry_overlay()}
            lines = [
                f"wizza_model_loaded {1 if rt.engine.loaded else 0}",
                f"wizza_requests_total {eng.get('requests_total', 0)}",
                f"wizza_last_decode_tok_s {eng.get('last_decode_tok_s', 0.0)}",
                f"wizza_expert_cache_hit_pct {eng.get('expert_hit_rate_pct', 0.0)}",
                f"wizza_expert_slots_active {eng.get('expert_slots_active', 0)}",
                f"wizza_kv_cells_active {eng.get('kv_cells_active', 0)}",
            ]
            self._send_text(200, "\n".join(lines) + "\n")
            return

        if p == "/api/wizza/telemetry":
            compact = qs.get("compact", ["0"])[0] == "1"
            gpu_now = rt.nvml.read() if rt.nvml.ok() else {}
            sys_now = rt.win_sys.read()
            eng_now = rt.log_parser.poll(compact=compact)
            if hasattr(rt.engine, "telemetry_overlay"):
                eng_now = {**eng_now, **rt.engine.telemetry_overlay()}
            if rt.engine_kind in ("nemo_native", "muse_native", "qwen4_native"):
                eng_now["recent_logs"] = []
                if not compact:
                    events = display.recent()
                    eng_now["log_events"] = events
                    eng_now["recent_logs"] = [f"{e['time']}  {e['tag']:<7} {e['message']}" for e in events]
            model_state = rt.engine.model_state_snapshot()
            with rt.series_lock:
                history = {k: list(v) for k, v in rt.gpu_series.items()}
            latest_bench = None
            if BENCH_FILE.is_file():
                try:
                    latest_bench = json.loads(BENCH_FILE.read_text(encoding="utf-8"))
                except Exception:
                    pass
            disp_host = "127.0.0.1" if rt.host in ("0.0.0.0", "::", "") else rt.host
            self._send_json(200, {
                "status": "online" if rt.engine.loaded else "loading",
                "engine": str(rt.cfg.get("engine_brand") or "WIZZA ENGINE v2.5.22 | HYPERCORE"),
                "model": rt.model,
                "aliases": list(rt.aliases),
                "max_context": rt.engine.max_context,
                "openai_base_url": f"http://{disp_host}:{rt.port}/v1",
                "anthropic_base_url": f"http://{disp_host}:{rt.port}",
                "studio_url": f"http://{disp_host}:{rt.port}/",
                "gpu": {
                    "name": rt.gpu_name,
                    "arch": rt.gpu_arch,
                    "util_pct": gpu_now.get("util") or 0,
                    "vram_used_mib": round((gpu_now.get("mem_used") or 0) / 1048576.0, 1),
                    "vram_total_mib": round((gpu_now.get("mem_total") or 0) / 1048576.0, 1),
                    "temp_c": gpu_now.get("temp") or 0,
                    "power_w": round(gpu_now.get("power") or 0.0, 1),
                    "power_limit_w": round(gpu_now.get("power_limit") or 220.0, 1),
                    "pcie_gen": gpu_now.get("pcie_gen") or 4,
                    "pcie_gen_max": gpu_now.get("pcie_gen_max") or 4,
                    "pcie_width": gpu_now.get("pcie_width") or 16,
                    "pcie_rx_mb_s": round(gpu_now.get("pcie_rx_mb") or 0.0, 1),
                    "pcie_tx_mb_s": round(gpu_now.get("pcie_tx_mb") or 0.0, 1),
                    "series": history,
                    "available": bool(gpu_now.get("mem_total")),
                },
                "system": sys_now,
                "autotune": _active_tune(rt),
                "hypercore": eng_now,
                "model_state": model_state,
                "latest_benchmark": latest_bench,
                "baselines": ARCHITECTURE_SPEC["baselines"],
            })
            return

        if p == "/api/wizza/architecture":
            disp_host = "127.0.0.1" if rt.host in ("0.0.0.0", "::", "") else rt.host
            self._send_json(200, {
                **_active_architecture(rt),
                "autotune": _active_tune(rt),
                "openai_base_url": f"http://{disp_host}:{rt.port}/v1",
                "endpoints": [
                    {"method": "POST", "path": "/v1/chat/completions", "desc": "OpenAI Chat Completions (SSE Stream, Tools, Thinking)"},
                    {"method": "POST", "path": "/v1/completions", "desc": "OpenAI Legacy Text Completions"},
                    {"method": "POST", "path": "/v1/responses", "desc": "OpenAI Responses API"},
                    {"method": "GET", "path": "/v1/models", "desc": "Current model"},
                    {"method": "POST", "path": "/v1/messages", "desc": "Anthropic Messages API (Claude Code compatible)"},
                    {"method": "GET", "path": "/api/wizza/telemetry", "desc": "Real-time Wizza HyperCore + NVML Telemetry"},
                    {"method": "POST", "path": "/api/wizza/benchmark", "desc": "Built-in Live Streaming Benchmark Suite"},
                    {"method": "GET", "path": "/health", "desc": "Health & Readiness Probe"},
                ],
            })
            return

        if p == "/api/wizza/benchmark":
            if BENCH_FILE.is_file():
                try:
                    self._send_json(200, json.loads(BENCH_FILE.read_text(encoding="utf-8")))
                    return
                except Exception:
                    pass
            self._send_json(200, {"runs": [], "baselines": ARCHITECTURE_SPEC["baselines"]})
            return

        self._send_json(404, {"error": {"message": f"Unknown path: {p}"}})

    def do_POST(self) -> None:
        rt: _WizzaServerRuntime = self.server.rt  # type: ignore[attr-defined]
        p = urlsplit(self.path).path

        if p == "/api/wizza/benchmark":
            try:
                opts = self._read_json()
            except Exception:
                opts = {}
            mode = str(opts.get("mode") or "quick")
            disp_host = "127.0.0.1" if rt.host in ("0.0.0.0", "::", "") else rt.host
            print(
                f"[wizza] {time.strftime('%H:%M:%S')}  BENCH   POST /api/wizza/benchmark  mode={mode}",
                flush=True,
            )
            try:
                rep = run_wizza_benchmark(f"http://{disp_host}:{rt.port}", rt.model, mode=mode)
                print(
                    f"[wizza] {time.strftime('%H:%M:%S')}  BENCH   finished: median={rep.get('median_prose_tok_s', 0):.1f} tok/s  "
                    f"peak={rep.get('peak_tok_s', 0):.1f} tok/s  best_TTFT={rep.get('best_ttft_ms', 0):.0f} ms  "
                    f"391={'PASS' if rep.get('arithmetic_391_verified') else 'FAIL'}",
                    flush=True,
                )
                self._send_json(200, rep)
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
            return

        if not self._check_auth():
            return

        if p == "/api/wizza/vision":
            # Require a same-origin Studio request with an empty body. No URL or path input.
            if (self.headers.get("X-Wizza-Attachment") != "vision"
                    or self.headers.get("Sec-Fetch-Site", "same-origin") != "same-origin"
                    or self.headers.get("Content-Length", "0") != "0"
                    or self.headers.get("Transfer-Encoding") or not rt.images):
                self.close_connection = True
                self._send_json(400, {"error": {"message": getattr(rt, "vision_error", "") or "Invalid Studio vision request."}})
                return
            try:
                wizza_vision.ensure_projector()
            except (OSError, subprocess.SubprocessError):
                self._send_json(503, {"error": {"message": "Could not prepare Qwen4 vision. Check your connection and free space, then attach again."}})
                return
            self._send_json(200, {"ready": True})
            return

        if p == "/api/wizza/attachments":
            from wizza_documents import handle_document
            handle_document(self)
            return
        try:
            body = self._read_json()
            if not isinstance(body, dict):
                raise ValueError("Expected a JSON object")
        except Exception as exc:
            self._send_json(400, {"error": {"message": f"Invalid JSON: {exc}", "type": "invalid_request_error"}})
            return

        if p in ("/v1/chat/completions", "/v1/completions", "/v1/responses", "/v1/messages"):
            try:
                body["reasoning_budget_tokens"] = _reasoning_budget(body)
            except ValueError as exc:
                self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                return
            req_model = str(body.get("model") or rt.model)
            requested = f"  requested={ascii(req_model[:128])}" if req_model != rt.model and req_model not in rt.aliases else ""
            stream_flag = "on" if bool(body.get("stream", False)) else "off"
            n_msgs = len(body.get("messages") or []) if isinstance(body.get("messages"), list) else None
            msg_part = f"  msgs={n_msgs}" if n_msgs is not None else ""
            tools_part = f"  tools={len(body['tools'])}" if isinstance(body.get("tools"), list) and body["tools"] else ""
            print(
                f"[wizza] {time.strftime('%H:%M:%S')}  POST    {p}  model={rt.model}{requested}  stream={stream_flag}{msg_part}{tools_part}",
                flush=True,
            )

        if p == "/v1/chat/completions":
            self._handle_openai_chat(rt, body)
        elif p == "/v1/completions":
            self._handle_openai_completions(rt, body)
        elif p == "/v1/responses":
            try:
                self._handle_openai_responses(rt, body)
            except EngineError as exc:
                self._send_json(exc.status_code, {"error": {"message": str(exc), "type": exc.error_type}})
        elif p == "/v1/messages":
            self._handle_anthropic_messages(rt, body)
        else:
            self._send_json(404, {"error": {"message": f"Unknown endpoint: {p}"}})

    def _handle_openai_chat(self, rt: _WizzaServerRuntime, body: dict[str, Any]) -> None:
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            self._send_json(400, {"error": {"message": "`messages` must be a non-empty list", "type": "invalid_request_error"}})
            return
        raw_max = body.get("max_completion_tokens") if body.get("max_completion_tokens") is not None else body.get("max_tokens")
        max_tokens = _output_limit(rt.engine.max_context, raw_max)
        stream = bool(body.get("stream", False))
        options = body.get("stream_options") or {}
        include_usage = bool(options.get("include_usage", True))
        progress = stream and options.get("wizza_progress") is True
        ctk = body.get("chat_template_kwargs") if isinstance(body.get("chat_template_kwargs"), dict) else {}
        reasoning_effort = _request_effort(body)
        enable_thinking = body.get("enable_thinking", ctk.get("enable_thinking"))
        tools = body.get("tools") if isinstance(body.get("tools"), list) else None
        stops = _parse_stop_list(body.get("stop"))
        sampling = _extract_sampling(body)
        model_id = str(body.get("model") or rt.model)
        cid = f"chatcmpl-wizza-{uuid.uuid4().hex[:12]}"
        created = int(time.time())
        cancel_ev = threading.Event()

        try:
            gen = rt.generate_chat_stream(
                messages,
                buffered=not stream,
                wizza_progress=progress,
                max_tokens=max_tokens,
                sampling=sampling,
                tools=tools,
                reasoning_effort=reasoning_effort,
                enable_thinking=enable_thinking,
                requested_thinking_budget=body.get("reasoning_budget_tokens"),
                qwen4_native=body.get("qwen4_native") is True,
                stops=stops,
                cancel_ev=cancel_ev,
            )
            if not stream:
                content_parts: list[str] = []
                reason_parts: list[str] = []
                done_meta: dict[str, Any] = {}
                for kind, val in gen:
                    if kind == "content":
                        content_parts.append(val)
                    elif kind == "reasoning":
                        reason_parts.append(val)
                    elif kind == "done":
                        done_meta = val
                msg_obj: dict[str, Any] = {"role": "assistant", "content": "".join(content_parts) or None}
                if reason_parts:
                    msg_obj["reasoning_content"] = "".join(reason_parts)
                if done_meta.get("tool_calls"):
                    msg_obj["tool_calls"] = [
                        {"id": tc["id"], "type": "function", "function": tc["function"]}
                        for tc in done_meta["tool_calls"]
                    ]
                elif msg_obj["content"] is None:
                    msg_obj["content"] = ""
                pt = int(done_meta.get("prompt_tokens") or 0)
                ct = int(done_meta.get("completion_tokens") or 0)
                self._send_json(200, {
                    "id": cid,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_id,
                    "choices": [{"index": 0, "message": msg_obj, "finish_reason": done_meta.get("finish_reason", "stop")}],
                    "usage": {
                        "prompt_tokens": pt,
                        "completion_tokens": ct,
                        "total_tokens": pt + ct,
                        "prompt_tokens_details": {"cached_tokens": int(done_meta.get("cached_tokens") or 0)},
                        "completion_tokens_details": _completion_details(done_meta),
                    },
                })
                return

            sse_started = False
            done_sent = False
            role_sent = False

            def _ensure_sse() -> None:
                nonlocal sse_started
                if not sse_started:
                    self._start_sse()
                    sse_started = True

            for kind, val in gen:
                _ensure_sse()
                if kind in ("content", "reasoning") or (progress and kind == "tool_preview"):
                    delta: dict[str, Any] = {}
                    if not role_sent:
                        delta["role"] = "assistant"
                        role_sent = True
                    field = {"content": "content", "reasoning": "reasoning_content", "tool_preview": "wizza_tool_delta"}[kind]
                    delta[field] = val
                    chunk = {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                    }
                    self._sse_send(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n")
                elif kind == "done":
                    if val.get("tool_calls"):
                        for tc_i, tc in enumerate(val["tool_calls"]):
                            tc_out = dict(tc)
                            tc_out.setdefault("index", tc_i)
                            delta = {"tool_calls": [tc_out]}
                            if not role_sent:
                                delta["role"] = "assistant"
                                role_sent = True
                            chunk = {
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id,
                                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                            }
                            self._sse_send(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n")
                    fin_chunk: dict[str, Any] = {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": val.get("finish_reason", "stop")}],
                    }
                    self._sse_send(f"data: {json.dumps(fin_chunk, ensure_ascii=False)}\n\n")
                    if include_usage:
                        pt = int(val.get("prompt_tokens") or 0)
                        ct = int(val.get("completion_tokens") or 0)
                        uchunk = {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [],
                            "usage": {
                                "prompt_tokens": pt,
                                "completion_tokens": ct,
                                "total_tokens": pt + ct,
                                "prompt_tokens_details": {"cached_tokens": int(val.get("cached_tokens") or 0)},
                                "completion_tokens_details": _completion_details(val),
                            },
                        }
                        if progress and val.get("decode_ms", 0) > 0:
                            uchunk["usage"]["wizza_decode"] = {"tokens": val["decode_tokens"], "ms": val["decode_ms"]}
                        self._sse_send(f"data: {json.dumps(uchunk, ensure_ascii=False)}\n\n")
                    self._sse_send("data: [DONE]\n\n")
                    done_sent = True
            if sse_started and not done_sent:
                fin_chunk = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                self._sse_send(f"data: {json.dumps(fin_chunk, ensure_ascii=False)}\n\n")
                self._sse_send("data: [DONE]\n\n")
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            cancel_ev.set()
        except EngineError as exc:
            err_obj: dict[str, Any] = {"message": str(exc), "type": exc.error_type}
            if exc.error_code:
                err_obj["code"] = exc.error_code
            print(
                f"[wizza] {time.strftime('%H:%M:%S')}  WARN: HTTP {exc.status_code} {exc.error_code or exc.error_type}: {str(exc)[:160]}",
                flush=True,
            )
            if not stream or not sse_started:
                self._send_json(exc.status_code, {"error": err_obj})
            else:
                try:
                    self._sse_send(f"data: {json.dumps({'error': err_obj}, ensure_ascii=False)}\n\n")
                    self._sse_send("data: [DONE]\n\n")
                except Exception:
                    pass
        except Exception as exc:
            print(f"[wizza] {time.strftime('%H:%M:%S')}  ERROR: /v1/chat/completions: {str(exc)[:160]}", flush=True)
            if not stream or not sse_started:
                self._send_json(500, {"error": {"message": str(exc), "type": "server_error"}})
            else:
                try:
                    self._sse_send(f"data: {json.dumps({'error': {'message': str(exc), 'type': 'server_error'}}, ensure_ascii=False)}\n\n")
                    self._sse_send("data: [DONE]\n\n")
                except Exception:
                    pass

    def _handle_openai_completions(self, rt: _WizzaServerRuntime, body: dict[str, Any]) -> None:
        prompt = body.get("prompt", "")
        if isinstance(prompt, list):
            prompt = prompt[0] if prompt else ""
        chat_body = dict(body)
        chat_body["messages"] = [{"role": "user", "content": str(prompt)}]
        max_tokens = _output_limit(rt.engine.max_context, body.get("max_tokens"))
        stream = bool(body.get("stream", False))
        stops = _parse_stop_list(body.get("stop"))
        sampling = _extract_sampling(body)
        model_id = str(body.get("model") or rt.model)
        cid = f"cmpl-wizza-{uuid.uuid4().hex[:12]}"
        created = int(time.time())
        cancel_ev = threading.Event()

        try:
            gen = rt.generate_chat_stream(
                chat_body["messages"],
                buffered=not stream,
                max_tokens=max_tokens,
                sampling=sampling,
                reasoning_effort=_request_effort(body) or "none",
                requested_thinking_budget=body.get("reasoning_budget_tokens"),
                qwen4_native=body.get("qwen4_native") is True,
                stops=stops,
                cancel_ev=cancel_ev,
            )
            if not stream:
                out_txt: list[str] = []
                done_meta: dict[str, Any] = {}
                for kind, val in gen:
                    if kind == "content":
                        out_txt.append(val)
                    elif kind == "done":
                        done_meta = val
                pt = int(done_meta.get("prompt_tokens") or 0)
                ct = int(done_meta.get("completion_tokens") or 0)
                self._send_json(200, {
                    "id": cid,
                    "object": "text_completion",
                    "created": created,
                    "model": model_id,
                    "choices": [{"text": "".join(out_txt), "index": 0, "logprobs": None, "finish_reason": done_meta.get("finish_reason", "stop")}],
                    "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct},
                })
                return

            sse_started = False
            for kind, val in gen:
                if not sse_started:
                    self._start_sse()
                    sse_started = True
                if kind == "content":
                    chunk = {
                        "id": cid,
                        "object": "text_completion",
                        "created": created,
                        "model": model_id,
                        "choices": [{"text": val, "index": 0, "logprobs": None, "finish_reason": None}],
                    }
                    self._sse_send(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n")
                elif kind == "done":
                    pt = int(val.get("prompt_tokens") or 0)
                    ct = int(val.get("completion_tokens") or 0)
                    chunk = {
                        "id": cid,
                        "object": "text_completion",
                        "created": created,
                        "model": model_id,
                        "choices": [{"text": "", "index": 0, "logprobs": None, "finish_reason": val.get("finish_reason", "stop")}],
                        "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct},
                    }
                    self._sse_send(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n")
                    self._sse_send("data: [DONE]\n\n")
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            cancel_ev.set()
        except EngineError as exc:
            err_obj: dict[str, Any] = {"message": str(exc), "type": exc.error_type}
            if exc.error_code:
                err_obj["code"] = exc.error_code
            if not stream or not sse_started:
                self._send_json(exc.status_code, {"error": err_obj})
        except Exception as exc:
            if not stream or not sse_started:
                self._send_json(500, {"error": {"message": str(exc)}})

    def _handle_openai_responses(self, rt: _WizzaServerRuntime, body: dict[str, Any]) -> None:
        inp = body.get("input", "")
        msgs: list[dict[str, Any]] = []
        if body.get("instructions"):
            msgs.append({"role": "system", "content": str(body["instructions"])})
        if isinstance(inp, str):
            msgs.append({"role": "user", "content": inp})
        elif isinstance(inp, list):
            for item in inp:
                if isinstance(item, dict):
                    msgs.append({"role": item.get("role", "user"), "content": item.get("content", "")})
                else:
                    msgs.append({"role": "user", "content": str(item)})
        max_tokens = _output_limit(rt.engine.max_context, body.get("max_output_tokens"))
        sampling = _extract_sampling(body)
        model_id = str(body.get("model") or rt.model)
        rid = f"resp_wizza_{uuid.uuid4().hex[:12]}"
        text_parts: list[str] = []
        done_meta: dict[str, Any] = {}
        for kind, val in rt.generate_chat_stream(
            msgs, buffered=True, max_tokens=max_tokens, sampling=sampling, reasoning_effort=_request_effort(body),
            enable_thinking=body.get("enable_thinking"),
            requested_thinking_budget=body.get("reasoning_budget_tokens"),
            qwen4_native=body.get("qwen4_native") is True,
        ):
            if kind == "content":
                text_parts.append(val)
            elif kind == "done":
                done_meta = val
        full = "".join(text_parts)
        pt = int(done_meta.get("prompt_tokens") or 0)
        ct = int(done_meta.get("completion_tokens") or 0)
        self._send_json(200, {
            "id": rid,
            "object": "response",
            "created_at": int(time.time()),
            "status": "completed",
            "model": model_id,
            "output_text": full,
            "output": [{"type": "message", "id": f"msg_{uuid.uuid4().hex[:10]}", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "text": full}]}],
            "usage": {"input_tokens": pt, "output_tokens": ct, "total_tokens": pt + ct},
        })

    def _handle_anthropic_messages(self, rt: _WizzaServerRuntime, body: dict[str, Any]) -> None:
        """Anthropic /v1/messages endpoint (compatible with Claude Code & Anthropic SDK)."""
        raw_msgs = body.get("messages")
        if not isinstance(raw_msgs, list) or not raw_msgs:
            self._send_json(400, {"type": "error", "error": {"type": "invalid_request_error", "message": "messages required"}})
            return

        oai_msgs: list[dict[str, Any]] = []
        sys_prompt = body.get("system")
        if isinstance(sys_prompt, str) and sys_prompt:
            oai_msgs.append({"role": "system", "content": sys_prompt})
        elif isinstance(sys_prompt, list):
            stxt = "\n".join(b.get("text", "") for b in sys_prompt if isinstance(b, dict) and b.get("type") == "text")
            if stxt:
                oai_msgs.append({"role": "system", "content": stxt})

        for m in raw_msgs:
            role = m.get("role", "user")
            content = m.get("content")
            if isinstance(content, str):
                oai_msgs.append({"role": role, "content": content})
            elif isinstance(content, list):
                text_buf: list[str] = []
                tool_calls: list[dict[str, Any]] = []
                tool_results: list[dict[str, Any]] = []
                thinking_buf: list[str] = []
                for blk in content:
                    if not isinstance(blk, dict):
                        continue
                    bt = blk.get("type")
                    if bt == "text":
                        text_buf.append(blk.get("text", ""))
                    elif bt == "thinking":
                        thinking_buf.append(blk.get("thinking", ""))
                    elif bt == "tool_use":
                        tool_calls.append({
                            "id": blk.get("id") or f"call_{uuid.uuid4().hex[:8]}",
                            "type": "function",
                            "function": {"name": blk.get("name", ""), "arguments": blk.get("input") or {}},
                        })
                    elif bt == "tool_result":
                        rc = blk.get("content", "")
                        if isinstance(rc, list):
                            rc = "\n".join(x.get("text", "") for x in rc if isinstance(x, dict))
                        tool_results.append({"role": "tool", "tool_call_id": blk.get("tool_use_id", ""), "content": str(rc)})
                if role == "assistant":
                    msg_d: dict[str, Any] = {"role": "assistant", "content": "\n".join(text_buf)}
                    if thinking_buf:
                        msg_d["reasoning_content"] = "\n".join(thinking_buf)
                    if tool_calls:
                        msg_d["tool_calls"] = tool_calls
                    oai_msgs.append(msg_d)
                else:
                    if text_buf:
                        oai_msgs.append({"role": role, "content": "\n".join(text_buf)})
                    oai_msgs.extend(tool_results)

        oai_tools = None
        if isinstance(body.get("tools"), list) and body["tools"]:
            oai_tools = [
                {
                    "type": "function",
                    "function": {
                        "name": t.get("name", ""),
                        "description": t.get("description", ""),
                        "parameters": t.get("input_schema") or {"type": "object", "properties": {}},
                    },
                }
                for t in body["tools"]
                if isinstance(t, dict)
            ]

        enable_thinking = _message_thinking(body)
        max_tokens = _output_limit(rt.engine.max_context, body.get("max_tokens"))
        stream = bool(body.get("stream", False))
        stops = _parse_stop_list(body.get("stop_sequences"))
        sampling = _extract_sampling(body)
        model_id = str(body.get("model") or rt.model)
        mid = f"msg_wizza_{uuid.uuid4().hex[:12]}"
        cancel_ev = threading.Event()

        def _map_stop(fin: str) -> str:
            return {"length": "max_tokens", "tool_calls": "tool_use"}.get(fin, "end_turn")

        try:
            gen = rt.generate_chat_stream(
                oai_msgs,
                buffered=not stream,
                max_tokens=max_tokens,
                sampling=sampling,
                tools=oai_tools,
                enable_thinking=enable_thinking,
                reasoning_effort=_request_effort(body),
                requested_thinking_budget=body.get("reasoning_budget_tokens"),
                qwen4_native=body.get("qwen4_native") is True,
                stops=stops,
                cancel_ev=cancel_ev,
            )
            if not stream:
                t_parts: list[str] = []
                r_parts: list[str] = []
                done_meta: dict[str, Any] = {}
                for kind, val in gen:
                    if kind == "content":
                        t_parts.append(val)
                    elif kind == "reasoning":
                        r_parts.append(val)
                    elif kind == "done":
                        done_meta = val
                blocks: list[dict[str, Any]] = []
                if r_parts:
                    blocks.append({"type": "thinking", "thinking": "".join(r_parts)})
                if t_parts or not done_meta.get("tool_calls"):
                    blocks.append({"type": "text", "text": "".join(t_parts)})
                for tc in done_meta.get("tool_calls") or []:
                    try:
                        inp_obj = json.loads(tc["function"]["arguments"])
                    except Exception:
                        inp_obj = {}
                    blocks.append({"type": "tool_use", "id": tc["id"], "name": tc["function"]["name"], "input": inp_obj})
                self._send_json(200, {
                    "id": mid,
                    "type": "message",
                    "role": "assistant",
                    "model": model_id,
                    "content": blocks,
                    "stop_reason": _map_stop(done_meta.get("finish_reason", "stop")),
                    "stop_sequence": None,
                    "usage": {
                        "input_tokens": int(done_meta.get("prompt_tokens") or 0),
                        "output_tokens": int(done_meta.get("completion_tokens") or 0),
                    },
                })
                return

            sse_started = False
            blk_idx = 0
            open_type: str | None = None

            def emit_ev(ev: str, data: dict[str, Any]) -> None:
                nonlocal sse_started
                if not sse_started:
                    self._start_sse()
                    sse_started = True
                self._sse_send(f"event: {ev}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n")

            def close_block() -> None:
                nonlocal open_type, blk_idx
                if open_type is not None:
                    emit_ev("content_block_stop", {"type": "content_block_stop", "index": blk_idx})
                    blk_idx += 1
                    open_type = None

            for kind, val in gen:
                if kind == "meta":
                    emit_ev("message_start", {
                        "type": "message_start",
                        "message": {
                            "id": mid,
                            "type": "message",
                            "role": "assistant",
                            "model": model_id,
                            "content": [],
                            "stop_reason": None,
                            "stop_sequence": None,
                            "usage": {"input_tokens": int(val.get("prompt_tokens") or 0), "output_tokens": 0},
                        },
                    })
                elif kind == "reasoning":
                    if open_type != "thinking":
                        close_block()
                        open_type = "thinking"
                        emit_ev("content_block_start", {"type": "content_block_start", "index": blk_idx, "content_block": {"type": "thinking", "thinking": ""}})
                    emit_ev("content_block_delta", {"type": "content_block_delta", "index": blk_idx, "delta": {"type": "thinking_delta", "thinking": val}})
                elif kind == "content":
                    if open_type != "text":
                        close_block()
                        open_type = "text"
                        emit_ev("content_block_start", {"type": "content_block_start", "index": blk_idx, "content_block": {"type": "text", "text": ""}})
                    emit_ev("content_block_delta", {"type": "content_block_delta", "index": blk_idx, "delta": {"type": "text_delta", "text": val}})
                elif kind == "done":
                    close_block()
                    for tc in val.get("tool_calls") or []:
                        emit_ev("content_block_start", {
                            "type": "content_block_start",
                            "index": blk_idx,
                            "content_block": {"type": "tool_use", "id": tc["id"], "name": tc["function"]["name"], "input": {}},
                        })
                        emit_ev("content_block_delta", {
                            "type": "content_block_delta",
                            "index": blk_idx,
                            "delta": {"type": "input_json_delta", "partial_json": tc["function"]["arguments"]},
                        })
                        emit_ev("content_block_stop", {"type": "content_block_stop", "index": blk_idx})
                        blk_idx += 1
                    emit_ev("message_delta", {
                        "type": "message_delta",
                        "delta": {"stop_reason": _map_stop(val.get("finish_reason", "stop")), "stop_sequence": None},
                        "usage": {"output_tokens": int(val.get("completion_tokens") or 0)},
                    })
                    emit_ev("message_stop", {"type": "message_stop"})
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            cancel_ev.set()
        except EngineError as exc:
            err_type = "invalid_request_error" if exc.status_code == 400 else "api_error"
            print(
                f"[wizza] {time.strftime('%H:%M:%S')}  WARN: HTTP {exc.status_code} {exc.error_code or err_type}: {str(exc)[:160]}",
                flush=True,
            )
            if not stream or not sse_started:
                self._send_json(exc.status_code, {"type": "error", "error": {"type": err_type, "message": str(exc)}})
            else:
                try:
                    emit_ev("error", {"type": "error", "error": {"type": err_type, "message": str(exc)}})
                except Exception:
                    pass
        except Exception as exc:
            if not stream or not sse_started:
                self._send_json(500, {"type": "error", "error": {"type": "api_error", "message": str(exc)}})
            else:
                try:
                    emit_ev("error", {"type": "error", "error": {"type": "api_error", "message": str(exc)}})
                except Exception:
                    pass


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
def _watch_owner_stdin(srv: _WizzaHTTPServer) -> None:
    try:
        while sys.stdin.read(1):
            pass
    except Exception:
        pass
    threading.Thread(target=srv.shutdown, daemon=True).start()


def _print_online(rt, cfg, tune_report, disp_host, port, use_color):
    eng_now = rt.log_parser.poll(compact=True)
    if hasattr(rt.engine, "telemetry_overlay"):
        eng_now = {**eng_now, **rt.engine.telemetry_overlay()}
    rt.log_parser.live_mirror = True
    gpu_now = rt.nvml.read() if rt.nvml.ok() else {}
    sys_now = rt.win_sys.read()

    v_used_g = (gpu_now.get("mem_used") or 0) / 1073741824.0
    v_tot_g = (gpu_now.get("mem_total") or 0) / 1073741824.0
    v_free_m = int(eng_now.get("vram_free_loaded_mib") or max(0, (v_tot_g - v_used_g) * 1024.0))
    temp_c = gpu_now.get("temp")
    power_w = gpu_now.get("power")
    therm_str = f"  |  {int(temp_c)}°C  {power_w:.0f}W" if (temp_c is not None and power_w is not None) else ""
    ram_used = float(sys_now.get("ram_used_gib") or 0.0)
    ram_tot = float(sys_now.get("ram_total_gib") or 0.0)
    lp_pct = float(eng_now.get("large_pages_pct") or 0.0)
    slots_act = int(eng_now.get("expert_slots_active") or 0)
    slots_tot = int(eng_now.get("expert_slots_total") or 10240)
    cache_gib = float(eng_now.get("expert_cache_gib") or 0.0)
    kv_act = int(eng_now.get("kv_cells_active") or rt.engine.max_context)
    rule_line = "  " + ("─" * 89)

    print("", flush=True)
    if use_color:
        print(_grad_text(rule_line, ((0, 175, 90), (85, 240, 55), (205, 255, 35))), flush=True)
    else:
        print(rule_line, flush=True)
    vram = (f"{v_used_g:.1f}/{v_tot_g:.1f} GiB ({v_free_m} MiB free)"
            if v_tot_g and gpu_now.get("mem_used") is not None else "unavailable")
    print(f"[wizza] ONLINE  {rt.gpu_name} [{rt.gpu_arch}]  |  VRAM {vram}{therm_str}", flush=True)
    if rt.engine_kind == "muse_native":
        ram = f"{ram_used:.1f}/{ram_tot:.1f} GiB" if ram_tot and sys_now.get("ram_used_gib") is not None else "unavailable"
        res_l = int(eng_now.get("resident_layers") or 52)
        sp_l = int(eng_now.get("spilled_layers") or 0)
        place_s = f"{res_l}/52 GPU resident" if sp_l == 0 else f"{res_l}/52 GPU + {sp_l} async-spilled"
        print(f"[wizza] MEMORY  RAM {ram}  |  100% Wizza Muse CUDA v2 · {place_s}", flush=True)
    elif rt.family == "muse-glimmer":
        ram = f"{ram_used:.1f}/{ram_tot:.1f} GiB" if ram_tot and sys_now.get("ram_used_gib") is not None else "unavailable"
        print(f"[wizza] MEMORY  RAM {ram}  |  {dense_label(cfg)} · {placement(cfg)}", flush=True)
    elif rt.engine_kind in ("llamacpp", "nemo_native", "qwen4_native"):
        print(
            f"[wizza] MEMORY  RAM {ram_used:.1f}/{ram_tot:.1f} GiB  |  "
            f"GPU MoE Cache {slots_act}/{slots_tot} slots",
            flush=True,
        )
    else:
        print(
            f"[wizza] MEMORY  RAM {ram_used:.1f}/{ram_tot:.1f} GiB  |  2MB Large Pages {lp_pct:.1f}%  |  "
            f"MoE Cache {slots_act}/{slots_tot} slots ({cache_gib:.2f} GiB)",
            flush=True,
        )
    kv_label = (tune_report.kv_mode if tune_report else "int8").upper()
    if rt.engine_kind == "muse_native":
        print(
            f"[wizza] ENGINE  Context {rt.engine.max_context:,} tok ({kv_label} Paged KV)  |  "
            f"Mode {eng_now.get('drafter') or cfg.get('drafter_label') or tune_report.drafter_label}",
            flush=True,
        )
    elif rt.family == "muse-glimmer":
        print(f"[wizza] ENGINE  Context {kv_act:,} active / {rt.engine.max_context:,} max  |  {kv_label} KV  |  {draft_label(cfg)}", flush=True)
    else:
        print(
            f"[wizza] ENGINE  Context {rt.engine.max_context:,} tok ({kv_label} KV)  |  "
            f"Mode {eng_now.get('drafter') or cfg.get('drafter_label') or tune_report.drafter_label}",
            flush=True,
        )
    print(
        f"[wizza] STUDIO  http://{disp_host}:{port}/  (Studio + Live Telemetry)",
        flush=True,
    )
    print(
        f"[wizza] API     http://{disp_host}:{port}/v1  (OpenAI Chat/Responses + Anthropic /v1/messages)",
        flush=True,
    )
    print(f"[wizza] MODEL   {rt.model}", flush=True)
    print(f"[wizza] LOGS    {rt.log_path}", flush=True)
    if use_color:
        hdr = "  ── LIVE INFERENCE & HTTP LOG (Ctrl+C to stop) " + ("─" * 43)
        print(_grad_text(hdr, ((205, 255, 35), (85, 240, 55), (0, 175, 90))) + "\n", flush=True)
    else:
        print("  -- LIVE INFERENCE & HTTP LOG (Ctrl+C to stop) " + ("-" * 43) + "\n", flush=True)


CONTEXT_CAPS = tuple(1024 * n for n in (8, 16, 32, 64, 128, 256, 512, 1024))


def apply_context_cap(cfg, report, cap):
    """Honor validated explicit windows and keep other caps within AutoTune."""
    if cap is None:
        return
    if cap not in CONTEXT_CAPS:
        raise ValueError("Unsupported context cap")
    args = cfg["args"]
    llama = str(cfg.get("engine_kind", "")).lower() in ("llamacpp", "nemo_native", "muse_native", "qwen4_native")
    flags = ("-c", "--ctx-size") if llama else ("--max-context", "--max-ctx", "--context")
    indices = [i + 1 for i, arg in enumerate(args) if arg in flags]
    limits = [report.max_context, *(int(args[i]) for i in indices)]
    if llama and cfg.get("max_context"):
        limits.append(int(cfg["max_context"]))
    flash = "flashnext" in str(cfg.get("exe", "")).lower() and cap == 262144
    if llama and cfg.get("desktop_context") == cap and cfg.get("family") in ("muse-glimmer", "nemochonk"):
        if not indices or any(limit != cap for limit in limits):
            raise ValueError("The selected context does not match the AutoTune plan.")
        length = cap
    elif cfg.get("engine_kind") == "qwen4_native":
        if cfg.get("qwen4_native_ctx") != cap:
            raise ValueError("The selected native context does not match the model plan")
        length = cap
    elif cap > 262144 or flash:
        from wizza_router import inspect_gguf
        if llama or "--native" not in args:
            raise ValueError("Extended context requires native Qwen4.")
        model = inspect_gguf(WIZZA_ROOT / args[args.index("--native") + 1])
        if model.arch != "qwen4exp" or model.block_count != (48 if flash else 40) or cap > model.context_length:
            raise ValueError("The loaded GGUF does not support this context length.")
        # Avoid preallocating the full extended window on the GPU.
        if "--kv-resident" not in args:
            args.extend(["--kv-resident", "32768"])
        length = cap
        report.changes.append("Extended native context with KV streaming to host memory")
    else:
        length = min([cap, *(size for size in limits if size > 0)])
    if not indices:
        args.extend([flags[0], str(length)])
    for i in indices:
        args[i] = str(length)
    if not llama and (cap > 262144 or flash) and "--kv-grow" in args:
        args.remove("--kv-grow")
    cfg["max_context"] = report.max_context = length
    report.changes.append(f"Context cap {cap//1024}K, using {length:,} tokens")


def main(argv: list[str] | None = None) -> int:
    use_color = _install_wizza_console()
    ap = argparse.ArgumentParser(description="Wizza Engine v2.5.22 | Standalone HyperCore Gateway")
    ap.add_argument("--config")
    ap.add_argument("--model", default=None, help="Auto-route any model name, folder in models/, or .gguf path")
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--engine", default="wizza")
    ap.add_argument("--reasoning-budget-tokens", type=int, help="Optional thinking budget for enabled reasoning")
    ap.add_argument("--no-draft", action="store_true", help="Compare native target-only decode without DFlash2, MTP or lookup")
    ap.add_argument("--owner-fd", type=int, default=None)
    ap.add_argument("--context-cap", type=int, choices=CONTEXT_CAPS)
    ap.add_argument("--shutdown-timeout", type=float, default=15.0)
    args, _unknown = ap.parse_known_args(argv)
    from wizza_router import NEMO_NAMES, nemo_cli
    if (args.model or "").lower() in NEMO_NAMES:
        try:
            remaining, nano_env = nemo_cli(WIZZA_ROOT, _unknown)
            if remaining:
                ap.error("Unknown Nano arguments " + " ".join(remaining))
            os.environ.update(nano_env)
        except ValueError as exc:
            ap.error(str(exc))

    route_msg: str | None = None
    if args.model or not args.config:
        raw_cfg, cfg_path, route_msg = build_auto_config(args.model or "qwen4", WIZZA_ROOT)
    else:
        cfg_path = Path(args.config)
        if cfg_path.resolve() == (WIZZA_ROOT / "config/wizza-muse-glimmer-30b.json").resolve():
            raw_cfg, cfg_path, route_msg = build_auto_config("muse", WIZZA_ROOT)
        elif cfg_path.resolve() == (WIZZA_ROOT / "config/wizza-qwen38-flashnext.json").resolve():
            raw_cfg, cfg_path, route_msg = build_auto_config("flashnext", WIZZA_ROOT)
        elif cfg_path.resolve() == (WIZZA_ROOT / "config/wizza-mistral5-nano.json").resolve():
            raw_cfg, cfg_path, route_msg = build_auto_config("nemo", WIZZA_ROOT)
        else:
            raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    if args.no_draft:
        # The native planner must see the override before unpacking assets.
        raw_cfg = dict(raw_cfg, disable_qwen_draft=True)
    else:
        raw_cfg = refresh_qwen4_recipe(raw_cfg, cfg_path, WIZZA_ROOT)
    if args.context_cap and raw_cfg.get("family") in ("nemochonk", "muse-glimmer"):
        # Include the chosen window in the KV and layer placement budget.
        raw_cfg["desktop_context"] = args.context_cap
    if args.context_cap and (raw_cfg.get("family") in ("qwen4", "flashnext") or raw_cfg.get("arch") == "qwen4exp"):
        raw_cfg["qwen4_native_ctx"] = args.context_cap
    if args.reasoning_budget_tokens is not None:
        raw_cfg["reasoning_budget_tokens"] = args.reasoning_budget_tokens
    try:
        _reasoning_budget(raw_cfg)
    except ValueError as exc:
        ap.error(str(exc))
    cfg, tune_report = auto_tune_config(raw_cfg, WIZZA_ROOT, cfg_path=cfg_path)
    from wizza_autotune import select_qwen_pipeline
    if select_qwen_pipeline(cfg, WIZZA_ROOT, os.environ):
        os.environ.setdefault("WIZZA_Q4_LEARN", "1")
        tune_report.changes.append(f"{cfg.get('family', 'qwen4')} native pipeline · local build verified")
    apply_context_cap(cfg, tune_report, args.context_cap)
    if args.no_draft and cfg.get("engine_kind") == "nemo_native":
        cfg.update(nemo_draft=None, nemo_race=False, drafter_label="Target only")
        tune_report.drafter_label = "Target only"
    elif args.no_draft and cfg.get("engine_kind") == "muse_native":
        cfg.update(muse_draft=None, drafter_label="Wizza Muse CUDA · Direct")
        tune_report.drafter_label = "Wizza Muse CUDA · Direct"
    elif args.no_draft and cfg.get("engine_kind") == "qwen4_native":
        cfg.update(dflash2_pack=None, disable_qwen_draft=True, drafter_label="Wizza Qwen4/FlashNext CUDA · Direct")
        tune_report.drafter_label = "Wizza Qwen4/FlashNext CUDA · Direct"
    elif args.no_draft:
        if cfg.get("engine_kind") == "llamacpp" or "--native" not in cfg["args"]:
            ap.error("--no-draft requires a native Qwen4 or Flash Next target")
        from wizza_autotune import target_only
        target_only(cfg, tune_report)
    host = args.host or str(cfg.get("host") or "127.0.0.1")
    port = int(args.port or cfg.get("port") or 8090)

    # Fail fast if port is already bound before loading model
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        if sys.platform == "win32":
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            # Match the HTTP server so a closed connection in TIME_WAIT does not block a restart.
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((host, port))
        except OSError:
            print(f"[wizza] ERROR: port {port} is already in use. Close the existing server or run with restart.", flush=True)
            return 2

    from wizza_dense_cache import prepare_dense
    original = cfg
    _print_wizza_logo(use_color)

    def dense_progress(msg):
        # Keep long build/copy operations visible. The selected runtime appears in the banner.
        if not msg.startswith("Muse Dense v2 ·"):
            print(f"[wizza] DENSE     {msg}", flush=True)

    is_inproc_native = cfg.get("engine_kind") in ("nemo_native", "muse_native", "qwen4_native")
    if is_inproc_native:
        decode_trial = False
        draft_trial = False
        class _NoFallback:
            fallback = None
        worker_choice = _NoFallback()
        dense_plan = cfg
        muse_policy = None
    else:
        if cfg.get("_auto_remote"):
            from wizza_router import choose_remote_worker
            cfg = choose_remote_worker(cfg, WIZZA_ROOT)
        from wizza_decode_tune import record_load_failure, tune as tune_decode
        untuned = cfg
        def notify_trial(msg):
            print(f"[wizza] {msg}", flush=True)

        if args.no_draft:
            notify_trial("Native target only · speculative decoding disabled for comparison")
        elif cfg.get("_auto_remote"):
            from wizza_multigpu import tune as tune_link
            cfg = tune_link(cfg, tune_report, WIZZA_ROOT, notify_trial)
        else:
            cfg = tune_decode(cfg, raw_cfg, tune_report, WIZZA_ROOT, notify_trial)
        decode_trial = cfg is not untuned
        import wizza_native_draft as native_draft
        before_draft = cfg
        if not args.no_draft:
            cfg = native_draft.tune(cfg, raw_cfg, tune_report, WIZZA_ROOT, notify_trial)
        draft_trial = cfg is not before_draft
        import wizza_worker_tune as workers
        worker_choice = workers.select(cfg, raw_cfg, tune_report, WIZZA_ROOT, notify_trial)
        import wizza_hypercore_v3
        worker_choice = wizza_hypercore_v3.select(worker_choice, raw_cfg, tune_report, WIZZA_ROOT, notify_trial)
        cfg = worker_choice.config
        dense_plan = cfg
        if cfg.get("engine_kind") != "muse_native":
            cfg = prepare_dense(cfg, WIZZA_ROOT, tune_report, dense_progress)
        muse_policy = None
        if cfg.get("family") == "muse-glimmer" and cfg.get("engine_kind") != "muse_native":
            import wizza_muse_tune
            muse_policy = wizza_muse_tune.select(dense_plan, cfg, WIZZA_ROOT, tune_report, notify_trial)
            if muse_policy:
                cfg = dict(muse_policy.plans[muse_policy.active])
    _print_wizza_banner(cfg_path, cfg, host, port, use_color)
    if cfg.get("engine_kind") == "nemo_native":
        route_msg = f"NemoChonk -> 100% Wizza Native CUDA v2 ({cfg['exe']})"
    elif cfg.get("engine_kind") == "muse_native":
        route_msg = f"Muse Glimmer -> 100% Wizza Native CUDA v2 ({cfg['exe']})"
    elif cfg.get("engine_kind") == "qwen4_native":
        route_msg = f"{cfg.get('family', 'qwen4').title()} -> 100% Wizza Native CUDA v2 ({cfg['exe']})"
    if route_msg and sys.platform.startswith("linux"):
        route_msg = route_msg.replace("wizza-gguf.exe", "wizza-gguf").replace("wizza-engine.exe", "wizza-engine")
    if route_msg and (cfg.get("family") != "muse-glimmer" or cfg.get("engine_kind") == "muse_native"):
        print(f"[wizza] ROUTER    {route_msg}", flush=True)
    for line in console_plan(cfg, tune_report):
        print(line, flush=True)

    while True:
        rt = _WizzaServerRuntime(cfg, cfg_path, host, port, autotune=tune_report)
        try:
            if is_inproc_native:
                display.event("BOOT", f"{cfg['family']} · Native v2 · {cfg['max_context']:,} context")
            rt.engine.start(ready_timeout_s=float(cfg.get("engine_ready_s") or 300.0))
            if hasattr(rt.engine, "native_drafter"):
                tune_report.drafter_label = rt.engine.native_drafter
                if "DFlash2" not in rt.engine.native_drafter:
                    tune_report.adaptive_draft = False
            if rt.engine_kind == "nemo_native" and hasattr(rt.engine, "tuning"):
                tune_report.drafter_label = rt.engine.cfg["drafter_label"]
                tune_report.adaptive_draft = bool(rt.engine.decoder.draft)
                tune_report.prefill_chunk = str(rt.engine.decoder.width)
                tune_report.calibration = rt.engine.tuning["source"]
            elif rt.engine_kind == "muse_native" and getattr(rt.engine, "decoder", None):
                tune_report.drafter_label = rt.engine.cfg["drafter_label"]
                tune_report.adaptive_draft = bool(rt.engine.decoder.has_draft)
                tune_report.prefill_chunk = str(rt.engine.decoder.max_batch)
            elif rt.engine_kind == "qwen4_native" and getattr(rt.engine, "decoder", None):
                tune_report.drafter_label = rt.engine.cfg["drafter_label"]
                tune_report.adaptive_draft = bool(rt.engine.decoder.has_draft)
                tune_report.prefill_chunk = "8"
            rt.runtime_logger.info(
                "server_online",
                engine_kind=rt.engine_kind,
                family=rt.family,
                model=rt.model,
                port=port,
                log_file=rt.log_path.name,
            )
            if muse_policy:
                rt.engine._muse_policy = muse_policy
                muse_policy.check_loaded(rt.engine)
            break
        except Exception as exc:
            rt.shutdown()
            if muse_policy:
                muse_policy.invalidate()
                cfg = muse_policy.plans[0]
                muse_policy = None
                print(f"[wizza] Muse startup failed ({exc}), restoring hardware plan", flush=True)
                continue
            if worker_choice.fallback is not None:
                cfg = worker_choice.restore(tune_report, notify_trial)
                continue
            if draft_trial:
                native_draft.failed(cfg, tune_report)
                draft_trial = False
                cfg = before_draft
                print(f"[wizza] DFlash2 trial failed ({exc}), restoring prior draft", flush=True)
                continue
            if decode_trial:
                record_load_failure(cfg, tune_report)
                if cfg.get("_require_p2p"):
                    tune_report.gpu_transport = "Remote Cache"
                decode_trial = False
                cfg = untuned
                tune_report.warnings.append("RTX decode startup failed. Restored hardware plan.")
                print(f"[wizza] RTX decode startup failed ({exc}), retrying hardware plan", flush=True)
                continue
            if cfg.get("native_dense_v2") and cfg is not original:
                from wizza_dense_cache import select_worker
                print(f"[wizza] Native Dense v2 failed ({exc}), restarting previous worker", flush=True)
                tune_report.changes[:] = [line for line in tune_report.changes if not line.startswith("Native Dense v2")]
                tune_report.warnings.append("Native Dense v2 failed to load. Previous worker restored.")
                tune_report.drafter_label = original.get("drafter_label", "GGUF")
                tune_report.adaptive_draft = False
                cfg = select_worker(original, WIZZA_ROOT, tune_report)
                continue
            if "dense_source" not in cfg:
                print(f"[wizza] ERROR: failed to boot native engine: {exc}", flush=True)
                return 1
            print(f"[wizza] ERROR: packed model failed ({exc}), retrying original GGUF", flush=True)
            cfg = dict(cfg, args=original["args"])
            cfg.pop("dense_source", None)

    srv = _WizzaHTTPServer((host, port), WizzaHTTPHandler, rt)

    def _on_sig(_sig, _frame) -> None:
        print("\n[wizza] shutting down gracefully...", flush=True)
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _on_sig)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _on_sig)
    if args.owner_fd is not None and args.owner_fd == 0:
        threading.Thread(target=_watch_owner_stdin, args=(srv,), daemon=True).start()

    disp_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    _print_online(rt, cfg, tune_report, disp_host, port, use_color)

    try:
        srv.serve_forever(poll_interval=0.25)
    finally:
        srv.server_close()
        rt.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
