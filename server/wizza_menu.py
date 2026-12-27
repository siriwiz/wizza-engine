"""Small, keyboard-driven screens for the Wizza console. No third-party UI packages."""
from __future__ import annotations

import ctypes
from contextlib import nullcontext
from functools import lru_cache
import json
import re
import os
import shutil
import socket
import sys
import time
from http.client import HTTPConnection, HTTPException
from typing import Callable

from wizza_console import keyboard

LIME = (192, 255, 55)
INK = (12, 17, 11)
WHITE = (236, 241, 234)
MUTED = (157, 171, 160)
LINE = (56, 69, 57)
WARN = (255, 194, 94)
RESET = "\033[0m"
Row = tuple[str, str, str]
Fields = list[tuple[str, str]]


def telemetry() -> dict:
    """Read only the local service. Never present another listener as Wizza."""
    # Windows can time out when connecting to an unused loopback port.
    # An exclusive bind checks availability immediately without starting a server.
    try:
        with socket.socket() as probe:
            if os.name == "nt":
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            probe.bind(("127.0.0.1", 8090))
            return {"status": "offline"}
    except OSError:
        pass
    conn = HTTPConnection("127.0.0.1", 8090, timeout=0.8)
    try:
        conn.request("GET", "/health")
        health = json.loads(conn.getresponse().read())
        if not isinstance(health, dict) or health.get("service") != "wizza":
            return {"status": "busy"}
        health["status"] = "online" if health.get("loaded") else "loading"
    except ConnectionRefusedError:
        return {"status": "offline"}
    except (OSError, ValueError, HTTPException):
        return {"status": "busy"}
    finally:
        conn.close()
    try:
        conn.request("GET", "/api/wizza/telemetry?compact=1")
        data = json.loads(conn.getresponse().read())
        if isinstance(data, dict) and data.get("model") == health.get("model"):
            return {**health, **data}
    except (OSError, ValueError, HTTPException):
        pass
    finally:
        conn.close()
    return health


def _clip(text: str, size: int) -> str:
    text = "".join(ch if ch.isprintable() else " " for ch in str(text))
    if size <= 0:
        return ""
    return text if len(text) <= size else text[:size - 1] + "…"


def _ink(text, fg, bg=None, bold=False):
    codes = ["1" if bold else "22", "38", "2", *map(str, fg)]
    if bg:
        codes.extend(["48", "2", *map(str, bg)])
    return "\033[" + ";".join(codes) + "m" + text + RESET


class Console:
    def __init__(self, color: bool):
        self.tty = sys.stdin.isatty() and sys.stdout.isatty()
        self.keys = self.tty
        self.color = color and self.tty
        self.vt = self.color

    def clear(self):
        if not self.tty:
            return
        if self.vt or os.name != "nt":
            # Home + erase below clears only the current screen. Do not erase
            # scrollback or push a copy of the menu into the terminal history.
            print("\033[H\033[J", end="", flush=True)
        else:
            os.system("cls")

    def paint(self, text, fg, bg=None, bold=False):
        return _ink(text, fg, bg, bold) if self.color else text

    def render(self, title: str, status: str, fields: Fields, rows: list[Row],
               index: int, hint: str = "", back: str = "Back") -> str:
        width = min(72, max(28, shutil.get_terminal_size().columns - 6))
        paint = self.paint
        badge = " " + status.upper() + " "
        accent = {"online": LIME, "loading": WARN, "busy": WARN}.get(status, MUTED)
        brand = paint("WIZZA", WHITE, bold=True) + paint(" ENGINE", LIME, bold=True)
        if width >= 44 and shutil.get_terminal_size().lines >= 20:
            mark = ["██     ██", "██ ▄█▄ ██", " ▀██▀██▀ "]
            lines = [
                paint(mark[0], LIME),
                paint(mark[1], LIME) + "  " + brand + paint("  v2.5.16", MUTED)
                + " " * (width - 31 - len(badge)) + paint(badge, INK, accent, True),
                paint(mark[2], LIME),
            ]
        else:
            lines = [brand + " " * (width - 12 - len(badge)) + paint(badge, accent)]
        lines.extend([paint("─" * width, LINE), paint(_clip(title, width), WHITE, bold=True)])
        for label, value in fields:
            span = min(13, width // 3)
            lines.append(paint(_clip(label, span).ljust(span), MUTED)
                         + paint(_clip(value, width - span), WHITE))
        lines.append("")
        for i, (key, label, detail) in enumerate(rows):
            prefix = " " + key.upper() + "   "
            room = width - len(prefix) - 1
            label = _clip(label, room)
            right = room - len(label)
            if i == index and not detail:
                detail = "Enter"
            detail = _clip(detail, right - 2) if right >= 8 else ""
            if i == index and self.color:
                line = paint(prefix + label + detail.rjust(right) + " ", INK, LIME, True)
            else:
                marker = "›" if i == index else " "
                line = (paint(marker + prefix[1:], LIME, bold=True) + paint(label, WHITE)
                        + paint(detail.rjust(right), MUTED))
            lines.append(line)
        if hint:
            lines += ["", paint(_clip(hint, width), WARN)]
        guide = "↑↓ Move    Enter Select" if self.keys else "Type a key + Enter"
        lines += ["", paint(_clip("0  " + back + "    " + guide, width), MUTED)]
        return "\n".join("  " + line.rstrip() for line in lines)

    def choose(self, title: str, status: str, fields: Fields, rows: list[Row], *,
               hint="", back="Back", selected=0, aliases=None,
               refresh: Callable[[], tuple[str, Fields]] | None = None) -> str:
        keys = [row[0] for row in rows]
        index = selected
        self.clear()
        offset = 0
        follow = False
        paused = False
        try:
            with keyboard() if self.keys else nullcontext() as msvcrt:
                while True:
                    frame = self.render(title, status, fields, rows, index, hint, back)
                    height = max(3, shutil.get_terminal_size().lines - 1)
                    lines = frame.splitlines()
                    selected_visible = True
                    if self.keys and len(lines) > height:
                        # Keep the selection in view after arrow presses. Manual paging
                        # remains independent so the user can inspect the hardware rows.
                        current = len(lines) - 2 - (2 if hint else 0) - len(rows) + index
                        if follow:
                            offset = max(current - height + 2, min(offset, current))
                        offset = max(0, min(offset, len(lines) - height))
                        selected_visible = offset <= current < offset + height - 1
                        guide = f"  PgUp/PgDn Scroll   0 {back}"
                        frame = "\n".join(lines[offset:offset + height - 1] + [self.paint(guide, MUTED)])
                    else:
                        offset = 0
                    follow = False
                    if refresh and self.keys:
                        footer = "Space Resume" if paused else "Space Pause"
                        if shutil.get_terminal_size().columns >= 56:
                            frame += self.paint("   " + footer, LIME if paused else MUTED)
                        elif paused:
                            frame = frame.rsplit("\n", 1)[0] + "\n  Paused   Space Resume"
                    if self.vt or self.color:
                        frame = "\033[H" + frame.replace("\n", "\033[K\n") + "\033[J"
                    elif self.tty:
                        self.clear()
                    print(frame, flush=True)
                    if self.keys:
                        if self.color:
                            print("\033[?25l", end="", flush=True)
                        if refresh and not paused:
                            until = time.monotonic() + 2
                            while not msvcrt.kbhit() and time.monotonic() < until:
                                time.sleep(.05)
                            if not msvcrt.kbhit():
                                status, fields = refresh()
                                continue
                        key = msvcrt.getwch()
                        if key in ("\0", "\xe0"):
                            direction = msvcrt.getwch()
                            if direction in ("H", "P"):
                                index = (index + (1 if direction == "P" else -1)) % len(rows)
                                follow = True
                            elif direction in ("I", "Q"):  # Page Up / Page Down
                                offset += (height - 1) * (1 if direction == "Q" else -1)
                            elif direction in ("G", "O"):  # Home / End
                                index = 0 if direction == "G" else len(rows) - 1
                                follow = True
                            continue
                        if key == " " and refresh:
                            paused = not paused
                            continue
                        if key == "\x03":
                            raise KeyboardInterrupt
                        if key in ("\x1b", "\x08"):
                            key = "0"
                        elif key == "\r":
                            if not selected_visible:
                                follow = True
                                continue
                            key = ""
                        elif not key.isalnum():
                            continue
                        else:
                            key = key.lower()
                    else:
                        key = input("  > ").lstrip("\ufeff").strip().lower()
                    if key in ("0", "q", "exit", "quit"):
                        return "0"
                    if not key:
                        return keys[index]
                    key = (aliases or {}).get(key, key)
                    if key in keys:
                        return key
                    hint = "Choose one of the keys shown."
        finally:
            if self.color:
                print("\033[?25h" + RESET, end="", flush=True)
            self.clear()


@lru_cache(maxsize=1)
def _installed_ram() -> float | None:
    if sys.platform == "win32":
        kib = ctypes.c_ulonglong()
        query = getattr(ctypes.windll.kernel32, "GetPhysicallyInstalledSystemMemory", None)
        if query and query(ctypes.byref(kib)) and kib.value:
            return kib.value / 1024**2
    return None


def host_specs(hardware, system: dict, *, live: bool = False) -> Fields:
    brand = getattr(hardware, "cpu_brand", "") or "CPU"
    brand = re.sub(r"\s+\d+-Core Processor$", "", brand.strip()).replace("(R)", "").replace("(TM)", "")
    cores = getattr(hardware, "physical_cores", 0)
    threads = hardware.logical_cores
    topology = f"{cores}C / {threads}T" if cores else f"{threads} threads"
    fields = [("CPU", f"{brand}  ·  {topology}")]
    if len(brand) + len(topology) + 4 > shutil.get_terminal_size().columns - 19:
        fields = [("CPU", brand), ("Cores", topology)]
    if live and system.get("cpu_pct") is not None:
        fields.append(("CPU load", f"{system['cpu_pct']:.1f}%"))
    total = system.get("ram_total_gib") or hardware.ram_total_gib
    used = system.get("ram_used_gib")
    installed = _installed_ram()
    ram = f"{installed:g} GB installed" if installed else f"{total:.1f} GiB usable"
    available = total - used if used is not None else getattr(hardware, "ram_avail_gib", None)
    if available is not None:
        ram += f"  ·  {max(0, available):.1f} GiB available"
    fields.append(("RAM", ram))
    if live and used is not None:
        fields.append(("RAM used", f"{used:.1f} / {total:.1f} GiB"))
    return fields


def performance(data: dict, hardware) -> tuple[str, Fields]:
    status = data["status"]
    tuning = data.get("autotune") or {}
    gpu = data.get("gpu") or {}
    stats = data.get("hypercore") or {}
    card = hardware.primary_gpu
    name = tuning.get("gpu_name") or (card.name if card else "No CUDA GPU detected")
    fields = [("GPU", name.replace("NVIDIA GeForce ", ""))]
    if gpu.get("available"):
        fields.append(("VRAM", f"{gpu['vram_used_mib']/1024:.1f} / {gpu['vram_total_mib']/1024:.1f} GiB"))
        fields.append(("GPU load", f"{gpu['util_pct']}%"))
    elif card:
        fields.append(("VRAM", f"{card.vram_total_gib:.1f} GiB total"))
    fields.extend(host_specs(hardware, data.get("system") or {}, live=True))
    if status in ("online", "loading"):
        fields.append(("Running", data.get("model", "—")))
        plan = tuning.get("plan") or {}
        if plan.get("pool_workers"):
            fields.append(("CPU workers", str(plan["pool_workers"])))
        state = data.get("model_state") or {}
        active = state.get("state") in {"generating", "prefill", "prefilling", "processing"}
        phase = (state.get("phase") or state.get("state") or "Working").title() if active else "Last request"
        fields.append(("Sample", phase if active or stats.get("last_decode_tok_s") else "Waiting for a request"))
        for label, key, live_key in [("Prefill", "last_prefill_tok_s", "prefill_tok_s_mean"),
                                     ("Decode", "last_decode_tok_s", "tok_s")]:
            rate = state.get(live_key) if active else stats.get(key)
            fields.append((label, f"{rate:,.1f} tok/s" if rate else "—"))
    else:
        fields.append(("Engine", "Port 8090 in use" if status == "busy" else "Start a model to see speeds"))
    return status, fields
