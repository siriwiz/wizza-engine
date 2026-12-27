"""Read-only Wizza terminal dashboard. Shares the launcher and its local health check."""
from __future__ import annotations

from contextlib import nullcontext
import os
from pathlib import Path
import re
import shutil
import time
import webbrowser

from wizza_console import keyboard
from wizza_menu import INK, LIME, LINE, MUTED, WARN, WHITE, _clip, telemetry
from wizza_engine import WizzaLogParser

MINT = (92, 230, 184)
LOGS = Path(__file__).resolve().parents[1] / "logs"


def snapshot(parsers):
    data = telemetry()
    stats = data.get("hypercore") or {}
    # Already-running native servers predate the expert arena telemetry field.
    # Match the session before using a local log, never infer RAM from free VRAM.
    if data.get("status") == "online" and "expert_host_gib" not in stats and (stats.get("expert_slots_total") or 0) > 28:
        model = data.get("model", "").split("/")[-1].lower()
        name = ("wizza-hypercore.log" if model.startswith("qwen4-") else
                "wizza-flashnext.log" if model.startswith("qwen38-flashnext") else None)
        if name:
            if name not in parsers:
                parsers[name] = WizzaLogParser(LOGS / name)
            log = parsers[name].poll(compact=True)
            keys = ("requests_total", "last_prompt_tokens", "last_decode_tokens", "expert_cache_gib")
            if log.get("expert_host_gib") and all(log.get(k) == stats.get(k) for k in keys):
                for k in ("expert_host_gib", "expert_slots_active", "expert_slots_total", "expert_cache_capacity"):
                    if k in log:
                        stats[k] = log[k]
    return data


def num(value, unit="", decimals=0):
    return f"{value:,.{decimals}f}{unit}" if isinstance(value, (int, float)) else "—"


BLUE = (119, 191, 255)
EDGE = (70, 91, 93)
FAINT = (112, 134, 137)


def render(data, ui, width=100, height=32, paused=False, *, scrollable=False):
    """One screen, with a stacked layout when a split would clip the metrics."""
    paint = ui.paint
    cols = max(25, width - 3)
    split = cols >= 77
    if scrollable:
        # Keep detail panels available below the fold when the window shrinks.
        height = max(height, 46)
    spacious = height >= 36
    wide = cols >= 100 and height >= 39
    status = data.get("status", "offline")
    stats = data.get("hypercore") or {}
    state = data.get("model_state") or {}
    gpu = data.get("gpu") or {}
    if not gpu.get("available"):
        gpu = {}
    series = gpu.get("series") or {}
    host = data.get("system") or {}
    tuning = data.get("autotune") or {}
    plan = tuning.get("plan") or {}
    ready = status == "online" and bool(state)
    reading = state.get("state") in ("reading", "prefill", "prefilling")
    active = reading or state.get("state") in ("generating", "processing")
    phase = (state.get("phase") if active else None) or state.get("state") or status
    requests = state.get("requests") or []
    last = requests[0] if requests else {}
    ref = state if active else last
    pp = state.get("prefill_tok_s_mean") if active else last.get("prefill_tok_s", stats.get("last_prefill_tok_s"))
    speed = state.get("tok_s") if active else last.get("decode_tok_s", stats.get("last_decode_tok_s"))
    if reading:
        speed = None
    if not active and not requests and not stats.get("requests_total"):
        pp = speed = None
    tokens = ref.get("generated" if active else "output_tokens")
    prompt = ref.get("prompt_total", ref.get("prompt_tokens"))
    used = prompt + (tokens or 0) if prompt is not None else None
    limit = data.get("max_context")
    output = []

    def ink(s, color=WHITE, bold=False):
        return paint(s, color, bold=bold)

    def size(s):
        return len(re.sub(r"\x1b\[[0-9;]*m", "", s))

    def fit(s, n):
        length = size(s)
        if length > n:
            return _clip(re.sub(r"\x1b\[[0-9;]*m", "", s), n)
        return s + " " * (n - length)

    def pair(n, a, b=""):
        if not b:
            return fit(a, n)
        if size(b) >= n - 3:
            return fit(a + " " + b, n)
        return fit(a, n - size(b) - 1) + " " + b

    def box(w, title, body, tag="", color=LIME):
        edge = ink("│", EDGE)
        label = ink(" " + title + " ", color, True)
        note = ink(" " + tag + " ", MUTED) if tag and len(tag) + len(title) + 9 <= w else ""
        rule = "─" * (w - 4 - size(label) - size(note))
        return ([ink("╭─", EDGE) + label + ink(rule, EDGE) + note + ink("─╮", EDGE)] +
                [edge + " " + fit(line, w-4) + " " + edge for line in body] +
                [ink("╰" + "─" * (w-2) + "╯", EDGE)])

    def row(panels):
        output.extend(" ".join(line) for line in zip(*panels))

    def ratio(value, total):
        return value * 100 / total if value is not None and total else None

    def bar(n, percent, color):
        count = round(n * min(max(percent or 0, 0), 100) / 100)
        if percent and percent > 0:
            count = max(1, count)
        return ink("━" * count, color) + ink(("━" if ui.color else "·") * (n - count), LINE)

    def meter(n, label, value, total, unit, color, decimals=0):
        pct = ratio(value, total)
        amount = num(value, "", decimals) + " / " + num(total, unit, decimals)
        if pct is None:
            amount = "Unavailable"
        label = ink(label, MUTED)
        room = n - size(label) - len(amount) - 2
        if room < 4:
            return pair(n, label, ink(amount, color))
        return label + " " + bar(room, pct, color) + " " + ink(amount, WHITE)

    def values(n, *items):
        spans = [n*(i+1)//len(items) - n*i//len(items) for i in range(len(items))]
        return "".join(fit(ink(key+" ", MUTED)+ink(val, WHITE, True), span)
                       for span, (key, val) in zip(spans, items))

    def chart(samples, n, h, color, ceiling=None):
        # Keep real samples on the right. Do not fill missing history with zeroes.
        values = list(samples or [])[-n:]
        peak = ceiling or max([v for v in values if isinstance(v, (int,float))] + [1])
        for line in reversed(range(h)):
            chars = []
            for v in values:
                if not isinstance(v, (int,float)):
                    chars.append(" ")
                    continue
                level = max(0, min(8, round(v/peak*h*8) - 8*line))
                if line == 0 and v > 0:
                    level = max(level, 1)
                chars.append(" ▁▂▃▄▅▆▇█"[level])
            yield ink(("·" if line == 0 else " ") * (n-len(values)), LINE) + ink("".join(chars), color)

    stamp = "PAUSED" if paused else time.strftime("%H:%M:%S")
    badge = ink(("* " + status.upper() + "   " if cols >= 40 else "") + stamp,
                MINT if ready and not paused else WARN, True)
    model = _clip(data.get("model") or "127.0.0.1:8090", cols)
    preset = _clip(tuning.get("preset") or "", 24).upper()
    brand = ink("WIZZA", WHITE, True) + ink("  /  MONITOR", LIME, True)
    if cols >= 92:
        brand = ink("██ ", LIME, True) + brand + ink("    " + model, MUTED)
    if wide and ready:
        header = ("██     ██", "██ ▄█▄ ██", " ▀██▀██▀ ")
        output.append(ink(header[0],LIME) + pair(cols-9,ink("  WIZZA ENGINE    /    MONITOR",WHITE,True),badge))
        output.append(ink(header[1],LIME) + pair(cols-9,ink("  "+model,LIME,True),ink("127.0.0.1:8090",MUTED)))
    else:
        output.append(pair(cols, brand, badge))
    device = _clip(gpu.get("name") or tuning.get("gpu_name") or "GPU unavailable", 60).replace("NVIDIA GeForce ", "")
    if ready:
        drafter = _clip(stats.get("drafter") or plan.get("drafter") or "Local inference", 100)
        subtitle = drafter if cols >= 92 else model
        if wide:
            subtitle = ink(header[2],LIME) + ink("  "+drafter,MUTED)
        else:
            subtitle = ink(subtitle, MUTED)
        output.append(pair(cols,subtitle,ink("  ·  ".join(filter(None,[preset,device])),WHITE)))
        if spacious:
            output.append("")
        # Divide the available rows between live performance, hardware and request history.
        left = (cols-1)//2 if split else cols
        right = cols-left-1 if split else cols
        a, b = left-4, right-4
        marker = "LIVE" if active else "LAST"
        speed_line = pair(a, ink("Decode ", MUTED)+ink(num(speed," tok/s",1), LIME, True),
                          ink("Prefill ", MUTED)+ink(num(pp," tok/s",1), MINT, True))
        state_lines = [
            pair(a, ink(str(phase).upper(), MINT if active else WHITE, True),
                 ink(num(state.get("queued")," queued")+"  ·  "+num(stats.get("requests_total")," requests"), MUTED)),
            speed_line,
            meter(a, "Context", used, limit, "", LIME),
            values(a, ("Input",num(prompt)), ("Output",num(tokens))),
            values(a, ("Thinking",num(ref.get("thinking_tokens"))), ("Answer",num(ref.get("answer_tokens")))),
            values(a, ("First text",num(ref.get("first_answer_s")," s",2)),
                   ("Time",num(ref.get("elapsed_s" if active else "duration_s")," s",2))),
        ]
        total = stats.get("expert_slots_total")
        capacity = stats.get("expert_cache_capacity")
        draft = stats.get("last_draft_accept_pct") if stats.get("last_draft_offered") else None
        mem = [
            meter(b, "VRAM", gpu.get("vram_used_mib")/1024 if gpu.get("vram_used_mib") is not None else None,
                  (gpu.get("vram_total_mib") or 0)/1024, " GiB", BLUE, 1),
            meter(b, "RAM ", host.get("ram_used_gib"), host.get("ram_total_gib"), " GiB", MINT, 1),
            pair(b, ink("RAM experts", MUTED), ink(num(stats.get("expert_host_gib"), " GiB", 2), WHITE, True)),
            pair(b, ink("GPU cache", MUTED), ink(num(stats.get("expert_cache_gib"), " GiB", 2), BLUE, True)),
            meter(b, "GPU slots", stats.get("expert_slots_active"), capacity, "", BLUE) if capacity else
            pair(b, ink("KV cache", MUTED), ink(num(stats.get("kv_cells_active")," cells"))),
            values(b, ("Cache hit", num(stats.get("expert_hit_rate_pct") if capacity and
                     stats.get("requests_total") else None,"%",1)), ("Draft",num(draft,"%",1)))
        ]
        if a < size("Decode "+num(speed," tok/s",1)+" Prefill "+num(pp," tok/s",1)):
            state_lines[1] = pair(a,ink("Decode "+num(speed,"",1), LIME, True),ink("Prefill "+num(pp,"",1), MINT))
        if height >= 28:
            state_lines.append(values(a, ("Reused", num(ref.get("reused"))), ("KV cells",num(stats.get("kv_cells_active")))))
            mem.append(values(b, ("CPU route", num(stats.get("expert_cpu_share_pct") if capacity else None,"%",1)),
                              ("PCIe", num(stats.get("expert_pcie_share_pct") if capacity else None,"%",1))))
        if spacious:
            state_lines.insert(2, "")
            mem.insert(2, "")
            state_lines.append(values(a, ("Token limit",num(state.get("max_tokens"))) if active else ("First token",num(ref.get("first_engine_token_s")," s",2)),
                                       ("Peak decode",num(stats.get("peak_decode_tok_s")," t/s",1))))
            mem.append(pair(b,ink("KV format", MUTED), ink(str(plan.get("kv") or "—").upper())))
        cards = [box(left,"MODEL STATE",state_lines,marker+" · tok/s" if a < 42 else marker, LIME),
                 box(right,"MEMORY",mem,num(total," experts") if capacity else "RAM / GPU",BLUE)]
        if split:
            row(cards)
        else:
            output.extend(cards[0]+cards[1])
        # The hardware strip draws actual server-side samples, including when idle.
        count = 4 if cols >= 86 else 3 if cols >= 65 else 1
        metrics = [
            ("GPU LOAD", num(gpu.get("util_pct"),"%"), num(gpu.get("temp_c"),"°C"), "util", MINT, 100),
            ("GPU POWER", num(gpu.get("power_w")," W"), num(gpu.get("power_limit_w")," W max"), "power", WARN, gpu.get("power_limit_w")),
            ("PCIe IN", num(gpu.get("pcie_rx_mb_s")," MB/s",1), "RX", "pcie_rx", BLUE, None),
            ("CPU LOAD", num(host.get("cpu_pct"),"%"), num(plan.get("pool_workers")," workers"), "cpu", LIME, 100),
        ]
        if count == 3:
            metrics.pop(2)
        if count == 1:
            metrics = metrics[:2]+metrics[-1:]
        if cols >= 145 and split:
            metrics.insert(0, ("DECODE",num(speed if active else 0," tok/s",1), "LIVE", "decode", LIME, None))
            count += 1
        extra = max(0, height - len(output) - 15 - int(height >= 30))
        chart_h = max(1,min(8,extra//2)) if split else 1
        panels = []
        for i,(label,value,unit,key,color,ceiling) in enumerate(metrics):
            w = ((cols+1)*(i+1)//count - (cols+1)*i//count)-1
            panel = [pair(w-4,ink(value,WHITE,True),ink(unit,MUTED)) if len(value+unit)+1<=w-4 else ink(value)]
            if key=="cpu":
                cpu_name = _clip(str(tuning.get("cpu_brand") or "").replace(" Processor",""), w-4)
                if chart_h>=3:
                    panel.append(ink(cpu_name,MUTED))
                    panel.extend(chart(series.get(key),w-4,chart_h-2,color,100))
                elif chart_h==2:
                    panel.append(ink(cpu_name,MUTED))
                panel.append(bar(w-4, host.get("cpu_pct"), color))
            else:
                panel.extend(chart(series.get(key),w-4,chart_h,color,ceiling))
                if key=="decode" and not active and not any(series.get(key) or []) and chart_h>=2:
                    panel[-2]=ink("Awaiting next prompt", MUTED)
            panels.append(box(w,label,panel,color=color))
        if count==1:
            for panel in panels:
                output.extend(panel)
        else:
            row(panels)
        if height >= 30:
            output.append(pair(cols, ink("  PCIe "+num(gpu.get("pcie_gen"))+" ×"+num(gpu.get("pcie_width"))+
                                      "    TX "+num(gpu.get("pcie_tx_mb_s")," MB/s",1), MUTED),
                               ink("Last decode · cache hit, routing & draft  ", MUTED)))
        if split and height-len(output) >= 15 and capacity:
            n = cols-4
            shares = [stats.get(k) for k in ("expert_hit_rate_pct","expert_cpu_share_pct","expert_pcie_share_pct")]
            if all(isinstance(v,(int,float)) for v in shares) and sum(shares)>0:
                hits, cpu, pcie = shares
                legend = (fit(ink("GPU cache   "+num(hits,"%",1),MINT),n//3) +
                          fit(ink("CPU   "+num(cpu,"%",1),BLUE),n//3) + ink("PCIe   "+num(pcie,"%",1),WARN))
                start = round(n*hits/sum(shares))
                end = round(n*(hits+cpu)/sum(shares))
                track = ink("█"*start,MINT) + ink("█"*(end-start),BLUE) + ink("█"*(n-end),WARN)
                output.extend(box(cols,"EXPERT ROUTING",[legend,track],"LAST DECODE",BLUE))
        # Wide screens show each request's decode rate relative to the fastest recent one.
        space = height-len(output)-5-min(6,len(requests) or 1)
        if split and space >= 4 and requests:
            count = min(6,len(requests))
            peak = max([r.get("decode_tok_s") or 0 for r in requests[:count]]+[1])
            n = cols-4
            rows = []
            for r in requests[:min(count, space-2)]:
                speed = r.get("decode_tok_s")
                elapsed = num(r.get("duration_s")," s",2)
                suffix = num(speed," tok/s",1).rjust(16) + elapsed.rjust(12)
                rows.append(ink(_clip(r.get("time",""),8).ljust(11),MUTED) +
                            bar(n-39,ratio(speed,peak),MINT) + ink(suffix,WHITE))
            output.extend(box(cols,"DECODE HISTORY",rows,"TOKENS / SECOND   ·   ELAPSED",MINT))
        # History expands into remaining space; keep the newest requests first.
        n = cols - 4
        room = max(1, height - len(output) - 5)
        columns = [("TIME","time",8), ("STATUS","finish",10), ("INPUT","prompt_total",8),
                   ("REUSED","reused",8), ("OUTPUT","output_tokens",8),
                   ("TOK/S","decode_tok_s",8), ("TOTAL","duration_s",10)]
        if n>=98:
            columns[4:4] = [("THINK","thinking_tokens",9),("ANSWER","answer_tokens",9)]
            columns.insert(-1,("FIRST","first_answer_s",9))
        for key in ("reused","prompt_total","duration_s","finish","output_tokens"):
            if sum(c[2]+1 for c in columns)>n:
                columns=[c for c in columns if c[1]!=key]
        spare = n-sum(c[2] for c in columns)
        def table_line(record=None):
            line = ""
            for i,(title,key,length) in enumerate(columns):
                field = length + spare*(i+1)//len(columns)-spare*i//len(columns)
                val = record.get(key) if record else None
                if record is None:
                    text,color = title, MUTED
                elif key in ("time","finish"):
                    text,color = str(val or "—"), WHITE if key=="time" else MINT if val=="stop" else WARN
                elif key.endswith("_s") and key!="decode_tok_s":
                    text,color = num(val," s",2), WHITE
                else:
                    text,color = (num(val,"",1),LIME) if key=="decode_tok_s" else (num(val), WHITE)
                text = _clip(text,field-1)
                line += ink(text.ljust(field) if key in ("time","finish") else text.rjust(field),color)
            return line
        body = [table_line()]+[table_line(r) for r in requests[:None if scrollable else room]]
        if not requests:
            body.append(ink("Waiting for the first request",MUTED))
        if split and room > len(body)-1:
            gap = room+1-len(body)
            if gap >= len(body) and requests:
                body = [line for item in body for line in (item,"")]
                gap -= len(body)//2
            body += [""] * min(1,gap)
        output.extend(box(cols,"RECENT REQUESTS",body,"NEWEST FIRST",MINT))
        if split and height-len(output) >= 6:
            n = cols-4
            details = [pair(n, ink("Processor",MUTED),ink(_clip(tuning.get("cpu_brand") or "—", n-14))),
                       pair(n, ink("GPU architecture",MUTED),ink(_clip(gpu.get("arch") or "—", n-20))),
                       values(n, ("Parked chats",num(stats.get("conv_parked_mib")," MiB",1)),
                              ("KV cells",num(stats.get("kv_cells_active"))), ("Workers",num(plan.get("pool_workers"))))]
            output.extend(box(cols,"ENGINE",details[:height-len(output)-4],preset,BLUE))
    else:
        message = {"loading":"Loading weights…", "busy":"Waiting for Wizza on port 8090",
                   "offline":"Start a model in WIZZA.cmd"}.get(status,"Waiting for telemetry…")
        output.extend(box(cols,"MODEL STATE",["", ink(message,WARN), ink(model,MUTED),""],status.upper()))
    if ui.keys:
        if split and ready and not scrollable:
            output.extend([""] * max(0,height-2-len(output)))
        hint = "Q Back   Space Pause   W Studio   R Refresh" if cols>=45 else "Q Back   Space Pause"
        addr = "127.0.0.1:8090" if cols>=62 else ""
        output.append(pair(cols, ink(hint, WHITE), ink(addr, MINT)))
    return [" "+line for line in output]



def viewport(lines, ui, size, offset):
    """Keep keyboard controls visible and cap scrolling at the last data row."""
    room = max(1, size.lines - 2)
    end = max(0, len(lines) - 1 - room)
    offset = max(0, min(offset, end))
    content = lines[offset:offset + room] if end else lines[:-1]
    if end:
        label = f" {offset+1}-{offset+room}/{len(lines)-1}  Wheel / ↑↓  PgUp PgDn  Home End   Space Pause   Q Back"
        if len(label) >= size.columns:
            label = f" {offset+1}/{end+1}  ↑↓ Scroll  Q Back"
        content.append(ui.paint(_clip(label, size.columns-1), MUTED))
    else:
        content.append(lines[-1])
    return content, offset, end, room


class _ConsoleWheel:
    """Read Win32 wheel events before msvcrt discards non-keyboard input."""
    def __init__(self):
        import ctypes
        import msvcrt
        import sys
        from ctypes import wintypes as win

        class Mouse(ctypes.Structure):
            _fields_ = [("position", win._COORD), ("buttons", win.DWORD),
                        ("keys", win.DWORD), ("flags", win.DWORD)]

        class Record(ctypes.Structure):
            # The MOUSE_EVENT_RECORD occupies the full INPUT_RECORD union.
            _fields_ = [("kind", win.WORD), ("mouse", Mouse)]

        self.handle = win.HANDLE(msvcrt.get_osfhandle(sys.stdin.fileno()))
        self.kernel = ctypes.windll.kernel32
        self.mode = win.DWORD()
        self.record = Record()
        self.count = win.DWORD()
        self.ok = self.kernel.GetConsoleMode(self.handle, ctypes.byref(self.mode))
        self.enabled = False

    def enable(self, enabled):
        if self.ok and self.enabled != enabled:
            # Only intercept mouse input while the current page actually scrolls.
            mode = self.mode.value
            if enabled:
                mode = (mode | 0x0010 | 0x0080) & ~0x0040
            if self.kernel.SetConsoleMode(self.handle, mode):
                self.enabled = enabled

    def poll(self):
        if not self.enabled:
            return 0
        import ctypes
        args = (self.handle, ctypes.byref(self.record), 1, ctypes.byref(self.count))
        # Leave keystrokes, including arrow keys synthesized by Terminal, for getwch.
        for _ in range(32):
            if not self.kernel.PeekConsoleInputW(*args) or not self.count.value or self.record.kind == 1:
                break
            if not self.kernel.ReadConsoleInputW(*args) or not self.count.value:
                break
            mouse = self.record.mouse
            if self.record.kind == 2 and mouse.flags == 0x0004:
                delta = ctypes.c_short(mouse.buttons >> 16).value
                return -3 if delta > 0 else 3
        return 0


def monitor(ui, once=False):
    parsers = {}
    if once or not ui.keys:
        width = shutil.get_terminal_size((100, 32)).columns if ui.tty else 100
        frame = render(snapshot(parsers), ui, width)
        print("\n".join(frame[:-1] if ui.keys else frame))
        return
    paused = False
    offset = 0
    next_read = 0
    previous = None
    cpu_history = []
    wheel = _ConsoleWheel() if os.name == "nt" else None
    try:
        with keyboard() if ui.keys else nullcontext() as msvcrt:
            if ui.vt:
                print("\033[?1049h\033[?25l",end="",flush=True)
            while True:
                now = time.monotonic()
                size = shutil.get_terminal_size()
                if not paused and now >= next_read:
                    data = snapshot(parsers)
                    cpu_history.append((data.get("system") or {}).get("cpu_pct"))
                    cpu_history = cpu_history[-120:]
                    gpu = data.get("gpu")
                    if gpu and gpu.get("available") and isinstance(gpu.get("series"),dict):
                        gpu["series"]["cpu"] = list(cpu_history)
                    next_read = time.monotonic()+1.0
                    previous = None
                key = (size,paused,offset)
                if previous != key:
                    lines = render(data, ui, size.columns, size.lines, paused, scrollable=True)
                    content, offset, end, room = viewport(lines, ui, size, offset)
                    if wheel:
                        wheel.enable(bool(end))
                    if ui.vt:
                        print("\033[H"+"\033[K\n".join(content)+"\033[J",end="",flush=True)
                    else:
                        ui.clear()
                        print("\n".join(content),flush=True)
                    previous = (size, paused, offset)
                delta = wheel.poll() if wheel else 0
                if delta:
                    offset = max(0,min(end,offset + delta))
                    continue
                if not msvcrt.kbhit():
                    time.sleep(.06)
                    continue
                ch = msvcrt.getwch().lower()
                if ch in ("q","0","\x1b","\x03"):
                    break
                if ch in ("\x00","\xe0"):
                    step = {"H":-1, "P":1, "I":-room, "Q":room, "G":-end, "O":end}.get(msvcrt.getwch(),0)
                    offset = max(0,min(end,offset + step))
                if ch == " ":
                    paused = not paused
                    next_read = 0
                if ch == "r":
                    paused = False
                    next_read = 0
                if ch == "w":
                    webbrowser.open("http://127.0.0.1:8090/")
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        if wheel:
            wheel.enable(False)
        if ui.vt:
            print("\033[?25h\033[?1049l",end="",flush=True)
