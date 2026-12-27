"""Keyboard launcher and command-line entry point for WIZZA.cmd."""
from __future__ import annotations

import ctypes
from contextlib import contextmanager
from ctypes import wintypes
import json
import os
import re
import socket
import subprocess
import sys
import time
import webbrowser
from pathlib import Path
from typing import Any

WIZZA_ROOT = Path(__file__).resolve().parents[1]
SERVER_DIR = Path(__file__).resolve().parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from wizza_autotune import auto_tune_config, format_autotune_lines, probe_hardware
import wizza_nemo as nemo
from wizza_engine import WizzaWinSys
from wizza_menu import Console, host_specs, performance, telemetry
from wizza_router import (DiscoveredModel, build_auto_config, check_model_files,
                          describe_model, discover_models, inspect_gguf)

# ---------------------------------------------------------------------------
# TrueColor Green -> Neon Lime Console Helpers
# ---------------------------------------------------------------------------
RST = "\x1b[0m"


class _ScreenInfo(ctypes.Structure):
    _fields_ = [("size", wintypes._COORD), ("cursor", wintypes._COORD),
                ("attributes", wintypes.WORD), ("window", wintypes._SMALL_RECT),
                ("maximum", wintypes._COORD)]


@contextmanager
def _console_scroll():
    """Give the wheel to the console host and keep the normal scrollback buffer."""
    if sys.platform != "win32" or not sys.stdout.isatty():
        yield
        return
    import msvcrt
    kernel = ctypes.windll.kernel32
    previous = wintypes.DWORD()
    changed = False
    mouse_input, extended = 0x0010, 0x0080
    if sys.stdin.isatty():
        source = wintypes.HANDLE(msvcrt.get_osfhandle(sys.stdin.fileno()))
        if kernel.GetConsoleMode(source, ctypes.byref(previous)) and previous.value & mouse_input:
            changed = kernel.SetConsoleMode(source, (previous.value & ~mouse_input) | extended)
    try:
        # An actual conhost window owns its buffer. ConPTY hosts (e.g. Windows
        # Terminal) manage their own history independently of this buffer.
        if not os.environ.get("WT_SESSION"):
            kernel.GetConsoleWindow.restype = wintypes.HWND
            if ctypes.windll.user32.IsWindowVisible(wintypes.HWND(kernel.GetConsoleWindow())):
                _ensure_history(kernel, wintypes.HANDLE(msvcrt.get_osfhandle(sys.stdout.fileno())))
        yield
    finally:
        if changed:
            kernel.SetConsoleMode(source, previous.value)


def _ensure_history(kernel, output):
    info = _ScreenInfo()
    if kernel.GetConsoleScreenBufferInfo(output, ctypes.byref(info)) and info.size.Y < 3000:
        kernel.SetConsoleScreenBufferSize(output, wintypes._COORD(info.size.X, 3000))


def _enable_ansi() -> bool:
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


def _grad(
    text: str,
    stops: tuple[tuple[int, int, int], ...] = ((0, 195, 95), (85, 245, 50), (210, 255, 30)),
    bold: bool = False,
    color: bool = True,
) -> str:
    if not color or not text:
        return text
    n = len(text)
    if n == 1:
        r, g, b = stops[0]
        return f"{_rgb(r, g, b, bold)}{text}{RST}"
    segs = len(stops) - 1
    out: list[str] = []
    denom = float(max(1, n - 1))
    for i, ch in enumerate(text):
        if ch == " ":
            out.append(" ")
            continue
        pos = (i / denom) * segs
        idx = min(segs - 1, int(pos))
        t = pos - idx
        c0, c1 = stops[idx], stops[idx + 1]
        r = int(c0[0] + (c1[0] - c0[0]) * t + 0.5)
        g = int(c0[1] + (c1[1] - c0[1]) * t + 0.5)
        b = int(c0[2] + (c1[2] - c0[2]) * t + 0.5)
        out.append(f"{_rgb(r, g, b, bold)}{ch}")
    out.append(RST)
    return "".join(out)


def _c(text: str, rgb: tuple[int, int, int], bold: bool = False, color: bool = True) -> str:
    if not color:
        return text
    return f"{_rgb(*rgb, bold=bold)}{text}{RST}"


def _port_open(host: str = "127.0.0.1", port: int = 8090) -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.35):
            return True
    except OSError:
        return False


def _set_title(title: str) -> None:
    if sys.platform == "win32":
        try:
            ctypes.windll.kernel32.SetConsoleTitleW(title)
        except Exception:
            pass


def _stop_engine(color: bool) -> int:
    ctl = WIZZA_ROOT / "tools" / "wizza_ctl.py"
    if not ctl.is_file():
        print(_c("[wizza] ERROR: tools/wizza_ctl.py not found.", (255, 85, 85), True, color))
        return 1
    rc = subprocess.run([sys.executable, str(ctl), "stop"], cwd=str(WIZZA_ROOT)).returncode
    return rc


def _stop_if_running(label: str, color: bool) -> None:
    if _port_open("127.0.0.1", 8090):
        print(
            f"\n{_grad('[wizza]', bold=True, color=color)} "
            + _c(f"Stopping existing engine on port 8090 before starting {label}...", (255, 215, 60), True, color),
            flush=True,
        )
        _stop_engine(color)
        for _ in range(20):
            if not _port_open("127.0.0.1", 8090):
                break
            time.sleep(0.25)


def _launch_mode(mode: str, color: bool, extra_args: list[str] | None = None, extra_env: dict[str, str] | None = None) -> int:
    cfg_map = {
        "focus": ("FOCUS", WIZZA_ROOT / "config" / "wizza-qwen4-focus.json"),
        "turbo": ("TURBO", WIZZA_ROOT / "config" / "wizza-qwen4-turbo.json"),
        "hyper": ("HYPER", WIZZA_ROOT / "config" / "wizza-qwen4-hyper.json"),
        "lossless": ("LOSSLESS", WIZZA_ROOT / "config" / "wizza-qwen4-lossless.json"),
        "flashnext": ("QWEN 3.8 FLASH-NEXT", WIZZA_ROOT / "config" / "wizza-qwen38-flashnext.json"),
        "mistral5": ("MISTRAL 5 NANO", WIZZA_ROOT / "config" / "wizza-mistral5-nano.json"),
        "muse": ("MUSE GLIMMER", WIZZA_ROOT / "config" / "wizza-muse-glimmer-30b.json"),
    }
    label, cfg_path = cfg_map[mode]
    if mode in ("focus", "turbo", "lossless", "hyper"):
        models = [m for m in _library() if _qwen(m)]
        if models:
            selected, _, _ = _restore(models)
            cfg_path = _prepare(selected if selected and _qwen(selected) else models[0], mode)
    if not cfg_path.is_file():
        return _launch_auto(mode, color)

    _stop_if_running(label, color)
    return _run_config(cfg_path, label, color, extra_args, extra_env)


def _serve(cmd: list[str], env: dict) -> int:
    """A second launcher can ask the owning console to close just its server."""
    if sys.platform != "win32":
        with subprocess.Popen(cmd, cwd=WIZZA_ROOT, env=env) as proc:
            try:
                return proc.wait()
            except KeyboardInterrupt:
                # Ctrl+C reached the server too. subprocess.call would SIGKILL it mid-shutdown.
                return proc.wait()
    if "--owner-fd" in cmd:
        return subprocess.call(cmd, cwd=WIZZA_ROOT, env=env)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateEventW
    create.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR]
    create.restype = wintypes.HANDLE
    wait = kernel.WaitForSingleObject
    wait.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    wait.restype = wintypes.DWORD
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    with subprocess.Popen([*cmd, "--owner-fd", "0"], cwd=WIZZA_ROOT, env=env, stdin=subprocess.PIPE) as proc:
        handle = create(None, True, False, f"Local\\Wizza.Stop.{proc.pid}")
        try:
            while handle and proc.poll() is None:
                if wait(handle, 250) != 258:  # WAIT_TIMEOUT
                    # The server watches its owner pipe and drains on EOF.
                    proc.stdin.close()
                    break
            return proc.wait()
        except KeyboardInterrupt:
            proc.stdin.close()
            return proc.wait()
        finally:
            if handle:
                kernel.CloseHandle(handle)


def _run_config(cfg_path: Path, label: str, color: bool,
                extra_args: list[str] | None = None, extra_env: dict[str, str] | None = None) -> int:
    _set_title(f"WIZZA ENGINE v2.5.16 - {label} LIVE CONSOLE (http://127.0.0.1:8090/)")
    env = dict(os.environ)
    env["WIZZA_COLOR"] = "1" if color else "0"
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    if extra_env:
        env.update(extra_env)

    cmd = [sys.executable, str(WIZZA_ROOT / "server" / "wizza_server.py"), "--config", str(cfg_path)]
    if extra_args:
        cmd.extend(extra_args)
    try:
        rc = _serve(cmd, env)
    except KeyboardInterrupt:
        rc = 0
    return rc


def _launch_auto(target: str, color: bool, mode: str = "focus") -> int:
    try:
        cfg, _cp, route_msg = build_auto_config(target, WIZZA_ROOT, mode=mode)
    except Exception as exc:
        print(_c(f"[wizza] ERROR: {exc}", (255, 85, 85), True, color))
        return 1
    label = str(cfg.get("model_name") or target).upper()
    if cfg.get("family") != "muse-glimmer":
        print(f"\n{_grad('[wizza]', bold=True, color=color)} {_c(route_msg, (165, 255, 115), True, color)}", flush=True)
    _stop_if_running(label, color)
    _set_title(f"WIZZA ENGINE v2.5.16 - {label} (AUTO-ROUTER)")
    env = dict(os.environ)
    env["WIZZA_COLOR"] = "1" if color else "0"
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    cmd = [sys.executable, str(WIZZA_ROOT / "server" / "wizza_server.py"), "--model", str(target), "--mode", mode]
    try:
        return _serve(cmd, env)
    except KeyboardInterrupt:
        return 0


def _print_discovered_models(color: bool) -> list[Any]:
    models = discover_models(WIZZA_ROOT)
    bar = "─" * 88
    print("\n  " + _grad(bar, bold=True, color=color))
    print("  " + _grad("WIZZA UNIFIED AUTO-ROUTER — INSTALLED MODELS (models/)", bold=True, color=color))
    print("  " + _grad(bar, bold=True, color=color))
    if not models:
        print("  " + _c("No models found in models/. Drop any .gguf file or Wizza pack into models/.", (255, 215, 60), False, color))
    for i, dm in enumerate(models, start=1):
        route_tag = _c("HYPERCORE", (205, 255, 35), True, color) if dm.backend == "hypercore" else _c("UNIVERSAL", (125, 235, 255), True, color)
        feats = " · ".join(dm.features)
        if _qwen(dm):
            feats = _label(dm) + " · " + feats
        print(
            f"  {_c(f'[{i}]', (185, 255, 85), True, color)} {route_tag}  "
            f"{_c(dm.key, (235, 255, 235), True, color):34s} "
            f"{_c(f'{dm.total_gib:5.1f} GiB', (165, 245, 150), False, color)}  "
            f"{_c(f'arch={dm.arch}', (130, 195, 145), False, color)}  "
            f"{_c(feats, (115, 215, 185), False, color)}"
        )
    print("  " + _c("Tip: Drop any .gguf in models/ or run:  WIZZA.cmd run <path-to-any.gguf>", (120, 185, 130), False, color))
    print("  " + _grad(bar, bold=True, color=color) + "\n")
    return models


def _preview_muse(plan, report):
    """Check the installed worker without stopping a session, compiling or packing files."""
    from wizza_console import option
    from wizza_dense_cache import native_worker
    from wizza_autotune import inspect_gguf_spec

    spec = inspect_gguf_spec(WIZZA_ROOT / option(plan["args"], "-m", "--model"))
    return native_worker(plan, WIZZA_ROOT, report, spec) or plan


def _print_all_presets_check(color: bool) -> None:
    hw = probe_hardware(WIZZA_ROOT)
    bar = "─" * 88
    print("\n  " + _grad(bar, bold=True, color=color))
    print("  " + _grad("WIZZA SMART AUTO-HARDWARE TUNER — DIAGNOSTIC REPORT", bold=True, color=color))
    print("  " + _grad(bar, bold=True, color=color))
    presets = [
        ("focus", WIZZA_ROOT / "config" / "wizza-qwen4-focus.json"),
        ("turbo", WIZZA_ROOT / "config" / "wizza-qwen4-turbo.json"),
        ("hyper", WIZZA_ROOT / "config" / "wizza-qwen4-hyper.json"),
        ("lossless", WIZZA_ROOT / "config" / "wizza-qwen4-lossless.json"),
        ("flashnext", WIZZA_ROOT / "config" / "wizza-qwen38-flashnext.json"),
        ("mistral5", WIZZA_ROOT / "config" / "wizza-mistral5-nano.json"),
        ("muse", WIZZA_ROOT / "config" / "wizza-muse-glimmer-30b.json"),
    ]
    for i, (name, cp) in enumerate(presets):
        if not cp.is_file():
            continue
        raw = json.loads(cp.read_text(encoding="utf-8-sig"))
        try:
            if name == "flashnext":
                # Preview the router's verified hardware plan without preparing any files.
                raw, cp, _route = build_auto_config(name, WIZZA_ROOT, hw=hw, auto_pack=False)
                if not raw.get("_flash_assets"):
                    print("  [FLASHNEXT] Select a supported Flash Next GGUF to prepare the native plan.")
                    continue
            _t, rep = auto_tune_config(raw, WIZZA_ROOT, cfg_path=cp, hw=hw)
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"  {name}: {exc}")
            continue
        if name == "muse":
            from wizza_console import console_plan, dense_label
            preview = _preview_muse(_t, rep)
            print(_grad(f"  [MUSE     ] {dense_label(preview)}", bold=True, color=color))
            for line in console_plan(preview, rep):
                print("  " + line)
            continue
        if i == 0:
            for ln in format_autotune_lines(rep)[:2]:
                print("  " + _c(ln, (115, 245, 130), False, color))
            print("  " + _c("─" * 88, (70, 120, 80), False, color))
        tag = _c(f"[{name.upper():9s}]", (205, 255, 35) if name in ("focus", "turbo", "flashnext") else (85, 245, 140), True, color)
        print(
            f"  {tag} {rep.drafter_label:24s} | KV {rep.kv_mode:4s} ({rep.max_context // 1024:3d}K) | "
            f"Prefill {rep.prefill_chunk:10s} (ring={rep.prefill_ring}) | {rep.gdn_tc_label}"
        )
        for ch in rep.changes:
            print("             " + _c(f"+ {ch}", (160, 235, 140), False, color))
        for w in rep.warnings:
            print("             " + _c(f"! {w}", (255, 215, 60), True, color))
    print("  " + _grad(bar, bold=True, color=color))
    _print_discovered_models(color)


def _print_status(color: bool) -> None:
    data = telemetry()
    status, fields = performance(data, probe_hardware(WIZZA_ROOT))
    print(_c("  WIZZA ENGINE  " + status.upper(), (192, 255, 55), True, color))
    if status == "offline":
        model, mode, hint = _restore(_library())
        if model:
            fields.append(("Selected", _label(model)))
            if _has_modes(model):
                fields.append(("Mode", mode.title()))
        elif hint:
            fields.append(("Library", hint))
    elif status == "online":
        fields.append(("Studio", STUDIO))
    for label, value in fields:
        print(f"  {label:14}{value}")


MODES = ("focus", "lossless", "turbo", "hyper")
STUDIO = "http://127.0.0.1:8090/"


def _qwen(model: DiscoveredModel) -> bool:
    return model.arch == "qwen4exp" and model.block_count == 40


def _has_modes(model: DiscoveredModel) -> bool:
    return _qwen(model) and model.backend == "hypercore"


def _label(model: DiscoveredModel) -> str:
    names = {"wizza-qwen4-focus": "Qwen4 35B A3B", "wizza-qwen38-flashnext": "Qwen3.8 Flash-Next",
             "wizza-mistral5-nano": "Mistral 5 Nano 95B"}
    name = names.get(model.config_file.stem if model.config_file else "", model.title)
    if not model.config_file and _qwen(model):
        name = name.removesuffix("-Uncensored")
    quant = re.search(r"(?i)(?:^|[._-])(I?Q\d(?:_[A-Z0-9]+){1,2})(?=[.-]|$)", model.primary_gguf.name)
    if quant and quant[1].lower() not in name.lower():
        name += "  ·  " + quant[1].upper()
    if _qwen(model):
        variant = re.search(r"(?i)(?:^|[._-])(GSQ|RCO)(?=(?:-\d{5}-of-\d{5})?\.gguf$)", model.primary_gguf.name)
        if variant and variant[1].lower() not in name.lower():
            name += "  ·  " + variant[1].upper()
    if model.arch == "muse-glimmer" and not model.expert_count:
        name += "  ·  Dense v2 Auto"
    return name


def _library() -> list[DiscoveredModel]:
    return sorted(discover_models(WIZZA_ROOT),
                  key=lambda m: (not _qwen(m), not bool(m.config_file), m.backend != "hypercore", m.key))


def _file_model(path: Path) -> DiscoveredModel:
    check_model_files(path)
    info = inspect_gguf(path)
    if info.is_ple_only or info.arch in ("", "unknown"):
        raise ValueError("Could not read a model architecture from this GGUF.")
    return describe_model(WIZZA_ROOT, path, path.parent, info)


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _save_choice(model: DiscoveredModel, mode: str) -> None:
    path = model.primary_gguf
    if path.is_relative_to(WIZZA_ROOT):
        path = path.relative_to(WIZZA_ROOT)
    _write_json(WIZZA_ROOT / "cache/launcher/selection.json", {"model": str(path), "mode": mode})


def _restore(models: list[DiscoveredModel]) -> tuple[DiscoveredModel | None, str, str]:
    state = WIZZA_ROOT / "cache/launcher/selection.json"
    if not state.exists():
        return next(iter(models), None), "focus", ""
    try:
        data = json.loads(state.read_text(encoding="utf-8"))
        path = (WIZZA_ROOT / data["model"]).resolve()
        model = next((m for m in models if m.primary_gguf == path), None) or _file_model(path)
        mode = data.get("mode", "focus")
        return model, mode if mode in MODES and _has_modes(model) else "focus", ""
    except (ValueError, KeyError, TypeError, OSError, RuntimeError):
        return None, "focus", "Saved model unavailable. Select a model to continue."


def _choose_model(ui: Console, current: DiscoveredModel | None, status: str):
    page = 0
    hint = ""
    models = _library()
    if current and current.primary_gguf.is_file() and current not in models:
        models.append(current)
    size = 7
    while True:
        entries = models[page:page + size]
        rows = [(str(i), _label(m), "Selected" if m == current else f"{m.total_gib:.1f} GiB")
                for i, m in enumerate(entries, 1)]
        if len(models) > size:
            rows.append(("n", "Next page", f"{page // size + 1} / {(len(models) + size - 1) // size}"))
        rows.extend([("p", "Paste a GGUF path", ""), ("r", "Rescan models", "")])
        pick = ui.choose("Select model", status, [("Library", f"{len(models)} models")], rows,
                         hint=hint or ("" if models else "Add a GGUF under models/ or paste its path."))
        if pick == "0":
            return None
        if pick == "n":
            page = page + size if page + size < len(models) else 0
            continue
        if pick == "r":
            page, models, hint = 0, _library(), ""
            continue
        try:
            if pick == "p":
                raw = input("  GGUF path > ").strip().strip('"')
                if not raw:
                    continue
                model = _file_model((WIZZA_ROOT / Path(raw).expanduser()).resolve())
            else:
                model = entries[int(pick) - 1]
                check_model_files(model.primary_gguf)
            return model
        except (ValueError, OSError, RuntimeError) as exc:
            hint = str(exc)


def _choose_mode(ui, model, current, status, advanced=False):
    rows = [("1", "Focus", "Recommended"), ("2", "Lossless", "Precision")]
    if advanced:
        rows.extend([("3", "Turbo", "Experimental"), ("4", "Hyper", "Legacy")])
    index = MODES.index(current)
    key = ui.choose("Inference mode", status, [("Model", _label(model))], rows,
                    selected=index if index < len(rows) else 0)
    return MODES[int(key) - 1] if key != "0" else None


def _preset_path(model, mode):
    path = model.config_file
    if path and path.name == "wizza-qwen4-focus.json":
        return path.with_name(f"wizza-qwen4-{mode}.json")
    return path


def _identity(model, mode):
    path = _preset_path(model, mode)
    if path:
        try:
            return json.loads(path.read_text(encoding="utf-8-sig"))["model_name"]
        except (KeyError, OSError, ValueError):
            return None
    return "wizza/" + model.key


def _prepare(model, mode):
    """Save a fresh, untuned recipe for a custom file. Hardware is probed at launch."""
    check_model_files(model.primary_gguf)
    path = _preset_path(model, mode)
    if path and _qwen(model):
        from wizza_qwen4 import compatible_vocab, shared_assets
        assets = shared_assets(WIZZA_ROOT, bootstrap=True)
        recipe = json.loads(path.read_text(encoding="utf-8-sig"))
        old_args = recipe.get("args", [])
        if "--draft-model" in old_args and (
                not all(assets.values()) or not model.pack_dir
                or not compatible_vocab(model.pack_dir / "tokenizer")
                or any(not (WIZZA_ROOT / old_args[old_args.index(k) + 1]).exists()
                       for k in ("--pack", "--draft-model", "--ple-gguf", "--mtp", "--mtp-draft-vocab", "--expert-profile")
                       if k in old_args)):
            # Rebuild from this GGUF, dropping unavailable accelerators safely.
            path = None
    if path:
        cfg = json.loads(path.read_text(encoding="utf-8-sig"))
        args = cfg["args"]
        flag = next((f for f in ("--native", "-m", "--model") if f in args), None)
        if not flag or (WIZZA_ROOT / args[args.index(flag)+1]).resolve() != model.primary_gguf.resolve():
            raise ValueError("Preset points to a different GGUF. Rescan your library.")
    else:
        print("  Preparing " + _label(model) + "…", flush=True)
        cfg, _, _ = build_auto_config(model.primary_gguf, WIZZA_ROOT, mode=mode)
        suffix = "flashnext" if model.arch == "qwen4exp" and model.block_count == 48 else mode
        path = WIZZA_ROOT / "cache/launcher" / f"{model.key}-{suffix}.json"
        _write_json(path, cfg)
    if os.name == "nt" and not (WIZZA_ROOT / cfg["exe"]).is_file():
        raise ValueError(f"Missing {cfg['exe']}. Extract the Windows runtime into bin/.")
    return path


def _same(data, model, mode):
    if not model or data.get("model") != _identity(model, mode):
        return False
    preset = (data.get("autotune") or {}).get("preset")
    return not _has_modes(model) or not preset or preset == mode


def _show_performance(ui):
    hw = probe_hardware(WIZZA_ROOT)
    monitor = WizzaWinSys() if sys.platform == "win32" else None
    sampled = False

    def snapshot():
        nonlocal sampled
        data = telemetry()
        if monitor and not data.get("system"):
            data["system"] = monitor.read()
            if not sampled:
                data["system"].pop("cpu_pct", None)
            sampled = True
        return performance(data, hw)

    while True:
        status, fields = snapshot()
        options = [("r", "Refresh", "Every 2s" if ui.keys else "")]
        if status == "online":
            options.append(("w", "Open Studio", "127.0.0.1:8090"))
        choice = ui.choose("Performance", status, fields, options, refresh=snapshot)
        if choice == "0":
            return
        if choice == "w":
            webbrowser.open(STUDIO)


def _confirm(prompt):
    return input(f"  {prompt} [y/N] ").strip().lower() in ("y", "yes")


def _advanced(ui, model, mode, status):
    rows = []
    if model and _has_modes(model):
        rows.append(("m", "Inference mode", mode.title()))
    if model and model.arch == "qwen4exp" and (model.block_count == 48 or (_has_modes(model) and mode == "focus")):
        rows.append(("c", "Calibrate model", "Optional speed test"))
    rows.append(("d", "Run diagnostics", "Hardware and presets"))
    if status == "online":
        rows.append(("w", "Open Studio", "127.0.0.1:8090"))
    if status in ("online", "loading"):
        rows.append(("s", "Stop engine", "Release GPU memory"))
    pick = ui.choose("Advanced", status, [("Model", _label(model) if model else "None")], rows)
    if pick == "m":
        return _choose_mode(ui, model, mode, status, advanced=True)
    if pick == "d":
        _print_all_presets_check(ui.color)
        _pause()
    elif pick == "c":
        if telemetry()["status"] != "offline":
            print("  Stop the running engine before calibration.")
        elif _confirm("Load this model several times to measure settings?"):
            path = _prepare(model, mode)
            subprocess.call([sys.executable, str(SERVER_DIR / "wizza_calibration.py"), "--config", str(path)],
                            cwd=WIZZA_ROOT)
        _pause()
    elif pick == "s":
        if _confirm("Stop Wizza and clear its in-memory cache?") and telemetry()["status"] in ("online", "loading"):
            _stop_session()
    elif pick == "w":
        webbrowser.open(STUDIO)
    return None


def _stop_session() -> None:
    """Ask this installation's launcher to close the server it owns."""
    if os.name != "nt":
        print("  Closing the current session…", flush=True)
        result = subprocess.run([sys.executable, str(WIZZA_ROOT / "tools" / "wizza_ctl.py"), "stop"],
                                cwd=str(WIZZA_ROOT), capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError((result.stdout.strip().splitlines() or result.stderr.strip().splitlines() or ["Could not stop Wizza."])[-1])
        _wait_offline()
        return
    script = r"""
    $ErrorActionPreference='Stop'
    $listener=Get-NetTCPConnection -State Listen -LocalPort 8090 -LocalAddress 127.0.0.1
    $owner=Get-CimInstance Win32_Process -Filter ("ProcessId=" + $listener.OwningProcess)
    if (!$owner.CommandLine -or $owner.CommandLine.IndexOf($env:WIZZA_SERVER_SCRIPT,
        [StringComparison]::OrdinalIgnoreCase) -lt 0) { exit 2 }
    $event = [Threading.EventWaitHandle]::OpenExisting("Local\Wizza.Stop." + $owner.ProcessId)
    try { [void]$event.Set() } finally { $event.Dispose() }
    if (Get-Process -Id $owner.ProcessId -ErrorAction SilentlyContinue) {
        Wait-Process -Id $owner.ProcessId -Timeout 20 -ErrorAction SilentlyContinue
    }
    exit 0
    """
    env = dict(os.environ, WIZZA_SERVER_SCRIPT=str(SERVER_DIR / "wizza_server.py"))
    print("  Closing the current session…", flush=True)
    result = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    if result.returncode:
        raise RuntimeError("Press Ctrl+C in the server window to stop this instance.")
    _wait_offline()


def _wait_offline() -> None:
    until = time.monotonic() + 20
    while time.monotonic() < until:
        if telemetry()["status"] == "offline":
            return
        time.sleep(.2)
    raise RuntimeError("Still shutting down. Check the server window.")


def _interactive(color: bool, ansi_ok: bool = False) -> int:
    ui = Console(color)
    ui.vt = ui.tty and (ansi_ok or ui.color)
    _set_title("Wizza Engine  ·  Launcher")
    model, mode, hint = _restore(_library())
    hw = probe_hardware(WIZZA_ROOT)
    monitor = WizzaWinSys() if sys.platform == "win32" else None
    while True:
        data = telemetry()
        status = data["status"]
        running = status in ("online", "loading")
        same = running and _same(data, model, mode)
        if same:
            action = "Open Studio" if status == "online" else "Refresh status"
        elif not model:
            action = "Select model"
        elif running:
            action = "Switch model" if data.get("model") != _identity(model, mode) else "Apply mode"
        else:
            action = "Start engine" if status == "offline" else "Refresh status"
        fields = [("Model", _label(model) if model else "No model selected")]
        if model:
            tuning = "AutoTune"
            if _qwen(model):
                tuning += "  ·  " + (mode.title() if _has_modes(model) else "Universal GGUF")
            fields.append(("Tuning", tuning))
        gpu = hw.primary_gpu
        if gpu:
            fields.append(("GPU", f"{gpu.name.replace('NVIDIA GeForce ', '')}  ·  {gpu.vram_total_gib:.0f} GiB"))
        system = data.get("system") or (monitor.read() if monitor else {})
        fields.extend(host_specs(hw, system))
        if running and not same:
            fields.append(("Running", data.get("model", "Wizza")))
        elif same and status == "online":
            fields.append(("Studio", STUDIO))
        rows = [("1", action, "")]
        if model:
            rows.append(("2", "Select model", ""))
        rows.extend([("3", "Performance", "Live monitor" if running else ""), ("4", "Advanced", "")])
        if model and _has_modes(model):
            rows.append(("m", "Change mode", ""))
        can_draft = (
            status == "offline" and model and model.arch == "nemochonk"
            and gpu and len(hw.gpus) == 1
            and ((gpu.cc == 89 and (WIZZA_ROOT / "bin/nemo-dflash2-sm89/wizza-gguf.exe").is_file())
                 or (gpu.cc in nemo.CUDA_SM and (WIZZA_ROOT / nemo.CUDA_EXE).is_file()))
            and any(path.is_file() for path in nemo.candidates(WIZZA_ROOT, model.primary_gguf))
        )
        can_pack = can_draft and any((WIZZA_ROOT / p).is_file() and nemo.index_path(WIZZA_ROOT / p).is_file()
                                      for p in (nemo.COMPACT, nemo.BUILTIN))
        can_cuda = (status == "offline" and model and model.arch == "nemochonk" and gpu
                    and len(hw.gpus) == 1 and gpu.cc in nemo.CUDA_SM and (WIZZA_ROOT / nemo.CUDA_EXE).is_file())
        can_native = (status == "offline" and model and model.arch == "nemochonk" and gpu
                      and len(hw.gpus) == 1 and gpu.cc >= 75 and (WIZZA_ROOT / "bin/nemo-native-v2/nemo.dll").is_file())
        if can_native:
            rows.insert(1, ("v", "Start Nemo Native HyperCore v2", "AutoTune"))
        elif can_cuda:
            rows.insert(1, ("v", "Start Nemo CUDA v2", "DFlash2 Pack" if can_pack else "N-Gram"))
        if can_draft:
            rows.insert(1, ("d", "Start with DFlash2", "Experimental"))
        if can_pack:
            rows.insert(2, ("p", "Start with DFlash2 Pack", "Mixed IQ2_S"))
        if not same and status == "online":
            rows.append(("w", "Open Studio", "Current session"))
        choice = ui.choose("Launcher", status, fields, rows, back="Exit",
                           aliases={"a": "2" if model else "1"},
                           hint=hint or ("Port 8090 is busy. Check the current service." if status == "busy" else ""))
        hint = ""
        if choice == "0":
            return 0
        try:
            if choice == "2" or (choice == "1" and not model):
                new = _choose_model(ui, model, status)
                if not new:
                    continue
                selected = _choose_mode(ui, new, mode if new == model else "focus", status) if _has_modes(new) else "focus"
                if not selected:
                    continue
                _save_choice(new, selected)
                model, mode = new, selected
            elif choice == "3":
                if running:
                    from wizza_monitor import monitor
                    monitor(ui)
                else:
                    _show_performance(ui)
            elif choice in ("m", "4"):
                selected = (_choose_mode(ui, model, mode, status) if choice == "m"
                            else _advanced(ui, model, mode, status))
                if selected:
                    _save_choice(model, selected)
                    mode = selected
            elif choice == "w" or (same and choice == "1" and status == "online"):
                webbrowser.open(STUDIO)
            elif (choice == "1" or (choice == "d" and can_draft) or (choice == "p" and can_pack)
                  or (choice == "v" and (can_cuda or can_native))) and not same and status != "busy":
                if running and not _confirm("Switch engines? This will end the current session."):
                    continue
                cfg_path = _prepare(model, mode)
                live = telemetry()
                if (live["status"] != status or live.get("model") != data.get("model")):
                    hint = "Engine state changed. Check the selection and retry."
                    continue
                if running:
                    _stop_session()
                if _port_open():
                    hint = "Port 8090 is busy. Try again when the engine stops."
                    continue
                ui.clear()
                extra = {"WIZZA_NEMO_DFLASH2": "1"} if choice == "d" else None
                if choice == "p":
                    extra = {"WIZZA_NEMO_DFLASH2": "1", "WIZZA_NEMO_DRAFT": "pack"}
                if choice == "v" and can_native:
                    extra = {"WIZZA_NEMO_ENGINE": "native"}
                elif choice == "v":
                    extra = {"WIZZA_NEMO_ENGINE": "cuda", "WIZZA_NEMO_DFLASH2": "0"}
                    if can_pack:
                        extra.update(WIZZA_NEMO_DFLASH2="1", WIZZA_NEMO_DRAFT="pack")
                rc = _run_config(cfg_path, _label(model), color, extra_env=extra)
                if rc:
                    _pause()
                return rc
        except (ValueError, OSError, RuntimeError, KeyError, IndexError) as exc:
            hint = str(exc)


def _pause() -> None:
    if sys.stdin.isatty():
        try:
            input("  Press Enter to continue...")
        except (EOFError, KeyboardInterrupt):
            pass


def main(argv: list[str] | None = None) -> int:
    with _console_scroll():
        return _main(argv)


def _main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    ansi_ok = _enable_ansi()
    no_color = bool(os.environ.get("NO_COLOR"))
    force_color = os.environ.get("WIZZA_COLOR", "").strip().lower() in ("1", "true", "yes", "on")
    color = (not no_color) and (force_color or (sys.stdout.isatty() and ansi_ok))

    if args:
        cmd = args[0].strip().lower()
        rest = args[1:]
        if cmd in ("focus", "qwen4"):
            return _launch_mode("focus", color, extra_args=rest)
        if cmd in ("turbo", "hyper", "lossless"):
            return _launch_mode(cmd, color, extra_args=rest)
        if cmd in ("flashnext", "flash-next", "qwen38", "sc117"):
            return _launch_mode("flashnext", color, extra_args=rest)
        if cmd in ("mistral5", "mistral", "nemo"):
            backend = rest[0].lower() if rest else ""
            if backend == "hypercore":
                backend = "native"
            cuda = backend in ("cuda", "native")
            if cuda:
                rest = rest[1:]
            df = bool(rest and rest[0].lower() in ("dflash2", "df2"))
            if cuda or df:
                if df:
                    rest = rest[1:]
                hybrid = bool(df and rest and rest[0].lower() == "hybrid")
                flags = rest[1:] if hybrid else rest[:]
                df = df or "--draft" in flags or bool(flags and flags[0].lower() == "pack")
                env = {"WIZZA_NEMO_DFLASH2": "hybrid" if hybrid else ("1" if df else "0")}
                if backend == "native" and not df:
                    env.pop("WIZZA_NEMO_DFLASH2")
                if cuda:
                    env["WIZZA_NEMO_ENGINE"] = backend
                if flags and flags[0].lower() == "pack":
                    env["WIZZA_NEMO_DRAFT"] = "pack"
                    flags = flags[1:]
                for option, key in (("--target", "WIZZA_NEMO_TARGET"), ("--draft", "WIZZA_NEMO_DRAFT")):
                    if option not in flags:
                        continue
                    i = flags.index(option)
                    if key in env or flags.count(option) != 1 or len(flags) <= i+1 or flags[i+1].startswith("--"):
                        raise ValueError(f"Specify one GGUF path for {option}")
                    path = (WIZZA_ROOT / flags[i+1]).resolve()
                    if path.suffix.lower() != ".gguf" or not path.is_file():
                        raise ValueError(f"Missing {option} GGUF at {path}")
                    env[key] = str(path)
                    del flags[i:i+2]
                return _launch_mode("mistral5", color, extra_args=flags, extra_env=env)
            return _launch_mode("mistral5", color, extra_args=rest)
        if cmd in ("muse", "glimmer", "muse-glimmer", "muse15"):
            sizes = {"32k": 32768, "32768": 32768, "64k": 65536, "65536": 65536, "256k": 262144, "262144": 262144}
            context = sizes.get(rest[0].lower()) if rest else None
            if context:
                rest = rest[1:]
            fast_256k = bool(rest and rest[0].lower() == "fast")
            if fast_256k:
                if context != 262144:
                    print("[wizza] Use WIZZA.cmd muse 256k fast to enable the long-context speed preset.")
                    return 1
                rest = rest[1:]
            if rest and rest[0].lower() == "check":
                from wizza_console import console_plan, dense_label
                try:
                    cfg, path, _ = build_auto_config("muse", WIZZA_ROOT)
                    if context:
                        cfg["muse_context"] = context
                    if fast_256k:
                        cfg["muse_fast_256k"] = True
                    plan, report = auto_tune_config(cfg, WIZZA_ROOT, cfg_path=path)
                    preview = _preview_muse(plan, report)
                except (ValueError, OSError, RuntimeError) as exc:
                    print(f"[wizza] ERROR: {exc}")
                    return 1
                print(_grad(f"WIZZA ENGINE  //  MUSE GLIMMER  //  {dense_label(preview).upper()}  //  PLAN PREVIEW", bold=True, color=color))
                for line in console_plan(preview, report):
                    print(line)
                return 0
            muse_env: dict[str, str] = {}
            if context:
                muse_env["WIZZA_MUSE_CONTEXT"] = str(context)
            if fast_256k:
                muse_env["WIZZA_MUSE_FAST_256K"] = "1"
            if rest and rest[0].strip().lower() == "dense":
                muse_env.update(WIZZA_MUSE_MODE="adaptive", WIZZA_DENSE_V2="1")
                rest = rest[1:]
            elif rest and rest[0].strip().lower() in ("adaptive", "fixed", "stock"):
                muse_env["WIZZA_MUSE_MODE"] = rest[0].strip().lower()
                rest = rest[1:]
            return _launch_mode("muse", color, extra_args=rest, extra_env=muse_env)
        if cmd in ("run", "load", "auto") and len(args) >= 2:
            sub_mode = args[2].strip().lower() if len(args) >= 3 and args[2].strip().lower() in ("focus", "hyper", "turbo", "lossless") else "focus"
            return _launch_auto(args[1], color, mode=sub_mode)
        if cmd in ("pack", "autopack") and len(args) >= 2:
            tools_dir = WIZZA_ROOT / "tools"
            if str(tools_dir) not in sys.path:
                sys.path.insert(0, str(tools_dir))
            from wizza_autopack import _cli_main as autopack_cli

            target = Path(args[1])
            if target.is_dir():
                ggufs = [p for p in sorted(target.rglob("*.gguf")) if not p.name.lower().startswith(("mtp-", "dflash-"))]
                if not ggufs:
                    print(_c(f"  [wizza-pack] ERROR: No .gguf found inside {target}", (255, 95, 95), True, color))
                    return 1
                if (any(flag in rest for flag in ("--verify-index", "--upgrade-index", "--repair-index"))
                        and not any(a == "--out" or a.startswith("--out=") for a in rest)
                        and (target / "pack").is_dir()):
                    args = [*args, "--out", str(target / "pack")]
                target = ggufs[0]
            if target.is_file() and target.suffix.lower() == ".gguf":
                try:
                    from wizza_dense_cache import ensure_pack
                    check_model_files(target)
                    info = inspect_gguf(target)
                    if info.arch not in ("muse-glimmer", "qwen4exp") and not info.expert_count:
                        raise ValueError("Dense Pack is available only for Muse Glimmer.")
                    if info.arch == "muse-glimmer" and not info.expert_count:
                        if args[2:]:
                            raise ValueError("Use WIZZA_DENSE_CACHE to select the Dense pack directory.")
                        cache = Path(os.getenv("WIZZA_DENSE_CACHE") or WIZZA_ROOT / "cache/dense")
                        path, status = ensure_pack(target, cache)
                        print(f"  Dense AutoPack {status} · {path}")
                        return 0
                except (OSError, ValueError) as exc:
                    print(f"  [wizza-pack] {exc}")
                    return 1
            return autopack_cli(["--gguf", str(target), *args[2:]])
        if cmd in ("models", "list", "ls"):
            _print_discovered_models(color)
            return 0
        if cmd == "calibrate":
            return subprocess.call([sys.executable, str(WIZZA_ROOT / "server/wizza_calibration.py"), *rest], cwd=WIZZA_ROOT)
        if cmd in ("check", "autotune", "hw", "info"):
            _print_all_presets_check(color)
            return 0
        if cmd == "monitor":
            from wizza_monitor import monitor
            if rest not in ([], ["--once"]):
                print("Usage: WIZZA.cmd monitor [--once]")
                return 2
            ui = Console(color)
            ui.vt = ui.tty and (ansi_ok or ui.color)
            monitor(ui, once=bool(rest))
            return 0
        if cmd == "status":
            _print_status(color)
            return 0
        if cmd == "stop":
            return _stop_engine(color)
        if cmd in ("studio", "web", "ui"):
            webbrowser.open("http://127.0.0.1:8090/")
            return 0
        if cmd in ("-h", "--help", "help"):
            print("Usage: WIZZA.cmd [focus|turbo|hyper|lossless|flashnext|nemo [native|cuda|hypercore] [dflash2 [hybrid] [pack | --draft GGUF] [--target GGUF]]|mistral5|muse [32k|64k|256k [fast]] [adaptive|dense|fixed|stock|check]|models|run <path-or-name> [focus|lossless|turbo|hyper]|pack <gguf>|check|calibrate [--adaptive]|status|monitor [--once]|studio|stop]")
            return 0
        # Direct drop-in: `WIZZA.cmd path\to\model.gguf`
        if Path(args[0]).exists():
            return _launch_auto(args[0], color)

        print("  Unknown command. Run WIZZA.cmd help for supported options.")
        return 2

    try:
        return _interactive(color, ansi_ok)
    except (KeyboardInterrupt, EOFError):
        print()
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
