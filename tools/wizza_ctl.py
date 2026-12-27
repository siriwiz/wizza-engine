"""
WIZZA ENGINE v1.0 — PROCESS SUPERVISOR & CLI CONTROLLER
=======================================================
Commands:
  python wizza_ctl.py start [--wait 240] [--keep-others]
  python wizza_ctl.py foreground
  python wizza_ctl.py status
  python wizza_ctl.py stop
  python wizza_ctl.py bench [--mode standard|quick]
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def _ansi_on() -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    if sys.platform != "win32":
        return sys.stdout.isatty()
    try:
        k32 = ctypes.windll.kernel32
        h = k32.GetStdHandle(-11)
        m = ctypes.c_uint32()
        if h and k32.GetConsoleMode(h, ctypes.byref(m)):
            k32.SetConsoleMode(h, m.value | 0x0004)
            return True
    except Exception:
        pass
    return os.environ.get("WIZZA_COLOR") == "1"


_COLOR = _ansi_on()
_R = "\x1b[0m" if _COLOR else ""
_C = "\x1b[1;38;2;0;215;110m" if _COLOR else ""
_G = "\x1b[1;38;2;185;255;35m" if _COLOR else ""
_Y = "\x1b[1;38;2;130;245;85m" if _COLOR else ""
_M = "\x1b[1;38;2;65;240;110m" if _COLOR else ""
_E = "\x1b[1;38;2;255;85;85m" if _COLOR else ""
_D = "\x1b[38;2;65;125;80m" if _COLOR else ""

WIZZA_ROOT = Path(__file__).resolve().parents[1]
SETUP_ROOT = WIZZA_ROOT.parent
SERVER_PY = WIZZA_ROOT / "server" / "wizza_server.py"
CONFIG_JSON = WIZZA_ROOT / "config" / "wizza-qwen4-hyper.json"
LOGS_DIR = WIZZA_ROOT / "logs"
PID_FILE = LOGS_DIR / "wizza-server.pid"
GATEWAY_LOG = LOGS_DIR / "wizza-gateway.log"
HYPERCORE_LOG = LOGS_DIR / "wizza-hypercore.log"


def _load_cfg() -> dict:
    return json.loads(CONFIG_JSON.read_text(encoding="utf-8-sig"))


def _base_origin(cfg: dict) -> str:
    host = cfg.get("host") or "127.0.0.1"
    if host in ("0.0.0.0", "::", ""):
        host = "127.0.0.1"
    port = int(cfg.get("port") or 8090)
    return f"http://{host}:{port}"


_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _http_json(url: str, method: str = "GET", payload: dict | None = None, timeout: float = 5.0) -> tuple[int, dict | None]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with _LOCAL_OPENER.open(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(raw)
            except Exception:
                return resp.status, {"raw": raw}
    except urllib.error.HTTPError as he:
        return he.code, None
    except Exception:
        return 0, None


def _nvidia_free_mib() -> tuple[int, int]:
    """Returns (free_mib, total_mib) via nvidia-smi."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        first = out.splitlines()[0]
        parts = [int(x.strip()) for x in first.split(",")]
        return parts[0], parts[1]
    except Exception:
        return 12282, 12282


def _free_competing_engines() -> None:
    """Stops competing local GPU inference servers (8085 / 8088) if they are holding GPU VRAM."""
    if sys.platform != "win32":
        return  # The competing engines are Windows .cmd scripts.
    free_mib, total_mib = _nvidia_free_mib()
    if free_mib >= 7500:
        return
    print(f"[wizza-ctl] GPU free VRAM is {free_mib}/{total_mib} MiB — stopping competing local GPU engines to free VRAM...", flush=True)
    for script_name in ("start-qwen4-atomicchat-iq4-xs.cmd", "start-atomic-engine.cmd"):
        script = SETUP_ROOT / script_name
        if script.is_file():
            subprocess.run(["cmd.exe", "/c", str(script), "stop"], cwd=str(SETUP_ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(2.0)
    free_after, _ = _nvidia_free_mib()
    print(f"[wizza-ctl] GPU free VRAM ready: {free_after}/{total_mib} MiB", flush=True)


def _build_env() -> dict[str, str]:
    env = dict(os.environ)
    cuda_bin = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin"
    if os.path.isdir(cuda_bin) and cuda_bin.lower() not in env.get("PATH", "").lower():
        env["PATH"] = cuda_bin + os.pathsep + env.get("PATH", "")
    env["PYTHONUTF8"] = "1"
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        out = subprocess.check_output(
            ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
            text=True,
            timeout=5,
        )
        return f'"{pid}"' in out
    except Exception:
        return False


STOP_GRACE_S = 20.0


def _start_time(pid: int) -> str | None:
    """Kernel start time of a live process, so a reused PID is never mistaken for it."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except (OSError, IndexError):
        return None
    return None if fields[0] == "Z" else fields[19]


def _wizza_kind(pid: int) -> str | None:
    """'server' or 'engine' only for this user's processes running this installation's files."""
    proc = Path(f"/proc/{pid}")
    try:
        if proc.stat().st_uid != os.getuid():
            return None
        argv = proc.joinpath("cmdline").read_bytes().decode(errors="replace").split("\0")
        exe = os.readlink(proc / "exe")
        cwd = os.readlink(proc / "cwd")
    except OSError:
        return None
    if exe.startswith(os.path.realpath(WIZZA_ROOT / "bin") + os.sep):
        return "engine"
    if not os.path.basename(argv[0]).startswith("python"):
        return None
    args = iter(argv[1:])
    for arg in args:
        if arg in ("-c", "-m"):
            return None
        if arg in ("-X", "-W"):
            next(args, None)  # The option's value is a separate argument.
            continue
        if not arg.startswith("-"):
            same = os.path.realpath(os.path.join(cwd, arg)) == os.path.realpath(SERVER_PY)
            return "server" if same else None
    return None


def _descendants(pid: int) -> list[int]:
    found = []
    for children in Path(f"/proc/{pid}/task").glob("*/children"):
        try:
            for child in map(int, children.read_text().split()):
                found += [child, *_descendants(child)]
        except OSError:
            pass
    return found


def _wizza_processes() -> dict[int, tuple[str, str]]:
    """{pid: (kind, start time)} for servers, their engine children and orphaned engines."""
    found = {}
    for entry in os.listdir("/proc"):
        if not entry.isdigit() or int(entry) == os.getpid():
            continue
        pid = int(entry)
        kind, started = _wizza_kind(pid), _start_time(pid)
        if kind and started:
            found[pid] = (kind, started)
    root = os.path.realpath(WIZZA_ROOT) + os.sep
    for server in [p for p, (kind, _) in found.items() if kind == "server"]:
        for child in _descendants(server):
            try:
                ours = os.readlink(f"/proc/{child}/exe").startswith(root)
            except OSError:
                continue
            started = _start_time(child)
            if ours and started:
                found.setdefault(child, ("engine", started))
    return found


def _signal_and_wait(targets: dict[int, tuple[str, str]], sig: int, wait_s: float) -> None:
    for pid, (_, started) in targets.items():
        if _start_time(pid) == started:
            try:
                os.kill(pid, sig)
            except OSError:
                pass
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline and any(_start_time(p) == s for p, (_, s) in targets.items()):
        time.sleep(0.1)


def _listeners(port: int) -> tuple[set[str], set[int]]:
    """Socket inodes listening on the port and the PIDs visible to this user that hold them."""
    inodes = set()
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            rows = Path(table).read_text().splitlines()[1:]
        except OSError:
            continue
        for row in (r.split() for r in rows):
            if row[3] == "0A" and int(row[1].rsplit(":", 1)[1], 16) == port:
                inodes.add(f"socket:[{row[9]}]")
    pids = set()
    for entry in os.listdir("/proc") if inodes else []:
        if not entry.isdigit():
            continue
        try:
            with os.scandir(f"/proc/{entry}/fd") as fds:
                if any(os.readlink(fd.path) in inodes for fd in fds):
                    pids.add(int(entry))
        except OSError:
            pass
    return inodes, pids


def _stop_linux(port: int) -> int:
    targets = _wizza_processes()
    servers = {p: v for p, v in targets.items() if v[0] == "server"}
    # The server drains and closes its own engine; whatever survives is signalled next.
    _signal_and_wait(servers, signal.SIGTERM, STOP_GRACE_S)
    # Scan again: the server may have started a replacement engine while closing.
    targets.update(_wizza_processes())
    rest = {p: v for p, v in targets.items() if _start_time(p) == v[1]}
    _signal_and_wait(rest, signal.SIGTERM, min(5.0, STOP_GRACE_S))
    _signal_and_wait(rest, signal.SIGKILL, 5.0)
    PID_FILE.unlink(missing_ok=True)

    survivors = [p for p, (_, started) in targets.items() if _start_time(p) == started]
    if survivors:
        print(f"{_C}[wizza]{_R} {_E}Could not stop Wizza process(es) {survivors}.{_R}")
        return 1
    if targets:
        print(f"{_C}[wizza]{_R} {_G}Wizza Engine stopped and GPU VRAM released.{_R}")
    inodes, pids = _listeners(port)
    if inodes:
        owner = ", ".join(f"PID {p}" for p in sorted(pids)) or "owned by another user"
        print(f"{_C}[wizza]{_R} {_E}port {port} is held by another program ({owner}); Wizza left it alone.{_R}")
        return 1
    if not targets:
        print(f"{_C}[wizza]{_R} {_D}Wizza Engine is not running.{_R}")
    return 0


def cmd_stop(cfg: dict) -> int:
    if sys.platform != "win32":
        return _stop_linux(int(cfg.get("port") or 8090))
    stopped_any = False
    if PID_FILE.is_file():
        try:
            pid = int(PID_FILE.read_text(encoding="utf-8").strip())
            if _pid_alive(pid):
                subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                stopped_any = True
        except Exception:
            pass
        try:
            PID_FILE.unlink()
        except OSError:
            pass

    # Also stop any foreground wizza_server.py holding the configured TCP port
    port = int(cfg.get("port") or 8090)
    try:
        ns = subprocess.check_output(["netstat", "-ano", "-p", "tcp"], text=True, timeout=5)
        pids = set()
        for line in ns.splitlines():
            parts = line.split()
            if len(parts) >= 5 and parts[3].upper() == "LISTENING" and parts[1].endswith(f":{port}"):
                if parts[4].isdigit() and int(parts[4]) > 0 and int(parts[4]) != os.getpid():
                    pids.add(int(parts[4]))
        for p in pids:
            r = subprocess.run(["taskkill", "/PID", str(p), "/T", "/F"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if r.returncode == 0:
                stopped_any = True
    except Exception:
        pass

    # Also ensure no orphan engine binary remains
    for img in ("wizza-engine.exe", "wizza-flashnext.exe", "wizza-gguf.exe", "wizza-mistral5.exe"):
        out = subprocess.run(["taskkill", "/IM", img, "/T", "/F"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if out.returncode == 0:
            stopped_any = True

    if stopped_any:
        print(f"{_C}[wizza]{_R} {_G}Wizza Engine stopped and GPU VRAM released.{_R}")
    else:
        print(f"{_C}[wizza]{_R} {_D}Wizza Engine is not running.{_R}")
    return 0


def cmd_status(cfg: dict) -> int:
    origin = _base_origin(cfg)
    code, tel = _http_json(f"{origin}/api/wizza/telemetry", timeout=4.0)
    if code != 200 or not tel:
        print(f"{_C}[wizza]{_R} {_E}OFFLINE{_R} ({origin})")
        return 1
    gpu = tel.get("gpu") or {}
    hc = tel.get("hypercore") or {}
    print(f"{_D}=================================================================={_R}")
    print(f"  {_M}{tel.get('engine')}{_R}  //  STATUS: {_G}{str(tel.get('status')).upper()}{_R}")
    print(f"{_D}=================================================================={_R}")
    print(f"  {_C}Web Chat Studio :{_R} {_G}{tel.get('studio_url')}{_R}")
    print(f"  {_C}OpenAI Base URL :{_R} {_G}{tel.get('openai_base_url')}{_R}")
    print(f"  {_C}Primary Model   :{_R} {tel.get('model')}")
    if gpu.get("vram_total_mib") is not None:
        print(f"  {_C}GPU VRAM        :{_R} {_Y}{gpu.get('vram_used_mib')} / {gpu.get('vram_total_mib')} MiB{_R} ({gpu.get('name')})")
    print(f"  {_C}MoE GPU Cache   :{_R} {_C}{hc.get('expert_slots_active')} / 10,240 experts ({hc.get('expert_cache_gib')} GiB){_R} | Hit Rate: {_G}{hc.get('expert_hit_rate_pct')}%{_R}")
    print(f"  {_C}Prompt Kernels  :{_R} {hc.get('prompt_kernels_line')}")
    print(f"  {_C}Drafter Stack   :{_R} {_M}Hybrid Auto (MTP + DFlash2 Q4){_R} | {hc.get('mtp_format')} ({hc.get('mtp_vram_mib')} MiB)")
    print(f"  {_C}Decode Velocity :{_R} Last {_G}{hc.get('last_decode_tok_s')} tok/s{_R} | Median {_G}{hc.get('median_decode_tok_s')} tok/s{_R} | Peak {_G}{hc.get('peak_decode_tok_s')} tok/s{_R}")
    print(f"{_D}=================================================================={_R}")
    return 0


def cmd_start(cfg: dict, wait_s: int, keep_others: bool) -> int:
    origin = _base_origin(cfg)
    code, tel = _http_json(f"{origin}/api/wizza/telemetry", timeout=2.5)
    if code == 200 and tel and tel.get("status") == "online":
        print(f"[wizza-ctl] Wizza Engine is already ONLINE at {origin}")
        return cmd_status(cfg)

    if not keep_others:
        _free_competing_engines()

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    # Keep the last boot available for diagnosing a crash, including its sampling trace.
    for lp in (HYPERCORE_LOG, GATEWAY_LOG, HYPERCORE_LOG.with_suffix(".sampling.jsonl")):
        if lp.is_file():
            lp.replace(lp.with_name(lp.stem + ".previous" + lp.suffix))

    env = _build_env()
    log_fh = open(GATEWAY_LOG, "w", encoding="utf-8", errors="replace")

    CREATE_NEW_PROCESS_GROUP = 0x00000200
    DETACHED_PROCESS = 0x00000008
    CREATE_BREAKAWAY_FROM_JOB = 0x01000000

    cmd = [sys.executable, str(SERVER_PY), "--config", str(CONFIG_JSON)]
    if sys.platform != "win32":
        proc = subprocess.Popen(cmd, cwd=str(WIZZA_ROOT), env=env, stdin=subprocess.DEVNULL,
                                stdout=log_fh, stderr=subprocess.STDOUT, start_new_session=True)
    else:
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(WIZZA_ROOT),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                creationflags=CREATE_NEW_PROCESS_GROUP | DETACHED_PROCESS | CREATE_BREAKAWAY_FROM_JOB,
                close_fds=True,
            )
        except OSError:
            proc = subprocess.Popen(
                cmd,
                cwd=str(WIZZA_ROOT),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                creationflags=CREATE_NEW_PROCESS_GROUP | DETACHED_PROCESS,
                close_fds=True,
            )

    log_fh.close()
    PID_FILE.write_text(str(proc.pid), encoding="utf-8")
    print(f"[wizza-ctl] Spawned Wizza HyperCore Gateway (PID {proc.pid}) -> waiting up to {wait_s}s for model + CUDA warm-up...", flush=True)

    deadline = time.time() + wait_s
    dots = 0
    while time.time() < deadline:
        if proc.poll() is not None:
            print(f"\n[wizza-ctl] ERROR: Gateway exited early with code {proc.returncode}. Tail of log:", file=sys.stderr)
            if GATEWAY_LOG.is_file():
                print(GATEWAY_LOG.read_text(encoding="utf-8", errors="replace")[-2000:], file=sys.stderr)
            return 1

        h_code, h_body = _http_json(f"{origin}/health", timeout=2.0)
        if h_code == 200:
            if dots:
                print("", flush=True)
            time.sleep(0.5)
            return cmd_status(cfg)

        sys.stdout.write(".")
        sys.stdout.flush()
        dots += 1
        time.sleep(1.5)

    print(f"\n[wizza-ctl] Timed out after {wait_s}s waiting for {origin}/health", file=sys.stderr)
    return 1


def cmd_foreground(cfg: dict, keep_others: bool) -> int:
    if not keep_others:
        _free_competing_engines()
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    env = _build_env()
    cmd = [sys.executable, str(SERVER_PY), "--config", str(CONFIG_JSON)]
    if sys.platform != "win32":
        # Replace this process so Ctrl+C and signals reach the server directly.
        os.chdir(WIZZA_ROOT)
        os.execve(sys.executable, cmd, env)
    return subprocess.call(cmd, cwd=str(WIZZA_ROOT), env=env)


def cmd_bench(cfg: dict, mode: str) -> int:
    origin = _base_origin(cfg)
    print(f"[wizza-ctl] Running Wizza Live Speed Benchmark ({mode}) against {origin} ...", flush=True)
    code, res = _http_json(f"{origin}/api/wizza/benchmark", method="POST", payload={"mode": mode}, timeout=300.0)
    if code != 200 or not res or not res.get("ok"):
        print(f"[wizza-ctl] Benchmark failed (HTTP {code}): {res}", file=sys.stderr)
        return 1
    b = res["benchmark"]
    print(f"\n======================================================================")
    print(f"  WIZZA ENGINE v1.0 — VERIFIED BENCHMARK REPORT")
    print(f"======================================================================")
    print(f"  17 * 23 = 391 Sanity : {'PASS' if b.get('arithmetic_391_verified') else 'FAIL'}")
    print(f"  Best TTFT            : {b.get('best_ttft_ms')} ms")
    print(f"  Median Prose Speed   : {b.get('median_prose_tok_s')} tok/s")
    print(f"  Peak Burst Speed     : {b.get('peak_tok_s')} tok/s")
    print(f"----------------------------------------------------------------------")
    for r in b.get("runs", []):
        print(f"  - {r['suite']:<40} : {r['decode_tok_s']:>6.2f} tok/s  (TTFT {r['ttft_ms']} ms, {r['completion_tokens']} tok)")
    print(f"======================================================================")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Wizza Engine v1.0 Controller")
    ap.add_argument("action", nargs="?", default="start", choices=["start", "foreground", "status", "stop", "bench"])
    ap.add_argument("--wait", type=int, default=240, help="Seconds to wait for readiness")
    ap.add_argument("--keep-others", action="store_true", help="Do not stop competing local GPU inference engines")
    ap.add_argument("--mode", default="standard", choices=["standard", "quick"], help="Benchmark mode")
    args = ap.parse_args()

    cfg = _load_cfg()
    if args.action == "start":
        return cmd_start(cfg, args.wait, args.keep_others)
    if args.action == "foreground":
        return cmd_foreground(cfg, args.keep_others)
    if args.action == "status":
        return cmd_status(cfg)
    if args.action == "stop":
        return cmd_stop(cfg)
    if args.action == "bench":
        return cmd_bench(cfg, args.mode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
