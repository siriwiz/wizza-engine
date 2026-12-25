"""Bounded NVLink A/B at server startup. Remote Cache stays the reference."""
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time

if __package__:
    from . import wizza_decode_tune as bench, wizza_devices
else:
    import wizza_decode_tune as bench
    import wizza_devices


def direct_ready(log):
    # The native check tries a real copy in each direction before enabling P2P.
    return (bool(re.search(r"wizza generate: peer GPU 1: [1-9]\d* experts", log))
            and "wizza prefill: peer GPU 1 computes" in log
            and not any(m in log for m in ("no P2P:", "using portable host-pinned staging",
                                           "test copy between the two GPUs arrived wrong")))


def peer_variant(cfg):
    out = copy.deepcopy(cfg)
    args = out["args"]
    pos = args.index("--expert-cache-device1")
    args[pos:pos+2] = ["--peer-device", "1"]
    args.remove("--remote-expert-opt")
    out["_require_p2p"] = True
    return out


def pick(record, path):
    if bench._winner(record, path, ["nvlink"]) != "nvlink":
        return "stock"
    for pair in record["trials"]:
        if sum(r["prefill_ms"] for r in pair["nvlink"]) > sum(r["prefill_ms"] for r in pair["stock"]):
            return "stock"
    return "nvlink"


def tune(cfg, report, root, emit):
    def remote(reason):
        report.gpu_transport = "Remote Cache"
        emit(f"Multi-GPU · Remote Cache ({reason})")
        return cfg

    if not report.enabled or not cfg.get("_auto_remote") or not report.multi_gpu_indices:
        return cfg
    env, args = {**os.environ, **cfg["env"]}, cfg["args"]
    if (len(report.multi_gpu_indices) != 1 or "--native" not in args or "--expert-profile" not in args
            or "--remote-expert-opt" not in args or "--expert-cache-device1" not in args
            or env.get("WIZZA_CALIBRATION") == "0" or env.get("WIZZA_ADAPTIVE_DECODE", "auto") not in {"auto", "1"}
            or env.get("WIZZA_PEER_NO_P2P", "0") != "0" or env.get("WIZZA_PEER_DIRECT") == "0"
            or env.get("WIZZA_PEER_AUTONOMOUS_LOSSY", "0") != "0"):
        return remote("hardware plan")
    main = report.hardware.device(report.primary_gpu_index)
    peer = report.hardware.device(report.multi_gpu_indices[0])
    try:
        if not wizza_devices.nvlink(main, peer):
            return remote("no confirmed bidirectional NVLink")
        # Reuse the existing binary, model, prompt and host fingerprint. Include both cards.
        key = bench._cache_path(cfg, report, root, ["nvlink"]).stem
        material = [key, main.uuid, peer.uuid, peer.cc, peer.vram_free_mib // 1024,
                    hashlib.sha256(Path(__file__).read_bytes()).hexdigest()]
        digest = hashlib.sha256(json.dumps(material).encode()).hexdigest()[:24]
        path = root / "cache" / "autotune" / f"link-{digest}.json"
        if path.is_file() and path.stat().st_size <= 32768:
            winner = pick(json.loads(path.read_bytes()), path)
            origin = "cached"
        else:
            from wizza_tokenizer import WizzaTokenizer
            tok = WizzaTokenizer(root / cfg["tokenizer"])
            deadline = time.monotonic() + 300
            with tempfile.TemporaryDirectory(prefix="wizza-link-") as tmp:
                def run(name, seed):
                    emit(f"Multi-GPU test · {name} · seed {seed}")
                    plan = cfg if name == "stock" else peer_variant(cfg)
                    log = Path(tmp) / f"{name}-{seed}.log"
                    try:
                        return bench.measure(plan, tok, log, seed, deadline)
                    except (RuntimeError, OSError) as exc:
                        if name == "stock":
                            raise
                        emit(f"NVLink trial failed ({exc})")
                        return []
                record = dict(key=path.stem, trials=bench.calibrate(["nvlink"], run))
            winner = pick(record, path)
            bench._write(path, record)
            origin = "measured"
        if winner == "stock":
            return remote(f"{origin}, NVLink did not pass speed and token checks")
        selected = peer_variant(cfg)
        selected["_decode_cache"] = str(path)
        report.gpu_transport = "NVLink P2P"
        emit(f"Multi-GPU · NVLink P2P ({origin})")
        return selected
    except Exception as exc:
        report.warnings.append(f"NVLink calibration unavailable ({exc}).")
        return remote("probe unavailable")
