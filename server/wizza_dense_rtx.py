"""First-use GPU validation for the Windows Muse multi-architecture worker."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

TYPES = dict(zip((2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 39, 40, 41, 42),
                 "q4_0 q4_1 q5_0 q5_1 q8_0 q2_k q3_k q4_k q5_k q6_k iq2_xxs iq2_xs iq3_xxs iq1_s "
                 "iq4_nl iq3_s iq2_s iq4_xs mxfp4 nvfp4 q1_0 q2_0".split()))
TARGETS = (75, 86, 89, 120)
# These keep the pinned backend's standard storage and arithmetic.
PLAIN = {0, 1, 29, 30, 34, 35, 43, 143}
SHAPES = [(width, fused) for width in (1, 2, 4, 8, 15, 32, 127, 256)
          for fused in range(2 if width in (1, 32) else 1)]
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def mask(types):
    return format(sum(1 << i for i in set(types)), "x")


def _measure(folder, gpu, types, packed, dst):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu.uuid,
               WIZZA_DENSE_PACK=str(int(packed)), WIZZA_DENSE_V2=str(int(packed)),
               WIZZA_DENSE_TRACE="1", WIZZA_DENSE_TYPE_MASK=mask(types))
    env["PATH"] = os.pathsep.join([str(folder), str(folder.parent), env.get("PATH", "")])
    dst.unlink(missing_ok=True)
    proc = subprocess.run([str(folder / "wizza-dense-check.exe"), str(dst), mask(types)],
                          env=env, cwd=dst.parent, capture_output=True, check=True,
                          timeout=180, text=True, errors="replace", creationflags=NO_WINDOW)
    by_name = {TYPES[i]: i for i in types}
    rows = {i: {} for i in types}
    for line in proc.stdout.splitlines():
        if not re.fullmatch(r"\S+ \d+ [01] [01] [0-9.]+", line):
            continue
        name, width, fused, active, t = line.lower().split()
        row = rows[by_name[name]]
        key = (int(width), int(fused))
        if key in row or int(active) != int(packed) or not 0 < float(t) < 1e7:
            raise ValueError("invalid Dense graph timing or dispatch")
        row[key] = float(t)
    if any(set(row) != set(SHAPES) for row in rows.values()):
        raise ValueError("incomplete Dense validation")
    if packed:
        for path in ("MMVQ", "MMQ"):
            dispatched = {c.split()[0].lower() for c in proc.stderr.split("case ")[1:]
                          if "wizza-packed " + path + " " in c}
            if set(by_name) != dispatched:
                raise ValueError(f"missing {path} dispatch")
    if dst.stat().st_size != len(types) * 1024 * 4 * sum(w for w, _ in SHAPES):
        raise ValueError("incomplete Dense result")
    return hashlib.sha256(dst.read_bytes()).hexdigest(), rows


def _times(row):
    return [sum(t for (width, _), t in row.items() if (width <= 15) == decode)
            for decode in (True, False)]


def _compare(trials, types):
    # The two directions limit bias from startup, clock ramp and warm caches.
    if len(trials) != 4 or len({digest for digest, _ in trials}) != 1:
        raise ValueError("packed and standard CUDA graph outputs differ")
    result = {}
    for i in types:
        a, b, c, d = [_times(rows[i]) for _, rows in trials]
        if any(not 0 < x < 1e9 for pair in (a, b, c, d) for x in pair):
            raise ValueError("invalid CUDA measurement")
        result[str(i)] = [a, b, c, d]
    return dict(sha256=trials[0][0], times=result)


def _winner(record, types):
    if (not re.fullmatch("[0-9a-f]{64}", record["sha256"])
            or set(record["times"]) != {str(i) for i in types}):
        raise ValueError("incomplete Dense qualification")
    selected = set()
    for i in types:
        a, b, c, d = record["times"][str(i)]
        if any(len(pair) != 2 or any(type(x) not in (int, float) or not 0 < x < 1e9 for x in pair)
               for pair in (a, b, c, d)):
            raise ValueError("invalid Dense calibration cache")
        # Do not trade prefill speed for decode speed, or vice versa.
        if all(b[j] <= a[j] and c[j] <= d[j] for j in range(2)) and sum(b+c) <= .98 * sum(a+d):
            selected.add(i)
    return selected


def qualify(folder, root, gpu, types, fingerprint, notify):
    if not types:
        return set()
    driver = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version",
                                      "--format=csv,noheader", "-i", gpu.uuid],
                                     timeout=12, text=True, creationflags=NO_WINDOW).strip()
    if not re.fullmatch(r"\d+(?:\.\d+)+", driver):
        raise ValueError("unknown NVIDIA driver")
    data = [fingerprint, gpu.uuid, gpu.cc, driver, sorted(types), hashlib.sha256(Path(__file__).read_bytes()).hexdigest()]
    key = hashlib.sha256(json.dumps(data).encode()).hexdigest()
    path = root / "cache/muse" / ("dense-rtx-" + key[:24] + ".json")
    try:
        if path.stat().st_size <= 32768:
            record = json.loads(path.read_bytes())
            if record["key"] == key:
                return _winner(record, types)
    except (OSError, KeyError, TypeError, ValueError):
        pass
    notify(f"Checking Muse CUDA on SM{gpu.cc} · {len(types)} tensor types, first start")
    with tempfile.TemporaryDirectory(prefix="wizza-graphs-") as tmp:
        trials = [_measure(folder, gpu, types, packed, Path(tmp) / "output.bin")
                  for packed in (False, True, True, False)]
    record = dict(key=key, **_compare(trials, types))
    selected = _winner(record, types)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        target = Path(tmp) / "record.json"
        target.write_text(json.dumps(record), encoding="utf8")
        target.replace(path)
    return selected


def device_plan(root, folder, cfg, report, spec, notify):
    """Validate every selected device. Shared packing must be safe on all used GPUs."""
    devices = [report.hardware.device(i) for i in [report.primary_gpu_index, *report.multi_gpu_indices]]
    if not all(g and g.uuid and g.cc in TARGETS for g in devices):
        raise ValueError("no matching CUDA architecture or device UUID")
    from wizza_autotune import inspect_gguf_spec
    from wizza_dflash_match import compatible
    args = list(cfg["args"])
    types = set(spec.dense_types)
    for pos, flag in enumerate(args):
        if flag in ("-md", "--model-draft", "--spec-draft-model"):
            draft = inspect_gguf_spec((root / args[pos + 1]).resolve())
            if not compatible(spec, draft):
                raise ValueError("incompatible Muse assistant")
            types.update(draft.dense_types)
    eligible = types.intersection(TYPES)
    if not types or types - TYPES.keys() - PLAIN:
        raise ValueError("unknown target or draft tensor types")
    fingerprint = hashlib.sha256((folder / "manifest.json").read_bytes()).hexdigest()
    chosen = set(eligible)
    for gpu in devices:
        try:
            chosen &= qualify(folder, root, gpu, eligible, fingerprint, notify)
        except (ValueError, subprocess.CalledProcessError) as exc:
            if len(eligible) < 2:
                raise
            # A single unsupported kernel must not invalidate the other formats.
            notify(f"Muse mixed validation failed ({exc}). Checking each format separately.")
            passed = set()
            for kind in sorted(eligible):
                try:
                    passed.update(qualify(folder, root, gpu, {kind}, fingerprint, notify))
                except (ValueError, subprocess.CalledProcessError) as err:
                    notify(f"Muse {TYPES[kind]} stays in standard layout ({err})")
            if not passed:
                raise
            chosen &= passed
    # Match CUDA ordinals to the planner, including a reordered visibility mask.
    # The split weights are indexed by the planner's device order.
    hw = report.hardware
    if len(devices) == 1:
        ordered = devices
    else:
        if "-sm" not in args or args[args.index("-sm")+1] != "layer" or "-ts" not in args:
            raise ValueError("custom tensor split")
        idx = args.index("-ts")+1
        weights = args[idx].split(",")
        if len(weights) != len(hw.gpus):
            raise ValueError("unexpected split weights")
        ordered = [g for g in hw.gpus if g in devices]
        args[idx] = ",".join(w for g, w in zip(hw.gpus, weights) if g in devices)
    if "-mg" in args:
        args[args.index("-mg")+1] = str(ordered.index(devices[0]))
    env = dict(cfg.get("env") or {}, CUDA_VISIBLE_DEVICES=",".join(g.uuid for g in ordered),
               WIZZA_DENSE_TYPE_MASK=mask(chosen))
    names = ", ".join(TYPES[i] for i in sorted(chosen)) or "none"
    report.changes.append(f"Muse RTX · packed types {names} · other tensors retain original layout")
    return dict(cfg, args=args, env=env)
