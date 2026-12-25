"""Lossless, model-local GGUF layout cache. No dequantization or type conversion."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import struct
import subprocess
import wizza_dense_rtx as rtx
import sys
import tempfile
import time

from wizza_autotune import _scan_shard_tensors, _SHARD_RE, inspect_gguf_spec

LAYOUT = "dense-gguf-v1"
BLOCK = 4 << 20
RESERVE = 1 << 30
ORDER = ("attn_norm", "attn_q", "attn_k", "attn_v", "attn_qkv", "attn_q_norm", "attn_k_norm",
         "attn_output", "ffn_norm", "ffn_gate", "ffn_up", "ffn_down")


def _order(row):
    name = row[0]
    m = re.match(r"blk\.(\d+)\.([^.]+)", name)
    if m:
        op = m[2]
        return (1, int(m[1]), ORDER.index(op) if op in ORDER else len(ORDER))
    if name.startswith(("output.", "output_norm.")):
        return (2, int(name.startswith("output.")), 0)
    return (0, int(not name.startswith("token_embd.")), 0)


def _stamp(p):
    s = p.stat()
    return [s.st_size, s.st_mtime_ns, s.st_ino]


def _parts(path):
    m = _SHARD_RE.search(path.name)
    if not m:
        return [path]
    count = int(m[2])
    if int(m[1]) != 1 or not 1 <= count <= 99999:
        raise ValueError("select the first GGUF shard")
    return [path.with_name(f"{path.name[:m.start()]}-{i:05d}-of-{count:05d}.gguf")
            for i in range(1, count + 1)]


def _stream(src, n, dst=None):
    h = hashlib.sha256()
    while n:
        data = src.read(min(n, BLOCK))
        if not data:
            raise ValueError("truncated GGUF")
        h.update(data)
        if dst is not None:
            dst.write(data)
        n -= len(data)
    return h.hexdigest()


def _plan(parts):
    names, plans = set(), []
    totals = set()
    for i, p in enumerate(parts):
        directory = {}
        stamp = _stamp(p)
        kv, count, rows = _scan_shard_tensors(p, read_kv=True, directory=directory)
        if not rows or len(rows) != count or kv.get("general.type", "model") != "model":
            raise ValueError("expected a complete model GGUF")
        if (kv.get("split.no", i) != i or kv.get("split.count", 1) != len(parts)
                or (len(parts) > 1 and "split.no" not in kv)):
            raise ValueError("split index does not match file names")
        if "split.tensors.count" in kv:
            totals.add(kv["split.tensors.count"])
        start, data, align = (directory[k] for k in ("start", "data", "alignment"))
        if data > stamp[0] or data > (512 << 20):
            raise ValueError("unexpected GGUF header size")
        with p.open("rb") as f:
            raw = f.read(data)
        records = directory["records"]
        if len(raw) != data or records[rows[0][0]][2] != 0:
            raise ValueError("unexpected GGUF data start")
        buf, offset, tensors = bytearray(raw[:start]), 0, []
        for name, kind, size in sorted(rows, key=_order):
            a, b, old = records[name]
            if name in names or size <= 0 or old % align or "_exps." in name:
                raise ValueError("invalid layout or expert model")
            names.add(name)
            buf.extend(raw[a:b])
            buf.extend(struct.pack("<Q", offset))
            tensors.append(dict(name=name, type=kind, source=data+old, packed=data+offset,
                                span=size, padding=(-size) % align))
            offset += size + (-size) % align
        buf.extend(raw[directory["end"]:])
        if len(buf) != data:
            raise ValueError("tensor directory size changed")
        plans.append(dict(path=p, header=buf, size=data+offset, tensors=tensors,
                          source=[str(p), stamp, hashlib.sha256(raw).hexdigest()]))
    if totals and totals != {len(names)}:
        raise ValueError("split tensor count mismatch")
    return plans


def _verify(p, plan, entry, full):
    if p.is_symlink() or _stamp(p) != entry["stamp"] or p.stat().st_size != plan["size"]:
        raise ValueError("pack changed")
    with p.open("rb") as f:
        if f.read(len(plan["header"])) != plan["header"]:
            raise ValueError("directory mismatch")
        if full:
            for t in entry["tensors"]:
                if f.tell() != t["packed"] or _stream(f, t["span"]) != t["sha256"]:
                    raise ValueError("weight mismatch")
                if f.read(t["padding"]) != bytes(t["padding"]):
                    raise ValueError("padding mismatch")


def _build(folder, plan):
    target = folder / plan["path"].name
    with plan["path"].open("rb") as src, target.open("xb") as dst:
        dst.write(plan["header"])
        for t in plan["tensors"]:
            src.seek(t["source"])
            t["sha256"] = _stream(src, t["span"], dst)
            dst.write(bytes(t["padding"]))
    entry = dict(stamp=_stamp(target), tensors=plan["tensors"])
    _verify(target, plan, entry, True)
    return entry


def _hit(folder, sources, plans):
    strict = os.getenv("WIZZA_DENSE_VERIFY") == "1"
    try:
        meta = json.loads((folder / "index.json").read_bytes())
        if meta["layout"] != LAYOUT or meta["sources"] != sources or len(meta["files"]) != len(plans):
            return False
        for plan, entry in zip(plans, meta["files"]):
            if len(plan["tensors"]) != len(entry["tensors"]):
                return False
            for expected, actual in zip(plan["tensors"], entry["tensors"]):
                if any(actual[k] != v for k, v in expected.items()) or len(actual["sha256"]) != 64:
                    return False
            _verify(folder / plan["path"].name, plan, entry, strict)
            if strict:
                with plan["path"].open("rb") as src:
                    for t in entry["tensors"]:
                        src.seek(t["source"])
                        if _stream(src, t["span"]) != t["sha256"]:
                            return False
        return True
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return False


def ensure_pack(path: Path, cache: Path, notify=print):
    path, cache = path.resolve(), cache.resolve()
    if inspect_gguf_spec(path).arch != "muse-glimmer":
        raise ValueError("Dense Pack is for Muse Glimmer GGUFs only")
    if path.is_relative_to(cache):
        raise ValueError("already inside Dense cache")
    parts = _parts(path)
    plans = _plan(parts)
    sources = [plan["source"] for plan in plans]
    digest = hashlib.sha256(json.dumps([LAYOUT, sources]).encode()).hexdigest()
    key = re.sub("[^A-Za-z0-9_.-]", "_", path.stem)[:42] + "-" + digest[:20]
    folder = cache / key
    if folder.exists():
        if folder.is_symlink() or not _hit(folder, sources, plans):
            raise ValueError(f"invalid cache at {folder}, move it aside to rebuild")
        return folder / path.name, "hit"
    cache.mkdir(parents=True, exist_ok=True)
    required = sum(plan["size"] for plan in plans)
    if shutil.disk_usage(cache).free < required + RESERVE:
        raise OSError(f"need {required / 2**30:.2f} GiB plus 1 GiB reserve")
    notify(f"building {required / 2**30:.2f} GiB · copying and verifying original tensor bytes")
    with tempfile.TemporaryDirectory(prefix=".building-", dir=cache) as scratch:
        stage = Path(scratch) / "pack"
        stage.mkdir()
        entries = [_build(stage, plan) for plan in plans]
        if any(_stamp(p) != src[1] for p, src in zip(parts, sources)):
            raise ValueError("source changed during build")
        types = Counter(t["type"] for entry in entries for t in entry["tensors"])
        meta = dict(layout=LAYOUT, sources=sources, files=entries, ggml_types=types)
        (stage / "index.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        try:
            stage.rename(folder)
        except OSError:
            if not _hit(folder, sources, plans):
                raise
    return folder / path.name, "built"


# Native dispatch IDs shared by the pinned MMVQ and MMQ implementations.
# IQ1_M has no MMQ specialization. Type 43 (FP8) follows the MMVF backend.
NATIVE_TYPES = {2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 39, 40, 41, 42}


def native_worker(cfg, root, report, spec, *, allow_build=False, notify=print):
    """Select only a qualified ABI/SM match. Keep the original KV, template and sampler."""
    if spec.arch != "muse-glimmer" or spec.is_moe or spec.is_ple_only or spec.is_dflash_draft:
        return None
    if (os.getenv("WIZZA_DENSE_V2") == "0" or os.getenv("WIZZA_DENSE_PACK") == "0"
            or os.getenv("WIZZA_DENSE_RUNTIME") == "portable" or not cfg.get("dense_autopack", True)
            or not report.enabled or not (NATIVE_TYPES | rtx.PLAIN).intersection(spec.dense_types)):
        return None
    gpu = report.hardware.device(report.primary_gpu_index)
    if not gpu or gpu.cc < 75:
        return None
    name = "llama-server.exe" if sys.platform == "win32" else "llama-server"
    exe = str(cfg.get("exe", "")).replace("\\", "/")
    if exe not in ("bin/wizza-gguf.exe", "bin/wizza-gguf"):
        return None  # explicit worker paths always win
    mode = os.getenv("WIZZA_MUSE_MODE", cfg.get("muse_mode", "adaptive")).strip().lower()
    if mode == "stock" or os.getenv("WIZZA_DENSE_AUTOPACK") == "0":
        return None
    # Workers can be installed under any name. Only the qualified, shape-independent
    # layout is eligible. Never borrow a worker from another SM or another host ABI.
    use_legacy = (not report.multi_gpu_indices and NATIVE_TYPES.intersection(spec.dense_types)
                  and os.getenv("WIZZA_DENSE_RUNTIME") != "rtx")
    for manifest in (sorted((root / "bin").glob("*/manifest.json")) if use_legacy else []):
        try:
            metadata = json.loads(manifest.read_bytes())
            if (not isinstance(metadata, dict) or metadata.get("cc") != gpu.cc
                    or metadata.get("layout") != "dense-stripes-v2" or metadata.get("auto_layout") is not True):
                continue
        except (OSError, ValueError):
            continue
        worker = _qualified_worker(cfg, report, gpu, name, manifest.parent, metadata, mode)
        if worker:
            return worker
    folder = root / "bin/muse-rtx-v2"
    manifest = folder / "manifest.json"
    if sys.platform == "win32" and manifest.is_file():
        try:
            metadata = json.loads(manifest.read_bytes())
            return _qualified_worker(cfg, report, gpu, name, folder, metadata, mode, root=root,
                                     shared=True, spec=spec, notify=notify)
        except (ValueError, OSError, TypeError, KeyError, IndexError, subprocess.SubprocessError) as exc:
            report.warnings.append(f"Muse RTX validation failed ({exc}). Using portable CUDA.")
            return None
    if allow_build and use_legacy:
        from wizza_dense_build import try_local_build
        if try_local_build(root, gpu, report, notify):
            return native_worker(cfg, root, report, spec)
        report.warnings.append(f"No qualified native Dense v2 worker for SM{gpu.cc}. Using GGUF AutoPack.")
    return None


def _windows_cpu_supports(isa):
    # PF_*_INSTRUCTIONS_AVAILABLE, including OS support for saving the registers.
    import ctypes
    feature = {"avx": 39, "avx2": 40, "avx512": 41}.get(isa)
    return bool(feature and ctypes.windll.kernel32.IsProcessorFeaturePresent(feature))


def _qualified_worker(cfg, report, gpu, name, folder, m, mode, *, root=None, shared=False, spec=None, notify=print):
    if not folder.is_dir():
        return None
    try:
        if (m["layout"] != "dense-stripes-v2" or m["system"] != sys.platform
                or m["machine"] != platform.machine().lower()
                or m["commit"] != "414ec44fc9d2cb3577891a0d00d0991860e3f0bf"
                or not shared and (m["cc"] != gpu.cc or m["tested"] is not True
                    or m["qualification"]["graph_cases"] != 220 or len(m["qualification"]["types"]) != 22)):
            raise ValueError("incompatible build or missing GPU qualification")
        if sys.platform == "win32" and m.get("cpu_isa") and not _windows_cpu_supports(m["cpu_isa"]):
            raise ValueError("CPU does not support " + str(m["cpu_isa"]))
        hashes = m["sha256"]
        if shared and (m.get("targets") != list(rtx.TARGETS) or m.get("qualification") != "on-device-v1"
                       or "wizza-dense-check.exe" not in hashes or m.get("auto_layout") is not True):
            raise ValueError("invalid RTX worker manifest")
        if name not in hashes or not any("ggml-cuda" in f for f in hashes):
            raise ValueError("missing CUDA worker")
        if sys.platform == "win32" and any(k+".dll" not in hashes for k in (
                "ggml", "ggml-base", "ggml-cpu", "ggml-cuda", "mtmd", "llama", "llama-common", "llama-server-impl")):
            raise ValueError("incomplete CUDA worker")
        for f, expected in hashes.items():
            if shared and f in ("avx2/ggml-cpu.dll", "avx2/llama-server.exe"):
                pass
            elif Path(f).name != f or f in ("", ".", ".."):
                raise ValueError("invalid worker file")
            path = folder / f
            with path.open("rb") as src:
                if _stream(src, path.stat().st_size) != expected:
                    raise ValueError("worker file mismatch: " + f)
    except (KeyError, AttributeError, ValueError, TypeError, OSError) as exc:
        report.warnings.append(f"Native Dense v2 unavailable ({exc}), retaining prior route")
        return None
    if shared:
        cfg = rtx.device_plan(root, folder, cfg, report, spec, notify)
    env = dict(cfg.get("env") or {}, WIZZA_DENSE_PACK="1", WIZZA_DENSE_V2="1")
    worker = dict(cfg, exe=f"bin/{folder.name}/{name}", env=env, native_dense_v2=True)
    if shared and {"avx2/ggml-cpu.dll", "avx2/llama-server.exe"} <= hashes.keys() and _windows_cpu_supports("avx2"):
        # Place the AVX2 spill library beside the small entry point. CUDA and
        # the remaining libraries come from the same build in the parent.
        worker.update(exe=f"bin/{folder.name}/avx2/{name}",
                      lib_dirs=[str(folder.resolve()), *(cfg.get("lib_dirs") or ["bin"])])
    if cfg.get("muse_resident"):
        args = list(cfg["args"])
        adaptive = mode != "fixed"
        fast = os.getenv("WIZZA_MUSE_FAST", "1") != "0"
        env.update(WIZZA_MUSE_ADAPT=str(int(adaptive)), WIZZA_MUSE_FAST=str(int(fast)))
        if adaptive:
            # Native verifier adapts within the block supplied by this draft.
            width = int(args[args.index("--spec-draft-n-ubatch") + 1]) - 1
            args[args.index("--spec-draft-n-max") + 1] = str(width)
            worker["drafter_label"] = f"Muse · Dense v2 · DFlash-2 up to {width} · {report.kv_mode.upper()} KV"
        worker.update(args=args, muse_start_probe=fast and os.getenv("WIZZA_MUSE_PROBE", "1") != "0",
                      muse_elastic_kv=fast and os.getenv("WIZZA_MUSE_ELASTIC_KV", "1") != "0")
    report.changes.append(f"Native Dense v2 SM{gpu.cc} · MMVQ / MMQ / MMQ-Few · {folder.name}")
    return worker


def select_worker(cfg, root, report):
    """An sm_89-only DLL cannot run on Turing or Ampere. Never mix worker ABIs."""
    if (sys.platform != "win32" or platform.machine().lower() not in ("amd64", "x86_64")
            or cfg.get("exe") != "bin/wizza-gguf.exe"):
        return cfg
    devices = report.hardware.gpus
    force = os.getenv("WIZZA_DENSE_RUNTIME") == "portable"
    if cfg.get("family") != "muse-glimmer" and not force and devices and all(
            d.cc == 89 for d in devices) and _windows_cpu_supports("avx512"):
        return cfg
    worker = root / "bin/universal-cuda12"
    try:
        manifest = json.loads((worker / "worker.json").read_bytes())
        files = manifest["sha256"]
        required = {"llama-server.exe", "ggml-cuda.dll", "llama-server-impl.dll", "llama.dll",
                    "ggml.dll", "ggml-base.dll", "ggml-cpu-x64.dll", "llama-common.dll", "mtmd.dll",
                    "cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll", "libomp.dll"}
        if (manifest["build"] != 12973 or not required.issubset(files)
                or not all(Path(f).name == f and (worker / f).is_file() for f in files)):
            raise ValueError("incomplete worker")
    except (OSError, ValueError, KeyError, TypeError):
        report.warnings.append("Multi-architecture CUDA worker missing. Check bin/universal-cuda12.")
        return cfg
    report.changes.append("Dense CUDA 12 multi-architecture worker (b12973)")
    return dict(cfg, exe="bin/universal-cuda12/llama-server.exe")


def prepare_dense(cfg, root, report, notify=print):
    """Resolve only the worker's main model. Keep source identity and presets unchanged."""
    if cfg.get("engine_kind") != "llamacpp":
        return cfg
    args = list(cfg.get("args", []))
    indices = [i+1 for i, a in enumerate(args[:-1]) if a in ("-m", "--model")]
    if len(indices) != 1:
        return cfg
    idx = indices[0]
    path = (root / args[idx]).resolve()
    if not path.is_file() or path.suffix.lower() != ".gguf":
        return cfg
    spec = inspect_gguf_spec(path)
    if spec.arch != "muse-glimmer" or spec.is_moe or spec.is_ple_only or spec.is_dflash_draft:
        return select_worker(cfg, root, report)
    if getattr(report, "enabled", False):
        native = native_worker(cfg, root, report, spec, allow_build=True, notify=notify)
        if native:
            if native.get("muse_start_probe"):
                gpu = report.hardware.device(report.primary_gpu_index)
                key = (gpu.name, gpu.cc, gpu.vram_total_mib, str(path), path.stat().st_size,
                       path.stat().st_mtime_ns, native["args"], native["exe"])
                if "WIZZA_DENSE_TYPE_MASK" in native["env"]:
                    idx_d = next((i+1 for i,a in enumerate(native["args"]) if a in ("-md", "--model-draft", "--spec-draft-model")), None)
                    if idx_d is not None:
                        draft = (root / native["args"][idx_d]).stat()
                        key += (draft.st_size, draft.st_mtime_ns)
                    key += (native["env"]["WIZZA_DENSE_TYPE_MASK"], native["env"]["CUDA_VISIBLE_DEVICES"])
                profile = hashlib.sha256(json.dumps(key).encode()).hexdigest()
                native["muse_probe_profile"] = str(root / "cache/muse" / (profile + ".json"))
            report.drafter_label = native.get("drafter_label", report.drafter_label)
            if native["env"].get("WIZZA_MUSE_ADAPT") == "1":
                report.adaptive_draft = True
                width = native["args"][native["args"].index("--spec-draft-n-max") + 1]
                report.gdn_tc_label = re.sub(r"n-max=\d+", "n-max=" + width, report.gdn_tc_label)
                report.changes[:] = [re.sub(r"n-max=\d+", "n-max=" + width, line) for line in report.changes]
            layout = "standard layout" if native["env"].get("WIZZA_DENSE_TYPE_MASK") == "0" else "eligible GPU projections packed"
            notify(f"Muse Dense v2 · {native['exe']} · {layout}")
            return native
    cfg = select_worker(cfg, root, report)
    if os.getenv("WIZZA_MUSE_MODE", "").lower() == "stock":
        return cfg
    if (cfg.get("env") or {}).get("WIZZA_DENSE_PACK") == "1":
        notify("native GPU pack · no disk copy needed")
        return cfg
    if (not cfg.get("dense_autopack", True) or os.getenv("WIZZA_DENSE_AUTOPACK") == "0"
            or os.getenv("WIZZA_DENSE_PACK") == "0"):
        return cfg
    cache = Path(os.getenv("WIZZA_DENSE_CACHE") or root / "cache/dense")
    start = time.perf_counter()
    try:
        packed, status = ensure_pack(path, cache, notify)
    except (OSError, ValueError, KeyError, TypeError, OverflowError, struct.error) as exc:
        report.warnings.append(f"Dense AutoPack bypassed ({exc}), using source GGUF")
        return cfg
    args[idx] = str(packed)
    report.changes.append(f"Dense AutoPack {status} · original GGUF tensor types preserved")
    notify(f"{status} · {time.perf_counter()-start:.2f}s · {packed}")
    return dict(cfg, args=args, dense_source=str(path))
