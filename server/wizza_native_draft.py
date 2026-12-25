"""Select a compatible HyperCore DFlash2 worker configuration on first use.

DF2P v1 stores tiled matrix inputs, selector codebooks and F32 scalars.
A filename or a GGUF target label alone says nothing about draft compatibility.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import tempfile
import time

if __package__:
    from . import wizza_decode_tune as decode
    from .wizza_calibration import cache_file
else:
    import wizza_decode_tune as decode
    from wizza_calibration import cache_file

FAMILY = {
    "wizza-engine": ("qwen4-35b-a3b", "block-input", "d6676db4a3979dc9ab930a7caec7c83928e9063f259180e05d90ca2d3b48e629"),
    "wizza-flashnext": ("qwen38-flashnext", "output", "4a42b98220ea7880664002c8edda1563aecbae754b762a2e2f31b2b91ee93ecd"),
}
MIB = 1 << 20
_arg = decode._arg


def fingerprint(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(4*MIB):
            h.update(block)
    return h.hexdigest()


def read_index(path):
    size = path.stat().st_size
    with path.open("rb") as f:
        magic, version, count = struct.unpack("<4sII", f.read(12))
        if magic != b"DF2P" or version != 1 or not 0 < count <= MIB or size > 2**31:
            raise ValueError("expected a DF2P v1 draft")
        data = f.read(count).decode("ascii")
        if len(data) != count:
            raise ValueError("truncated draft directory")
    if "\x00" in data or "\r" in data or not data.rstrip().endswith("end") or "\nend\n" not in data:
        raise ValueError("invalid draft directory")
    cfg, layers = {}, {}
    end = 0
    for line in data.rstrip().split("\n")[:-1]:
        fields = line.split()
        if line.startswith("cfg ") and len(fields) == 3 and fields[1] not in cfg:
            cfg[fields[1]] = fields[2]
        elif line.startswith("t ") and len(fields) == 7 and fields[1] not in layers:
            _, name, kind, *numbers = fields
            rows, cols, start, length = map(int, numbers)
            blocks, stride = {"q4_0":(32,18), "q8_0":(32,34), "bf16":(1,2), "f32":(1,4)}[kind]
            if (min(rows,cols) < 1 or cols % blocks or length != rows * (cols//blocks) * stride
                    or start < end or start % 256 or start+length > size-12-count):
                raise ValueError("invalid tensor extent for " + name)
            end = start + length
            layers[name] = (kind, rows, cols)
        else:
            raise ValueError("unexpected or duplicate draft record")
    if not layers or not 0 <= size - 12 - count - end < 256:
        raise ValueError("incomplete draft")
    return cfg, layers


def compatible(base, trial):
    cfg, expected = base
    meta, tensors = trial
    # Both legacy bundles can share a source string. Check taps, heads, RoPE,
    # mask, window, rank, vocab, layer count and every tensor shape instead.
    if cfg != meta or expected.keys() != tensors.keys():
        raise ValueError("different draft architecture or tap plan")
    groups = {}
    formats = set()
    for name, (original, rows, cols) in expected.items():
        kind, r, c = tensors[name]
        if (rows,cols) != (r,c):
            raise ValueError("draft shape mismatch")
        if original == "f32":
            if kind != original:
                raise ValueError("norm or convolution changed type")
            continue
        if name.endswith("_codebook"):
            if kind not in ("bf16","q4_0"):
                raise ValueError("unsupported selector storage")
            group = "selector"
        else:
            if kind not in ("q4_0", "q8_0"):
                raise ValueError("draft matrices require Q4_0 or Q8_0")
            formats.add(kind)
            prefix, role, _ = name.rsplit(".",2) if name.count(".") >= 2 else ("","",name)
            if role in ("q_proj","k_proj","v_proj"):
                group = prefix+".qkv"
            elif role in ("gate_proj","up_proj"):
                group = prefix+".gate_up"
            else:
                group = name
        if groups.setdefault(group,kind) != kind:
            raise ValueError("inconsistent fused draft group")
    return {"q4_0":"Q4", "q8_0":"Q8", "q4_0+q8_0":"Q4/Q8"}["+".join(sorted(formats))]


def candidates(root, primary, base, family, room, emit):
    folders = {primary.parent, primary.parent/"draft", primary.parent/"dflash2",
               root/"cache/dflash2", root/"models/_shared"/family/"dflash2", base.parent}
    if primary.parent.parent != root/"models" and (root/"models") in primary.parents:
        folders.add(primary.parent.parent/"dflash2")
    paths = {p.resolve() for folder in folders for p in folder.glob("*.pack")
             if p.is_file() and p.resolve() != base}
    if not paths:
        return {}
    reference = read_index(base)
    found = {}
    for path in sorted(paths):
        try:
            extra = path.stat().st_size - base.stat().st_size
            if extra > room:
                continue
            trial = read_index(path)
            if trial[0].get("hidden") != reference[0].get("hidden"):
                continue
            label = compatible(reference, trial)
            key = fingerprint(path)
            if key not in (f[2] for f in FAMILY.values()):
                found.setdefault(key,(path,label))
        except (OSError, ValueError, KeyError, struct.error) as exc:
            emit(f"DF2P omitted {path.name} ({exc})")
    return found


def _driver_version():
    try:
        driver = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
        version = ctypes.c_int()
        if driver.cuDriverGetVersion(ctypes.byref(version)) == 0:
            return version.value
    except (OSError, AttributeError):
        pass
    return None


def _key(cfg, report, root, variants):
    gpu = report.hardware.device(report.primary_gpu_index)
    args = cfg["args"]
    stats = []
    for f in ("--native","--draft-model","--mtp-draft-vocab"):
        p = root/_arg(args,f)
        stats.append((str(p),p.stat().st_size,p.stat().st_mtime_ns))
    pack = root/_arg(args,"--pack")
    for p in (pack/"index.txt",pack/"native_experts.txt",pack/"dense.bin",root/cfg["tokenizer"]/"tokenizer.json"):
        stats.append((str(p),p.stat().st_size,p.stat().st_mtime_ns))
    primary = root/_arg(args,"--native")
    shards = re.fullmatch(r"(.+)-[0-9]{5}-of-([0-9]{5})\.gguf", primary.name, re.I)
    if shards:
        for i in range(2, int(shards[2])+1):
            p = primary.with_name(f"{shards[1]}-{i:05d}-of-{shards[2]}.gguf")
            stats.append((str(p),p.stat().st_size,p.stat().st_mtime_ns))
    devices = [(g.uuid,g.cc,g.vram_total_mib,g.vram_free_mib//1024) for g in report.hardware.gpus]
    ident = [cache_file(cfg,report.hardware,gpu,root).stem, stats, sorted(variants), args,
             devices, _driver_version(), cfg.get("env"), fingerprint(Path(__file__)), fingerprint(Path(decode.__file__)),
             sorted((k,v) for k,v in os.environ.items() if k.startswith(("WIZZA_","CUDA_VISIBLE_DEVICES")))]
    return hashlib.sha256(json.dumps(ident,sort_keys=True).encode()).hexdigest()


def _variant(cfg, name, variants):
    if name == "stock":
        return cfg
    env, args = dict(cfg.get("env",{})), list(cfg["args"])
    if name == "selector-vram":
        env["WIZZA_DF2_CB_HOST"] = "0"
        label = "Q4"
    else:
        path,label = variants[name]
        args[args.index("--draft-model")+1] = str(path)
    return dict(cfg, args=args, env=env, _df2_quant=label)


def _choose(trials, names):
    # Reject a prefill regression even if decode would compensate for it.
    eligible = []
    for name in names:
        if len(trials)!=2 or any(not decode._paired(p["stock"],p.get(name,[])) for p in trials):
            continue
        def prefill(row):
            return sum(x["prefill_ms"] for x in row)
        if all(prefill(p[name]) <= prefill(p["stock"]) for p in trials):
            eligible.append(name)
    return decode.choose(trials, eligible)


def _calibrate(cfg, root, variants, emit):
    if __package__:
        from .wizza_tokenizer import WizzaTokenizer
    else:
        from wizza_tokenizer import WizzaTokenizer
    tok = WizzaTokenizer(root/cfg["tokenizer"])
    deadline = time.monotonic()+300
    with tempfile.TemporaryDirectory(prefix="wizza-df2-") as tmp:
        def run(name,seed):
            if time.monotonic() >= deadline:
                return []
            title = name if name in ("stock","selector-vram") else variants[name][0].name
            emit(f"DFlash2 AutoTune · {title} · seed {seed}")
            try:
                log = Path(tmp)/f"{name}-{seed}.log"
                rows = decode.measure(_variant(cfg,name,variants),tok,log,seed,deadline)
                if "wizza dflash2: selector codebooks:" not in log.read_text("utf8",errors="replace") or rows[0]["native"].get("slots") is None:
                    raise RuntimeError("no active DFlash2")
                return rows
            except (OSError,RuntimeError,ValueError) as exc:
                if name == "stock":
                    raise
                emit(f"DFlash2 skipped {title} ({exc})")
                return []
        first = {name:run(name,42) for name in ["stock",*variants]}
        eligible = [n for n in variants if decode._paired(first["stock"],first[n])
                    and decode.cost(first[n]) < decode.cost(first["stock"])
                    and sum(x["prefill_ms"] for x in first[n]) <= sum(x["prefill_ms"] for x in first["stock"])]
        if not eligible:
            return [first]
        # Reverse the order of execution, repeat every viable option.
        second = {name:run(name,73) for name in [*reversed(eligible),"stock"]}
        return [first,second]


def tune(cfg, raw, report, root, emit):
    """Run after placement and decode tuning, before starting the serving process."""
    try:
        args, env = cfg["args"], cfg.get("env",{})
        stem = Path(cfg["exe"]).stem
        family = next((f for n,f in FAMILY.items() if stem==n or stem.startswith(n+"-")),None)
        if (not family or not report.enabled or _arg(args,"--draft")!="dflash2"
                or os.getenv("WIZZA_DFLASH2_AUTO",env.get("WIZZA_DFLASH2_AUTO"))=="0"
                or os.getenv("WIZZA_CALIBRATION",env.get("WIZZA_CALIBRATION"))=="0"
                or not all(_arg(args,f) for f in ("--native","--pack","--draft-model","--mtp-draft-vocab"))
                or _arg(args,"--draft-tap")!=family[1]):
            return cfg
        gpu = report.hardware.device(report.primary_gpu_index)
        if not gpu or gpu.cc<75 or gpu.vram_free_mib<3072:
            return cfg
        base = (root/_arg(args,"--draft-model")).resolve()
        # Honor operator-selected files and offline calibration choices.
        if base.name!="dflash2-q4.pack" or fingerprint(base)!=family[2]:
            return cfg
        primary = (root/_arg(args,"--native")).resolve()
        reserve = int(_arg(args,"--vram-reserve-mib") or 512)
        room = max(0,min(gpu.vram_free_mib//20,reserve-384))*MIB
        variants = candidates(root,primary,base,family[0],room,emit)
        if (room>=72*MIB and "WIZZA_DF2_CB_HOST" not in os.environ
                and "WIZZA_DF2_CB_HOST" not in raw.get("env",{}) and env.get("WIZZA_DF2_CB_HOST","1")=="1"):
            variants["selector-vram"] = None
        if not variants:
            return cfg
        key = _key(cfg,report,root,variants)
        path = root/"cache/native-dflash2"/(key+".json")
        if path.is_file() and path.stat().st_size<2*MIB:
            record = json.loads(path.read_bytes())
            if record.get("key") != key or record.get("disabled"):
                return cfg
            trials = record["trials"]
            origin = "cached"
        else:
            trials = _calibrate(cfg,root,variants,emit)
            origin = "measured"
            path.parent.mkdir(exist_ok=True,parents=True)
            decode._write(path,dict(key=key,trials=trials))
        choice = _choose(trials,list(variants))
        title = choice if choice in ("stock","selector-vram") else variants[choice][0].name
        message = f"DFlash2 AutoTune · {title} ({origin})"
        report.changes.append(message)
        emit(message)
        if choice=="stock":
            return cfg
        selected = _variant(cfg,choice,variants)
        selected["_df2_cache"] = str(path)
        selected["_df2_base_label"] = report.drafter_label
        report.drafter_label = selected["drafter_label"] = f"DFlash2 {selected['_df2_quant']} · {title}"
        return selected
    except (OSError,KeyError,ValueError,IndexError,OverflowError,TypeError,RuntimeError,AttributeError,struct.error) as exc:
        report.warnings.append(f"DFlash2 AutoTune retained prior plan ({exc})")
        emit(report.warnings[-1])
        return cfg


def failed(cfg, report):
    path = Path(cfg["_df2_cache"])
    report.drafter_label = cfg["_df2_base_label"]
    report.changes[:] = [msg for msg in report.changes if not msg.startswith("DFlash2 AutoTune · ")]
    report.warnings.append("DFlash2 candidate failed during load. Restored prior plan.")
    try:
        decode._write(path,dict(key=path.stem,disabled=True))
    except OSError:
        pass
