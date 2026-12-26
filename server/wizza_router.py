"""
WIZZA ENGINE v2.5.15 — UNIFIED MODEL AUTO-ROUTER & ZERO-CONFIG AUTO-PACKER
=======================================================================
Drop ANY `.gguf` model into `models/` (or pass any external path via
`WIZZA.cmd run <path>` / `WIZZA.cmd <path>` / `wizza_server.py --model <path>`).

The Unified Auto-Router inspects the GGUF binary header in <1 ms and automatically picks:
  1. `bin/wizza-engine.exe` (40L) / `bin/wizza-flashnext.exe` (48L) — Wizza HyperCore v2.3 Fast-Path
     for compatible Qwen4-35B-A3B and Qwen3.8-Flash-Next targets:
     - If `pack/` is missing or stale -> automatically runs pure-Wizza Auto-Pack (`tools/wizza_autopack.py`)
       in ~3-8s (zero external deps, atomic, bit-exact, auto-invalidates on GGUF swap)!
     - Auto-wires `--pack`, `--native`, `--ple-gguf`, `--expert-profile`, DFlash2 Indexed Q4,
       and reuses matching-geometry (40L/48L) DFlash2 / draft_vocab / expert-profile automatically!
  2. `bin/wizza-gguf.exe` — Universal 100+ Architecture GGUF Runtime
     for Mistral 5 Nano (`nemochonk`), Muse Glimmer 1.5, Llama 3/4, DeepSeek, Gemma 3/4, Qwen 2.5/3/3.5, etc.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from wizza_dflash_match import find_dflash2
from wizza_autotune import HardwareProfile, inspect_gguf_spec, probe_hardware

_TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools"
if _TOOLS_DIR.is_dir() and str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))
import wizza_qwen4 as q4
import wizza_flashnext as flash
from wizza_autopack import ensure_wizza_pack, pack_is_valid  # noqa: E402

_SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.I)


@dataclass
class GgufInfo:
    path: Path
    arch: str = "unknown"
    name: str = ""
    block_count: int = 0
    expert_count: int = 0
    expert_used: int = 0
    context_length: int = 32768
    shard_count: int = 1
    total_gib: float = 0.0
    is_ple_only: bool = False
    mixed_expert_gate_up: bool = False


@dataclass
class DiscoveredModel:
    key: str
    title: str
    root_dir: Path
    primary_gguf: Path
    arch: str
    backend: str  # "hypercore" | "universal"
    total_gib: float
    block_count: int = 0
    expert_count: int = 0
    context_length: int = 32768
    pack_dir: Path | None = None
    ple_path: Path | None = None
    mtp_path: Path | None = None
    dflash2_path: Path | None = None
    expert_profile: Path | None = None
    config_file: Path | None = None
    features: list[str] = field(default_factory=list)


def inspect_gguf(path: Path) -> GgufInfo:
    """Read GGUF v2/v3 metadata header via fast shared parser (handles >300K BPE merges & multi-shard)."""
    sp = inspect_gguf_spec(path)
    return GgufInfo(
        path=path,
        arch=sp.arch,
        name=sp.name,
        # HyperCore loads the trunk. The original GGUF geometry stays intact for universal runtimes.
        block_count=sp.block_count - getattr(sp, "nextn_predict_layers", 0),
        expert_count=sp.expert_count,
        expert_used=sp.expert_used,
        context_length=sp.context_length,
        shard_count=sp.shard_count,
        total_gib=round(sp.total_gib, 2),
        is_ple_only=sp.is_ple_only,
        mixed_expert_gate_up=sp.mixed_expert_gate_up,
    )


def _is_auxiliary_gguf(p: Path) -> bool:
    low = p.name.lower()
    if any(low.startswith(pref) for pref in ("mtp-", "dflash-", "mmproj-", "imatrix", "lora-")):
        return True
    if "ple-" in low or low.endswith(".ple"):
        return True
    m = _SHARD_RE.search(p.name)
    if m and int(m.group(1)) > 1:
        return True
    return False


def _has_siblings(path: Path) -> bool:
    return any(p != path and not _is_auxiliary_gguf(p) for p in path.parent.glob("*.gguf"))


def _default_pack_dir(wizza_root: Path, root_dir: Path, primary_gguf: Path) -> Path:
    """Separate quants sharing one folder. Never rebuild another quant's pack."""
    if primary_gguf.parent.resolve() == (wizza_root / "models").resolve() or _has_siblings(primary_gguf):
        return primary_gguf.parent / f".pack-{primary_gguf.stem}"
    return primary_gguf.parent / "pack"


def _model_key(root: Path, primary: Path) -> str:
    folder = primary.parent
    name = primary.stem
    if folder != root / "models" and not _has_siblings(primary):
        name = folder.name
        if folder.is_relative_to(root / "models"):
            base = root / "models" / folder.relative_to(root / "models").parts[0]
            name = base.name
            if folder != base and sum(not _is_auxiliary_gguf(p) for p in base.rglob("*.gguf")) > 1:
                name = primary.stem
    return re.sub(r"[^a-z0-9_.-]+", "-", name.lower()).strip(".-") or "custom"


def check_model_files(path: Path) -> None:
    if not path.is_file() or path.suffix.lower() != ".gguf" or _is_auxiliary_gguf(path):
        raise ValueError("Select the main GGUF or the first file in a split model.")
    match = _SHARD_RE.search(path.name)
    if match:
        total = int(match.group(2))
        for n in range(1, total + 1):
            part = path.with_name(f"{path.name[:match.start()]}-{n:05d}-of-{total:05d}.gguf")
            if not part.is_file():
                raise ValueError(f"Missing model part {n} of {total}: {part.name}")


def _find_aux_assets(folder: Path, primary_gguf: Path, arch: str, wizza_root: Path | None = None, *, qwen4: bool = False) -> dict[str, Path | None]:
    """Locate sibling pack/, PLE shard, MTP draft, DFlash2 pack, draft_vocab.bin, and expert profile."""
    pack_dir: Path | None = None
    pack_cands = [folder / "pack", primary_gguf.parent / "pack"]
    if wizza_root is not None:
        pack_cands.append(_default_pack_dir(wizza_root, folder, primary_gguf))
        # A bare path to a quant subfolder must reuse its parent pack too.
        parent_pack = primary_gguf.parent.parent / "pack"
        if (primary_gguf.is_relative_to(wizza_root / "models")
                and (parent_pack / "wizza_pack_meta.json").is_file()):
            pack_cands.append(parent_pack)
    seen_c: set[Path] = set()
    for cand in pack_cands:
        rc = cand.resolve()
        if rc in seen_c:
            continue
        seen_c.add(rc)
        ok, _ = pack_is_valid(cand, primary_gguf)
        if ok:
            pack_dir = cand
            break

    if qwen4:
        shared = q4.shared_assets(wizza_root) if wizza_root else {}
        local = primary_gguf.parent
        # Only an unambiguous sibling can be an external MTP, never a different quant.
        mtp = None
        if wizza_root and local != wizza_root / "models" and not _has_siblings(primary_gguf):
            mtp = next((p for p in (local/"mtp-wizza-iq4nl",local/"mtp",local/"mtp"/"rt")
                        if all((p/n).is_file() for n in ("dense.txt","dense.bin","experts.bin"))), None)
        return dict(pack_dir=pack_dir, ple_path=q4.locate_ple(primary_gguf), mtp_path=mtp,
                    dflash2_path=shared.get("dflash2_path"), draft_vocab=shared.get("draft_vocab"),
                    expert_profile=shared.get("expert_profile"))

    ple_path: Path | None = None
    # 1. Explicit `.ple` or `*PLE*.gguf` beside model
    ple_roots = [primary_gguf.parent] if primary_gguf.parent == folder else [primary_gguf.parent, folder]
    for proot in ple_roots:
        for pat in ("*.ple", "*PLE*.gguf", "*ple*.gguf"):
            hits = [h for h in proot.rglob(pat) if h.resolve() != primary_gguf.resolve()]
            if hits:
                ple_path = max(hits, key=lambda x: x.stat().st_size)
                break
        if ple_path is not None:
            break
    # 2. Prefer the matching second shard over an unrelated .ple file. Split shard 2 of a 2-shard qwen4exp model (e.g. SC117 Flash-Next)
    if arch == "qwen4exp":
        m = _SHARD_RE.search(primary_gguf.name)
        if m and int(m.group(1)) == 1 and int(m.group(2)) == 2:
            sh2 = primary_gguf.parent / f"{primary_gguf.name[:m.start()]}-00002-of-00002.gguf"
            if sh2.is_file():
                ple_path = sh2

    # 3. MTP (HyperCore dir `mtp*/dense.bin` OR Universal standalone `mtp-*.gguf`)
    mtp_path: Path | None = None
    draft_vocab: Path | None = None
    if arch == "qwen4exp":
        cands = [folder / "mtp-wizza-iq4nl", folder / "mtp-iq4nl", folder / "mtp", folder / "mtp" / "rt"]
        if folder.is_dir():
            cands.extend(p for p in sorted(folder.iterdir()) if p.is_dir() and "mtp" in p.name.lower())
        for cand in cands:
            if (cand / "dense.bin").is_file():
                mtp_path = cand
                break
        dv_hits = sorted(folder.rglob("draft_vocab.bin")) if folder.is_dir() else []
        if dv_hits:
            draft_vocab = dv_hits[0]
    # Never pick a loose draft recursively from a different model or quant.
    # Curated configs supply explicit -md paths independently of discovery.
    dflash2_path: Path | None = None
    if arch == "muse-glimmer":
        dflash2_path = find_dflash2(primary_gguf, wizza_root)
    elif arch != "qwen4exp" and not _has_siblings(primary_gguf):
        df = list(primary_gguf.parent.glob("dflash-*.gguf"))
        mtp = list(primary_gguf.parent.glob("mtp-*.gguf"))
        if len(df) == 1:
            dflash2_path = df[0]
        if len(mtp) == 1:
            mtp_path = mtp[0]

    # 5. Expert profile
    exp_prof: Path | None = None
    for cand in (folder / "expert-profile.bin", folder / "expert_profile.bin", primary_gguf.parent / "expert-profile.bin"):
        if cand.is_file():
            exp_prof = cand
            break

    return {
        "pack_dir": pack_dir,
        "ple_path": ple_path,
        "mtp_path": mtp_path,
        "draft_vocab": draft_vocab,
        "dflash2_path": dflash2_path,
        "expert_profile": exp_prof,
    }


def _match_curated_config(wizza_root: Path, folder: Path, primary_gguf: Path) -> Path | None:
    cfg_dir = wizza_root / "config"
    if not cfg_dir.is_dir():
        return None
    # Match the actual input, never a substring of the model directory.
    for cp in sorted(cfg_dir.glob("*.json"), key=lambda p: ("focus" not in p.stem, p.name)):
        try:
            cfg = json.loads(cp.read_text(encoding="utf-8-sig"))
            args = cfg.get("args", [])
            for flag in ("--native", "-m", "--model"):
                if flag in args:
                    source = wizza_root / args[args.index(flag) + 1]
                    if source.resolve() == primary_gguf.resolve():
                        return cp
        except (ValueError, IndexError, AttributeError, TypeError, OSError):
            continue
    return None


def describe_model(wizza_root: Path, gp: Path, root_dir: Path, info: GgufInfo) -> DiscoveredModel:
    aux = _find_aux_assets(root_dir, gp, info.arch, wizza_root=wizza_root,
                           qwen4=info.arch == "qwen4exp" and info.block_count == 40)
    is_hypercore = (info.arch == "qwen4exp") and (info.block_count in (40, 48))
    if info.mixed_expert_gate_up:
        try:
            if is_hypercore and info.block_count == 48:
                flash.select_target(wizza_root, gp, None)
            elif is_hypercore and q4.expert_runtime(wizza_root, gp)[1]:
                alt = wizza_root / "bin" / ("wizza-engine-allbits.exe" if os.name == "nt" else "wizza-engine-allbits")
                is_hypercore = alt.is_file() and not q4.expert_support(wizza_root, gp, exe=alt)
        except (OSError, ValueError, RuntimeError):
            # An incomplete shard or an unavailable binary must not hide the whole library.
            is_hypercore = False
        if not is_hypercore:
            aux["dflash2_path"] = aux["mtp_path"] = None
    backend = "hypercore" if is_hypercore else "universal"

    tot_gib = info.total_gib
    ple = aux["ple_path"]
    # GGUF size already includes an embedded PLE and all shards. Add only a separate table.
    if (ple is not None and ple.parent == gp.parent and not _SHARD_RE.search(ple.name)
            and not ple.samefile(gp)):
        tot_gib = round(tot_gib + ple.stat().st_size / (1024**3), 2)

    feats: list[str] = []
    if is_hypercore:
        feats.append("HyperCore v2.3" if aux["pack_dir"] is not None else "HyperCore v2.3 (Auto-Pack)")
        if aux["ple_path"]:
            feats.append("PLE-SSD")
        if aux["dflash2_path"]:
            feats.append("DFlash2")
        elif info.block_count == 48 and (wizza_root / flash.BUNDLE).is_file():
            feats.append("DFlash2 auto")
        elif info.block_count == 40:
            # Discovery is read-only. Actual tokenizer and kernel checks run on launch.
            from wizza_builtin import BUNDLE
            if (wizza_root / BUNDLE).is_file():
                feats.append("DFlash2 auto")
        if aux["mtp_path"]:
            feats.append("MTP")
    else:
        feats.append("Universal GGUF")
        if info.mixed_expert_gate_up:
            feats.append("Mixed gate/up")
        if info.expert_count > 0:
            feats.append(f"MoE-{info.expert_count}E")
        elif info.arch == "muse-glimmer":
            feats.append("Dense AutoPack")
        if aux["dflash2_path"]:
            feats.append("DFlash-2")
        if aux["mtp_path"]:
            feats.append("MTP")

    cur_cfg = None if info.arch == "muse-glimmer" else _match_curated_config(wizza_root, root_dir, gp)
    title = info.name or root_dir.name
    return DiscoveredModel(
        key=_model_key(wizza_root, gp),
        title=title,
        root_dir=root_dir,
        primary_gguf=gp,
        arch=info.arch,
        backend=backend,
        total_gib=tot_gib,
        block_count=info.block_count,
        expert_count=info.expert_count,
        context_length=info.context_length,
        pack_dir=aux["pack_dir"],
        ple_path=aux["ple_path"],
        mtp_path=aux["mtp_path"],
        dflash2_path=aux["dflash2_path"],
        expert_profile=aux["expert_profile"],
        config_file=cur_cfg,
        features=feats,
    )


def discover_models(wizza_root: Path) -> list[DiscoveredModel]:
    """Scan `models/` and return every installed HyperCore and Universal GGUF model."""
    models_dir = wizza_root / "models"
    if not models_dir.is_dir():
        return []

    found: list[DiscoveredModel] = []
    seen_ggufs: set[Path] = set()

    # Check each top-level folder under `models/` as well as loose `.gguf` files in `models/`
    entries = sorted(models_dir.iterdir(), key=lambda p: p.name.lower())
    for entry in entries:
        if entry.name == "_shared":
            continue
        if entry.is_file() and entry.suffix.lower() == ".gguf" and not _is_auxiliary_gguf(entry):
            ggufs = [entry]
            root_dir = models_dir
        elif entry.is_dir():
            root_dir = entry
            ggufs = [
                p for p in sorted(entry.rglob("*.gguf"))
                if not _is_auxiliary_gguf(p) and ".cache" not in p.parts
            ]
        else:
            continue

        for gp in ggufs:
            rp = gp.resolve()
            if rp in seen_ggufs:
                continue
            info = inspect_gguf(gp)
            if info.is_ple_only or info.arch in ("dflash", "dflash2"):
                continue
            seen_ggufs.add(rp)

            found.append(describe_model(wizza_root, gp, root_dir, info))

    return found


def _rel_str(p: Path, root: Path) -> str:
    try:
        return str(p.resolve().relative_to(root.resolve())).replace("\\", "/")
    except ValueError:
        return str(p.resolve())


def _muse_primary(root: Path, hw: HardwareProfile) -> Path:
    """Prefer an explicit launcher choice, then a resident Muse, then the smallest spill."""
    try:
        choice = json.loads((root / "cache/launcher/selection.json").read_bytes())
        selected = (root / choice["model"]).resolve()
    except (KeyError, OSError, ValueError, TypeError):
        selected = None
    candidates = []
    library = root / "models"
    files = sorted(library.rglob("*.gguf"))
    if selected and selected.suffix.lower() == ".gguf" and selected.is_file():
        files.insert(0, selected)
    for path in files:
        shard = _SHARD_RE.search(path.name)
        if ".cache" in path.parts or (shard and int(shard.group(1)) != 1):
            continue
        try:
            spec = inspect_gguf_spec(path)
            if spec.arch != "muse-glimmer" or spec.is_dflash_draft or spec.is_moe or spec.is_ple_only:
                continue
            check_model_files(path)
        except (OSError, TypeError, ValueError, RuntimeError):
            continue
        if path.resolve() == selected:
            return path
        candidates.append((spec.total_gib, path))
    if not candidates:
        raise FileNotFoundError("No complete Muse Glimmer GGUF found in models/.")
    free = max((g.vram_free_gib for g in hw.visible_gpus()), default=0)
    fits = [item for item in candidates if item[0] <= free]
    return min(fits or candidates, key=lambda x: (-x[0] if fits else x[0], str(x[1])))[1]


def verified_allbits(root, source, is_flash):
    return verified_worker(root, source, is_flash, allbits=True)


def verified_worker(root, source, is_flash, *, allbits):
    """Validate both sides independently, including mixed expert pairs and PLE."""
    stem = "wizza-flashnext" if is_flash else "wizza-engine"
    if allbits:
        stem += "-allbits"
    elif not is_flash:
        stem += "-direct"
    side = root / "bin" / (stem + (".exe" if os.name == "nt" else ""))
    if not side.is_file() or not os.access(side, os.X_OK) or not side.stat().st_size:
        return None
    try:
        if is_flash:
            flash.inspect_target(root, source, exe=side)
        else:
            caps = q4.pack_features(side)
            view = q4.view_capability(source)
            ple = q4.locate_ple(source, strict=True)
            if (not view or view not in caps or not ple or
                    not q4.can_map_ple(*q4._table(ple), caps, q4.pack.resolve_shards(source))
                    or q4.expert_support(root, source, exe=side)):
                return None
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired):
        return None
    return side.relative_to(root).as_posix()


def build_auto_config(
    target: str | Path,
    wizza_root: Path,
    *,
    mode: str = "focus",
    hw: HardwareProfile | None = None,
    auto_pack: bool = True,
) -> tuple[dict[str, Any], Path, str]:
    """
    Resolve ANY target (preset name, folder under `models/`, or external `.gguf` file) into:
      (config_dict, pseudo_or_real_cfg_path, route_summary_string)
    """
    t_str = str(target).strip().strip('"').strip("'")
    low = t_str.lower()

    if low in ("muse", "muse15", "glimmer", "muse-glimmer"):
        hw = hw or probe_hardware(wizza_root)
        t_str = str(_muse_primary(wizza_root, hw))
        low = t_str.lower()

    # 1. Known preset shortcuts -> curated configs in `config/`
    preset_map = {
        "focus": wizza_root / "config" / "wizza-qwen4-focus.json",
        "turbo": wizza_root / "config" / "wizza-qwen4-turbo.json",
        "hyper": wizza_root / "config" / "wizza-qwen4-hyper.json",
        "lossless": wizza_root / "config" / "wizza-qwen4-lossless.json",
        "qwen4": wizza_root / "config" / "wizza-qwen4-focus.json",
        "flashnext": wizza_root / "config" / "wizza-qwen38-flashnext.json",
        "flash-next": wizza_root / "config" / "wizza-qwen38-flashnext.json",
        "qwen38": wizza_root / "config" / "wizza-qwen38-flashnext.json",
        "mistral5": wizza_root / "config" / "wizza-mistral5-nano.json",
        "mistral": wizza_root / "config" / "wizza-mistral5-nano.json",
        "nemo": wizza_root / "config" / "wizza-mistral5-nano.json",
    }
    if low in preset_map and preset_map[low].is_file():
        cp = preset_map[low]
        cfg = json.loads(cp.read_text(encoding="utf-8-sig"))
        if cp.name == "wizza-qwen38-flashnext.json":
            native = wizza_root / cfg["args"][cfg["args"].index("--native") + 1]
            if not native.is_file():
                matches = [m for m in discover_models(wizza_root)
                           if m.arch == "qwen4exp" and m.block_count == 48]
                if len(matches) != 1:
                    raise ValueError("Select a Flash Next GGUF in WIZZA.cmd or use run <path>.")
                native = matches[0].primary_gguf
            return build_auto_config(native, wizza_root, mode=mode, hw=hw, auto_pack=auto_pack)
        if not auto_pack and cfg.get("engine_kind") == "llamacpp":
            cfg["dense_autopack"] = False
        backend = "Universal GGUF (wizza-gguf.exe)" if cfg.get("engine_kind") == "llamacpp" else "HyperCore CUDA (wizza-engine.exe)"
        return cfg, cp, f"Curated preset '{cp.stem}' -> {backend}"

    # 2. Direct `.json` config file
    p_cand = Path(t_str)
    if not p_cand.is_absolute():
        if (wizza_root / p_cand).exists():
            p_cand = (wizza_root / p_cand).resolve()
        elif (wizza_root / "models" / p_cand).exists():
            p_cand = (wizza_root / "models" / p_cand).resolve()

    if p_cand.is_file() and p_cand.suffix.lower() == ".json":
        cfg = json.loads(p_cand.read_text(encoding="utf-8-sig"))
        if p_cand.resolve() == preset_map["flashnext"].resolve():
            return build_auto_config("flashnext", wizza_root, mode=mode, hw=hw, auto_pack=auto_pack)
        if cfg.get("model_selector") == "muse-glimmer":
            return build_auto_config("muse", wizza_root, mode=mode, hw=hw, auto_pack=auto_pack)
        if not auto_pack and cfg.get("engine_kind") == "llamacpp":
            cfg["dense_autopack"] = False
        backend = "Universal GGUF (wizza-gguf.exe)" if cfg.get("engine_kind") == "llamacpp" else "HyperCore CUDA (wizza-engine.exe)"
        return cfg, p_cand, f"Config '{p_cand.name}' -> {backend}"

    # 3. Match against auto-discovered models by folder key / partial name
    discovered = discover_models(wizza_root) if not p_cand.exists() else []
    chosen: DiscoveredModel | None = None
    if not p_cand.exists():
        for dm in discovered:
            if low == dm.key or low in dm.key or low in dm.title.lower():
                chosen = dm
                break
        if chosen is None:
            raise FileNotFoundError(f"Model or config not found: {target}")
    else:
        # User passed a real directory or `.gguf` path (inside or outside `models/`)
        if p_cand.is_dir():
            ggufs = [g for g in sorted(p_cand.rglob("*.gguf")) if not _is_auxiliary_gguf(g) and ".cache" not in g.parts]
            if not ggufs:
                raise FileNotFoundError(f"No primary .gguf found inside directory: {p_cand}")
            gp = next((p for p in ggufs if not inspect_gguf_spec(p).is_dflash_draft), None)
            if gp is None:
                raise FileNotFoundError("No target GGUF in " + str(p_cand))
            root_dir = p_cand
        else:
            gp = p_cand
            root_dir = p_cand.parent
        info = inspect_gguf(gp)
        if info.arch in ("dflash", "dflash2"):
            raise ValueError("Select the target GGUF. Wizza will find its draft.")
        chosen = describe_model(wizza_root, gp, root_dir, info)

    check_model_files(chosen.primary_gguf)
    # Preserve exact curated dense pairs even when passed a bare GGUF.
    flash_template = preset_map["flashnext"]
    if chosen.config_file != flash_template and chosen.config_file is not None and chosen.config_file.is_file() and (not p_cand.is_file() or (chosen.backend == "universal" and not chosen.expert_count)):
        if chosen.config_file.name == "wizza-qwen4-focus.json" and mode in ("focus", "turbo", "hyper", "lossless"):
            requested = chosen.config_file.with_name(f"wizza-qwen4-{mode}.json")
            if requested.is_file():
                chosen.config_file = requested
        cfg = json.loads(chosen.config_file.read_text(encoding="utf-8-sig"))
        if not auto_pack and cfg.get("engine_kind") == "llamacpp":
            cfg["dense_autopack"] = False
        backend = "Universal GGUF (wizza-gguf.exe)" if cfg.get("engine_kind") == "llamacpp" else "HyperCore CUDA (wizza-engine.exe)"
        return cfg, chosen.config_file, f"Auto-matched '{chosen.config_file.name}' -> {backend}"

    if hw is None:
        hw = probe_hardware(wizza_root)

    # 4A. Auto-generate Wizza HyperCore v2.3 config (`bin/wizza-engine` 40L | `bin/wizza-flashnext` 48L)
    # Zero-config Auto-Pack: if ANY `qwen4exp` GGUF lacks a valid `pack/`, build it automatically in ~3-8s!
    pack_note = ""
    direct_views = False
    if chosen.backend == "hypercore" and chosen.block_count == 40:
        try:
            qwen_exe, features, direct_views = q4.direct_runtime(wizza_root, chosen.primary_gguf, hw)
        except q4.Unsupported as exc:
            print(f"[wizza] {exc}. Using Universal GGUF with original weights.", flush=True)
            chosen.backend = "universal"
    if chosen.backend == "hypercore" and chosen.block_count == 48:
        try:
            layout = {}
            exe, chosen.ple_path = flash.select_target(wizza_root, chosen.primary_gguf, hw, layout)
            flash_cfg = json.loads(flash_template.read_text(encoding="utf-8-sig"))
            flash_cfg["exe"] = exe.relative_to(wizza_root).as_posix()
            flash_cfg["_flash_layout"] = layout
            if chosen.config_file == flash_template:
                args = flash_cfg["args"]
                existing = wizza_root / args[args.index("--pack") + 1]
                if pack_is_valid(existing, chosen.primary_gguf)[0]:
                    chosen.pack_dir = existing
        except q4.Unsupported as exc:
            print(f"[wizza] {exc}. Using Universal GGUF with original weights.", flush=True)
            chosen.backend = "universal"
    if chosen.backend == "hypercore" and chosen.arch == "qwen4exp" and chosen.block_count in (40, 48):
        # Preserve a valid view pack even when the selected runtime is older.
        manifest_info = q4._meta(chosen.pack_dir / "wizza_pack_meta.json") if chosen.pack_dir else {}
        view_pack = bool(manifest_info.get("projection_views"))
        upgrade_views = auto_pack and direct_views and view_pack and "projection_index" not in manifest_info
        if view_pack and not direct_views:
            print("[wizza] Direct projection support missing. Preserving pack, using Universal GGUF.", flush=True)
            chosen.backend = "universal"
        elif chosen.pack_dir is None or upgrade_views or not pack_is_valid(chosen.pack_dir, chosen.primary_gguf)[0]:
            target_pack = chosen.pack_dir or _default_pack_dir(wizza_root, chosen.root_dir, chosen.primary_gguf)
            if auto_pack:
                try:
                    options = {"direct_views": direct_views, "allow_projection_copy": False}
                    res = ensure_wizza_pack(chosen.primary_gguf, target_pack, log=lambda m: print(m, flush=True), **options)
                    chosen.pack_dir = res.pack_dir
                    if res.rebuilt:
                        pack_note = f" [Auto-Packed in {res.elapsed_s:.1f}s]"
                except (NotImplementedError, ValueError) as exc:
                    if not any(x in str(exc).lower() for x in ("unsupported", "not implemented", "unknown ggml", "not built in yet")):
                        raise
                    print(f"[wizza] Universal GGUF fallback: {exc}", flush=True)
                    chosen.backend = "universal"
            else:
                chosen.backend = "universal"

    if chosen.backend == "hypercore" and chosen.block_count == 48 and chosen.pack_dir:
        try:
            flash.bind(wizza_root, flash_cfg, chosen.primary_gguf, chosen.pack_dir,
                       chosen.ple_path, restore=auto_pack)
            if chosen.config_file != flash_template:
                flash_cfg.update(model_name="wizza/" + chosen.key,
                                 aliases=[chosen.key, chosen.title, "gpt-4o", "claude-3-7-sonnet-latest"],
                                 log=f"logs/wizza-{chosen.key}.log",
                                 engine_brand="WIZZA ENGINE v2.5.15 — QWEN3.8 FLASH NEXT")
            flash_cfg["_auto_ada"] = True
            return flash_cfg, flash_template, "Flash Next DFlash2 Q4 (verified)" + pack_note
        except q4.Unsupported as exc:
            print(f"[wizza] {exc}. Using Universal GGUF with original weights.", flush=True)
            chosen.backend = "universal"
    if chosen.backend == "hypercore" and chosen.block_count == 40 and chosen.pack_dir:
        try:
            chosen.ple_path = q4.prepare_ple(chosen.primary_gguf, chosen.pack_dir, features=features, allow_copy=False)
        except q4.Unsupported as exc:
            print(f"[wizza] {exc}. Using Universal GGUF with original weights.", flush=True)
            chosen.backend = "universal"
    if chosen.backend == "hypercore" and chosen.block_count == 40 and chosen.pack_dir is not None:
        exe_rel = qwen_exe.relative_to(wizza_root).as_posix()
        ple_io_mode = "direct" if (chosen.total_gib > hw.ram_total_gib * 0.85) else "mmap"
        draft_tap = "block-input"

        shared = q4.shared_assets(wizza_root, bootstrap=True)
        exp_prof = chosen.expert_profile or shared["expert_profile"]
        df2_path = shared["dflash2_path"]
        dv_path = shared["draft_vocab"]
        tokenizer = chosen.pack_dir / "tokenizer" / "tokenizer.json"
        token_info = json.loads(tokenizer.read_bytes())
        if (token_info.get("vocab_size") != 248320 or token_info.get("pre") != "qwen4"
                or (df2_path and not q4.compatible_vocab(tokenizer.parent))):
            df2_path = dv_path = None
        if not dv_path:
            df2_path = None
        if chosen.mtp_path is None and (not df2_path or mode in ("hyper","turbo")):
            chosen.mtp_path = q4.prepare_mtp(chosen.primary_gguf, chosen.pack_dir)

        args: list[str] = [
            "--pack", _rel_str(chosen.pack_dir, wizza_root),
            "--native", _rel_str(chosen.primary_gguf, wizza_root),
        ]
        projections = chosen.primary_gguf
        manifest = chosen.pack_dir / "wizza_pack_meta.json"
        if not direct_views and manifest.is_file() and json.loads(manifest.read_text(encoding="utf-8")).get("projection_bytes"):
            projections = chosen.pack_dir / "native_projections.bin"
        args.extend(["--native-dense-gguf", _rel_str(projections, wizza_root)])
        if chosen.ple_path is not None:
            args.extend(["--ple-gguf", _rel_str(chosen.ple_path, wizza_root), "--ple-io", ple_io_mode])
        if exp_prof is not None:
            args.extend(["--expert-profile", _rel_str(exp_prof, wizza_root)])
        args.extend(["--expert-cache", "auto"])

        has_df2 = df2_path is not None
        has_mtp = chosen.mtp_path is not None
        env: dict[str, str] = {
            "WIZZA_SM89_PERF": "1",
            "WIZZA_QFUSE": "0",
            "WIZZA_ROUTE_WIN": "1",
            "WIZZA_DF2_INDEXED_HEAD": "1",
            "WIZZA_DF2_CB_PRUNED_VRAM": "1",
            "WIZZA_DF2_CTX_ROWS": "1024",
            "WIZZA_PREFILL_WARM_CACHE": "1",
            "WIZZA_KV_EARLY_PF": "1",
            "WIZZA_DF2_EARLY_LAUNCH": "1",
            "WIZZA_DF2_GEMM_TC": "1",
            "WIZZA_ADAPT_NOWAIT": "0",
            "WIZZA_VERIFY_ASYNC_LAUNCH": "1",
            "WIZZA_L2_PF": "1",
            "WIZZA_SPEC_PROB": "1",
            "WIZZA_SPEC_PROB_GATE": "top",
            "WIZZA_SELECT_TWO_PASS": "1",
            "WIZZA_PF_HC_REGION": "1",
            "WIZZA_PREFILL_LEND_PCT": "95",
        }
        env["WIZZA_DF2_HEAD_Q4"] = "1"
        if mode == "focus":
            env["WIZZA_ROUTE_PRIOR"] = "0"
            env["WIZZA_TOPP_ENERGY"] = "0"
            env["WIZZA_TOPP_COALESCE"] = "0"
            env["WIZZA_DRAFT_AUTO_LANG"] = "0"
            env["WIZZA_DRAFT_KEEP"] = "0"
            env["WIZZA_GDN_TC"] = "1"
            env["WIZZA_GDN_TC_NP"] = "2"
            env["WIZZA_VERIFY_DEVICE_HITS"] = "1"
            args.extend(["--pcie-frac", "0"])
        elif mode != "lossless":
            env["WIZZA_ROUTE_PRIOR"] = "1.5" if mode == "turbo" else "1.0"
            env["WIZZA_ROUTE_PRIOR_MIN_RANK"] = "4"
            env["WIZZA_TOPP_ENERGY"] = "0.88" if mode == "turbo" else "0.90"
            env["WIZZA_TOPP_MIN_K"] = "4"
            env["WIZZA_TOPP_COALESCE"] = "1"
            env["WIZZA_ROUTE_TAIL_SKIP"] = "0"
            env["WIZZA_GDN_TC"] = "1"
            env["WIZZA_GDN_TC_NP"] = "1" if mode == "turbo" else "2"
            env["WIZZA_VERIFY_DEVICE_HITS"] = "1"
            args.extend(["--pcie-frac", "0"])

        if has_df2:
            if has_mtp and mode not in ("focus", "lossless"):
                args.extend(["--mtp", _rel_str(chosen.mtp_path, wizza_root), "--mtp-q4", "all"])
                args.extend([
                    "--draft", "auto",
                    "--draft-model", _rel_str(df2_path, wizza_root),
                    "--draft-tap", draft_tap,
                    "--draft-fallback", "mtp",
                    "--spec", "8", "--draft-cap", "8", "--draft-conf", "0.20",
                ])
                if dv_path is not None and dv_path.is_file():
                    args.extend(["--mtp-draft-vocab", _rel_str(dv_path, wizza_root)])
                env["WIZZA_DRAFT_AUTO_LANG"] = "1"
            else:
                args.extend([
                    "--draft", "dflash2",
                    "--draft-model", _rel_str(df2_path, wizza_root),
                    "--draft-tap", draft_tap,
                    "--draft-fallback", "none",
                    "--spec", "8", "--draft-cap", "8", "--draft-conf", "0.32",
                ])
                if dv_path is not None and dv_path.is_file():
                    args.extend(["--mtp-draft-vocab", _rel_str(dv_path, wizza_root)])
        elif has_mtp:
            args.extend(["--mtp", _rel_str(chosen.mtp_path, wizza_root), "--spec", "4", "--spec-min-p", "0.5"])
            if dv_path:
                args.extend(["--mtp-draft-vocab", _rel_str(dv_path, wizza_root)])
        else:
            args.extend(["--spec", "1"])

        args.extend([
            "--lookup-chain", "4",
            "--lookup-max-t", "16",
            "--lookup-sizes", "12,16",
            "--prefill", "auto:24576",
            "--kv", "int8",
        ])
        args.append("--kv-grow")
        args.extend([
            "--max-context", "262144",
            "--vram-reserve-mib", ("768" if mode in ("focus", "lossless") else ("896" if mode == "turbo" else "960")),
            "--conversation-cache-mib", "6144",
            "--conversation-cache-min-free-mib", "8192",
        ])
        if mode == "focus" and has_df2:
            # The same exact routing and native DFlash2 settings as the curated IQ4_XS.
            # Hardware-specific overrides are selected by auto_tune_config at launch.
            template = preset_map["focus"]
            if template.is_file():
                base_env = json.loads(template.read_text(encoding="utf-8-sig")).get("env", {})
                env = {**base_env, **env}
            env.update(WIZZA_ROUTE_TAIL_SKIP="0", WIZZA_ROUTE_PRIOR="0",
                       WIZZA_TOPP_ENERGY="0", WIZZA_TOPP_COALESCE="0")
        tok_dir = chosen.pack_dir / "tokenizer"
        cfg = {
            "engine_brand": f"WIZZA ENGINE v2.5.15 — HYPERCORE ({chosen.title})" + (" DFLASH2" if has_df2 else ""),
            "exe": exe_rel,
            "auto_tune": True,
            "lib_dirs": ["bin"],
            "cwd": ".",
            "model_name": f"wizza/{chosen.key}",
            "aliases": [chosen.key, chosen.title, "gpt-4o", "claude-3-7-sonnet-latest"],
            "host": "127.0.0.1",
            "port": 8090,
            "gpu": 0,
            "backend": "cuda",
            "arch": "qwen4exp_q4_lite",
            "drafting": "dflash2" if has_df2 else ("mtp" if has_mtp else "none"),
            "max_context": 262144,
            "engine_ready_s": 300,
            "tokenizer": _rel_str(tok_dir if tok_dir.is_dir() else chosen.pack_dir, wizza_root),
            "log": f"logs/wizza-{chosen.key}.log",
            "reasoning_effort": "none",
            "thinking": "off",
            "effort": "off",
            "reasoning_loop_recovery": "recover",
            "cors_origins": ["*"],
            "api_monitor": True,
            "env": env,
            "args": args,
        }
        pseudo = wizza_root / "config" / f"wizza-auto-{chosen.key}.json"
        cfg["_auto_ada"] = True
        return cfg, pseudo, f"Auto-Routed '{chosen.title}' (arch={chosen.arch}, {chosen.block_count}L) -> HyperCore v2.3 ({Path(exe_rel).name}){pack_note}"

    # 4B. Auto-generate Universal GGUF config (`bin/wizza-gguf.exe`) for ANY other architecture
    # Base flags stay hardware-neutral; `auto_tune_config()` (Real VRAM Budget Solver) then computes exact
    # Full-GPU / Multi-GPU / MoE-Cache-Spill / Dense-Surgical-Repack-Spill / Dense-AutoFit allocation!
    phys_t = max(4, hw.logical_cores // 2) if hw.logical_cores >= 8 else max(2, hw.logical_cores)
    ctx = min(32768, chosen.context_length or 32768)
    muse_context = None
    default_kv = "q8_0"
    if chosen.arch == "muse-glimmer":
        # Match the named shortcut even when the menu caches an untuned recipe.
        default_kv = "f16"
        preset = wizza_root / "config" / "wizza-muse-glimmer-30b.json"
        if preset.is_file():
            muse_context = json.loads(preset.read_text(encoding="utf-8-sig")).get("muse_context")
            if muse_context is not None:
                ctx = int(muse_context)

    u_args: list[str] = [
        "-m", _rel_str(chosen.primary_gguf, wizza_root),
        "-fit", "on",
        "-ngl", "auto",
        "-c", str(ctx),
        "-np", "1",
        "-b", "2048",
        "-ub", "512",
        "-fa", "on",
        "-ctk", default_kv,
        "-ctv", default_kv,
        "-t", str(phys_t),
        "-tb", str(phys_t),
        "--poll", "0",
        "--prio", "0",
    ]

    drafter_lbl = "Universal GGUF · CUDA FlashAttn"
    # Auto-wire DFlash-2 `.gguf` assistant (block-diffusion speculative decoding) if present in the folder
    if chosen.arch == "muse-glimmer":
        override = os.getenv("WIZZA_MUSE_DRAFT", "").strip()
        if override:
            from wizza_dflash_match import compatible
            explicit = (wizza_root / override).resolve()
            if (not explicit.is_file() or explicit.suffix.lower() != ".gguf"
                    or not compatible(inspect_gguf_spec(chosen.primary_gguf), inspect_gguf_spec(explicit))):
                raise ValueError("WIZZA_MUSE_DRAFT requires a compatible local Muse DFlash2 GGUF")
            chosen.dflash2_path = explicit
        elif (chosen.dflash2_path is None or
              0 < inspect_gguf_spec(chosen.dflash2_path).context_length < ctx):
            free = max((g.vram_free_gib for g in hw.visible_gpus()), default=0)
            chosen.dflash2_path = find_dflash2(chosen.primary_gguf, wizza_root, available_gib=free, context=ctx)
        if chosen.dflash2_path:
            draft = inspect_gguf_spec(chosen.dflash2_path)
            u_args.extend(["-md", _rel_str(chosen.dflash2_path, wizza_root), "-ngld", "99",
                           "--spec-type", "draft-dflash2", "--spec-draft-sampling", "probabilistic",
                           "--spec-draft-n-max", str(draft.draft_block_size - 1),
                           "--spec-draft-n-ubatch", str(draft.draft_block_size)])
            drafter_lbl = "Muse Glimmer · DFlash-2"
    elif chosen.dflash2_path is not None and chosen.dflash2_path.is_file() and chosen.dflash2_path.suffix.lower() == ".gguf":
        u_args.extend([
            "-md", _rel_str(chosen.dflash2_path, wizza_root),
            "-ngld", "99",
            "--spec-type", "draft-dflash2,ngram-mod",
            "--spec-draft-n-max", "5",
            "--spec-draft-n-ubatch", "16",
            "-ctkd", "bf16",
            "-ctvd", "bf16",
            "--spec-ngram-mod-n-match", "6",
            "--spec-ngram-mod-n-min", "4",
            "--spec-ngram-mod-n-max", "12",
        ])
        drafter_lbl = "DFlash-2 + N-Gram + CUDA FlashAttn"
    elif chosen.mtp_path is not None and chosen.mtp_path.is_file() and chosen.mtp_path.suffix.lower() == ".gguf":
        u_args.extend([
            "-md", _rel_str(chosen.mtp_path, wizza_root),
            "--spec-type", "draft-mtp,ngram-mod",
            "--spec-draft-cpu-moe",
            "-otd", r"token_embd\.weight=CPU",
            "--spec-draft-n-max", "1",
            "--spec-draft-n-ubatch", "4",
            "--spec-ngram-mod-n-match", "6",
            "--spec-ngram-mod-n-min", "4",
            "--spec-ngram-mod-n-max", "12",
            "-ctkd", "q8_0", "-ctvd", "q8_0",
        ])
        drafter_lbl = "MTP + N-Gram + CUDA FlashAttn"
    elif chosen.expert_count > 0:
        u_args.extend([
            "--spec-type", "ngram-mod",
            "--spec-ngram-mod-n-match", "6",
            "--spec-ngram-mod-n-min", "4",
            "--spec-ngram-mod-n-max", "12",
        ])
        drafter_lbl = "MoE CUDA FlashAttn + N-Gram"

    u_args.append("--jinja")
    nemo_tmpl = wizza_root / "config" / "mistralai-NemoChonk.jinja"
    if chosen.arch == "nemochonk" and nemo_tmpl.is_file():
        u_args.extend(["--chat-template-file", _rel_str(nemo_tmpl, wizza_root), "--reasoning-format", "deepseek"])
    elif chosen.arch != "muse-glimmer":
        u_args.extend(["--reasoning-format", "auto"])
    u_args.append("--no-ui")

    cfg = {
        "engine_brand": f"WIZZA ENGINE v2.5.15 — UNIVERSAL ({chosen.title})",
        "engine_kind": "llamacpp",
        "family": chosen.arch,
        "drafter_label": drafter_lbl,
        "exe": "bin/wizza-gguf.exe" if os.name == "nt" else "bin/wizza-gguf",
        "auto_tune": True,
        "lib_dirs": ["bin"],
        "cwd": ".",
        "model_name": f"wizza/{chosen.key}",
        "aliases": [chosen.key, chosen.title, "gpt-4o", "claude-3-7-sonnet-latest"],
        "host": "127.0.0.1",
        "port": 8090,
        "gpu": 0,
        "backend": "cuda",
        "arch": chosen.arch,
        "max_context": ctx,
        "engine_ready_s": 300,
        "log": f"logs/wizza-{chosen.key}.log",
        "cors_origins": ["*"],
        "api_monitor": True,
        "env": {},
        "args": u_args,
        "dense_autopack": bool(auto_pack and chosen.arch == "muse-glimmer"),
    }
    if chosen.arch == "muse-glimmer":
        if chosen.dflash2_path and not override:
            cfg["muse_auto_draft"] = _rel_str(chosen.dflash2_path, wizza_root)
        if muse_context is not None:
            cfg["muse_context"] = muse_context
        cfg.update(direct_answer_prefill=True, engine_brand=f"WIZZA ENGINE — {chosen.title}")
        cfg["aliases"].extend(["muse", "muse-glimmer", "glimmer", chosen.primary_gguf.stem,
                               f"meta-models/{chosen.title}"])
        if "uncensored" in chosen.primary_gguf.stem.casefold():
            cfg["aliases"].extend([f"wizza/{chosen.key}-uncensored",
                                   f"AtomicChat/{chosen.title}-Uncensored-GGUF"])
    pseudo = wizza_root / "config" / f"wizza-auto-{chosen.key}.json"
    return cfg, pseudo, f"Auto-Routed '{chosen.title}' (arch={chosen.arch}, {chosen.total_gib:.1f} GiB) -> Universal GGUF (wizza-gguf.exe)"
