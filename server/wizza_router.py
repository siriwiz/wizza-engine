"""
WIZZA ENGINE v2.5.22 | UNIFIED MODEL AUTO-ROUTER & ZERO-CONFIG AUTO-PACKER
=======================================================================
Drop ANY `.gguf` model into `models/` (or pass any external path via
`WIZZA.cmd run <path>` / `WIZZA.cmd <path>` / `wizza_server.py --model <path>`).

Native v2 uses the Qwen4 library for Qwen4 and Flash Next, the Muse
library for Muse Glimmer, and the Nano library for NemoChonk. Model
selection and launch validation must agree before AutoTune runs.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
import wizza_library as _library
from typing import Any

from wizza_dflash_match import find_dflash2
from wizza_autotune import HardwareProfile, inspect_gguf_spec, probe_hardware, MUSE_NATIVE_REL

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
    backend: str  # "hypercore" | "muse_native" | "universal"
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
    external = _library.library(wizza_root)
    if external != wizza_root / "models" and primary_gguf.resolve().is_relative_to(external):
        # Reuse valid sibling packs. New packs belong to the lab cache.
        return wizza_root / "cache" / "packs" / primary_gguf.stem
    if primary_gguf.parent.resolve() == (_library.library(wizza_root)).resolve() or _has_siblings(primary_gguf):
        return primary_gguf.parent / f".pack-{primary_gguf.stem}"
    return primary_gguf.parent / "pack"


def _model_key(root: Path, primary: Path) -> str:
    folder = primary.parent
    name = primary.stem
    if folder != _library.library(root) and not _has_siblings(primary):
        name = folder.name
        if folder.is_relative_to(_library.library(root)):
            base = _library.library(root) / folder.relative_to(_library.library(root)).parts[0]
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
        if (primary_gguf.is_relative_to(_library.library(wizza_root))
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
        shared = q4.shared_assets(_library.library(wizza_root).parent) if wizza_root else {}
        local = primary_gguf.parent
        # Only an unambiguous sibling can be an external MTP, never a different quant.
        mtp = None
        if wizza_root and local != _library.library(wizza_root) and not _has_siblings(primary_gguf):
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
        # Nemo needs post-block taps from its dedicated worker. Loose drafts
        # are validated in the opt-in profile, never on the generic backend.
        if len(df) == 1 and arch != "nemochonk":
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
    if info.arch == "muse-glimmer" and not info.expert_count:
        backend = "muse_native"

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
        feats.append("Muse Native v2" if backend == "muse_native" else "Universal GGUF")
        if info.mixed_expert_gate_up:
            feats.append("Mixed gate/up")
        if info.expert_count > 0:
            feats.append(f"MoE-{info.expert_count}E")
        elif info.arch == "muse-glimmer":
            feats.append("Dense AutoPack")
            from wizza_muse_builtin import BUNDLE
            if not aux["dflash2_path"] and (wizza_root / BUNDLE).is_file():
                feats.append("DFlash2 auto")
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
    models_dir = _library.library(wizza_root)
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
    library = _library.library(root)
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


def choose_remote_worker(cfg, root):
    """Prefer a compatible patched worker before calibration of an auto-placed cache."""
    args = cfg.get("args", [])
    if not cfg.get("_auto_remote") or "--remote-expert-opt" not in args or "--native" not in args:
        return cfg
    exe = Path(cfg["exe"])
    if exe.stem not in ("wizza-engine", "wizza-engine-direct", "wizza-engine-mixed", "wizza-flashnext"):
        return cfg
    if (root / exe).resolve().parent != (root / "bin").resolve():
        return cfg
    pos = args.index("--native") + 1
    if pos >= len(args) or "remote-topk-v1" in q4.pack_features(root / exe):
        return cfg
    candidate = verified_allbits(root, root / args[pos], exe.stem == "wizza-flashnext")
    if candidate and "remote-topk-v1" in q4.pack_features(root / candidate):
        return dict(cfg, exe=candidate)
    return cfg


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
    if sys.platform.startswith("linux"):
        # The portable worker is Allbits. Keep its original path for launchers,
        # mixed-quant models and existing single-worker installations.
        family = "wizza-flashnext" if is_flash else "wizza-engine"
        combined = root / "bin" / family
        direct = root / "bin" / (family + "-direct")
        if direct.is_file() and "direct-gu-v1" in q4.pack_features(direct):
            if "split-gu-v2" not in q4.pack_features(combined):
                return None
            side = combined if allbits else direct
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


def refresh_qwen4_recipe(cfg, config_path, root):
    """Recheck saved launcher recipes on upgrade, leaving custom configs alone."""
    path = Path(config_path).resolve()
    cached = path.parent == (root / "cache/launcher").resolve()
    preset = (path.parent == (root / "config").resolve() and
              path.stem in {"wizza-qwen4-" + m for m in ("focus", "turbo", "hyper", "lossless")})
    if not (cached or preset) or cfg.get("arch") != "qwen4exp_q4_lite":
        return cfg
    args = list(cfg.get("args", ()))
    if "--native" not in args or "--pack" not in args or cfg.get("drafting") == "none" and not cached:
        return cfg
    from wizza_autotune import _get_arg, _set_arg
    if "--draft-model" in args:
        # Explicit external drafts must retain their own vocabulary and tap plan.
        expected = _library.library(root) / "_shared" / q4.FAMILY / q4.SHARED["dflash2_path"]
        if (root / _get_arg(args, "--draft-model")).resolve() != expected.resolve():
            return cfg
    elif not cached or not cfg.get("_auto_ada"):
        return cfg
    tokenizer = root / _get_arg(args, "--pack") / "tokenizer"
    if not tokenizer.is_dir():
        return cfg  # The legacy curated pack may still need first-use conversion.
    assets, restore_error = q4.startup_assets(root, _library.library(root))
    draft, vocab, why = q4.resolve_draft(root, tokenizer, assets)
    why = restore_error or why
    cfg = dict(cfg, args=args, env=dict(cfg.get("env", {})), draft_reason=why)
    if draft and "--draft-model" not in args:
        # Rehydrate only launcher's own MTP fallback. Do not persist CLI overrides.
        for key in ("--mtp", "--mtp-q4", "--spec-min-p"):
            _set_arg(args, key, None)
        for key, value in (("--draft", "dflash2"), ("--draft-model", _rel_str(draft, root)),
                           ("--mtp-draft-vocab", _rel_str(vocab, root)), ("--draft-tap", "block-input"),
                           ("--draft-fallback", "none"), ("--spec", "8"), ("--draft-cap", "8"),
                           ("--draft-conf", "0.32")):
            _set_arg(args, key, value)
        cfg["env"]["WIZZA_DRAFT_AUTO_LANG"] = "0"
        cfg["drafting"] = "dflash2"
    elif not draft and "--draft-model" in args:
        for key in ("--draft", "--draft-model", "--draft-tap", "--draft-fallback",
                    "--draft-conf", "--draft-cap", "--draft-mtp-spec", "--draft-mtp-min-p",
                    "--mtp-draft-vocab", "--spec-min-p"):
            _set_arg(args, key, None)
        cfg["env"]["WIZZA_DRAFT_AUTO_LANG"] = "0"
        cfg["drafting"] = "mtp" if "--mtp" in args else "none"
        _set_arg(args, "--spec", "4" if "--mtp" in args else "2")
    return cfg


NEMO_NAMES = ("mistral5", "mistral", "nemo", "nemochonk")
NEMO_BACKENDS = ("native", "cuda", "hypercore", "legacy", "compat-auto", "auto")


def nemo_cli(root: Path, args: list[str]) -> tuple[list[str], dict[str, str]]:
    """Translate old worker command lines to native Nano options."""
    flags = list(args)
    env = {"WIZZA_NEMO_ENGINE": "native"}
    if flags and flags[0].lower() in NEMO_BACKENDS:
        flags.pop(0)
    if flags and flags[0].lower() in ("df2", "dflash2"):
        env["WIZZA_NEMO_DFLASH2"] = "1"
        flags.pop(0)
    if flags and flags[0].lower() == "hybrid":
        env["WIZZA_NEMO_DFLASH2"] = "1"
        flags.pop(0)
    if flags and flags[0].lower() == "pack":
        env.update(WIZZA_NEMO_DFLASH2="1", WIZZA_NEMO_DRAFT="pack")
        flags.pop(0)
    for option, key in (("--target", "WIZZA_NEMO_TARGET"), ("--draft", "WIZZA_NEMO_DRAFT")):
        if option not in flags:
            continue
        i = flags.index(option)
        if key in env or flags.count(option) != 1 or len(flags) <= i+1 or flags[i+1].startswith("--"):
            raise ValueError(f"Specify one GGUF path for {option}")
        path = (root / flags[i+1]).resolve()
        if path.suffix.lower() != ".gguf" or not path.is_file():
            raise ValueError(f"Missing {option} GGUF at {path}")
        env[key] = str(path)
        del flags[i:i+2]
    if "WIZZA_NEMO_DRAFT" in env:
        env["WIZZA_NEMO_DFLASH2"] = "1"
    return flags, env


def nemo_primary(root: Path, override: str | None = None) -> Path:
    def valid(path):
        if path.suffix.lower() != ".gguf" or not path.is_file():
            return False
        spec = inspect_gguf_spec(path)
        return spec.arch == "nemochonk" and not spec.is_dflash_draft

    override = override or os.getenv("WIZZA_NEMO_TARGET")
    if override:
        path = (root / override).resolve()
        if not valid(path):
            raise ValueError(f"Expected a NemoChonk Nano target GGUF at {path}")
        return path
    try:
        selection = json.loads((root / "cache/launcher/selection.json").read_text(encoding="utf-8-sig"))
        saved = (root / selection["model"]).resolve()
        if valid(saved):
            return saved
    except (OSError, ValueError, KeyError, TypeError):
        pass
    candidates = [m.primary_gguf for m in discover_models(root)
                  if m.arch == "nemochonk" and valid(m.primary_gguf)]
    if len(candidates) == 1:
        return candidates[0].resolve()
    if not candidates:
        raise ValueError("No NemoChonk Nano GGUF installed. Use --target GGUF.")
    raise ValueError("Multiple NemoChonk models found. Choose one with --target GGUF.")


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

    if low in {"focus", "turbo", "hyper", "lossless"}:
        low = "qwen4"  # Compatibility with launch shortcuts saved before Native v2.

    # 1. Known preset shortcuts -> curated configs in `config/`
    preset_map = {
        "qwen4": wizza_root / "config" / "wizza-qwen4-focus.json",
        "flashnext": wizza_root / "config" / "wizza-qwen38-flashnext.json",
        "flash-next": wizza_root / "config" / "wizza-qwen38-flashnext.json",
        "qwen38": wizza_root / "config" / "wizza-qwen38-flashnext.json",
    }
    named_nemo = low in NEMO_NAMES
    if named_nemo:
        t_str = str(nemo_primary(wizza_root))
        low = t_str.lower()
    if low in preset_map and preset_map[low].is_file():
        cp = preset_map[low]
        cfg = json.loads(cp.read_text(encoding="utf-8-sig"))
        # Upgrade curated Qwen4 / FlashNext presets directly to 100% Wizza Native CUDA (`qwen4.{dll,so}`)
        q4_dll = wizza_root / "bin" / "qwen4-native-v2" / ("qwen4.dll" if os.name == "nt" else "qwen4.so")
        args_list = cfg.get("args") or []
        if q4_dll.is_file() and "--native" in args_list:
            native = wizza_root / args_list[args_list.index("--native") + 1]
            if not native.is_file():
                want_layers = 48 if cp.name == "wizza-qwen38-flashnext.json" else 40
                matches = [m for m in discover_models(wizza_root)
                           if m.arch == "qwen4exp" and m.block_count == want_layers]
                if not matches:
                    raise ValueError(f"Select a {'Flash Next' if want_layers == 48 else 'Qwen4'} GGUF in WIZZA.cmd or use run <path>.")
                native = matches[0].primary_gguf
            return build_auto_config(native, wizza_root, mode=mode, hw=hw, auto_pack=auto_pack)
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
            cfg["nemo_autopack"] = False
        backend = "Universal GGUF (wizza-gguf.exe)" if cfg.get("engine_kind") == "llamacpp" else "Wizza Native CUDA"
        return cfg, cp, f"Curated preset '{cp.stem}' -> {backend}"

    # 2. Direct `.json` config file
    p_cand = Path(t_str)
    if not p_cand.is_absolute():
        if (wizza_root / p_cand).exists():
            p_cand = (wizza_root / p_cand).resolve()
        elif (_library.library(wizza_root) / p_cand).exists():
            p_cand = (_library.library(wizza_root) / p_cand).resolve()

    if p_cand.is_file() and p_cand.suffix.lower() == ".json":
        cfg = json.loads(p_cand.read_text(encoding="utf-8-sig"))
        if p_cand.resolve() == (wizza_root / "config/wizza-mistral5-nano.json").resolve():
            return build_auto_config("nemo", wizza_root, mode=mode, hw=hw, auto_pack=auto_pack)
        if p_cand.resolve() == preset_map["flashnext"].resolve():
            return build_auto_config("flashnext", wizza_root, mode=mode, hw=hw, auto_pack=auto_pack)
        if cfg.get("model_selector") == "muse-glimmer":
            return build_auto_config("muse", wizza_root, mode=mode, hw=hw, auto_pack=auto_pack)
        if not auto_pack and cfg.get("engine_kind") == "llamacpp":
            cfg["dense_autopack"] = False
            cfg["nemo_autopack"] = False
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
            cfg["nemo_autopack"] = False
        backend = "Universal GGUF (wizza-gguf.exe)" if cfg.get("engine_kind") == "llamacpp" else "HyperCore CUDA (wizza-engine.exe)"
        return cfg, chosen.config_file, f"Auto-matched '{chosen.config_file.name}' -> {backend}"

    if hw is None:
        hw = probe_hardware(wizza_root)

    # 4A. 100% Wizza Native CUDA for Qwen4 (40L) & Flash Next (48L) (`bin/qwen4-native-v2/qwen4.{dll,so}`)
    # Uses existing pure-Wizza AutoPack (`tools/wizza_autopack.py` -> `pack/dense.bin`, `index.txt`,
    # `native_experts.txt`, `tokenizer/`) for single-copy BF16-Vec8 dense loading + static VRAM cache + AVX2 overlap!
    q4_dll = wizza_root / "bin" / "qwen4-native-v2" / ("qwen4.dll" if os.name == "nt" else "qwen4.so")
    if chosen.arch == "qwen4exp" and chosen.block_count in (40, 48) and q4_dll.is_file():
        is_flash = chosen.block_count >= 48
        fam_tag = "flashnext" if is_flash else "qwen4"
        fam_dir = _library.library(wizza_root) / "_shared" / ("qwen38-flashnext" if is_flash else "qwen4-35b-a3b")
        exp_prof = chosen.expert_profile or (fam_dir / "expert-profile.bin" if (fam_dir / "expert-profile.bin").is_file() else None)
        df_pack = fam_dir / "dflash2" / "dflash2-q4.pack"
        dv_cands = [fam_dir / "draft_vocab.bin", fam_dir / "mtp" / "draft_vocab.bin"]
        dv_path = next((p for p in dv_cands if p.is_file()), None)
        max_fam_ctx = 131072 if is_flash else 262144
        req_ctx = min(max_fam_ctx, chosen.context_length or max_fam_ctx)

        # Ensure pure-Wizza AutoPack (`pack/`) is present & valid for fast BF16-Vec8 loading
        pack_note = ""
        pack_dir = chosen.pack_dir
        if pack_dir is None or not pack_is_valid(pack_dir, chosen.primary_gguf)[0]:
            target_pack = pack_dir or _default_pack_dir(wizza_root, chosen.root_dir, chosen.primary_gguf)
            if auto_pack:
                try:
                    res = ensure_wizza_pack(
                        chosen.primary_gguf, target_pack,
                        direct_views=True, allow_projection_copy=False,
                        log=lambda m: print(m, flush=True),
                    )
                    pack_dir = res.pack_dir
                    if res.rebuilt:
                        pack_note = f" [Auto-Packed in {res.elapsed_s:.1f}s]"
                except Exception as exc:
                    print(f"[wizza] AutoPack skipped ({exc}); using direct GGUF dense path.", flush=True)
                    pack_dir = None

        cfg = {
            "engine_brand": f"WIZZA NATIVE RUNTIME v2 | {'QWEN3.8 FLASH NEXT' if is_flash else 'QWEN4'} ({chosen.title})",
            "engine_kind": "qwen4_native",
            "family": fam_tag,
            "arch": "qwen4exp",
            "block_count": chosen.block_count,
            "exe": q4_dll.relative_to(wizza_root).as_posix(),
            "qwen4_target": str(chosen.primary_gguf.resolve()),
            "pack_dir": str(pack_dir.resolve()) if (pack_dir and (pack_dir / "dense.bin").is_file()) else None,
            "auto_pack": bool(auto_pack),
            "expert_profile": str(exp_prof.resolve()) if exp_prof else None,
            "dflash2_pack": str(df_pack.resolve()) if df_pack.is_file() else None,
            "draft_vocab": str(dv_path.resolve()) if dv_path else None,
            "drafter_label": f"Wizza {'FlashNext' if is_flash else 'Qwen4'} CUDA · {'DFlash2' if df_pack.is_file() else 'Direct'}",
            "auto_tune": True,
            "lib_dirs": ["bin"],
            "cwd": ".",
            "model_name": f"wizza/{chosen.key}",
            "aliases": [chosen.key, chosen.title, fam_tag, "gpt-4o", "claude-3-7-sonnet-latest"],
            "host": "127.0.0.1",
            "port": 8090,
            # Leave GPU selection to AutoTune unless the caller pins a device.
            "backend": "cuda",
            "qwen4_native_ctx": req_ctx,
            "max_context": req_ctx,
            "engine_ready_s": 300,
            "log": f"logs/{fam_tag}.log",
            "reasoning_effort": "off",
            "thinking": "off",
            "effort": "off",
            "cors_origins": ["*"],
            "api_monitor": True,
            "uses_llamacpp": False,
            "native_qwen4": True,
            "env": {},
            "args": ["-m", _rel_str(chosen.primary_gguf, wizza_root), "-c", str(req_ctx)],
        }
        pseudo = wizza_root / "config" / f"wizza-auto-{chosen.key}.json"
        return cfg, pseudo, f"Auto-Routed '{chosen.title}' (arch={chosen.arch}, {chosen.block_count}L) -> 100% Wizza Native CUDA ({q4_dll.name}){pack_note}"

    # Legacy fallback path guarded against llama.cpp
    pack_note = ""
    direct_views = False
    legacy_llamacpp = os.getenv("WIZZA_LEGACY_LLAMACPP", "").strip().lower() in ("1", "true", "yes")
    if chosen.backend == "hypercore" and chosen.block_count == 40:
        try:
            qwen_exe, features, direct_views = q4.direct_runtime(wizza_root, chosen.primary_gguf, hw)
        except q4.Unsupported as exc:
            if not legacy_llamacpp:
                raise RuntimeError(
                    f"Wizza Native Qwen4 (40L) cannot load '{chosen.primary_gguf.name}': {exc}. "
                    "llama.cpp fallback is disabled (zero-llama.cpp policy; set WIZZA_LEGACY_LLAMACPP=1 only to override)."
                ) from exc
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
            if not legacy_llamacpp:
                raise RuntimeError(
                    f"Wizza Native Flash Next (48L) cannot load '{chosen.primary_gguf.name}': {exc}. "
                    "llama.cpp fallback is disabled (zero-llama.cpp policy; set WIZZA_LEGACY_LLAMACPP=1 only to override)."
                ) from exc
            print(f"[wizza] {exc}. Using Universal GGUF with original weights.", flush=True)
            chosen.backend = "universal"
    if chosen.backend == "hypercore" and chosen.arch == "qwen4exp" and chosen.block_count in (40, 48):
        # Preserve a valid view pack even when the selected runtime is older.
        manifest_info = q4._meta(chosen.pack_dir / "wizza_pack_meta.json") if chosen.pack_dir else {}
        view_pack = bool(manifest_info.get("projection_views"))
        upgrade_views = auto_pack and direct_views and view_pack and "projection_index" not in manifest_info
        if view_pack and not direct_views:
            if not legacy_llamacpp:
                raise RuntimeError(
                    "Wizza Native qwen4exp direct projection support missing. Rebuild bin/wizza-engine-direct "
                    "(llama.cpp fallback disabled)."
                )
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
                    if not legacy_llamacpp or not any(x in str(exc).lower() for x in ("unsupported", "not implemented", "unknown ggml", "not built in yet")):
                        raise
                    print(f"[wizza] Universal GGUF fallback: {exc}", flush=True)
                    chosen.backend = "universal"
            else:
                if not legacy_llamacpp:
                    raise RuntimeError(
                        f"Wizza Native qwen4exp pack required for '{chosen.primary_gguf.name}' (auto_pack=False and llama.cpp fallback disabled)."
                    )
                chosen.backend = "universal"

    if chosen.backend == "hypercore" and chosen.block_count == 48 and chosen.pack_dir:
        try:
            flash.bind(wizza_root, flash_cfg, chosen.primary_gguf, chosen.pack_dir,
                       chosen.ple_path, restore=auto_pack)
            if chosen.config_file != flash_template:
                flash_cfg.update(model_name="wizza/" + chosen.key,
                                 aliases=[chosen.key, chosen.title, "gpt-4o", "claude-3-7-sonnet-latest"],
                                 log=f"logs/wizza-{chosen.key}.log",
                                 engine_brand="WIZZA ENGINE v2.5.22 | QWEN3.8 FLASH NEXT")
            flash_cfg["_auto_ada"] = True
            return flash_cfg, flash_template, "Flash Next DFlash2 Q4 (verified)" + pack_note
        except q4.Unsupported as exc:
            if not legacy_llamacpp:
                raise RuntimeError(
                    f"Wizza Native Flash Next (48L) bind failed: {exc}. llama.cpp fallback is disabled."
                ) from exc
            print(f"[wizza] {exc}. Using Universal GGUF with original weights.", flush=True)
            chosen.backend = "universal"
    if chosen.backend == "hypercore" and chosen.block_count == 40 and chosen.pack_dir:
        try:
            chosen.ple_path = q4.prepare_ple(chosen.primary_gguf, chosen.pack_dir, features=features, allow_copy=False)
        except q4.Unsupported as exc:
            if not legacy_llamacpp:
                raise RuntimeError(
                    f"Wizza Native Qwen4 (40L) PLE preparation failed: {exc}. llama.cpp fallback is disabled."
                ) from exc
            print(f"[wizza] {exc}. Using Universal GGUF with original weights.", flush=True)
            chosen.backend = "universal"
    if chosen.backend == "hypercore" and chosen.block_count == 40 and chosen.pack_dir is not None:
        exe_rel = qwen_exe.relative_to(wizza_root).as_posix()
        ple_io_mode = "direct" if (chosen.total_gib > hw.ram_total_gib * 0.85) else "mmap"
        draft_tap = "block-input"

        shared = q4.shared_assets(wizza_root, bootstrap=True)
        exp_prof = chosen.expert_profile or shared["expert_profile"]
        df2_path, dv_path, draft_reason = q4.resolve_draft(
            wizza_root, chosen.pack_dir / "tokenizer", shared)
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
            "engine_brand": f"WIZZA ENGINE v2.5.22 | HYPERCORE ({chosen.title})" + (" DFLASH2" if has_df2 else ""),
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
            "qwen4_preset": mode,
            "draft_reason": draft_reason,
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

    # Resolve context and available draft assets before composing the launch recipe.
    # Base flags stay hardware-neutral; `auto_tune_config()` (Real VRAM Budget Solver) then computes exact
    # Full-GPU / Multi-GPU / MoE-Cache-Spill / Dense-Surgical-Repack-Spill / Dense-AutoFit allocation!
    phys_t = max(4, hw.logical_cores // 2) if hw.logical_cores >= 8 else max(2, hw.logical_cores)
    ctx = min(32768, chosen.context_length or 32768)
    if named_nemo:
        # Keep the preset context without binding the CLI to a particular quant.
        preset = wizza_root / "config/wizza-mistral5-nano.json"
        requested = int(json.loads(preset.read_text(encoding="utf-8-sig"))["max_context"]) if preset.is_file() else 131072
        ctx = min(requested, chosen.context_length or requested)
    if chosen.arch == "muse-glimmer":
        if chosen.expert_count:
            raise ValueError("Muse Native v2 requires a dense Muse Glimmer GGUF")
        preset = wizza_root / "config" / "wizza-muse-glimmer-30b.json"
        settings = json.loads(preset.read_text(encoding="utf-8-sig")) if preset.is_file() else {}
        ctx = min(int(settings.get("muse_context") or 65536), chosen.context_length or 65536)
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
        # The launcher checks the binary before AutoTune runs. Emit a native
        # recipe for both shared folders and local models, including on Linux.
        target = _rel_str(chosen.primary_gguf, wizza_root)
        cfg = {
            "engine_brand": f"WIZZA ENGINE | Muse Native v2 ({chosen.title})",
            "engine_kind": "muse_native", "exe": MUSE_NATIVE_REL.as_posix(),
            "family": chosen.arch, "arch": chosen.arch, "muse_target": target,
            "muse_context": ctx, "max_context": ctx, "dense_autopack": bool(auto_pack),
            "direct_answer_prefill": True, "auto_tune": True, "lib_dirs": ["bin"], "cwd": ".",
            "model_name": f"wizza/{chosen.key}",
            "aliases": [chosen.key, chosen.title, "gpt-4o", "claude-3-7-sonnet-latest"],
            "host": "127.0.0.1", "port": 8090, "gpu": 0, "backend": "cuda",
            "engine_ready_s": 300, "log": "logs/muse.log", "cors_origins": ["*"],
            "api_monitor": True, "env": {}, "args": ["-m", target, "-c", str(ctx)],
        }
        if chosen.dflash2_path:
            cfg["muse_auto_draft"] = _rel_str(chosen.dflash2_path, wizza_root)
        cfg["aliases"].extend(["muse", "muse-glimmer", "glimmer", chosen.primary_gguf.stem,
                               f"meta-models/{chosen.title}"])
        if "uncensored" in chosen.primary_gguf.stem.casefold():
            cfg["aliases"].extend([f"wizza/{chosen.key}-uncensored",
                                   f"AtomicChat/{chosen.title}-Uncensored-GGUF"])
        pseudo = wizza_root / "config" / f"wizza-auto-{chosen.key}.json"
        return cfg, pseudo, f"Auto-Routed '{chosen.title}' -> Wizza Muse Native v2 ({MUSE_NATIVE_REL.name})"

    default_kv = "q8_0"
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
    if chosen.dflash2_path is not None and chosen.dflash2_path.is_file() and chosen.dflash2_path.suffix.lower() == ".gguf":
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
    else:
        u_args.extend(["--reasoning-format", "auto"])
    u_args.append("--no-ui")

    cfg = {
        "engine_brand": f"WIZZA ENGINE v2.5.22 | UNIVERSAL ({chosen.title})",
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
        "log": "logs/nemo.log" if chosen.arch == "nemochonk" else f"logs/wizza-{chosen.key}.log",
        "cors_origins": ["*"],
        "api_monitor": True,
        "env": {},
        "args": u_args,
        "dense_autopack": False,
        "nemo_autopack": bool(auto_pack and chosen.arch == "nemochonk"),
    }
    pseudo = wizza_root / "config" / f"wizza-auto-{chosen.key}.json"
    if chosen.arch == "nemochonk":
        cfg["engine_brand"] = f"WIZZA ENGINE v2.5.22 | Wizza Nano ({chosen.title})"
        cfg["drafter_label"] = "Auto · Direct vs DFlash2"
        return cfg, pseudo, f"Auto-Routed '{chosen.title}' -> Wizza Nano (native)"
    return cfg, pseudo, f"Auto-Routed '{chosen.title}' (arch={chosen.arch}, {chosen.total_gib:.1f} GiB) -> Universal GGUF (wizza-gguf.exe)"
