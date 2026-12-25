"""Offline drafter for the 48-layer Qwen3.8 Flash Next family only."""
from pathlib import Path
import os
import zipfile

import wizza_builtin as builtin
import wizza_qwen4 as gguf

FAMILY = "qwen38-flashnext"
BUNDLE = Path("bin/flashnext-dflash2-v1.zip")
LABEL = "Flash Next"
DRAFT = "dflash2/dflash2-q4.pack"
VOCAB = "mtp/draft_vocab.bin"
PROFILE = "expert-profile.bin"
FILES = {
    DRAFT: (339694592, "4a42b98220ea7880664002c8edda1563aecbae754b762a2e2f31b2b91ee93ecd"),
    "dflash2/config.json": (1236, "2409575986f9ea24d455343eb469c0e6940def5edab1d1be503bb8eb4cc3b1b9"),
    VOCAB: (425196, "b1e1d3a7a9e4bf862dcd5923ce661fb59bbd07907e594df5cf86a62ac235cb91"),
    PROFILE: (196632, "8f59b4aa8873209dff11c11e37bcda9529a1335b724a1afeea37bf6388975baf"),
}
FLAGS = {"--draft-model": DRAFT, "--mtp-draft-vocab": VOCAB, "--expert-profile": PROFILE}
# AutoPack writes LF. Older Windows packs serialized the same 247587 merges with CRLF.
MERGES = {"4ba698529766c7a2f5052083ea10cdf2485577f5237a332ee291054eb11e3332",
          "080cf95432173729d160346b7882bd2a644b07f7a3813a3eb73f4e66787bfde9"}


def build(root, source):
    return builtin.build(root, source, bundle=BUNDLE, files=FILES, label=LABEL)


def helpers(root, *, restore=True):
    """Restore an independently pinned set. Do not scan other model directories."""
    dest = root / "models/_shared" / FAMILY
    manifest = dest / "assets.json"
    records = gguf._meta(manifest).get("files")
    if not isinstance(records, dict):
        records = {}
    if not restore:
        # A diagnostic must never create, repair or replace a helper.
        for name, spec in FILES.items():
            path, entry = dest / name, records.get(name)
            if (isinstance(entry, dict) and path.is_file() and entry.get("sha256") == spec[1]
                    and path.stat().st_size == spec[0] and entry.get("mtime_ns") == path.stat().st_mtime_ns):
                continue
            if not builtin.matches(path, spec):
                raise gguf.Unsupported("Select Flash Next to prepare the built-in DFlash2 files")
        return dest
    if not (root / BUNDLE).is_file():
        # Upgrade path for source-only installations with a verified stock set.
        for folder in (dest, root / "models/qwen38-flashnext-iq2-xs"):
            if all(builtin.matches(folder / n, spec) for n, spec in FILES.items()):
                return folder
        raise gguf.Unsupported(f"Missing {BUNDLE} and no verified Flash Next helper set")
    try:
        repaired = builtin.restore(root, dest, records, bundle=BUNDLE, files=FILES, label=LABEL)
    except (zipfile.BadZipFile, KeyError, ValueError, OSError, EOFError) as exc:
        raise RuntimeError(f"Could not restore {BUNDLE}: {exc}") from exc
    if repaired or any(not isinstance(records.get(n), dict)
                       or records[n].get("sha256") != spec[1]
                       or records[n].get("mtime_ns") != (dest / n).stat().st_mtime_ns
                       for n, spec in FILES.items()):
        rows = {n: dict(gguf._stamp(dest / n), sha256=spec[1]) for n, spec in FILES.items()}
        gguf.pack._publish_manifest(manifest, {"version": 1, "family": FAMILY, "files": rows})
    return dest


def runtime(root, hw):
    """Use the multi-architecture binary. Legacy kernels ship separately on CUDA 12."""
    name = "wizza-flashnext.exe" if os.name == "nt" else "wizza-flashnext"
    devices = hw.gpus if hw else []
    mask = os.getenv("CUDA_VISIBLE_DEVICES")
    if mask is not None:
        if hasattr(hw, "visible_gpus"):
            devices = hw.visible_gpus()
        else:
            devices = [g for g in devices if str(g.index) in mask.split(",")]
    if devices and all(0 < g.cc < 75 for g in devices):
        maxwell = root / "bin/flashnext-maxwell" / name
        legacy = root / "bin/flashnext-legacy" / name
        eligible = [(g, path) for g in devices for path, codes in (
            (legacy, (60, 61, 62, 70, 72)), (maxwell, (50, 52, 53)))
            if g.cc in codes and path.is_file()]
        if eligible:
            # Mixed pre-Turing hosts must pick a single compatible family.
            return max(eligible, key=lambda item: (getattr(item[0], "vram_free_mib", 0),
                                                   item[0].cc, -item[0].index))[1]
        raise gguf.Unsupported("No matching pre-Turing Flash Next runtime")
    return root / "bin" / name


def select_target(root, primary, hw, layout=None):
    exe = runtime(root, hw)
    try:
        return exe, inspect_target(root, primary, exe=exe, layout=layout)
    except gguf.Unsupported:
        alt = exe.with_name('wizza-flashnext-allbits' + exe.suffix)
        if (hw is not None and not gguf.rtx_visible(hw, flash=True)) or not alt.is_file():
            raise
        return alt, inspect_target(root, primary, exe=alt, layout=layout)


def inspect_target(root, primary, *, exe=None, layout=None):
    """Validate geometry, actual mixed expert types and the PLE shard before packing."""
    paths = gguf.pack.resolve_shards(primary)
    parts = [gguf.header(p) for p in paths]
    meta = parts[0].metadata
    if (meta.get("general.architecture") != "qwen4exp" or
            any(meta.get("qwen4exp." + k) != v for k, v in (
                ("block_count", 48), ("embedding_length", 2560), ("expert_count", 512),
                ("expert_feed_forward_length", 640), ("embedding_length_per_layer_input", 160)))):
        raise gguf.Unsupported("Incompatible Flash Next geometry")
    tensors = {t.name: t for part in parts for t in part.tensors}
    pairs = set()
    if gguf.pack.side_scales(tensors):
        raise gguf.Unsupported("External expert scales require the GGUF backend")
    for layer in range(48):
        gate, up, down = (tensors.get(f"blk.{layer}.ffn_{kind}_exps.weight")
                          for kind in ("gate", "up", "down"))
        if (not gate or not up or not down or gate.dims != (2560, 640, 512)
                or up.dims != gate.dims or down.dims != (640, 2560, 512)):
            raise gguf.Unsupported(f"Unsupported Flash Next expert layout at layer {layer}")
        for proj, width in ((gate, 2560), (up, 2560), (down, 640)):
            fmt = gguf.pack.GGML_TYPES.get(proj.type_id)
            if not fmt or width % fmt[1]:
                raise gguf.Unsupported(f"Invalid {proj.type_name} block alignment for {proj.name} (width {width})")
        gu = gguf.pack.gu_format(gate.type_id, up.type_id, down.type_id)
        if gu < 0:
            raise gguf.Unsupported(f"Unsupported Flash Next gate/up at layer {layer}")
        pairs.add((gu, down.type_id, 2560, 640))
    exe = exe or runtime(root, None)
    if not exe.is_file():
        raise gguf.Unsupported("Missing Flash Next native runtime")
    for pair in sorted(pairs):
        if not gguf._supports(exe, exe.stat().st_mtime_ns, pair):
            raise gguf.Unsupported(f"Flash Next CUDA expert pair {pair[0]}/{pair[1]} unavailable")
    hits = [(g, t) for g in parts for t in g.tensors if t.name == gguf.TABLE]
    if len(hits) != 1:
        raise gguf.Unsupported("Expected one Flash Next PLE table in the target shards")
    g, t = hits[0]
    width = 90 if t.type_name == 'I8' and g.metadata.get('wizza.ple.format') == 'nvfp4x16' else 160
    features = gguf.pack_features(exe) if t.type_name not in gguf.DIRECT else frozenset()
    if (t.dims != (width, 320001536)
            or not gguf.can_map_ple(g, t, features, paths)
            or g.data_start + t.offset + t.nbytes > g.file_size):
        raise gguf.Unsupported(f"Unsupported or incomplete Flash Next PLE: {t.type_name} {t.dims}")
    if layout is not None:
        # Experts and PLE can share a file or span several shards. Count tensor
        # bytes once, independently of the file naming and shard split.
        layout.update(expert_bytes=sum(
            tensors[f"blk.{layer}.ffn_{kind}_exps.weight"].nbytes
            for layer in range(48) for kind in ("gate", "up", "down")),
            ple_bytes=t.nbytes, shards=[str(part.path) for part in parts])
    return g.path


def check_tokenizer(folder):
    info = gguf._meta(folder / "tokenizer.json")
    merges = folder / "merges.txt"
    if (info.get("vocab_size") != 248320 or info.get("pre") != "qwen35"
            or not gguf.compatible_vocab(folder) or not merges.is_file()
            or info.get("n_merges") != 247587 or builtin.digest(merges) not in MERGES):
        raise gguf.Unsupported("Flash Next tokenizer does not match the built-in draft")


def bind(root, cfg, primary, pack_dir, ple, *, restore=True):
    check_tokenizer(pack_dir / "tokenizer")
    dest = helpers(root, restore=restore)
    args = cfg["args"]
    def relative(p):
        return p.relative_to(root).as_posix() if p.is_relative_to(root) else str(p)
    paths = {"--native": primary, "--ple-gguf": ple, "--pack": pack_dir}
    for flag, name in FLAGS.items():
        paths[flag] = dest / name
    for flag, path in paths.items():
        args[args.index(flag) + 1] = relative(path)
    # The verified archive may be restored with different mtimes after cache cleanup.
    # Reuse measured settings only while each verified file still matches its stamp.
    cfg["_flash_assets"] = {
        relative(dest / name): [FILES[name][0], (dest / name).stat().st_mtime_ns, FILES[name][1]]
        for name in FLAGS.values()
    }
    cfg["tokenizer"] = relative(pack_dir / "tokenizer")
    cfg["drafter_label"] = "Flash Next DFlash2 Q4"
    return cfg


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    print(build(root, root / "models/qwen38-flashnext-iq2-xs"))
