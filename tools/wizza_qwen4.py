"""Qwen4-35B-A3B sidecars. Only the drafter, vocabulary and seed profile are shared."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import tempfile
from functools import lru_cache

import numpy as np
import wizza_autopack as pack

FAMILY = 'qwen4-35b-a3b'
TABLE = 'per_layer_token_embd.weight'
DIRECT = {'Q4_0', 'IQ4_NL', 'Q5_0', 'Q5_1', 'Q8_0', 'BF16'}
SHARED = {'dflash2_path': 'dflash2/dflash2-q4.pack',
          'draft_vocab': 'draft_vocab.bin', 'expert_profile': 'expert-profile.bin'}


class Unsupported(ValueError):
    """A valid file needs a different backend."""


header = pack.cached_header


def _stamp(path):
    return dict(pack._fast_file_signature(path), mtime_ns=path.stat().st_mtime_ns)


def _meta(path):
    try:
        data = json.loads(path.read_bytes())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _table(path):
    g = header(path)
    return next(((g,t) for t in g.tensors if t.name == TABLE), None)


def locate_ple(primary, *, strict=False):
    """Search the actual target, never the largest file under another quant."""
    try:
        parts = pack.resolve_shards(primary)
        hits = [pair for p in parts if (pair := _table(p))]
        if not hits:
            candidates = [p for p in primary.parent.iterdir() if p.is_file() and
                          (p.suffix.lower() == '.ple' or
                           (p.suffix.lower() == '.gguf' and 'ple-' in p.name.lower()))]
            # A loose sidecar is only unambiguous in a dedicated directory.
            siblings = [p for p in primary.parent.glob('*.gguf') if p not in parts + candidates
                        and not p.name.lower().startswith(('mtp-', 'dflash-', 'mmproj-'))]
            for p in candidates:
                if siblings and p.stem != primary.stem:
                    continue
                pair = _table(p)
                if pair and len(pair[0].tensors) == 1:
                    hits.append(pair)
        if len(hits) != 1:
            raise ValueError(f'Expected one PLE table for {primary.name}, found {len(hits)}. Check the model shards.')
        g, t = hits[0]
        fmt = g.metadata.get('wizza.ple.format')
        # Qwen4 uses 128 values/head. NVFP4 has 64 code bytes + 8 scale bytes.
        width = 72 if t.type_name == 'I8' and fmt == 'nvfp4x16' else 128
        if len(t.dims) != 2 or t.dims[0] != width or t.dims[1] != 160003584:
            raise ValueError(f'Unexpected Qwen4 PLE geometry in {g.path.name}: {t.dims}')
        if g.data_start + t.offset + t.nbytes > g.file_size:
            raise ValueError(f'Truncated PLE table in {g.path.name}')
        return g.path
    except (ValueError, OSError, struct.error, UnicodeError):
        if strict:
            raise
        return None


def _scaled_header(fmt, scale, rows):
    def string(s):
        return struct.pack("<Q", len(s)) + s.encode("ascii")
    if fmt not in ("nvfp4x16", "f8_e4m3") or not np.isfinite(scale) or not 0 < scale <= np.finfo(np.float32).max:
        raise Unsupported("Invalid PLE precision or scale")
    width = 72 if fmt == "nvfp4x16" else 128
    payload = (struct.pack("<4sIQQ", b"GGUF", 3, 1, 3) +
               string("general.architecture") + struct.pack("<I", 8) + string("qwen4exp") +
               string("wizza.ple.format") + struct.pack("<I", 8) + string(fmt) +
               string("wizza.ple.scale") + struct.pack("<If", 6, scale) +
               string(TABLE) + struct.pack("<IQQIQ", 2, width, rows, 24, 0))
    return payload + bytes(-len(payload) % 32)


def _nvfp4_rows(raw):
    """GGML block_nvfp4 -> PLE NVFP4, preserving every E2M1 value and UE4M3 scale."""
    src = np.frombuffer(raw, np.uint8).reshape(-1, 2, 36)
    dst = np.empty((len(src), 72), np.uint8)
    scales = src[:, :, :4].reshape(-1, 8)
    if np.any(scales > 127):
        raise Unsupported("Invalid UE4M3 scale")
    # The native GGML reader treats the reserved 0x7f scale as zero.
    dst[:, 64:] = np.where(scales == 127, 0, scales)
    lanes = src[:, :, 4:].reshape(-1, 8, 8)
    codes = dst[:, :64].reshape(-1, 8, 8)
    even, odd = lanes[:, :, ::2], lanes[:, :, 1::2]
    codes[:, :, :4] = (even & 15) | (odd << 4)
    codes[:, :, 4:] = (even >> 4) | (odd & 240)
    return dst


def _ple_header(dims):
    def string(s):
        return struct.pack('<Q', len(s)) + s.encode('ascii')
    data = (struct.pack('<4sIQQ', b'GGUF', 3, 1, 1) +
            string('general.architecture') + struct.pack('<I', 8) + string('qwen4exp') +
            string(TABLE) + struct.pack('<IQQIQ', 2, *dims, 7, 0))
    return data + bytes(-len(data) % 32)


def _widen(raw):
    # Q4_1 and Q5_1 share the fp16 scale, minimum and 16 packed low bytes.
    # Set all high bits to zero. No dequantize/round/requantize step.
    src = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 20)
    dst = np.empty((len(src), 24), dtype=np.uint8)
    dst[:, :4] = src[:, :4]
    dst[:, 4:8] = 0
    dst[:, 8:] = src[:, 4:]
    return dst


def can_map_ple(g, t, features, parts):
    """Direct row access is a property of the tensor layout, not the model filename."""
    kind = t.type_name
    if kind in DIRECT:
        return True
    if kind == 'Q4_1':
        return 'ple-q4_1' in features
    if kind == 'I8':
        fmt = g.metadata.get('wizza.ple.format')
        scale = g.metadata.get('wizza.ple.scale', 0)
        return (fmt in ('f8_e4m3', 'nvfp4x16') and isinstance(scale, (int, float))
                and 0 < scale <= np.finfo(np.float32).max)
    if 'ple-native-v2' not in features:
        return False
    if kind in ('NVFP4', 'F8_E4M3'):
        scale = g.metadata.get('wizza.ple.scale', 1.0)
        if not isinstance(scale, (int, float)) or not 0 < scale <= np.finfo(np.float32).max:
            raise Unsupported("Invalid PLE scale")
        if any(x.name.startswith('per_layer_token_embd.') and 'scale' in x.name
               for part in parts for x in header(part).tensors):
            raise Unsupported("Separate PLE scale tensor needs the GGUF backend")
    return (kind in ('F16', 'F32', 'MXFP4', 'F8_E4M3')
            or (t.dims[0] == 128 and kind in ('Q1_0', 'Q2_0', 'NVFP4')))


def prepare_ple(primary, folder, *, direct_q4_1=False, features=frozenset(), allow_copy=True):
    path = locate_ple(primary, strict=True)
    if not path:
        return None
    g, t = _table(path)
    if direct_q4_1:
        features = features | {'ple-q4_1'}
    if can_map_ple(g, t, features, pack.resolve_shards(primary)):
        print(f'[wizza] Auto PLE {t.type_name} direct: {path.name}', flush=True)
        return path
    if not allow_copy:
        raise Unsupported(f'Runtime lacks direct PLE support for {t.type_name}')
    fmt = {"NVFP4": "nvfp4x16", "F8_E4M3": "f8_e4m3", "Q4_1": "q5_1"}.get(t.type_name)
    if fmt is None:
        raise Unsupported(f'No exact native PLE adapter for {t.type_name}')
    scale = g.metadata.get('wizza.ple.scale', 1.0)
    if fmt != "q5_1":
        # Separate per-row or per-block scale tensors cannot be folded into one table scale.
        for part in pack.resolve_shards(primary):
            if any(x.name.startswith("per_layer_token_embd.") and "scale" in x.name
                   for x in header(part).tensors):
                raise Unsupported("Separate PLE scale tensor needs the GGUF backend")
    folder.mkdir(parents=True, exist_ok=True)
    out, manifest = folder / f'auto-{fmt}.ple', folder / 'auto-ple.json'
    stamp = _stamp(path)
    cache = _meta(manifest)
    if (cache.get('source') == stamp and out.is_file() and cache.get('output') == _stamp(out)
            and cache.get('version') == 1):
        print(f'[wizza] Auto PLE {fmt.upper()} exact: cache hit', flush=True)
        return out
    if fmt == "q5_1":
        h, payload, chunk, convert = _ple_header(t.dims), t.nbytes // 20 * 24, 20 << 20, _widen
    else:
        h, payload = _scaled_header(fmt, scale, t.dims[1]), t.nbytes
        chunk, convert = (18 << 20, _nvfp4_rows) if fmt == "nvfp4x16" else (16 << 20, memoryview)
    size = len(h) + payload
    if shutil.disk_usage(folder).free < size + (256 << 20):
        raise OSError(f'Auto PLE needs {size / 2**30:.2f} GiB free for lossless {t.type_name} conversion')
    print(f'[wizza] Auto PLE {t.type_name} -> {fmt.upper()} exact ({size / 2**30:.2f} GiB, once)', flush=True)
    with tempfile.TemporaryDirectory(dir=folder) as work:
        temp = Path(work) / out.name
        with temp.open('wb') as dst, path.open('rb') as src:
            src.seek(g.data_start + t.offset)
            dst.write(h)
            remaining = t.nbytes
            while remaining:
                n = min(remaining, chunk)
                buf = src.read(n)
                if len(buf) != n:
                    raise EOFError(path)
                dst.write(convert(buf))
                remaining -= n
        if temp.stat().st_size != size or _stamp(path) != stamp:
            raise OSError('Incomplete PLE conversion or source changed')
        temp.replace(out)
        pack._publish_manifest(manifest, dict(version=1, source=stamp, output=_stamp(out)))
    return out


def valid_draft(path):
    if not path or not path.is_file():
        return False
    with path.open('rb') as f:
        init = f.read(12)
        if len(init) != 12:
            return False
        magic, version, length = struct.unpack('<4sII', init)
        if magic != b'DF2P' or version != 1 or not 0 < length < 1048576:
            return False
        config = f.read(length).splitlines()
    return (path.stat().st_size > 12 + length and
            all(row in config for row in (b'cfg hidden 2048', b'cfg vocab 248320',
                b'cfg taps 19,23,27,31,35', b'cfg block 8')))


def valid_profile(p):
    if not p or not p.is_file() or p.stat().st_size != 81944:
        return False
    raw = p.read_bytes()
    if raw[:24] != struct.pack('<4sIIIII', b'STRP', 1, 40, 256, 10240, 10240):
        return False
    slots = np.frombuffer(raw, '<u4', 10240, 24 + 40960)
    pairs = np.frombuffer(raw, '<u2', 20480, 24).reshape(-1, 2)
    if pairs[:, 0].max() >= 40 or pairs[:, 1].max() >= 256:
        return False
    return bool(np.array_equal(slots[pairs[:, 0]*256 + pairs[:, 1]], np.arange(10240)))


def valid_vocab(p):
    if not p or not p.is_file() or not 0 < p.stat().st_size <= 248320*4 or p.stat().st_size % 4:
        return False
    ids = np.fromfile(p, '<u4')
    return ids.max() < 248320 and len(np.unique(ids)) == len(ids)


def _digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def compatible_vocab(tokenizer):
    # Both supported AtomicChat packs have this exact token -> ID mapping.
    # A different tokenizer of the same size must not inherit the draft head.
    vocab = tokenizer / 'vocab.json'
    return vocab.is_file() and _digest(vocab) == '4ba64f0332abcfb0b600b7df1537d1e836e68009d5fb7cdb77339738dc6365c4'


def shared_assets(root, *, bootstrap=False):
    """One-time import for an existing install. No library scan or target model dependency."""
    dest = root / 'models' / '_shared' / FAMILY
    paths = {key: dest / name for key, name in SHARED.items()}
    checks = {'dflash2_path': valid_draft, 'draft_vocab': valid_vocab, 'expert_profile': valid_profile}
    manifest = dest / 'assets.json'
    import wizza_builtin as builtin
    records = _meta(manifest).get("files", {})
    if not isinstance(records, dict):
        records = {}
    repaired = False
    if bootstrap and (root / builtin.BUNDLE).is_file():
        # Never overwrite a registered, intentionally custom pack.
        name = SHARED['dflash2_path']
        entry = records.get(name)
        claimed = entry.get("sha256") if isinstance(entry, dict) else None
        custom = (isinstance(claimed, str) and len(claimed) == 64
                  and claimed != builtin.FILES[name][1] and valid_draft(dest / name)
                  and claimed == _digest(dest / name))
        if not custom:
            try:
                repaired = builtin.restore(root, dest, records)
            except (builtin.zipfile.BadZipFile, KeyError, ValueError, OSError, EOFError) as exc:
                raise RuntimeError(f"Cannot restore built-in Qwen4 DFlash2 ({exc}). Repair {builtin.BUNDLE}.") from exc
            if any(not isinstance(records.get(n), dict) or records[n].get("sha256") != builtin.FILES[n][1]
                   for n in SHARED.values()):
                records = {}
    if bootstrap and (repaired or not records):
        legacy = root / 'models' / FAMILY
        imports = {k: legacy / v for k,v in SHARED.items()}
        imports['draft_vocab'] = legacy / 'mtp-wizza-iq4nl' / 'draft_vocab.bin'
        for key, target in paths.items():
            src = imports[key]
            if not target.exists() and checks[key](src):
                target.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
                    staged = Path(tmp) / target.name
                    shutil.copy2(src, staged)
                    if _digest(src) != _digest(staged):
                        raise OSError('Shared asset copy verification failed')
                    staged.replace(target)
        seed = paths['expert_profile']
        if not seed.exists():
            dest.mkdir(parents=True, exist_ok=True)
            # Cold start: equal coverage per layer until the runtime collects real traffic.
            pairs = np.array([(l,e) for e in range(256) for l in range(40)], dtype='<u2')
            table = np.arange(10240,dtype='<u4').reshape(256,40).T
            pack._atomic_bytes(seed, struct.pack('<4sIIIII', b'STRP',1,40,256,10240,10240)
                               + pairs.tobytes() + table.tobytes())
        if all(checks[k](p) for k,p in paths.items()):
            pack._publish_manifest(manifest, {'version': 1, 'family': FAMILY,
                'files': {SHARED[k]: dict(_stamp(p), sha256=_digest(p)) for k,p in paths.items()}})
        records = _meta(manifest).get('files', {})
    for key, p in paths.items():
        info = records.get(SHARED[key])
        if info and not isinstance(info, dict):
            paths[key] = None
            continue
        if not checks[key](p) or (info and _stamp(p) != {k:v for k,v in info.items() if k!='sha256'}
                                   and _digest(p) != info.get('sha256')):
            paths[key] = None
    return paths


def _extract_mtp(refs, dest):
    """Extract the optional NextN layer in native MTP layout. No target weights changed."""
    def read(key):
        path, t = refs[key]
        with path.path.open('rb') as src:
            src.seek(path.data_start + t.offset)
            data = src.read(t.nbytes)
        if len(data) != t.nbytes:
            raise EOFError(key)
        return t, data

    rows = []
    with (dest / 'dense.bin').open('wb') as out:
        def add(key, fmt, y, x, data):
            if len(data) != y*x*{'f32':4, 'bf16':2, 'q8_0':34/32}[fmt]:
                raise Unsupported('Incorrect MTP byte count: '+key)
            rows.append(f'{key}.weight {fmt} {y} {x} {out.tell()} {len(data)}\n')
            out.write(data)

        def emit(key, source, fmt, start=0, end=None):
            t, data = read(source)
            x = t.dims[0]
            count = t.elements // x
            stop = end if end is not None else count
            if fmt == 'q8_0':
                if t.type_name != 'Q8_0':
                    raise Unsupported(f'{source} is {t.type_name}, needs Q8_0')
                add(key, fmt, count, x, data)
                return
            values = pack.dequantize_to_f32(np.frombuffer(data,np.uint8), t.type_name, t.elements)
            values = values[start*x:stop*x]
            buf = pack._f32_to_bf16_rne(values) if fmt == 'bf16' else values.astype('<f4')
            add(key, fmt, stop - start, x, buf.tobytes())

        eh, raw = read('nextn.eh_proj')
        if eh.dims != (4096,2048) or eh.type_name != 'Q8_0':
            raise Unsupported('Unknown NextN projection layout')
        cols = np.frombuffer(raw,np.uint8).reshape(2048,2,-1)
        for i, side in enumerate(('embedding','hidden')):
            add('fc_'+side,'q8_0',2048,2048,cols[:,i,:].tobytes())
            emit('pre_fc_norm_'+side,'nextn.'+side[0]+'norm','f32')
        for label,source in [('hyper_connection_mixer','nextn.hc_head'),
                             ('attn_hyper_connection','hc_attn'),('mlp_hyper_connection','hc_ffn')]:
            if source == 'nextn.hc_head':
                emit(label+'.input_mix_weight_down', source+'_down','bf16')
            else:
                emit(label+'.input_mix_weight_down', source+'_down_inject','bf16',0,256)
                emit(label+'.block_inject_weight', source+'_down_inject','bf16',256,260)
            emit(label+'.input_mix_weight_up', source+'_up','bf16')
            emit(label+'.hc_norm', source+'_norm','f32')
        for kind in ('q','k','v','o'):
            emit('self_attn.'+kind+'_proj','attn_'+('output' if kind=='o' else kind),'q8_0')
        for kind in ('q','k'):
            emit('self_attn.'+kind+'_norm','attn_'+kind+'_norm','f32')
        for kind in ('gate','up','down'):
            emit('mlp.shared_expert.'+kind+'_proj','ffn_'+kind+'_shexp','q8_0')
        emit('mlp.gate','ffn_gate_inp','bf16')
        emit('mlp.shared_expert_gate','ffn_gate_inp_shexp','bf16')
    (dest/'dense.txt').write_text(''.join(rows),encoding='ascii')
    stride = 2048*512//32*34
    sources = [refs['ffn_'+k+'_exps'] for k in ('gate','up','down')]
    for i,(_,t) in enumerate(sources):
        if t.type_name != 'Q8_0' or t.dims != ((512,2048,256) if i==2 else (2048,512,256)):
            raise Unsupported('Unsupported MTP expert format')
    from contextlib import ExitStack
    with ExitStack() as stack, (dest/'experts.bin').open('wb') as out:
        streams = [stack.enter_context(g.path.open('rb')) for g,t in sources]
        for src,(g,t) in zip(streams,sources):
            src.seek(g.data_start+t.offset)
        for _ in range(256):
            for src in streams:
                block = src.read(stride)
                if len(block) != stride:
                    raise EOFError('Incomplete NextN expert')
                out.write(block)
    (dest/'experts.txt').write_text(
        f'format native\ngu_type 8\nd_type 8\nn_expert 256\nn_embd 2048\nn_ff 512\nblob_bytes {3*stride}\n',
        encoding='ascii')


def prepare_mtp(primary, folder):
    parts = pack.resolve_shards(primary)
    if header(parts[0]).metadata.get('qwen4exp.nextn_predict_layers') != 1:
        return None
    sources = [_stamp(p) for p in parts]
    dest = folder / 'nextn'
    files = ('dense.bin','dense.txt','experts.bin','experts.txt')
    manifest = _meta(dest/'source.json')
    if (manifest.get('sources') == sources and manifest.get('version') == 1
            and all((dest/n).is_file() and _stamp(dest/n)==manifest.get('files', {}).get(n) for n in files)):
        return dest
    refs = {t.name[7:-7]:(g,t) for g in map(header,parts) for t in g.tensors
            if t.name.startswith('blk.40.') and t.name.endswith('.weight')}
    if 'nextn.eh_proj' not in refs:
        return None
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as work:
        tmp = Path(work)
        try:
            _extract_mtp(refs, tmp)
        except (KeyError,ValueError) as exc:
            print(f'[wizza] Optional MTP unavailable: {exc}', flush=True)
            return None
        dest.mkdir(exist_ok=True)
        for n in files:
            (tmp/n).replace(dest/n)
        pack._publish_manifest(dest/'source.json',dict(version=1,sources=sources,
                               files={n:_stamp(dest/n) for n in files}))
    print('[wizza] Auto MTP: extracted embedded NextN (Q8_0)',flush=True)
    return dest


@lru_cache(maxsize=256)
def _supports(exe, modified, types):
    import subprocess
    if types[0] >= 256 and 'split-gu-v1' not in pack_features(exe):
        return False
    gu, down = types[:2]
    if gu >= 200:
        slots = divmod(gu-256, 64) if gu >= 256 else ()
        if (down == 40 or any(i == 40 or i >= 48 for i in slots)) and 'split-gu-v2' not in pack_features(exe):
            return False
    arg = ','.join(map(str, types))
    # Pre-Turing Flash Next binaries use the CUDA libraries in the main bin
    # directory. The capability probe runs before the server sets lib_dirs.
    env = None
    if exe.parent.name in ("flashnext-maxwell", "flashnext-legacy") and exe.parent.parent.name == "bin":
        env = os.environ.copy()
        paths = ("PATH",) if os.name == "nt" else ("PATH", "LD_LIBRARY_PATH")
        for key in paths:
            env[key] = os.pathsep.join(filter(None, (str(exe.parent.parent.resolve()), env.get(key))))
    try:
        result = subprocess.run([str(exe), '--expert-support', arg], cwd=exe.parent, env=env,
                                capture_output=True, timeout=15,
                                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    except (OSError, subprocess.TimeoutExpired):
        return False
    if result.returncode == 3 and result.stdout.strip() == b'unsupported':
        return False
    if result.returncode or result.stdout.strip() != b'supported':
        return False  # Probe failed. Let the router try another compatible build.
    return True


def expert_support(root, primary, *, exe=None):
    """Use actual gate/up and down types for every layer, including mixed-bit GGUFs."""
    exe = exe or root / 'bin' / ('wizza-engine.exe' if os.name == 'nt' else 'wizza-engine')
    if not exe.is_file():
        return 'Missing native runtime'
    parts = pack.resolve_shards(primary)
    tensors = {t.name:t for p in parts for t in header(p).tensors}
    if pack.side_scales(tensors):
        return "External expert scales require the GGUF backend"
    pairs = set()
    for layer in range(40):
        keys = [f'blk.{layer}.ffn_{kind}_exps.weight' for kind in ('gate','up','down')]
        if any(key not in tensors for key in keys):
            return 'Unknown expert layout'
        gate, up, down = (tensors[k] for k in keys)
        if gate.dims != (2048,512,256) or up.dims != gate.dims or down.dims != (512,2048,256):
            return 'Unrecognized expert geometry'
        gu = pack.gu_format(gate.type_id, up.type_id, down.type_id)
        if gu < 0:
            return f'Unsupported mixed gate/up {gate.type_id}/{up.type_id}'
        pairs.add((gu,down.type_id,*gate.dims[:2]))
    for types in sorted(pairs):
        if not _supports(exe, exe.stat().st_mtime_ns, types):
            return f'CUDA expert kernel unavailable for GGML {types[0]}/{types[1]}'
    return ''


@lru_cache(maxsize=16)
def _pack_features(exe, size, mtime):
    import subprocess
    try:
        result = subprocess.run([str(exe), '--wizza-pack-features'], cwd=exe.parent,
                                capture_output=True, timeout=10,
                                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        if result.returncode == 0:
            return frozenset(result.stdout.decode('ascii', 'replace').split())
    except (OSError, subprocess.TimeoutExpired):
        pass
    return frozenset()


def pack_features(exe):
    try:
        st = exe.stat()
    except OSError:
        return frozenset()
    return _pack_features(exe.resolve(), st.st_size, st.st_mtime_ns)


def view_capability(primary):
    """Only read projections in place when all required rows live in the first shard."""
    g = header(primary)
    blocks = g.metadata.get('qwen4exp.block_count')
    if (blocks == 41 and g.metadata.get('qwen4exp.nextn_predict_layers') == 1
            and any(t.name == 'blk.40.nextn.eh_proj.weight' for t in g.tensors)):
        required = 'projection-views-v1'
    elif blocks == 40 and any(t.name.startswith('blk.') and t.name.endswith(
            ('.attn_qkv_gate.weight', '.ssm_beta_alpha.weight', '.hc_attn_down_inject.weight',
             '.hc_ffn_down_inject.weight')) for t in g.tensors):
        required = 'projection-views-v2'
    else:
        return None
    for path in pack.resolve_shards(primary)[1:]:
        if any(t.name.startswith('blk.') or t.name in pack.OUTPUT_MIXER for t in header(path).tensors):
            return None
    return required


def view_source(primary):
    return bool(view_capability(primary))


def rtx_visible(hw, *, flash=False):
    """Only use the RTX side build on a compatible selection of CUDA devices."""
    cards = getattr(hw, 'gpus', ()) or ()
    mask = os.getenv('CUDA_VISIBLE_DEVICES')
    if mask is not None:
        if hasattr(hw, "visible_gpus"):
            cards = hw.visible_gpus()
        else:
            cards = [g for g in cards if str(g.index) in mask.split(",")]
    # Windows AllBits builds have different cubin sets. A 75 cubin does
    # not cover SM80, and 86 cannot cover SM90. Never infer this from a name.
    targets = (75, 80, 86, 87, 89, 90, 100, 101, 103, 120, 121) if flash else (75, 86, 87, 89, 120, 121)
    return bool(cards) and all(g.cc in targets for g in cards)


def direct_runtime(root, primary, hw):
    """Keep the known fast paths. Probe newer binaries only for missing capabilities."""
    exe, reason = expert_runtime(root, primary)
    features = pack_features(exe)
    if not rtx_visible(hw):
        if reason:
            raise Unsupported(reason)
        return exe, features, bool(features) and view_capability(primary) in features
    required = view_capability(primary)
    views = bool(required)
    ple = locate_ple(primary, strict=True)
    def fits(caps):
        return ((not views or required in caps)
                and (not ple or can_map_ple(*_table(ple), caps, pack.resolve_shards(primary))))
    if reason or not fits(features):
        for stem in ('wizza-engine-direct', 'wizza-engine-allbits'):
            alt = exe.with_name(stem + exe.suffix)
            if not alt.is_file():
                continue
            caps = pack_features(alt)
            if fits(caps) and not expert_support(root, primary, exe=alt):
                return alt, caps, views
        raise Unsupported(reason or 'No RTX runtime for this direct GGUF layout')
    return exe, features, views


def expert_runtime(root, primary):
    """Prefer the installed general runtime. A side-by-side build handles extra formats."""
    ext = '.exe' if os.name == 'nt' else ''
    main = root / 'bin' / ('wizza-engine' + ext)
    reason = expert_support(root, primary, exe=main)
    if not reason:
        return main, ''
    mixed = root / 'bin' / ('wizza-engine-mixed' + ext)
    if mixed.is_file():
        return mixed, expert_support(root, primary, exe=mixed)
    return main, reason
