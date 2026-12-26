"""Compare native workers on the resolved plan before serving any user request."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import math
import os
import re
import tempfile
import threading
import time

import wizza_autotune as tune
import wizza_decode_tune as decode
import wizza_native_draft as draft
from wizza_calibration import cache_file
from wizza_router import q4, verified_worker

_SAMPLE = 384
_RAM_FLOOR = 2.0  # GiB still available after loading, including during prefill


@dataclass
class Choice:
    config: dict
    fallback: dict | None = None
    path: Path | None = None

    def restore(self, report, emit):
        self.config, self.fallback = self.fallback, None
        if self.path:
            try:
                decode._write(self.path, dict(key=self.path.stem, failed=True))
            except OSError:
                pass
        msg = "Allbits startup failed. Retrying the verified Direct worker."
        report.warnings.append(msg)
        emit(msg)
        return self.config


def _pair(cfg, raw, report, root):
    env, args = cfg.get('env', {}), cfg.get('args', [])
    mode = os.getenv('WIZZA_RTX_MODE', env.get('WIZZA_RTX_MODE', 'auto')).lower()
    if (not report.enabled or report.multi_gpu_indices or cfg.get('_auto_remote')
            or not raw.get('_auto_ada') or mode not in ('auto', 'trial')
            or decode._arg(args, '--draft') != 'dflash2'
            or '--deterministic' in args or not decode._arg(args, '--native')
            or any(os.getenv(k, env.get(k)) == '0' for k in
                   ('WIZZA_CALIBRATION', 'WIZZA_ADAPTIVE_DECODE', 'WIZZA_WORKER_TUNE'))
            or any(k in os.environ or k in raw.get('env', {}) for k in
                   ('WIZZA_DETERMINISTIC', 'WIZZA_RTX_EXPERT_TUNE', 'WIZZA_EXP_MODE',
                    'WIZZA_OLD_IQ_MMVQ', 'WIZZA_EXPERT_NIBBLE'))):
        return
    gpu = report.hardware.device(report.primary_gpu_index)
    if not gpu or gpu.is_uma or gpu.cc < 75:
        return
    source = root / decode._arg(args, '--native')
    flash = Path(cfg['exe']).stem.startswith('wizza-flashnext')
    if not q4.rtx_visible(report.hardware, flash=flash):
        return
    workers = [verified_worker(root, source, flash, allbits=x) for x in (False, True)]
    if not all(workers) or (root / cfg['exe']).resolve() not in [(root / w).resolve() for w in workers]:
        return
    return tuple(dict(cfg, exe=w) for w in workers)


def _headroom(cfg, root):
    # The native allocator can pin the expert arena before reclaiming pages.
    # Do not repeat this allocation just for calibration on a busy host.
    pack = root / decode._arg(cfg['args'], '--pack')
    size = (cfg.get('_flash_layout') or {}).get('expert_bytes') or tune._qwen4_expert_bytes(pack)
    return max(8, size / 2**30 + 6)


def _length(args):
    ctx = int(decode._arg(args, '--max-context') or 0)
    resident = int(decode._arg(args, '--kv-resident') or 0)
    # Exercise host KV streaming when selected, otherwise use a full 16K input.
    return min(ctx - _SAMPLE - 8, 102897 if resident else 16384)


def _path(pair, report, root, length):
    hw = report.hardware
    gpu = hw.device(report.primary_gpu_index)
    cfg, other = pair
    # Include both executables, all shards, final CPU and draft plan, driver and device.
    ident = [draft._key(cfg, report, root, {}), cache_file(other, hw, gpu, root).stem,
             hw.l3_cores, int(hw.ram_avail_gib // 8), length,
             hashlib.sha256(Path(__file__).read_bytes()).hexdigest()]
    digest = hashlib.sha256(json.dumps(ident).encode()).hexdigest()[:24]
    return root / 'cache' / 'autotune' / ('worker-' + digest + '.json')


_CHECKS = (
    ('An LRU cache has capacity two. Insert A, insert B, read A, insert C. '
     'Which key was evicted? Output only its letter.', 'B'),
    ('Read the records below. Return only the number assigned to rack 57.\n' +
     '\n'.join(f'rack {i} = {(i*43+127)%997}' for i in range(100)), '584'),
    ('Compute 17 times 6 minus 29. Reply with just the integer.', '73'),
    ('Given a=[2,5,8,11], what does Python print for print(sum(a[1::2]))? '
     'Reply only with the integer.', '16'),
    ('Sort 31, 2, 14, 9 ascending. Output only a compact JSON array of integers.', '[2,9,14,31]'),
)


def _quality(engine, tok, *, answer_field=True):
    # Check completed answers against known results. Never run model-generated code.
    passed = []
    for question, expected in _CHECKS:
        ids = tok.render_chat_prompt([dict(role='user', content=question)],
                                     enable_thinking=False, reasoning_effort='off')[1]
        # Flash Next already opens the answer in its chat template. Adding
        # another label can cause an immediate EOS, even on a valid model.
        if answer_field:
            ids = ids + tok.encode('Answer: ')
        tokens = list(engine.generate(ids, 384, dict(temperature=0, seed=42), thinking_on=False))
        info = engine.last_done
        if info.get('reused') or info.get('prompt_tokens') != len(ids):
            raise ValueError('invalid quality probe')
        text = tok.decode(tokens).strip()
        if expected.startswith('['):
            try:
                text = json.dumps(json.loads(text), separators=(',', ':'))
            except ValueError:
                text = ''
        elif text:
            # Score the complete first field. Do not search explanations for a match.
            text = text.splitlines()[0].strip()
            text = re.sub(r'^(\*\*|`)([A-Z]|[0-9]+)\1$', r'\2', text)
        passed.append(info.get('finish') == 'stop' and text == expected)
    return passed


def _prompts(tok, length, thinking):
    def chat(text, think=thinking):
        return tok.render_chat_prompt([dict(role='user', content=text)],
                                      reasoning_effort='high' if think else 'off', enable_thinking=think)[1]
    short = chat('Implement a thread-safe Python job queue with deadlines, retries, cancellation, '
                 'priority ordering and statistics. Include a complete unit test suite and explain the design.')
    structured = chat('Generate a JSON array of 80 records. Each record must have index, sensor_id, '
                      'temperature, humidity, timestamp, and region. Use realistic values. No markdown.', False)
    prefix = 'Read the following log.\n'
    suffix = '\nWrite a Python parser for this log and include a complete set of unit tests.'
    sample = chat(prefix + suffix)
    anchor = tok.encode('Read the following log')
    offset = next(i + len(anchor) for i in range(len(sample)) if sample[i:i+len(anchor)] == anchor)
    data = tok.encode(''.join(f'\nSensor {k} value {(157*k)%8191}.' for k in range(length//4+1)))
    long = sample[:offset] + data[:length-len(sample)] + sample[offset:]
    if len(long) != length:
        raise ValueError('invalid long sample')
    return [(chat('Explain how a stack works in detail.'), thinking), (short, thinking),
            (structured, False), (long, thinking)]


def _timing(text):
    graphs = re.findall(r'captured the \d+-token window .*? in ([\d.]+) ms', text)
    stage = re.findall(r'\+ stage ([\d.]+)', text)
    if not stage:
        raise ValueError('missing native stage timing')
    return dict(graph_ms=sum(map(float, graphs)), stage_ms=float(stage[-1]))


def _measure(cfg, tok, prompts, log, deadline):
    from wizza_engine import WizzaEngineBridge
    # Flash Next does not enable timing in the serving process by default.
    engine = WizzaEngineBridge(dict(cfg, env=dict(cfg['env'], WIZZA_DECODE_TIMING='1')), log)
    engine.bind_code_rows(tok)
    done = threading.Event()
    free = [tune._probe_ram()[1]]
    if free[0] < _headroom(cfg, Path(__file__).resolve().parents[1]):
        raise RuntimeError('host RAM changed before worker load')
    def watch():
        while not done.wait(.25):
            free.append(tune._probe_ram()[1])
            if time.monotonic() >= deadline or free[-1] < _RAM_FLOOR:
                proc = engine.proc
                if proc is not None and proc.poll() is None:
                    proc.terminate()
                    return

    monitor = threading.Thread(target=watch, daemon=True)
    monitor.start()
    try:
        remaining = deadline - time.monotonic()
        if remaining < 5:
            raise TimeoutError('worker probe deadline')
        try:
            engine.start(ready_timeout_s=remaining)
        except Exception:
            if min(free) < _RAM_FLOOR:
                raise RuntimeError('RAM pressure during worker load') from None
            raise
        rows = []
        for i, (ids, thinking) in enumerate(prompts):
            mark = log.stat().st_size
            sample = dict(temperature=.6 if i in (1, 3) else 0, seed=42, top_p=.95, top_k=20)
            tokens = list(engine.generate(ids, _SAMPLE if i else 24, sample, thinking_on=thinking))
            if not i:
                checks = _quality(engine, tok, answer_field=thinking)
                continue
            info = engine.last_done
            if (info.get('reused') or info.get('prompt_tokens') != len(ids)
                    or info.get('finish') != 'length' or len(set(tokens)) < 12 or len(tokens) != _SAMPLE or info.get('produced') != _SAMPLE):
                raise ValueError('incomplete or reused native sample')
            with log.open('rb') as f:
                f.seek(mark)
                timing = _timing(f.read().decode('utf8', errors='replace'))
            rows.append(dict(n=len(ids), output=len(tokens), digest=hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
                             prefill_ms=float(info['prompt_ms']), decode_ms=float(info['decode_ms']), **timing))
        native = decode.kernel_status(log.read_text('utf8', errors='replace'))
        return dict(rows=rows, checks=checks, slots=native['slots'], free=min(free))
    finally:
        done.set()
        monitor.join()
        engine.stop()


def _reject(base, alt, length):
    # Per-pass safety guards. Small timing differences are evaluated across orders.
    for run in (base, alt):
        if (not math.isfinite(run['free']) or run['free'] < _RAM_FLOOR
                or type(run['slots']) is not int or run['slots'] <= 0
                or len(run['rows']) != 3 or run['rows'][-1]['n'] != length
                or len(run['checks']) != len(_CHECKS) or any(type(v) is not bool for v in run['checks'])):
            return 'incomplete measurements'
    if (sum(alt['checks']) < len(_CHECKS)-1
            or any(a and not b for a,b in zip(base['checks'],alt['checks']))):
        return f"Allbits reference checks {sum(alt['checks'])}/{len(_CHECKS)}"
    for a, b in zip(base['rows'], alt['rows']):
        if not 0 < a['n'] <= length or a['n'] != b['n']:
            return 'different inputs'
        for row in (a,b):
            if (not re.fullmatch('[a-f0-9]{64}', row['digest']) or row['output'] != _SAMPLE
                    or any(not math.isfinite(row[k]) or row[k] < 0
                           for k in ('decode_ms','prefill_ms','graph_ms','stage_ms'))
                    or min(row['decode_ms'],row['prefill_ms']) <= 0):
                return 'invalid timing or output'
        if (b['graph_ms'] > max(20, a['graph_ms'] * 1.25)
                or b['stage_ms'] > max(.5, a['stage_ms'] * 1.25)):
            return 'graph or staging regression'
        if (b['decode_ms'] > 1.20*a['decode_ms']
                or b['prefill_ms'] > 1.20*a['prefill_ms'] + 20):
            return 'large single-task regression'
    return ''


def _decision(trials, length):
    if not isinstance(trials, list) or not 1 <= len(trials) <= 2:
        return False, 'no complete comparison'
    for base, alt in trials:
        reason = _reject(base, alt, length)
        if reason:
            return False, reason
    if len(trials) != 2:
        return False, 'missing reverse pass'

    def total(worker, keys, task=None, passes=trials):
        return sum(row[key] for pair in passes for i,row in enumerate(pair[worker]['rows'])
                   if task is None or task == i for key in keys)
    decode = ('decode_ms',)
    elapsed = ('decode_ms', 'prefill_ms')
    gain = 100 * (total(0,decode) / total(1,decode) - 1)
    detail = f'Allbits pooled decode {gain:+.1f}%'
    for i, label in enumerate(('code', 'structured', 'long')):
        if (total(1,decode,i) > 1.04*total(0,decode,i)
                or total(1,elapsed,i) > 1.04*total(0,elapsed,i)):
            return False, f'{label} regression · {detail}'
    # A repeatable correctness difference takes priority inside the timing
    # noise band, including when the faster launch order changes.
    better = (all(all(alt['checks']) for _,alt in trials)
              and any(not any(results) for results in zip(*(base['checks'] for base, _ in trials))))
    if (better and gain >= -2 and total(1,elapsed) <= 1.02*total(0,elapsed)
            and all(total(1,decode,passes=[pair]) <= 1.10*total(0,decode,passes=[pair])
                    for pair in trials)):
        return True, f'repeated reference advantage · {detail}'
    for pair in trials:
        if total(1,decode,passes=[pair]) > 1.02*total(0,decode,passes=[pair]):
            return False, f'inconsistent passes · {detail}'
    if total(1,elapsed) > total(0,elapsed):
        return False, f'longer total time · {detail}'
    if gain < 2:
        return False, f'insufficient gain · {detail}'
    return True, detail


def _compare(pair, root, length, emit):
    from wizza_tokenizer import WizzaTokenizer
    tok = WizzaTokenizer(root / pair[0]['tokenizer'])
    thinking = not Path(pair[0]['exe']).stem.startswith('wizza-flashnext')
    prompts = _prompts(tok, length, thinking)
    deadline = time.monotonic() + 360
    trials = []
    with tempfile.TemporaryDirectory(prefix='wizza-worker-') as tmp:
        for order in ((0,1), (1,0)):
            runs = [None, None]
            for i in order:
                cfg = pair[i]
                name = 'Allbits' if i else 'Direct'
                emit(f'AutoTune {name} · code / JSON / {length:,} tokens · pass {len(trials)+1}')
                log = Path(tmp)/f'{len(trials)}-{name}.log'
                runs[i] = _measure(cfg, tok, prompts, log, deadline)
                emit(f"{name} · " + ' / '.join(
                    f"{_SAMPLE*1000/r['decode_ms']:.1f} tok/s" for r in runs[i]['rows'])
                    + f" · checks {sum(runs[i]['checks'])}/{len(_CHECKS)} · min RAM {runs[i]['free']:.1f} GiB · {runs[i]['slots']} slots")
            trials.append(runs)
            if _reject(*runs, length):
                break
    return trials


def select(cfg, raw, report, root, emit):
    choice = Choice(cfg)
    try:
        pair = _pair(cfg, raw, report, root)
        if not pair:
            return choice
        base, alt = pair
        choice = Choice(base)
        args, hw = base['args'], report.hardware
        length = _length(args)
        ple = decode._arg(args, '--ple-io')
        gpu = hw.device(report.primary_gpu_index)
        available = min(hw.ram_avail_gib, tune._probe_ram()[1])
        required = _headroom(base, root)
        if (length < 4096 or available < required or gpu.vram_free_mib < 3072
                or '--resident-experts' in args or ple not in ('direct','ram','mmap')
                or base['env'].get('WIZZA_DECODE_TIMING') == '0'):
            emit(f'AutoTune Direct · constrained plan · PLE {ple} · RAM {available:.1f} GiB · probe needs {required:.1f} GiB')
            return choice
        path = _path(pair, report, root, length)
        record = None
        age = time.time()-path.stat().st_mtime if path.is_file() else -1
        if 0 <= age < 7*86400:
            if path.stat().st_size > 32768:
                raise ValueError('invalid worker cache size')
            record = json.loads(path.read_bytes())
            if record.get('key') != path.stem:
                raise ValueError('invalid worker cache key')
        if record and (not record.get('failed') or age < 3600):
            trials = record.get('trials', [])
            source = 'cached'
        else:
            try:
                trials = _compare(pair, root, length, emit)
            except Exception as exc:
                report.warnings.append(f'Worker measurement failed: {exc}')
                emit(f'AutoTune Direct · probe incomplete ({exc})')
                decode._write(path, dict(key=path.stem, failed=True))
                return choice
            decode._write(path, dict(key=path.stem, trials=trials))
            source = 'measured'
        win, reason = _decision(trials, length)
        name = 'Allbits' if win else 'Direct'
        msg = f'AutoTune {name} · {source} · PLE {ple} · code / JSON / {length:,} tokens · {reason}'
        report.changes.append(msg)
        emit(msg)
        if win:
            return Choice(alt, base, path)
    except Exception as exc:
        report.warnings.append(f'Native worker calibration skipped: {exc}')
        emit(f"AutoTune retaining {Path(choice.config['exe']).name} · {exc}")
    return choice
