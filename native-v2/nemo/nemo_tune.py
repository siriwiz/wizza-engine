"""Per-installation Nemo measurements. No chat data goes into probes or cache."""
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

from nemo_native_decoder import Decoder, root, pack, available_ram, expert_storage

PROBES = (
    "Give a short example in Python of a generator that streams chunks from a file.",
    "Explain in everyday language how a refrigerator moves heat from one place to another.",
    "Return the first forty multiples of three as a JSON array.",
)


def profile_path(cfg, context, draft, free=None):
    target = Path(cfg['nemo_target']).resolve()
    catalog = []
    pack.target_id(target, catalog=catalog)
    files = [Path(p) for p, _ in catalog]
    files.extend([draft, root/pack.NATIVE, Path(__file__),
                  Path(__file__).with_name('nemo_native_decoder.py'), Path(__file__).with_name('draft_pacing.py')])
    def stamp(p):
        st = p.stat()
        return str(p.resolve()), st.st_size, st.st_mtime_ns
    # Broad RAM bands avoid reusing an all-pinned calibration after a
    # change to file-backed execution, without tuning for every MiB.
    staged = expert_storage(catalog, free)[0] if free is not None else set()
    io = [os.getenv(k) for k in ('WIZZA_NEMO_READERS','WIZZA_NEMO_NO_HINT','WIZZA_NEMO_FLAT_CACHE','WIZZA_NEMO_CLASSIC_MX',
             'WIZZA_NEMO_HITS_FIRST','WIZZA_NEMO_LOOKAHEAD','WIZZA_NEMO_FETCH_CTAS',
             'WIZZA_NEMO_NO_TC','WIZZA_NEMO_NO_PF_LOANS','WIZZA_NEMO_DRAFT_KV','WIZZA_NEMO_XXS_LUT','WIZZA_NEMO_FUSION','WIZZA_NEMO_FUSE_XXS','WIZZA_NEMO_NO_ROUTED_STREAM','WIZZA_NEMO_SERIAL_FETCH','WIZZA_NEMO_STALL_CACHE',
             'WIZZA_NEMO_HINTS','WIZZA_NEMO_DRAFT_TILES','WIZZA_NEMO_COST_WINDOW','WIZZA_NEMO_SUFFIX_CHAIN','WIZZA_NEMO_DRAFT_CONF','WIZZA_NEMO_KV',
             'WIZZA_NEMO_ELASTIC_KV','WIZZA_NEMO_ADMIT_MARGIN','WIZZA_NEMO_ADMIT_MIN_USES','WIZZA_NEMO_SCRATCH_SLOTS','WIZZA_NEMO_POOL_FLOOR_PCT',
             'WIZZA_NEMO_DMTP_HOT','WIZZA_NEMO_DMTP_RING','WIZZA_NEMO_DMTP_PROXY','WIZZA_NEMO_DMTP_CONF','WIZZA_NEMO_NO_DMTP')]
    if os.getenv('WIZZA_NEMO_MTP_Q4'):io.append(stamp(Path(os.environ['WIZZA_NEMO_MTP_Q4'])))
    key = [cfg['nemo_hardware'], io, os.getenv('WIZZA_NEMO_CPU_EXPERTS','auto'), context, (len(staged)+3)//4, [stamp(p) for p in files]]
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    return root/'cache'/'nemo-autotune'/(digest+'.json')


def save(path, result):
    tmp = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode='w') as f:
            tmp = Path(f.name)
            json.dump(result, f)
        tmp.replace(path)
    except OSError:
        if tmp:
            try: tmp.unlink(missing_ok=True)
            except OSError: pass


def measure(d, window):
    d.confidence = window in ('confidence','confidence8')
    d.window = (8 if window == 'confidence8' else 3) if d.confidence else (window or 2)
    d.adaptive = False
    params = dict(temperature=0, top_k=1, seed=42)
    list(d.tokens(d.encode("Write a list of ten flowers."), params, 12, reuse=False))
    tokens, seconds = [], 0.
    for prompt in PROBES:
        ids = d.encode(prompt)
        start = time.perf_counter()
        tokens.append(list(d.tokens(ids, params, 48, reuse=False)))
        seconds += time.perf_counter() - start - d.ttft
    count = sum(max(0, len(seq)-1) for seq in tokens)
    if count < 48 or seconds <= 0:
        raise ValueError('Calibration sample too short')
    # Cover streaming prefill separately from the timed decode region.
    # Calibration must not leave prefix snapshots for the next trial.
    if getattr(d,'stream_prefill_max',0):
        ids=d.encode("Summarize the numbered list. " + " ".join(map(str,range(48))))
        tokens.append(list(d.tokens(ids[:96],params,12,reuse=False)))
    return tokens, round(count / seconds, 3)


def choose(rates):
    winner = max(rates, key=rates.get)
    if rates[winner] <= 1.025 * rates['0']:
        return 0
    return winner if winner in ('confidence','confidence8') else int(winner)


def _fusion_auto():
    return os.getenv("WIZZA_NEMO_FUSION", os.getenv("WIZZA_NEMO_FUSE_XXS","auto")) == "auto"


def _probe_fusion(d, window, reference, rates):
    """Screen each layer/width, then require an exact win in both timing orders."""
    if not _fusion_auto() or not hasattr(d,'set_fused'):
        return {}
    key=str(window)
    trial=dict(arm=key,base=rates[key],selected=False)
    if hasattr(d,'fusion_plan'):
        if not hasattr(getattr(d,'lib',None),'nc_fusion_plan'):
            return {}
        masks=d.fusion_plan()
        if not masks:
            return trial
        trial.update(mask=masks,layers=sum(bool(m) for m in masks),
                     widths=[sum((m>>w)&1 for m in masks) for w in range(8)])
    if not d.set_fused(True):
        return trial
    try:
        out,rate=measure(d,window)
        trial.update(exact=out==reference,faster=rate)
        if not trial['exact'] or rate<=1.025*trial['base']:
            return trial
        again,rate2=measure(d,window)
        if not d.set_fused(False):
            raise RuntimeError("Could not restore reference kernel")
        control,base2=measure(d,window)
        trial.update(exact=again==control==reference,recheck=rate2,control=base2)
        if trial['exact'] and rate2>1.025*base2:
            speed=round(2*rate*rate2/(rate+rate2),3)
            if speed>trial['base'] and choose(dict(rates,**{key:speed}))==window and d.set_fused(True):
                rates[key]=speed
                trial['selected']=True
        return trial
    finally:
        if not trial['selected'] and not d.set_fused(False):
            raise RuntimeError("Could not disable fused verification")


def _validate_fusion(trial,window,rates):
    if not isinstance(trial,dict):
        raise ValueError("Invalid fusion profile")
    if not trial.get("selected"):
        return
    m=trial.get('mask')
    if m is not None and (not isinstance(m,list) or len(m)!=40 or not any(m) or
                          any(type(v) is not int or not 0<=v<(256 if window else 2) for v in m)):
        raise ValueError("Invalid layer plan")
    if not (trial["exact"] is True and 0<trial["base"]<1e6 and 0<trial["control"]<1e6 and
            1.025*trial["base"]<trial["faster"]<1e6 and
            1.025*trial["control"]<trial["recheck"]<1e6 and str(window)==trial["arm"] and
            round(2*trial["faster"]*trial["recheck"]/(trial["faster"]+trial["recheck"]),3)==rates[str(window)]):
        raise ValueError("Invalid fused kernel measurement")


def _restore_fusion(d,trial):
    if not trial.get('selected'):
        return
    if hasattr(d,'fusion_plan'):
        mask=trial.get('mask')
        if not mask or d.fusion_plan(mask)!=mask:
            trial['selected']=False
            return
    if not d.set_fused(True):
        trial['selected']=False


def select(cfg, context):
    target, draft = cfg['nemo_target'], cfg.get('nemo_draft')
    # Do not give the later trial a larger pin budget just because the
    # first load evicted other pages. Honor any drop in actual free RAM.
    budget = available_ram()
    options = {"verify_pack":True} if cfg.get("nemo_verify_pack") else {}
    cpu = {}
    fused = {}
    def probe_cpu(d, window, reference, speed):
        if os.getenv('WIZZA_NEMO_CPU_EXPERTS','auto') != 'auto' or not getattr(d,'cpu_supported',False) or not getattr(d,'cpu_pairs',1):
            return speed
        cores = getattr(os, 'process_cpu_count', os.cpu_count)() or 1
        n = 6 if cores == 24 else (0 if cores < 2 else min(8, max(2, cores // 2)))
        d.check(d.lib.nc_reset(d.p))
        if not n or not d.set_cpu(n):
            return speed
        try:
            trial, rate = measure(d, window)
            exact = trial == reference
            active = d.cpu_count > 0
            selected = exact and active and rate > 1.025*speed
            cpu[str(window)] = dict(workers=n, active=active, exact=exact, gpu=speed, overlap=rate, selected=selected)
            return rate if selected else speed
        finally:
            d.check(d.lib.nc_reset(d.p))
            d.set_cpu(0)

    def configure(d, window):
        trial = cpu.get(str(window), {})
        if trial.get('selected') and getattr(d,'cpu_supported',False):
            d.set_cpu(trial['workers'])
        return d

    def direct(reason, rates=None):
        d=configure(Decoder(target, context, pin_budget=budget, **options),0)
        result=dict(source=reason,window=0,rates=rates or {},cpu=cpu)
        if (not _fusion_auto() or not hasattr(getattr(d,'lib',None),'nc_fusion_plan')
                or getattr(d,'cpu_workers',0) or reason=='fallback'):
            return d,result
        # Direct has its own bank sizes and scalar graph, independent of draft presence.
        try:
            fp=profile_path(cfg,context,Path(target),budget).with_suffix('.direct.json')
            try:
                obj=json.loads(fp.read_bytes())
                scalar=obj['rates']
                trial=obj['fused']
                _validate_fusion(trial,0,scalar)
                _restore_fusion(d,trial)
            except (OSError,KeyError,TypeError,ValueError,AttributeError):
                d.calibrating=True
                ref,base=measure(d,0)
                scalar={'0':base}
                trial=_probe_fusion(d,0,ref,scalar)
                d.check(d.lib.nc_reset(d.p))
                d.calibrating=False
                d.hits=d.lookups=d.prefilled=d.prefill_batches=d.verify_batches=0
                save(fp,dict(rates=scalar,fused=trial))
            result.update(fused=trial,rates=dict(result['rates'],**scalar))
        except (OSError,ValueError,RuntimeError,MemoryError,KeyError):
            d.close()
            d=configure(Decoder(target, context, pin_budget=budget, **options),0)
        return d,result
    def tuned(d, source, window, rates):
        configure(d, window)
        d.confidence = window in ('confidence','confidence8')
        if d.confidence:
            window = 8 if window == 'confidence8' else 3
        # Keep the fixed windows that won calibration fixed at runtime too.
        d.adaptive = d.confidence
        d.window = d.current_window = window
        d.prefilled = d.accepted = d.offered = d.hits = d.lookups = 0
        d.windows = [0]*(getattr(d,'max_draft',3)+1)
        d.cpu_count = 0
        d.prefill_batches = d.verify_batches = 0
        return d, dict(source=source, window=window, rates=rates, confidence=d.confidence, cpu=cpu, fused=fused)
    if not draft:
        return direct('direct')
    override = os.getenv('WIZZA_NEMO_DFLASH_WINDOW','auto')
    if not cfg.get('nemo_race') or override != 'auto':
        if override not in ('auto','1','2','3','4','8'):
            raise ValueError('Use auto, 1, 2, 3, 4 or 8 for the DFlash2 window')
        d = Decoder(target, context, draft, pin_budget=budget, **options)
        if override != 'auto' and getattr(d,'max_draft',3) < int(override):
            d.close()
            raise ValueError('Rebuild the Nemo runtime for this window')
        default_win = 'confidence8' if (getattr(d,'max_draft',3) >= 8 and getattr(d,'verify_max',0) >= 8) else 'confidence'
        return tuned(d, 'forced', default_win if override=='auto' else int(override), {})
    file = Path(draft)
    if draft == 'pack':
        file = root/pack.COMPACT
        if not file.is_file():
            file = root/pack.BUILTIN
    if not file.is_file() or context < 128:
        return direct('unavailable')
    path = profile_path(cfg, context, file, budget)
    try:
        saved = json.loads(path.read_bytes())
        rates = saved['rates']
        basic = {'0','1','2','3','confidence'}
        if set(rates) not in (basic,basic|{'8','confidence8'}) or not all(0 < v < 1e6 for v in rates.values()):
            raise ValueError('Invalid measurements')
        window = choose(rates)
        trials = saved.get('cpu',{})
        for key,t in trials.items():
            if key not in rates or type(t['workers']) is not int or not 1<=t['workers']<=8:
                raise ValueError('Invalid CPU probe')
            if t['selected'] and not (t['exact'] and t['active'] and t['overlap']==rates[key] and t['overlap']>1.025*t['gpu']):
                raise ValueError('Unverified CPU probe')
        trial=saved.get("fused",{})
        _validate_fusion(trial,window,rates)
        if trial.get('selected') and trials.get(str(window),{}).get('selected'):
            raise ValueError("Conflicting CPU and GPU selections")
        cpu.update(trials)
        fused.update(trial)
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        window = None
    if window == 0:
        return direct('cached', rates)
    d = None
    try:
        if window is None:
            from wizza_native_display import event
            event("TUNE", f"Comparing Direct and DFlash2 · {context:,} context")
            d = Decoder(target, context, pin_budget=budget, **options)
            d.calibrating=True
            reference, speed = measure(d, 0)
            rates = {'0': probe_cpu(d, 0, reference, speed)}
            d.close()
            d = None
        d = Decoder(target, context, draft, pin_budget=budget, **options)
        if d.width < 4:
            raise ValueError('Insufficient batch workspace')
        if window is None:
            d.calibrating=True
            windows = ('confidence', 2, 3, 1)
            if getattr(d, 'max_draft', 3) >= 8:
                windows += (8, 'confidence8')
            for w in windows:
                outputs, speed = measure(d, w)
                if outputs != reference:
                    raise ValueError('Target token mismatch during verification')
                rates[str(w)] = speed
            best = max(windows,key=lambda w:rates[str(w)])
            if rates[str(best)] >= .9*rates['0']:
                rates[str(best)] = probe_cpu(d, best, reference, rates[str(best)])
            window = choose(rates)
            if window and not cpu.get(str(window),{}).get('selected'):
                fused.update(_probe_fusion(d,window,reference,rates))
            source = 'measured'
            save(path, dict(rates=rates, cpu=cpu, fused=fused))
        else:
            source = 'cached'
            _restore_fusion(d,fused)
        if window == 0:
            # 3-way AutoTune: test standalone DMTP-5 if an MTP sidecar is available.
            from nemo_native_decoder import find_mtp_sidecar
            mtp_sidecar = find_mtp_sidecar(target)
            if mtp_sidecar and os.getenv('WIZZA_NEMO_NO_DMTP') != '1':
                dm = None
                try:
                    dm = Decoder(target, context, 'dmtp5', pin_budget=budget, **options)
                    if getattr(dm, 'dmtp_active', False):
                        dm.calibrating = True
                        dm_out, dm_rate = measure(dm, 5)
                        if source == 'measured' and dm_out == reference and dm_rate > 1.025 * rates.get('0', 0):
                            rates['dmtp5'] = dm_rate
                            dm.calibrating = False
                            d.close()
                            return dm, dict(source='measured', window=dm.window, rates=rates, confidence=False, cpu=cpu, fused=fused, dmtp5=True)
                    dm.close()
                except (RuntimeError, ValueError, OSError, MemoryError, KeyError):
                    if dm: dm.close()
            d.close()
        else:
            if source == 'measured' and os.getenv('WIZZA_NEMO_NO_DMTP') != '1':
                from nemo_native_decoder import find_mtp_sidecar
                mtp_sidecar = find_mtp_sidecar(target)
                if mtp_sidecar:
                    dm = None
                    try:
                        dm = Decoder(target, context, 'dmtp5', pin_budget=budget, **options)
                        if getattr(dm, 'dmtp_active', False):
                            dm.calibrating = True
                            dm_out, dm_rate = measure(dm, 5)
                            rates['dmtp5'] = dm_rate
                            if dm_out == reference and dm_rate > 1.025 * rates.get(str(window), 0):
                                save(path, dict(rates=rates, cpu=cpu, fused=fused, dmtp5=True))
                                dm.calibrating = False
                                d.close()
                                return dm, dict(source='measured', window=dm.window, rates=rates, confidence=False, cpu=cpu, fused=fused, dmtp5=True)
                        dm.close()
                    except (RuntimeError, ValueError, OSError, MemoryError, KeyError):
                        if dm: dm.close()
            d.calibrating = False
            return tuned(d, source, window, rates)
    except (RuntimeError, ValueError, OSError, MemoryError, KeyError) as exc:
        if d:
            d.close()
        from wizza_native_display import event
        event("WARN", f"DFlash2 unavailable ({type(exc).__name__}) · falling back to Direct")
        print(f"[wizza] WARN: {exc}", flush=True)
        return direct('fallback')
    return direct(source, rates)
