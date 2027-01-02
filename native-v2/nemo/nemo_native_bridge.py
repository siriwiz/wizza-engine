"""NemoChonk's in-process Native v2 bridge for Studio, Desktop and HTTP."""
import codecs
import json
import uuid
import threading
import time
from collections import deque
from pathlib import Path
from wizza_engine import EngineError
from wizza_native_display import event, record_request, request_start, tune_summary
from wizza_model_logger import get_model_logger
from wizza_native_runtime import format_observer_telemetry, short_sha256
from nemo_tune import select


class NativeNemo:
    def __init__(self,cfg,log_path):
        self.cfg=cfg
        self.max_context=int(cfg['max_context'])
        self.cwd=Path(__file__).resolve().parents[2]
        self.args=cfg['args']
        self.loaded=False
        self.lock=threading.Lock()
        self.live=dict(state='loading',phase='boot',gen=0,queued=0)
        self.history=deque(maxlen=40)
        self.last_done={}
        self.data={}
        self.logger=get_model_logger('nemo',log_dir=Path(log_path).parent if log_path else (self.cwd/'logs'))

    def start(self,ready_timeout_s=300):
        with self.lock:
            if self.loaded:return
            import os
            saved_env={}
            for k,v in (self.cfg.get('env') or {}).items():
                if k not in os.environ:
                    saved_env[k]=os.environ.get(k)
                    os.environ[k]=str(v)
            try:
                self.decoder,self.tuning=select(self.cfg,self.max_context)
            finally:
                for k,old in saved_env.items():
                    if old is None: os.environ.pop(k,None)
                    else: os.environ[k]=old
            self.cfg['nemo_draft']=self.decoder.draft
            self.cfg['drafter_label']='Target only'
            if self.decoder.draft:
                suffix=' adaptive' if self.decoder.confidence or (self.decoder.adaptive and self.decoder.window<=3) else ''
                self.cfg['drafter_label']=f'DFlash2 · window {self.decoder.window}{suffix}'
                if getattr(self.decoder,'dmtp_active',False):self.cfg['drafter_label']+=' + DMTP-5'
                elif getattr(self.decoder,'mtp',False):self.cfg['drafter_label']+=' + NextN Q4'
            elif getattr(self.decoder,'dmtp_active',False):
                self.cfg['drafter_label']=f'DMTP-5 · window {self.decoder.window}'
            tune_summary(self.cfg['drafter_label'], self.tuning)
            fusion=self.tuning.get("fused",{})
            if fusion.get("selected"):
                event("TUNE", f"Fused experts · {fusion.get('layers',0)} MoE layers · per-width plan")
            elif fusion and not fusion.get("selected"):
                event("TUNE", "Expert projections · standard kernels won calibration")
            self.logger.info("tune_selected", **self.tuning)
            cache=self.decoder.lib.nc_cache(self.decoder.p)/2**30
            dec=self.decoder
            self._target_sha16=short_sha256(Path(self.cfg['nemo_target'])) if self.cfg.get('nemo_target') else ''
            _draft_p=self.cfg.get('nemo_draft')
            self._draft_sha16=short_sha256(Path(_draft_p)) if (_draft_p and _draft_p!='pack' and Path(_draft_p).is_file()) else None
            kv_q8=bool(getattr(dec,'kv_q8',False))
            kv_q4=bool(getattr(dec,'kv_q4',False))
            vmm_info=dec.vmm_stats() if hasattr(dec,'vmm_stats') else {}
            kv_bytes=8*(368 if kv_q4 else (688 if kv_q8 else 1280))*self.max_context
            if dec.draft:
                kv_bytes+=4*4096*4096
                if getattr(dec,'mixed_draft',False):
                    kv_bytes+=1152*self.max_context+4096*2176
                else:
                    kv_bytes+=(2176 if kv_q8 else 4096)*self.max_context
                if getattr(dec,'mtp',False):kv_bytes+=1280*self.max_context
            kv_label='Q4_0 KV' if kv_q4 else ('Q8_0 KV' if kv_q8 else 'FP16 KV')
            if vmm_info.get('elastic_on'):kv_label+=' (Elastic VMM)'
            sp_max=getattr(dec,'stream_prefill_max',0)
            pf_label=f'stream {sp_max}' if sp_max>=64 else f'prefill {getattr(dec,"prefill_max",dec.width)}'
            self.data=dict(layer_types=dec.layer_types,moe_layers=dec.moe_layers,nano_runtime="wizza-nano-1", uses_llamacpp=False, expert_cache_gib=cache,expert_slots_active=dec.slots,expert_slots_total=len(dec.moe_layers)*512,
                           pinned_target_bytes=dec.pinned_bytes, file_expert_bytes=dec.file_bytes,
                           file_expert_layers=dec.file_layers,
                           file_readers=dec.io_readers, cpu_expert_workers=dec.cpu_workers, expert_layout_profiled=bool(any(dec.priority)),
                           cpu_sample_workers_max=dec.worker_count, gpu_wait_policy=dec.wait_policy,
                           native_nemo=True, nemo_tuning=self.tuning, draft_enabled=bool(dec.draft),
                           prefill_batch_size=getattr(dec,'prefill_max',dec.width),
                           stream_prefill_size=sp_max,
                           verification_batch_size=getattr(dec,'verify_max',dec.width) if dec.draft else 0,
                           kv_cells_active=self.max_context,kv_cells_max=self.max_context,
                           kv_mode='q4_0' if kv_q4 else ('q8_0' if kv_q8 else 'f16'),
                           vmm_elastic=bool(vmm_info.get('elastic_on')),
                           vmm_kv_mapped_mib=round(vmm_info.get('kv_mapped',0)/2**20,2),
                           vmm_pool_mapped_mib=round(vmm_info.get('pool_mapped',0)/2**20,2),
                           vmm_borrowed_chunks=int(vmm_info.get('borrowed_chunks',0)),
                           kv_gib=kv_bytes/2**30,drafter=self.cfg['drafter_label'],
                           prompt_kernels_line=f'Wizza Nano CUDA v2 · {kv_label} · INT8 TC · {len(dec.moe_layers)} MoE · {pf_label}')
            event("CACHE", f"{dec.slots:,} fixed + {dec.spare_slots:,} temporary GPU slots · {cache:.2f} GiB fixed")
            event("READY", f"NemoChonk Nano · {len(dec.layer_types)} layers · {len(dec.moe_layers)} MoE · {self.cfg['drafter_label']}")
            self.loaded=True
            self.live.update(state='idle',phase=None)
            self.logger.info('bridge_started',backend='wizza-nano-1',
                             target=Path(self.cfg['nemo_target']).name if self.cfg.get('nemo_target') else '',
                             target_sha16=self._target_sha16,draft_active=bool(dec.draft),
                             expert_slots=dec.slots,expert_cache_gib=round(cache,3),
                             context_allocated=self.max_context)

    def stop(self):
        with self.lock:
            if self.loaded:
                self.logger.info('bridge_stopping',requests_total=self.live.get('gen',0))
                self.decoder.close()
                self.loaded=False
                self.live.update(state='offline')

    def model_state_snapshot(self):
        live=dict(self.live,requests=list(self.history))
        if self.loaded and live.get('phase')=='prefill':
            live.update(state='reading',prompt_read=self.decoder.prefilled,
                        prompt_tokens=self.decoder.prefilled)
        return live

    def telemetry_overlay(self):
        data=dict(self.data,recent_requests=list(self.history),requests_total=self.live['gen'])
        if self.loaded:
            d=self.decoder
            hits,reads=d.hits,d.lookups
            accepted,offered=d.accepted,d.offered
            data.update(context_used=min(self.max_context,d.prefilled+self.live.get('generated',0)),
                        expert_slots_fixed=d.slots,expert_slots_extra=d.spare_slots,
                        expert_slots_active=d.slots+d.spare_slots,
                        expert_spare_mib=round(d.spare_bytes/2**20,2),
                        cpu_expert_count=d.cpu_count,expert_cache_hits=hits,expert_cache_lookups=reads,
                        expert_hit_rate_pct=100*hits/reads if reads else 0.,
                        prefill_batches=d.prefill_batches,verification_batches=d.verify_batches,
                        draft_accepted=accepted,draft_offered=offered,
                        draft_window=d.current_window if d.draft else 0,
                        draft_scalar_steps=d.windows[0]+d.draft_paused,
                        draft_paused_steps=d.draft_paused,
                        draft_window_choices=dict(d.window_policy.choices) if getattr(d,'window_policy',None) else {},
                        suffix_attempts=d.window_policy.suffix_attempts if getattr(d,'window_policy',None) else 0,
                        mtp_attempts=getattr(d,'mtp_tried',0),
                        mtp_accepted=getattr(d,'mtp_matched',0),
                        draft_window_histogram=d.windows[1:] if d.draft else [],
                        observer=format_observer_telemetry(
                            backend="wizza-nano-1", abi_version=1,
                            target_sha16=getattr(self,'_target_sha16',''),
                            draft_sha16=getattr(self,'_draft_sha16',None),
                            requested_context=self.max_context, allocated_context=self.max_context,
                            used_context=min(self.max_context,d.prefilled+self.live.get('generated',0)),
                            draft_requested=bool(self.cfg.get('nemo_draft')), draft_active=bool(d.draft),
                            verify_rows=getattr(d,'verify_max',d.width) if d.draft else 0,
                            prefix_reused=getattr(d,'reused',0),
                            transport="local", nvlink_confirmed=None,
                        ))
        return data

    def chat_stream(self,messages,*,max_tokens,sampling,tools=None,reasoning_effort=None,
                    enable_thinking=None,stops=None,requested_thinking_budget=None,cancel_ev=None):
        msgs=[]
        for m in messages:
            text=m.get('content','')
            if isinstance(text,list):
                if not all(p.get('type') in ('text','input_text') for p in text):
                    raise EngineError('Native Nemo requires text')
                text=''.join(p['text'] for p in text)
            msgs.append(dict(m,content=text))
        with self.lock:
            if not self.loaded:raise EngineError('Nemo is offline')
            try:
                yield from self.stream(msgs,max_tokens,sampling,reasoning_effort,enable_thinking,stops,cancel_ev,tools)
            finally:
                self.live.update(state='idle',phase=None,tok_s=None)

    def stream(self,messages,limit,params,effort,thinking,stops,cancel,tools):
        d=self.decoder
        level={'medium':'high','high':'high','max':'max','xhigh':'max'}.get(str(effort).lower(),'low')
        ids=d.encode(messages,level,tools)
        enabled=thinking is not False and str(effort).lower() not in ('none','off','false','0')
        if not enabled:ids.extend([d.v['[THINK]'],d.v['[/THINK]']])
        n=len(ids)
        if n>=self.max_context:raise EngineError('Prompt exceeds Nemo context')
        gid=self.live['gen']+1
        d.prefilled=d.accepted=d.offered=d.hits=d.lookups=d.prefill_batches=d.verify_batches=0
        self.live.update(state='generating',phase='prefill',gen=gid,prompt_total=n,prompt_read=n,
                         prompt_tokens=n,max_tokens=min(limit or self.max_context,self.max_context-n),
                         reused=0,generated=0,elapsed_s=0,tok_s=None)
        request_start(self.live, enabled)
        yield 'meta',dict(prompt_tokens=n,thinking_on=enabled)
        start=time.perf_counter()
        utf8=codecs.getincrementaldecoder('utf8')('replace')
        count=reasoning=0
        channel='content'
        pending=''
        stops=[s for s in (stops or []) if s]
        finish=None
        calls=[]
        chunks=[]
        for tok in d.tokens(ids,params,limit if limit and limit>0 else None,cancel):
            count+=1
            elapsed=time.perf_counter()-start
            self.live.update(phase='decode',generated=count,reused=d.reused,prompt_read=max(0,n-d.reused),
                             elapsed_s=elapsed,tok_s=(count-1)/max(.001,elapsed-d.ttft))
            if tools and tok==9 and channel!='reasoning':
                if pending:yield channel,pending
                pending=''
                chunks.append([])
                continue
            if chunks:
                chunks[-1].append(tok)
                continue
            if tok in (d.v['[THINK]'],d.v['[/THINK]']):
                if pending:yield channel,pending
                pending=''
                channel='reasoning' if tok==d.v['[THINK]'] else 'content'
                continue
            text=utf8.decode(d.t.piece(tok))
            if channel=='reasoning':reasoning+=1
            if not text:continue
            if channel=='content' and stops:
                pending+=text
                cut=min((pending.index(s) for s in stops if s in pending),default=None)
                if cut is not None:
                    if cut:yield channel,pending[:cut]
                    pending=''
                    finish='stop'
                    break
                keep=max((i for s in stops for i in range(1,min(len(s),len(pending)+1)) if pending.endswith(s[:i])),default=0)
                text,pending=pending[:len(pending)-keep],pending[len(pending)-keep:]
            if text:yield channel,text
        pending+=utf8.decode(b'',final=True)
        if pending:yield channel,pending
        if chunks:
            names={tool['function']['name'] for tool in tools}
            try:
                for idx,chunk in enumerate(chunks):
                    pos=chunk.index(d.v['[ARGS]'])
                    name=d.t.decode(chunk[:pos]).strip()
                    args=d.t.decode(chunk[pos+1:]).strip()
                    if name not in names or not isinstance(json.loads(args),dict):
                        raise ValueError('Invalid tool call')
                    calls.append(dict(index=idx,id='call_'+uuid.uuid4().hex,type='function',
                                      function=dict(name=name,arguments=args)))
            except (KeyError, ValueError):
                calls=[]
                for chunk in chunks:yield 'content','[TOOL_CALLS]'+d.t.decode(chunk)
        elapsed=time.perf_counter()-start
        finish=finish or d.finish
        if calls and finish=='stop':finish='tool_calls'
        rate=round(max(0,count-1)/max(.001,elapsed-d.ttft),2)
        new_toks=max(1,n-d.reused)
        pre=round(new_toks/max(.001,d.ttft),2) if d.ttft else 0
        rec=dict(time=time.strftime('%H:%M:%S'),gen=gid,finish=finish,prompt_total=n,prompt_tokens=n,
                 prompt_read=n-d.reused,reused=d.reused,prompt_ms=round(d.ttft*1000,2),first_engine_token_s=d.ttft,
                 output_tokens=count,decode_tok_s=rate,duration_s=elapsed,reasoning_recoveries=0,
                 accepted=d.accepted,offered=d.offered,expert_cache_hits=d.hits,
                 expert_cache_lookups=d.lookups,prefill_batches=d.prefill_batches,verification_batches=d.verify_batches)
        self.last_done=rec
        record_request(self.data, self.history, rec, pre)
        self.data.update(last_decode_tok_s=rate,last_prefill_tok_s=pre,last_prompt_tokens=n,
                         last_decode_tokens=count,last_reused_tokens=d.reused,last_draft_accepted=d.accepted,
                         last_draft_offered=d.offered,last_draft_accept_pct=100*d.accepted/max(1,d.offered))
        self.logger.request_summary(gen=gid,finish=finish,prompt_tokens=n,reused_tokens=d.reused,
                                    output_tokens=count,decode_tok_s=rate,prefill_tok_s=pre,
                                    ttft_ms=d.ttft*1000.0,duration_s=elapsed,
                                    draft_accepted=d.accepted,draft_offered=d.offered,
                                    extra={'expert_cache_hits':d.hits,'expert_cache_lookups':d.lookups})
        yield 'done',dict(finish_reason=finish,prompt_tokens=n,completion_tokens=count,cached_tokens=d.reused,
                          reasoning_tokens=reasoning,reasoning_recoveries=0,tool_calls=calls)

