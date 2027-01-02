"""Standalone Wizza NemoChonk decoder. Run from the wizza-engine root."""
from pathlib import Path
import ctypes as c,sys,struct,os,time,math,json
import numpy as np
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'server'))
import wizza_nemo as pack
here=Path(__file__).resolve().parent
def tokenizer(header,fields):
    def strings(key):
        _,start,end=fields["tokenizer.ggml."+key]
        p=start+12
        while p<end:
            n=struct.unpack_from("<Q",header,p)[0]
            p+=8
            yield header[p:p+n].decode("utf8")
            p+=n
    vocab={v:i for i,v in enumerate(strings("tokens"))}
    merges=[tuple(s.split(' ',1)) for s in strings('merges')]
    pat=r"[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+|[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    # Byte-level BPE, using the vocabulary and merge order in the target GGUF.
    # The embedded Wizza Python already ships regex and numpy.
    import regex
    split=regex.compile(pat)
    bytechars=list(range(33,127))+list(range(161,173))+list(range(174,256))
    alphabet={b:chr(b) for b in bytechars}
    for j,b in enumerate(i for i in range(256) if i not in alphabet):
        alphabet[b]=chr(256+j)
    reverse={v:k for k,v in alphabet.items()}
    ranks={p:i for i,p in enumerate(merges)}
    chars=list(vocab)
    if len(chars)!=262144:raise ValueError('Invalid Nemo vocabulary')
    class BPE:
        def encode(self,text):
            result=[]
            for part in split.finditer(text):
                w=''.join(alphabet[i] for i in part.group().encode())
                if w in vocab and vocab[w]>=1000:
                    result.append(vocab[w])
                    continue
                seq=list(w)
                while len(seq)>1:
                    pair=min(zip(seq,seq[1:]),key=lambda p:ranks.get(p,1<<31))
                    if pair not in ranks:break
                    cur=[];i=0
                    while i<len(seq):
                        if seq[i]==pair[0] and i+1<len(seq) and seq[i+1]==pair[1]:
                            cur.append(pair[0]+pair[1]);i+=2
                        else:cur.append(seq[i]);i+=1
                    seq=cur
                result.extend(vocab[s] for s in seq)
            return result
        def piece(self,i):
            if i<1000:return chars[i].encode()
            return bytes(reverse[b] for b in chars[i])
        def decode(self,ids):
            return b''.join(self.piece(i) for i in ids).decode('utf8','replace')
    return BPE(),vocab
def load_mtp(path,identity,context):
    """Load any NemoChonk NextN / DMTP-5 sidecar (Q4/Q8/BF16/MXFP4/etc.). Shared head belongs to target."""
    path=Path(path).resolve(strict=True)
    meta,raw,_,_=pack.scan(path)
    if (meta.get('general.architecture')!='nemochonk' or meta.get('tokenizer_sha256')!=identity
            or meta.get('nemochonk.nextn_predict_layers')!=1 or meta.get('nemochonk.context_length',0)<context):
        raise ValueError('MTP architecture, tokenizer or context mismatch')
    expected_shapes={}
    for key in ('nextn.hnorm','nextn.enorm','nextn.shared_head_norm','ffn_norm','ffn_pre_exp_norm','attn_norm'):
        expected_shapes[key+'.weight']=[3072]
    for key in ('indexer.k_norm','indexer.q_norm'):
        for suffix in ('.weight','.bias'):expected_shapes[key+suffix]=[128 if 'k_norm' in key else 3072]
    for key,n,m in [('nextn.eh_proj',6144,3072),('attn_q',3072,4096),('attn_k',3072,256),
                    ('attn_v',3072,256),('attn_output',4096,3072),('indexer.attn_k',3072,128),
                    ('indexer.attn_q_b',3072,512),('ffn_latent_down',3072,768),('ffn_latent_up',768,3072),
                    ('ffn_up_shexp',3072,4096),('ffn_down_shexp',4096,3072)]:
        expected_shapes[key+'.weight']=[n,m]
    expected_shapes.update({'ffn_routed_norm.weight':[768],'indexer.proj.weight':[3072,4],
                            'ffn_gate_inp.weight':[3072,512],'exp_probs_b.bias':[512],
                            'ffn_up_exps.weight':[768,4096,512],'ffn_down_exps.weight':[4096,768,512]})
    tensors={k[7:]:v for k,v in raw.items() if k.startswith('blk.40.')}
    if tensors.keys()!=expected_shapes.keys():raise ValueError('Incomplete or unsupported NextN block')
    size=path.stat().st_size
    for key,w in tensors.items():
        if w['shape']!=expected_shapes[key] or w['bytes']<=0 or not 0<=w['offset']<=size-w['bytes']:
            raise ValueError('Unsupported MTP tensor '+key)
    return [(path,tensors)]


def find_mtp_sidecar(target):
    """Auto-discover a matching mtp-*.gguf sidecar near the target model."""
    env_p = os.getenv("WIZZA_NEMO_MTP_Q4")
    if env_p and Path(env_p).is_file():
        return Path(env_p).resolve()
    t = Path(target).resolve()
    for folder in (t.parent, t.parent.parent / "mistral5-nano-iq2-xxs"):
        if not folder.is_dir():
            continue
        for pat in ("mtp-*Q4*.gguf", "mtp-*.gguf"):
            hits = sorted(folder.glob(pat))
            if hits:
                return hits[0].resolve()
    return None

def validate(parts,draft=False):
    layouts=json.loads((here/'layout.json').read_bytes())
    expected={}
    for spec,layers in layouts[int(draft)].items():
        k,dims=spec.split()
        for i in layers:
            expected[k.replace('blk.',f'blk.{i}.')]=list(map(int,dims.split(',')))
    for _,weights in parts:
        for k,w in weights.items():
            shape=w['shape'][:]
            while len(shape)>1 and shape[-1]==1:shape.pop()
            if expected.pop(k,None)!=shape:
                raise ValueError(f'Unexpected tensor or size {k} {shape}')
            if '_mix.weight' in k and w['type'] not in (0,1):
                raise ValueError('HC mixing requires FP16 or FP32')
            if (len(shape)==1 or 'conv1d' in k or 'conv_base' in k) and w['type'] not in (0,1,30):
                raise ValueError(f'Unsupported norm or convolution {k}')
    if expected:raise ValueError('Missing '+next(iter(expected)))

def verify_architecture(header,fields):
    # This graph is specialized for the Nano HC3 / latent-MoE checkpoint.
    # Reject a different routing or recurrent equation even if shapes match.
    expected={
        'attention.head_count':16, 'attention.key_length':256, 'attention.value_length':256,
        'attention.layer_norm_rms_epsilon':1e-5, 'attention.layer_norm_epsilon':1e-6,
        'expert_weights_scale':3.16, 'expert_weights_norm':True, 'expert_gating_func':2,
        'moe_latent_size':768, 'hyper_connection.count':3, 'attention.indexer.top_k':2048,
        'attention.indexer.head_count':4, 'attention.indexer.key_length':128,
        'ssm.conv_kernel':4, 'ssm.group_count':24, 'ssm.state_size':128,
        'ssm.time_step_rank':24, 'ssm.inner_size':1536, 'vocab_size':262144,
    }
    for name,value in expected.items():
        key='nemochonk.'+name
        if key not in fields:continue
        ty,offset,_=fields[key]
        if ty not in (0,1,2,3,4,5,6,7,10,11,12):
            raise ValueError('Invalid GGUF field '+key)
        got=struct.unpack_from('<'+'BbHhIif?xxQqd'[ty],header,offset)[0]
        if not math.isclose(got,value,rel_tol=1e-6):
            raise ValueError('Incompatible Nemo graph field '+key)
    bias=fields.get('nemochonk.router_bias_space')
    if bias and header[bias[1]+8:bias[2]]!=b'score':
        raise ValueError('Unsupported Nemo router bias space')


def pack_offsets(folder,parts):
    """Read verified absolute shard offsets. No expert payload lives in the pack."""
    import hashlib
    meta=json.loads((folder/'wizza_pack_meta.json').read_bytes())
    raw=(folder/'experts.ncidx').read_bytes()
    rows=struct.Struct('<IIIIQQ')
    if (len(raw)!=40+56*rows.size or raw[:8]!=b'WZNCIDX1' or
            raw[8:40].hex()!=meta['directory_sha256'] or
            hashlib.sha256(raw).hexdigest()!=meta['index_sha256']['experts.ncidx']):
        raise ValueError('Invalid expert directory')
    pointers={}
    for layer,down,shard,kind,offset,stride in rows.iter_unpack(raw[40:]):
        if down>1 or shard>=len(parts):raise ValueError('Invalid expert shard')
        side='down' if down else 'up'
        name=f'blk.{layer}.ffn_{side}_exps.weight'
        tensor=parts[shard][1].get(name)
        if (name in pointers or not tensor or tensor['type']!=kind or tensor['bytes']!=512*stride
                or tensor['offset']!=offset or stride%16):
            raise ValueError('Stale Auto Pack entry '+name)
        pointers[name]=offset
    return pointers

class NemoSuffixLookup:
    """8-way chrono-ordered trigram suffix lookup for zero-draft-cost speculative bursts."""
    def __init__(self, ways=8, min_match=3):
        self.ways = ways
        self.min_match = min_match
        self.history = []
        self.index = {}

    def seed(self, ids):
        self.history.clear()
        self.index.clear()
        for t in ids:
            self.append(t)

    def append(self, tok):
        pos = len(self.history)
        self.history.append(int(tok))
        if pos >= 2:
            key = (self.history[pos - 2], self.history[pos - 1], self.history[pos])
            bucket = self.index.get(key)
            if bucket is None:
                self.index[key] = [pos]
            else:
                bucket.append(pos)
                if len(bucket) > self.ways:
                    del bucket[0]

    def propose_after(self, tok, max_n):
        if max_n < 2:
            return []
        h = self.history
        n = len(h)
        if n < 3:
            return []
        key = (h[n - 3], h[n - 2], int(tok))
        if h[n - 1] != int(tok):
            key = (h[n - 2], h[n - 1], int(tok))
        bucket = self.index.get(key)
        if not bucket:
            return []
        best = []
        for end_pos in reversed(bucket):
            start = end_pos + 1
            if start >= n - 1:
                continue
            if self.min_match>3 and (start<self.min_match or h[start-self.min_match:start]!=h[-self.min_match:]):
                continue
            avail = min(max_n, n - start)
            if avail < (4 if self.min_match>3 else 2):
                continue
            cand = h[start:start + avail]
            if self.min_match>3 and best and cand[:3]!=best[:3]:return []
            if len(cand) > len(best):
                best = cand
                if self.min_match<=3 and len(best) >= max_n:
                    break
        return best


def _prepare_row(logits,history,penalty,freq,presence,k):
    # Each verifier row belongs to just one thread. Only the caller samples.
    if history:
        last,counts=np.unique(history,return_counts=True)
        v=logits[last]
        logits[last]=np.where(v>0,v/penalty,v*penalty)-freq*counts-presence
    if 0<k<len(logits):
        return np.argpartition(logits,-k)[-k:]

def _worker_budget(width):
    cores=getattr(os,'process_cpu_count',os.cpu_count)() or 1
    limit=min(3,max(0,cores-1),max(0,width-1))
    override=os.getenv('WIZZA_NEMO_CPU_WORKERS','auto')
    return min(limit,int(override)) if override in ('0','1','2','3') else limit

def read_layout(path):
    try:
        table=json.loads(path.read_bytes())
        if isinstance(table,list) and len(table)==40 and all(type(v)==int and 0<=v<=10000 for v in table):
            return table
    except (OSError,ValueError):pass
    return [0]*40

def expert_storage(parts, free, priority=None):
    """Keep complete expert pairs together. Only overflow layers use the GGUF mapping."""
    layers={}
    other=0
    for _, tensors in parts:
        for name,w in tensors.items():
            if name=='token_embd.weight':
                other+=w['bytes']
            elif name.endswith('_exps.weight'):
                layer=int(name.split('.')[1])
                layers[layer]=layers.get(layer,0)+w['bytes']
    # Reserve working memory for the OS, tokenizer, CUDA and the shared staging
    # area. Small models keep the existing fully pinned route.
    budget=max(0,free-other-(4<<30))
    remaining=sum(layers.values())
    staged=set()
    if remaining>budget and free<other+(2<<30):
        raise MemoryError('Insufficient available RAM for Nemo embeddings and staging')
    # Prefer file backing for cold layers. Never move a projection
    # without its partner or reorder the checkpoint's residual graph.
    cost=priority or [0]*40
    for layer in sorted(layers, key=lambda i: (cost[i],-layers[i],i)):
        if remaining<=budget:break
        remaining-=layers[layer]
        staged.add(layer)
    return staged,remaining+other,sum(layers[i] for i in staged)


def available_ram():
    if os.name=='nt':
        status=(c.c_ulonglong*8)()
        status[0]=c.sizeof(status)
        if c.windll.kernel32.GlobalMemoryStatusEx(c.byref(status)):
            phys=int(status[2])
            commit=int(status[4]) # ullAvailPageFile: Windows WDDM commit safety cap
            safe_commit=max(0,commit-(2<<30))
            return min(phys,safe_commit)
    else:
        try:
            for line in Path('/proc/meminfo').read_text().splitlines():
                if line.startswith('MemAvailable:'):return int(line.split()[1])*1024
        except (OSError,ValueError,IndexError):
            pass
    return None


class Decoder:
    def __init__(self,target,context=131072,draft=None,*,pin_budget=None,verify_pack=False):
        self.context=context
        self.target=Path(target).resolve()
        folder=pack.pack_folder(self.target,root)
        self.lib=L=c.CDLL(str(root/pack.NATIVE))
        if getattr(L,'nc_nano_abi',lambda:0)()!=1 or L.nc_max_draft()!=8:
            raise RuntimeError("Incompatible Wizza Nano library. Rebuild native-v2/nemo/build.py")
        pack.ensure_pack(self.target,folder,mode="verify" if verify_pack else None)
        a,t,h,info=pack.scan(self.target)
        verify_architecture(h,info['metadata'])
        dmtp_only = (draft == 'dmtp5')
        self.draft = None if dmtp_only else draft
        parts=[]
        identity=pack.target_id(self.target,catalog=parts)
        validate(parts)
        # Only target tensors, before any draft tensors are introduced.
        names = {k for _, weights in parts for k in weights}
        indices = sorted({int(k.split('.')[1]) for k in names if k.startswith("blk.")})
        self.layer_types = ["SSM" if f"blk.{i}.ssm_alpha.weight" in names else "Index"
                            if f"blk.{i}.indexer.attn_k.weight" in names else "Attn" for i in indices]
        self.moe_layers = [i for i in indices if f"blk.{i}.ffn_down_exps.weight" in names]
        experts=pack_offsets(folder,parts)
        if not 1<=context<=min(a['nemochonk.context_length'],1048576):
            raise ValueError('Context outside the GGUF range')
        drafts=[]
        if self.draft:
            if self.draft=='pack':
                file=root/pack.COMPACT
                if not file.is_file():file=root/pack.BUILTIN
            else:file=Path(self.draft).resolve()
            pack.verify(file,identity, self.draft=='pack')
            meta,weights,_,_=pack.scan(file)
            if context>meta['dflash.context_length']:raise ValueError('Draft context too short')
            drafts=[(file,weights)]
            validate(drafts,True)
        sidecar = str(find_mtp_sidecar(self.target) or "") if dmtp_only else os.getenv("WIZZA_NEMO_MTP_Q4")
        if dmtp_only and not sidecar:
            raise FileNotFoundError("DMTP-5 requested but no mtp-*.gguf sidecar found")
        if not self.draft and not dmtp_only:
            sidecar = None
        self.mtp=bool(sidecar)
        self.dmtp_only=dmtp_only
        self.dmtp_active=False
        mtp_files=[]
        if sidecar:
            if hasattr(L,'nc_mtp'): L.nc_mtp.argtypes=[c.c_void_p,c.c_int]
            mtp_files=load_mtp(sidecar,identity,context)
        draft = self.draft
        free=available_ram()
        if pin_budget is not None:
            free=min(free,pin_budget) if free is not None else pin_budget
        digest=json.loads((folder/'wizza_pack_meta.json').read_bytes())['directory_sha256']
        self.layout_path=root/'cache'/'nemo-layout'/f'{digest}-{context}.json'
        self.stall_cache=os.getenv('WIZZA_NEMO_STALL_CACHE')=='1' and hasattr(L,'nc_joins')
        if self.stall_cache:
            self.layer_bytes=[0]*40
            for _,ws in parts:
                for key,weight in ws.items():
                    if '_exps.weight' in key:
                        i=int(key.split('.')[1])
                        self.layer_bytes[i]+=weight['bytes']//weight['shape'][2]
            self.layout_path=self.layout_path.with_suffix('.stall.json')
        self.priority=read_layout(self.layout_path)
        pair_types={name:t['type'] for _,ws in parts for name,t in ws.items() if '_exps.weight' in name}
        cpu_types={16,17,19,22,39}
        self.cpu_pairs=sum(kind in cpu_types and pair_types.get(name.replace('_up_exps','_down_exps')) in cpu_types
                           for name,kind in pair_types.items() if '_up_exps' in name)
        staged,self.pinned_bytes,self.file_bytes=expert_storage(parts,free if free is not None else 1<<60,self.priority)
        self.file_layers=len(staged)
        self._sources=[]
        from wizza_native_display import capture_nano_boot, event
        event('LOAD', f'pinned target {self.pinned_bytes/2**30:.2f} GiB, '
              f'GGUF-backed experts {self.file_bytes/2**30:.2f} GiB ({len(staged)} layers)')
        self.t,self.v=tokenizer(h,info["metadata"])
        ptr=c.c_void_p
        L.nc_open.restype=ptr
        L.nc_error.restype=c.c_char_p
        L.nc_add.argtypes=[ptr,c.c_char_p,c.c_int,c.c_int,c.c_int,ptr,c.c_size_t,c.c_int]
        modern=hasattr(L,'nc_add_file_expert')
        if not modern and (staged or any(k.endswith('_mix.weight') and v['type']==0
                                         for _,ws in parts for k,v in ws.items())):
            raise RuntimeError('Rebuild the Nemo native library for FP32 mixing and file-backed experts')
        if modern:L.nc_add_file_expert.argtypes=L.nc_add.argtypes[:-1]
        L.nc_cache.argtypes=[ptr]
        L.nc_cache.restype=c.c_size_t
        L.nc_logits.argtypes=[ptr,ptr]
        self.has_gpu_rank=hasattr(L,'nc_sample_rank') and hasattr(L,'nc_logits_row')
        if self.has_gpu_rank:
            L.nc_sample_rank.argtypes=[ptr,c.c_int,ptr,ptr]
        self.has_gpu_filter=hasattr(L,'nc_sample_filter') and hasattr(L,'nc_logits_row')
        if self.has_gpu_filter:
            L.nc_logits_row.argtypes=[ptr,c.c_int,c.c_int,ptr]
            L.nc_sample_filter.argtypes=[ptr,c.c_int,c.c_float,c.c_float,c.c_int,ptr,ptr,ptr,ptr]
        L.nc_plan.argtypes=[ptr,c.c_int,c.c_size_t,c.c_int]
        L.nc_propose.argtypes=[ptr,c.c_int,ptr,c.c_int]
        L.nc_predict.argtypes=L.nc_propose.argtypes
        self.max_draft=getattr(L,'nc_max_draft',lambda:3)()
        if self.max_draft not in (3,8):raise ValueError('Unsupported draft ABI')
        self.confidence=False
        self.pacing=True
        self.draft_paused=0
        self.window=self.current_window=2
        self.windows=[0]*(self.max_draft+1)
        self.adaptive=False
        L.nc_draft.argtypes=[ptr,c.c_int,ptr]
        L.nc_init.argtypes=[ptr,c.c_int]
        L.nc_run.argtypes=[ptr,c.c_int,c.c_int]
        L.nc_reset.argtypes=[ptr]
        for fn in (L.nc_width, L.nc_slots):
            fn.argtypes=[ptr]
        self.has_prefill_max=hasattr(L,'nc_prefill_max')
        if self.has_prefill_max:
            L.nc_prefill_max.argtypes=[ptr]
        self.has_stream_prefill=hasattr(L,'nc_prefill') and hasattr(L,'nc_stream_prefill_max')
        if self.has_stream_prefill:
            L.nc_stream_prefill_max.argtypes=[ptr]
            L.nc_prefill.argtypes=[ptr,ptr,c.c_int]
        self.has_kv_q8=hasattr(L,'nc_kv_q8')
        if self.has_kv_q8:
            L.nc_kv_q8.argtypes=[ptr]
        self.has_kv_mode=hasattr(L,'nc_kv_mode')
        if self.has_kv_mode:
            L.nc_kv_mode.argtypes=[ptr]
        self.has_vmm_stats=hasattr(L,'nc_vmm_stats')
        if self.has_vmm_stats:
            L.nc_vmm_stats.argtypes=[ptr,c.POINTER(c.c_size_t),c.POINTER(c.c_size_t),c.POINTER(c.c_size_t),c.POINTER(c.c_int)]
        self.has_reserve_vram=hasattr(L,'nc_reserve_vram')
        if self.has_reserve_vram:
            L.nc_reserve_vram.argtypes=[ptr,c.c_size_t]
            L.nc_reserve_vram.restype=c.c_size_t
        self.has_dmtp=hasattr(L,'nc_dmtp_enabled') and hasattr(L,'nc_dmtp_propose')
        if self.has_dmtp:
            L.nc_dmtp_enabled.argtypes=[ptr]
            L.nc_dmtp_propose.argtypes=[ptr,c.c_int,ptr,c.c_int]
            if hasattr(L,'nc_dmtp_commit'): L.nc_dmtp_commit.argtypes=[ptr,c.c_int]
        self.has_slots=hasattr(L,'nc_set_slots') and hasattr(L,'nc_slot_step_batch')
        if self.has_slots:
            L.nc_set_slots.argtypes=[ptr,c.c_int]
            L.nc_slot_prefill.argtypes=[ptr,c.c_int,ptr,c.c_int]
            L.nc_slot_step_batch.argtypes=[ptr,ptr,ptr,c.c_int,ptr,ptr]
            L.nc_slot_park.argtypes=[ptr,c.c_int,ptr,c.c_int]
            L.nc_slot_park.restype=c.c_uint64
            L.nc_slot_restore.argtypes=[ptr,c.c_int,c.c_uint64]
            L.nc_slot_discard.argtypes=[ptr,c.c_int]
            L.nc_slot_pos.argtypes=[ptr,c.c_int]
        self.has_verify_max=hasattr(L,'nc_verify_max')
        if self.has_verify_max:
            L.nc_verify_max.argtypes=[ptr]
        self.has_prefix_snap=hasattr(L,'nc_snapshot') and hasattr(L,'nc_restore') and hasattr(L,'nc_pos')
        if self.has_prefix_snap:
            L.nc_snapshot.argtypes=[ptr,c.c_int]
            L.nc_restore.argtypes=[ptr,c.c_int]
            L.nc_pos.argtypes=[ptr]
        self._snap_tokens=[None,None]
        self.reused=0
        L.nc_stats.argtypes=[ptr,ptr]
        L.nc_batch.argtypes=[ptr,ptr,c.c_int,c.c_int,ptr,ptr]
        L.nc_commit.argtypes=[ptr,c.c_int]
        L.nc_close.argtypes=[ptr]
        L.nc_close.restype=None
        minimum=sum(w['bytes']//512*10 for _,ws in parts for name,w in ws.items() if '_exps.weight' in name)
        offsets={r[0]:int(r[-1]) for line in (folder/'index.txt').read_text().splitlines()[1:] if (r:=line.split())}
        dense=np.memmap(folder/'dense.bin',mode='r',dtype='u1')
        self.workers=None
        self.worker_count=0
        self.wait_policy='spin' if os.getenv('WIZZA_NEMO_WAIT')=='spin' else 'block'
        self.cpu_count=self.cpu_workers=0
        self.cpu_supported=hasattr(L,'nc_cpu_mode')
        if self.cpu_supported:
            L.nc_cpu_mode.argtypes=[ptr,c.c_int]
            L.nc_cpu_count.argtypes=[ptr]
            L.nc_layout.argtypes=[ptr,ptr]
            L.nc_usage.argtypes=[ptr,ptr]
        self.p=L.nc_open()
        self.exec_lib, self.exec_ctx = self.lib, self.p
        start=time.perf_counter()
        try:
            L.nc_wait_policy.argtypes=[ptr,c.c_int]
            self.check(L.nc_wait_policy(self.p,int(self.wait_policy=='block')))
            self.check(L.nc_plan(self.p,context,minimum,int(bool(draft))))
            for prefix,files in [('',parts),('d.',drafts),('m.',mtp_files)]:
                for file,ws in files:
                    src=np.memmap(file,mode='r',dtype='u1')
                    for name,w in ws.items():
                        n,m=(w['shape']+[1])[:2]
                        offset=-1 if prefix else offsets.get(name,-1)
                        b,ty=w['bytes'],w['type']
                        if '_exps.weight' in name:
                            # Limit the live mapping to this tensor. The resident
                            # route copies it once and can release its view immediately.
                            pos=w['offset'] if prefix=='m.' else experts[name]
                            if pos<0 or pos+b>src.size:raise ValueError('Invalid offset '+name)
                            buf,idx=np.memmap(file,mode='r',dtype='u1',offset=pos,shape=(b,)),0
                        else:
                            buf,idx=(dense,offset) if offset>=0 else (src,w['offset'])
                        if idx<0 or idx+b>buf.size:raise ValueError('Invalid offset '+name)
                        addr=buf.ctypes.data+idx
                        if (math.prod(w['shape'])==n or 'conv1d' in name or 'conv_base' in name) and ty in (1,30):
                            raw=buf[idx:idx+b]
                            tmp=raw.view('f2').astype('f4') if ty==1 else (raw.view('u2').astype('u4')<<16).view('f4')
                            addr,b,ty=tmp.ctypes.data,tmp.nbytes,0
                        expert=name.endswith('_exps.weight')
                        if not prefix and expert and int(name.split('.')[1]) in staged:
                            # Host nodes borrow precisely this view through nc_close.
                            self._sources.append(buf)
                            self.check(L.nc_add_file_expert(self.p,name.encode(),ty,n,m,addr,b))
                        else:
                            self.check(L.nc_add(self.p,(prefix+name).encode(),ty,n,m,addr,b,int(expert)))
            if self.cpu_supported:
                self.check(L.nc_layout(self.p,(c.c_int*40)(*self.priority)))
            with capture_nano_boot():
                self.check(L.nc_init(self.p,context))
            mode=os.getenv('WIZZA_NEMO_CPU_EXPERTS','auto')
            if mode != 'auto':
                if not mode.isdigit() or not 0<=int(mode)<=16:
                    raise ValueError('CPU expert workers must be auto or 0 to 16')
                if self.cpu_pairs: self.set_cpu(int(mode))
            self.width=L.nc_width(self.p)
            self.prefill_max=L.nc_prefill_max(self.p) if self.has_prefill_max else self.width
            self.stream_prefill_max=L.nc_stream_prefill_max(self.p) if self.has_stream_prefill else 0
            self.kv_q8=bool(L.nc_kv_q8(self.p)) if self.has_kv_q8 else False
            self.kv_mode_id=int(L.nc_kv_mode(self.p)) if self.has_kv_mode else (1 if self.kv_q8 else 0)
            self.kv_q4=(self.kv_mode_id==2)
            self.mixed_draft=bool(draft and self.kv_q8 and context>=16384 and
                                  hasattr(L,'nc_fused') and os.getenv('WIZZA_NEMO_DRAFT_KV')=='mixed')
            self.dmtp_active = bool(self.has_dmtp and L.nc_dmtp_enabled(self.p))
            spec_on = bool(draft or self.dmtp_active)
            self.verify_max=L.nc_verify_max(self.p) if (spec_on and self.has_verify_max) else (min(4,self.width) if spec_on else 0)
            if draft and self.max_draft>=8 and self.verify_max>=8:
                self.confidence=True
                self.adaptive=True
                self.window=self.current_window=8
            elif self.dmtp_active and not draft:
                self.confidence=False
                self.adaptive=False
                self.window=self.current_window=min(5,max(1,self.verify_max-1))
            if spec_on:self.worker_count=_worker_budget(max(self.width,self.verify_max))
            self.slots=L.nc_slots(self.p)
            self.io_readers=0
            if hasattr(L,'nc_io_readers'):
                L.nc_io_readers.argtypes=[ptr]
                self.io_readers=L.nc_io_readers(self.p)
            self.spare_slots=self.spare_bytes=0
            self._spare=getattr(L,'nc_spare',None)
            if self._spare:
                self._spare.argtypes=[ptr,c.POINTER(c.c_size_t)]
                self._spare.restype=c.c_int
                self._refresh_spares()
            self.hits=self.lookups=self.prefilled=self.accepted=self.offered=0
            self.prefill_batches=self.verify_batches=0
        except BaseException:
            self.close()
            raise
        event("LOAD", f"{('DFlash2' if draft else ('DMTP-5' if self.dmtp_active else 'Direct'))} loaded in {time.perf_counter()-start:.2f} s")
    def _refresh_spares(self):
        # Read the native cursor only from the inference thread, never the UI.
        if self._spare:
            size=c.c_size_t()
            self.spare_slots=self._spare(self.p,c.byref(size))
            self.spare_bytes=size.value
    def vmm_stats(self):
        if not getattr(self,'has_vmm_stats',False) or not self.p:
            return dict(kv_mapped=0,pool_mapped=0,borrowed_chunks=0,elastic_on=False)
        kv_m=c.c_size_t(); pl_m=c.c_size_t(); br=c.c_size_t(); on=c.c_int()
        self.lib.nc_vmm_stats(self.p,c.byref(kv_m),c.byref(pl_m),c.byref(br),c.byref(on))
        return dict(kv_mapped=kv_m.value,pool_mapped=pl_m.value,borrowed_chunks=br.value,elastic_on=bool(on.value))
    def reserve_vram(self,reserve_mib):
        if not getattr(self,'has_reserve_vram',False) or not self.p:return 0
        return int(self.lib.nc_reserve_vram(self.p,int(reserve_mib)))
    def generate_batch(self, prompts, max_tokens=64):
        """Run up to 4 prompts concurrently on native continuous-batching slots (greedy)."""
        if not getattr(self, 'has_slots', False):
            raise RuntimeError('Rebuild Nemo runtime for continuous batching')
        ns = min(4, len(prompts))
        if ns <= 0:
            return []
        self.check(self.lib.nc_set_slots(self.p, ns))
        id_lists = [self.encode(p) if isinstance(p, str) else list(p) for p in prompts[:ns]]
        cur = [0] * ns
        for s, ids in enumerate(id_lists):
            arr = (c.c_int * len(ids))(*ids)
            cur[s] = self.check(self.lib.nc_slot_prefill(self.p, s, arr, len(ids)))
        outs = [[t] for t in cur]
        done = [cur[s] == 2 for s in range(ns)]
        for _ in range(max(0, max_tokens - 1)):
            live = [s for s in range(ns) if not done[s]]
            if not live:
                break
            sa = (c.c_int * len(live))(*live)
            ta = (c.c_int * len(live))(*[cur[s] for s in live])
            ba = (c.c_int * len(live))()
            self.check(self.lib.nc_slot_step_batch(self.p, sa, ta, len(live), ba, None))
            for idx, s in enumerate(live):
                nxt = int(ba[idx])
                cur[s] = nxt
                outs[s].append(nxt)
                if nxt == 2:
                    done[s] = True
        self.check(self.lib.nc_set_slots(self.p, 1))
        return outs
    def check(self,r):
        if r<0:raise RuntimeError(self.lib.nc_error().decode())
        return r
    def set_cpu(self,n):
        if self.cpu_supported:
            self.cpu_workers=self.check(self.lib.nc_cpu_mode(self.p,n))
        return self.cpu_workers

    def fusion_plan(self, masks=None):
        """Calibrate on populated expert banks or restore a gated 40-layer plan."""
        if not hasattr(self.lib, 'nc_fusion_plan') or self.cpu_workers:
            return None
        restore=masks is not None
        width=max(1,min(8,self.verify_max))
        if restore and (not isinstance(masks,list) or len(masks)!=40 or
                        any(type(m) is not int or not 0<=m<1<<width for m in masks)):
            raise ValueError("Invalid per-layer fusion mask")
        buf=(c.c_uint8*40)(*(masks or []))
        samples=(c.c_float*(40*8*5))()
        fn=self.lib.nc_fusion_plan
        fn.argtypes=[c.c_void_p,c.POINTER(c.c_uint8),c.c_int,c.POINTER(c.c_float)]
        selected=self.check(fn(self.p,buf,int(restore),samples))
        if not restore:
            self.fusion_samples=np.ctypeslib.as_array(samples).reshape(40,8,5).copy()
        return list(buf) if selected else None

    def set_fused(self,active):
        if not hasattr(self.lib,'nc_fused'):return False
        self.lib.nc_fused.argtypes=[c.c_void_p,c.c_int]
        return bool(self.check(self.lib.nc_fused(self.p,int(active))))

    def save_layout(self):
        # Store only aggregate demand by layer. No prompts, token IDs or expert traces.
        if getattr(self,"calibrating",False) or not self.p or not self.cpu_supported or not hasattr(self,'width'):return
        buf=(c.c_int*80)()
        if self.lib.nc_usage(self.p,buf)!=0:return
        if max(buf[1::2])<1280:return
        weights=[round(10000*miss/max(1,total)) for miss,total in zip(buf[::2],buf[1::2])]
        if any(v<0 or v>10000 for v in weights):return
        if getattr(self,'stall_cache',False):
            joins=(c.c_double*80)()
            self.lib.nc_joins.argtypes=[c.c_void_p,c.c_void_p]
            if self.lib.nc_joins(self.p,joins)==1:
                # Only reward demand that actually delays the main stream.
                # Normalize per byte, require enough measured joins, and bound
                # the adjustment to keep one noisy request from starving a layer.
                ids=[i for i,b in enumerate(self.layer_bytes) if b and joins[40+i]>=64]
                if ids:
                    avg=sum(joins[i]/self.layer_bytes[i] for i in ids)/len(ids)
                    if avg>0:
                        for i in ids:
                            ratio=joins[i]/self.layer_bytes[i]/avg
                            weights[i]=min(10000,round(weights[i]*(.5+.5*max(.5,min(2.,ratio)))))
        if any(self.priority):
            weights=[(3*a+b+2)//4 for a,b in zip(self.priority,weights)]
        import tempfile
        path=self.layout_path
        tmp=None
        try:
            path.parent.mkdir(parents=True,exist_ok=True)
            with tempfile.NamedTemporaryFile('w',dir=path.parent,delete=False) as f:
                tmp=Path(f.name)
                json.dump(weights,f)
            tmp.replace(path)
        except OSError:
            if tmp:
                try:tmp.unlink(missing_ok=True)
                except OSError:pass

    def close(self):
        if self.workers is not None:
            self.workers.shutdown(wait=True)
            self.workers=None
        if self.p:
            try:self.save_layout()
            finally:self.lib.nc_close(self.p);self.p=None
        self._sources=[]
    def encode(self,text,effort='low',tools=None):
        messages=[dict(role='user',content=text)] if isinstance(text,str) else list(text)
        if effort not in ('low','high','max'):raise ValueError('Unknown reasoning effort')
        ids=[1]
        encode=self.t.encode
        first=True
        pending={}
        for i,m in enumerate(messages):
            role=m['role']
            value=m.get('content') or ''
            if not isinstance(value,str):raise ValueError('Expected text messages')
            tokens=encode(value)
            if role=='system':
                ids.extend([17,*tokens,18])
            elif role=='user':
                if first:
                    if tools:
                        spec=[]
                        for tool in tools:
                            fn=tool['function']
                            spec.append(dict(type='function',function=dict(name=fn['name'],
                                description=fn.get('description') or '',parameters=fn.get('parameters') or {})))
                        ids.extend([5,*encode(json.dumps(spec,ensure_ascii=False)),6])
                    settings=json.dumps(dict(reasoning_effort=effort))
                    ids.extend([self.v['[MODEL_SETTINGS]'],*encode(settings),self.v['[/MODEL_SETTINGS]']])
                    first=False
                if i==0 or messages[i-1]['role']!='user':ids.append(3)
                elif tokens:ids.extend(encode('\n\n'))
                ids.extend(tokens)
                if i+1==len(messages) or messages[i+1]['role']!='user':ids.append(4)
            elif role=='assistant':
                ids.extend(tokens)
                pending={}
                for j,call in enumerate(m.get('tool_calls') or []):
                    fn=call['function']
                    args=fn.get('arguments') or {}
                    if not isinstance(args,str):args=json.dumps(args,ensure_ascii=False)
                    ids.extend([9,*encode(fn['name']),self.v['[ARGS]'],*encode(args)])
                    pending[call.get('id')]=j
                if not m.get('prefix'):ids.append(2)
            elif role=='tool':
                if i and messages[i-1]['role']=='tool':continue
                group=[]
                for result in messages[i:]:
                    if result['role']!='tool':break
                    group.append(result)
                for result in sorted(group,key=lambda r:pending.get(r.get('tool_call_id'),len(pending))):
                    ids.extend([7,*encode(result['content']),8])
            else:raise ValueError('Unsupported role '+str(role))
        return ids
    def tokens(self,ids,params=None,limit=None,cancel=None,reuse=None):
        if len(ids)>=self.context:raise ValueError('No generation space in context')
        if reuse is None:
            reuse=os.getenv('WIZZA_NEMO_PREFIX_REUSE','1').lower() not in ('0','false','off','no')
        params={k:v for k,v in (params or {}).items() if v is not None}
        temp=float(params.get('temperature',0))
        k=int(params.get('top_k',0))
        p=float(params.get('top_p',1))
        minimum=float(params.get('min_p',0))
        penalty=float(params.get('repeat_penalty', params.get('repetition_penalty', 1)))
        if penalty<=0:raise ValueError('repeat_penalty must be positive')
        freq=float(params.get('frequency_penalty',0))
        presence=float(params.get('presence_penalty',0))
        seed=params.get('seed')
        rng=np.random.default_rng(seed if seed is not None and int(seed)>=0 else None)
        sampled=(temp>0 and k!=1) or penalty!=1 or freq or presence
        penalties=freq or presence or penalty!=1
        repeat_n=int(params.get('repeat_last_n',64)) if penalties else 64
        gpu_filter=(sampled and getattr(self,'has_gpu_filter',False) and not penalties and temp>0 and k!=1
                    and 0<minimum<=1 and (k<=0 or p>=1))
        # With top-p enabled NumPy sorts the top-k by score before drawing.
        # Preserve this order and its FP64 normalization. Request k+1 to
        # detect cutoff ties. Unordered sampling uses the original CPU path.
        # Sampling reads the decoder's scratch buffers. The optional
        # runtime host dispatches forward/commit only and uses a different handle.
        gpu_rank=(sampled and getattr(self,'has_gpu_rank',False) and not penalties
                  and temp>0 and 1<k<32 and p<1 and not gpu_filter)
        jobs={}
        parallel=self.worker_count and not gpu_filter and not gpu_rank and temp>0 and 1<k<262144 and repeat_n>0
        logits=np.empty(262144,dtype='f4')
        spec_on = bool(self.draft or getattr(self,'dmtp_active',False))
        width=self.width
        verify_max=getattr(self,'verify_max',min(4,width)) if spec_on else 0
        vmax=max(4,verify_max) if spec_on else 4
        batch_logits=np.empty((vmax,262144),dtype='f4') if sampled and not gpu_filter and not gpu_rank and spec_on else None
        if gpu_rank:
            rank_ids=np.empty((vmax,32),dtype='i4')
            rank_vals=np.empty((vmax,32),dtype='f4')
        if gpu_filter:
            sf_counts=np.empty(vmax,dtype='i4')
            sf_sums=np.empty(vmax,dtype='f4')
            sf_ids=np.empty((vmax,512),dtype='i4')
            sf_vals=np.empty((vmax,512),dtype='f4')
        if self.draft and not 1<=self.window<=self.max_draft:
            raise ValueError('Unsupported draft window')
        proposal=(c.c_int*self.max_draft)()
        from draft_pacing import DraftPacer, WindowPolicy
        policy=None
        calibrating=getattr(self,'calibrating',False)
        if (self.draft and self.confidence and self.window>=3 and verify_max>=3
                and not calibrating and os.getenv('WIZZA_NEMO_COST_WINDOW')=='1'):
            # Variable proposal geometry may alter sampled trajectories. Keep
            # the measured confidence path until explicitly opted in.
            policy=WindowPolicy(min(self.window,verify_max))
        self.mtp_tried=self.mtp_matched=0
        from_mtp=False
        self.window_policy=policy
        arm=0
        cost=0.
        def direct_step(token):
            start_step=time.perf_counter() if policy else 0.
            result=self.check(elib.nc_run(ectx,token,1))
            if policy:policy.note_direct(time.perf_counter()-start_step)
            return result
        pacer=DraftPacer() if self.draft and self.confidence and self.pacing else None
        self.draft_paused=0
        queued=[]
        proposed=[]
        batch_inputs=[]
        winners=(c.c_int*vmax)()
        counters=(c.c_int*2)()
        def refresh():
            self.check(self.lib.nc_stats(self.p,counters))
            self.hits,self.lookups=counters
            if self.cpu_workers:self.cpu_count=self.check(self.lib.nc_cpu_count(self.p))
            self._refresh_spares()
        self.accepted=self.offered=self.prefilled=self.hits=self.lookups=self.cpu_count=self.reused=0
        self.prefill_batches=self.verify_batches=0
        pending=[]
        out=[]
        j=0
        best_slot=-1
        best_pos=0
        has_snap=getattr(self,'has_prefix_snap',False)
        if reuse and has_snap:
            for slot_idx,snap_ids in enumerate(self._snap_tokens):
                if snap_ids is not None and 16<=len(snap_ids)<len(ids) and len(snap_ids)>best_pos:
                    if ids[:len(snap_ids)]==snap_ids:
                        best_slot=slot_idx
                        best_pos=len(snap_ids)
        start=time.perf_counter()
        if best_slot>=0:
            restored=self.check(self.lib.nc_restore(self.p,best_slot))
            if restored!=best_pos:
                self._snap_tokens=[None,None]
                self.check(self.lib.nc_reset(self.p))
                j=0
            else:
                for k_slot,snap_ids in enumerate(self._snap_tokens):
                    if k_slot!=best_slot and snap_ids is not None and len(snap_ids)>best_pos:
                        self._snap_tokens[k_slot]=None
                j=best_pos
                self.reused=best_pos
                self.prefilled=best_pos
        else:
            self._snap_tokens=[None,None]
            self.check(self.lib.nc_reset(self.p))
        elib=getattr(self,'exec_lib',self.lib)
        ectx=getattr(self,'exec_ctx',self.p)
        committed=list(ids[:j])
        use_suffix=(spec_on and not getattr(self,'calibrating',False)
                    and (getattr(self,'dmtp_active',False) and not self.draft
                         or os.getenv('WIZZA_NEMO_SUFFIX_CHAIN','0').lower() in ('1','true','on','yes')))
        strict_suffix=(self.draft and not calibrating and os.getenv('WIZZA_NEMO_SUFFIX_CHAIN',
                       'strict' if policy else '0')=='strict')
        suffix_lookup=NemoSuffixLookup(min_match=9 if strict_suffix else (4 if (getattr(self,'dmtp_active',False) and not self.draft) else 3)) if use_suffix or strict_suffix else None
        if suffix_lookup is not None:
            suffix_lookup.seed(ids)
        self.ttft=0.
        self.finish='length'
        while j<len(ids):
            if cancel and cancel.is_set():
                self.finish='cancelled'
                return
            if j==len(ids)-1 and reuse and has_snap and j>=16:
                if self._snap_tokens[0]!=ids[:j]:
                    self.check(self.lib.nc_snapshot(self.p,0))
                    self._snap_tokens[0]=list(ids[:j])
            # Prefer layer-first expert-sorted streaming prefill for large segments.
            # Leave the final prompt token for the LM head and never cross pos == 2048.
            spmax=getattr(self,'stream_prefill_max',0)
            if getattr(self,'has_stream_prefill',False) and spmax>=64:
                rem=len(ids)-1-j
                if j<2048:rem=min(rem,2048-j)
                if rem>=64:
                    pf_n=min(spmax,rem)
                    chunk=ids[j:j+pf_n]
                    batch=(c.c_int*pf_n)(*chunk)
                    got=self.lib.nc_prefill(self.p,batch,pf_n)
                    if got==pf_n:
                        committed.extend(chunk)
                        self.prefill_batches+=1
                        j+=pf_n
                        self.prefilled=j
                        refresh()
                        continue
                    elif got<0:
                        self.stream_prefill_max=0
            pmax=getattr(self,'prefill_max',width)
            chunk_n=1
            if pmax>1:
                for cand in (32,16,8,4):
                    if cand<=pmax and j+cand<len(ids) and not j<2048<j+cand:
                        chunk_n=cand
                        break
                if chunk_n==1 and width>1 and j+width<len(ids) and not j<2048<j+width:
                    chunk_n=width
            if chunk_n>1:
                chunk=ids[j:j+chunk_n]
                batch=(c.c_int*chunk_n)(*chunk)
                self.check(elib.nc_batch(ectx,batch,chunk_n,0,None,None))
                committed.extend(chunk)
                self.prefill_batches+=1
                j+=chunk_n
            else:
                tok=self.check(elib.nc_run(ectx,ids[j],int(j==len(ids)-1)))
                committed.append(ids[j])
                j+=1
            self.prefilled=j
            if j%32==0:refresh()
        refresh()
        if policy:policy.last=self.hits,self.lookups
        verifying=False
        window=self.current_window=self.window
        blocks=matches=offered=0
        self.windows=[0]*(self.max_draft+1)
        before_draft=0
        from_suffix=False
        cursor=0
        while True:
            if cancel and cancel.is_set():
                self.finish='cancelled'
                break
            if verifying:
                tok=winners[cursor]
                if sampled and not gpu_filter and not gpu_rank:logits=batch_logits[cursor]
            if sampled:
                done_gpu=False
                if gpu_rank:
                    if not verifying:
                        self.check(self.lib.nc_sample_rank(self.p,1,rank_ids.ctypes.data,rank_vals.ctypes.data))
                    ri=cursor if verifying else 0
                    vals=rank_vals[ri,:k+1]
                    if np.isfinite(vals).all() and (vals[:-1]>vals[1:]).all():
                        # Only the candidate search moved to the GPU.
                        # Keep row consumption on the accepted prefix only.
                        top=rank_ids[ri,:k].astype(np.intp)
                        a=np.exp((vals[:k].astype(float)-float(vals[0]))/temp)
                        a[(a.cumsum()-a)>=max(1e-8,p)*a.sum()]=0
                        if minimum>0:a[a<min(1,minimum)]=0
                        tok=int(rng.choice(top,p=a/a.sum()))
                        done_gpu=True
                    else:
                        self.check(self.lib.nc_logits_row(self.p,rows if verifying else 1,ri,logits.ctypes.data))
                if gpu_filter:
                    if not verifying:
                        self.check(self.lib.nc_sample_filter(
                            self.p,1,temp,minimum,int(p<1),
                            sf_counts.ctypes.data,sf_sums.ctypes.data,sf_ids.ctypes.data,sf_vals.ctypes.data))
                    r_idx=cursor if verifying else 0
                    cnt=int(sf_counts[r_idx])
                    if 0<cnt<=512:
                        cids=sf_ids[r_idx,:cnt]
                        cvals=sf_vals[r_idx,:cnt]
                        if k>1 and cnt>k:
                            order=np.lexsort((cids,-cvals))[:k]
                        elif p<1:
                            order=np.lexsort((cids,-cvals))
                        else:
                            order=np.argsort(cids)
                        cids=cids[order]; cvals=cvals[order]
                        vmax=float(cvals.max())
                        a=np.exp((cvals.astype(float)-vmax)/temp)
                        if p<1:a[(a.cumsum()-a)>=max(1e-8,p)*float(sf_sums[r_idx])]=0
                        a[a<min(1.,minimum)]=0
                        s_a=a.sum()
                        tok=int(rng.choice(cids,p=a/s_a)) if s_a>0 else int(cids[int(cvals.argmax())])
                        done_gpu=True
                    else:
                        self.check(self.lib.nc_logits_row(self.p,rows if verifying else 1,r_idx,logits.ctypes.data))
                if not done_gpu:
                    if not verifying and not gpu_filter and not gpu_rank:
                        self.check(self.lib.nc_logits(self.p,logits.ctypes.data))
                    if verifying and cursor in jobs:
                        top=jobs.pop(cursor).result()
                    else:
                        history=out[-repeat_n:] if penalties else None
                        top=_prepare_row(logits,history,penalty,freq,presence,k if temp>0 and k!=1 else 0)
                    if temp<=0 or k==1:tok=int(logits.argmax())
                    else:
                        if top is None and minimum>0 and p>=1:
                            vmax=float(logits.max())
                            top=np.flatnonzero(logits>=vmax+temp*math.log(minimum)-1e-4)
                            if len(top)==0:top=np.array([int(logits.argmax())])
                        if top is None:top=np.arange(len(logits))
                        if p<1:top=top[np.argsort(-logits[top])]
                        a=np.exp((logits[top].astype(float)-float(logits[top].max()))/temp)
                        if p<1:a[(a.cumsum()-a)>=max(1e-8,p)*a.sum()]=0
                        if minimum>0:a[a<min(1,minimum)]=0
                        tok=int(rng.choice(top,p=a/a.sum()))
            if not out:self.ttft=time.perf_counter()-start
            if verifying:
                match=cursor<count and proposed[cursor]==tok
                if match:
                    self.accepted+=1
                    if from_mtp:self.mtp_matched+=1
                cursor+=1
                # A mismatch commits only the inputs preceding it. A fully
                # matched block also supplies one ordinary target bonus token.
                if not match or cursor==rows:
                    if pacer and not from_suffix and (not match or not queued):
                        pacer.observe(n, self.accepted-before_draft)
                    if policy:t0=time.perf_counter()
                    self.check(elib.nc_commit(ectx,cursor))
                    if policy:
                        cost+=time.perf_counter()-t0
                        if not match or not queued:
                            policy.record(arm,self.accepted-before_draft,cost,from_suffix,cursor)
                    if not match:queued.clear()
                    committed.extend(batch_inputs[:cursor])
                    verifying=False
                    if self.adaptive and not self.confidence and window<=3 and count==window:
                        # Count only complete, unshortened blocks. Do not include
                        # network wait time or mutate the target sampler.
                        blocks+=1
                        matches+=cursor-1
                        offered+=count
                        if blocks==16:
                            ratio=matches/offered
                            if window>1 and ratio < (.35 if window==2 else .52):
                                window-=1
                            elif window<3 and ratio > (.60 if window==1 else .80):
                                window+=1
                            self.current_window=window
                            blocks=matches=offered=0
            elif pending:
                if pending.pop(0)==tok:self.accepted+=1
                else:pending.clear()
            if tok==2:
                if verifying:
                    self.check(elib.nc_commit(ectx,cursor))
                    committed.extend(batch_inputs[:cursor])
                    verifying=False
                self.finish='stop'
                break
            out.append(tok)
            if suffix_lookup is not None:
                suffix_lookup.append(tok)
            if len(out)%16==0:
                refresh()
                if policy:policy.cache(self.hits,self.lookups)
            yield tok
            if len(ids)+len(out)>=self.context or (limit is not None and len(out)>=limit):break
            if verifying:continue
            pos=len(ids)+len(out)-1
            if spec_on and not pending:
                room=min(2048 if pos<2048 else self.context,self.context)-pos
                if limit is not None:room=min(room,limit-len(out))
                if room<2:
                    committed.append(tok)
                    tok=self.check(elib.nc_run(ectx,tok,1))
                    continue
                if not queued:
                    before_draft=self.accepted
                    from_suffix=from_mtp=False
                    cost=0.
                    if suffix_lookup is not None and verify_max>=2 and not (policy and policy.cooldown):
                        suf=suffix_lookup.propose_after(tok,min(verify_max,room-1))
                        if len(suf)>=2:
                            n=len(suf)
                            self.current_window=n
                            self.windows[min(n,self.max_draft)]+=1
                            self.offered+=n
                            queued=list(suf)
                            from_suffix=True
                    if not queued and getattr(self,'dmtp_active',False) and not self.draft:
                        max_d=min(5,min(self.window,room-1))
                        n=self.check(self.lib.nc_dmtp_propose(self.p,tok,proposal,max_d))
                        from_mtp=True
                        self.mtp_tried+=n
                        self.current_window=n
                        self.windows[min(n,self.max_draft)]+=1
                        if not n:
                            committed.append(tok)
                            tok=direct_step(tok)
                            continue
                        self.offered+=n
                        queued=proposal[:n]
                    if not queued:
                        if pacer and not pacer.allow():
                            self.draft_paused+=1
                            committed.append(tok)
                            tok=direct_step(tok)
                            continue
                        propose=elib.nc_predict if self.confidence else elib.nc_propose
                        arm=policy.choose() if policy else window
                        if not arm:
                            self.draft_paused+=1
                            committed.append(tok)
                            tok=direct_step(tok)
                            continue
                        if policy:t0=time.perf_counter()
                        n=self.check(propose(ectx,tok,proposal,min(arm,room-1)))
                        if policy:cost=time.perf_counter()-t0
                        if (not n and getattr(self,'mtp',False) and verify_max>=2 and not calibrating):
                            # Always sample and verify using the original target. The sidecar
                            # supplies one candidate only when the DFlash prefix is empty.
                            proposal[0]=self.check(self.lib.nc_mtp(self.p,tok))
                            if policy:cost=time.perf_counter()-t0
                            from_mtp=True
                            self.mtp_tried+=1
                            n=1
                        if self.confidence:self.current_window=n
                        self.windows[n]+=1
                        if not n:
                            if pacer:pacer.observe(0,0)
                            if policy:
                                t0=time.perf_counter()
                                committed.append(tok)
                                tok=direct_step(tok)
                                policy.record(arm,0,cost+time.perf_counter()-t0)
                                continue
                            committed.append(tok)
                            tok=direct_step(tok)
                            continue
                        self.offered+=n
                        queued=proposal[:n]
                # Up to verify_max target rows (4 or 8) per single-pass transaction.
                # Discard the unverified tail on the first mismatch.
                vlim=verify_max if verify_max>=2 else 1
                proposed=queued[:vlim] if vlim>=2 else queued
                queued=queued[len(proposed):]
                count=len(proposed)
                rows=min(vlim,count+1)
                if (vlim>=rows and rows>=2 and pos+rows<=self.context and not pos<2048<pos+rows
                        and (limit is None or limit-len(out)>=rows)):
                    batch_inputs=[tok,*proposed[:rows-1]]
                    inputs=(c.c_int*rows)(*batch_inputs)
                    # A rejected prefix may leave unused CPU work. Finish it
                    # before reusing the same batch logits buffer.
                    for job in jobs.values():
                        if not job.cancel():job.result()
                    jobs.clear()
                    if policy:t0=time.perf_counter()
                    self.check(elib.nc_batch(ectx,inputs,rows,1,winners,
                                             batch_logits.ctypes.data if sampled and not gpu_filter and not gpu_rank else None))
                    if gpu_rank:
                        self.check(self.lib.nc_sample_rank(self.p,rows,rank_ids.ctypes.data,rank_vals.ctypes.data))
                    if gpu_filter:
                        self.check(self.lib.nc_sample_filter(
                            self.p,rows,temp,minimum,int(p<1),
                            sf_counts.ctypes.data,sf_sums.ctypes.data,sf_ids.ctypes.data,sf_vals.ctypes.data))
                    if parallel:
                        if self.workers is None:
                            from concurrent.futures import ThreadPoolExecutor
                            self.workers=ThreadPoolExecutor(self.worker_count,thread_name_prefix='nemo-topk')
                        # Row i can only be used after all i preceding draft
                        # tokens matched. Do not advance RNG on rejected rows.
                        for i in range(1,rows):
                            history=(out[-repeat_n:]+proposed[:i])[-repeat_n:] if penalties else None
                            jobs[i]=self.workers.submit(_prepare_row,batch_logits[i],history,penalty,freq,presence,k)
                    if policy:cost+=time.perf_counter()-t0
                    self.verify_batches+=1
                    verifying=True
                    cursor=0
                    continue
                pending=list(proposed[:count])
            committed.append(tok)
            tok=self.check(elib.nc_run(ectx,tok,1))
        if reuse and has_snap and self.finish!='cancelled' and not verifying and len(committed)>=16:
            if self.lib.nc_pos(self.p)==len(committed) and self._snap_tokens[1]!=committed:
                self.check(self.lib.nc_snapshot(self.p,1))
                self._snap_tokens[1]=committed
        refresh()
    def generate(self,text,effort='low'):
        ids=self.encode(text,effort)
        start=time.perf_counter()
        out=list(self.tokens(ids))
        elapsed=time.perf_counter()-start
        return dict(accepted=self.accepted,offered=self.offered,prompt_tokens=len(ids),output_tokens=len(out),
                    finish=self.finish,seconds=elapsed,decode=max(len(out)-1,0)/max(1e-9,elapsed-self.ttft),
                    ttft=self.ttft,text=self.t.decode(out))
