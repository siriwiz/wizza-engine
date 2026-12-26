"""Offline Muse pairing and worker selection regression checks. No model downloads."""
from dataclasses import replace
from itertools import product
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
import wizza_autotune as tune
import wizza_dense_rtx as rtx
import wizza_dflash_match as match
from wizza_dense_cache import NATIVE_TYPES

TARGET = tune.GgufModelSpec(Path("target.gguf"), arch="muse-glimmer", name="Muse Glimmer 1.5 30B",
    block_count=52, embedding_length=6656, head_count=52, context_length=262144,
    head_count_kv_per_layer=[4]*52, swa_mask=[False]*52, vocab_size=202048, token_embd_gib=.5)
DRAFT = tune.GgufModelSpec(Path("draft.gguf"), arch="dflash", is_dflash_draft=True,
    name="DFlash2-Muse-Glimmer-1.5-30B", context_length=262144, draft_block_size=16, draft_layers=(2,14,26,38,50),
    selector_prev=(256,202048), selector_next=(256,202048), selector_rank=256,
    selector_top_k=16, draft_fc=(33280,6656), total_gib=.5, block_count=5,
    head_count_kv_per_layer=[1]*5, swa_mask=[False]*5, embedding_length=6656)
CFG = dict(engine_kind="llamacpp", family=TARGET.arch, muse_context=65536,
    exe="bin/wizza-gguf.exe", args=["-m", str(TARGET.path), "-md", str(DRAFT.path),
    "-c", "65536", "-np", "1", "-ngld", "99", "--spec-type", "draft-dflash2",
    "--spec-draft-sampling", "probabilistic", "--spec-draft-n-max","15", "--spec-draft-n-ubatch","16"])
FORMATS = dict(rtx.TYPES)
FORMATS.update({0:"F32",1:"F16",29:"IQ1_M",30:"BF16",34:"TQ1_0",35:"TQ2_0",43:"FP8",143:"PTQ1_0"})

def gpu(cc, index=0):
    size = {75:16,86:24,89:12,120:32}[cc]
    return tune.GpuDeviceInfo(index, "anonymous", *divmod(cc,10), size*1024, (size-1)*1024,
                              uuid=f"GPU-{index}-{cc}")

def hardware(*gpus):
    return tune.HardwareProfile(gpus=list(gpus), ram_total_gib=192, ram_avail_gib=168, logical_cores=16)

def matrix(root):
    assert NATIVE_TYPES == set(rtx.TYPES) and set(FORMATS) == NATIVE_TYPES | rtx.PLAIN
    for change in (dict(selector_top_k=0), dict(selector_prev=(256,202049)), dict(draft_layers=(52,)),
                   dict(embedding_length=4096), dict(draft_block_size=0), dict(name="Other"), dict(expert_count=2)):
        assert not match.compatible(TARGET, replace(DRAFT, **change))
    kept = dropped = 0
    for cc, a, b in product(rtx.TARGETS, FORMATS, FORMATS):
        target = replace(TARGET, name=TARGET.name+"-UD-"+FORMATS[a], dense_types=(a,),
                         total_gib=(6.,10.,14.,22.,33.,60.)[a%6])
        draft = replace(DRAFT, name=DRAFT.name+"-"+FORMATS[b], dense_types=(b,), total_gib=.5+b%6*.25)
        assert match.compatible(target, draft), (target.name, draft.name)
        plan, rep = tune.auto_tune_config(CFG, root, hw=hardware(gpu(cc)), model_spec=target, draft_spec=draft)
        args = plan["args"]
        get = lambda name: tune._get_arg(args,name)
        assert get("-m")==str(TARGET.path) and get("-c")=="65536", args
        assert get("-ctk")==get("-ctv")==("bf16" if cc>=80 else "f16"), args
        if "-md" in args:
            assert get("-md")==str(DRAFT.path) and get("-ctkd")==get("-ctk")
            assert get("--spec-draft-sampling")=="probabilistic"
            kept += 1
        else:
            assert "--spec-draft-sampling" not in args
            dropped += 1
        with patch.object(tune, "inspect_gguf_spec", return_value=draft), \
             patch.object(rtx, "qualify", side_effect=lambda f,r,g,t,k,n:t):
            # Exercise both types even on machines where a large model would spill.
            worker = rtx.device_plan(root,root,CFG,rep,target,print)
            assert worker["env"]["WIZZA_DENSE_TYPE_MASK"] == rtx.mask({a,b} & NATIVE_TYPES)
    assert kept and dropped
    print(f"{len(FORMATS)**2} ordered pairs x {len(rtx.TARGETS)} SMs: {kept} with draft, {dropped} target-only")

def dual(root):
    for x, y in product(rtx.TARGETS, repeat=2):
        g,h = gpu(x,0),gpu(y,1)
        report = SimpleNamespace(hardware=hardware(g,h),primary_gpu_index=1,multi_gpu_indices=[0],changes=[])
        cfg = dict(CFG,args=CFG["args"]+["-sm","layer","-mg","1","-ts","0.3,0.7"])
        with patch.object(tune, "inspect_gguf_spec", return_value=replace(DRAFT,dense_types=(2,))), \
             patch.object(rtx, "qualify",side_effect=[{2,12},{2,17}]):
            worker = rtx.device_plan(root,root,cfg,report,replace(TARGET,dense_types=(12,17,21)),print)
        assert worker["env"]["CUDA_VISIBLE_DEVICES"] == g.uuid+","+h.uuid
        assert worker["env"]["WIZZA_DENSE_TYPE_MASK"] == rtx.mask({2})
        assert worker["args"] == cfg["args"]
    print("16 ordered dual-GPU masks and splits passed")

def isolated_failure(root):
    report = SimpleNamespace(hardware=hardware(gpu(75)),primary_gpu_index=0,multi_gpu_indices=[],changes=[])
    with patch.object(tune, "inspect_gguf_spec", return_value=replace(DRAFT,dense_types=(2,))), \
         patch.object(rtx, "qualify",side_effect=[ValueError("mixed"),{2},ValueError("failed")]):
        worker = rtx.device_plan(root,root,CFG,report,replace(TARGET,dense_types=(12,)),lambda message:None)
        assert worker["env"]["WIZZA_DENSE_TYPE_MASK"] == rtx.mask({2})


def candidates(root):
    target = replace(TARGET, path=root/"target.gguf", total_gib=6.)
    big = replace(DRAFT, path=root/"draft.gguf", total_gib=28.)
    small = replace(DRAFT, path=root/"small.gguf", total_gib=.5, draft_block_size=8)
    short = replace(DRAFT, path=root/"short.gguf", total_gib=.25, context_length=8192)
    wrong = replace(DRAFT, path=root/"wrong.gguf", total_gib=.1, name="Other")
    specs = {s.path:s for s in (target,big,small,short,wrong)}
    for path in specs:
        path.touch()
    with patch.object(tune,"inspect_gguf_spec",side_effect=specs.__getitem__), \
         patch.object(match,"inspect_gguf_spec",side_effect=specs.__getitem__):
        assert match.find_dflash2(target.path,root) is None
        assert match.find_dflash2(target.path,root,available_gib=40,context=65536)==big.path
        assert match.find_dflash2(target.path,root,available_gib=6,context=65536)==small.path
        cfg = dict(CFG, muse_auto_draft=str(big.path))
        plan,_=tune.auto_tune_config(cfg,root,hw=hardware(gpu(120)),model_spec=target,draft_spec=big)
        assert tune._get_arg(plan["args"],"-md")==str(small.path), plan["args"]
        assert tune._get_arg(plan["args"],"--spec-draft-n-ubatch")=="8"
        plan,_=tune.auto_tune_config(CFG,root,hw=hardware(gpu(120)),model_spec=target,draft_spec=big)
        assert str(small.path) not in plan["args"]


def calibration():
    a = ("a"*64, {2:{(1,0):10,(32,0):10}})
    b = ("a"*64, {2:{(1,0):8,(32,0):9}})
    assert rtx._winner(rtx._compare([a,b,b,a],{2}),{2})=={2}
    for bad in ((11,7),(7,11),(10,10)):
        c = ("a"*64, {2:{(1,0):bad[0],(32,0):bad[1]}})
        assert not rtx._winner(rtx._compare([a,c,c,a],{2}),{2})
    try:
        rtx._compare([a,b,b,("b"*64,a[1])],{2})
    except ValueError:
        return
    raise AssertionError("accepted a digest mismatch")

if __name__=="__main__":
    with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, WIZZA_AUTOTUNE="1"):
        os.environ.pop("CUDA_VISIBLE_DEVICES",None)
        root = Path(tmp).resolve()
        (root/"manifest.json").write_text("{}")
        matrix(root)
        dual(root)
        isolated_failure(root)
        candidates(root)
        calibration()
