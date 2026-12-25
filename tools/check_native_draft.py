"""CPU-only DF2P and native pair tests. Run check_mixed_cuda --all-pairs for CUDA."""
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import patch
import json
import os
import struct
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"server"), str(ROOT/"tools")]
import wizza_native_draft as d
import wizza_autopack as pack
import wizza_qwen4 as q4


def sample(ms=100, pre=20, slots=500, token="a"):
    return [dict(ms=ms, prefill_ms=pre, digest=token*64,
                 native=dict(fused=[40,40], slots=slots, kdown=False)) for _ in d.decode._PROBES]


def trial(kind="q4_0"):
    return ({"hidden":"2048", "taps":"1,3"},
            {"fc.weight":(kind,1,32),"norm.weight":("f32",32,1),
             "layers.0.self_attn.q_proj.weight":(kind,32,32),
             "layers.0.self_attn.k_proj.weight":(kind,32,32),
             "layers.0.self_attn.v_proj.weight":(kind,32,32),
             "candidate_selector.predecessor_codebook":("q4_0",32,32),
             "candidate_selector.successor_codebook":("q4_0",32,32)})


class TestDFlash(unittest.TestCase):
    def test_pairs(self):
        for width,down,count in [(2048,512,24389),(2560,640,13456)]:
            ids=set()
            for g in pack.SPLIT_ROLES:
                for u in pack.SPLIT_ROLES:
                    for t in pack.SPLIT_ROLES:
                        if down%pack.GGML_TYPES[t][1]:
                            continue
                        self.assertFalse(width%pack.GGML_TYPES[g][1] or width%pack.GGML_TYPES[u][1])
                        n=pack.gu_format(g,u,t)
                        self.assertGreaterEqual(n,0)
                        if n>=256:
                            a,b=divmod(n-256,64)
                            self.assertEqual((g,u),tuple(s+96 if 48<=s<=53 else s for s in [a,b]))
                        ids.add((n,t))
            self.assertEqual(len(ids),count)
        self.assertTrue(pack.side_scales(["blk.1.ffn_gate_exps.weight_scale"]))
        self.assertFalse(pack.side_scales(["blk.1.ffn_gate_exps.weight"]))

    def test_compiled_devices(self):
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES":"0"}):
            for cc in [61,75,80,86,87,89,90,100,101,103,120,121]:
                hw=Obj(gpus=[Obj(index=0,cc=cc),Obj(index=1,cc=61)])
                self.assertEqual(q4.rtx_visible(hw),cc in (75,86,87,89,120,121))
                self.assertEqual(q4.rtx_visible(hw,flash=True),cc!=61)
            os.environ["CUDA_VISIBLE_DEVICES"]=""
            self.assertFalse(q4.rtx_visible(hw,flash=True))

    def test_old_runner(self):
        with patch.object(q4,"pack_features",return_value={"split-gu-v1"}):
            for g,u,t in [(8,40,8),(8,8,40),(144,8,8),(12,13,40)]:
                self.assertFalse(q4._supports(Path("no.exe"),1,(pack.gu_format(g,u,t),t,2048,512)))

    def test_directory(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"draft.pack"
            good=b'cfg hidden 2048\nt fc.weight q4_0 1 32 0 18\nend\n'
            def save(data):
                p.write_bytes(struct.pack("<4sII",b"DF2P",1,len(data))+data+bytes(18))
                return d.read_index(p)
            self.assertEqual(save(good)[1]["fc.weight"],("q4_0",1,32))
            for bad in (good[:-5],good.replace(b'32',b'33'),good.replace(b'0 18',b'256 18'),
                        good.replace(b'18',b'32'),good.replace(b'q4_0',b'iq3_s'),good+good):
                self.assertRaises((KeyError,ValueError),save,bad)

    def test_family(self):
        self.assertEqual(d.compatible(trial(),trial()),"Q4")
        self.assertEqual(d.compatible(trial(),trial("q8_0")),"Q8")
        m=trial()
        m[1]["fc.weight"]=("q8_0",1,32)
        self.assertEqual(d.compatible(trial(),m),"Q4/Q8")
        m[0]["taps"]="3,4"
        self.assertRaises(ValueError,d.compatible,trial(),m)
        for key in trial()[1]:
            m=trial()
            k,r,c=m[1][key]
            m[1][key]=("bf16" if "codebook" in key else "q8_0",r,c)
            if key!="fc.weight":
                self.assertRaises(ValueError,d.compatible,trial(),m)
            m[1][key]=(k,r+1,c)
            self.assertRaises(ValueError,d.compatible,trial(),m)

    def test_regressions(self):
        ok=dict(stock=sample(),test=sample(95))
        self.assertEqual(d._choose([ok,ok],["test"]),"test")
        for row in ([],sample(105),sample(94,21),sample(90,slots=499),sample(90,token="b")):
            self.assertEqual(d._choose([ok,dict(stock=sample(),test=row)],["test"]),"stock")
        self.assertEqual(d._choose([ok],["test"]),"stock")

    def test_rtx(self):
        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ,{},clear=True):
            folder=Path(td)
            cfg=dict(exe="bin/wizza-engine-allbits.exe",args="--native model.gguf --pack pack --draft dflash2 --draft-model dflash2-q4.pack --mtp-draft-vocab head --draft-tap block-input --max-context 262144".split())
            for cc in (75,80,86,87,89,90,100,101,103,120,121,126):
                gpu=Obj(cc=cc,vram_free_mib=7200)
                report=Obj(enabled=True,primary_gpu_index=0,changes=[],warnings=[],drafter_label="Q4",hardware=Obj(device=lambda i:gpu))
                ok=dict(stock=sample(),test=sample(93))
                with patch.object(d,"fingerprint",return_value=d.FAMILY["wizza-engine"][2]), \
                     patch.object(d,"candidates",return_value={"test":(folder/"mixed.pack","Q4/Q8")}), \
                     patch.object(d,"_key",return_value=str(cc)),patch.object(d,"_calibrate",return_value=[ok,ok]) as probe:
                    def pick():
                        return d.tune(cfg,cfg,report,folder,lambda s: None)
                    selected=pick()
                    self.assertEqual(selected["_df2_quant"],"Q4/Q8")
                    self.assertEqual(d._arg(selected["args"],"--max-context"),"262144")
                    self.assertEqual(pick()["args"],selected["args"])
                    probe.assert_called_once()
                    d.failed(selected,report)
                    self.assertIs(pick(),cfg)
                    gpu.vram_free_mib=1200
                    self.assertIs(pick(),cfg)
                    self.assertFalse(report.warnings[:-1])


if __name__=="__main__":
    unittest.main()
