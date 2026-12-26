"""Run from the repository or from a Windows/Linux runtime."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "server"), str(ROOT / "tools")]
import wizza_worker_tune as w
import wizza_autotune as tune


def result(speed=1):
    return dict(slots=3000, checks=[True]*len(w._CHECKS), free=12, rows=[
        dict(n=n, output=w._SAMPLE, digest='e'*64, prefill_ms=p*speed, decode_ms=1000*speed,
             graph_ms=g, stage_ms=.1) for n,p,g in [(40, 100, 0), (80, 180, 0), (16384, 5000, 50)]])


class WorkerTest(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        gpu=tune.GpuDeviceInfo(0,'Unknown',8,9,12288,10900)
        self.hw=tune.HardwareProfile(gpus=[gpu],ram_total_gib=64,ram_avail_gib=40)
        self.report=SimpleNamespace(enabled=True,multi_gpu_indices=[],hardware=self.hw,
                                    primary_gpu_index=0,changes=[],warnings=[])
        self.base=dict(exe='bin/wizza-engine-direct',_auto_ada=True,env={},
                       args=['--draft','dflash2','--native','a.gguf','--pack','pack',
                             '--max-context','262144','--ple-io','mmap'],
                       max_tokens=32000,reasoning_budget_tokens=4096,temperature=.6)
        self.alt=dict(self.base,exe='bin/wizza-engine-allbits')
        self.path=self.root/'worker-test.json'
        self.tests=[[result(),result(.93)] for _ in range(2)]
        for ctx in (patch.dict(os.environ,{},clear=True),
                    patch.object(w.tune,'_probe_ram',return_value=(64,40)),
                    patch.object(w,'verified_worker',side_effect=lambda *a,allbits: self.alt['exe'] if allbits else self.base['exe']),
                    patch.object(w,'_path',return_value=self.path)):
            ctx.start()
            self.addCleanup(ctx.stop)

    def select(self,cfg=None):
        cfg=cfg or self.base
        return w.select(cfg,cfg,self.report,self.root,lambda msg: None)

    def test_generations_and_modes(self):
        for cc in (75,86,87,89,120,121):
            self.hw.gpus[0].cc_major,self.hw.gpus[0].cc_minor=divmod(cc,10)
            for mode in ('auto','trial'):
                with self.subTest(cc=cc, mode=mode),patch.dict(os.environ,WIZZA_RTX_MODE=mode):
                    pair=w._pair(self.base,self.base,self.report,self.root)
                    if cc in (87,121):
                        self.assertIsNone(pair)  # shared-memory profiles
                    else:
                        self.assertEqual(pair,(self.base,self.alt))

    def test_promotion_preserves_request_policy_and_cache(self):
        original=copy.deepcopy(self.base)
        with patch.object(w,'_compare',return_value=self.tests) as run:
            self.assertEqual(self.select().config,self.alt)
            chosen=self.select()
            self.assertEqual(chosen.config,self.alt)
            self.assertEqual(run.call_count,1)
            self.assertEqual(chosen.restore(self.report,print),original)
            self.assertIsNone(chosen.fallback)
            self.assertEqual(self.select().config,original)
        self.assertEqual(self.base,original)

    def test_quality_and_timing_guards(self):
        for field,value in [('graph_ms',1332),('stage_ms',22.46),('decode_ms',1120),
                            ('decode_ms',float('nan')),('prefill_ms',6500),('digest','invalid'),
                            ('n',17), ('output',12)]:
            for i in range(3):
                a,b=result(),result(.9)
                b['rows'][i][field]=value
                self.assertFalse(w._decision([[a,b],[a,b]],16384)[0], (field,i))
        for k in range(len(w._CHECKS)):
            trials=copy.deepcopy(self.tests)
            trials[1][1]['checks'][k]=False
            self.assertFalse(w._decision(trials,16384)[0])

    def test_noise_and_different_valid_text(self):
        trials=copy.deepcopy(self.tests)
        trials[0][1]['rows'][0].update(digest='f'*64,prefill_ms=108,decode_ms=1020)
        self.assertTrue(w._decision(trials,16384)[0])
        trials[1][1]['rows'][-1]['decode_ms']=1199
        self.assertFalse(w._decision(trials,16384)[0])

    def test_exclude_lucky_pass_and_slow_prefill(self):
        trials=[[result(),result(.75)],[result(),result(1.04)]]
        self.assertFalse(w._decision(trials,16384)[0])
        trials=copy.deepcopy(self.tests)
        for _,b in trials:b['rows'][-1]['prefill_ms']=5450
        self.assertFalse(w._decision(trials,16384)[0])
        self.assertFalse(w._decision([[result(),result(.99)]]*2,16384)[0])

    def test_quality_checker(self):
        from unittest.mock import MagicMock
        engine,tok=MagicMock(),MagicMock()
        tok.encode.return_value=[]
        tok.render_chat_prompt.return_value=('',[1,2,3])
        engine.last_done=dict(prompt_tokens=3,finish='stop',reused=0)
        tok.decode.side_effect=['**B**\nExplanation','584','73','16','[2, 9, 14, 31]','A','140','74','16 extra','[2, 9, 14, true]']
        self.assertEqual(w._quality(engine,tok),[True]*len(w._CHECKS))
        self.assertEqual(w._quality(engine,tok),[False]*len(w._CHECKS))
        engine.last_done['reused']=2
        with self.assertRaises(ValueError):w._quality(engine,tok)

    def test_tied_speed_with_consistent_quality_difference(self):
        trials=[[result(),result()],[result(),result()]]
        trials[0][0]['checks'][1]=False
        self.assertFalse(w._decision(trials,16384)[0])
        trials[1][0]['checks'][1]=False
        self.assertTrue(w._decision(trials,16384)[0])

    def test_repeated_advantage_with_order_noise(self):
        trials=[[result(),result(1.05)],[result(),result(.97)]]
        for a,b in trials:a['checks'][0]=False
        self.assertTrue(w._decision(trials,16384)[0])
        trials[1][0]['checks'][:2]=[True,False]
        self.assertFalse(w._decision(trials,16384)[0])
        trials[1]=[result(),result(1.03)]
        trials[1][0]['checks'][0]=False
        self.assertFalse(w._decision(trials,16384)[0])

    def test_no_regression_per_reference_item(self):
        trials=copy.deepcopy(self.tests)
        for a,b in trials:
            a['checks'][0]=b['checks'][0]=False
        self.assertTrue(w._decision(trials,16384)[0])
        trials[1][1]['checks'][:2]=[True,False]
        self.assertFalse(w._decision(trials,16384)[0])
        trials[1][1]['checks'][:2]=trials[1][0]['checks'][:2]=[False,False]
        self.assertFalse(w._decision(trials,16384)[0])

    def test_explicit_quality_field_and_finish(self):
        from unittest.mock import MagicMock
        engine,tok=MagicMock(),MagicMock()
        tok.render_chat_prompt.return_value=('',[1])
        tok.encode.return_value=[2]
        engine.last_done=dict(prompt_tokens=2,finish='stop',reused=0)
        tok.decode.side_effect=['C\\nActually B', '**584**', '173', '16x', '[2,9,14,31] extra']
        self.assertEqual(w._quality(engine,tok),[False,True,False,False,False])
        engine.last_done['finish']='length'
        tok.decode.side_effect=[answer for _,answer in w._CHECKS]
        self.assertFalse(any(w._quality(engine,tok)))

    def test_flash_uses_native_answer_template(self):
        from unittest.mock import MagicMock
        engine,tok=MagicMock(),MagicMock()
        tok.render_chat_prompt.return_value=('',[1,2])
        engine.last_done=dict(prompt_tokens=2,finish='stop',reused=0)
        tok.decode.side_effect=[answer for _,answer in w._CHECKS]
        self.assertTrue(all(w._quality(engine,tok,answer_field=False)))
        tok.encode.assert_not_called()
        for call in engine.generate.call_args_list:
            self.assertEqual(call.args[0],[1,2])

    def test_missing_worker_or_corrupt_cache(self):
        for field in ('checks','rows','slots','free'):
            trials=copy.deepcopy(self.tests)
            del trials[0][1][field]
            self.path.write_text(json.dumps(dict(key=self.path.stem,trials=trials)))
            self.assertEqual(self.select().config,self.base)
        self.assertTrue(self.report.warnings)

    def test_reverse_order_required(self):
        for runs in (self.tests[:1], [self.tests[0],[result(),result(1.2)]]):
            self.path.unlink(missing_ok=True)
            with patch.object(w,'_compare',return_value=runs):
                self.assertEqual(self.select(self.alt).config,self.base)

    def test_skip(self):
        for key,value in [('WIZZA_RTX_MODE','consistent'),('WIZZA_RTX_MODE','off'),
                          ('WIZZA_CALIBRATION','0'),('WIZZA_WORKER_TUNE','0')]:
            with patch.dict(os.environ,{key:value}):
                self.assertIs(self.select().config,self.base)
        with patch.object(w,'verified_worker',return_value=None):
            self.assertIs(self.select(self.alt).config,self.alt)
        self.report.multi_gpu_indices=[0,1]
        self.assertIs(self.select(self.alt).config,self.alt)

    def test_memory(self):
        with patch.object(w,'_compare') as run:
            self.hw.ram_avail_gib=5.5
            self.assertEqual(self.select(self.alt).config,self.base)
            self.hw.ram_avail_gib=37
            self.alt['_flash_layout']=dict(expert_bytes=33*2**30)
            self.assertEqual(self.select(self.alt).config['exe'],self.base['exe'])
            run.assert_not_called()
        b=result(.9)
        b['free']=.5
        self.assertFalse(w._decision([[result(),b]]*2,16384)[0])

    def test_fail_closed(self):
        with patch.object(w,'_compare',side_effect=TimeoutError()):
            self.assertEqual(self.select(self.alt).config,self.base)
        for obj in ({'key':'unrelated','trials':self.tests}, {'key':self.path.stem,'trials':[[],[]]}):
            self.path.write_text(json.dumps(obj))
            self.assertEqual(self.select(self.alt).config,self.base)

    def test_real_order_and_early_exit(self):
        import wizza_tokenizer
        self.base['tokenizer']='tok'
        pair=(self.base, self.alt)
        def run(fast):
            order=[]
            def measure(cfg,*args):
                order.append(cfg['exe'])
                return result(fast if cfg is self.alt else 1)
            with patch.object(wizza_tokenizer,'WizzaTokenizer'), patch.object(w,'_prompts'), \
                    patch.object(w,'_measure',side_effect=measure):
                trials=w._compare(pair,self.root,16384,lambda s: None)
                return order,len(trials)
        a,b=self.base['exe'],self.alt['exe']
        self.assertEqual(run(.9),([a,b,b,a],2))
        self.assertEqual(run(1.25),([a,b],1))

    def test_controller_skips_manual_or_target_only(self):
        for cfg in (dict(self.base,_auto_ada=False),dict(self.base,args=['--spec','2']),
                    dict(self.base,exe='bin/user-worker')):
            self.assertIs(self.select(cfg).config,cfg)

    def test_flash_direct_io_with_room_and_cache_expiry(self):
        self.base['exe']='bin/wizza-flashnext'
        self.alt['exe']='bin/wizza-flashnext-allbits'
        self.base['_flash_layout']=dict(expert_bytes=33*2**30)
        tune._set_arg(self.base['args'],'--ple-io','direct')
        with patch.object(w,'_compare',return_value=self.tests) as run:
            self.assertEqual(self.select().config['exe'],self.alt['exe'])
            os.utime(self.path,(1,1))
            self.assertEqual(self.select().config['exe'],self.alt['exe'])
            self.assertEqual(run.call_count,2)

    def test_streaming_and_stage(self):
        args=self.base['args']+['--kv-resident','32768']
        self.assertEqual(w._length(args),102897)
        tune._set_arg(args,'--max-context','8192')
        self.assertLess(w._length(args)+w._SAMPLE,8192)
        self.assertEqual(w._timing('captured the 2-token window (sync no error) in 12.5 ms\n+ stage 0.08)'),
                         dict(graph_ms=12.5,stage_ms=.08))
        with self.assertRaises(ValueError):
            w._timing('incomplete')

if __name__=='__main__':
    unittest.main()
