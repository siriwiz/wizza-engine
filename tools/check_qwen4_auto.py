"""Offline regression checks for Qwen4. No trained weights or GPU required."""
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import wizza_qwen4 as q


def tiny(path, tensors):
    h = bytearray(struct.pack('<4sIQQ', b'GGUF', 3, len(tensors), 0))
    for key, kind, shape in tensors:
        h.extend(struct.pack('<Q',len(key))+key.encode('ascii')+struct.pack('<IQQIQ',2,*shape,kind,0))
    path.write_bytes(h + bytes(-len(h)%32)+bytes(64))
    return path


class AutoTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_bit_exact_ple(self):
        chunks = np.arange(4096*20,dtype=np.uint8).reshape(-1,20)
        chunks[:,:4] = np.array([0,56,0,60],dtype=np.uint8)
        out = q._widen(chunks.tobytes())
        self.assertFalse(np.any(out[:,4:8]))
        np.testing.assert_array_equal(q.pack.dequantize_to_f32(chunks,'Q4_1',4096*32),
                                      q.pack.dequantize_to_f32(out,'Q5_1',4096*32))

    def test_q4_1_direct_requires_capability(self):
        from types import SimpleNamespace
        source = self.root / 'raw.gguf'
        folder = self.root / 'pack'
        source.write_bytes(bytes(range(80)))
        g = SimpleNamespace(data_start=0, metadata={})
        t = SimpleNamespace(type_name='Q4_1', dims=(128, 1), offset=0, nbytes=80)
        with patch.object(q, 'locate_ple', return_value=source), patch.object(q, '_table', return_value=(g, t)):
            self.assertEqual(q.prepare_ple(source, folder, direct_q4_1=True), source)
            self.assertFalse(folder.exists())
            legacy = q.prepare_ple(source, folder)
            self.assertEqual(legacy.name, 'auto-q5_1.ple')
            self.assertTrue(legacy.read_bytes().endswith(q._widen(source.read_bytes()).tobytes()))
            self.assertEqual(q.prepare_ple(source, folder, direct_q4_1=True), source)
            self.assertTrue(legacy.is_file())

    def test_views_require_complete_trunk(self):
        from types import SimpleNamespace
        a, b = self.root / 'first', self.root / 'second'
        main = SimpleNamespace(metadata={'qwen4exp.block_count': 41, 'qwen4exp.nextn_predict_layers': 1},
                               tensors=[SimpleNamespace(name='blk.40.nextn.eh_proj.weight')])
        other = SimpleNamespace(tensors=[SimpleNamespace(name=q.TABLE)])
        with patch.object(q.pack, 'resolve_shards', return_value=[a,b]), patch.object(q, 'header', side_effect={a:main,b:other}.get):
            self.assertTrue(q.view_source(a))
            other.tensors.append(SimpleNamespace(name='output_hc_up.weight'))
            self.assertFalse(q.view_source(a))
            other.tensors.pop()
            other.tensors.append(SimpleNamespace(name='blk.21.attn_qkv_gate.weight'))
            self.assertFalse(q.view_source(a))

    def test_only_target_shards(self):
        paths = [tiny(self.root / f'IQ3-{i:05d}-of-00003.gguf',[]) for i in (1,2,3)]
        tiny(self.root / 'unrelated.ple', [(q.TABLE,2,(128,160003584))])
        tiny(paths[2],[(q.TABLE,2,(128,160003584))])
        with self.assertRaisesRegex(ValueError, 'Truncated'):
            q.locate_ple(paths[0],strict=True)
        tiny(paths[1],[(q.TABLE,2,(128,160003584))])
        with self.assertRaisesRegex(ValueError, 'found 2'):
            q.locate_ple(paths[0],strict=True)

    def test_incompatible_drafter(self):
        p = self.root/'draft.pack'
        for taps, ok in [('5,15,25,35,45',False),('19,23,27,31,35',True)]:
            data = f'cfg hidden 2048\ncfg vocab 248320\ncfg taps {taps}\ncfg block 8\n'.encode()
            p.write_bytes(struct.pack('<4sII',b'DF2P',1,len(data))+data+b'data')
            self.assertEqual(q.valid_draft(p),ok)

    def test_seed_without_quant_folder(self):
        assets = q.shared_assets(self.root,bootstrap=True)
        self.assertTrue(q.valid_profile(assets['expert_profile']))
        self.assertFalse((self.root/'models'/q.FAMILY).exists())
        self.assertIsNone(assets['dflash2_path'])
        assets['expert_profile'].write_bytes(b'broken')
        self.assertIsNone(q.shared_assets(self.root)['expert_profile'])

    def test_same_family_different_tokenizer(self):
        (self.root / 'vocab.json').write_text('{"new":0}', encoding='utf8')
        self.assertFalse(q.compatible_vocab(self.root))

    def test_verified_calibration_import(self):
        import json
        import sys
        from types import SimpleNamespace
        with patch.object(sys, 'path', [str(Path(__file__).resolve().parents[1]/'server'), *sys.path]):
            import wizza_calibration as cal
        old = dict(args=['--pool-workers','8'], env={}, exe='engine')
        new = dict(args=['--pool-workers','8'], env={}, exe='engine')
        for flag, key in [('--draft-model','dflash2_path'), ('--expert-profile','expert_profile'),
                          ('--mtp-draft-vocab','draft_vocab')]:
            for recipe in (old, new):
                name = q.SHARED[key]
                if recipe is old and key == 'draft_vocab':
                    name = 'mtp-wizza-iq4nl/' + name
                prefix = 'models/' if recipe is old else 'models/_shared/'
                path = prefix + q.FAMILY + '/' + name
                recipe['args'].extend([flag,path])
                target = self.root / path
                target.parent.mkdir(exist_ok=True, parents=True)
                target.write_text(key)
        hw = SimpleNamespace(cpu_brand='test', logical_cores=24, physical_cores=12, ram_total_gib=64)
        gpu = SimpleNamespace(index=0, name='test', cc=89, vram_total_mib=12288, pcie_gen=4, pcie_width=16)
        def measurement():
            path = cal.cache_file(new, hw, gpu, self.root)
            cal._import_measurement(new, hw, gpu, self.root, path)
            return path
        prior = cal.cache_file(old, hw, gpu, self.root)
        cal.save_result(prior, (6, False), [{'workers':6}])
        self.assertEqual(json.loads(measurement().read_bytes())['workers'], 6)
        gpu.name = 'different'
        self.assertFalse(measurement().exists())
        gpu.name = 'test'
        (self.root / new['args'][-1]).write_text('other vocabulary')
        self.assertFalse(measurement().exists())

    def test_fused_trunk_requires_v2(self):
        from types import SimpleNamespace as Obj
        src = self.root / 'raw.gguf'
        src.touch()
        hw = Obj(gpus=[Obj(index=0, cc=89)])
        base = self.root / 'wizza-engine.exe'
        alt = self.root / 'wizza-engine-allbits.exe'
        alt.touch()
        g = Obj(metadata={'qwen4exp.block_count':40}, tensors=[Obj(name='blk.0.attn_qkv_gate.weight')])
        with (patch.object(q, 'expert_runtime', return_value=(base, '')),
              patch.object(q, 'expert_support', return_value=''),
              patch.object(q, 'header', return_value=g),
              patch.object(q, 'locate_ple', return_value=None),
              patch.object(q, 'pack_features', side_effect=lambda p: {'projection-views-v2' if p == alt else 'projection-views-v1'}),
              patch.dict(q.os.environ, {'CUDA_VISIBLE_DEVICES': '0'})):
            self.assertEqual(q.direct_runtime(self.root, src, hw)[0], alt)
            g.tensors.clear()
            self.assertEqual(q.direct_runtime(self.root, src, hw)[0], base)

    def test_direct_capabilities(self):
        from types import SimpleNamespace as Obj
        g = Obj(metadata={})
        for width in (128, 160):
            for kind in ("Q1_0", "Q2_0", "NVFP4", "MXFP4", "F8_E4M3", "F16", "F32"):
                t = Obj(type_name=kind, dims=(width, 2))
                self.assertFalse(q.can_map_ple(g, t, set(), []))
                self.assertEqual(q.can_map_ple(g, t, {"ple-native-v2"}, []),
                                 width == 128 or kind not in ("Q1_0", "Q2_0", "NVFP4"))
        with patch.dict(q.os.environ, {"CUDA_VISIBLE_DEVICES": "1"}):
            for cc in (75, 86, 89, 120):
                self.assertTrue(q.rtx_visible(Obj(gpus=[Obj(index=0,cc=61), Obj(index=1,cc=cc)])))
            self.assertFalse(q.rtx_visible(Obj(gpus=[Obj(index=0,cc=89), Obj(index=1,cc=61)])))

    def test_mixed_abi(self):
        import re
        src = Path(__file__).resolve().parents[1]/'native-v2/engine/include/wizza/mixed_gu.hpp'
        abi = {(int(g),int(u)): int(i) for i,g,u in re.findall(r'X[(](\d+),(\d+),(\d+)[)]',src.read_text())}
        self.assertEqual(abi, q.pack.MIXED_GU)
        self.assertEqual(len(set(abi.values())), 14)
        for (g,u),idx in abi.items():
            self.assertNotEqual(idx, q.pack.gu_format(u,g))
            self.assertEqual(idx, q.pack.gu_format(g,u))
            self.assertEqual(q.pack.gu_format(idx,idx), -1)
        self.assertEqual(q.pack.gu_format(23,23), 23)
        self.assertEqual(q.pack.gu_format(12,17), 256 + 12*64 + 17)
        ids = {q.pack.gu_format(g,u) for g in q.pack.SPLIT_ROLES for u in q.pack.SPLIT_ROLES}
        self.assertEqual(len(ids), len(q.pack.SPLIT_ROLES)**2)
        self.assertNotIn(-1, ids)
        self.assertEqual(len(ids), 841)
        self.assertEqual(q.pack.gu_format(144,8), 256 + 48*64 + 8)
        self.assertEqual(q.pack.gu_format(8,8,40), 256 + 8*64 + 8)
        for invalid in ((43,8),(8,43),(150,8),(999,999)):
            self.assertEqual(q.pack.gu_format(*invalid), -1)

    def test_mixed_runtime_probe(self):
        ext = '.exe' if q.os.name=='nt' else ''
        exe = self.root/'bin'/('wizza-engine'+ext)
        alt = exe.with_name('wizza-engine-mixed'+ext)
        exe.parent.mkdir()
        exe.touch()
        alt.touch()
        g = self.root/'anonymous.gguf'
        h = bytearray(struct.pack('<4sIQQ',b'GGUF',3,120,0))
        for layer in range(40):
            for kind in ('gate','up','down'):
                key = f'blk.{layer}.ffn_{kind}_exps.weight'.encode()
                shape = (512,2048,256) if kind=='down' else (2048,512,256)
                tid = 12 if layer==39 and kind=='up' else 13
                h.extend(struct.pack('<Q',len(key))+key+struct.pack('<IQQQIQ',3,*shape,tid,0))
        g.write_bytes(h+bytes(32))
        with patch.object(q,'_supports',side_effect=lambda e,m,t: e==alt or t[0]!=201):
            self.assertEqual(q.expert_runtime(self.root,g),(alt,''))
        with patch.object(q,'_supports',return_value=True):
            self.assertEqual(q.expert_runtime(self.root,g),(exe,''))
        with patch.object(q,'_supports',return_value=False):
            self.assertTrue(q.expert_runtime(self.root,g)[1])

    def test_all_layers_checked(self):
        g = self.root / 'mixed.gguf'
        exe = self.root/'bin'/('wizza-engine.exe' if q.os.name=='nt' else 'wizza-engine')
        exe.parent.mkdir()
        exe.touch()
        # Header-only GGUF, one mixed expert quant confined to the final layer.
        h = bytearray(struct.pack('<4sIQQ',b'GGUF',3,120,0))
        for layer in range(40):
            for kind in ('gate','up','down'):
                key = f'blk.{layer}.ffn_{kind}_exps.weight'.encode()
                shape = (512,2048,256) if kind=='down' else (2048,512,256)
                tid = 17 if layer == 39 else 21
                h.extend(struct.pack('<Q',len(key))+key+struct.pack('<IQQQIQ',3,*shape,tid,0))
        g.write_bytes(h+bytes(32))
        with patch.object(q,'_supports',side_effect=lambda e,m,t: t[0]!=17):
            self.assertIn('17/17',q.expert_support(self.root,g))


if __name__ == '__main__':
    unittest.main()
