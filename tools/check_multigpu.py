"""CPU-only coverage of visibility, link probes and paired token/speed gates."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from check_autotune import ROOT, hardware, card, tune
import wizza_devices as devices
import wizza_multigpu as link


class TestLinks(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        for name in list(os.environ):
            if name.startswith("WIZZA_") or name == "CUDA_VISIBLE_DEVICES":
                del os.environ[name]
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.profile = ROOT / "config/wizza-qwen4-focus.json"
        self.cfg = json.loads(self.profile.read_bytes())
        self.hw = hardware(card(86,24,23,0), card(86,24,23,1), card(89,48,46,2))

    def plan(self, mask="0,1", need=26):
        self.cfg.setdefault("env", {})["CUDA_VISIBLE_DEVICES"] = mask
        return tune.auto_tune_config(self.cfg, self.root, self.profile, self.hw,
                                     hc_vram_need_gib=need, hc_ram_need_gib=35)

    def test_reverse_order_and_hidden(self):
        c, r = self.plan("1,0")
        self.assertEqual((r.primary_gpu_index, r.multi_gpu_indices), (1,[0]))
        self.assertEqual(c["env"]["CUDA_VISIBLE_DEVICES"], "1,0")
        self.assertNotIn("--gpu", c["args"])
        self.assertEqual(r.to_dict()["gpu_count"], 2)
        self.assertEqual(self.plan("0,1", 19)[1].multi_gpu_indices, [])
        self.assertEqual(self.plan("1")[1].primary_gpu_index, 1)
        self.assertEqual(len(self.hw.gpus), 3)

    def test_invalid(self):
        self.cfg["args"].extend(["--gpu", "2"])
        for mask in ("", "-1", "9", "1,1", "GPU-unknown", "0,9"):
            c,r = self.plan(mask)
            self.assertFalse(r.enabled)
            self.assertNotIn("--gpu", c["args"])
            self.assertNotIn("--expert-cache-device1", c["args"])

    def test_uuid(self):
        for i,g in enumerate(self.hw.gpus):
            g.uuid = "GPU-id"+str(i)
        with patch.object(devices.subprocess, "check_output", return_value=b'["GPU-id1","GPU-id0"]'):
            c,r = self.plan("GPU-id1,GPU-id0")
            self.assertEqual(r.multi_gpu_indices,[0])
            self.assertEqual(c["env"]["CUDA_VISIBLE_DEVICES"],"GPU-id1,GPU-id0")
        with patch.object(devices.subprocess, "check_output", side_effect=OSError):
            self.assertFalse(self.plan()[1].enabled)

    def test_manual(self):
        self.cfg["args"].extend(["--peer-device","1"])
        cfg,r = self.plan()
        self.assertNotIn("--expert-cache-device1", cfg["args"])
        self.assertNotIn("--remote-expert-opt", cfg["args"])

    def test_visible_universal_ordinals(self):
        cfg = {"engine_kind": "llamacpp", "args": ["-m", "test.gguf"],
               "env": {"CUDA_VISIBLE_DEVICES": "1,0"}}
        spec = tune.GgufModelSpec(Path("test.gguf"), total_gib=30, block_count=40)
        c, r = tune.auto_tune_config(cfg, self.root, hw=self.hw, model_spec=spec)
        self.assertEqual((r.primary_gpu_index, r.multi_gpu_indices), (1, [0]))
        self.assertEqual(tune._get_arg(c["args"], "-mg"), "0")
        self.assertEqual(len(tune._get_arg(c["args"], "-ts").split(",")), 2)

    def test_flash_and_opt_out(self):
        self.profile = ROOT / "config/wizza-qwen38-flashnext.json"
        self.cfg = json.loads(self.profile.read_bytes())
        c, r = self.plan("1,0", 39)
        self.assertEqual(r.multi_gpu_indices, [0])
        self.assertIn("--draft-model", c["args"])
        self.assertNotIn("--remote-expert-opt", link.peer_variant(c)["args"])
        with patch.dict(os.environ, {"WIZZA_CALIBRATION":"0"}), patch.object(devices, "nvlink") as probe:
            self.assertIs(link.tune(c, r, self.root, print), c)
            probe.assert_not_called()

    def test_many_gpus_keep_helpers(self):
        c, r = self.plan("2,0,1", 68)
        self.assertEqual(len(r.multi_gpu_indices), 2)
        self.assertIn("--expert-cache-device2", c["args"])
        with patch.object(devices, "nvlink") as probe:
            self.assertIs(link.tune(c, r, self.root, print), c)
            probe.assert_not_called()

    def test_native_confirmation(self):
        s = "wizza generate: peer GPU 1: 45 experts\nwizza prefill: peer GPU 1 computes its experts"
        self.assertTrue(link.direct_ready(s))
        self.assertFalse(link.direct_ready(s+" no P2P: through mapped host memory"))
        self.assertFalse(link.direct_ready(s.replace("45", "0")))
        self.assertFalse(link.direct_ready(""))

    def test_nvml(self):
        a,b = self.hw.gpus[:2]
        a.uuid,b.uuid = "GPU-first","GPU-second"
        with patch.object(devices.ct,"CDLL") as loader:
            lib=loader.return_value
            lib.nvmlInit_v2.return_value=0
            lib.nvmlDeviceGetHandleByUUID.return_value=0
            def active(h,i,state):
                state._obj.value=1
                return 0
            def ok(src,dst,cap,status):
                status._obj.value=0
                return 0
            lib.nvmlDeviceGetNvLinkState.side_effect=active
            lib.nvmlDeviceGetP2PStatus.side_effect=ok
            self.assertTrue(devices.nvlink(a,b))
            self.assertEqual(lib.nvmlDeviceGetP2PStatus.call_count,6)
            lib.nvmlDeviceGetP2PStatus.side_effect=lambda *a: 1
            self.assertFalse(devices.nvlink(a,b))

    def test_decisions(self):
        c,r = self.plan()
        saved = copy.deepcopy(c)
        with patch.object(devices,"nvlink",return_value=False):
            self.assertIs(link.tune(c,r,self.root,print), c)
        for mode in ("ok","mismatch","slow","prefill","error","reverse"):
            def trial(cfg,tok,log,seed,deadline):
                new = cfg.get("_require_p2p")
                if new and mode=="error":
                    raise RuntimeError("peer failed")
                slower = mode=="slow" or (seed==73 and mode=="reverse")
                return [dict(ms=(105 if slower else 90) if new else 100,
                             prefill_ms=11 if new and mode=="prefill" else 10,
                             digest=("b" if new and mode=="mismatch" else "a")*64) for _ in range(3)]
            with (patch.object(devices,"nvlink",return_value=True),
                  patch.object(link.bench,"_cache_path",return_value=self.root/mode),
                  patch("wizza_tokenizer.WizzaTokenizer"),
                  patch.object(link.bench,"measure",side_effect=trial) as m):
                new = link.tune(c,r,self.root,print)
                self.assertEqual(new is c, mode!="ok")
                self.assertEqual(c, saved)
                if mode=="ok":
                    self.assertNotIn("--expert-cache-device1", new["args"])
                    self.assertNotIn("--remote-expert-opt", new["args"])
                    self.assertIn("--peer-device", new["args"])
                    self.assertEqual(m.call_count,4)
                    self.assertEqual(link.tune(c,r,self.root,print),new)
                    self.assertEqual(m.call_count,4)
                    link.bench.record_load_failure(new,r)
                    self.assertIs(link.tune(c,r,self.root,print), c)
                self.assertGreaterEqual(m.call_count,2)


if __name__ == "__main__":
    unittest.main()
