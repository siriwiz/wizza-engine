"""Synthetic RTX Focus planner checks, including a damaged index and opt-outs."""
import os
import struct
import sys
import tempfile
import unittest
import json
from pathlib import Path
from unittest.mock import patch
from check_autotune import card, hardware, ROOT, tune


class RTX(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.cfg = json.loads((ROOT / "config/wizza-qwen4-focus.json").read_text("utf-8-sig"))
        self.args = self.cfg["args"]
        self.pack = self.root / "models/test/pack"
        self.pack.mkdir(parents=True)
        tune._set_arg(self.args, "--pack", "models/test/pack")
        self.index = self.pack / "native_experts.txt"
        self.index.write_text("# n_expert 256, total 20489175040\n" + "\n".join(
            f"{i} 13 14 {i*2301952*256} 2301952 0 1 2" if i < 10 else
            f"{i} 12 13 {(10*2301952+(i-10)*1900544)*256} 1900544 0 1 2"
            for i in range(40)))
        self.profile = self.pack / "profile.bin"
        self.profile.write_bytes(struct.pack("<4s5I", b"STRP", 1, 40, 256, 10240, 10240) +
                                 b"".join(struct.pack("<HH", (n%4)*10 + (n%40)//4, n//40) for n in range(10240)))
        tune._set_arg(self.args, "--expert-profile", str(self.profile))
        clean = patch.dict(os.environ, {k:v for k,v in os.environ.items()
                                         if not k.startswith(("WIZZA_", "CUDA_VISIBLE"))}, clear=True)
        clean.start()
        self.addCleanup(clean.stop)

    def plan(self, cc=89, size=12, name="NVIDIA GeForce RTX", **kw):
        gpu = card(cc=cc, size=size)
        gpu.name = name
        return tune.auto_tune_config(self.cfg, self.root, hw=hardware(gpu), **kw)[0]

    def test_matrix(self):
        for cc in (75, 86, 89, 120):
            for size in (6, 8, 12, 16, 24, 32, 48):
                with self.subTest(cc=cc, size=size):
                    original = self.plan(cc, size, name="synthetic")
                    tuned = self.plan(cc, size)
                    self.assertEqual(tuned["args"],original["args"])
                    self.assertEqual(tuned["exe"],original["exe"])
                    if "--draft" in tuned["args"] and "dflash2" in tuned["args"]:
                        self.assertEqual(tuned["env"].get("WIZZA_RTX_EXPERT_TUNE"), "1")
                    self.assertNotIn("WIZZA_DETERMINISTIC",tuned["env"])

    def test_consistency(self):
        os.environ["WIZZA_RTX_MODE"] = "consistent"
        for cc in (75, 86, 89, 120):
            cfg=self.plan(cc)
            self.assertEqual(tune._get_arg(cfg["args"],"--pcie-frac"), "1")
            self.assertEqual(cfg["env"]["WIZZA_DETERMINISTIC"],"1")
            self.assertEqual(cfg["env"]["WIZZA_PREFILL_CPU_SHARE"],"0")
            self.assertEqual(cfg["env"]["WIZZA_ADAPT_FETCH"],"0")
            self.assertEqual(tune._get_arg(cfg["args"],"--expert-cache"), str((5120<<20)//2301952))
        tune._set_arg(self.args, "--expert-cache", "1600")
        cfg = {"args":self.args, "env":{}, "exe":self.cfg["exe"]}
        gpu=card()
        gpu.name="NVIDIA RTX"
        tune._set_arg(self.args, "--draft", "dflash2")
        tune._rtx_plan(cfg,gpu,self.root,[],[],True)
        self.assertEqual(tune._get_arg(cfg["args"],"--expert-cache"),"1600")

    def test_bypass(self):
        self.assertNotIn("WIZZA_RTX_EXPERT_TUNE", self.plan(use_calibration=False)["env"])
        self.assertNotIn("WIZZA_RTX_EXPERT_TUNE", self.plan(80,40,"NVIDIA A100")["env"])
        for k,v in (("WIZZA_EXP_MODE","8"), ("WIZZA_RTX_MODE","off"), ("WIZZA_CALIBRATION","0")):
            with patch.dict(os.environ, {k:v}):
                self.assertNotIn("WIZZA_RTX_EXPERT_TUNE", self.plan()["env"])

    def test_mixed_profile(self):
        # 3 large and 9 small slots fit within 11 max-size units.
        self.assertEqual(tune.mixed_capacity(self.pack, self.profile, 11*2301952),
                         (11, 12, 3*2301952 + 9*1900544))
        self.assertLess(tune.mixed_capacity(self.pack, self.profile, 11*2301952, 1<<20)[1], 12)
        data = self.profile.read_bytes()
        for broken in (data[:-1], data[:24]+data[28:32]+data[28:], data[:24]+bytes([99,0,0,0])+data[28:]):
            self.profile.write_bytes(broken)
            self.assertIsNone(tune.mixed_capacity(self.pack, self.profile, 10<<20))
            with patch.dict(os.environ, {"WIZZA_RTX_MODE":"consistent"}):
                self.assertEqual(tune._get_arg(self.plan()["args"], "--expert-cache"), "auto")

    def test_partial_profile(self):
        data = self.profile.read_bytes()
        self.profile.write_bytes(data[:20] + struct.pack("<I", 2) + data[24:32])
        self.assertEqual(tune.mixed_capacity(self.pack, self.profile, 12<<20),
                         (2, 2, 2301952 + 1900544))
        self.profile.write_bytes(data[:16] + struct.pack("<II", 1, 2) + data[24:32])
        self.assertIsNone(tune.mixed_capacity(self.pack, self.profile, 12<<20))

    def test_kernel_controls(self):
        for arch in (75, 86, 89, 120):
            cfg = self.plan(arch, name="anonymous")
            self.assertEqual(cfg["env"].get("WIZZA_KDOWN") == "1", arch >= 80)
            with patch.dict(os.environ, {"WIZZA_KDOWN":"0"}):
                self.assertNotEqual(self.plan(arch)["env"].get("WIZZA_KDOWN"), "1")

    def test_sizes(self):
        self.assertEqual(tune._qwen4_expert_bytes(self.pack),20489175040)
        for bad in ("# invalid\n", self.index.read_text().replace("13 14 0 ","13 14 1 "), self.index.read_text()[:-35]):
            self.index.write_text(bad)
            self.assertEqual(tune._qwen4_expert_bytes(self.pack),0)
            self.assertNotIn("WIZZA_RTX_EXPERT_TUNE", self.plan()["env"])

    def test_split_pack(self):
        for name, size in [("first.gguf", 128 << 20), ("dense.bin", 2048),
                           ("native_projections.bin", 131072)]:
            with (self.pack / name).open("wb") as fd:
                fd.truncate(size)
        tune._set_arg(self.args, "--native", str(self.pack / "first.gguf"))
        tune._set_arg(self.args, "--native-dense-gguf", str(self.pack / "native_projections.bin"))
        vram, _ = tune._measure_hypercore_sizes(self.args, self.root)
        self.assertEqual(vram, round(3+(20489175040+2048+131072)/2**30, 2))
        self.index.write_text("bad")
        self.assertEqual(tune._measure_hypercore_sizes(self.args, self.root)[0], 3.13)

    def test_trial(self):
        os.environ["WIZZA_RTX_MODE"]="trial"
        self.assertEqual(self.plan()["exe"], self.cfg["exe"])
        path=self.root / self.cfg["exe"]
        side=path.with_name("wizza-engine-rtx"+path.suffix)
        side.parent.mkdir(parents=True)
        side.touch()
        # A stale development file cannot override the selected pack runtime.
        plan = self.plan()
        self.assertEqual(plan["exe"], self.cfg["exe"])
        self.assertEqual(plan["env"].get("WIZZA_RTX_EXPERT_TUNE"), "1")
        native = self.root / "test.gguf"
        native.touch()
        tune._set_arg(self.args, "--native", str(native))
        with patch("wizza_router.verified_allbits", return_value="bin/wizza-engine-allbits"):
            self.assertEqual(self.plan()["exe"], self.cfg["exe"])  # Decision deferred until the paired probe


if __name__ == "__main__":
    unittest.main()
