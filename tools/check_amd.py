"""Run with python tools/check_amd.py. Fake sysfs trees: no GPU, ROCm or model files required."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
import wizza_amd as amd
import wizza_autotune as tune
import wizza_calibration as bench
from wizza_engine import WizzaEngineBridge, WizzaNvml

VRAM = 17095983104
DGPU = dict(gfx=120001, vram=VRAM, device="0x7550", revision="0xc0", apu=False)
IGPU = dict(gfx=100306, vram=536870912, device="0x13c0", revision="0xc6", apu=True)
CUDA_TUNING = (
    "WIZZA_SM89_PERF", "WIZZA_GDN_TC", "WIZZA_GDN_TC_NP", "WIZZA_PF_FUSED", "WIZZA_PF_FUSED_KQ",
    "WIZZA_PF_HC_REGION", "WIZZA_KDOWN", "WIZZA_SELECT_TWO_PASS", "WIZZA_QFUSE", "WIZZA_QIL",
    "WIZZA_LFUSE", "WIZZA_MEGAKERNEL", "WIZZA_FUSE_HITS", "WIZZA_FUSE_WAIT", "WIZZA_DEV_HITS_OVERLAP",
    "WIZZA_ROUTE_WIN", "WIZZA_VERIFY_ASYNC_LAUNCH", "WIZZA_L2_PF", "WIZZA_FUSED_PICK",
    "WIZZA_DF2_GEMM_TC", "WIZZA_DF2_HEAD_Q4", "WIZZA_DF2_EARLY_LAUNCH", "WIZZA_MTP_PRIORITY",
)
PRESETS = [ROOT / f"config/wizza-qwen4-{n}.json" for n in ("focus", "hyper", "lossless", "turbo")]
PRESETS.append(ROOT / "config/wizza-qwen38-flashnext.json")


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{text}\n")


def sysfs(root, *gpus):
    """KFD node 0 is the CPU; the given GPUs follow in KFD order."""
    nodes = root / "class/kfd/kfd/topology/nodes"
    write(nodes / "0/properties", "cpu_cores_count 12\nsimd_count 0\ngfx_target_version 0")
    for i, gpu in enumerate(gpus):
        write(nodes / f"{i + 1}/properties",
              f"cpu_cores_count 0\nsimd_count 64\ngfx_target_version {gpu['gfx']}\ndrm_render_minor {128 + i}")
        dev = root / f"class/drm/card{i}/device"
        (dev / f"drm/renderD{128 + i}").mkdir(parents=True)
        for name, value in (("device", gpu["device"]), ("revision", gpu["revision"]),
                            ("mem_info_vram_total", gpu["vram"]), ("mem_info_vram_used", 1073741824),
                            ("gpu_busy_percent", 14), ("current_link_speed", "16.0 GT/s PCIe"),
                            ("max_link_speed", "32.0 GT/s PCIe"), ("current_link_width", 16),
                            ("max_link_width", 16)):
            write(dev / name, value)
        hwmon = dev / f"hwmon/hwmon{i}"
        write(hwmon / "temp1_input", 40000)
        if gpu["apu"]:
            write(hwmon / "in1_input", 1000)
            write(hwmon / "power1_input", 87000000)
        else:
            write(hwmon / "power1_average", 46000000)
            write(hwmon / "power1_cap", 330000000)
    return root


class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        for k in list(os.environ):
            if k.startswith("WIZZA_") or k.endswith("_VISIBLE_DEVICES"):
                del os.environ[k]

    def probe(self, *gpus, nvidia=()):
        fake = sysfs(self.root / "sys", *gpus)
        with patch.object(amd, "SYSFS", fake), patch.object(tune, "_probe_nvidia_gpus", return_value=list(nvidia)), \
                patch.object(tune.sys, "platform", "linux"), patch.object(tune, "_probe_ram", return_value=(64.0, 46.0)), \
                patch.object(tune, "_probe_cpu", return_value=("test CPU", 12, False)):
            return tune.probe_hardware(self.root, ["bin"])

    def plan(self, hw, profile=PRESETS[0], raw=None):
        raw = raw or json.loads(profile.read_text("utf-8-sig"))
        return tune.auto_tune_config(raw, self.root, profile, hw, hc_vram_need_gib=27, hc_ram_need_gib=35)


class Probe(Base):
    def test_pcie_link_is_the_slowest_hop_to_the_root_port(self):
        root = sysfs(self.root / "sys", DGPU)
        device, port = root / "class/drm/card0/device", root / "devices/port"
        port.mkdir(parents=True)
        device.rename(port / "gpu")
        device.symlink_to(port / "gpu")
        for name, value in (("current_link_speed", "8.0 GT/s PCIe"), ("max_link_speed", "16.0 GT/s PCIe"),
                            ("current_link_width", 8), ("max_link_width", 8)):
            write(port / name, value)
        gpu = amd.probe_amd_gpus(root)[0]
        self.assertEqual((gpu["pcie_gen"], gpu["pcie_width"]), (4, 8))
        read = amd.WizzaAmdTelemetry(0, root).read()
        self.assertEqual((read["pcie_gen"], read["pcie_gen_max"], read["pcie_width"]), (3, 4, 8))

    def test_discrete_only_with_hip_index_in_either_order(self):
        for i, (order, index) in enumerate((((DGPU, IGPU), 0), ((IGPU, DGPU), 1))):
            self.root = self.root / str(i)
            hw = self.probe(*order)
            self.assertEqual([g.index for g in hw.gpus], [index])
            g = hw.gpus[0]
            self.assertEqual((g.arch, g.name), ("gfx1201", "AMD Radeon gfx1201 [7550:c0]"))
            self.assertEqual((g.vram_total_mib, g.vram_free_mib), (VRAM // 1048576, (VRAM - 1073741824) // 1048576))
            self.assertEqual((g.cc, g.pcie_gen, g.pcie_width, g.arch_label), (0, 5, 16, "AMD (gfx1201)"))
            self.assertEqual((hw.cuda_lib_dirs, hw.cuda_source), ([], "ROCm"))

    def test_igpu_only_and_no_gpu(self):
        self.assertEqual(self.probe(IGPU).gpus, [])
        self.assertEqual(amd.probe_amd_gpus(self.root / "absent"), [])

    def test_nvidia_keeps_priority(self):
        card = tune.GpuDeviceInfo(0, "test", 8, 9, 12288, 11000)
        self.assertEqual(self.probe(DGPU, nvidia=[card]).gpus, [card])

    def test_missing_sysfs_files(self):
        fake = sysfs(self.root / "sys", DGPU)
        dev = fake / "class/drm/card0/device"
        for name in ("mem_info_vram_used", "max_link_speed", "max_link_width", "revision"):
            (dev / name).unlink()
        (g,) = amd.probe_amd_gpus(fake)
        self.assertEqual((g["vram_free_mib"], g["pcie_gen"], g["pcie_width"]), (-1, 4, 16))
        (dev / "mem_info_vram_total").unlink()
        self.assertEqual(amd.probe_amd_gpus(fake), [])


class Plan(Base):
    def test_every_preset_pins_the_card_and_drops_cuda_tuning(self):
        hw = self.probe(IGPU, DGPU)
        for profile in PRESETS:
            raw = json.loads(profile.read_text("utf-8-sig"))
            cfg, rep = self.plan(hw, profile)
            self.assertEqual(tune._get_arg(cfg["args"], "--gpu"), "1")
            self.assertEqual((cfg["gpu"], rep.vram_tier, rep.arch_tier), (1, "16GB-High", "AMD (gfx1201)"))
            self.assertEqual([k for k in CUDA_TUNING if k in cfg["env"]], [], profile.name)
            self.assertFalse([w for w in rep.warnings if "sm_" in w or "architecture profile" in w])
            for key in ("WIZZA_PLE_HOT_CACHE", "WIZZA_DF2_CTX_ROWS", "WIZZA_PREFILL_WARM_CACHE", "WIZZA_SPEC_PROB_GATE"):
                if key in raw["env"]:
                    self.assertEqual(cfg["env"][key], raw["env"][key], key)
            self.assertEqual(cfg["env"]["WIZZA_PREFILL_LEND_PCT"], "92")
            self.assertEqual(cfg["lib_dirs"], raw["lib_dirs"])
            self.assertIn("HIP ROCm", "\n".join(tune.format_autotune_lines(rep)))

    def test_every_preset_leaves_the_desktop_margin(self):
        hw = self.probe(DGPU, IGPU)
        for profile in PRESETS:
            cfg, rep = self.plan(hw, profile)
            args = cfg["args"]
            self.assertTrue(any("2048 MiB" in c for c in rep.changes), profile.name)
            self.assertGreaterEqual(int(args[args.index("--vram-reserve-mib") + 1]), 2048, profile.name)

    def test_single_hip_zero_card_is_still_pinned(self):
        cfg, _ = self.plan(self.probe(DGPU, IGPU))
        self.assertEqual(tune._get_arg(cfg["args"], "--gpu"), "0")

    def test_explicit_process_values_win(self):
        # A dropped CUDA key lets the user's value through; every other config key keeps its usual precedence.
        os.environ.update(WIZZA_QFUSE="1", WIZZA_PREFILL_LEND_PCT="70")
        cfg, _ = self.plan(self.probe(DGPU, IGPU))
        env = WizzaEngineBridge(cfg, self.root / "log")._build_env()
        self.assertEqual((env["WIZZA_QFUSE"], env["WIZZA_PREFILL_LEND_PCT"]), ("1", cfg["env"]["WIZZA_PREFILL_LEND_PCT"]))

    def test_visibility_masks_are_honoured(self):
        hw = self.probe(IGPU, DGPU)
        for mask in ({"HIP_VISIBLE_DEVICES": "1"}, {"ROCR_VISIBLE_DEVICES": "1"}, {"CUDA_VISIBLE_DEVICES": "1"},
                     {"HIP_VISIBLE_DEVICES": "1", "CUDA_VISIBLE_DEVICES": "0"},
                     {"ROCR_VISIBLE_DEVICES": "1,0", "HIP_VISIBLE_DEVICES": "0"}):
            with patch.dict(os.environ, mask):
                cfg, rep = self.plan(hw)
            self.assertNotIn("--gpu", cfg["args"], mask)
            self.assertTrue(rep.enabled, mask)
            self.assertEqual(cfg["gpu"], 1)
        for mask in ({"HIP_VISIBLE_DEVICES": "0"}, {"ROCR_VISIBLE_DEVICES": "0"}, {"CUDA_VISIBLE_DEVICES": "0"}):
            with patch.dict(os.environ, mask):
                cfg, rep = self.plan(hw)
            self.assertFalse(rep.enabled, mask)
            self.assertNotIn("--gpu", cfg["args"])
            self.assertEqual([k for k in CUDA_TUNING if k in cfg["env"]], [])

    def test_manual_mode_drops_cuda_tuning(self):
        os.environ["WIZZA_AUTOTUNE"] = "0"
        raw = json.loads(PRESETS[0].read_text("utf-8-sig"))
        cfg, _ = self.plan(self.probe(DGPU), raw=raw)
        self.assertEqual(cfg["args"], raw["args"])
        self.assertEqual([k for k in CUDA_TUNING if k in cfg["env"]], [])

    def test_manual_mode_reports_the_masked_card(self):
        os.environ.update(WIZZA_AUTOTUNE="0", HIP_VISIBLE_DEVICES="1")
        self.assertEqual(self.plan(self.probe(IGPU, DGPU))[0]["gpu"], 1)

    def test_nvidia_plan_keeps_its_profile_and_mask(self):
        card = tune.GpuDeviceInfo(0, "test", 8, 9, 12288, 11000)
        hw = tune.HardwareProfile(gpus=[card], ram_total_gib=64, ram_avail_gib=46, logical_cores=24, physical_cores=12)
        os.environ["HIP_VISIBLE_DEVICES"] = "5"
        cfg, rep = self.plan(hw)
        self.assertTrue(rep.enabled)
        self.assertEqual((cfg["env"]["WIZZA_SM89_PERF"], cfg["env"]["WIZZA_PF_HC_REGION"]), ("1", "1"))

    def test_calibration_is_per_card_and_not_applied(self):
        hw = self.probe(DGPU)
        cfg, rep = self.plan(hw)
        self.assertEqual(rep.calibration, "not applicable")
        mine = bench.cache_file(cfg, hw, hw.gpus[0], self.root)
        other = copy.copy(hw.gpus[0])
        other.name = "AMD Radeon gfx1201 [7550:c3]"
        self.assertNotEqual(mine, bench.cache_file(cfg, hw, other, self.root))


class Telemetry(Base):
    def nvml_keys(self):
        class Lib:
            def __getattr__(self, _name):
                return lambda *args: 0
        nvml = object.__new__(WizzaNvml)
        nvml._ok, nvml._lib, nvml._handle = True, Lib(), 1
        return set(nvml.read())

    def test_same_keys_as_nvml_and_units(self):
        fake = sysfs(self.root, IGPU, DGPU)
        smi = amd.WizzaAmdTelemetry(1, fake)
        self.assertTrue(smi.ok())
        self.assertEqual((smi.name(), smi.arch_label()), ("AMD Radeon gfx1201 [7550:c0]", "AMD (gfx1201)"))
        got = smi.read()
        self.assertEqual(set(got), self.nvml_keys())
        self.assertEqual(got, dict(mem_used=1073741824, mem_total=VRAM, mem_free=VRAM - 1073741824, util=14,
                                   temp=40, power=46.0, power_limit=330.0, pcie_gen=4, pcie_gen_max=5,
                                   pcie_width=16, pcie_tx_mb=None, pcie_rx_mb=None))

    def test_missing_files_are_none(self):
        fake = sysfs(self.root, DGPU)
        dev = fake / "class/drm/card0/device"
        for path in [p for p in dev.rglob("*") if p.is_file()]:
            path.unlink()
        got = amd.WizzaAmdTelemetry(0, fake).read()
        self.assertEqual(set(got), self.nvml_keys())
        self.assertEqual(set(got.values()), {None})

    def test_unknown_index(self):
        smi = amd.WizzaAmdTelemetry(3, sysfs(self.root, DGPU))
        self.assertFalse(smi.ok())
        self.assertEqual(smi.read(), {})


if __name__ == "__main__":
    unittest.main()
