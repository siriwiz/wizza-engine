"""Unit tests for Unified 3-Tier AutoTune (Low / Mid / High 1-GPU / Multi-GPU) across all 4 Wizza Native models."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
for subdir in ("tools", "server", "native-v2/qwen4", "native-v2/muse"):
    p = str(ROOT / subdir)
    if p not in sys.path:
        sys.path.insert(0, p)

import muse_native_decoder as muse_dec
import muse_tune
import qwen4_native_decoder as q4_dec
import wizza_autotune as tune
import wizza_builtin as bundle
import wizza_dflash_match as df_match
import wizza_qwen4 as q4


def _make_hw(gpus: list[tune.GpuDeviceInfo], ram_gib: float, cores: int = 12) -> tune.HardwareProfile:
    return tune.HardwareProfile(gpus=gpus, ram_total_gib=ram_gib, logical_cores=cores, cpu_brand="TestCPU", cuda_source="mock")


def _gpu(idx: int, name: str, maj: int, mn: int, total_mib: int, free_mib: int) -> tune.GpuDeviceInfo:
    return tune.GpuDeviceInfo(
        index=idx, name=name, cc_major=maj, cc_minor=mn,
        vram_total_mib=total_mib, vram_free_mib=free_mib, uuid=f"GPU-TEST-{idx}",
    )


class TestUnifiedAutoTuneTiers(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        self.library = self.root / "library"
        self.pack = self.root / "pack"
        tok = self.pack / "tokenizer"
        tok.mkdir(parents=True)
        for name in ("dense.bin", "index.txt"):
            (self.pack / name).touch()
        (tok / "tokenizer.json").write_text(json.dumps(dict(vocab_size=248320, pre="qwen4")))
        (tok / "vocab.json").write_bytes(b"{}")

        self.q4_target = self.root / "qwen4.gguf"
        self.q4_target.write_bytes(b"q4")
        self.fn_target = self.root / "flashnext.gguf"
        self.fn_target.write_bytes(b"fn")
        self.muse_target = self.root / "muse.gguf"
        self.muse_target.write_bytes(b"ms")
        self.muse_draft = self.root / "muse-dflash2-v1.gguf"
        self.muse_draft.write_bytes(b"md")
        self.nemo_target = self.root / "nemo.gguf"
        self.nemo_target.write_bytes(b"nm")

        self.dest = self.library / "_shared" / q4.FAMILY
        self.q4_draft = self.dest / q4.SHARED["dflash2_path"]
        self._build_q4_bundle()

        clean_env = {k: v for k, v in os.environ.items() if not k.startswith("WIZZA_")}
        clean_env.update(WIZZA_QWEN4_DFLASH2="1", WIZZA_SPEC="8", WIZZA_AUTOPACK="0", WIZZA_Q4_PIPELINE="0")
        for p in (
            patch.dict(os.environ, clean_env, clear=True),
            patch.object(tune._library, "library", return_value=self.library),
            patch.object(tune._library, "draft_file", return_value=self.muse_draft),
            patch.object(q4, "VOCAB_SHA256", hashlib.sha256(b"{}").hexdigest()),
            patch.object(tune, "_has_native_nemo", return_value=True),
            patch.object(tune, "_has_native_muse", return_value=True),
            patch.object(df_match, "compatible", return_value=True),
        ):
            p.start()
            self.addCleanup(p.stop)

    def _build_q4_bundle(self):
        staging = self.root / "assets"
        profile = q4.shared_assets(self.root / "seed", bootstrap=True)["expert_profile"]
        config = b"cfg hidden 2048\ncfg vocab 248320\ncfg taps 19,23,27,31,35\ncfg block 8\n"
        contents = {
            "dflash2/dflash2-q4.pack": struct.pack("<4sII", b"DF2P", 1, len(config)) + config + b"test",
            "dflash2/config.json": b"{}",
            "draft_vocab.bin": struct.pack("<II", 0, 1),
            "expert-profile.bin": profile.read_bytes(),
        }
        for name, data in contents.items():
            fp = staging / name
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_bytes(data)
        ch = patch.object(bundle, "FILES", {
            name: (len(data), hashlib.sha256(data).hexdigest()) for name, data in contents.items()
        })
        ch.start()
        self.addCleanup(ch.stop)
        bundle.build(self.root, staging)

    def _tune_q4(self, hw: tune.HardwareProfile, is_flash: bool = False):
        spec = SimpleNamespace(
            block_count=(49 if is_flash else 41),
            nextn_predict_layers=1,
            context_length=262144,
        )
        target = self.fn_target if is_flash else self.q4_target
        return tune._auto_tune_qwen4_native(
            dict(qwen4_target=str(target)), [], self.root, hw, [], [], model_spec=spec
        )

    def _tune_nemo(self, hw: tune.HardwareProfile, max_ctx: int | None = None):
        cfg = dict(family="nemochonk")
        if max_ctx is not None:
            cfg["max_context"] = max_ctx
        spec = SimpleNamespace(arch="nemochonk", is_moe=True, context_length=262144)
        return tune._auto_tune_universal_gguf(
            cfg, ["-m", str(self.nemo_target)], {}, self.root, hw, True, [], [], model_spec=spec
        )

    def _tune_muse(self, hw: tune.HardwareProfile, max_ctx: int | None = None):
        cfg = dict(family="muse-glimmer")
        if max_ctx is not None:
            cfg["max_context"] = max_ctx
        spec = SimpleNamespace(arch="muse-glimmer", is_moe=False, context_length=262144)
        dspec = SimpleNamespace(arch="dflash2", is_moe=False, context_length=262144)
        def fake_inspect(p: Path):
            return dspec if Path(p).resolve() == self.muse_draft.resolve() else spec
        with patch.object(tune, "inspect_gguf_spec", side_effect=fake_inspect):
            return tune._auto_tune_universal_gguf(
                cfg, ["-m", str(self.muse_target)], {}, self.root, hw, True, [], [], model_spec=spec
            )

    def _capture_q4_decoder(self, cfg: dict, vram_gib: float, ram_gib: float, is_flash: bool = False):
        captured = {}
        class Captured(Exception):
            pass
        def record(layers, argc, argv, env, *rest):
            captured["args"] = [s.decode() for s in argv]
            captured["env"] = dict(s.decode().split("=", 1) for s in env if s)
            raise Captured()
        fake = SimpleNamespace(
            _infer_trunk_layers=lambda: (48 if is_flash else 40),
            pack_dir=self.pack,
            target_path=(self.fn_target if is_flash else self.q4_target),
            meta={},
            _extra_env=cfg["env"],
            lib=SimpleNamespace(q4_hc_available=lambda n: 1, q4_hc_open=record),
        )
        with patch.object(q4_dec, "_gpu_vram_gib", return_value=vram_gib), \
             patch.object(q4_dec, "_host_ram_gib", return_value=ram_gib), \
             patch.object(q4_dec, "_shared_assets", return_value=self.dest), \
             patch.object(q4_dec, "_locate_ple_shard", return_value=fake.target_path), \
             self.assertRaises(Captured):
            q4_dec.Qwen4Decoder._try_open_hypercore(
                fake, cfg["max_context"], cfg.get("expert_profile"), cfg.get("dflash2_pack"),
                cfg.get("draft_vocab"), not cfg.get("disable_qwen_draft"), str(self.root), 0.0,
            )
        return captured["args"], captured["env"]

    def test_low_tier_8gb_16gb_all_models(self):
        hw = _make_hw([_gpu(0, "RTX 2060 SUPER", 7, 5, 8192, 7600)], ram_gib=15.9)

        # Qwen4
        q_cfg, q_rep = self._tune_q4(hw, is_flash=False)
        self.assertEqual(q_cfg["max_context"], 65536)
        self.assertFalse(q_cfg["disable_qwen_draft"])
        self.assertEqual(q_cfg["env"]["WIZZA_GPU_CC"], "75")
        self.assertEqual(q_cfg["env"]["WIZZA_SM89_PERF"], "0")
        self.assertEqual(q_cfg["env"]["WIZZA_L2_PF"], "0")
        self.assertEqual(q_cfg["env"]["WIZZA_GDN_TC"], "0")
        self.assertEqual(q_cfg["env"]["WIZZA_RTX_TARGET_ROWS"], "8")
        self.assertEqual(q_cfg["env"]["WIZZA_VRAM_RESERVE_MIB"], "448")
        self.assertEqual(q_cfg["env"]["WIZZA_PREFILL_LEND_PCT"], "95")
        self.assertEqual(q_cfg["env"]["WIZZA_PLE_IO"], "direct")
        self.assertEqual(q_cfg["env"]["WIZZA_PLE_BG_WARM"], "0")
        self.assertEqual(q_cfg["env"]["WIZZA_CONV_CACHE_MIB"], "512")
        self.assertEqual(q_cfg["env"]["WIZZA_CONV_MIN_FREE_MIB"], "2048")
        self.assertEqual(q_rep.prefill_chunk, "auto:8192")
        self.assertEqual(q_rep.ple_io, "direct")
        self.assertEqual(q_rep.conv_cache_mib, 512)
        args, denv = self._capture_q4_decoder(q_cfg, 8.0, 15.9, is_flash=False)
        self.assertEqual(args[args.index("--vram-reserve-mib") + 1], "448")
        self.assertEqual(args[args.index("--conversation-cache-mib") + 1], "512")
        self.assertEqual(args[args.index("--conversation-cache-min-free-mib") + 1], "2048")
        self.assertEqual(args[args.index("--lookup-max-t") + 1], "8")
        self.assertEqual(denv["WIZZA_SM89_PERF"], "0")
        self.assertEqual(denv["WIZZA_L2_PF"], "0")
        self.assertEqual(denv["WIZZA_GDN_TC"], "0")

        # FlashNext
        f_cfg, f_rep = self._tune_q4(hw, is_flash=True)
        self.assertEqual(f_cfg["max_context"], 32768)
        self.assertEqual(f_cfg["env"]["WIZZA_RTX_TARGET_ROWS"], "8")
        self.assertEqual(f_cfg["env"]["WIZZA_SM89_PERF"], "0")
        self.assertEqual(f_cfg["env"]["WIZZA_GDN_TC"], "0")
        self.assertEqual(f_cfg["env"]["WIZZA_PLE_IO"], "direct")
        self.assertEqual(f_rep.prefill_chunk, "auto:8192")
        fargs, _ = self._capture_q4_decoder(f_cfg, 8.0, 15.9, is_flash=True)
        self.assertEqual(fargs[fargs.index("--kv-resident") + 1], "8192")

        # Muse (DFlash2 NOT killed, race enabled, Q8_0 KV at 32K)
        m_cfg, m_rep = self._tune_muse(hw)
        self.assertEqual(m_cfg["max_context"], 32768)
        self.assertEqual(Path(m_cfg["muse_draft"]), self.muse_draft)
        self.assertTrue(m_cfg["muse_race"])
        self.assertEqual(m_rep.kv_mode, "q8_0")
        self.assertEqual(m_rep.drafter_label, "Auto · Direct vs DFlash2")
        hw6 = _make_hw([_gpu(0, "RTX 2060", 7, 5, 6144, 5800)], ram_gib=15.9)
        m6_cfg, m6_rep = self._tune_muse(hw6)
        self.assertEqual(m6_cfg["max_context"], 16384)
        self.assertEqual(m6_rep.kv_mode, "q8_0")

        # Nemo (32K, prefill_max=16, Q4_0/auto KV, 1-GPU cache-key shape preserved)
        n_cfg, n_rep = self._tune_nemo(hw)
        self.assertEqual(n_cfg["max_context"], 32768)
        self.assertEqual(n_cfg["env"]["WIZZA_NEMO_PREFILL_MAX"], "16")
        self.assertEqual(n_rep.prefill_chunk, "auto (up to 512)")
        self.assertEqual(len(n_cfg["nemo_hardware"]), 10)
        self.assertTrue(any("Q4_0/auto KV" in c for c in n_rep.changes))

    def test_mid_tier_12gb_64gb_preserves_defaults(self):
        hw = _make_hw([_gpu(0, "RTX 4070 SUPER", 8, 9, 12288, 11000)], ram_gib=64.0)

        q_cfg, q_rep = self._tune_q4(hw, is_flash=False)
        self.assertEqual(q_cfg["max_context"], 262144)
        self.assertEqual(q_cfg["env"]["WIZZA_SM89_PERF"], "1")
        self.assertEqual(q_cfg["env"]["WIZZA_L2_PF"], "1")
        self.assertEqual(q_cfg["env"]["WIZZA_GDN_TC"], "1")
        self.assertEqual(q_cfg["env"]["WIZZA_RTX_TARGET_ROWS"], "16")
        self.assertEqual(q_cfg["env"]["WIZZA_MICRO_Q4_PLE_IO"], "ram")
        self.assertEqual(q_cfg["env"]["WIZZA_MICRO_Q4_RESERVE_MIB"], "480")
        self.assertEqual(q_cfg["env"]["WIZZA_DRAFT_CONF"], "0.26")
        self.assertEqual(q_rep.prefill_chunk, "auto:24576")

        f_cfg, f_rep = self._tune_q4(hw, is_flash=True)
        self.assertEqual(f_cfg["max_context"], 131072)
        self.assertEqual(f_cfg["env"]["WIZZA_GDN_TC_NP"], "2")
        self.assertEqual(f_cfg["env"]["WIZZA_MICRO_FLASH_RESERVE_MIB"], "512")
        self.assertEqual(f_cfg["env"]["WIZZA_MICRO_FLASH_PLE_IO"], "mmap")
        self.assertEqual(f_rep.prefill_chunk, "auto:16384")

        m_cfg, m_rep = self._tune_muse(hw)
        self.assertEqual(m_cfg["max_context"], 65536)
        self.assertEqual(m_rep.kv_mode, "f16")
        self.assertTrue(m_cfg["muse_race"])
        _, m131_rep = self._tune_muse(hw, max_ctx=131072)
        self.assertEqual(m131_rep.kv_mode, "q8_0")

        n_cfg, n_rep = self._tune_nemo(hw)
        self.assertEqual(n_cfg["max_context"], 131072)
        self.assertEqual(n_cfg["env"]["WIZZA_NEMO_PREFILL_MAX"], "32")
        self.assertEqual(n_rep.prefill_chunk, "auto (up to 4096)")
        self.assertEqual(len(n_cfg["nemo_hardware"]), 10)
        self.assertTrue(any("Q8_0/auto KV" in c for c in n_rep.changes))

    def test_high_tier_1gpu_24g_sm89_and_32g_sm120(self):
        hw24 = _make_hw([_gpu(0, "RTX 4090", 8, 9, 24576, 23000)], ram_gib=64.0)
        q_cfg, q_rep = self._tune_q4(hw24, is_flash=False)
        self.assertEqual(q_cfg["max_context"], 262144)
        self.assertEqual(q_cfg["env"]["WIZZA_MICRO_Q4_PLE_IO"], "ram")
        self.assertEqual(q_cfg["env"]["WIZZA_MICRO_Q4_RESERVE_MIB"], "480")
        self.assertEqual(q_cfg["env"]["WIZZA_DRAFT_CONF"], "0.26")
        self.assertEqual(q_cfg["env"]["WIZZA_SM89_PERF"], "1")
        self.assertEqual(q_rep.prefill_chunk, "auto:32768")

        m24_cfg, m24_rep = self._tune_muse(hw24)
        self.assertEqual(m24_cfg["max_context"], 131072)
        self.assertEqual(m24_rep.kv_mode, "f16")

        n24_cfg, n24_rep = self._tune_nemo(hw24)
        self.assertEqual(n24_cfg["max_context"], 262144)
        self.assertEqual(n24_rep.prefill_chunk, "auto (up to 4096)")
        self.assertEqual(len(n24_cfg["nemo_hardware"]), 10)

        hw32 = _make_hw([_gpu(0, "RTX 5090", 12, 0, 32768, 31000)], ram_gib=128.0)
        f_cfg, f_rep = self._tune_q4(hw32, is_flash=True)
        self.assertEqual(f_cfg["max_context"], 262144)
        self.assertEqual(f_cfg["env"]["WIZZA_GPU_CC"], "120")
        self.assertEqual(f_cfg["env"]["WIZZA_SM89_PERF"], "0")
        self.assertEqual(f_cfg["env"]["WIZZA_L2_PF"], "0")
        self.assertEqual(f_cfg["env"]["WIZZA_GDN_TC"], "1")
        self.assertEqual(f_cfg["env"]["WIZZA_GDN_TC_NP"], "2")
        self.assertEqual(f_cfg["env"]["WIZZA_MICRO_FLASH_PLE_IO"], "mmap")
        self.assertEqual(f_rep.prefill_chunk, "auto:24576")
        fargs, fenv = self._capture_q4_decoder(f_cfg, 32.0, 128.0, is_flash=True)
        self.assertEqual(fargs[fargs.index("--kv-resident") + 1], "65536")
        self.assertEqual(fargs[fargs.index("--prefill") + 1], "auto:24576")
        self.assertEqual(fenv["WIZZA_SM89_PERF"], "0")
        self.assertEqual(fenv["WIZZA_L2_PF"], "0")

        m32_cfg, m32_rep = self._tune_muse(hw32)
        self.assertEqual(m32_cfg["max_context"], 262144)
        self.assertEqual(m32_rep.kv_mode, "f16")

    def test_high_tier_multigpu_unlocked_all_models(self):
        for total_mib in (24576, 12288):
            hw = _make_hw([
                _gpu(0, "RTX 4090", 8, 9, total_mib, total_mib - 1000),
                _gpu(1, "RTX 4090", 8, 9, total_mib, total_mib - 1000),
            ], ram_gib=64.0)

            q_cfg, q_rep = self._tune_q4(hw, is_flash=False)
            self.assertEqual(q_cfg["env"]["WIZZA_Q4_PEER"], "auto")
            self.assertEqual(q_rep.multi_gpu_indices, [1])

            f_cfg, f_rep = self._tune_q4(hw, is_flash=True)
            self.assertEqual(f_cfg["env"]["WIZZA_Q4_PEER"], "auto")
            self.assertEqual(f_rep.multi_gpu_indices, [1])

            n_cfg, n_rep = self._tune_nemo(hw)
            self.assertEqual(n_cfg["env"]["WIZZA_NEMO_PEER_DEVICE"], "1")
            self.assertEqual(n_cfg["env"]["WIZZA_NEMO_PEER_AUTO"], "1")
            self.assertEqual(n_cfg["env"]["WIZZA_NEMO_GPUS"], "0,1")
            self.assertEqual(n_rep.multi_gpu_indices, [1])
            self.assertEqual(len(n_cfg["nemo_hardware"]), 11)

            m_cfg, m_rep = self._tune_muse(hw)
            self.assertEqual(m_cfg["env"]["WIZZA_MUSE_TP"], "2")
            self.assertEqual(m_cfg["env"]["WIZZA_MUSE_GPUS"], "0,1")
            self.assertEqual(m_rep.multi_gpu_indices, [1])
            self.assertEqual(len(m_cfg["muse_hardware"]), 11)

    def test_muse_decoder_kv_mode_thresholds(self):
        class FakeCuda:
            def __init__(self, total_bytes: int):
                self._total = total_bytes
            def cuInit(self, _):
                return 0
            def cuDeviceGet(self, out, _):
                out._obj.value = 0
                return 0
            def cuDeviceTotalMem_v2(self, out, _):
                out._obj.value = self._total
                return 0

        for vram_gb, ctx, expect in (
            (8, 8192, "f16"),
            (8, 16384, "q8_0"),
            (8, 32768, "q8_0"),
            (12, 65536, "f16"),
            (12, 131072, "q8_0"),
            (24, 131072, "f16"),
        ):
            fake_self = SimpleNamespace(
                has_kv_mode=True, context=ctx,
                _env=lambda k, d="": d,
            )
            with patch.object(muse_dec.c, "CDLL", return_value=FakeCuda(vram_gb * (1024 ** 3))):
                got = muse_dec.MuseDecoder._resolve_kv_mode(fake_self)
                self.assertEqual(got, expect, f"vram={vram_gb}G ctx={ctx}")


class TestMuseTune(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        self.target = self.root / "muse.gguf"
        self.target.write_bytes(b"target")
        self.draft = self.root / "muse-dflash2-v1.gguf"
        self.draft.write_bytes(b"draft")
        self.cfg = dict(
            muse_target=str(self.target),
            muse_draft=str(self.draft),
            muse_race=True,
            muse_hardware=["MockGPU", "GPU-0", 89, 12288, 5, 4, 16, "CPU", 12, 64],
            env={"WIZZA_MUSE_KV": "f16"},
        )
        p = patch.object(muse_tune, "ROOT", self.root)
        p.start()
        self.addCleanup(p.stop)

    def _make_fake_decoder(self, *, df_tokens=None, df_sleep=0.001, ref_sleep=0.002, fail_draft=False):
        calls = []
        class FakeTok:
            def encode(self, s):
                return [1, 2, 3]
        class FakeDecoder:
            def __init__(self, target, context, draft=None, draft_window=None, extra_env=None):
                calls.append(("open", bool(draft), draft_window))
                if draft and fail_draft:
                    raise RuntimeError("mock OOM")
                self.draft = draft
                self.draft_window = draft_window
                self.has_draft = bool(draft)
                self.max_draft = 15
                self.tok = FakeTok()
                self.ttft = 0.0
                self.closed = False
                self.prefilled = 5
            def tokens(self, ids, params, limit):
                self.ttft = 0.0
                seq = (df_tokens if (self.has_draft and df_tokens is not None) else list(range(limit)))
                # Fake deterministic perf_counter advance via patch
                yield from seq[:limit]
            def close(self):
                self.closed = True
                calls.append(("close", self.has_draft, None))
        return FakeDecoder, calls

    def _clock(self, df_step: float, ref_step: float, state: dict):
        t = [0.0]
        def fake_perf():
            val = t[0]
            t[0] += state["step"]
            return val
        return fake_perf

    def test_dflash2_wins_and_caches(self):
        state = {"step": 0.001}
        FakeDecoder, calls = self._make_fake_decoder()
        orig_init = FakeDecoder.__init__
        def tracked_init(self, target, context, draft=None, draft_window=None, extra_env=None):
            state["step"] = 0.005 if draft else 0.020
            orig_init(self, target, context, draft=draft, draft_window=draft_window, extra_env=extra_env)
        FakeDecoder.__init__ = tracked_init

        with patch.object(muse_tune, "MuseDecoder", FakeDecoder), \
             patch.object(muse_tune.time, "perf_counter", side_effect=self._clock(0.005, 0.020, state)):
            d1, info1 = muse_tune.select(self.cfg, 65536)
            self.assertEqual(info1["source"], "measured")
            self.assertEqual(info1["winner"], "dflash2")
            self.assertTrue(d1.has_draft)
            self.assertEqual(d1.prefilled, 0)
            self.assertGreater(info1["rates"]["dflash2"], 1.03 * info1["rates"]["0"])
            d1.close()

            calls.clear()
            d2, info2 = muse_tune.select(self.cfg, 65536)
            self.assertEqual(info2["source"], "cached")
            self.assertEqual(info2["winner"], "dflash2")
            self.assertTrue(d2.has_draft)
            self.assertEqual(calls, [("open", True, None)])
            d2.close()

    def test_direct_wins_when_slower(self):
        state = {"step": 0.010}
        FakeDecoder, _ = self._make_fake_decoder()
        orig_init = FakeDecoder.__init__
        def tracked_init(self, target, context, draft=None, draft_window=None, extra_env=None):
            state["step"] = 0.020 if draft else 0.010
            orig_init(self, target, context, draft=draft, draft_window=draft_window, extra_env=extra_env)
        FakeDecoder.__init__ = tracked_init

        with patch.object(muse_tune, "MuseDecoder", FakeDecoder), \
             patch.object(muse_tune.time, "perf_counter", side_effect=self._clock(0.020, 0.010, state)):
            d, info = muse_tune.select(self.cfg, 65536)
            self.assertEqual(info["source"], "measured")
            self.assertEqual(info["winner"], "direct")
            self.assertEqual(info["reason"], "slower")
            self.assertFalse(d.has_draft)
            d.close()

            d2, info2 = muse_tune.select(self.cfg, 65536)
            self.assertEqual(info2["source"], "cached")
            self.assertEqual(info2["winner"], "direct")
            self.assertFalse(d2.has_draft)
            d2.close()

    def test_mismatch_falls_back_to_direct(self):
        state = {"step": 0.005}
        FakeDecoder, _ = self._make_fake_decoder(df_tokens=[999] * 48)
        with patch.object(muse_tune, "MuseDecoder", FakeDecoder), \
             patch.object(muse_tune.time, "perf_counter", side_effect=self._clock(0.005, 0.005, state)):
            d, info = muse_tune.select(self.cfg, 65536)
            self.assertEqual(info["source"], "measured")
            self.assertEqual(info["winner"], "direct")
            self.assertEqual(info["reason"], "mismatch")
            self.assertFalse(d.has_draft)
            d.close()

    def test_oom_falls_back_to_direct(self):
        state = {"step": 0.010}
        FakeDecoder, _ = self._make_fake_decoder(fail_draft=True)
        with patch.object(muse_tune, "MuseDecoder", FakeDecoder), \
             patch.object(muse_tune.time, "perf_counter", side_effect=self._clock(0.010, 0.010, state)):
            d, info = muse_tune.select(self.cfg, 65536)
            self.assertEqual(info["source"], "fallback")
            self.assertEqual(info["winner"], "direct")
            self.assertFalse(d.has_draft)
            d.close()

    def test_forced_env_flags(self):
        FakeDecoder, calls = self._make_fake_decoder()
        with patch.object(muse_tune, "MuseDecoder", FakeDecoder):
            with patch.dict(os.environ, {"WIZZA_MUSE_DFLASH2": "0"}):
                d, info = muse_tune.select(self.cfg, 65536)
                self.assertEqual(info["source"], "direct")
                self.assertFalse(d.has_draft)
            with patch.dict(os.environ, {"WIZZA_MUSE_DFLASH2": "1"}):
                d, info = muse_tune.select(self.cfg, 65536)
                self.assertEqual(info["source"], "forced")
                self.assertTrue(d.has_draft)
            with patch.dict(os.environ, {"WIZZA_MUSE_RACE": "0"}):
                d, info = muse_tune.select(self.cfg, 65536)
                self.assertEqual(info["source"], "forced")
                self.assertTrue(d.has_draft)
            with patch.dict(os.environ, {"WIZZA_MUSE_DRAFT_WINDOW": "4"}):
                d, info = muse_tune.select(self.cfg, 65536)
                self.assertEqual(info["source"], "forced")
                self.assertEqual(info["window"], 4)
                self.assertEqual(calls[-1], ("open", True, 4))


if __name__ == "__main__":
    unittest.main()
