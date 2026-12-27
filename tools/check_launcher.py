"""Launcher regression tests, isolated from the installed models, cache and server."""
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import unittest
from contextlib import nullcontext, redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
import wizza_launcher as app
import wizza_menu as menu
import wizza_router as router


def fake_keys(source):
    return patch.object(menu, "keyboard", lambda: nullcontext(source))


class LauncherTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        folder = self.root / "models" / "qwen4-35b-a3b"
        folder.mkdir(parents=True)
        self.main = folder / "Qwen4-IQ4_XS-trunk40.gguf"
        self.main.touch()
        (folder / "original.ple").touch()
        (folder / "dflash2").mkdir()
        (folder / "dflash2" / "dflash2-q4.pack").touch()
        (self.root / "bin").mkdir()
        (self.root / "bin" / "wizza-engine.exe").touch()
        (self.root / "config").mkdir()
        for mode in app.MODES:
            (self.root / "config" / f"wizza-qwen4-{mode}.json").write_text(json.dumps({
                "model_name": "wizza/qwen4", "exe": "bin/wizza-engine.exe", "args": ["--native", str(self.main)],
            }))
        self.hw = SimpleNamespace(primary_gpu=None, ram_total_gib=64, logical_cores=16)
        self.live = {"status": "offline"}
        for mock in (
            patch.object(app, "WIZZA_ROOT", self.root),
            patch.object(app, "_set_title"),
            patch.object(app, "_port_open", return_value=False),
            patch.object(app, "_stop_if_running", side_effect=AssertionError("Unexpected stop")),
            patch.object(app, "telemetry", side_effect=lambda: self.live),
            patch.object(app, "probe_hardware", return_value=self.hw),
            patch.object(router, "probe_hardware", return_value=self.hw),
            patch.object(router, "inspect_gguf", side_effect=self.info),
            patch.object(app, "inspect_gguf", side_effect=self.info),
        ):
            mock.start()
            self.addCleanup(mock.stop)

    @staticmethod
    def info(p):
        return router.GgufInfo(path=p, arch="qwen4exp", name="Qwen4", block_count=40, total_gib=40)

    def run_keys(self, *keys):
        out = io.StringIO()
        with patch("builtins.input", side_effect=keys), patch.object(app, "_run_config", return_value=0) as start, \
                patch.object(menu.sys, "stdin", io.StringIO()), redirect_stdout(out):
            self.assertEqual(app._interactive(False), 0)
        return start, out.getvalue()

    def test_default_start_and_adv_modes(self):
        launch, text = self.run_keys("")
        self.assertEqual(launch.call_args.args[0].name, "wizza-qwen4-focus.json")
        self.assertNotIn("Turbo", text)
        self.assertNotIn("Hyper", text)
        launch, _ = self.run_keys("4", "m", "3", "")
        self.assertEqual(launch.call_args.args[0].name, "wizza-qwen4-turbo.json")
        launch, _ = self.run_keys("m", "2", "")
        self.assertEqual(launch.call_args.args[0].name, "wizza-qwen4-lossless.json")
        launch, _ = self.run_keys("")
        self.assertEqual(launch.call_args.args[0].name, "wizza-qwen4-lossless.json")

    def test_qwen4_embedded_ple_and_variant_labels(self):
        for variant, mixed in (("RCO", True), ("GSQ", False)):
            file = self.main.with_name(f"Qwen4-35B-A3B-v6-Q4_K_M-{variant}.gguf")
            # Large enough to catch double counting even after rounding to 0.01 GiB.
            with file.open("wb") as f:
                f.truncate(8 * 1024**2)
            info = self.info(file)
            info.name = "Qwen4 35B A3B"
            info.total_gib = 33.75
            info.mixed_expert_gate_up = mixed
            with patch.object(router.q4, "locate_ple", return_value=file), \
                    patch.object(router.q4, "shared_assets", return_value={"dflash2_path": self.main}):
                model = router.describe_model(self.root, file, file.parent, info)
            self.assertEqual(app._label(model), f"Qwen4 35B A3B  ·  Q4_K_M  ·  {variant}")
            self.assertEqual(app._has_modes(model), not mixed)
            self.assertEqual(model.backend, "universal" if mixed else "hypercore")
            if mixed:
                self.assertIsNone(model.dflash2_path)
            self.assertEqual(model.total_gib, 33.75)
            external = self.main.with_name("original.ple")
            with external.open("wb") as f:
                f.truncate(8 * 1024**2)
            with patch.object(router.q4, "locate_ple", return_value=external):
                separate = router.describe_model(self.root, file, file.parent, info)
            self.assertEqual(separate.total_gib, 33.76)

    def test_shards_same_folder(self):
        first, second = [self.main.with_name(f"Qwen4-AD-Q5_K_M-{n:05d}-of-00002.gguf") for n in (1, 2)]
        first.touch()
        with self.assertRaisesRegex(ValueError, "Missing model part 2"):
            router.check_model_files(first)
        second.touch()
        with self.assertRaises(ValueError):
            router.check_model_files(second)
        models = app._library()
        self.assertEqual(len(models), 2)
        self.assertNotEqual(models[0].key, models[1].key)
        # The launcher fixture uses empty files. Stub the GGUF and CUDA readers only.
        def mock_pack(gp, dest, **kw):
            (dest / "tokenizer").mkdir(parents=True)
            (dest / "tokenizer/tokenizer.json").write_text('{"vocab_size":248320,"pre":"qwen4"}')
            return SimpleNamespace(pack_dir=dest, rebuilt=True, elapsed_s=0)
        with (patch.object(router, "ensure_wizza_pack", side_effect=mock_pack),
              patch.object(router.q4, "prepare_ple", return_value=second),
              patch.object(router.q4, "prepare_mtp", return_value=None),
              patch.object(router.q4, "expert_support", return_value="")):
            launch, screen = self.run_keys("a", "2", "", "")
        self.assertIn("Q5_K_M", screen)
        cfg = json.loads(launch.call_args.args[0].read_text(encoding="utf8"))
        args = cfg["args"]
        self.assertTrue(cfg["auto_tune"])
        self.assertEqual(self.root / args[args.index("--native") + 1], first)
        self.assertEqual(self.root / args[args.index("--ple-gguf") + 1], second)
        self.assertNotEqual(self.root / args[args.index("--pack") + 1], first.parent / "pack")
        self.assertEqual(app._restore(models)[0].primary_gguf, first)
        self.assertEqual(cfg["env"]["WIZZA_ROUTE_PRIOR"], "0")

    def test_cancel_and_missing_choice(self):
        launch, _ = self.run_keys("2", "1", "0", "0")
        launch.assert_not_called()
        self.assertFalse((self.root / "cache").exists())
        self.run_keys("2", "1", "1", "0")
        self.main.unlink()
        launch, text = self.run_keys("0")
        launch.assert_not_called()
        self.assertIn("Saved model unavailable", text)

    def test_live_and_busy(self):
        self.live = {"status":"online", "model":"wizza/qwen4", "autotune":{"preset":"focus"}}
        with patch.object(app.webbrowser, "open") as browser:
            launch, _ = self.run_keys("", "0")
            browser.assert_called_once_with(app.STUDIO)
            launch.assert_not_called()
        self.live["model"] = "other"
        launch, _ = self.run_keys("", "n", "0")
        launch.assert_not_called()
        self.live = {"status":"busy"}
        launch, _ = self.run_keys("", "0")
        launch.assert_not_called()

    def test_keys_and_width(self):
        ui = menu.Console(False)
        ui.keys = ui.color = True
        rows = [("1", "Start engine", ""), ("2", "Select model", "")]
        mock = SimpleNamespace(getwch=unittest.mock.Mock(side_effect=["\xe0", "P", "\r"]))
        with fake_keys(mock), redirect_stdout(io.StringIO()) as out:
            self.assertEqual(ui.choose("Launcher", "offline", [], rows), "2")
            self.assertIn("\033[?25h", out.getvalue())
        for cols in (40, 60, 80, 120):
            with patch.object(menu.shutil, "get_terminal_size", return_value=os.terminal_size((cols, 25))):
                text = ui.render("Launcher", "online", [("Model","a"*120)], rows, 0)
                clean = re.sub(r"\033\[[0-9;]+m", "", text)
                self.assertLess(max(map(len,clean.splitlines())), cols)

    def test_console_page_scroll_and_transition_clear(self):
        ui = menu.Console(False)
        ui.keys = ui.tty = ui.vt = True
        keys = iter(["\xe0", "Q", "\xe0", "I", "0"])
        frames = []
        def read_key():
            frames.append(out.getvalue().split("\033[H")[-1])
            return next(keys)
        with fake_keys(SimpleNamespace(getwch=read_key)), \
                patch.object(menu.shutil, "get_terminal_size", return_value=os.terminal_size((70, 12))), \
                redirect_stdout(io.StringIO()) as out:
            self.assertEqual(ui.choose("Test screen", "online", [("CPU", "12C")] * 10,
                                       [("1", "Start engine", "")]), "0")
            self.assertIn("Test screen", frames[0])
            self.assertIn("Start engine", frames[2])
            self.assertIn("Test screen", frames[4])
            self.assertTrue(out.getvalue().endswith("\033[H\033[J"))
            self.assertNotIn("\033[3J", out.getvalue())
            self.assertNotIn("\033[2J", out.getvalue())

    def test_specs_and_live_load(self):
        hw = SimpleNamespace(primary_gpu=None, cpu_brand="AMD Ryzen 9 7900 12-Core Processor",
                             physical_cores=12, logical_cores=24, ram_total_gib=63.2)
        data = {"status": "online", "system": {"ram_used_gib": 41.2, "cpu_pct": 16.9}}
        with patch.object(menu, "_installed_ram", return_value=64), \
                patch.object(menu.shutil, "get_terminal_size", return_value=os.terminal_size((80, 25))):
            fields = dict(menu.performance(data, hw)[1])
            self.assertEqual(fields["CPU"], "AMD Ryzen 9 7900  ·  12C / 24T")
            self.assertEqual(fields["CPU load"], "16.9%")
            self.assertEqual(fields["RAM"], "64 GB installed  ·  22.0 GiB available")
            self.assertEqual(fields["RAM used"], "41.2 / 63.2 GiB")

    def test_performance_pause_and_resume(self):
        ui = menu.Console(False)
        ui.keys = True
        keyboard = SimpleNamespace(getwch=unittest.mock.Mock(side_effect=[" ", " ", "0"]),
                                   kbhit=unittest.mock.Mock(return_value=True))
        with fake_keys(keyboard), redirect_stdout(io.StringIO()) as out:
            ui.choose("Performance", "online", [], [("r", "Refresh", "")],
                      refresh=lambda: self.fail("unexpected refresh"))
        self.assertIn("Space Resume", out.getvalue())
        self.assertEqual(keyboard.kbhit.call_count, 4)

    def test_running_rates_do_not_mix_requests(self):
        snapshot = {"status":"online", "model":"test", "hypercore":{"last_decode_tok_s": 70},
                    "model_state":{"state":"generating","phase":"answering","tok_s":119.2}}
        _, fields = menu.performance(snapshot, self.hw)
        self.assertEqual(dict(fields)["Sample"], "Answering")
        self.assertEqual(dict(fields)["Decode"], "119.2 tok/s")
        self.assertEqual(dict(fields)["Prefill"], "—")
        snapshot["model_state"]["state"] = "idle"
        self.assertEqual(dict(menu.performance(snapshot, self.hw)[1])["Decode"], "70.0 tok/s")

    def test_flashnext_resolves_its_preset(self):
        folder = self.root / "models" / "qwen38-flashnext-iq2-xs" / "IQ2_XS"
        folder.mkdir(parents=True)
        first = folder / "Flash-Next-IQ2_XS-00001-of-00002.gguf"
        first.touch()
        (folder / "Flash-Next-IQ2_XS-00002-of-00002.gguf").touch()
        config = self.root / "config" / "wizza-qwen38-flashnext.json"
        config.write_text(json.dumps({"exe":"bin/wizza-flashnext.exe", "args":["--native",str(first)]}))
        (self.root / "bin" / "wizza-flashnext.exe").touch()
        def info(p):
            return router.GgufInfo(path=p, arch="qwen4exp", block_count=48 if p == first else 40)
        with patch.object(router, "inspect_gguf", side_effect=info):
            launch, screen = self.run_keys("2","2","")
            self.assertEqual(launch.call_args.args[0], config)
            self.assertIn("Flash-Next", screen)
            self.assertNotIn("Inference mode", screen)
            self.assertEqual(app._restore(app._library())[0].primary_gguf,first)

    def test_cli_shortcuts(self):
        with patch.object(app, "_enable_ansi"), patch.object(app, "_launch_mode", return_value=0) as start:
            for key in ("focus","hyper","turbo","lossless","flashnext","mistral5","muse"):
                self.assertEqual(app.main([key]), 0)
                self.assertEqual(start.call_args.args[0], key)

    @unittest.skipUnless(sys.platform == "linux", "Linux only")
    def test_linux_stop_session_uses_ctl_and_reports_refusal(self):
        done = SimpleNamespace(returncode=0, stdout="stopped\n")
        with patch.object(app.subprocess, "run", return_value=done) as run, redirect_stdout(io.StringIO()):
            app._stop_session()
        self.assertEqual(run.call_args.args[0][-1], "stop")
        done = SimpleNamespace(returncode=1, stdout="port 8090 is held by another program\n")
        with patch.object(app.subprocess, "run", return_value=done), redirect_stdout(io.StringIO()), \
                self.assertRaisesRegex(RuntimeError, "another program"):
            app._stop_session()

    @unittest.skipUnless(sys.platform == "linux", "Linux only")
    def test_linux_ctrl_c_lets_the_server_finish_shutting_down(self):
        import signal
        import subprocess
        marker = self.root / "closed"
        child = self.root / "child.py"
        child.write_text(
            "import pathlib, signal, sys, time\n"
            "def stop(*_):\n"
            "    time.sleep(1); pathlib.Path(sys.argv[1]).touch(); sys.exit(0)\n"
            "signal.signal(signal.SIGINT, stop)\n"
            "print('ready', flush=True)\n"
            "time.sleep(30)\n")
        code = ("import os, sys; sys.path.insert(0, sys.argv[1]); import wizza_launcher as app\n"
                "sys.exit(app._serve([sys.executable, sys.argv[2], sys.argv[3]], dict(os.environ)))")
        proc = subprocess.Popen([sys.executable, "-B", "-c", code, str(Path(app.__file__).parent),
                                 str(child), str(marker)], stdout=subprocess.PIPE, start_new_session=True)
        self.addCleanup(proc.stdout.close)
        self.assertEqual(proc.stdout.readline().strip(), b"ready")
        os.killpg(proc.pid, signal.SIGINT)
        self.assertEqual(proc.wait(timeout=10), 0)
        self.assertTrue(marker.exists())


if __name__ == "__main__":
    unittest.main()
