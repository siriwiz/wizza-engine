"""Linux terminal input, process stop and launch script checks. Uses only dummy processes."""
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
import io
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
sys.path.insert(0, str(ROOT / "tools"))

LISTENER = """import signal, socket, subprocess, sys, time
if "ignore" in sys.argv:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
if "engine" in sys.argv:
    subprocess.Popen(["sleep", "60"], executable=sys.argv[sys.argv.index("engine") + 1])
s = socket.socket()
s.bind(("127.0.0.1", 0))
s.listen()
print(s.getsockname()[1], flush=True)
time.sleep(60)
"""


@unittest.skipUnless(sys.platform == "linux", "Linux terminals only")
class KeyboardTests(unittest.TestCase):
    def setUp(self):
        import pty
        self.master, self.slave = pty.openpty()
        self.addCleanup(os.close, self.master)
        self.addCleanup(os.close, self.slave)

    def read(self, data):
        from wizza_console import keyboard
        with keyboard(self.slave) as keys:
            os.write(self.master, data)
            time.sleep(.05)
            out = []
            while keys.kbhit():
                out.append(keys.getwch())
        return "".join(out)

    def test_keys(self):
        for data, want in ((b"\x1b[A", "\0H"), (b"\x1b[B", "\0P"), (b"\x1bOA", "\0H"),
                           (b"\x1b[5~", "\0I"), (b"\x1b[6~", "\0Q"), (b"\x1b[H", "\0G"),
                           (b"\x1b[F", "\0O"), (b"\x1b[1~", "\0G"), (b"\x1b[4~", "\0O"),
                           (b" ", " "), (b"qR", "qR"), (b"\r", "\r"), (b"\n", "\r"),
                           (b"\x7f", "\x08"), (b"\x1b", "\x1b"), (b"\x1b[3~x", "x"),
                           (b"\x1b[1;5H", "\0G"), (b"\x1b[6;5~", "\0Q"),
                           ("àz".encode(), "z")):
            with self.subTest(data=data):
                self.assertEqual(self.read(data), want)

    def test_input_closed_inside_escape_sequence(self):
        from wizza_console import _TerminalKeys
        reader, writer = os.pipe()
        self.addCleanup(os.close, reader)
        os.write(writer, b"\x1b[")
        os.close(writer)

        def hung(*_):
            raise AssertionError("getwch never returned")
        previous = signal.signal(signal.SIGALRM, hung)
        self.addCleanup(signal.signal, signal.SIGALRM, previous)
        self.addCleanup(signal.alarm, 0)
        signal.alarm(2)
        keys = _TerminalKeys(reader)
        self.assertEqual(keys.getwch() + keys.getwch(), "\x1b[")
        with self.assertRaises(EOFError):
            keys.getwch()

    def test_terminal_restored_after_exception_and_interrupt(self):
        import termios
        from wizza_console import keyboard
        before = termios.tcgetattr(self.slave)
        for error in (RuntimeError, KeyboardInterrupt):
            with self.assertRaises(error):
                with keyboard(self.slave):
                    self.assertNotEqual(termios.tcgetattr(self.slave), before)
                    raise error
            self.assertEqual(termios.tcgetattr(self.slave), before)


@unittest.skipUnless(sys.platform == "linux", "Linux process handling only")
class StopTests(unittest.TestCase):
    def setUp(self):
        import wizza_ctl
        self.ctl = wizza_ctl
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        for name in ("server", "bin", "logs", "other/server"):
            (self.root / name).mkdir(parents=True)
        self.server = self.root / "server" / "wizza_server.py"
        self.server.write_text(LISTENER)
        self.engine = self.root / "bin" / "wizza-engine"
        shutil.copy(shutil.which("sleep"), self.engine)
        for mock in (patch.object(wizza_ctl, "WIZZA_ROOT", self.root),
                     patch.object(wizza_ctl, "SERVER_PY", self.server),
                     patch.object(wizza_ctl, "PID_FILE", self.root / "logs" / "wizza-server.pid"),
                     patch.object(wizza_ctl, "STOP_GRACE_S", 1.0)):
            mock.start()
            self.addCleanup(mock.stop)

    def spawn(self, script, *args, cwd=None, options=()):
        proc = subprocess.Popen([sys.executable, "-B", *options, str(script), *args], cwd=cwd or self.root,
                                stdout=subprocess.PIPE, text=True)
        def end():
            proc.kill()
            proc.wait()
            proc.stdout.close()
        self.addCleanup(end)
        return proc, int(proc.stdout.readline())

    def stop(self, port):
        out = io.StringIO()
        with redirect_stdout(out):
            rc = self.ctl.cmd_stop({"port": port})
        return rc, out.getvalue()

    def free(self, port):
        with socket.socket() as s:
            return s.connect_ex(("127.0.0.1", port)) != 0

    def children(self, pid):
        return [int(p) for p in Path(f"/proc/{pid}/task/{pid}/children").read_text().split()]

    def dead(self, pid):
        try:
            return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z"
        except OSError:
            return True

    def test_stops_server_and_engine_child(self):
        # A relative script path is what start-wizza-linux.sh produces.
        proc, port = self.spawn("server/wizza_server.py", "engine", str(self.engine))
        child, = self.children(proc.pid)
        rc, text = self.stop(port)
        self.assertEqual(rc, 0, text)
        self.assertIn("stopped", text)
        self.assertEqual(proc.wait(timeout=2), -signal.SIGTERM)
        self.assertTrue(self.dead(child))
        self.assertTrue(self.free(port))

    def test_stops_server_started_by_desktop(self):
        proc, port = self.spawn(self.server, options=("-u", "-X", "utf8"))
        self.assertEqual(self.stop(port)[0], 0)
        self.assertTrue(self.dead(proc.pid))

    def test_stops_engine_started_during_shutdown(self):
        proc, port = self.spawn(self.server)
        late = []
        real = self.ctl._signal_and_wait

        def signal_and_wait(targets, sig, wait_s):
            real(targets, sig, wait_s)
            if not late:
                late.append(subprocess.Popen([str(self.engine), "60"]))
                self.addCleanup(late[0].wait)
                self.addCleanup(late[0].kill)
                time.sleep(0.2)
        with patch.object(self.ctl, "_signal_and_wait", signal_and_wait):
            self.assertEqual(self.stop(port)[0], 0)
        self.assertTrue(self.dead(late[0].pid))

    def test_sigkill_after_bounded_wait(self):
        proc, port = self.spawn(self.server, "ignore")
        rc, text = self.stop(port)
        self.assertEqual(rc, 0, text)
        self.assertEqual(proc.wait(timeout=2), -signal.SIGKILL)
        self.assertTrue(self.free(port))

    def test_foreign_listener_is_left_alone(self):
        other = self.root / "other" / "server" / "wizza_server.py"
        other.write_text(LISTENER)
        proc, port = self.spawn(other)
        self.ctl.PID_FILE.write_text(str(proc.pid))
        rc, text = self.stop(port)
        self.assertEqual(rc, 1, text)
        self.assertIn(f"port {port}", text)
        self.assertIn(str(proc.pid), text)
        self.assertIsNone(proc.poll())
        self.assertFalse(self.free(port))

    def test_not_running(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        rc, text = self.stop(port)
        self.assertEqual(rc, 0)
        self.assertIn("not running", text)

    def test_status_omits_absent_gpu(self):
        with patch.object(self.ctl, "_http_json", return_value=(200, {"status": "online"})):
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(self.ctl.cmd_status({}), 0)
        self.assertNotIn("GPU VRAM", out.getvalue())

    def test_start_detaches_without_windows_flags(self):
        self.server.write_text("import time\ntime.sleep(30)\n")
        logs = self.root / "logs"
        with patch.object(self.ctl, "LOGS_DIR", logs), \
                patch.object(self.ctl, "GATEWAY_LOG", logs / "g.log"), \
                patch.object(self.ctl, "HYPERCORE_LOG", logs / "h.log"), \
                patch.object(self.ctl, "_http_json", side_effect=[(0, None), (200, {})]), \
                patch.object(self.ctl, "cmd_status", return_value=0), redirect_stdout(io.StringIO()):
            self.assertEqual(self.ctl.cmd_start({}, 5, True), 0)
        pid = int(self.ctl.PID_FILE.read_text())
        self.assertEqual(os.getsid(pid), pid)
        os.kill(pid, signal.SIGKILL)
        os.waitpid(pid, 0)


@unittest.skipUnless(sys.platform == "linux", "Linux launch script")
class ScriptTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        shutil.copy(ROOT / "start-wizza-linux.sh", self.root)
        self.stub(".venv/bin/python", '[[ "$1" == "-c" ]] && exit "${NO_DEPS:-0}"\necho "py $*"')
        for name in ("build-dgx-spark.sh", "build-linux-hip.sh"):
            self.stub("native-v2/" + name, f'echo "build {name} $*"')

    def stub(self, name, body):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/usr/bin/env bash\n" + body + "\n")
        path.chmod(0o755)

    def run_script(self, *args, **env):
        return subprocess.run(["bash", str(self.root / "start-wizza-linux.sh"), *args],
                              capture_output=True, text=True, env=dict(os.environ, **env))

    def test_commands(self):
        self.stub("bin/wizza-engine", "")
        for args, want in ((["menu"], "py server/wizza_launcher.py"),
                           (["menu", "models"], "py server/wizza_launcher.py models"),
                           (["monitor", "--once"], "py server/wizza_launcher.py monitor --once"),
                           (["stop"], "py tools/wizza_ctl.py stop"),
                           (["stop", "--help"], "py tools/wizza_ctl.py stop --help"),
                           ([], "py server/wizza_server.py --model hyper"),
                           (["focus", "--port", "1"], "py server/wizza_server.py --model focus --port 1")):
            with self.subTest(args=args):
                result = self.run_script(*args)
                self.assertEqual((result.returncode, result.stdout.strip()), (0, want), result.stderr)

    def test_missing_dependency(self):
        result = self.run_script("menu", NO_DEPS="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("python3 -m venv .venv", result.stderr)
        self.assertIn(".venv/bin/python -m pip install -r requirements.txt", result.stderr)
        self.assertNotIn("py server", result.stdout)
        self.assertEqual(self.run_script("stop", NO_DEPS="1").returncode, 0)

    def test_nvidia_build(self):
        self.stub("fake/nvidia-smi", "exit 0")
        result = self.run_script(PATH=f"{self.root / 'fake'}:{os.environ['PATH']}")
        self.assertIn("build build-dgx-spark.sh \n", result.stdout, result.stderr)

    def test_explicit_cuda_archs_without_visible_gpu(self):
        self.stub("native-v2/build-dgx-spark.sh", 'echo "cuda $CUDA_ARCHS"')
        result = self.run_script(CUDA_ARCHS="120")
        self.assertIn("cuda 120\n", result.stdout, result.stderr)

    def test_nemo_and_mistral5_build_native_nemo_only(self):
        self.stub("native-nemo/build-cuda-linux.sh", 'echo "nemo-build $CUDA_ARCHS"')
        for target in ("nemo", "mistral5"):
            with self.subTest(target=target):
                result = self.run_script(target)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("nemo-build native\n", result.stdout)
                self.assertNotIn("build build-dgx-spark.sh", result.stdout)
                self.assertNotIn("build build-linux-hip.sh", result.stdout)
                self.assertIn(f"py server/wizza_server.py --model {target}", result.stdout)

    def test_nemo_existing_binary_skips_build(self):
        self.stub("native-nemo/build-cuda-linux.sh", 'echo "nemo-build $CUDA_ARCHS"')
        self.stub("bin/nemo-cuda-v2/wizza-gguf", "")
        result = self.run_script("nemo")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("nemo-build", result.stdout)
        self.assertIn("py server/wizza_server.py --model nemo", result.stdout)

    def test_amd_build(self):
        if (not os.path.exists("/dev/kfd") or not os.path.isdir("/opt/rocm")
                or os.path.exists("/dev/nvidiactl") or shutil.which("nvidia-smi")):
            self.skipTest("Needs an AMD-only ROCm host")
        self.assertIn("build build-linux-hip.sh q4_lite", self.run_script().stdout)
        self.stub("bin/wizza-engine", "")
        self.assertIn("build build-linux-hip.sh flash_next", self.run_script("flashnext").stdout)


if __name__ == "__main__":
    unittest.main()
