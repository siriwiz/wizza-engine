"""Portable validation of the v2.5.14 API, vision, and target-only route."""

import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import check_model_list as api
import check_quality as quality
import wizza_autotune as tune
import wizza_server as server
import wizza_vision as vision
import setup_studio_files as installer
from wizza_tokenizer import WizzaTokenizer


class BudgetHTTP(unittest.TestCase):
    setUp = api.ModelListTests.setUp
    request = api.ModelListTests.request

    def test_matching_request_budgets(self):
        calls = []

        def record(messages, **opts):
            calls.append(opts)
            yield from api.reply(messages, **opts)

        self.rt.generate_chat_stream = record
        for endpoint, args in (
            ("chat/completions", {"messages": [{"role": "user", "content": "test"}]}),
            ("completions", {"prompt": "test"}),
            ("responses", {"input": "test"}),
            (
                "messages",
                {
                    "messages": [{"role": "user", "content": "test"}],
                    "thinking": {"type": "enabled", "budget_tokens": 64},
                },
            ),
        ):
            with self.subTest(endpoint=endpoint):
                body = dict(args, reasoning_effort="high", reasoning_budget_tokens=4096)
                status, result = self.request("/v1/" + endpoint, body)
                self.assertEqual(status, 200, result)
                self.assertEqual(calls[-1]["requested_thinking_budget"], 4096)
        for options, budget in (
            ({}, None),
            ({"reasoning": {"budget_tokens": 212}}, 212),
            ({"thinking": {"type": "enabled", "budget_tokens": 2048}}, 2048),
        ):
            status, _ = self.request(
                "/v1/messages",
                dict(args, **options) if options else {"messages": args["messages"]},
            )
            self.assertEqual(status, 200)
            self.assertEqual(calls[-1]["requested_thinking_budget"], budget)

    def test_budget_does_not_reduce_response_allowance(self):
        calls = []

        def record(messages, **options):
            calls.append(options)
            yield from api.reply(messages, **options)

        self.rt.generate_chat_stream = record
        body = dict(
            messages=[dict(role="user", content="test")],
            max_completion_tokens=7500,
            reasoning_effort="high",
            reasoning_budget_tokens=4096,
        )
        self.assertEqual(self.request("/v1/chat/completions", body)[0], 200)
        self.assertEqual(
            (calls[0]["requested_thinking_budget"], calls[0]["max_tokens"]),
            (4096, 7500),
        )
        body.pop("reasoning_budget_tokens")
        self.assertEqual(self.request("/v1/chat/completions", body)[0], 200)
        self.assertIsNone(calls[1]["requested_thinking_budget"])

    def test_invalid_before_streaming(self):
        for value in (True, False, 0, -1, 3.5, "40", []):
            status, _ = self.request(
                "/v1/chat/completions",
                dict(
                    messages=[{"role": "user", "content": "test"}],
                    stream=True,
                    reasoning_budget_tokens=value,
                ),
            )
            self.assertEqual(status, 400)


class Safety(unittest.TestCase):
    def test_default_and_config(self):
        self.assertEqual(server._thinking_limit(10000), 6666)
        self.assertEqual(server._thinking_limit(12000), 8000)
        self.assertIsNone(server._reasoning_budget({}))
        self.assertEqual(
            server._reasoning_budget({"reasoning_budget_tokens": 4096}), 4096
        )

    def test_usage_hides_injected_delimiters(self):
        done = {"reasoning_tokens": 15, "server_inserted_tokens": 3}
        self.assertEqual(server._completion_details(done)["reasoning_tokens"], 12)
        self.assertEqual(
            server._completion_details({"reasoning_tokens": 20}),
            {"reasoning_tokens": 20},
        )

    def test_target_only(self):
        report = SimpleNamespace()
        cfg = dict(
            args=[
                "--native",
                "a",
                "--draft",
                "dflash2",
                "--spec",
                "8",
                "--mtp",
                "b",
                "--lookup-chain",
                "4",
                "--draft-model",
                "pack",
                "--draft-conf",
                "0.3",
                "--kv",
                "int8",
                "--max-context",
                "262144",
            ],
            env={},
        )
        tune.target_only(cfg, report)
        self.assertEqual(
            cfg["args"],
            [
                "--native",
                "a",
                "--kv",
                "int8",
                "--max-context",
                "262144",
                "--spec",
                "2",
                "--suffix-draft",
                "0",
            ],
        )
        self.assertEqual(report.drafter_label, "Native target only")

    def test_repair_exact_layout_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "tokenizer.json").write_text('{"vocab_size":248320}')
            (root / "token_type.json").write_text("[]")
            (root / "merges.txt").write_text("")
            vocab = {
                "<|vision_start|>": 248053,
                "<|vision_end|>": 248054,
                vision.PAD: 248056,
            }
            (root / "vocab.json").write_text(json.dumps(vocab))
            tok = WizzaTokenizer(root)
            self.assertTrue(tok.vision_repaired)
            self.assertEqual(tok.encode(vision.PAD), [248056])
            vocab[vision.PAD] = 248055
            (root / "vocab.json").write_text(json.dumps(vocab))
            tok = WizzaTokenizer(root)
            self.assertFalse(tok.vision_repaired)
            self.assertNotIn(vision.PAD, tok.special_tokens)

    def test_nonblocking_projector_status(self):
        import threading

        gate = threading.Event()
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp) / "sample"
            proj.write_bytes(b"abc")
            with (
                patch.multiple(vision, PROJECTOR=proj, PROJECTOR_SIZE=3, _verified=None, _verifier=None),
                patch.object(installer, "checksum", side_effect=lambda p: gate.wait(3) and installer.digest) as check,
            ):
                try:
                    self.assertIsNone(vision.projector_status())
                    self.assertIsNone(vision.projector_status())
                finally:
                    gate.set()
                    vision._verifier.join(4)
                self.assertTrue(vision.projector_status())
                check.assert_called_once_with(proj)
                proj.write_bytes(b"short")
                self.assertFalse(vision.projector_status())

    def test_corrupt_projector_same_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            enc = root / vision.ENCODER.name
            enc.touch()
            proj = root / "model.gguf"
            proj.write_bytes(b"bad")
            part = proj.with_suffix(".gguf.part")
            part.write_bytes(b"new")
            digest = hashlib.sha256(b"new").hexdigest()
            with (
                patch.multiple(installer, vision=root, projector=proj, digest=digest),
                patch.multiple(vision, PROJECTOR=proj, PROJECTOR_SIZE=3),
                patch.object(
                    installer, "run", side_effect=AssertionError("unexpected network")
                ),
            ):
                self.assertFalse(vision.projector_ready())
                installer.install()
                self.assertTrue(vision.projector_ready())
                self.assertEqual(next(root.glob("*.invalid-*")).read_bytes(), b"bad")

    def test_linux_telemetry(self):
        from io import StringIO
        import wizza_engine

        meter = wizza_engine.WizzaWinSys()
        mem = "MemTotal: 16777216 kB\nMemAvailable: 4194304 kB\n"
        reads = [StringIO(mem), StringIO("cpu 20 0 0 80 0 0 0 0 0 0\n"),
                 StringIO(mem), StringIO("cpu 50 0 0 150 0 0 0 0 10 0\n")]
        with patch.object(wizza_engine.sys, "platform", "linux"), patch("builtins.open", side_effect=reads):
            meter.read()
            state = meter.read()
        self.assertEqual(state["ram_total_gib"], 16)
        self.assertEqual(state["ram_used_gib"], 12)
        self.assertEqual(state["cpu_pct"], 30)

    def test_bad_runtime_probe(self):
        from wizza_router import q4
        import subprocess

        with tempfile.TemporaryDirectory() as temp:
            worker = Path(temp) / "missing"
            for error in (
                OSError("invalid binary"),
                subprocess.TimeoutExpired("probe", 15),
            ):
                with patch.object(subprocess, "run", side_effect=error):
                    self.assertFalse(q4._supports(worker, id(error), (2, 2, 2048, 512)))

    def test_scoring(self):
        self.assertFalse(quality.check("math", "**802**"))
        self.assertTrue(quality.grade("math", "**802**"))
        self.assertFalse(quality.grade("logic", "6"))
        sql = "update jobs set state='running' where state='queued' and id=7 returning id;"
        self.assertTrue(quality.grade("sql", sql))
        self.assertTrue(quality.concurrent_claim(sql))
        self.assertFalse(quality.concurrent_claim(sql + " select 1"))
        self.assertFalse(quality.grade("sql", sql.replace("state='queued' and ", "")))
        self.assertFalse(quality.grade("sql", sql + " select 1"))
        self.assertFalse(
            quality.grade("code", "def claim(conn, job_id):\n    return False")
        )


if __name__ == "__main__":
    unittest.main()
