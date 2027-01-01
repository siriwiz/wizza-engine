"""Offline checks for tools/bench_profiles.py against a mock OpenAI server."""
from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import re
import sys
import threading
import time
import unittest

import bench_profiles as bench
import check_quality as quality

ROOT = Path(__file__).resolve().parents[1]
QUALITY_ANSWERS = {
    "warm": "5",
    "math": "802",
    "json": json.dumps([{"id": i, "square": i * i} for i in range(1, 13)]),
    "thai": "มีลูกแก้ว 35 ลูก",
    "logic": "7",
    "code": "def claim(conn, job_id):\n    return True",
    "sql": "UPDATE jobs SET state = 'running' WHERE id = 7 AND state = 'queued' RETURNING id;",
}
PROMPT_TO_TASK = {prompt: name for name, prompt in quality.tasks}


class MockState:
    def __init__(self):
        self.lock = threading.Lock()
        self.api_key = "test-key"
        self.model = "wizza/mock-model"
        self.max_context = 1_000_000
        self.chunk_delay = 0.002
        self.active = 0
        self.max_active = 0
        self.requests = []
        self.quality_overrides = {}

    def record_request(self, body):
        with self.lock:
            self.requests.append(body)
            self.active += 1
            self.max_active = max(self.max_active, self.active)

    def finish_request(self):
        with self.lock:
            self.active -= 1


class MockHandler(BaseHTTPRequestHandler):
    server_version = "MockWizza/1.0"

    def log_message(self, fmt, *args):
        return

    @property
    def state(self) -> MockState:
        return self.server.state

    def _authorized(self) -> bool:
        if not self.state.api_key:
            return True
        auth = self.headers.get("Authorization") or ""
        return auth == f"Bearer {self.state.api_key}"

    def _send_json(self, status, payload):
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if not self._authorized():
            self._send_json(401, {"error": {"message": "Unauthorized", "type": "authentication_error"}})
            return
        path = self.path.split("?", 1)[0]
        if path == "/health":
            self._send_json(200, {"status": "ok"})
            return
        if path == "/v1/models":
            self._send_json(200, {"object": "list", "data": [{
                "id": self.state.model,
                "object": "model",
                "max_model_len": self.state.max_context,
            }]})
            return
        if path == "/api/wizza/telemetry":
            self._send_json(200, {
                "status": "online",
                "engine": "Mock Engine v0",
                "model": self.state.model,
                "max_context": self.state.max_context,
                "gpu": {
                    "name": "Mock GPU",
                    "arch": "Mock (sm_75)",
                    "vram_total_mib": 12288,
                    "vram_used_mib": 4096,
                    "available": True,
                },
                "system": {"ram_total_gib": 60.0},
                "autotune": {"enabled": True, "plan": {"max_context": self.state.max_context}},
            })
            return
        self._send_json(404, {"error": {"message": "Not found"}})

    def _stream(self, chunks, finish_reason, prompt_tokens, completion_tokens, cached_tokens=0):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.end_headers()

        def send(row):
            self.wfile.write(("data: " + json.dumps(row, ensure_ascii=False) + "\n\n").encode("utf-8"))
            self.wfile.flush()

        first = True
        for chunk in chunks:
            delta = {}
            if first:
                delta["role"] = "assistant"
                first = False
            if isinstance(chunk, dict):
                delta["tool_calls"] = [chunk]
            else:
                delta["content"] = chunk
            send({
                "id": "chatcmpl-mock",
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
            })
            time.sleep(self.state.chunk_delay)
        send({
            "id": "chatcmpl-mock",
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
        })
        send({
            "id": "chatcmpl-mock",
            "object": "chat.completion.chunk",
            "choices": [],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                "prompt_tokens_details": {"cached_tokens": cached_tokens},
            },
        })
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def do_POST(self):
        if not self._authorized():
            self._send_json(401, {"error": {"message": "Unauthorized", "type": "authentication_error"}})
            return
        length = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
        except ValueError:
            self._send_json(400, {"error": {"message": "Invalid JSON"}})
            return
        if self.path.split("?", 1)[0] != "/v1/chat/completions":
            self._send_json(404, {"error": {"message": "Not found"}})
            return
        model = str(body.get("model") or "")
        if "fail-model" in model:
            self._send_json(400, {"error": {"message": "mock model failure"}})
            return
        self.state.record_request(body)
        try:
            messages = body.get("messages") or []
            last_user = ""
            for message in reversed(messages):
                if message.get("role") == "user":
                    last_user = str(message.get("content") or "")
                    break
            prompt_text = json.dumps(messages, ensure_ascii=False)
            if body.get("tools"):
                prompt_text += json.dumps(body["tools"], ensure_ascii=False)
            prompt_tokens = max(1, len(prompt_text) // 4)
            cached_tokens = int(prompt_tokens * 0.8) if any(m.get("role") == "assistant" for m in messages) else 0

            if last_user in PROMPT_TO_TASK:
                task = PROMPT_TO_TASK[last_user]
                answer = self.state.quality_overrides.get(task, QUALITY_ANSWERS[task])
                chunks = [answer[i:i + 12] for i in range(0, len(answer), 12)] or [answer]
                self._stream(chunks, "stop", prompt_tokens, len(chunks), cached_tokens)
                return

            marker = re.search(r"marker (MK-[A-F0-9]+) has vault code (\d+)", last_user)
            if marker and "What is the vault code recorded for marker" in last_user:
                code = marker.group(2)
                self._stream([code[:2], code[2:4], code[4:]], "stop", prompt_tokens, 3, cached_tokens)
                return

            if last_user.startswith("Now explain in two short sentences"):
                chunks = ["That code protects the archive. ", "It marks the important record."]
                self._stream(chunks, "stop", prompt_tokens, len(chunks), cached_tokens)
                return

            if body.get("tools"):
                tool_messages = [m for m in messages if m.get("role") == "tool"]
                if len(tool_messages) == 0:
                    args = json.dumps({"path": "calc.py"})
                    self._stream(
                        [
                            {"index": 0, "id": "call_1", "type": "function",
                             "function": {"name": "read_file", "arguments": args[:8]}},
                            {"index": 0, "function": {"arguments": args[8:]}},
                        ],
                        "tool_calls", prompt_tokens, 2, cached_tokens,
                    )
                    return
                if len(tool_messages) == 1:
                    self._stream(
                        [
                            {"index": 0, "id": "call_2", "type": "function",
                             "function": {"name": "run_tests", "arguments": "{\"command\": \"pytest\"}"}},
                        ],
                        "tool_calls", prompt_tokens, 1, cached_tokens,
                    )
                    return
                chunks = ["Minimal fix: ", "return high ", "instead of value."]
                self._stream(chunks, "stop", prompt_tokens, len(chunks), cached_tokens)
                return

            chunks = ["Mock ", "answer ", "for ", "the ", "profile."]
            self._stream(chunks, "stop", prompt_tokens, len(chunks), cached_tokens)
        finally:
            self.state.finish_request()


class BenchProfileTests(unittest.TestCase):
    def setUp(self):
        self.state = MockState()
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
        httpd.daemon_threads = True
        httpd.state = self.state
        self.httpd = httpd
        self.thread = threading.Thread(target=httpd.serve_forever, args=(0.02,), daemon=True)
        self.thread.start()
        self.addCleanup(self._stop_server)
        self.url = f"http://127.0.0.1:{httpd.server_address[1]}"

    def _stop_server(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = bench.main(list(args))
        return code, out.getvalue(), err.getvalue()

    def test_helpers_and_prompt_shapes(self):
        self.assertEqual(bench._parse_token_count("8k"), 8192)
        self.assertEqual(bench._parse_token_count("128K"), 131072)
        self.assertEqual(bench._parse_token_count("512"), 512)
        self.assertEqual(bench._resolve_profiles(None), ["chat"])
        self.assertEqual(bench._resolve_profiles(["all"]), list(bench.PROFILES))
        self.assertEqual(bench._resolve_profiles(["chat,agentic"]), ["chat", "agentic"])

        prompt1, marker1, code1 = bench._build_long_prompt("run1", 512, 4.0, 0.5)
        prompt2, marker2, code2 = bench._build_long_prompt("run2", 512, 4.0, 0.5)
        self.assertNotEqual(prompt1, prompt2)
        self.assertNotEqual(marker1, marker2)
        self.assertRegex(code1, r"^\d{6}$")
        self.assertIn(f"marker {marker1} has vault code {code1}", prompt1)
        self.assertLess(len(prompt1), 512 * 4.0 * 1.35)
        early, _, _ = bench._build_long_prompt("run1", 1024, 4.0, 0.1)
        late, _, _ = bench._build_long_prompt("run1", 1024, 4.0, 0.9)
        self.assertLess(early.index("IMPORTANT RECORD"), late.index("IMPORTANT RECORD"))

        self.assertIn("return value", bench._simulate_tool("read_file", '{"path": "calc.py"}'))
        self.assertIn("not found", bench._simulate_tool("read_file", '{"path": "missing.py"}'))
        self.assertIn("FAILED", bench._simulate_tool("run_tests", "{}"))
        self.assertIn("unknown tool", bench._simulate_tool("nope", "{}"))
        self.assertIn("not valid JSON", bench._simulate_tool("read_file", "{"))
        self.assertEqual(bench._public({"a": 1, "_clock": {}}), {"a": 1})

    def test_chat_profile_json_fingerprint_and_no_key_leak(self):
        temp = self.tempdir()
        output = temp / "chat.json"
        code, out, err = self.run_cli(
            "--base-url", self.url, "--api-key", "test-key",
            "--profile", "chat", "--repeat", "2", "--max-tokens", "32",
            "--short-prompt-tokens", "64", "--nonce", "fixed",
            "--output", str(output),
        )
        self.assertEqual(code, 0, err)
        self.assertIn("Workload profiles", out)
        self.assertIn("chat ttft=", out)
        self.assertNotIn("test-key", out)
        result = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(result["model"], "wizza/mock-model")
        self.assertEqual(result["fingerprint"]["server"]["engine"], "Mock Engine v0")
        self.assertEqual(result["fingerprint"]["server"]["gpu"]["name"], "Mock GPU")
        chat = result["profiles"]["chat"]
        self.assertEqual(len(chat["attempts"]), 2)
        first = chat["attempts"][0]
        self.assertGreater(first["ttft_ms"], 0)
        self.assertGreater(first["decode_tok_s"], 0)
        self.assertGreater(first["prompt_tokens"], 0)
        self.assertEqual(first["completion_tokens"], 5)
        self.assertTrue(chat["vram"]["available"])
        self.assertEqual(chat["vram"]["peak_vram_used_mib"], 4096)
        prompts = [r["messages"][0]["content"] for r in self.state.requests[-2:]]
        self.assertNotEqual(prompts[0], prompts[1])
        self.assertIn("fixed-chat-0", prompts[0])
        self.assertIn("fixed-chat-1", prompts[1])
        self.assertNotIn("test-key", output.read_text(encoding="utf-8"))

    def tempdir(self):
        import tempfile
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        return Path(temp.name)

    def test_long_context_profile_and_context_skip(self):
        temp = self.tempdir()
        output = temp / "long.json"
        code, out, err = self.run_cli(
            "--base-url", self.url, "--api-key", "test-key",
            "--profile", "long-context", "--contexts", "256", "--max-tokens", "32",
            "--nonce", "fixed", "--output", str(output),
        )
        self.assertEqual(code, 0, err)
        result = json.loads(output.read_text(encoding="utf-8"))
        depth = result["profiles"]["long-context"]["depths"][0]
        self.assertEqual(depth["summary"]["needle_passed"], 1)
        attempt = depth["attempts"][0]
        self.assertTrue(attempt["needle_correct"])
        self.assertGreater(attempt["prefill"]["prompt_tokens"], 0)
        self.assertGreater(attempt["prefill"]["prefill_tok_s"], 0)
        self.assertGreater(attempt["followup"]["ttft_ms"], 0)
        self.assertGreater(attempt["followup"]["cached_tokens"], 0)
        self.assertIn("needle 1/1", out)

        self.state.max_context = 512
        code, out, err = self.run_cli(
            "--base-url", self.url, "--api-key", "test-key",
            "--profile", "long-context", "--contexts", "1k", "--max-tokens", "32",
        )
        self.assertEqual(code, 0, err)
        self.assertIn("skipped", out)

    def test_agentic_profile_uses_simulated_tools(self):
        temp = self.tempdir()
        output = temp / "agent.json"
        code, out, err = self.run_cli(
            "--base-url", self.url, "--api-key", "test-key",
            "--profile", "agentic", "--agent-turns", "3", "--max-tokens", "32",
            "--output", str(output),
        )
        self.assertEqual(code, 0, err)
        result = json.loads(output.read_text(encoding="utf-8"))
        agent = result["profiles"]["agentic"]
        self.assertEqual(len(agent["turns"]), 3)
        self.assertEqual(agent["turns"][0]["tool_calls"][0]["name"], "read_file")
        self.assertEqual(agent["turns"][1]["tool_calls"][0]["name"], "run_tests")
        self.assertEqual(agent["summary"]["tool_calls"], 2)
        self.assertEqual(agent["summary"]["tool_names"], ["read_file", "run_tests"])
        self.assertEqual(agent["turns"][2]["tool_calls"], [])
        self.assertEqual(agent["turns"][0]["decode_tok_s"], 0.0)
        self.assertGreater(agent["turns"][2]["decode_tok_s"], 0)
        tool_contents = [
            m["content"] for r in self.state.requests for m in r["messages"] if m.get("role") == "tool"
        ]
        self.assertTrue(any("return value" in text for text in tool_contents))
        self.assertTrue(any("FAILED" in text for text in tool_contents))
        self.assertIn("agentic 3turns", out)

    def test_parallel_profile_overlaps_requests(self):
        self.state.chunk_delay = 0.02
        temp = self.tempdir()
        output = temp / "parallel.json"
        code, out, err = self.run_cli(
            "--base-url", self.url, "--api-key", "test-key",
            "--profile", "parallel", "--parallel-levels", "2", "--repeat", "1",
            "--max-tokens", "32", "--short-prompt-tokens", "64",
            "--output", str(output),
        )
        self.assertEqual(code, 0, err)
        result = json.loads(output.read_text(encoding="utf-8"))
        level = result["profiles"]["parallel"]["levels"][0]
        self.assertEqual(level["concurrency"], 2)
        self.assertGreaterEqual(self.state.max_active, 2)
        summary = level["summary"]
        self.assertGreater(summary["aggregate_tok_s_median"], 0)
        self.assertGreater(summary["per_request_decode_tok_s_median"], 0)
        self.assertEqual(len(level["attempts"][0]["requests"]), 2)
        self.assertIn("parallel 2=", out)

    def test_quality_profile_and_baseline_regression(self):
        temp = self.tempdir()
        output = temp / "quality.json"
        code, out, err = self.run_cli(
            "--base-url", self.url, "--api-key", "test-key",
            "--profile", "quality", "--quality-max-tokens", "64",
            "--output", str(output),
        )
        self.assertEqual(code, 0, err)
        result = json.loads(output.read_text(encoding="utf-8"))
        summary = result["profiles"]["quality"]["summary"]
        self.assertEqual(summary["correct"], 6)
        self.assertEqual(summary["total"], 6)
        self.assertEqual(summary["strict"], 6)
        self.assertTrue(summary["single_claim"])
        self.assertTrue(summary["warm_passed"])
        self.assertIn("6/6 correct", out)
        self.assertIn("6/6 strict", out)

        self.state.quality_overrides = {"math": "999"}
        code, out, err = self.run_cli(
            "--base-url", self.url, "--api-key", "test-key",
            "--profile", "quality", "--quality-max-tokens", "64",
            "--baseline", str(output),
        )
        self.assertEqual(code, 0, err)
        card = out
        self.assertIn("5/6 correct", card)
        self.assertIn("1 regressions", card)
        self.assertTrue(self.state.requests)

    def test_quality_baseline_reads_check_quality_rows(self):
        temp = self.tempdir()
        baseline = temp / "baseline.json"
        rows = [
            {"task": name, "answer": answer, "finish": "stop"}
            for name, prompt in quality.tasks
            for answer in [QUALITY_ANSWERS[name]]
        ]
        baseline.write_text(json.dumps(rows), encoding="utf-8")
        passes = bench._quality_baseline_passes(baseline)
        self.assertTrue(all(passes.values()))
        self.assertEqual(len(passes), len(quality.tasks))

    def test_auth_error_model_error_and_list_profiles(self):
        code, out, err = self.run_cli("--list-profiles")
        self.assertEqual(code, 0)
        self.assertEqual(out.splitlines(), list(bench.PROFILES))

        code, out, err = self.run_cli("--base-url", self.url, "--api-key", "wrong-key",
                                      "--profile", "chat", "--max-tokens", "16")
        self.assertEqual(code, 1)
        self.assertIn("HTTP 401", err)
        self.assertNotIn("wrong-key", err)
        self.assertEqual(out, "")

        code, out, err = self.run_cli(
            "--base-url", self.url, "--api-key", "test-key", "--model", "fail-model",
            "--profile", "chat", "--max-tokens", "16",
        )
        self.assertEqual(code, 1)
        self.assertIn("HTTP 400", err)
        self.assertIn("mock model failure", err)


if __name__ == "__main__":
    unittest.main()
