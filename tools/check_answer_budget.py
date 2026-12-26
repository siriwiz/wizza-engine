"""Check Wizza chat output budgeting without a model or a GPU."""
import sys
import threading
import unittest
from unittest.mock import patch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
import wizza_server as server
from wizza_tokenizer import WizzaTokenizer


class Tokens:
    eos_ids = {99}
    think_end_id = 98
    special_id_set = {98, 99}

    def render_chat_prompt(self, messages, **kwargs):
        _, thinking = WizzaTokenizer._normalize_effort(kwargs["reasoning_effort"], kwargs["enable_thinking"])
        return "test", [1, 2], thinking

    def decode(self, ids, **kwargs):
        return "test"

    def encode(self, s, **kwargs):
        return [3, 98, 4] if "</think>" in s else [4]

    def token_to_bytes(self, tid, **kwargs):
        return {7: b"Y", 8: b"!", 9: b"?"}.get(tid, b"x")


class ScriptedEngine:
    def __init__(self, stages):
        self.max_context = 262144
        self.stages = iter(stages)
        self.last_done = {}
        self.calls = []
        self.recoveries = 0

    def generate(self, ids, limit, sampling, cancel_ev, **options):
        self.calls.append((ids, limit, options["thinking_limit"]))
        yield from next(self.stages)

    def note_reasoning_recovery(self):
        self.recoveries += 1


class BudgetTests(unittest.TestCase):
    def chat(self, *stages, limit=48, context=262144, **options):
        rt = server._WizzaServerRuntime.__new__(server._WizzaServerRuntime)
        rt.tok, rt.engine = Tokens(), ScriptedEngine(stages)
        rt.engine.max_context = context
        rt.default_effort, rt.engine_kind, rt.loop_recovery = "off", "wizza", "recover"
        events = list(rt.generate_chat_stream(
            [{"role": "user", "content": "test"}], max_tokens=limit,
            sampling={}, reasoning_effort="xhigh", **options,
        ))
        self.calls = rt.engine.calls
        self.meta = events[0][1]
        self.done = events[-1][1]
        self.assertEqual(events[-1][0], "done")
        self.assertEqual(self.done["reasoning_recoveries"], rt.engine.recoveries)
        self.assertLessEqual(self.done["completion_tokens"], self.meta["max_tokens"])
        return "".join(data for kind, data in events if kind == "content")

    def test_native_profile(self):
        self.assertIsNone(server._message_thinking({"reasoning_effort": "xhigh"}))
        self.assertFalse(server._message_thinking({"thinking": {"type": "disabled"}, "reasoning_effort": "high"}))
        self.assertTrue(server._message_thinking({"thinking": {"type": "enabled"}}))
        self.assertFalse(server._message_thinking({}))
        defaults = server._apply_qwen4_sampling_defaults({}, True, native=True)
        self.assertEqual(defaults["temperature"], 1.0)
        self.assertEqual(defaults["top_p"], 0.95)
        opts = {"top_k": 4, "presence_penalty": 0.4, "temperature": 0.3}
        self.assertEqual(server._apply_qwen4_sampling_defaults(opts, True, is_thai=True, native=True),
                         {**defaults, **opts})
        self.assertEqual(server._apply_qwen4_sampling_defaults({"temperature": 0}, True, native=True),
                         {"temperature": 0})
        self.assertEqual(server._apply_qwen4_sampling_defaults({}, True), server.QWEN4_SAMPLING_THINKING)

    def test_native_bypasses_review_and_scans(self):
        for level in ("high", "xhigh"):
            rt = server._WizzaServerRuntime.__new__(server._WizzaServerRuntime)
            rt.tok, rt.engine = Tokens(), ScriptedEngine([[5] * 300 + [98, 7, 99]])
            rt.default_effort, rt.engine_kind, rt.loop_recovery = "off", "wizza", "recover"
            rt.qwen4_profile, rt.xhigh_code_review = True, True
            with patch.object(server, "_review_code", side_effect=AssertionError("unexpected review")), \
                 patch.object(server, "detect_reasoning_loop", side_effect=AssertionError("unexpected scan")):
                events = list(rt.generate_chat_stream([{"role":"user","content":"Write a Python function."}],
                    max_tokens=1024, sampling={}, qwen4_native=True, reasoning_effort=level))
            self.assertEqual(events[-1][1]["reasoning_tokens"], 300)
            self.assertEqual(events[-1][1]["reasoning_recoveries"], 0)
            self.assertEqual(rt.engine.calls[0][2], server._thinking_limit(1024))
            self.assertEqual([v for k, v in events if k=="content"], ["Y"])

    def test_followup_scope(self):
        code = {"role": "user", "content": "Write a Python function."}
        a = {"role": "assistant", "content": "OK"}
        msg = {"role": "user", "content": "Give a short greeting."}
        self.assertTrue(server._review_code([msg, a, code], None, "xhigh"))
        self.assertFalse(server._review_code([code, a, msg], None, "xhigh"))

    def test_high_recurring_formulas_and_real_loops(self):
        sentence = "check the value of this edge and carry the total into next step "
        changing = " ".join(sentence+" ".join(str(19*i+j) for j in range(19)) for i in range(90))
        self.assertTrue(server.detect_reasoning_loop(changing)[0])
        self.assertFalse(server.detect_reasoning_loop(changing, high_precision=True)[0])
        self.assertTrue(server.detect_reasoning_loop((sentence + "another line ending the example ") * 180, high_precision=True)[0])
        self.assertTrue(server.detect_reasoning_loop("repeat " * 4096, high_precision=True)[0])

    def test_context_and_overrides(self):
        for ctx in (32768, 65536, 131072, 262144):
            self.assertEqual(server._output_limit(ctx, None), ctx // 2)
            self.assertEqual(server._output_limit(ctx, "6144"), 6144)
            self.assertEqual(server._output_limit(ctx, 6144), 6144)
        self.assertEqual(server._thinking_limit(131072), 87381)
        self.assertEqual(server._thinking_limit(6144), 4096)

    def test_extra_high(self):
        for spelling in ("xhigh", "Extra High", "extra-high", "extra_high", "max"):
            effort = server._request_effort({"reasoning": {"effort": spelling}})
            self.assertEqual(WizzaTokenizer._normalize_effort(effort, None), ("xhigh", True))
            self.assertEqual(WizzaTokenizer._normalize_effort(effort, False), ("off", False))
        self.assertEqual(server._request_effort({"reasoning_effort": "high", "reasoning": {"effort": "xhigh"}}), "high")

    def test_hold_and_legacy(self):
        for first in ([5, 6] * 16, [5, 6] * 22):
            self.assertEqual(self.chat(first, [7, 8, 99]), "Y!")
            self.assertEqual(self.calls[0], ([1, 2], 48, 32))
            self.assertEqual(self.calls[1], ([1, 2] + first[:32] + [3, 98, 4], 13, None))
            self.assertEqual(self.done["reasoning_tokens"], 35)
            self.assertEqual(self.done["completion_tokens"], 37)

    def test_prompt_and_requested_budget(self):
        self.assertEqual(self.chat([5, 6], [7, 99], limit=131072, context=58, requested_thinking_budget=2), "Y")
        self.assertEqual(self.calls[0], ([1, 2], 48, 2))
        self.assertEqual(self.calls[1][1], 43)
        self.assertEqual(server._completion_details(self.done),
                         {"reasoning_tokens": 2, "server_inserted_tokens": 3})
        with self.assertRaises(server.EngineError):
            self.chat([], context=10)

    def test_early_end(self):
        self.assertEqual(self.chat([5, 98] + [7, 8] * 19 + [99]), "Y!" * 19)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.done["finish_reason"], "stop")

    def test_blank_after_thinking(self):
        for first in ([5, 99], [5, 98, 99]):
            self.assertEqual(self.chat(first, [7, 99]), "Y")
            self.assertEqual(self.done["reasoning_recoveries"], 1)

    def test_extra_high_does_not_interrupt_repetition(self):
        # Exercise both the single-token and the multi-passage checks.
        for ids in ([5] * (server.REPEAT_TOKEN_STOP_THINK + 1),
                    [5, 6] * server.LOOP_CHECK_EVERY):
            with patch.object(server, "detect_reasoning_loop", side_effect=AssertionError("unexpected scan")):
                self.assertEqual(self.chat(ids + [98, 7, 99], limit=4 * len(ids)), "Y")
            self.assertEqual(len(self.calls), 1)
            self.assertEqual(self.done["reasoning_tokens"], len(ids))
            self.assertEqual(self.done["reasoning_recoveries"], 0)

    def test_extra_high_still_reserves_an_answer(self):
        self.assertEqual(self.chat([5] * 400, [7, 99], limit=600), "Y")
        self.assertEqual(self.calls[1][1], 197)
        self.assertEqual(self.done["reasoning_tokens"], 403)
        self.assertEqual(self.done["reasoning_recoveries"], 1)

    def test_review_scope(self):
        code = [{"role": "user", "content": "Write a Python sorting function."}]
        self.assertTrue(server._review_code(code, None, "xhigh"))
        self.assertFalse(server._review_code(code, None, "high"))
        self.assertFalse(server._review_code(code, [{"type": "function"}], "xhigh"))
        self.assertFalse(server._review_code([{"role": "user", "content": "Give a short greeting."}], None, "xhigh"))
        for role in ("developer", "system", "tool"):
            self.assertFalse(server._review_code([{"role": role, "content": "Custom"}, *code], None, "xhigh"))

    def test_review_budget_and_message_integrity(self):
        class RecordingTokens(Tokens):
            def render_chat_prompt(self, messages, **kwargs):
                self.messages = messages
                ids = [1, 2] if messages[0]["role"] == "user" else [1, 4, 2]
                return "test", ids, True

        for enabled, limit, ctx, expected in (
            (False, 512, 1024, [1, 2]), (True, 511, 1024, [1, 2]),
            (True, 512, 522, [1, 2]), (True, 512, 523, [1, 4, 2]),
        ):
            rt = server._WizzaServerRuntime.__new__(server._WizzaServerRuntime)
            rt.tok, rt.engine = RecordingTokens(), ScriptedEngine([[5, 98, 7, 99]])
            rt.engine.max_context = ctx
            rt.default_effort, rt.engine_kind, rt.loop_recovery = "off", "wizza", "recover"
            rt.xhigh_code_review = enabled
            content = "Implement selection sort in TypeScript."
            messages = [{"role": "user", "content": content}]
            events = list(rt.generate_chat_stream(messages, max_tokens=limit, sampling={}, reasoning_effort="xhigh"))
            self.assertEqual(rt.engine.calls[0][:2], (expected, limit))
            self.assertEqual(messages, [{"role": "user", "content": content}])
            self.assertEqual(events[-1][1]["prompt_tokens"], len(expected))
            self.assertEqual(events[-1][1]["finish_reason"], "stop")

    def test_stalled_review(self):
        line = "A sufficiently long repeated sentence.\n"
        for size in (1, 4, 13, 1024):
            guard = server._StalledReview()
            first = line * 15
            for i in range(0, len(first), size):
                self.assertFalse(guard.feed(first[i:i+size]))
            self.assertTrue(guard.feed(line))
        guard = server._StalledReview()
        self.assertFalse(guard.feed("}\n" * 100))
        self.assertFalse(guard.feed((line * 15 + "another line\n") * 8))
        self.assertFalse(guard.feed(("x" * 1025 + "\n") * 30))
        self.assertFalse(guard.feed("".join(f"{i} {line}" for i in range(100))))
        block = "".join(f"{i} {line}" for i in range(144))
        self.assertFalse(guard.feed(block * 3))
        self.assertTrue(guard.feed(block + block[:1600]))
        self.assertFalse(server._StalledReview().feed("a\nb\nc\n" * 50))

    def test_review_resume_preserves_thinking_and_budget(self):
        class ReviewTokens(Tokens):
            def token_to_bytes(self, tid, **kwargs):
                if tid == 6:
                    return b"A sufficiently long repeated sentence.\n"
                return super().token_to_bytes(tid, **kwargs)

        for enabled, limit, resumed in ((True, 4096, True), (False, 4096, False), (True, 1600, False)):
            rt = server._WizzaServerRuntime.__new__(server._WizzaServerRuntime)
            first = [5] * 1008 + [6] * 32 + [98, 7, 99]
            rt.tok = ReviewTokens()
            rt.engine = ScriptedEngine([first, [6] * 64 + [98, 7, 99]])
            rt.default_effort, rt.engine_kind, rt.loop_recovery = "off", "wizza", "recover"
            rt.xhigh_code_review = enabled
            events = list(rt.generate_chat_stream(
                [{"role": "user", "content": "Write a Python function."}],
                max_tokens=limit, sampling={}, reasoning_effort="xhigh",
            ))
            self.assertEqual(len(rt.engine.calls), 2 if resumed else 1)
            if resumed:
                ids, remaining, thinking = rt.engine.calls[1]
                used = 1008 + 16 + 1 + 1  # first repeated line follows the unterminated prefix
                self.assertEqual(ids[-1], 4)
                self.assertEqual(remaining, limit - used)
                self.assertEqual(thinking, server._thinking_limit(limit) - used)
                self.assertEqual(events[-1][1]["reasoning_tokens"], used + 64)
            self.assertEqual("".join(v for k,v in events if k == "content"), "Y")
            self.assertEqual(events[-1][1]["reasoning_recoveries"], 0)

    def test_review_specialization(self):
        general = server._review_instruction("Write a JavaScript sorting routine.")
        self.assertEqual(general, server._CODE_REVIEW)
        for word in ("updates", "OVERWRITE", "assignment by mutation", "decrement"):
            hint = server._review_instruction("Implement concurrent " + word + ".")
            self.assertTrue(hint.startswith(general))
            self.assertIn("exactly once", hint)
        self.assertEqual(server._review_instruction("Compute an assignment."), general)
        self.assertEqual(server._review_instruction("x" * 8192 + " updates"), general)
        self.assertFalse(server._NO_MARKDOWN.search("Use markdown but no comments."))
        self.assertFalse(server._NO_MARKDOWN.search("No code. Add markdown headings."))

    @patch("builtins.print")
    def test_raw_code_tail_splits(self, _log):
        code = "function f() { return `value`; }\n"
        for case, expected in (
            (code + "```", code), (code + "\r\n```\r\n", code + "\r\n"),
            (code + "`", code + "`"), (code + "``", code + "``"),
            (code + "```\nmore", None), (code + "```js\nmore", None),
            ("```js\n" + code * 8 + "```", code * 8),
            ("  \n```TypeScript\r\n" + code + "```\n", code),
            ("```python\n" + code + "```", None),
            ("```", None), ("  \n", None), ("\n```js\nconst a = 1\n```", "const a = 1\n"), ("const x = '```';\n" + code + "```", None),
            ("text\n```", None), (code, None),
        ):
            for split in range(len(case) + 1):
                tail = server._RawCodeTail()
                out = tail.feed(case[:split]) + tail.feed(case[split:]) + tail.finish()
                self.assertEqual(out, expected if expected is not None else case)
        self.assertEqual(server._RawCodeTail().feed("function f"), "function f")

    def test_raw_code_policy(self):
        class Pieces(Tokens):
            def token_to_bytes(self, tid, **kwargs):
                return {7: b"function f() {}\n", 8: b"`"}.get(tid, b"x")
        for request, stops, strip in (
            ("No markdown.", None, True),
            ("No explanation, examples, imports or markdown.", None, True),
            ("Without code fences.", None, True),
            ("No markdown.", ["END"], False),
            ("Include a markdown explanation.", None, False),
        ):
            rt = server._WizzaServerRuntime.__new__(server._WizzaServerRuntime)
            rt.tok, rt.engine = Pieces(), ScriptedEngine([[5, 98, 7, 8, 8, 8, 99]])
            rt.default_effort, rt.engine_kind, rt.loop_recovery = "off", "wizza", "recover"
            rt.xhigh_code_review = True
            events = list(rt.generate_chat_stream(
                [{"role": "user", "content": "Implement a JavaScript function. " + request}],
                max_tokens=512, sampling={}, reasoning_effort="xhigh", stops=stops,
            ))
            self.assertEqual("".join(v for k,v in events if k == "content"),
                             "function f() {}\n" + ("" if strip else "```"))
            self.assertEqual(events[-1][1]["completion_tokens"], 6)

    def test_cancel(self):
        cancel = threading.Event()

        def stage():
            yield from [5, 6] * 16
            cancel.set()

        self.assertEqual(self.chat(stage(), cancel_ev=cancel), "")
        self.assertEqual(len(self.calls), 1)

    def test_direct_and_stop(self):
        self.assertEqual(self.chat([7, 8, 9, 99], stops=["!?"], enable_thinking=False), "Y")
        self.assertEqual(self.calls[0][2], None)
        self.assertEqual(self.chat([7, 99], context=25), "Y")
        self.assertFalse(self.meta["thinking_on"])


if __name__ == "__main__":
    unittest.main()
