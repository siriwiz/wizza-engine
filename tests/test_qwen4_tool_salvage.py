"""Unit tests for Qwen4 unclosed tool-call salvaging (PR #26)."""
from __future__ import annotations

import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
for sub in (ROOT / "server", ROOT / "native-v2" / "qwen4"):
    s = str(sub)
    if s not in sys.path:
        sys.path.insert(0, s)

import qwen4_native_bridge as bridge  # noqa: E402

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "create_file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    }
]


class TestQwen4ToolSalvage(unittest.TestCase):
    def _run(self, raw: str, cancelled: bool = False):
        cleaned, calls = bridge._parse_qwen4_tools(raw, TOOLS)
        return bridge._salvage_tools(raw, TOOLS, cleaned, calls, cancelled=cancelled)

    def test_well_formed_call_returns_call_without_lost_text(self):
        raw = (
            "<tool_call>\n<function=create_file>\n"
            "<parameter=path>\na.txt\n</parameter>\n"
            "<parameter=content>\nhello\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        calls, lost = self._run(raw)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "create_file")
        self.assertEqual(lost, "")

    def test_missing_closing_tool_call_tag_is_salvaged(self):
        raw = (
            "<tool_call>\n<function=create_file>\n"
            "<parameter=path>\na.txt\n</parameter>\n"
            "<parameter=content>\nhello\n</parameter>\n"
            "</function>\n"
        )
        calls, lost = self._run(raw)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "create_file")
        self.assertEqual(lost, "")

    def test_valid_call_followed_by_unclosed_call_keeps_valid_and_returns_tail(self):
        good = (
            "<tool_call>\n<function=create_file>\n"
            "<parameter=path>\na.txt\n</parameter>\n"
            "<parameter=content>\nok\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        bad = (
            "\n<tool_call>\n<function=create_file>\n"
            "<parameter=path>\nb.txt\n</parameter>\n"
            "<parameter=content>\ntruncated"
        )
        calls, lost = self._run(good + bad)
        self.assertEqual(len(calls), 1)
        self.assertIn("b.txt", lost)
        self.assertIn("truncated", lost)

    def test_missing_function_tag_is_not_executed_and_returned_as_text(self):
        raw = (
            "<tool_call>\n<function=create_file>\n"
            "<parameter=path>\na.txt\n</parameter>\n"
            "<parameter=content>\nhi\n</parameter>\n"
        )
        calls, lost = self._run(raw)
        self.assertEqual(calls, [])
        self.assertEqual(lost, raw)

    def test_cancelled_generation_is_never_repaired(self):
        raw = (
            "<tool_call>\n<function=create_file>\n"
            "<parameter=path>\na.txt\n</parameter>\n"
            "<parameter=content>\nhello\n</parameter>\n"
            "</function>"
        )
        calls, lost = self._run(raw, cancelled=True)
        self.assertEqual(calls, [])
        self.assertEqual(lost, raw)

    def test_unknown_tool_is_not_executed_and_returned_as_text(self):
        raw = (
            "<tool_call>\n<function=delete_everything>\n"
            "<parameter=path>\n/\n</parameter>\n"
            "</function>"
        )
        calls, lost = self._run(raw)
        self.assertEqual(calls, [])
        self.assertEqual(lost, raw)


if __name__ == "__main__":
    unittest.main()
