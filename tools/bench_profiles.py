#!/usr/bin/env python3
"""Optional standalone workload profiles for an OpenAI-compatible server.

Profiles:
    chat          Short chat prompt: TTFT, prefill, decode, peak VRAM
    long-context  Prefill, needle retrieval, and warm follow-up at set depths
    agentic       Multi-turn tool-shaped conversation with simulated results (offline)
    parallel      Concurrent request throughput (default 2 and 4 at once)
    quality       Known-answer prompts with optional saved baseline comparison

Examples:
    python tools/bench_profiles.py --profile chat
    python tools/bench_profiles.py --profile long-context --contexts 8k,32k
    python tools/bench_profiles.py --profile all --repeat 3 --output results.json

The tool only talks to an already running server. It does not change startup,
AutoTune, or any model files.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import sys
import threading
import time
import urllib.error
import urllib.request

PROFILES = ("chat", "long-context", "agentic", "parallel", "quality")
DEFAULT_BASE_URL = "http://127.0.0.1:8090"


class BenchmarkError(RuntimeError):
    """A request or input failed in a way the caller should see."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_token_count(text: str) -> int:
    raw = str(text).strip().lower().replace("_", "")
    if not raw:
        raise ValueError("empty context length")
    scale = 1
    if raw.endswith("k"):
        scale = 1024
        raw = raw[:-1]
    elif raw.endswith("m"):
        scale = 1024 * 1024
        raw = raw[:-1]
    value = float(raw) * scale
    if value <= 0:
        raise ValueError(f"context length must be positive: {text}")
    return int(round(value))


def _csv_ints(text: str) -> list[int]:
    out = []
    for part in str(text).split(","):
        part = part.strip()
        if part:
            out.append(_parse_token_count(part))
    if not out:
        raise ValueError("empty list")
    return out


def _resolve_profiles(values: list[str] | None) -> list[str]:
    if not values:
        return ["chat"]
    chosen: list[str] = []
    for value in values:
        for name in value.split(","):
            name = name.strip().lower()
            if not name:
                continue
            if name == "all":
                expanded = PROFILES
            elif name in PROFILES:
                expanded = (name,)
            else:
                raise ValueError(f"unknown profile {name!r}; choose from {', '.join(PROFILES)} or 'all'")
            for item in expanded:
                if item not in chosen:
                    chosen.append(item)
    if not chosen:
        raise ValueError("no profiles selected")
    return chosen


def _public(result: dict) -> dict:
    return {key: value for key, value in result.items() if not key.startswith("_")}


def _median(values: list[float]) -> float | None:
    clean = sorted(v for v in values if isinstance(v, (int, float)) and v > 0)
    if not clean:
        return None
    mid = len(clean) // 2
    if len(clean) % 2:
        return clean[mid]
    return (clean[mid - 1] + clean[mid]) / 2.0


def _round_or_none(value: float | None, digits: int = 2) -> float | None:
    return None if value is None else round(value, digits)


class Client:
    def __init__(self, base_url: str, api_key: str | None = None, timeout: float = 600.0):
        base = base_url.rstrip("/")
        if base.endswith("/v1"):
            self.v1 = base
            self.origin = base[:-3]
        else:
            self.origin = base
            self.v1 = base + "/v1"
        self.base_url = base
        self.api_key = api_key or ""
        self.timeout = timeout

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _open(self, url: str, data: bytes | None = None, method: str | None = None,
              timeout: float | None = None):
        request = urllib.request.Request(url, data=data, headers=self._headers(), method=method)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            return opener.open(request, timeout=self.timeout if timeout is None else timeout)
        except urllib.error.HTTPError as exc:
            try:
                body = exc.read(600).decode("utf-8", errors="replace").strip()
            except Exception:
                body = ""
            detail = body or str(exc.reason)
            raise BenchmarkError(f"HTTP {exc.code} from {url}: {detail}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            raise BenchmarkError(f"Request to {url} failed: {reason}") from None

    def get_json(self, path: str, timeout: float | None = None) -> dict | list:
        url = self.origin + path
        with self._open(url, method="GET", timeout=timeout) as response:
            raw = response.read().decode("utf-8", errors="replace")
        try:
            return json.loads(raw)
        except ValueError as exc:
            raise BenchmarkError(f"Invalid JSON from {url}: {exc}") from None

    def open_stream(self, body: dict):
        data = json.dumps(body).encode("utf-8")
        return self._open(self.v1 + "/chat/completions", data=data, method="POST")


def _normalize_tool_calls(raw_calls: list | None) -> list[dict]:
    calls = []
    for index, item in enumerate(raw_calls or []):
        if not isinstance(item, dict):
            continue
        fn = item.get("function") if isinstance(item.get("function"), dict) else {}
        calls.append({
            "id": str(item.get("id") or f"call_{index}"),
            "type": str(item.get("type") or "function"),
            "function": {
                "name": str(fn.get("name") or ""),
                "arguments": str(fn.get("arguments") or ""),
            },
        })
    return calls


def _chat_stream(client: Client, model: str, messages: list[dict], *,
                 max_tokens: int | None = 384, temperature: float | None = 0.0,
                 seed: int | None = 42, reasoning_effort: str | None = "off",
                 tools: list[dict] | None = None, extra: dict | None = None) -> dict:
    body: dict = {
        "model": model,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if max_tokens is not None:
        body["max_tokens"] = int(max_tokens)
    if temperature is not None:
        body["temperature"] = float(temperature)
    if seed is not None:
        body["seed"] = int(seed)
    if reasoning_effort is not None:
        body["reasoning_effort"] = reasoning_effort
    if tools:
        body["tools"] = tools
    if extra:
        body.update(extra)

    answer_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_parts: dict[int, dict] = {}
    usage: dict = {}
    finish_reason = "stop"
    first = None
    last = None
    content_chunks = 0
    reasoning_chunks = 0
    tool_chunks = 0
    tool_calls: list[dict] = []

    started = time.perf_counter()
    with client.open_stream(body) as response:
        content_type = response.headers.get_content_type()
        if content_type == "application/json":
            raw = response.read().decode("utf-8", errors="replace")
            try:
                row = json.loads(raw)
            except ValueError as exc:
                raise BenchmarkError(f"Invalid JSON response: {exc}") from None
            if isinstance(row, dict) and row.get("error"):
                raise BenchmarkError(f"Server error: {row['error']}")
            usage = (row.get("usage") if isinstance(row, dict) else None) or {}
            choice = ((row.get("choices") if isinstance(row, dict) else None) or [{}])[0]
            message = choice.get("message") or {}
            answer_parts = [str(message.get("content") or "")]
            reasoning_parts = [str(message.get("reasoning_content") or "")]
            tool_calls = _normalize_tool_calls(message.get("tool_calls"))
            finish_reason = choice.get("finish_reason") or "stop"
            now = time.perf_counter()
            if answer_parts[0] or reasoning_parts[0] or tool_calls:
                first = last = now
            content_chunks = 1 if answer_parts[0] else 0
            reasoning_chunks = 1 if reasoning_parts[0] else 0
            tool_chunks = len(tool_calls)
        else:
            for raw_line in response:
                if not raw_line.startswith(b"data:"):
                    continue
                payload = raw_line[5:].strip()
                if not payload:
                    continue
                if payload == b"[DONE]":
                    break
                try:
                    row = json.loads(payload.decode("utf-8", errors="replace"))
                except ValueError:
                    continue
                if isinstance(row, dict) and row.get("error"):
                    raise BenchmarkError(f"Server error: {row['error']}")
                if isinstance(row, dict) and row.get("usage"):
                    usage = row["usage"]
                for choice in (row.get("choices") or []) if isinstance(row, dict) else []:
                    if choice.get("finish_reason"):
                        finish_reason = choice["finish_reason"]
                    delta = choice.get("delta") or {}
                    chunk_seen = False
                    text = delta.get("content")
                    if isinstance(text, str) and text:
                        answer_parts.append(text)
                        content_chunks += 1
                        chunk_seen = True
                    thinking = delta.get("reasoning_content")
                    if isinstance(thinking, str) and thinking:
                        reasoning_parts.append(thinking)
                        reasoning_chunks += 1
                        chunk_seen = True
                    for tc in delta.get("tool_calls") or []:
                        if not isinstance(tc, dict):
                            continue
                        idx = int(tc.get("index", 0))
                        slot = tool_parts.setdefault(idx, {
                            "id": None,
                            "type": "function",
                            "function": {"name": "", "arguments": ""},
                        })
                        if tc.get("id"):
                            slot["id"] = str(tc["id"])
                        if tc.get("type"):
                            slot["type"] = str(tc["type"])
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            slot["function"]["name"] += str(fn["name"])
                        if fn.get("arguments"):
                            slot["function"]["arguments"] += str(fn["arguments"])
                        tool_chunks += 1
                        chunk_seen = True
                    if chunk_seen:
                        now = time.perf_counter()
                        if first is None:
                            first = now
                        last = now
            tool_calls = _normalize_tool_calls([tool_parts[i] for i in sorted(tool_parts)])
    end = time.perf_counter()

    answer = "".join(answer_parts)
    reasoning = "".join(reasoning_parts)
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    usage_estimated = False
    if completion_tokens <= 0:
        completion_tokens = content_chunks + reasoning_chunks + tool_chunks
        usage_estimated = bool(completion_tokens)
    prompt_details = usage.get("prompt_tokens_details") if isinstance(usage.get("prompt_tokens_details"), dict) else {}
    cached_tokens = int(prompt_details.get("cached_tokens") or 0)
    total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))
    ttft_ms = round((first - started) * 1000.0, 1) if first is not None else None
    if (first is not None and last is not None and last > first and completion_tokens > 1
            and content_chunks + reasoning_chunks > 0):
        decode_tok_s = round((completion_tokens - 1) / (last - first), 2)
    else:
        decode_tok_s = 0.0
    prefill_tok_s = None
    if prompt_tokens > 0 and ttft_ms and ttft_ms > 0:
        prefill_tok_s = round(prompt_tokens / (ttft_ms / 1000.0), 1)
    wall_s = round(end - started, 3)
    return {
        "ttft_ms": ttft_ms,
        "wall_s": wall_s,
        "decode_tok_s": decode_tok_s,
        "prefill_tok_s": prefill_tok_s,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "cached_tokens": cached_tokens,
        "usage_estimated": usage_estimated,
        "finish_reason": finish_reason,
        "answer": answer,
        "reasoning_chars": len(reasoning),
        "tool_calls": tool_calls,
        "stream_chunks": content_chunks + reasoning_chunks + tool_chunks,
        "_clock": {"start": started, "end": end},
    }


def _gpu_fingerprint(telemetry: dict) -> dict:
    gpu = telemetry.get("gpu") if isinstance(telemetry.get("gpu"), dict) else {}
    return {
        "name": gpu.get("name"),
        "arch": gpu.get("arch"),
        "vram_total_mib": gpu.get("vram_total_mib"),
        "available": gpu.get("available"),
    }


def collect_fingerprint(client: Client) -> tuple[dict, str, int | None]:
    fingerprint: dict = {
        "tool": "tools/bench_profiles.py",
        "timestamp": _utc_now(),
        "base_url": client.base_url,
    }
    model_id = None
    context_limit = None
    models_payload = client.get_json("/v1/models")
    data = models_payload.get("data") if isinstance(models_payload, dict) else None
    if not isinstance(data, list) or not data:
        raise BenchmarkError("/v1/models returned no models")
    fingerprint["model_list"] = data
    model_id = str(data[0].get("id")) if data and data[0].get("id") else None
    if not model_id:
        raise BenchmarkError("Could not determine a model id from /v1/models")
    entry = data[0]
    for key in ("max_model_len", "context_length", "max_context_length"):
        if isinstance(entry.get(key), int):
            context_limit = entry[key]
            break
    if context_limit is None and isinstance(entry.get("meta"), dict) and isinstance(entry["meta"].get("n_ctx"), int):
        context_limit = entry["meta"]["n_ctx"]

    try:
        health = client.get_json("/health", timeout=2.0)
        fingerprint["health"] = health
    except BenchmarkError:
        fingerprint["health"] = None
    try:
        telemetry = client.get_json("/api/wizza/telemetry?compact=1", timeout=2.0)
    except BenchmarkError:
        telemetry = None
    if isinstance(telemetry, dict):
        server: dict = {
            "engine": telemetry.get("engine"),
            "model": telemetry.get("model"),
            "max_context": telemetry.get("max_context"),
            "gpu": _gpu_fingerprint(telemetry),
        }
        if isinstance(telemetry.get("system"), dict):
            server["system"] = telemetry["system"]
        if isinstance(telemetry.get("autotune"), dict):
            server["autotune"] = telemetry["autotune"]
        fingerprint["server"] = server
        if isinstance(telemetry.get("max_context"), int):
            context_limit = telemetry["max_context"]
    else:
        fingerprint["server"] = None
    return fingerprint, model_id, context_limit


class VramSampler:
    """Poll optional Wizza telemetry while a profile runs and keep the peak VRAM."""

    def __init__(self, client: Client, interval: float = 0.25):
        self.client = client
        self.interval = interval
        self.peak: float | None = None
        self.total: float | None = None
        self.available = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def _sample(self) -> None:
        try:
            data = self.client.get_json("/api/wizza/telemetry?compact=1", timeout=1.0)
        except BenchmarkError:
            return
        if not isinstance(data, dict):
            return
        gpu = data.get("gpu") if isinstance(data.get("gpu"), dict) else {}
        used = gpu.get("vram_used_mib")
        total = gpu.get("vram_total_mib")
        if isinstance(total, (int, float)) and total > 0:
            with self._lock:
                self.available = True
                self.total = float(total)
                if isinstance(used, (int, float)) and (self.peak is None or used > self.peak):
                    self.peak = float(used)

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            self._sample()

    def __enter__(self) -> "VramSampler":
        self._sample()
        if self.available:
            self._thread = threading.Thread(target=self._loop, name="vram-sampler", daemon=True)
            self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
        self._sample()

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "available": self.available,
                "peak_vram_used_mib": self.peak,
                "vram_total_mib": self.total,
            }


FILLER_WORDS = (
    "amber", "archive", "batch", "catalog", "delta", "entry", "folder", "harbor",
    "index", "journal", "keeper", "ledger", "marker", "notice", "object", "packet",
    "record", "section", "ticket", "value", "window", "yield", "zephyr", "anchor",
)


def _filler_block(nonce: str, approx_chars: int, tag: str) -> list[str]:
    lines: list[str] = []
    total = 0
    i = 0
    offset = int(hashlib.sha256(f"{nonce}:{tag}".encode("utf-8")).hexdigest()[:8], 16)
    while total < approx_chars:
        words = FILLER_WORDS
        line = (
            f"The {words[(i + offset) % len(words)]} "
            f"{words[(i * 5 + 3 + offset) % len(words)]} "
            f"{words[(i * 7 + 5 + offset) % len(words)]} "
            f"{words[(i * 11 + 7 + offset) % len(words)]} record notes a stored item "
            f"with normal status and shelf {i % 97:02d} value {i % 10000:04d}.\n"
        )
        lines.append(line)
        total += len(line)
        i += 1
    return lines


def _build_chat_prompt(nonce: str, target_tokens: int, chars_per_token: float) -> str:
    header = f"Reference notes for run {nonce}:\n"
    question = (
        "\nQuestion: Using the notes above, write a short paragraph of about 120 words "
        "explaining what the notes track and why the run id matters.\n"
    )
    budget = max(200, int(target_tokens * chars_per_token) - len(header) - len(question))
    return header + "".join(_filler_block(nonce, budget, "short")) + question


def _build_long_prompt(nonce: str, target_tokens: int, chars_per_token: float, needle_position: float) -> tuple[str, str, str]:
    marker = "MK-" + hashlib.sha256(f"{nonce}:marker".encode("utf-8")).hexdigest()[:10].upper()
    code = f"{int(hashlib.sha256(f'{nonce}:code'.encode('utf-8')).hexdigest()[:8], 16) % 1000000:06d}"
    header = f"Archive records for run {nonce}. Answer the question at the end using only these records.\n"
    question = f"\nQuestion: What is the vault code recorded for marker {marker}? Reply with only the code.\n"
    needle = f"IMPORTANT RECORD: marker {marker} has vault code {code}.\n"
    budget = max(220, int(target_tokens * chars_per_token) - len(header) - len(question) - len(needle))
    lines = _filler_block(nonce, budget, f"long-{target_tokens}")
    total_chars = sum(len(line) for line in lines)
    cut = max(0.0, min(1.0, needle_position)) * total_chars
    split = 0
    running = 0
    for line in lines:
        if running + len(line) > cut:
            break
        running += len(line)
        split += 1
    body = "".join(lines[:split]) + needle + "".join(lines[split:])
    return header + body + question, marker, code


def run_chat(client: Client, model: str, args, run_nonce: str) -> dict:
    attempts = []
    for repeat_index in range(args.repeat):
        nonce = f"{run_nonce}-chat-{repeat_index}"
        prompt = _build_chat_prompt(nonce, args.short_prompt_tokens, args.chars_per_token)
        result = _chat_stream(
            client, model, [{"role": "user", "content": prompt}],
            max_tokens=args.max_tokens, temperature=args.temperature, seed=args.seed,
            reasoning_effort=args.reasoning_effort,
        )
        result["attempt"] = repeat_index
        attempts.append(result)
    ttft = _median([a["ttft_ms"] for a in attempts if a["ttft_ms"]])
    decode = _median([a["decode_tok_s"] for a in attempts])
    prefill = _median([a["prefill_tok_s"] or 0 for a in attempts])
    wall = _median([a["wall_s"] for a in attempts])
    tokens = _median([a["prompt_tokens"] for a in attempts if a["prompt_tokens"]])
    summary = {
        "attempts": len(attempts),
        "ttft_ms_median": _round_or_none(ttft, 1),
        "decode_tok_s_median": _round_or_none(decode, 2),
        "prefill_tok_s_median": _round_or_none(prefill, 1),
        "wall_s_median": _round_or_none(wall, 3),
        "prompt_tokens_median": _round_or_none(tokens, 0),
    }
    return {"profile": "chat", "attempts": [_public(a) for a in attempts], "summary": summary}


def run_long_context(client: Client, model: str, args, run_nonce: str, context_limit: int | None) -> dict:
    depths = []
    for target in args.contexts:
        depth = {"target_tokens": target, "attempts": []}
        if context_limit and target + args.max_tokens + 1024 > context_limit:
            depth["skipped"] = f"target exceeds model context ({context_limit} tokens)"
            depths.append(depth)
            continue
        for repeat_index in range(args.repeat):
            nonce = f"{run_nonce}-long-{target}-{repeat_index}"
            prompt, marker, code = _build_long_prompt(
                nonce, target, args.chars_per_token, args.needle_position
            )
            messages = [{"role": "user", "content": prompt}]
            try:
                prefill = _chat_stream(
                    client, model, messages,
                    max_tokens=min(args.max_tokens, 32),
                    temperature=args.temperature, seed=args.seed,
                    reasoning_effort=args.reasoning_effort,
                )
                correct = bool(re.search(rf"(?<![A-Za-z0-9]){re.escape(code)}(?![A-Za-z0-9])", prefill["answer"]))
                follow_messages = messages + [
                    {"role": "assistant", "content": prefill["answer"]},
                    {"role": "user", "content": "Now explain in two short sentences why that code matters."},
                ]
                followup = _chat_stream(
                    client, model, follow_messages,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature, seed=args.seed,
                    reasoning_effort=args.reasoning_effort,
                )
                depth["attempts"].append({
                    "attempt": repeat_index,
                    "nonce": nonce,
                    "needle_marker": marker,
                    "needle_code": code,
                    "needle_correct": correct,
                    "prefill": _public(prefill),
                    "followup": _public(followup),
                })
            except BenchmarkError as exc:
                depth["attempts"].append({"attempt": repeat_index, "error": str(exc)})
        ok = [a for a in depth["attempts"] if "error" not in a]
        if ok:
            depth["summary"] = {
                "attempts": len(depth["attempts"]),
                "needle_passed": sum(1 for a in ok if a["needle_correct"]),
                "prefill_tok_s_median": _round_or_none(_median([a["prefill"]["prefill_tok_s"] or 0 for a in ok]), 1),
                "ttft_ms_median": _round_or_none(_median([a["prefill"]["ttft_ms"] or 0 for a in ok]), 1),
                "decode_tok_s_median": _round_or_none(_median([a["prefill"]["decode_tok_s"] for a in ok]), 2),
                "followup_ttft_ms_median": _round_or_none(_median([a["followup"]["ttft_ms"] or 0 for a in ok]), 1),
                "followup_decode_tok_s_median": _round_or_none(_median([a["followup"]["decode_tok_s"] for a in ok]), 2),
                "prompt_tokens_median": _round_or_none(_median([a["prefill"]["prompt_tokens"] for a in ok]), 0),
                "cached_tokens_followup_median": _round_or_none(_median([a["followup"]["cached_tokens"] for a in ok]), 0),
            }
        elif depth["attempts"] and all("error" in a for a in depth["attempts"]):
            depth["error"] = depth["attempts"][-1]["error"]
        depths.append(depth)
    if depths and all("error" in d for d in depths):
        raise BenchmarkError(depths[-1]["error"])
    return {"profile": "long-context", "depths": depths}


AGENT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a repository file.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_repo",
            "description": "Search repository files for a literal string.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run the repository's test command.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
            },
        },
    },
]

AGENT_FILES = {
    "calc.py": (
        "def clamp(value, low, high):\n"
        "    if high < low:\n"
        "        raise ValueError('empty range')\n"
        "    if value < low:\n"
        "        return low\n"
        "    if value > high:\n"
        "        return value\n"
        "    return value\n"
    ),
    "tests/test_calc.py": (
        "from calc import clamp\n\n"
        "def test_inside():\n"
        "    assert clamp(5, 0, 10) == 5\n\n"
        "def test_below():\n"
        "    assert clamp(-3, 0, 10) == 0\n\n"
        "def test_above():\n"
        "    assert clamp(11, 0, 10) == 10\n"
    ),
    "README.md": (
        "# calc\n\n"
        "Small utility package used by the offline workload profile.\n"
        "Run tests with `python -m pytest -q`.\n"
    ),
}

AGENT_SYSTEM = (
    "You are an offline coding agent working in a small Python repository. "
    "Use the provided tools to inspect files and tests. Do not ask the user questions. "
    "Keep each response concise and end with a minimal fix proposal."
)
AGENT_TASK = (
    "The test suite is failing in tests/test_calc.py. Inspect the repository, find the cause, "
    "and propose the minimal fix."
)


def _simulate_tool(name: str, arguments: str) -> str:
    try:
        params = json.loads(arguments or "{}")
        if not isinstance(params, dict):
            params = {}
    except ValueError:
        return "Error: tool arguments were not valid JSON."
    if name == "read_file":
        path = str(params.get("path") or "").lstrip("./")
        if path in AGENT_FILES:
            return AGENT_FILES[path]
        return f"Error: file not found: {path or '(empty)'}. Available: {', '.join(AGENT_FILES)}"
    if name == "search_repo":
        query = str(params.get("query") or "")
        if not query:
            return "Error: empty query."
        hits = []
        for path, content in AGENT_FILES.items():
            for line_no, line in enumerate(content.splitlines(), 1):
                if query.lower() in line.lower():
                    hits.append(f"{path}:{line_no}: {line}")
        return "\n".join(hits[:8]) if hits else "No matches found."
    if name == "run_tests":
        return (
            "FAILED tests/test_calc.py::test_above - AssertionError: assert 11 == 10\n"
            "1 failed, 2 passed in 0.14s"
        )
    return f"Error: unknown tool '{name}'."


def run_agentic(client: Client, model: str, args, run_nonce: str) -> dict:
    messages = [
        {"role": "system", "content": AGENT_SYSTEM},
        {"role": "user", "content": AGENT_TASK},
    ]
    turns = []
    tool_names_seen: list[str] = []
    for turn_index in range(args.agent_turns):
        result = _chat_stream(
            client, model, messages, tools=AGENT_TOOLS,
            max_tokens=args.max_tokens, temperature=args.temperature, seed=args.seed,
            reasoning_effort=args.reasoning_effort,
        )
        calls = result["tool_calls"]
        turn_record = {
            "turn": turn_index + 1,
            "prompt_tokens": result["prompt_tokens"],
            "completion_tokens": result["completion_tokens"],
            "ttft_ms": result["ttft_ms"],
            "decode_tok_s": result["decode_tok_s"],
            "wall_s": result["wall_s"],
            "finish_reason": result["finish_reason"],
            "tool_calls": [
                {"name": c["function"]["name"], "arguments": c["function"]["arguments"]}
                for c in calls
            ],
            "answer_preview": result["answer"][:300],
        }
        turns.append(turn_record)
        if calls:
            messages.append({
                "role": "assistant",
                "content": result["answer"] or None,
                "tool_calls": calls,
            })
            for call in calls:
                name = call["function"]["name"]
                tool_names_seen.append(name)
                messages.append({
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": _simulate_tool(name, call["function"]["arguments"]),
                })
        else:
            messages.append({"role": "assistant", "content": result["answer"]})
            if turn_index + 1 < args.agent_turns:
                simulated = (
                    "Simulated tool results (offline):\n"
                    + AGENT_FILES["calc.py"]
                    + "\n"
                    + _simulate_tool("run_tests", "{}")
                    + "\nContinue and propose the minimal fix."
                )
                messages.append({"role": "user", "content": simulated})
    summary = {
        "turns": len(turns),
        "total_wall_s": round(sum(t["wall_s"] for t in turns), 3),
        "total_prompt_tokens": sum(t["prompt_tokens"] for t in turns),
        "total_completion_tokens": sum(t["completion_tokens"] for t in turns),
        "ttft_ms_by_turn": [t["ttft_ms"] for t in turns],
        "tool_calls": len(tool_names_seen),
        "tool_names": tool_names_seen,
    }
    return {"profile": "agentic", "turns": turns, "summary": summary}


def run_parallel(client: Client, model: str, args, run_nonce: str) -> dict:
    levels = []
    for concurrency in args.parallel_levels:
        level = {"concurrency": concurrency, "attempts": []}
        for repeat_index in range(args.repeat):
            barrier = threading.Barrier(concurrency, timeout=30.0)

            def one(index: int) -> dict:
                nonce = f"{run_nonce}-par-{concurrency}-{repeat_index}-{index}"
                prompt = _build_chat_prompt(nonce, args.short_prompt_tokens, args.chars_per_token)
                try:
                    barrier.wait()
                    return _chat_stream(
                        client, model, [{"role": "user", "content": prompt}],
                        max_tokens=args.max_tokens, temperature=args.temperature, seed=args.seed,
                        reasoning_effort=args.reasoning_effort,
                    )
                except Exception as exc:
                    return {"error": str(exc), "index": index}

            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                results = list(pool.map(one, range(concurrency)))
            ok = [r for r in results if "error" not in r]
            attempt = {
                "attempt": repeat_index,
                "requests": [_public(r) if "error" not in r else r for r in results],
            }
            if ok:
                start = min(r["_clock"]["start"] for r in ok)
                end = max(r["_clock"]["end"] for r in ok)
                span = max(0.001, end - start)
                total_tokens = sum(r["completion_tokens"] for r in ok)
                attempt.update({
                    "span_s": round(span, 3),
                    "total_completion_tokens": total_tokens,
                    "aggregate_tok_s": round(total_tokens / span, 2),
                    "per_request_decode_tok_s_median": _round_or_none(
                        _median([r["decode_tok_s"] for r in ok]), 2
                    ),
                })
            level["attempts"].append(attempt)
        ok_attempts = [a for a in level["attempts"] if "aggregate_tok_s" in a]
        if ok_attempts:
            level["summary"] = {
                "concurrency": concurrency,
                "attempts": len(level["attempts"]),
                "aggregate_tok_s_median": _round_or_none(
                    _median([a["aggregate_tok_s"] for a in ok_attempts]), 2
                ),
                "per_request_decode_tok_s_median": _round_or_none(
                    _median([a["per_request_decode_tok_s_median"] or 0 for a in ok_attempts]), 2
                ),
                "span_s_median": _round_or_none(_median([a["span_s"] for a in ok_attempts]), 3),
            }
        levels.append(level)
    if levels and all(not l.get("summary") for l in levels):
        errors = [r.get("error") for l in levels for a in l["attempts"] for r in a["requests"] if "error" in r]
        raise BenchmarkError(errors[-1] if errors else "parallel profile failed")
    return {"profile": "parallel", "levels": levels}


def _quality_baseline_passes(path: Path) -> dict[str, bool]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        quality_section = (raw.get("profiles") or {}).get("quality") if isinstance(raw.get("profiles"), dict) else None
        if isinstance(quality_section, dict):
            if isinstance(quality_section.get("rows"), list):
                rows = quality_section["rows"]
            else:
                return {
                    row["task"]: bool(row.get("passed"))
                    for row in quality_section.get("tasks", [])
                    if isinstance(row, dict) and "task" in row
                }
        elif isinstance(raw.get("rows"), list):
            rows = raw["rows"]
        else:
            raise BenchmarkError(f"Unrecognized baseline format: {path}")
    elif isinstance(raw, list):
        rows = raw
    else:
        raise BenchmarkError(f"Unrecognized baseline format: {path}")

    try:
        import check_quality as quality
    except ImportError as exc:
        raise BenchmarkError(f"Could not import check_quality: {exc}") from None
    passes = {}
    for row in rows:
        if not isinstance(row, dict) or "task" not in row:
            continue
        task = str(row["task"])
        if "passed" in row:
            passes[task] = bool(row["passed"])
        else:
            answer = str(row.get("answer") or "")
            finish = row.get("finish") or row.get("finish_reason") or "stop"
            try:
                passes[task] = bool(finish == "stop" and quality.grade(task, answer))
            except Exception:
                passes[task] = False
    return passes


def run_quality(client: Client, model: str, args, run_nonce: str) -> dict:
    try:
        import check_quality as quality
    except ImportError:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import check_quality as quality

    rows = []
    for task_name, prompt in quality.tasks:
        extra = {"top_p": 0.95, "top_k": 20, "enable_thinking": True}
        if "flash" not in model.lower():
            extra["qwen4_native"] = True
        try:
            result = _chat_stream(
                client, model, [{"role": "user", "content": prompt}],
                max_tokens=args.quality_max_tokens, temperature=0.0, seed=args.seed,
                reasoning_effort="high", extra=extra,
            )
            answer = result["answer"]
            finish = result["finish_reason"]
            try:
                passed = bool(finish == "stop" and quality.grade(task_name, answer))
            except Exception:
                passed = False
            try:
                strict = bool(finish == "stop" and quality.check(task_name, answer))
            except Exception:
                strict = False
            rows.append({
                "task": task_name,
                "answer": answer,
                "passed": passed,
                "strict": strict,
                "finish_reason": finish,
                "wall_s": result["wall_s"],
                "ttft_ms": result["ttft_ms"],
                "decode_tok_s": result["decode_tok_s"],
                "completion_tokens": result["completion_tokens"],
                "prompt_tokens": result["prompt_tokens"],
            })
        except BenchmarkError as exc:
            rows.append({"task": task_name, "error": str(exc), "passed": False, "strict": False})

    measured = [r for r in rows if r.get("task") != "warm"]
    sql_answer = next((r.get("answer") for r in rows if r.get("task") == "sql" and "answer" in r), "")
    try:
        single_claim = bool(quality.concurrent_claim(sql_answer)) if sql_answer else False
    except Exception:
        single_claim = False
    correct = sum(1 for r in measured if r.get("passed"))
    strict = sum(1 for r in measured if r.get("strict"))
    tasks_summary = [
        {
            "task": r["task"],
            "passed": bool(r.get("passed")),
            "strict": bool(r.get("strict")),
            "finish_reason": r.get("finish_reason"),
            "error": r.get("error"),
        }
        for r in rows
    ]
    summary = {
        "correct": correct,
        "total": len(measured),
        "strict": strict,
        "warm_passed": bool(rows and rows[0].get("passed")),
        "single_claim": single_claim,
        "seconds": round(sum(r.get("wall_s", 0.0) for r in rows), 3),
        "decode_tok_s_median": _round_or_none(
            _median([r["decode_tok_s"] for r in measured if "decode_tok_s" in r]), 2
        ),
    }
    result = {"profile": "quality", "rows": rows, "tasks": tasks_summary, "summary": summary}
    if args.baseline:
        baseline = _quality_baseline_passes(args.baseline)
        current = {r["task"]: bool(r.get("passed")) for r in rows}
        regressions = sorted(
            task for task, okay in current.items()
            if baseline.get(task) and not okay
        )
        improvements = sorted(
            task for task, okay in current.items()
            if task in baseline and not baseline[task] and okay
        )
        missing = sorted(task for task in current if task not in baseline)
        result["baseline"] = {
            "path": str(args.baseline),
            "baseline_passed": sum(1 for value in baseline.values() if value),
            "current_passed": sum(1 for value in current.values() if value),
            "regressions": regressions,
            "improvements": improvements,
            "missing": missing,
        }
    return result


def _format_ms(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1f} ms"


def _format_number(value: float | None, digits: int = 1) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _build_one_line(model: str, results: dict) -> str:
    parts = [f"model={model}"]
    if "chat" in results:
        c = results["chat"]["summary"]
        parts.append(
            f"chat ttft={_format_number(c['ttft_ms_median'], 1)}ms "
            f"decode={_format_number(c['decode_tok_s_median'], 2)}tok/s"
        )
    if "long-context" in results:
        bits = []
        for depth in results["long-context"]["depths"]:
            target = depth["target_tokens"]
            if "summary" in depth:
                s = depth["summary"]
                bits.append(
                    f"{target}:prefill={_format_number(s['prefill_tok_s_median'], 1)}tok/s,"
                    f"followup_ttft={_format_number(s['followup_ttft_ms_median'], 1)}ms,"
                    f"needle={s['needle_passed']}/{s['attempts']}"
                )
            elif "skipped" in depth:
                bits.append(f"{target}:skipped")
            else:
                bits.append(f"{target}:error")
        parts.append("long-context " + (" ".join(bits) if bits else "none"))
    if "agentic" in results:
        a = results["agentic"]["summary"]
        parts.append(
            f"agentic {a['turns']}turns total={a['total_wall_s']:.2f}s tools={a['tool_calls']}"
        )
    if "parallel" in results:
        bits = []
        for level in results["parallel"]["levels"]:
            s = level.get("summary")
            if s:
                bits.append(f"{s['concurrency']}={_format_number(s['aggregate_tok_s_median'], 1)}tok/s")
            else:
                bits.append(f"{level['concurrency']}=error")
        parts.append("parallel " + " ".join(bits))
    if "quality" in results:
        q = results["quality"]["summary"]
        line = f"quality={q['correct']}/{q['total']}"
        if results["quality"].get("baseline"):
            b = results["quality"]["baseline"]
            line += f" regressions={len(b['regressions'])}"
        parts.append(line)
    return "bench_profiles: " + " | ".join(parts)


def _build_card(result: dict) -> str:
    fp = result["fingerprint"]
    server = fp.get("server") or {}
    gpu = server.get("gpu") or {}
    header = f"Workload profiles | {result['timestamp']} | model={result['model']}"
    if server.get("engine"):
        header += f" | engine={server['engine']}"
    if gpu.get("name"):
        header += f" | gpu={gpu['name']}"
    lines = [header]
    results = result["profiles"]
    if "chat" in results:
        s = results["chat"]["summary"]
        lines.append(
            f"  chat         TTFT {_format_ms(s['ttft_ms_median'])} | "
            f"decode {_format_number(s['decode_tok_s_median'], 2)} tok/s | "
            f"prefill {_format_number(s['prefill_tok_s_median'], 1)} tok/s | "
            f"wall {_format_number(s['wall_s_median'], 3)} s"
        )
    if "long-context" in results:
        lines.append("  long-context")
        for depth in results["long-context"]["depths"]:
            target = depth["target_tokens"]
            if "summary" in depth:
                s = depth["summary"]
                lines.append(
                    f"    {target:>7}: prefill {_format_number(s['prefill_tok_s_median'], 1)} tok/s | "
                    f"TTFT {_format_ms(s['ttft_ms_median'])} | "
                    f"follow-up TTFT {_format_ms(s['followup_ttft_ms_median'])} | "
                    f"needle {s['needle_passed']}/{s['attempts']}"
                )
            elif "skipped" in depth:
                lines.append(f"    {target:>7}: skipped ({depth['skipped']})")
            else:
                lines.append(f"    {target:>7}: error ({depth.get('error', 'unknown')})")
    if "agentic" in results:
        a = results["agentic"]["summary"]
        ttfts = ", ".join(_format_ms(v) for v in a["ttft_ms_by_turn"])
        lines.append(
            f"  agentic      {a['turns']} turns | TTFT [{ttfts}] | "
            f"total {a['total_wall_s']:.2f} s | tool calls {a['tool_calls']}"
        )
    if "parallel" in results:
        lines.append("  parallel")
        for level in results["parallel"]["levels"]:
            s = level.get("summary")
            if s:
                lines.append(
                    f"    {s['concurrency']:>2}x: aggregate {_format_number(s['aggregate_tok_s_median'], 2)} tok/s | "
                    f"per-request decode {_format_number(s['per_request_decode_tok_s_median'], 2)} tok/s | "
                    f"span {_format_number(s['span_s_median'], 3)} s"
                )
            else:
                lines.append(f"    {level['concurrency']:>2}x: error")
    if "quality" in results:
        q = results["quality"]["summary"]
        line = (
            f"  quality      {q['correct']}/{q['total']} correct | "
            f"{q['strict']}/{q['total']} strict | "
            f"single_claim {'PASS' if q['single_claim'] else 'FAIL'}"
        )
        if results["quality"].get("baseline"):
            b = results["quality"]["baseline"]
            line += (
                f" | baseline {b['current_passed']}/{b['baseline_passed']} passed, "
                f"{len(b['regressions'])} regressions"
            )
        lines.append(line)
    vram_lines = []
    for name, profile in results.items():
        vram = profile.get("vram") or {}
        if vram.get("available"):
            vram_lines.append(
                f"    {name}: peak {_format_number(vram.get('peak_vram_used_mib'), 0)} / "
                f"{_format_number(vram.get('vram_total_mib'), 0)} MiB"
            )
    if vram_lines:
        lines.append("  vram")
        lines.extend(vram_lines)
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(
        description="Optional standalone workload profiles for an OpenAI-compatible server.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Profiles: chat, long-context, agentic, parallel, quality. "
            "Use --profile all to run every profile. "
            "The tool never edits server settings or model files."
        ),
    )
    parser.add_argument("--base-url", default=os.environ.get("WIZZA_BASE_URL", DEFAULT_BASE_URL))
    parser.add_argument("--api-key", default=None, help="Bearer token; defaults to WIZZA_API_KEY or OPENAI_API_KEY")
    parser.add_argument("--model", default=None, help="Model id; defaults to the first entry from /v1/models")
    parser.add_argument("--profile", action="append", default=None,
                        help="Profile name or comma-separated list; repeatable; use all for every profile")
    parser.add_argument("--contexts", default="8k,32k,128k", help="Long-context depths, e.g. 8k,32k,128k")
    parser.add_argument("--parallel-levels", default="2,4", help="Concurrency levels, e.g. 2,4")
    parser.add_argument("--repeat", type=int, default=1, help="Repeats per measurement (default 1)")
    parser.add_argument("--max-tokens", type=int, default=384, help="Default completion token limit")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reasoning-effort", default="off", help="Reasoning effort for speed profiles (default off)")
    parser.add_argument("--short-prompt-tokens", type=int, default=350,
                        help="Approximate prompt tokens for short chat and parallel profiles")
    parser.add_argument("--chars-per-token", type=float, default=4.0,
                        help="Prompt size estimate used to build synthetic long contexts")
    parser.add_argument("--needle-position", type=float, default=0.5,
                        help="Needle position inside the long-context prompt, 0..1 (default 0.5)")
    parser.add_argument("--agent-turns", type=int, default=3, help="Turns in the agentic profile")
    parser.add_argument("--quality-max-tokens", type=int, default=None,
                        help="Completion cap for the quality profile (default: server default)")
    parser.add_argument("--baseline", type=Path, default=None,
                        help="Saved quality baseline JSON to compare against")
    parser.add_argument("--timeout", type=float, default=600.0, help="Per-request timeout in seconds")
    parser.add_argument("--nonce", default=None, help="Override the random run nonce used to defeat prompt caching")
    parser.add_argument("--label", default=None, help="Optional label stored in the result JSON")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Write the full JSON result to this path")
    parser.add_argument("--json", action="store_true", help="Print the full JSON result instead of the results card")
    parser.add_argument("--list-profiles", action="store_true", help="List profiles and exit")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.list_profiles:
        for name in PROFILES:
            print(name)
        return 0
    try:
        profiles = _resolve_profiles(args.profile)
        args.contexts = _csv_ints(args.contexts)
        args.parallel_levels = _csv_ints(args.parallel_levels)
        if args.repeat < 1:
            raise ValueError("--repeat must be at least 1")
        if args.max_tokens < 1:
            raise ValueError("--max-tokens must be at least 1")
        if args.short_prompt_tokens < 32:
            raise ValueError("--short-prompt-tokens must be at least 32")
        if args.chars_per_token <= 0:
            raise ValueError("--chars-per-token must be positive")
        if args.agent_turns < 1:
            raise ValueError("--agent-turns must be at least 1")
        if not (0.0 <= args.needle_position <= 1.0):
            raise ValueError("--needle-position must be between 0 and 1")
        if any(level < 1 for level in args.parallel_levels):
            raise ValueError("--parallel-levels must be positive integers")
    except ValueError as exc:
        print(f"bench_profiles: error: {exc}", file=sys.stderr)
        return 2

    api_key = args.api_key
    if api_key is None:
        api_key = os.environ.get("WIZZA_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
    run_nonce = args.nonce or secrets.token_hex(4)
    client = Client(args.base_url, api_key=api_key, timeout=args.timeout)
    try:
        fingerprint, discovered_model, context_limit = collect_fingerprint(client)
        model = args.model or discovered_model
        if args.model and args.model != discovered_model:
            listed = any(isinstance(item, dict) and item.get("id") == args.model
                         for item in fingerprint.get("model_list", []))
            fingerprint["requested_model"] = args.model
            fingerprint["requested_model_listed"] = listed
        settings = {
            "profiles": profiles,
            "repeat": args.repeat,
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "seed": args.seed,
            "reasoning_effort": args.reasoning_effort,
            "short_prompt_tokens": args.short_prompt_tokens,
            "chars_per_token": args.chars_per_token,
            "needle_position": args.needle_position,
            "contexts": args.contexts,
            "parallel_levels": args.parallel_levels,
            "agent_turns": args.agent_turns,
            "quality_max_tokens": args.quality_max_tokens,
            "run_nonce": run_nonce,
        }
        results: dict = {}
        runners = {
            "chat": lambda: run_chat(client, model, args, run_nonce),
            "long-context": lambda: run_long_context(client, model, args, run_nonce, context_limit),
            "agentic": lambda: run_agentic(client, model, args, run_nonce),
            "parallel": lambda: run_parallel(client, model, args, run_nonce),
            "quality": lambda: run_quality(client, model, args, run_nonce),
        }
        for name in profiles:
            with VramSampler(client) as sampler:
                profile_result = runners[name]()
            profile_result["vram"] = sampler.snapshot()
            results[name] = profile_result
    except BenchmarkError as exc:
        print(f"bench_profiles: error: {exc}", file=sys.stderr)
        return 1

    result = {
        "schema": 1,
        "tool": "tools/bench_profiles.py",
        "timestamp": _utc_now(),
        "label": args.label,
        "model": model,
        "fingerprint": fingerprint,
        "settings": settings,
        "profiles": results,
        "summary": {
            "one_line": _build_one_line(model, results),
        },
    }
    if args.output:
        result["summary"]["output"] = str(args.output)
        try:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        except OSError as exc:
            print(f"bench_profiles: error writing {args.output}: {exc}", file=sys.stderr)
            return 1
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(_build_card(result))
        print(result["summary"]["one_line"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
