"""Muse Glimmer in-process Native v2 bridge for Studio, Desktop, and HTTP server.
100% standalone Wizza CUDA (zero llama.cpp / ggml / cuBLAS).
"""
from __future__ import annotations

import codecs
from collections import deque
import json
import os
from pathlib import Path
import re
import threading
import time
import uuid

from wizza_engine import EngineError
from wizza_native_display import event, record_request, request_start, tune_summary
from wizza_model_logger import get_model_logger
from wizza_native_runtime import format_observer_telemetry, short_sha256
from muse_native_decoder import MuseDecoder, format_muse_chat
from muse_tune import select as select_muse

_ATEM_CALL_RE = re.compile(
    r'<atem:invoke\s+name="([^"]+)"\s*>(.*?)</atem:invoke>', re.S
)
_ATEM_PARAM_RE = re.compile(
    r'<atem:parameter\s+name="([^"]+)"\s*>(.*?)</atem:parameter>', re.S
)


def _parse_atem_calls(text: str, valid_names: set[str]) -> list[dict]:
    calls = []
    for idx, m in enumerate(_ATEM_CALL_RE.finditer(text)):
        name, body = m.group(1), m.group(2)
        if valid_names and name not in valid_names:
            continue
        args = {}
        for pm in _ATEM_PARAM_RE.finditer(body):
            k, raw_v = pm.group(1), pm.group(2)
            v = raw_v
            s = raw_v.strip()
            if s in ("true", "false", "null") or (s and s[0] in "[{"):
                try:
                    v = json.loads(s)
                except Exception:
                    v = raw_v
            args[k] = v
        calls.append(dict(
            index=idx,
            id="call_" + uuid.uuid4().hex,
            type="function",
            function=dict(name=name, arguments=json.dumps(args, ensure_ascii=False)),
        ))
    return calls


class NativeMuse:
    """Drop-in replacement for WizzaLlamaCppBridge on Muse Glimmer 1.5 30B."""

    def __init__(self, cfg: dict, log_path: Path):
        self.cfg = cfg
        self.max_context = int(cfg["max_context"])
        self.cwd = Path(__file__).resolve().parents[2]
        self.args = cfg.get("args") or []
        self.loaded = False
        self.lock = threading.Lock()
        self.live = dict(state="loading", phase="boot", gen=0, queued=0)
        self.history = deque(maxlen=40)
        self.last_done = {}
        self.data = {}
        self.decoder: MuseDecoder | None = None
        self.logger = get_model_logger("muse", log_dir=Path(log_path).parent if log_path else (self.cwd / "logs"))

    def start(self, ready_timeout_s: int = 300):
        with self.lock:
            if self.loaded:
                return
            target = self.cfg.get("muse_target")
            if not target:
                raise EngineError("Missing muse_target GGUF path")
            self.decoder, self.tuning = select_muse(self.cfg, self.max_context)
            dec = self.decoder
            if dec.has_draft:
                draft = str(dec.draft) if getattr(dec, "draft", None) else self.cfg.get("muse_draft")
                self.cfg["muse_draft"] = draft
                fixed_win = getattr(dec, "draft_window", None)
                win_s = f"fixed {fixed_win}" if fixed_win else f"adaptive 3..{dec.max_draft}"
                label = f"Wizza Muse CUDA · DFlash2 ({win_s})"
            else:
                draft = None
                self.cfg["muse_draft"] = None
                label = "Wizza Muse CUDA · Direct"
            self.cfg["drafter_label"] = label
            tune_summary(label, self.tuning)
            self.logger.info("tune_selected", **self.tuning)
            spill_s = f" · {dec.resident_layers}/{dec.n_layer} GPU resident"
            if dec.spilled_layers:
                spill_s += f" · {dec.spilled_layers} spilled"
            event("LOAD", f"Muse Glimmer · {dec.n_layer} layers{spill_s}")
            if dec.dense_api:
                register = ",".join(str(m) for m in (4,8,16,32,64,128) if dec.tiles & m)
                head = ",".join(str(m) for m in (4,8,16) if (dec.tiles >> 16) & m)
                event("AUTOTUNE", f"Muse Dense · FFN register M={register or 'none'} · "
                      f"SWA verify Q{(dec.tiles>>8)&15} · prefill Q{(dec.tiles>>12)&15} M{dec.max_batch} · "
                      f"fused head M={head or 'none'} · proposal {dec._env('WIZZA_MUSE_DENSE','auto') if dec.has_draft else 'direct'}")
            kv_label = f"{dec.kv_mode.upper()} Global KV" if getattr(dec, "kv_mode", "f16") == "q8_0" else "FP16 KV"
            event("CACHE", f"VRAM {dec.vram_bytes / 2**30:.2f} GiB · {kv_label} · sliding window {dec.n_swa:,}")
            event("READY", f"{label} · loaded in {dec.boot_s:.2f} s")
            self._target_sha16 = short_sha256(Path(target))
            self._draft_sha16 = short_sha256(Path(draft)) if (draft and Path(draft).is_file()) else None
            local_count = dec.layer_types.count("SWA")
            gl_bpe = 2.125 if getattr(dec, "kv_mode", "f16") == "q8_0" else 4.0
            kv_bytes = int(local_count * (dec.n_swa + 64) * dec.n_head_kv * dec.head_dim * 4 + (dec.n_layer - local_count) * self.max_context * dec.n_head_kv * dec.head_dim * gl_bpe)
            self.data = dict(
                layer_types=dec.layer_types, sliding_window=dec.n_swa,
                muse_runtime="wizza-muse-1",
                muse_tuning=self.tuning,
                uses_llamacpp=False,
                native_muse=True,
                draft_enabled=dec.has_draft,
                resident_layers=dec.resident_layers,
                spilled_layers=dec.spilled_layers,
                vram_gib=round(dec.vram_bytes / 2**30, 3),
                kv_cells_active=self.max_context,
                kv_cells_max=self.max_context,
                kv_gib=round(kv_bytes / 2**30, 3),
                prefill_batch_size=dec.max_batch,
                verification_batch_size=(dec.max_draft + 1) if dec.has_draft else 0,
                gpu_wait_policy=dec.wait_policy,
                drafter=label,
                prompt_kernels_line=f"Wizza Muse CUDA v2 · CUDA Graphs · 30-Quant Striped DP4A · {kv_label}{spill_s}",
            )
            self.loaded = True
            self.live.update(state="idle", phase=None)
            self.logger.info(
                "bridge_started",
                backend="wizza-muse-1",
                target=Path(target).name,
                target_sha16=self._target_sha16,
                draft_active=dec.has_draft,
                resident_layers=dec.resident_layers,
                spilled_layers=dec.spilled_layers,
                vram_gib=round(dec.vram_bytes / 2**30, 3),
                context_allocated=self.max_context,
                boot_s=round(dec.boot_s, 3),
            )

    def stop(self):
        with self.lock:
            if self.loaded and self.decoder:
                self.logger.info("bridge_stopping", requests_total=self.live.get("gen", 0))
                self.decoder.close()
                self.decoder = None
                self.loaded = False
                self.live.update(state="offline")

    def model_state_snapshot(self):
        live = dict(self.live, requests=list(self.history))
        if self.loaded and self.decoder and live.get("phase") == "prefill":
            live.update(state="reading", prompt_read=self.decoder.prefilled, prompt_tokens=self.decoder.prefilled)
        return live

    def telemetry_overlay(self):
        data = dict(self.data, recent_requests=list(self.history), requests_total=self.live["gen"])
        if self.loaded and self.decoder:
            d = self.decoder
            data.update(
                context_used=min(self.max_context, d.prefilled + self.live.get("generated", 0)),
                prefill_batches=d.prefill_batches,
                verification_batches=d.verify_batches,
                muse_tree_batches=d.dense.branches,
                muse_leaf_hits=d.dense.rescues,
                muse_shortlist_batches=d.dense.short_rounds,
                draft_accepted=d.accepted,
                draft_offered=d.offered,
                draft_window=d.current_window if d.has_draft else 0,
                observer=format_observer_telemetry(
                    backend="wizza-muse-1", abi_version=1,
                    target_sha16=getattr(self, "_target_sha16", ""),
                    draft_sha16=getattr(self, "_draft_sha16", None),
                    requested_context=self.max_context, allocated_context=self.max_context,
                    used_context=min(self.max_context, d.prefilled + self.live.get("generated", 0)),
                    draft_requested=bool(self.cfg.get("muse_draft")), draft_active=bool(d.has_draft),
                    verify_rows=(d.max_draft + 1) if d.has_draft else 0,
                    prefix_reused=getattr(d, "reused", 0),
                    transport="local", nvlink_confirmed=None,
                ),
            )
        return data

    def chat_stream(
        self,
        messages,
        *,
        max_tokens,
        sampling,
        tools=None,
        reasoning_effort=None,
        enable_thinking=None,
        stops=None,
        requested_thinking_budget=None,
        cancel_ev=None,
    ):
        msgs = []
        for m in messages:
            text = m.get("content", "")
            if isinstance(text, list):
                if not all(p.get("type") in ("text", "input_text") for p in text):
                    raise EngineError("Native Muse currently supports text inputs")
                text = "".join(p.get("text", "") for p in text)
            msgs.append(dict(m, content=text))
        with self.lock:
            if not self.loaded or not self.decoder:
                raise EngineError("Muse Native engine is offline")
            try:
                yield from self._stream(
                    msgs, max_tokens, sampling, reasoning_effort,
                    enable_thinking, requested_thinking_budget, stops, cancel_ev, tools,
                )
            finally:
                self.live.update(state="idle", phase=None, tok_s=None)

    def _stream(self, messages, limit, params, effort, thinking, budget, stops, cancel, tools):
        d = self.decoder
        assert d is not None
        direct = (
            thinking is False
            or str(effort or "").strip().lower() in ("none", "off", "false", "0")
            or (budget is not None and int(budget) == 0)
        )
        # If caller supplied an assistant prefill message (e.g. direct_answer_prefill), preserve it!
        has_asst_prefill = bool(messages and messages[-1].get("role") == "assistant")
        prompt_text = format_muse_chat(
            messages,
            reasoning_effort=effort or "high",
            tools=tools,
            add_generation_prompt=not has_asst_prefill,
            direct_answer=direct,
        )
        ids = d.tok.encode(prompt_text, add_bos=False, allow_special=True)
        n = len(ids)
        if n >= self.max_context:
            raise EngineError("Prompt exceeds Muse context")

        gid = self.live["gen"] + 1
        self.live.update(
            state="generating", phase="prefill", gen=gid, prompt_total=n, prompt_read=n,
            prompt_tokens=n, max_tokens=min(limit or self.max_context, self.max_context - n),
            reused=0, generated=0, elapsed_s=0, tok_s=None,
        )
        request_start(self.live, not direct)
        yield "meta", dict(prompt_tokens=n, thinking_on=not direct)

        # Muse official sampling defaults (temp=1.0, top_p=0.95, top_k=64, min_p=0.0)
        eff_params = dict(temperature=1.0, top_p=0.95, top_k=64, min_p=0.0)
        if params:
            eff_params.update({k: v for k, v in params.items() if v is not None})

        start = time.perf_counter()
        utf8 = codecs.getincrementaldecoder("utf-8")("replace")
        count = 0
        reasoning_cnt = 0
        # State machine for Muse channels:
        #   if direct or has_asst_prefill -> already inside user content channel!
        #   else -> starts right after "<|start|>assistant" expecting " to=<recipient><|message|>"
        state = "body" if (direct or has_asst_prefill) else "header"
        channel = "content"
        header_buf = ""
        tool_buf = ""
        pending = ""
        stops = [s for s in (stops or []) if s]
        finish = None
        calls = []

        id_start = d.tok.id_start
        id_message = d.tok.id_message
        id_eom = d.tok.id_eom
        valid_tools = {t.get("function", t)["name"] for t in (tools or [])}

        for tok in d.tokens(ids, eff_params, limit if limit and limit > 0 else None, cancel):
            count += 1
            elapsed = time.perf_counter() - start
            self.live.update(
                phase="decode", generated=count, reused=d.reused, prompt_read=max(0, n - d.reused),
                elapsed_s=elapsed, tok_s=(count - 1) / max(0.001, elapsed - d.ttft),
            )

            if tok == id_start:
                if pending:
                    yield channel, pending
                    pending = ""
                if channel == "tool" and tool_buf:
                    calls.extend(_parse_atem_calls(tool_buf, valid_tools))
                    tool_buf = ""
                state = "header"
                header_buf = ""
                continue
            if tok == id_eom:
                if pending:
                    yield channel, pending
                    pending = ""
                if channel == "tool" and tool_buf:
                    calls.extend(_parse_atem_calls(tool_buf, valid_tools))
                    tool_buf = ""
                if channel == "content" and (direct or has_asst_prefill):
                    finish = "stop"
                    break
                state = "after_eom"
                header_buf = ""
                continue
            if tok == id_message:
                # Parse header like " to=self", " to=user", "assistant to=self", " to=tool_name"
                rec = "user"
                m_to = re.search(r"to=([^\s<]+)", header_buf)
                if m_to:
                    rec = m_to.group(1).strip()
                if rec == "self":
                    channel = "reasoning"
                elif rec == "user":
                    channel = "content"
                else:
                    channel = "tool" if tools else "content"
                    tool_buf = ""
                state = "body"
                header_buf = ""
                continue

            if tok in d.tok.special_ids:
                continue

            text = utf8.decode(d.tok.piece(tok))
            if not text:
                continue

            if state in ("header", "after_eom"):
                header_buf += text
                continue

            if channel == "reasoning":
                reasoning_cnt += 1
                yield "reasoning", text
                continue
            if channel == "tool":
                tool_buf += text
                continue

            # Content channel with stop-string detection
            if stops:
                pending += text
                cut = min((pending.index(s) for s in stops if s in pending), default=None)
                if cut is not None:
                    if cut:
                        yield "content", pending[:cut]
                    pending = ""
                    finish = "stop"
                    break
                keep = max(
                    (i for s in stops for i in range(1, min(len(s), len(pending) + 1)) if pending.endswith(s[:i])),
                    default=0,
                )
                text, pending = pending[:len(pending) - keep], pending[len(pending) - keep:]
            if text:
                yield "content", text

        tail = utf8.decode(b"", final=True)
        if tail and state == "body":
            if channel == "tool":
                tool_buf += tail
            else:
                pending += tail
        if pending:
            yield channel, pending
        if tool_buf:
            calls.extend(_parse_atem_calls(tool_buf, valid_tools))

        elapsed = time.perf_counter() - start
        finish = finish or d.finish
        if calls and finish == "stop":
            finish = "tool_calls"
        rate = round(max(0, count - 1) / max(0.001, elapsed - d.ttft), 2)
        new_toks = max(1, n - d.reused)
        pre = round(new_toks / max(0.001, d.ttft), 2) if d.ttft else 0.0
        rec = dict(
            time=time.strftime("%H:%M:%S"), gen=gid, finish=finish,
            prompt_total=n, prompt_tokens=n, prompt_read=n - d.reused, reused=d.reused,
            prompt_ms=round(d.ttft * 1000.0, 2), first_engine_token_s=d.ttft,
            output_tokens=count, decode_tok_s=rate, duration_s=elapsed,
            reasoning_recoveries=0, accepted=d.accepted, offered=d.offered,
            prefill_batches=d.prefill_batches, verification_batches=d.verify_batches,
            muse_tree_batches=d.dense.branches, muse_leaf_hits=d.dense.rescues,
            muse_tree16_batches=d.dense.wide_batches,
            muse_shortlist_batches=d.dense.short_rounds,
        )
        self.last_done = rec
        record_request(self.data, self.history, rec, pre)
        self.data.update(
            last_decode_tok_s=rate, last_prefill_tok_s=pre,
            last_prompt_tokens=n, last_decode_tokens=count,
            last_reused_tokens=d.reused, last_draft_accepted=d.accepted,
            last_draft_offered=d.offered,
            last_draft_accept_pct=100.0 * d.accepted / max(1, d.offered),
        )
        self.logger.request_summary(
            gen=gid, finish=finish, prompt_tokens=n, reused_tokens=d.reused,
            output_tokens=count, decode_tok_s=rate, prefill_tok_s=pre,
            ttft_ms=d.ttft * 1000.0, duration_s=elapsed,
            draft_accepted=d.accepted, draft_offered=d.offered,
        )
        yield "done", dict(
            finish_reason=finish, prompt_tokens=n, completion_tokens=count,
            cached_tokens=d.reused, reasoning_tokens=reasoning_cnt,
            reasoning_recoveries=0, tool_calls=calls,
        )
