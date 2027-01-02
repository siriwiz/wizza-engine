"""Qwen4 (40L) & Flash Next (48L) in-process Native v2 bridge for Studio, Desktop, and HTTP server.
100% standalone Wizza Native CUDA (zero Strata, zero llama.cpp).
"""
from __future__ import annotations

import codecs
from collections import deque
import os
from pathlib import Path
import threading
import time
import uuid

from wizza_engine import EngineError
from wizza_native_display import event, record_request, request_start
from wizza_model_logger import get_model_logger
from wizza_native_runtime import format_observer_telemetry, short_sha256
from qwen4_native_decoder import Qwen4Decoder, format_qwen4_chat

from wizza_tokenizer import parse_qwen4_tool_calls


def _salvage_tools(raw, tools, cleaned, calls, cancelled=False):
    """Never drop an unclosed tool call in silence.

    Returns (calls, text_to_show). A call is repaired only when nothing but the
    final </tool_call> is missing. Anything else goes back as text.
    """
    if calls and "<tool_call>" not in cleaned:
        return calls, ""
    stripped = raw.rstrip()
    if (
        not cancelled
        and stripped.endswith("</function>")
        and stripped.count("<parameter=") == stripped.count("</parameter>")
    ):
        again_clean, again = _parse_qwen4_tools(stripped + "\n</tool_call>", tools)
        if len(again) > len(calls) and "<tool_call>" not in again_clean:
            return again, ""
    return calls, cleaned if calls else raw


def _parse_qwen4_tools(text, tools):
    """Share the schema-aware XML/JSON decoder while enforcing the request's allowlist."""
    valid = {t.get("function", t)["name"] for t in tools}
    cleaned, parsed = parse_qwen4_tool_calls(text, tools)
    calls = []
    for call in parsed:
        if call["function"]["name"] in valid:
            call.update(index=len(calls), id="call_" + uuid.uuid4().hex)
            calls.append(call)
    return cleaned, calls


class NativeQwen4:
    """Drop-in in-process Wizza Native bridge for Qwen4-35B-A3B (40L) & Qwen3.8-Flash-Next (48L)."""

    def __init__(self, cfg: dict, log_path: Path):
        self.cfg = cfg
        self.max_context = int(cfg.get("max_context") or 262144)
        self.cwd = Path(__file__).resolve().parents[2]
        self.args = list(cfg.get("args") or [])
        self.loaded = False
        self.lock = threading.Lock()
        self.live = dict(state="loading", phase="boot", gen=0, queued=0)
        self.history = deque(maxlen=40)
        self.last_done = {}
        self.data = {}
        self.decoder: Qwen4Decoder | None = None
        self.log_dir = Path(log_path).parent if log_path else (self.cwd / "logs")
        self.logger = get_model_logger(
            cfg.get("family"),
            arch=cfg.get("arch"),
            model_name=cfg.get("model_name"),
            block_count=cfg.get("block_count"),
            log_dir=self.log_dir,
        )

    def _resolve_target(self) -> Path:
        t = self.cfg.get("qwen4_target") or self.cfg.get("target_gguf")
        if not t:
            args = self.cfg.get("args") or []
            for flag in ("--native", "-m", "--model"):
                if flag in args:
                    idx = args.index(flag) + 1
                    if idx < len(args):
                        t = args[idx]
                        break
        if not t:
            raise EngineError("Missing Qwen4/FlashNext target GGUF path")
        p = Path(str(t))
        return p if p.is_absolute() else (self.cwd / p).resolve()

    def _resolve_aux(self, target: Path, is_flash: bool) -> tuple[Path | None, Path | None, Path | None]:
        from wizza_library import library
        fam_dir = library(self.cwd) / "_shared" / ("qwen38-flashnext" if is_flash else "qwen4-35b-a3b")
        prof = self.cfg.get("expert_profile")
        if prof:
            pp = Path(str(prof))
            prof_p = pp if pp.is_absolute() else (self.cwd / pp).resolve()
        else:
            cands = [target.parent / "expert-profile.bin", fam_dir / "expert-profile.bin"]
            prof_p = next((c for c in cands if c.is_file()), None)

        df = self.cfg.get("dflash2_pack")
        if df:
            dp = Path(str(df))
            df_p = dp if dp.is_absolute() else (self.cwd / dp).resolve()
        else:
            c = fam_dir / "dflash2" / "dflash2-q4.pack"
            df_p = c if c.is_file() else None

        dv = self.cfg.get("draft_vocab")
        if dv:
            vp = Path(str(dv))
            dv_p = vp if vp.is_absolute() else (self.cwd / vp).resolve()
        else:
            cands = [fam_dir / "draft_vocab.bin", fam_dir / "mtp" / "draft_vocab.bin"]
            dv_p = next((c for c in cands if c.is_file()), None)
        return prof_p, df_p, dv_p

    def _resolve_pack(self, target: Path) -> Path | None:
        p_cfg = self.cfg.get("pack_dir")
        if p_cfg:
            pp = Path(str(p_cfg))
            pp = pp if pp.is_absolute() else (self.cwd / pp).resolve()
            if (pp / "dense.bin").is_file() and (pp / "index.txt").is_file():
                return pp
        for cand in (target.parent / "pack", target.parent.parent / "pack"):
            if (cand / "dense.bin").is_file() and (cand / "index.txt").is_file():
                return cand
        # Auto-build pure-Wizza pack using existing tools/wizza_autopack.py unless disabled
        if self.cfg.get("auto_pack", True):
            try:
                import sys as _sys
                tdir = str(self.cwd / "tools")
                if tdir not in _sys.path:
                    _sys.path.insert(0, tdir)
                from wizza_autopack import ensure_wizza_pack
                res = ensure_wizza_pack(
                    target,
                    target.parent / "pack",
                    direct_views=True,
                    allow_projection_copy=False,
                    log=lambda m: print(m, flush=True),
                )
                return res.pack_dir
            except Exception as exc:
                self.logger.info("autopack_skipped", reason=str(exc))
        return None

    def start(self, ready_timeout_s: int = 300):
        with self.lock:
            if self.loaded:
                return
            target = self._resolve_target()
            if not target.is_file():
                raise EngineError(f"Qwen4/FlashNext target GGUF not found: {target}")

            is_flash = (
                str(self.cfg.get("family") or "").lower() in ("flashnext", "flash-next")
                or int(self.cfg.get("block_count") or 0) >= 48
                or "flash" in target.name.lower()
            )
            prof_p, df_p, dv_p = self._resolve_aux(target, is_flash)
            pack_p = self._resolve_pack(target)
            env_df = os.getenv("WIZZA_QWEN4_DFLASH2", "").strip().lower()
            enable_draft = (not self.cfg.get("disable_qwen_draft") and
                            env_df not in ("0", "false", "no", "off") and
                            df_p is not None and df_p.is_file() and
                            dv_p is not None and dv_p.is_file())
            # An AUTO recipe can be tuned before the worker builds its tokenizer.
            if enable_draft and not is_flash and not self.cfg.get("pack_dir") and pack_p:
                from wizza_qwen4 import resolve_draft
                df_p, dv_p, reason = resolve_draft(self.cwd, pack_p / "tokenizer",
                    {"dflash2_path": df_p, "draft_vocab": dv_p})
                if reason:
                    enable_draft = False
                    self.logger.info("draft_skipped", reason=reason)
            # Full elastic HyperCore context (up to 262144 Qwen4 / 131072 Flash Next on 12 GB+).
            req_ctx = min(self.max_context, int(self.cfg.get("qwen4_native_ctx") or self.max_context))

            self.decoder = Qwen4Decoder(
                target,
                req_ctx,
                pack_dir=pack_p,
                expert_profile=prof_p,
                draft_pack=df_p,
                draft_vocab=dv_p,
                enable_draft=enable_draft,
                log_dir=self.log_dir,
                extra_env=self.cfg.get("env"),
            )
            dec = self.decoder
            dec.tune_verify = (self.cfg.get("auto_tune", True) is not False
                and os.getenv("WIZZA_AUTOTUNE","1").lower() not in ("0","false","off","no")
                and os.getenv("WIZZA_VERIFY_TUNE","1") == "1")
            self.max_context = dec.max_context
            self.logger = get_model_logger(dec.family, log_dir=self.log_dir)
            self._target_sha16 = short_sha256(target)
            self._draft_sha16 = short_sha256(df_p) if (dec.has_draft and df_p and df_p.is_file()) else None
            backend_id = "wizza-flashnext-1" if dec.family == "flashnext" else "wizza-qwen4-1"
            name = "Flash Next" if dec.family == "flashnext" else "Qwen4"
            label = f"Wizza {name} CUDA · {'DFlash2' if dec.has_draft else 'Direct'}{' · AutoPack' if dec.pack_active else ''}"
            self.cfg["drafter_label"] = label
            recurrent = self.cfg.get("recurrent_layers", dec.meta.get("qwen4exp.attention.recurrent_layers")) or []
            interval = max(1, int(self.cfg.get("full_attention_interval") or dec.meta.get("qwen4exp.full_attention_interval") or 4))
            layers = ["GDN" if (recurrent[i] if i < len(recurrent) else (i+1) % interval) else "QSA"
                      for i in range(dec.n_layers)]
            event("LOAD", f"{name} · {len(layers)} layers · {dec.n_experts} experts · top-{dec.n_used} · hidden {dec.hidden_size}")
            peer = f" · {dec.peer_slots:,} via P2P" if getattr(dec,"peer_slots",0) else ""
            event("CACHE", f"{dec.cache_slots:,} GPU expert slots{peer} · {getattr(dec,'kv_mode','f16').upper()} KV · CPU + GPU overlap")
            event("READY", f"{label} · loaded in {dec.boot_s:.2f} s")
            self.logger.info(
                "bridge_started",
                backend=backend_id,
                target=target.name,
                target_sha16=self._target_sha16,
                pack_active=dec.pack_active,
                layers=dec.n_layers,
                hidden_size=dec.hidden_size,
                experts=dec.n_experts,
                experts_used=dec.n_used,
                context_allocated=dec.max_context,
                expert_cache_slots=dec.cache_slots,
                draft_active=dec.has_draft,
                boot_s=round(dec.boot_s, 3),
            )
            self.data = dict(
                layer_types=layers, moe_layers=list(range(dec.n_layers)) if dec.n_experts else [],
                qwen4_runtime=backend_id,
                native_library=Path(dec.lib._name).name,
                native_verification=hasattr(dec.lib,"q4_greedy_run"),
                native_peer_storage=bool(getattr(dec,"peer_slots",0)),
                uses_llamacpp=False,
                native_qwen4=True,
                pack_active=dec.pack_active,
                draft_enabled=dec.has_draft,
                expert_slots_active=dec.cache_slots,
                expert_slots_total=dec.n_layers * dec.n_experts,
                kv_cells_active=dec.max_context,
                kv_cells_max=dec.max_context,
                prefill_batch_size=8,
                verification_batch_size=(dec.max_draft + 1) if dec.has_draft else 0,
                drafter=label,
                prompt_kernels_line=(
                    f"Wizza Native CUDA v2.6 · {'AutoPack BF16-Vec8 · ' if dec.pack_active else ''}"
                    f"30 formats · Expert Cache ({dec.cache_slots}/{dec.n_layers * dec.n_experts}) + AVX2 CPU Overlap"
                ),
            )
            self.loaded = True
            self.live.update(state="idle", phase=None)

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
            t = d.telemetry()
            data.update(d.cache_layout())
            tuner = getattr(d, "verify_tuner", None)
            width = d.active_width
            data.update(d.window_stats())
            if hasattr(tuner, "samples"):
                data["verify_rates"] = {str(k):round(v,2) for k,v in tuner.samples.copy().items()}
                data["verify_stage"] = tuner.stage
                data["verify_policy"] = getattr(tuner, "policy", tuner.width)
            local_hits = t.get("expert_local_hits",0)
            remote_hits = t.get("expert_remote_hits",0)
            hits = local_hits + remote_hits
            peer = bool(getattr(d,"peer_slots",0))
            linked = peer and self.cfg.get("host_nvlink_confirmed") is True
            misses = t.get("expert_misses", 0)
            lookups = hits + misses
            backend_id = "wizza-flashnext-1" if d.family == "flashnext" else "wizza-qwen4-1"
            data.update(
                context_used=min(self.max_context, d.prefilled + self.live.get("generated", 0)),
                expert_cache_hits=hits,
                expert_local_hits=local_hits,
                expert_remote_hits=remote_hits,
                expert_peer_slots=getattr(d,"peer_slots",0),
                target_kv=getattr(d,"kv_mode","f16"),
                expert_cache_lookups=lookups,
                expert_hit_rate_pct=round(100.0 * hits / lookups, 2) if lookups else 0.0,
                prefill_batches=d.prefill_batches,
                verification_batches=d.verify_batches,
                draft_accepted=t.get("draft_accepted", d.accepted) if getattr(d, "_hc_active", False) else d.accepted,
                draft_offered=t.get("draft_offered", d.offered) if getattr(d, "_hc_active", False) else d.offered,
                draft_window=width,
                draft_active=bool(width),
                verification_batch_size=width + 1 if width else 0,
                observer=format_observer_telemetry(
                    backend=backend_id,
                    abi_version=1,
                    target_sha16=getattr(self, "_target_sha16", ""),
                    draft_sha16=getattr(self, "_draft_sha16", None),
                    requested_context=int(self.cfg.get("max_context") or self.max_context),
                    allocated_context=self.max_context,
                    used_context=min(self.max_context, d.prefilled + self.live.get("generated", 0)),
                    draft_requested=bool(self.cfg.get("dflash2_pack")),
                    draft_active=bool(width),
                    verify_rows=width + 1 if width else 0,
                    prefix_reused=d.reused,
                    transport="nvlink_p2p" if linked else ("peer-storage" if peer else "local"),
                    nvlink_confirmed=True if linked else None,
                ),
            )
        return data

    def token_batches(self, requests, quantum=64):
        """Cooperative token jobs for local SDK clients on the decoder thread."""
        with self.lock:
            if not self.loaded or not self.decoder:
                raise EngineError("Wizza Native Qwen4/FlashNext engine is offline")
            try:
                self.live.update(state="generating", phase="batch")
                yield from self.decoder.continuous(requests,quantum)
            finally:
                self.live.update(state="idle", phase=None, tok_s=None)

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
        wizza_progress=False,
    ):
        msgs = []
        for m in messages:
            text = m.get("content", "")
            if isinstance(text, list):
                if not all(p.get("type") in ("text", "input_text") for p in text):
                    raise EngineError("Wizza Native Qwen4/FlashNext currently supports text inputs")
                text = "".join(p.get("text", "") for p in text)
            msgs.append(dict(m, content=text))
        with self.lock:
            if not self.loaded or not self.decoder:
                raise EngineError("Wizza Native Qwen4/FlashNext engine is offline")
            try:
                yield from self._stream(
                    msgs, max_tokens, sampling, reasoning_effort,
                    enable_thinking, requested_thinking_budget, stops, cancel_ev, tools, wizza_progress,
                )
            finally:
                self.live.update(state="idle", phase=None, tok_s=None)

    def _stream(self, messages, limit, params, effort, thinking, budget, stops, cancel, tools, wizza_progress=False):
        d = self.decoder
        assert d is not None
        direct = (
            thinking is False
            or str(effort or "").strip().lower() in ("none", "off", "false", "0")
            or (budget is not None and int(budget) == 0)
        )
        has_asst_prefill = bool(messages and messages[-1].get("role") == "assistant")
        prompt_text = format_qwen4_chat(
            messages,
            reasoning_effort=effort or ("off" if direct else "low"),
            tools=tools,
            direct_answer=direct,
            add_generation_prompt=not has_asst_prefill,
            family=d.family,
        )
        ids = d.tok.encode(prompt_text, allow_special=True)
        n = len(ids)
        if n >= self.max_context:
            raise EngineError(f"Prompt ({n} tokens) exceeds allocated context ({self.max_context})")

        gid = self.live["gen"] + 1
        # Pipeline builds expose an ABI getter rather than HyperCore poll packets.
        # Sample on the decoder thread so the progress thread never calls the driver.
        next_expert_sample = None if getattr(d, "_hc_active", False) else 0.0
        if next_expert_sample is not None:
            d._live_experts = (0, 0)
        else:
            d._hc_progress = d._hc_last_done = None
            d.prefilled = 0
        self.live.update(
            state="generating", phase="prefill", gen=gid, prompt_total=n, prompt_read=n,
            prompt_tokens=n, max_tokens=min(limit or self.max_context, self.max_context - n),
            reused=0, generated=0, elapsed_s=0, tok_s=None,
        )
        request_start(self.live, not direct)
        yield "meta", dict(prompt_tokens=n, thinking_on=not direct)

        # Official Qwen4 sampling defaults
        eff_params = dict(
            temperature=0.7 if direct else 1.0,
            top_p=0.8 if direct else 0.95,
            top_k=20,
            min_p=0.0,
            presence_penalty=0.0,
            repeat_penalty=1.0,
        )
        if params:
            eff_params.update({k: v for k, v in params.items() if v is not None})

        # HyperCore must not wait for a thinking boundary already in the prompt.
        if getattr(d, "_hc_active", False):
            eff_params["direct_answer"] = direct or has_asst_prefill
        start = time.perf_counter()
        utf8 = codecs.getincrementaldecoder("utf-8")("replace")
        count = 0
        reasoning_cnt = 0
        channel = "content" if (direct or has_asst_prefill) else "reasoning"
        pending = ""
        # Only hold a possible opening delimiter. Once a call starts, the final
        # schema-aware parser owns execution. Draft deltas are display-only.
        opening = "<tool_call>"
        call_parts = []
        draft = []
        last_draft = 0.0
        stops_list = [s for s in (stops or []) if s]
        finish = None

        for tok in d.tokens(ids, eff_params, limit if limit and limit > 0 else None, cancel):
            count += 1
            elapsed = time.perf_counter() - start
            if next_expert_sample is not None and elapsed >= next_expert_sample:
                counters = d.telemetry()
                hits = counters.get("expert_local_hits", 0) + counters.get("expert_remote_hits", 0)
                d._live_experts = (hits, hits + counters.get("expert_misses", 0))
                next_expert_sample = elapsed + .2
            self.live.update(
                phase="decode", generated=count, reused=d.reused, prompt_read=max(0, n - d.reused),
                elapsed_s=elapsed, tok_s=(count - 1) / max(0.001, elapsed - d.ttft),
            )
            if tok == d.tok.id_think_open:
                if pending:
                    yield channel, pending
                    pending = ""
                channel = "reasoning"
                continue
            if tok == d.tok.id_think_close:
                if pending:
                    yield channel, pending
                    pending = ""
                channel = "content"
                continue
            if tok in d.tok.special_ids and tok not in (d.tok.vocab.get("<tool_call>"), d.tok.vocab.get("</tool_call>")):
                continue

            text = utf8.decode(d.tok.piece(tok))
            if not text:
                continue
            if channel == "reasoning":
                reasoning_cnt += 1
                yield "reasoning", text
                continue

            if stops_list or (tools and not call_parts):
                pending += text
                cut = min((pending.index(s) for s in stops_list if s in pending), default=None)
                if cut is not None:
                    if cut:
                        yield "content", pending[:cut]
                    pending = ""
                    finish = "stop"
                    break
                if tools and not call_parts and opening in pending:
                    before, pending = pending.split(opening, 1)
                    if before:
                        yield "content", before
                    pending = opening + pending
                    call_parts.append("")
                keep = max(
                    (i for s in stops_list for i in range(1, min(len(s), len(pending) + 1)) if pending.endswith(s[:i])),
                    default=0,
                )
                if tools and not call_parts and "<" in pending:
                    suffix = pending[pending.rfind("<"):]
                    if opening.startswith(suffix):
                        keep = max(keep, len(suffix))
                text, pending = pending[:len(pending) - keep], pending[len(pending) - keep:]
            if text and call_parts:
                call_parts.append(text)
                if wizza_progress:
                    draft.append(text)
                    if elapsed - last_draft >= 0.04:
                        yield "tool_preview", "".join(draft)
                        draft.clear()
                        last_draft = elapsed
            elif text:
                yield "content", text

        tail = utf8.decode(b"", final=True)
        pending += tail
        calls = []
        if call_parts:
            call_parts.append(pending)
            if wizza_progress and (draft or pending):
                yield "tool_preview", "".join(draft) + pending
            raw_calls = "".join(call_parts)
            cleaned, calls = _parse_qwen4_tools(raw_calls, tools)
            calls, lost = _salvage_tools(raw_calls, tools, cleaned, calls, bool(cancel and cancel.is_set()))
            if lost:
                yield "content", lost
        elif pending:
            yield channel, pending

        elapsed = time.perf_counter() - start
        finish = finish or d.finish
        if calls and finish == "stop":
            finish = "tool_calls"
        hc_done = getattr(d, "_hc_last_done", None) if getattr(d, "_hc_active", False) else None
        if hc_done is not None and hc_done.decode_ms > 0:
            rate = round(max(0, count) / (float(hc_done.decode_ms) / 1000.0), 2)
        else:
            rate = round(max(0, count - 1) / max(0.001, elapsed - d.ttft), 2)
        new_toks = max(1, n - d.reused)
        if hc_done is not None and hc_done.prompt_ms > 0:
            pre = round(new_toks / (float(hc_done.prompt_ms) / 1000.0), 2)
        else:
            pre = round(new_toks / max(0.001, d.ttft), 2) if d.ttft else 0.0
        tstats = d.telemetry()
        hits = tstats.get("expert_local_hits", 0)
        lookups = hits + tstats.get("expert_misses", 0)
        rec = dict(
            time=time.strftime("%H:%M:%S"),
            gen=gid,
            finish=finish,
            prompt_total=n,
            prompt_tokens=n,
            prompt_read=n - d.reused,
            reused=d.reused,
            prompt_ms=round(d.ttft * 1000, 2),
            first_engine_token_s=d.ttft,
            output_tokens=count,
            decode_tok_s=rate,
            duration_s=elapsed,
            reasoning_recoveries=0,
            accepted=d.accepted,
            offered=d.offered,
            expert_cache_hits=hits,
            expert_cache_lookups=lookups,
            prefill_batches=d.prefill_batches,
            verification_batches=d.verify_batches,
            **d.window_stats(),
        )
        self.last_done = rec
        record_request(self.data, self.history, rec, pre)
        self.data.update(
            last_decode_tok_s=rate,
            last_prefill_tok_s=pre,
            last_prompt_tokens=n,
            last_decode_tokens=count,
            last_reused_tokens=d.reused,
            last_draft_accepted=d.accepted,
            last_draft_offered=d.offered,
            last_draft_accept_pct=round(100.0 * d.accepted / max(1, d.offered), 1),
        )
        self.logger.request_summary(
            gen=gid,
            finish=finish,
            prompt_tokens=n,
            reused_tokens=d.reused,
            output_tokens=count,
            decode_tok_s=rate,
            prefill_tok_s=pre,
            ttft_ms=d.ttft * 1000.0,
            duration_s=elapsed,
            draft_accepted=d.accepted,
            draft_offered=d.offered,
            extra={"expert_cache_hits": hits, "expert_cache_lookups": lookups},
        )
        yield "done", dict(
            finish_reason=finish,
            prompt_tokens=n,
            completion_tokens=count,
            cached_tokens=d.reused,
            reasoning_tokens=reasoning_cnt,
            reasoning_recoveries=0,
            tool_calls=calls,
            decode_tokens=count if hc_done is not None and hc_done.decode_ms > 0 else max(0, count - 1),
            decode_ms=float(hc_done.decode_ms) if hc_done is not None and hc_done.decode_ms > 0
                      else max(0.0, (elapsed - d.ttft) * 1000),
        )
