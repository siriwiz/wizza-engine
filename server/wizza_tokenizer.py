"""
WIZZA ENGINE v2.0 — STANDALONE QWEN4 BYTE-LEVEL BPE TOKENIZER & CHAT TEMPLATE
=============================================================================
100% pure Wizza implementation (Python stdlib + regex + jinja2).
Zero dependency on external control or tokenizer packages.
"""
from __future__ import annotations

import codecs
import functools
import json
import re
from pathlib import Path
from typing import Any

import jinja2
from jinja2.ext import Extension
import regex


def _bytes_to_unicode() -> dict[int, str]:
    """Standard GPT-2 / Qwen byte-to-unicode reversible mapping."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


class _GenerationTagExtension(Extension):
    """No-op Jinja2 extension for HuggingFace {% generation %}...{% endgeneration %} blocks."""

    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return body


class WizzaTokenizer:
    """Fast, exact Qwen4 GPT-2 byte-level BPE tokenizer + Jinja2 chat template renderer."""

    def __init__(self, tok_dir: str | Path) -> None:
        self.dir = Path(tok_dir)
        meta = json.loads((self.dir / "tokenizer.json").read_text(encoding="utf-8"))
        self.vocab: dict[str, int] = json.loads((self.dir / "vocab.json").read_text(encoding="utf-8"))
        self.id_to_token: list[str] = [""] * max(len(self.vocab), int(meta.get("vocab_size", len(self.vocab))))
        for tok, idx in self.vocab.items():
            if 0 <= idx < len(self.id_to_token):
                self.id_to_token[idx] = tok
        self.vocab_size = len(self.id_to_token)

        self.token_types: list[int] = json.loads((self.dir / "token_type.json").read_text(encoding="utf-8"))
        special_ids = meta.get("special_ids") or {}
        self.eos_id: int = int(special_ids.get("tokenizer.ggml.eos_token_id", 248046))
        self.bos_id: int = int(special_ids.get("tokenizer.ggml.bos_token_id", 248044))
        self.pad_id: int = int(special_ids.get("tokenizer.ggml.padding_token_id", 248044))

        # Control (type == 3) and User-Defined special tokens (type == 4 in GGUF token_type).
        # Qwen4 marks <think>/</think>/<tool_call>/<tool_response> as type 3,
        # while Qwen3.5 / Qwen3.8 Flash-Next marks those exact 6 tokens as type 4.
        self.special_tokens: dict[str, int] = {}
        self.special_id_set: set[int] = set()
        for idx, tt in enumerate(self.token_types):
            if tt in (3, 4) and idx < self.vocab_size and self.id_to_token[idx]:
                tok_str = self.id_to_token[idx]
                self.special_tokens[tok_str] = idx
                self.special_id_set.add(idx)

        # Some GGUF exports mark a real control piece as normal. Restore only
        # the exact native layout in memory. Never invent an ID or modify a pack.
        self.vision_repaired = False
        vision = {"<|vision_start|>": 248053, "<|vision_end|>": 248054, "<|image_pad|>": 248056}
        if (self.vocab_size > 248056 and
                all(self.id_to_token[i] == token and self.special_tokens.get(token, i) == i
                    for token, i in vision.items())):
            for token, i in vision.items():
                if token not in self.special_tokens:
                    self.special_tokens[token] = i
                    self.special_id_set.add(i)
                    self.vision_repaired = True

        self.im_start_id = self.special_tokens.get("<|im_start|>", 248045)
        self.im_end_id = self.special_tokens.get("<|im_end|>", 248046)
        self.endoftext_id = self.special_tokens.get("<|endoftext|>", 248044)
        self.think_start_id = self.special_tokens.get("<think>", 248068)
        self.think_end_id = self.special_tokens.get("</think>", 248069)
        self.eos_ids: set[int] = {self.eos_id, self.im_end_id, self.endoftext_id}

        # Pre-compiled special splitter (longest first)
        if self.special_tokens:
            ordered = sorted(self.special_tokens.keys(), key=len, reverse=True)
            self._special_re = re.compile("(" + "|".join(re.escape(s) for s in ordered) + ")")
        else:
            self._special_re = None

        # Pre-tokenization regex from tokenizer.json (Qwen4 / Qwen3.5 pattern)
        pat_str = meta.get("pre_pattern") or (
            r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
            r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        )
        self._pre_re = regex.compile(pat_str)

        # Byte <-> Unicode tables
        self._b2u = _bytes_to_unicode()
        self._u2b = {v: k for k, v in self._b2u.items()}

        # Load BPE merge ranks
        merges_path = self.dir / "merges.txt"
        self._bpe_ranks: dict[tuple[str, str], int] = {}
        rank = 0
        with merges_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line or line.startswith("#version:"):
                    continue
                s = line.rstrip("\r\n")
                parts = s.split(" ")
                if len(parts) == 2:
                    self._bpe_ranks[(parts[0], parts[1])] = rank
                    rank += 1

        self._bpe_cached = functools.lru_cache(maxsize=65536)(self._bpe_uncached)

        # Jinja2 chat template environment
        self._jinja_env = jinja2.Environment(
            extensions=[_GenerationTagExtension],
            autoescape=False,
            trim_blocks=False,
            lstrip_blocks=False,
        )
        self._jinja_env.globals["raise_exception"] = self._raise_template_err
        self._jinja_env.filters["tojson"] = lambda v: json.dumps(v, ensure_ascii=False)
        tmpl_path = self.dir / "chat_template.jinja"
        tmpl_text = tmpl_path.read_text(encoding="utf-8") if tmpl_path.is_file() else ""
        self._tmpl_supports_medium = ("'medium'" in tmpl_text) or ('"medium"' in tmpl_text)
        self._tmpl_forbids_mid_system = "System message must be at the beginning" in tmpl_text
        self._chat_tmpl = self._jinja_env.from_string(tmpl_text) if tmpl_text else None

    @staticmethod
    def _raise_template_err(msg: str) -> None:
        raise ValueError(f"Chat template error: {msg}")

    def _bpe_uncached(self, token: str) -> tuple[int, ...]:
        if token in self.vocab:
            return (self.vocab[token],)
        word = list(token)
        if len(word) <= 1:
            tid = self.vocab.get(token)
            return (tid,) if tid is not None else ()

        ranks = self._bpe_ranks
        while len(word) > 1:
            best_rank = 10**9
            best_pair: tuple[str, str] | None = None
            prev = word[0]
            for cur in word[1:]:
                r = ranks.get((prev, cur))
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = (prev, cur)
                prev = cur
            if best_pair is None:
                break
            first, second = best_pair
            new_word: list[str] = []
            i = 0
            n = len(word)
            while i < n:
                if i < n - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word

        out: list[int] = []
        v = self.vocab
        for piece in word:
            tid = v.get(piece)
            if tid is not None:
                out.append(tid)
        return tuple(out)

    def _encode_ordinary(self, text: str) -> list[int]:
        if not text:
            return []
        ids: list[int] = []
        b2u = self._b2u
        bpe = self._bpe_cached
        for match in self._pre_re.finditer(text):
            piece = match.group(0)
            encoded = "".join(b2u[b] for b in piece.encode("utf-8"))
            ids.extend(bpe(encoded))
        return ids

    def encode(self, text: str, *, allow_special: bool = True) -> list[int]:
        if not text:
            return []
        if not allow_special or self._special_re is None:
            return self._encode_ordinary(text)
        ids: list[int] = []
        for chunk in self._special_re.split(text):
            if not chunk:
                continue
            sid = self.special_tokens.get(chunk)
            if sid is not None:
                ids.append(sid)
            else:
                ids.extend(self._encode_ordinary(chunk))
        return ids

    def token_to_bytes(self, tid: int, *, skip_special: bool = False) -> bytes:
        if tid < 0 or tid >= self.vocab_size:
            return b""
        if tid in self.special_id_set:
            if skip_special:
                return b""
            return self.id_to_token[tid].encode("utf-8")
        tok = self.id_to_token[tid]
        u2b = self._u2b
        return bytes(u2b[ch] for ch in tok if ch in u2b)

    def decode(self, ids: list[int], *, skip_special: bool = True) -> str:
        buf = bytearray()
        for tid in ids:
            buf.extend(self.token_to_bytes(tid, skip_special=skip_special))
        return buf.decode("utf-8", errors="replace")

    @staticmethod
    def _normalize_effort(
        reasoning_effort: Any,
        enable_thinking: Any,
        default_effort: str = "off",
        *,
        supports_medium: bool = False,
    ) -> tuple[str, bool]:
        """Map OpenAI/Anthropic/Wizza thinking parameters to template effort ('off'|'low'|'medium'|'high'|'xhigh')."""
        if enable_thinking is False:
            return "off", False
        if isinstance(reasoning_effort, str):
            val = reasoning_effort.strip().lower()
            if val in ("none", "off", "false", "0", "disabled"):
                return "off", False
            if val in ("low", "minimal"):
                return "low", True
            if val == "medium":
                return ("medium" if supports_medium else "high"), True
            if val == "high":
                return "high", True
            if val in ("xhigh", "extra_high", "extra-high", "extra high", "max"):
                return "xhigh", True
        if enable_thinking is True:
            return ("medium" if supports_medium else "high"), True
        if default_effort in ("none", "off", ""):
            return "off", False
        if default_effort == "medium" and not supports_medium:
            return "high", True
        return default_effort, True

    @staticmethod
    def _normalize_messages(
        messages: list[dict[str, Any]],
        *,
        forbid_mid_system: bool = False,
    ) -> list[dict[str, Any]]:
        """Normalize messages for both Qwen4 and Qwen3.8 Flash-Next chat templates."""
        out: list[dict[str, Any]] = []
        seen_non_system = False
        for m in messages:
            if not isinstance(m, dict):
                continue
            mc = dict(m)
            role = mc.get("role")
            if role in ("system", "developer"):
                if forbid_mid_system and seen_non_system:
                    # Keep prefix KV intact while avoiding Jinja exception on templates requiring leading system msgs
                    mc["role"] = "user"
            else:
                seen_non_system = True

            if role == "assistant" and "reasoning_content" not in mc and isinstance(mc.get("reasoning"), str):
                mc["reasoning_content"] = mc["reasoning"]

            tcs = mc.get("tool_calls")
            if isinstance(tcs, list):
                fixed_tcs = []
                for tc in tcs:
                    if not isinstance(tc, dict):
                        continue
                    tc_copy = dict(tc)
                    fn = tc_copy.get("function")
                    if isinstance(fn, dict):
                        fn_copy = dict(fn)
                        args = fn_copy.get("arguments")
                        if isinstance(args, str):
                            try:
                                parsed = json.loads(args) if args.strip() else {}
                                fn_copy["arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
                            except Exception:
                                fn_copy["arguments"] = {"raw": args}
                        elif args is None:
                            fn_copy["arguments"] = {}
                        tc_copy["function"] = fn_copy
                    elif isinstance(tc_copy.get("arguments"), str):
                        raw_args = tc_copy["arguments"]
                        try:
                            parsed = json.loads(raw_args) if raw_args.strip() else {}
                            tc_copy["arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
                        except Exception:
                            tc_copy["arguments"] = {"raw": raw_args}
                    fixed_tcs.append(tc_copy)
                mc["tool_calls"] = fixed_tcs
            out.append(mc)
        return out

    def render_chat_prompt(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        reasoning_effort: Any = None,
        enable_thinking: Any = None,
        default_effort: str = "off",
        preserve_thinking: bool = True,
        add_generation_prompt: bool = True,
    ) -> tuple[str, list[int], bool]:
        """Render Qwen4 / Qwen3.8 chat prompt and return (prompt_text, token_ids, thinking_enabled)."""
        effort, thinking_on = self._normalize_effort(
            reasoning_effort,
            enable_thinking,
            default_effort,
            supports_medium=self._tmpl_supports_medium,
        )
        norm_msgs = self._normalize_messages(messages, forbid_mid_system=self._tmpl_forbids_mid_system)
        if self._chat_tmpl is not None:
            prompt_text = self._chat_tmpl.render(
                messages=norm_msgs,
                tools=tools or None,
                reasoning_effort=effort,
                enable_thinking=thinking_on,
                preserve_thinking=preserve_thinking,
                add_generation_prompt=add_generation_prompt,
            )
        else:
            parts = [f"<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n"]
            for m in norm_msgs:
                role = "system" if m.get("role") == "developer" else m.get("role", "user")
                parts.append(f"<|im_start|>{role}\n{m.get('content') or ''}<|im_end|>\n")
            if add_generation_prompt:
                parts.append("<|im_start|>assistant\n<think>" + ("</think>" if not thinking_on else ""))
            prompt_text = "".join(parts)

        # Anti-injection safe encoding: encode structural special tags as special IDs,
        # while ordinary message text is encoded cleanly.
        ids = self.encode(prompt_text, allow_special=True)
        return prompt_text, ids, thinking_on


class StreamUtf8Decoder:
    """Incremental UTF-8 byte decoder preventing broken Thai / emoji split across tokens."""

    def __init__(self, tok: WizzaTokenizer) -> None:
        self._tok = tok
        self._dec = codecs.getincrementaldecoder("utf-8")("replace")

    def push(self, tid: int) -> str:
        if tid in self._tok.special_id_set:
            flushed = self._dec.decode(b"", final=True)
            self._dec.reset()
            return flushed + self._tok.id_to_token[tid]
        raw = self._tok.token_to_bytes(tid, skip_special=False)
        return self._dec.decode(raw, final=False) if raw else ""

    def flush(self) -> str:
        out = self._dec.decode(b"", final=True)
        self._dec.reset()
        return out

    def has_pending(self) -> bool:
        try:
            return bool(self._dec.getstate()[0])
        except Exception:
            return False


_RE_TOOL_BLOCK = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
_RE_FN_TAG = re.compile(r"<function=([^>\n]+)>\s*(.*?)\s*</function>", re.S)
_RE_PARAM_TAG = re.compile(r"<parameter=([^>\n]+)>\s*(.*?)\s*</parameter>", re.S)


def parse_qwen4_tool_calls(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Extract Qwen4 XML or JSON <tool_call> blocks from assistant text.

    Returns (cleaned_text_without_tool_blocks, list_of_openai_tool_calls).
    """
    if "<tool_call>" not in text:
        return text, []
    calls: list[dict[str, Any]] = []
    idx = 0

    def _coerce(raw_val: str) -> Any:
        s = raw_val.strip()
        if s in ("true", "false", "null") or (s and s[0] in "{[\"-0123456789"):
            try:
                return json.loads(s)
            except Exception:
                return raw_val
        return raw_val

    for m in _RE_TOOL_BLOCK.finditer(text):
        body = m.group(1).strip()
        fn_m = _RE_FN_TAG.search(body)
        if fn_m:
            name = fn_m.group(1).strip()
            params_body = fn_m.group(2)
            args: dict[str, Any] = {}
            for pm in _RE_PARAM_TAG.finditer(params_body):
                k = pm.group(1).strip()
                v = pm.group(2)
                if v.startswith("\n"):
                    v = v[1:]
                if v.endswith("\n"):
                    v = v[:-1]
                args[k] = _coerce(v)
            calls.append({
                "index": idx,
                "id": f"call_wizza_{idx}_{abs(hash((name, json.dumps(args, sort_keys=True, ensure_ascii=False)))) % 1000000:06d}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
            })
            idx += 1
        else:
            # JSON fallback format: <tool_call>{"name": "...", "arguments": {...}}</tool_call>
            try:
                obj = json.loads(body)
                if isinstance(obj, dict) and "name" in obj:
                    a = obj.get("arguments", {})
                    calls.append({
                        "index": idx,
                        "id": f"call_wizza_{idx}_{abs(hash(body)) % 1000000:06d}",
                        "type": "function",
                        "function": {
                            "name": str(obj["name"]),
                            "arguments": a if isinstance(a, str) else json.dumps(a, ensure_ascii=False),
                        },
                    })
                    idx += 1
            except Exception:
                pass

    cleaned = _RE_TOOL_BLOCK.sub("", text).strip()
    return cleaned, calls
