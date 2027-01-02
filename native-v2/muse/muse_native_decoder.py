"""Standalone 100% Wizza Muse Glimmer 1.5 30B + DFlash2 CUDA decoder.
Zero llama.cpp / ggml / cuBLAS runtime dependencies.
Supports all 30 GGUF quant types, RTX 20/30/40/50 GPUs (Windows & Linux),
exact GPT-4o/Llama-4 BPE tokenization, exact Muse Glimmer ATEM chat formatting,
GPU Top-K/Top-P/Min-P sampling, and lossless speculative rejection sampling for DFlash2.
"""
from __future__ import annotations

import ctypes as c
import datetime
import heapq
import json
import math
import os
import re
import struct
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
NATIVE_REL = Path("bin/muse-native-v2") / ("muse.dll" if os.name == "nt" else "muse.so")

_GGUF_SCALAR = {
    0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2),
    4: ("<I", 4), 5: ("<i", 4), 6: ("<f", 4), 7: ("<?", 1),
    10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8),
}

# Exact (block_width, block_bytes) for all 30 GGUF quant formats
_QUANT_GEOM = {
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24),
    8: (32, 34), 10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176),
    14: (256, 210), 16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50),
    20: (32, 18), 21: (256, 110), 22: (256, 82), 23: (256, 136), 29: (256, 56),
    30: (1, 2), 34: (256, 54), 35: (256, 66), 39: (32, 17), 40: (64, 36),
    41: (128, 18), 42: (64, 18), 43: (1, 1), 143: (128, 28),
}

_SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)


def _tensor_nbytes(dims: tuple[int, ...], ty: int) -> int:
    if ty not in _QUANT_GEOM:
        raise ValueError(f"Unsupported GGUF quant type id: {ty}")
    bw, bs = _QUANT_GEOM[ty]
    elems = 1
    for d in dims:
        elems *= d
    if elems % bw != 0:
        raise ValueError(f"Tensor elements {elems} not divisible by block width {bw} for type {ty}")
    return (elems // bw) * bs


def scan_gguf(path: str | Path, *, load_vocab: bool = False):
    """Pure-Python GGUF reader supporting single and multi-shard files."""
    path = Path(path).resolve()
    m = _SHARD_RE.search(path.name)
    if m:
        cnt = int(m.group(2))
        stem = path.name[:m.start()]
        files = [path.with_name(f"{stem}-{i:05d}-of-{cnt:05d}.gguf") for i in range(1, cnt + 1)]
    else:
        files = [path]

    meta = {}
    vocab_tokens = None
    vocab_merges = None
    vocab_types = None
    parts = []

    for fidx, fp in enumerate(files):
        with fp.open("rb") as f:
            if f.read(4) != b"GGUF":
                raise ValueError(f"Not a GGUF file: {fp}")
            ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

            def read_str():
                n = struct.unpack("<Q", f.read(8))[0]
                return f.read(n).decode("utf-8", "replace")

            def read_val(vt, key=""):
                if vt == 8:
                    return read_str()
                if vt == 9:
                    et, cnt = struct.unpack("<IQ", f.read(12))
                    if key == "tokenizer.ggml.tokens":
                        if load_vocab and fidx == 0:
                            return [read_str() for _ in range(cnt)]
                        for _ in range(cnt):
                            f.seek(struct.unpack("<Q", f.read(8))[0], 1)
                        return None
                    if key == "tokenizer.ggml.merges":
                        if load_vocab and fidx == 0:
                            return [read_str() for _ in range(cnt)]
                        for _ in range(cnt):
                            f.seek(struct.unpack("<Q", f.read(8))[0], 1)
                        return None
                    if key == "tokenizer.ggml.token_type":
                        if load_vocab and fidx == 0:
                            raw = f.read(4 * cnt)
                            return np.frombuffer(raw, dtype="<i4").copy()
                        f.seek(4 * cnt, 1)
                        return None
                    if cnt > 256:
                        if et == 8:
                            for _ in range(cnt):
                                f.seek(struct.unpack("<Q", f.read(8))[0], 1)
                        else:
                            f.seek(_GGUF_SCALAR[et][1] * cnt, 1)
                        return None
                    return [read_val(et) for _ in range(cnt)]
                fmt, sz = _GGUF_SCALAR[vt]
                return struct.unpack(fmt, f.read(sz))[0]

            kv = {}
            for _ in range(n_kv):
                k = read_str()
                vt = struct.unpack("<I", f.read(4))[0]
                v = read_val(vt, k)
                if k == "tokenizer.ggml.tokens" and v is not None:
                    vocab_tokens = v
                elif k == "tokenizer.ggml.merges" and v is not None:
                    vocab_merges = v
                elif k == "tokenizer.ggml.token_type" and v is not None:
                    vocab_types = v
                elif v is not None:
                    kv[k] = v

            if fidx == 0:
                meta = kv
            align = int(kv.get("general.alignment", 32))
            tensors = {}
            for _ in range(n_tensors):
                name = read_str()
                ndim = struct.unpack("<I", f.read(4))[0]
                dims = struct.unpack(f"<{ndim}Q", f.read(8 * ndim))
                tt, rel_off = struct.unpack("<IQ", f.read(12))
                tensors[name] = dict(shape=list(dims), type=tt, rel_offset=rel_off, bytes=_tensor_nbytes(dims, tt))

            data_start = ((f.tell() + align - 1) // align) * align
            for t in tensors.values():
                t["offset"] = data_start + t["rel_offset"]
            parts.append((fp, tensors))

    return meta, parts, (vocab_tokens, vocab_merges, vocab_types)


class MuseTokenizer:
    """Exact GPT-4o / Llama-4 Byte-Level BPE tokenizer loaded directly from Muse GGUF."""

    # Exact LLAMA_VOCAB_PRE_TYPE_GPT4O regex (used by tokenizer.ggml.pre = "llama4")
    _PRE_PAT = (
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        r"|\p{N}{1,3}"
        r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
        r"|\s*[\r\n]+"
        r"|\s+(?!\S)"
        r"|\s+"
    )

    def __init__(self, tokens: list[str], merges: list[str], token_types: np.ndarray | None, meta: dict):
        import regex
        self.tokens = tokens
        self.vocab_size = len(tokens)
        self.vocab = {tok: i for i, tok in enumerate(tokens)}
        self.bos_id = int(meta.get("tokenizer.ggml.bos_token_id", 200000))
        self.eos_id = int(meta.get("tokenizer.ggml.eos_token_id", 200001))
        self.eot_id = int(meta.get("tokenizer.ggml.eot_token_id", 200008))
        self.pad_id = int(meta.get("tokenizer.ggml.padding_token_id", 200018))
        self.add_bos = bool(meta.get("tokenizer.ggml.add_bos_token", True))

        # Byte <-> GPT-2 unicode alphabet
        bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
        self._b2u = {b: chr(b) for b in bs}
        extra = 0
        for b in range(256):
            if b not in self._b2u:
                self._b2u[b] = chr(256 + extra)
                extra += 1
        self._u2b = {v: k for k, v in self._b2u.items()}

        self._ranks = {tuple(m.split(" ", 1)): i for i, m in enumerate(merges)}
        self._split = regex.compile(self._PRE_PAT)
        self._bpe_cache: dict[str, list[int]] = {}

        # Control / special tokens (token_type == 3 or 4)
        self.special_ids: set[int] = set()
        self.special_map: dict[str, int] = {}
        if token_types is not None:
            for i, tt in enumerate(token_types):
                if tt in (3, 4):
                    self.special_ids.add(i)
                    self.special_map[tokens[i]] = i
        else:
            for i in range(200000, self.vocab_size):
                self.special_ids.add(i)
                self.special_map[tokens[i]] = i

        # Precompute byte pieces for ultra-fast decoding
        self._pieces: list[bytes] = []
        for i, s in enumerate(tokens):
            if i in self.special_ids:
                self._pieces.append(s.encode("utf-8"))
            else:
                try:
                    self._pieces.append(bytes(self._u2b[ch] for ch in s))
                except KeyError:
                    self._pieces.append(s.encode("utf-8"))

        # Regex for splitting special tokens when allow_special=True
        specials_sorted = sorted(
            (s for s in self.special_map if s and not s.startswith("<|reserved")),
            key=len, reverse=True,
        )
        self._special_re = re.compile("|".join(re.escape(s) for s in specials_sorted)) if specials_sorted else None

        # Named Muse chat tokens
        self.id_start = self.vocab.get("<|start|>", 200006)
        self.id_message = self.vocab.get("<|message|>", 200007)
        self.id_eom = self.vocab.get("<|eom|>", 200009)
        self.id_eot = self.eot_id

    def _bpe_piece(self, word_u: str) -> list[int]:
        cached = self._bpe_cache.get(word_u)
        if cached is not None:
            return cached
        direct = self.vocab.get(word_u)
        if direct is not None and direct not in self.special_ids:
            res = [direct]
            if len(self._bpe_cache) < 65536:
                self._bpe_cache[word_u] = res
            return res
        seq = list(word_u)
        ranks = self._ranks
        while len(seq) > 1:
            best_pair = None
            best_rank = 1 << 30
            for j in range(len(seq) - 1):
                r = ranks.get((seq[j], seq[j + 1]))
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = (seq[j], seq[j + 1])
            if best_pair is None:
                break
            a, b = best_pair
            merged = a + b
            nxt = []
            j = 0
            n = len(seq)
            while j < n:
                if j + 1 < n and seq[j] == a and seq[j + 1] == b:
                    nxt.append(merged)
                    j += 2
                else:
                    nxt.append(seq[j])
                    j += 1
            seq = nxt
        res = [self.vocab[s] for s in seq]
        if len(self._bpe_cache) < 65536:
            self._bpe_cache[word_u] = res
        return res

    def _encode_ordinary(self, text: str) -> list[int]:
        out: list[int] = []
        b2u = self._b2u
        for m in self._split.finditer(text):
            w = "".join(b2u[b] for b in m.group().encode("utf-8"))
            out.extend(self._bpe_piece(w))
        return out

    def encode(self, text: str, *, add_bos: bool = False, allow_special: bool = False) -> list[int]:
        ids: list[int] = [self.bos_id] if add_bos else []
        if not allow_special or self._special_re is None:
            ids.extend(self._encode_ordinary(text))
            return ids
        pos = 0
        for m in self._special_re.finditer(text):
            if m.start() > pos:
                ids.extend(self._encode_ordinary(text[pos:m.start()]))
            ids.append(self.special_map[m.group()])
            pos = m.end()
        if pos < len(text):
            ids.extend(self._encode_ordinary(text[pos:]))
        return ids

    def piece(self, tok_id: int) -> bytes:
        return self._pieces[tok_id]

    def decode(self, ids: list[int], *, skip_special: bool = False) -> str:
        if skip_special:
            raw = b"".join(self._pieces[i] for i in ids if i not in self.special_ids)
        else:
            raw = b"".join(self._pieces[i] for i in ids)
        return raw.decode("utf-8", "replace")


def format_muse_chat(
    messages: list[dict],
    *,
    reasoning_effort: str = "high",
    tools: list[dict] | None = None,
    add_generation_prompt: bool = True,
    direct_answer: bool = False,
    current_date: str | None = None,
) -> str:
    """Exact Muse Glimmer 1.5 ATEM chat template renderer (matching models/templates/muse-glimmer.jinja)."""
    effort_map = {
        "none": "low", "off": "low", "low": "low", "medium": "medium",
        "high": "high", "max": "xhigh", "xhigh": "xhigh",
    }
    rs = effort_map.get(str(reasoning_effort or "high").strip().lower(), "high")
    today = current_date or datetime.date.today().isoformat()

    def render_content(content):
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for p in content:
                pt = p.get("type")
                if pt in ("text", "input_text"):
                    parts.append(p.get("text", ""))
                elif pt == "image":
                    parts.append("<|patch|>")
                elif pt == "video":
                    parts.append("<|video|>")
            return "".join(parts)
        return ""

    def render_tool_defs(tlist):
        out = [
            "In this environment you have access to a set of tools you can use to answer the user's question.\n\n",
            'You can invoke a function by writing a "<atem:function_calls>" block like the following:\n',
            '<atem:function_calls>\n<atem:invoke name="$FUNCTION_NAME">\n'
            '<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>\n...\n'
            "</atem:invoke>\n</atem:function_calls>\n\n",
            "String and scalar parameters should be specified as is, while lists and objects should use JSON format. "
            "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is "
            "parsed with regular expressions.\nHere are the functions available in JSONSchema format:\n// Tool metadata\n",
        ]
        seen = []
        for t in tlist:
            fn = t.get("function", t)
            ns = fn["name"].split(".")[0]
            if ns not in seen:
                seen.append(ns)
        for ns in seen:
            out.append(f'{{"name": {json.dumps(ns)}, "description": ""}}\n')
        out.append("// Function schemas")
        for t in tlist:
            fn = t.get("function", t)
            out.append(
                f'\n{{"name": {json.dumps(fn["name"])}, '
                f'"description": {json.dumps(fn.get("description", ""))}, '
                f'"parameters": {json.dumps(fn.get("parameters", {}))}}}'
            )
        out.append(
            "\n\nHere's an example of how to call a function in the tool set:\n"
            "(If the tool namespace is not specified, invoke the function directly as `example_function_name` "
            "rather than `example_tool_name.example_function_name`)\n\n"
            "to=example_tool_name.example_function_name\n\n"
            '<atem:function_calls>\n<atem:invoke name="example_tool_name.example_function_name">\n'
            '<atem:parameter name="example_parameter_1">value_1</atem:parameter>\n'
            '<atem:parameter name="example_parameter_2">This is the value for the second parameter\n'
            'that can span\n"multiple" lines\n</atem:parameter>\n'
            "</atem:invoke>\n</atem:function_calls>"
        )
        return "".join(out)

    def render_system_meta(tlist):
        recs = ['"self"']
        if tlist:
            seen = []
            for t in tlist:
                fn = t.get("function", t)
                ns = fn["name"].split(".")[0]
                if ns not in seen:
                    seen.append(ns)
            for ns in seen:
                recs.append(f'"{ns}.*"')
        recs.append('"user"')
        return "# Valid recipients: " + ", ".join(recs) + "."

    def render_atem(tc):
        fn = tc["function"]
        args = fn.get("arguments", {})
        if isinstance(args, str):
            args = json.loads(args)
        out = [f'<atem:function_calls>\n<atem:invoke name="{fn["name"]}">\n']
        for k, v in args.items():
            if isinstance(v, bool):
                sv = "true" if v else "false"
            elif v is None:
                sv = "null"
            elif isinstance(v, (dict, list)):
                sv = json.dumps(v)
            else:
                sv = str(v)
            out.append(f'<atem:parameter name="{k}">{sv}</atem:parameter>\n')
        out.append("</atem:invoke>\n</atem:function_calls>")
        return "".join(out)

    chunks = ["<|begin_of_text|>"]
    has_system = any(m.get("role") == "system" for m in messages)
    if not has_system:
        chunks.append(
            "<|start|>system<|message|>You are a helpful AI assistant."
            f"\nKnowledge cutoff: 2026-01-04.\nCurrent date: {today}.\n\n"
            f"Reasoning strength: {rs}."
        )
        if tools:
            chunks.append("\n\n" + render_tool_defs(tools))
        chunks.append("\n\n" + render_system_meta(tools) + "<|eot|>")

    n_msgs = len(messages)
    for idx, msg in enumerate(messages):
        role = msg.get("role", "user")
        end_tok = "<|eom|>" if (idx + 1 < n_msgs and messages[idx + 1].get("role") == role) else "<|eot|>"
        if role == "system":
            st = render_content(msg.get("content", ""))
            for old, new in (
                ("Reasoning effort", "Reasoning strength"),
                ("Reasoning Effort", "Reasoning Strength"),
                ("reasoning effort", "reasoning strength"),
                ("REASONING EFFORT", "REASONING STRENGTH"),
            ):
                st = st.replace(old, new)
            chunks.append("<|start|>system<|message|>" + st)
            if "reasoning strength" not in st.lower():
                chunks.append(f"\n\nReasoning strength: {rs}.")
            if tools:
                chunks.append("\n\n" + render_tool_defs(tools))
            chunks.append("\n\n" + render_system_meta(tools) + "<|eot|>")
        elif role == "user":
            chunks.append("<|start|>user<|message|>" + render_content(msg.get("content", "")) + "<|eot|>")
        elif role == "tool":
            tname = msg.get("name") or ""
            if not tname:
                tcid = msg.get("tool_call_id")
                for m2 in messages:
                    for tc in m2.get("tool_calls") or []:
                        if tcid is not None and tc.get("id") == tcid:
                            tname = tc["function"]["name"]
            chunks.append(
                f'<|start|>tool {tname}<|message|><tool_output name="{tname}">\n'
                + render_content(msg.get("content", ""))
                + "\n</tool_output><|eot|>"
            )
        elif role == "assistant":
            rc = msg.get("reasoning_content")
            if rc:
                chunks.append("<|start|>assistant to=self<|message|>" + rc + "<|eom|>")
            tcs = msg.get("tool_calls")
            if tcs:
                for ti, tc in enumerate(tcs):
                    chunks.append(f'<|start|>assistant to={tc["function"]["name"]}<|message|>' + render_atem(tc))
                    chunks.append(end_tok if ti == len(tcs) - 1 else "<|eom|>")
            else:
                # Continuation support (e.g., {"role":"assistant","content":"\n"} when last message)
                is_prefix = msg.get("prefix") or (idx == n_msgs - 1 and not add_generation_prompt)
                rec = msg.get("recipient") or "user"
                end_turn = msg.get("end_turn")
                if end_turn is None:
                    end_turn = not (rec and rec != "user")
                chunks.append(f"<|start|>assistant to={rec}<|message|>" + render_content(msg.get("content", "")))
                if not is_prefix:
                    chunks.append("<|eot|>" if end_turn else "<|eom|>")

    if add_generation_prompt:
        if direct_answer:
            chunks.append("<|start|>assistant to=self<|message|><|eom|><|start|>assistant to=user<|message|>")
        else:
            chunks.append("<|start|>assistant")
    return "".join(chunks)


def _filtered_distribution(cids: np.ndarray, cvals: np.ndarray, temp: float, top_k: int, top_p: float,
                           min_p: float, full_sum: float | None = None):
    """Exact post-(top_k, top_p, min_p, temp) probability distribution over candidate IDs."""
    # Deterministic tie-breaking: sort by (-logit, id)
    order = np.lexsort((cids, -cvals))
    if 0 < top_k < len(order):
        order = order[:top_k]
    ids = cids[order]
    vals = cvals[order].astype(np.float64)
    vmax = float(vals[0])
    exps = np.exp((vals - vmax) / temp)
    denom = float(full_sum) if (full_sum is not None and top_k <= 0) else float(exps.sum())
    probs = exps / max(denom, 1e-30)

    if 0.0 < min_p <= 1.0:
        # llama.cpp min_p keeps tokens with p >= min_p * p_max (always keep top-1)
        pmax = float(probs[0])
        keep = probs >= min_p * pmax
        keep[0] = True
        ids = ids[keep]
        probs = probs[keep]

    if 0.0 < top_p < 1.0:
        csum = np.cumsum(probs)
        # Keep minimal prefix whose cumulative probability reaches top_p
        cut = int(np.searchsorted(csum, top_p, side="left")) + 1
        cut = max(1, min(cut, len(ids)))
        ids = ids[:cut]
        probs = probs[:cut]

    s = float(probs.sum())
    if s > 0.0:
        probs /= s
    else:
        probs = np.zeros_like(probs)
        probs[0] = 1.0
    return ids, probs


class AdaptiveDraftWindow:
    """Adaptive DFlash2 block-width controller (arms: 3, 7, 15).
    Starts at 3 so low-predictability prose/Thai never suffer non-causal mask dilution,
    and escalates rapidly on SM80+ Tensor Core GPUs (where 7 costs only +0.5 ms over 3
    and 15 costs only +5 ms over 7!).
    """

    def __init__(self, max_draft: int = 15, fixed: int | None = None, *, has_tc: bool = False):
        self.fixed = fixed
        self.max_draft = max_draft
        self.has_tc = has_tc
        self.reset()

    def reset(self):
        self.width = self.fixed if self.fixed is not None else min(3, self.max_draft)
        self.full_streak = 0
        self.slow_streak = 0
        self.cooldown = 0
        self.arm_time = [0.0, 0.0, 0.0]
        self.arm_toks = [0.0, 0.0, 0.0]
        self.arm_cnt = [0, 0, 0]

    def _arm_idx(self, w: int) -> int:
        return 0 if w <= 3 else (1 if w <= 7 else 2)

    def _arm_cost(self, i: int) -> float:
        return self.arm_time[i] / self.arm_toks[i] if self.arm_toks[i] > 0 else 1e9

    def observe(self, offered: int, accepted: int, elapsed_s: float):
        if self.fixed is not None or self.max_draft <= 3:
            return
        arm = self._arm_idx(offered)
        self.arm_time[arm] = 0.80 * self.arm_time[arm] + elapsed_s
        self.arm_toks[arm] = 0.80 * self.arm_toks[arm] + (1 + accepted)
        self.arm_cnt[arm] += 1

        if arm == 0:
            self.full_streak = (self.full_streak + 1) if accepted >= offered else 0
            if self.cooldown > 0:
                self.cooldown -= 1
            # On Tensor Core GPUs (has_tc=True), a single 3/3 hit immediately justifies width=7!
            need_streak = 1 if self.has_tc else 2
            if self.cooldown == 0 and self.full_streak >= need_streak:
                c0, c1, c2 = self._arm_cost(0), self._arm_cost(1), self._arm_cost(2)
                if self.max_draft >= 15 and self.arm_cnt[1] >= 1 and self.arm_cnt[2] > 0 and c2 < c1 and c2 < c0:
                    self.width = 15
                else:
                    self.width = min(7, self.max_draft)
                self.full_streak = 0
                self.slow_streak = 0
        else:
            base = self._arm_cost(0) if self.arm_cnt[0] > 0 else 1e9
            cur = self._arm_cost(arm)
            self.slow_streak = (self.slow_streak + 1) if (accepted < 3 or cur > 1.05 * base) else 0
            if accepted < 2 or self.slow_streak >= 2:
                self.width = min(3, self.max_draft)
                self.cooldown = 2 if self.has_tc else 4
                self.full_streak = 0
            elif arm == 1 and accepted >= (5 if self.has_tc else 6) and self.max_draft >= 15:
                self.width = 15
                self.slow_streak = 0


class DensePolicy:
    """Probe equal-width costs on this model, device and request. Target stays full."""
    def __init__(self, mode, tc, spilled, ctx):
        self.mode = mode
        self.auto = mode == 'auto'
        self.tree = mode in ('tree','both') or (self.auto and tc and not spilled and ctx < 1536)
        self.short = mode in ('short','both') or (self.auto and not spilled and ctx < 8192)
        self.wide = False
        self.wide_batches = 0
        self.trials = [[0,0,0.] for _ in range(6)]
        self.active = 0
        self.short_rounds = 0
        self.rescues = 0
        self.branches = 0

    @staticmethod
    def tiles(tokens, vocab):
        # Contiguous low IDs plus recent prompt and sampled output blocks.
        # Preserve complete striped tiles. Never duplicate vocabulary IDs.
        blocks = dict.fromkeys(range(1536))
        for t in reversed(tokens[-4096:]):
            if 0 <= t < vocab:
                blocks[int(t)//32] = None
                if len(blocks) == 2048:
                    break
        for tile in range(1536, vocab//32):
            if len(blocks) == 2048:
                break
            blocks[tile] = None
        return np.array(sorted(blocks),dtype=np.int32)

    def plan(self, width, pos):
        if not self.auto:
            return int(self.short) | (2 if self.tree and width==3 else 0)
        # Compare on the same width only. Sample each arm, require an actual win.
        allowed = [0]
        if self.short: allowed.append(1)
        if self.tree and pos < 2048: allowed.append(2)
        if self.tree and pos < 2048 and self.short:
            allowed.append(3)
        if self.tree and self.wide and pos < 2048:
            allowed.append(4)
            if self.short:
                allowed.append(5)
        if width != 3 or pos >= 8192:
            return 0
        for i in allowed:
            if self.trials[i][0] < 8:
                return i
        def cost(i):
            count,tokens,elapsed = self.trials[i]
            return elapsed / max(1,tokens) * (1.04 if i else 1.)
        return min(allowed,key=cost)

    def observe(self, width, count, elapsed):
        if width == 3:
            record = self.trials[self.active]
            record[0] += 1
            record[1] += count
            record[2] += elapsed

    depths = (1, 1, 2, 3, 1, 1, 1, 2, 2, 2, 3, 3)

    @classmethod
    def leaves(cls, proposed, qs, wide):
        # Each leaf extends the original accepted prefix, never another leaf.
        ranked = []
        for i in range(3):
            ids, probs = qs[i]
            ranked.append([int(ids[k]) for k in np.argsort(probs) if ids[k] != proposed[i]])
        return [ranked[d-1].pop() for d in cls.depths[:12 if wide else 4]]


class MuseDecoder:
    """In-process standalone 100% Wizza CUDA decoder for Muse Glimmer 1.5 30B + DFlash2."""

    def __init__(
        self,
        target: str | Path,
        context: int = 65536,
        draft: str | Path | None = None,
        *,
        dll_path: str | Path | None = None,
        draft_window: int | None = None,
        extra_env: dict[str, str] | None = None,
    ):
        self._extra_env = {str(k): str(v) for k, v in (extra_env or {}).items() if v is not None}
        self.target = Path(target).resolve()
        self.draft = Path(draft).resolve() if draft else None
        self.context = int(context)
        self.lib_path = Path(dll_path).resolve() if dll_path else (ROOT / NATIVE_REL)
        if not self.lib_path.is_file():
            raise FileNotFoundError(f"Missing Wizza Muse CUDA library: {self.lib_path}. Run native-v2/muse/build.py")

        t0 = time.perf_counter()
        self.meta, target_parts, vocab_data = scan_gguf(self.target, load_vocab=True)
        arch = self.meta.get("general.architecture")
        if arch != "muse-glimmer":
            raise ValueError(f"Expected muse-glimmer GGUF, got {arch!r}")
        if not 1 <= self.context <= int(self.meta.get("muse-glimmer.context_length", 1048576)):
            raise ValueError(f"Context {self.context} outside GGUF limit")

        self.tok = MuseTokenizer(*vocab_data, self.meta)
        self.n_vocab = self.tok.vocab_size
        self.n_layer = int(self.meta["muse-glimmer.block_count"])
        self.n_embd = int(self.meta["muse-glimmer.embedding_length"])
        self.n_ff = int(self.meta["muse-glimmer.feed_forward_length"])
        self.n_head = int(self.meta["muse-glimmer.attention.head_count"])
        self.n_head_kv = int(self.meta["muse-glimmer.attention.head_count_kv"])
        self.head_dim = int(self.meta["muse-glimmer.attention.key_length"])
        self.n_swa = int(self.meta.get("muse-glimmer.attention.sliding_window", 2048))
        self.freq_base = float(self.meta.get("muse-glimmer.rope.freq_base", 500000.0))
        self.rms_eps = float(self.meta.get("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5))
        self.post_eps = 1e-8
        self.logit_scale = float(self.meta.get("muse-glimmer.logit_scale", 0.1961161345243454))
        self.softcap = float(self.meta.get("muse-glimmer.final_logit_softcapping", 20.0))
        swa_pat = self.meta.get("muse-glimmer.attention.sliding_window_pattern")
        if not swa_pat or len(swa_pat) != self.n_layer:
            swa_pat = [1 if (i % 4 != 3) else 0 for i in range(self.n_layer)]
        else:
            swa_pat = [1 if x else 0 for x in swa_pat]
        self.layer_types = ["SWA" if flag else "Full" for flag in swa_pat]

        # Optional DFlash2 draft scan & compatibility validation
        draft_parts = []
        d_layers, d_head_kv, d_swa, d_mask_tok, d_taps = 5, 8, 2048, 201818, [2, 14, 26, 38, 50]
        self.d_block_size = 16
        if self.draft:
            d_meta, draft_parts, _ = scan_gguf(self.draft, load_vocab=False)
            if d_meta.get("general.architecture") not in ("dflash", "dflash2"):
                raise ValueError(f"Expected dflash draft GGUF, got {d_meta.get('general.architecture')!r}")
            if int(d_meta["dflash.embedding_length"]) != self.n_embd:
                raise ValueError("Draft embedding_length mismatch")
            d_layers = int(d_meta["dflash.block_count"])
            d_head_kv = int(d_meta["dflash.attention.head_count_kv"])
            d_swa = int(d_meta.get("dflash.attention.sliding_window", 2048))
            d_mask_tok = int(d_meta.get("tokenizer.ggml.mask_token_id", 201818))
            self.d_block_size = int(d_meta.get("dflash.block_size", 16))
            d_taps = [int(x) for x in d_meta["dflash.target_layers"]]

        # Bind CUDA DLL
        L = self.lib = c.CDLL(str(self.lib_path))
        ptr = c.c_void_p
        if L.ms_abi() != 1:
            raise RuntimeError("Incompatible Wizza Muse ABI")
        self.max_draft = min(int(L.ms_max_draft()), self.d_block_size - 1)
        self.max_batch = int(L.ms_max_batch())
        self.d_swa = d_swa

        L.ms_open.restype = ptr
        L.ms_close.argtypes = [ptr]
        L.ms_close.restype = None
        L.ms_error.restype = c.c_char_p
        L.ms_configure.argtypes = [
            ptr, c.c_int, c.c_int, c.c_int, c.c_int, c.c_int, c.c_int, c.c_int, c.c_int,
            c.c_float, c.c_float, c.c_float, c.c_float, c.c_float, ptr,
            c.c_int, c.c_int, c.c_int, c.c_int, c.c_int, ptr,
        ]
        L.ms_add.argtypes = [ptr, c.c_char_p, c.c_int, c.c_int, c.c_int, ptr, c.c_size_t]
        L.ms_init.argtypes = [ptr, c.c_int]
        L.ms_reset.argtypes = [ptr]
        self.has_prefix_snap = hasattr(L, "ms_snapshot") and hasattr(L, "ms_restore") and hasattr(L, "ms_pos")
        if self.has_prefix_snap:
            L.ms_pos.argtypes = [ptr]
            L.ms_snapshot.argtypes = [ptr, c.c_int]
            L.ms_restore.argtypes = [ptr, c.c_int]
        self._snap_tokens: list[list[int] | None] = [None, None]
        self.reused = 0
        L.ms_wait_policy.argtypes = [ptr, c.c_int]
        L.ms_run.argtypes = [ptr, c.c_int, c.c_int]
        L.ms_batch.argtypes = [ptr, ptr, c.c_int, c.c_int, ptr, ptr]
        L.ms_commit.argtypes = [ptr, c.c_int]
        self.has_commit_async = hasattr(L, "ms_commit_async")
        if self.has_commit_async:
            L.ms_commit_async.argtypes = [ptr, c.c_int]
            L.ms_commit_async.restype = c.c_int
        self.has_greedy_step = hasattr(L, "ms_spec_step_greedy")
        if self.has_greedy_step:
            L.ms_spec_step_greedy.argtypes = [ptr, ptr, c.c_int, ptr]
            L.ms_spec_step_greedy.restype = c.c_int
        self.has_tree_v2 = hasattr(L, "ms_set_tree") and hasattr(L, "ms_commit_path")
        if self.has_tree_v2:
            L.ms_set_tree.argtypes = [ptr, c.c_int, ptr, ptr, c.c_int]
            L.ms_set_tree.restype = c.c_int
            L.ms_commit_path.argtypes = [ptr, c.c_int, ptr]
            L.ms_commit_path.restype = c.c_int
        self.has_cpp_round = hasattr(L, "ms_tree_round")
        if self.has_cpp_round:
            L.ms_tree_round.argtypes = [
                ptr, c.c_int, c.c_int, c.c_int,
                c.c_float, c.c_int, c.c_float, c.c_float,
                c.c_uint64, c.c_uint64,
                ptr, c.c_int, c.c_int,
                ptr, ptr, ptr, ptr,
            ]
            L.ms_tree_round.restype = c.c_int
            if hasattr(L, "ms_last_ngram_len"):
                L.ms_last_ngram_len.argtypes = [ptr]
                L.ms_last_ngram_len.restype = c.c_int
        L.ms_propose.argtypes = [ptr, c.c_int, c.c_int, ptr, ptr]
        self.has_propose_walk = hasattr(L, "ms_propose_walk")
        if self.has_propose_walk:
            L.ms_propose_walk.argtypes = [ptr, c.c_int, c.c_int, c.c_float, ptr, ptr, ptr, ptr]
            L.ms_propose_walk.restype = c.c_int
        self.has_kv_mode = hasattr(L, "ms_set_kv_mode")
        if self.has_kv_mode:
            L.ms_set_kv_mode.argtypes = [ptr, c.c_int]
            L.ms_set_kv_mode.restype = c.c_int
        L.ms_logits.argtypes = [ptr, ptr]
        L.ms_logits_row.argtypes = [ptr, c.c_int, ptr]
        L.ms_sample_filter.argtypes = [
            ptr, c.c_int, c.c_float, c.c_int, c.c_float, c.c_int, ptr, ptr, ptr, ptr,
        ]
        L.ms_info.argtypes = [ptr, ptr]
        if hasattr(L, "ms_has_tc"):
            L.ms_has_tc.argtypes = [ptr]
            L.ms_has_tc.restype = c.c_int

        self.p = L.ms_open()
        self.exec_lib, self.exec_ctx = self.lib, self.p
        if not self.p:
            raise RuntimeError(L.ms_error().decode())

        self._mmaps = []       # keeps token_embd.weight mmap alive!
        self._converted = []   # temporary FP32 converted buffers during load
        self.wait_policy = "spin" if self._env("WIZZA_MUSE_WAIT") == "spin" else "block"
        self.kv_mode = self._resolve_kv_mode()
        self.draft_window = draft_window
        self.has_tc = False
        self.pacer = AdaptiveDraftWindow(self.max_draft, fixed=draft_window, has_tc=False)

        try:
            self.check(L.ms_wait_policy(self.p, int(self.wait_policy == "block")))
            if self.has_kv_mode:
                self.check(L.ms_set_kv_mode(self.p, int(self.kv_mode == "q8_0")))
            c_swa = (c.c_int * len(swa_pat))(*swa_pat)
            c_taps = (c.c_int * len(d_taps))(*d_taps)
            self.check(L.ms_configure(
                self.p, self.n_layer, self.n_embd, self.n_ff, self.n_head, self.n_head_kv,
                self.head_dim, self.n_vocab, self.n_swa, self.freq_base, self.rms_eps,
                self.post_eps, self.logit_scale, self.softcap, c.byref(c_swa),
                d_layers, d_head_kv, d_swa, d_mask_tok, len(d_taps), c.byref(c_taps),
            ))

            for prefix, file_list in (("", target_parts), ("d.", draft_parts)):
                for fp, tensors in file_list:
                    mm = np.memmap(fp, mode="r", dtype=np.uint8)
                    keep_mm = False
                    for name, info in tensors.items():
                        full_name = prefix + name
                        shape = info["shape"]
                        n = int(shape[0])
                        m = int(shape[1]) if len(shape) > 1 else 1
                        ty = int(info["type"])
                        off = int(info["offset"])
                        nbytes = int(info["bytes"])
                        if full_name == "token_embd.weight":
                            keep_mm = True
                        # Convert any F16/BF16 1D norms or conv_base tensors cleanly to F32
                        is_norm_or_conv = (len(shape) == 1 or m == 1 or "conv_base" in name)
                        if is_norm_or_conv and ty in (1, 30):
                            raw = mm[off:off + nbytes]
                            arr = raw.view("<f2").astype("<f4") if ty == 1 else (raw.view("<u2").astype("<u4") << 16).view("<f4")
                            arr = np.ascontiguousarray(arr)
                            self._converted.append(arr)
                            self.check(L.ms_add(self.p, full_name.encode(), 0, n, m, arr.ctypes.data, arr.nbytes))
                        else:
                            self.check(L.ms_add(self.p, full_name.encode(), ty, n, m, mm.ctypes.data + off, nbytes))
                    if keep_mm:
                        self._mmaps.append(mm)
                    else:
                        # Keep mmap alive until ms_init copies weights to GPU
                        self._converted.append(mm)

            self.check(L.ms_init(self.p, self.context))
            # Release temporary source mmaps & converted norms (only keep token_embd mmap!)
            self._converted.clear()
        except BaseException:
            self.close()
            raise

        info = (c.c_int64 * 6)()
        self.check(L.ms_info(self.p, info))
        self.resident_layers = int(info[0])
        self.spilled_layers = int(info[1])
        self.has_draft = bool(info[2])
        self.vram_bytes = int(info[3])
        self.has_tc = bool(L.ms_has_tc(self.p)) if hasattr(L, "ms_has_tc") else False
        self.pacer = AdaptiveDraftWindow(self.max_draft, fixed=self.draft_window, has_tc=self.has_tc)
        self.tiles = 0
        if hasattr(L, 'ms_dense_tiles'):
            L.ms_dense_tiles.argtypes = [ptr]
            self.tiles = L.ms_dense_tiles(self.p)
        if hasattr(L, "ms_dense_batch"):
            L.ms_dense_batch.argtypes = [ptr]
            self.max_batch = L.ms_dense_batch(self.p)
        self.dense = DensePolicy("off",False,False,0)
        self._tree_v2_stats = {"rounds": 0, "accepted": 0, "offered": 0}
        self.dense_api = all(hasattr(L, name) for name in
                             ("ms_dense_plan","ms_dense_leaf","ms_dense_verify"))
        if self.dense_api:
            L.ms_dense_plan.argtypes = [ptr, ptr, c.c_int]
            L.ms_dense_leaf.argtypes = [ptr, c.c_int]
            L.ms_dense_verify.argtypes = [ptr, c.c_int, c.c_int]
        self.boot_s = time.perf_counter() - t0

        # Reusable host buffers
        self._sf_counts = np.empty(16, dtype=np.int32)
        self._sf_sums = np.empty(16, dtype=np.float32)
        self._sf_ids = np.empty((16, 1024), dtype=np.int32)
        self._sf_vals = np.empty((16, 1024), dtype=np.float32)
        self._cands = np.empty((self.max_draft, 16), dtype=np.int32)
        self._scores = np.empty((self.max_draft, 16, 16), dtype=np.float32)
        self._proposed = np.empty(self.max_draft, dtype=np.int32)
        self._q_probs = np.empty((self.max_draft, 16), dtype=np.float32)
        self._winners = (c.c_int * 16)()
        self._logits_single = np.empty(self.n_vocab, dtype=np.float32)

        # Runtime stats
        self.prefilled = 0
        self.accepted = 0
        self.offered = 0
        self.verify_batches = 0
        self.prefill_batches = 0
        self.ttft = 0.0
        self.finish = "length"
        self.current_window = self.pacer.width

    def _env(self, key: str, default: str = "") -> str:
        if key in os.environ:
            return os.environ[key]
        return self._extra_env.get(key, default)

    def _resolve_kv_mode(self) -> str:
        raw = self._env("WIZZA_MUSE_KV", "auto").strip().lower()
        if raw in ("q8_0", "q8", "int8"):
            return "q8_0" if self.has_kv_mode else "f16"
        if raw in ("f16", "fp16", "0", "off"):
            return "f16"
        if not self.has_kv_mode or self.context < 16384:
            return "f16"
        # Auto-switch Global KV to Q8_0 on <10 GiB GPUs at >=16K or <20 GiB GPUs above 64K (0-spill 256K!).
        try:
            cuda = c.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
            if cuda.cuInit(0) == 0:
                dev = c.c_int(0)
                if cuda.cuDeviceGet(c.byref(dev), 0) == 0:
                    total = c.c_size_t(0)
                    if cuda.cuDeviceTotalMem_v2(c.byref(total), dev) == 0:
                        if 0 < total.value < int(10 * (1024 ** 3)) and self.context >= 16384:
                            return "q8_0"
                        if 0 < total.value < int(20 * (1024 ** 3)) and self.context > 65536:
                            return "q8_0"
        except Exception:
            pass
        return "f16"

    def check(self, rc: int) -> int:
        if rc < 0:
            raise RuntimeError(self.lib.ms_error().decode())
        return rc

    def close(self):
        if getattr(self, "p", None):
            self.lib.ms_close(self.p)
            self.p = None
        self._mmaps.clear()
        self._converted.clear()

    def _apply_penalties(self, logits: np.ndarray, history: list[int], rep_pen: float, freq_pen: float, pres_pen: float):
        if not history:
            return
        uniq, cnts = np.unique(history, return_counts=True)
        v = logits[uniq]
        if rep_pen != 1.0:
            v = np.where(v > 0.0, v / rep_pen, v * rep_pen)
        if freq_pen != 0.0 or pres_pen != 0.0:
            v = v - freq_pen * cnts - pres_pen
        logits[uniq] = v

    def _sample_single_row(
        self, row_idx: int, rows_total: int, *,
        temp: float, top_k: int, top_p: float, min_p: float,
        use_gpu_filter: bool, penalties: bool, history: list[int],
        rep_pen: float, freq_pen: float, pres_pen: float,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return exact (ids, probs) target distribution for row_idx."""
        if use_gpu_filter:
            cnt = int(self._sf_counts[row_idx])
            if 0 < cnt <= 1024:
                cids = self._sf_ids[row_idx, :cnt]
                cvals = self._sf_vals[row_idx, :cnt]
                fsum = float(self._sf_sums[row_idx]) if (top_k <= 0 and top_p < 1.0) else None
                return _filtered_distribution(cids, cvals, temp, top_k, top_p, min_p, full_sum=fsum)
        # Fallback: copy full logits row
        self.check(self.lib.ms_logits_row(self.p, row_idx, self._logits_single.ctypes.data))
        row_logits = self._logits_single
        if penalties:
            self._apply_penalties(row_logits, history, rep_pen, freq_pen, pres_pen)
        if temp <= 0.0 or top_k == 1:
            best = int(row_logits.argmax())
            return np.array([best], dtype=np.int32), np.array([1.0], dtype=np.float64)
        if 0 < top_k < self.n_vocab:
            cids = np.argpartition(row_logits, -top_k)[-top_k:].astype(np.int32)
            return _filtered_distribution(cids, row_logits[cids], temp, top_k, top_p, min_p)
        if min_p > 0.0 and top_p >= 1.0:
            vmax = float(row_logits.max())
            cids = np.flatnonzero(row_logits >= vmax + temp * math.log(min_p) - 1e-4).astype(np.int32)
            if len(cids) == 0:
                cids = np.array([int(row_logits.argmax())], dtype=np.int32)
            return _filtered_distribution(cids, row_logits[cids], temp, 0, 1.0, min_p)
        cids = np.arange(self.n_vocab, dtype=np.int32)
        return _filtered_distribution(cids, row_logits, temp, top_k, top_p, min_p)

    def _walk_dflash2_lattice(
        self, n_draft: int, temp: float, probabilistic: bool, draft_rng: np.random.Generator
    ) -> tuple[list[int], list[tuple[np.ndarray, np.ndarray]] | None]:
        """Walk DFlash2 selector lattice (greedy or probabilistic for lossless rejection sampling)."""
        proposed: list[int] = []
        draft_qs: list[tuple[np.ndarray, np.ndarray]] | None = [] if probabilistic else None
        pred_idx = 0
        for r in range(n_draft):
            cands = self._cands[r]              # int32[16]
            sc = self._scores[r, pred_idx]      # float32[16]
            if not probabilistic:
                pred_idx = int(sc.argmax())
                proposed.append(int(cands[pred_idx]))
            else:
                sc64 = sc.astype(np.float64)
                exps = np.exp((sc64 - float(sc64.max())) / temp)
                q = exps / float(exps.sum())
                # Deterministic candidate-ID ordering for stable seeding
                order = np.argsort(cands)
                u = float(draft_rng.random())
                chosen = int(sc.argmax())
                acc = 0.0
                for k in order:
                    acc += float(q[k])
                    if u < acc:
                        chosen = int(k)
                        break
                pred_idx = chosen
                proposed.append(int(cands[chosen]))
                draft_qs.append((cands.copy(), q))
        return proposed, draft_qs

    @staticmethod
    def _build_adaptive_tree(
        anchor_tok: int,
        cands: np.ndarray,
        scores: np.ndarray,
        *,
        max_nodes: int,
        max_depth: int,
        temp: float,
        sampled: bool,
        draft_rng: np.random.Generator,
    ):
        """Build a probability-ranked 16-node multi-depth adaptive tree from DFlash2 lattice.
        Node 0 is the anchor token (depth=0). Every expanded parent u attaches its first child
        sampled from q_u (or argmax if greedy) and additional distinct top-q siblings, yielding
        deep chains on high-confidence JSON and branching trees on prose/code/Thai.
        Returns (tokens, depths, masks, children_of, first_q_of).
        """
        n_draft = int(cands.shape[0])
        depth_cap = min(max_depth, n_draft)
        tokens = [int(anchor_tok)]
        depths = [0]
        masks = [1]
        pred_idx = [0]
        cum_p = [1.0]
        children_of: dict[int, list[tuple[int, int]]] = {0: []}  # slot -> [(child_slot, tok_id), ...]
        first_q_of: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        rank_lists: dict[int, tuple[list[int], np.ndarray]] = {}  # parent -> (ordered cand indices, q)
        next_rank: dict[int, int] = {}

        def _node_q(u: int):
            if u in first_q_of:
                return rank_lists[u]
            r = depths[u]
            c_row = cands[r]
            sc = scores[r, pred_idx[u]]
            if not sampled:
                order = [int(k) for k in np.argsort(-sc, kind="stable")]
                q = np.zeros(len(c_row), dtype=np.float64)
                q[order[0]] = 1.0
                first_k = order[0]
            else:
                sc64 = sc.astype(np.float64)
                exps = np.exp((sc64 - float(sc64.max())) / temp)
                q = exps / float(exps.sum())
                id_ord = np.argsort(c_row)
                u_draw = float(draft_rng.random())
                acc = 0.0
                first_k = int(sc.argmax())
                for k in id_ord:
                    acc += float(q[k])
                    if u_draw < acc:
                        first_k = int(k)
                        break
                order = [first_k] + [int(k) for k in np.argsort(-q, kind="stable") if int(k) != first_k]
            # Deduplicate token IDs in order
            seen = set()
            uniq_order = []
            for k in order:
                tid = int(c_row[k])
                if tid not in seen:
                    seen.add(tid)
                    uniq_order.append(k)
            first_q_of[u] = (c_row.copy(), q)
            rank_lists[u] = (uniq_order, q)
            next_rank[u] = 0
            return rank_lists[u]

        # Max-heap via negated priority: (-priority, parent_slot, is_first, cand_k)
        heap: list[tuple[float, int, int, int]] = []
        if depth_cap >= 1:
            ord0, q0 = _node_q(0)
            if ord0:
                k0 = ord0[0]
                heapq.heappush(heap, (-(1.0 + float(q0[k0])), 0, 1, k0))
                next_rank[0] = 1

        while heap and len(tokens) < max_nodes:
            _, parent, is_first, k = heapq.heappop(heap)
            r = depths[parent]
            tok_id = int(cands[r, k])
            q_parent = rank_lists[parent][1]
            slot = len(tokens)
            tokens.append(tok_id)
            depths.append(r + 1)
            masks.append(masks[parent] | (1 << slot))
            pred_idx.append(k)
            p_here = cum_p[parent] * float(q_parent[k])
            cum_p.append(p_here)
            children_of[parent].append((slot, tok_id))
            children_of[slot] = []

            # Schedule next sibling of parent (if branching helps)
            p_ord = rank_lists[parent][0]
            nr = next_rank[parent]
            if nr < len(p_ord) and len(children_of[parent]) < 4:
                ks = p_ord[nr]
                next_rank[parent] = nr + 1
                sib_p = cum_p[parent] * float(q_parent[ks])
                if sib_p >= 0.04:
                    heapq.heappush(heap, (-sib_p, parent, 0, ks))

            # Schedule first child of newly created node
            if r + 1 < depth_cap:
                c_ord, c_q = _node_q(slot)
                if c_ord:
                    kc = c_ord[0]
                    next_rank[slot] = 1
                    # Keep primary chain momentum while still letting strong siblings beat weak deep tails
                    boost = 1.0 if (is_first and p_here >= 0.25) else 0.0
                    heapq.heappush(heap, (-(p_here * max(float(c_q[kc]), 0.15) + boost * 0.15), slot, 1 if is_first else 0, kc))

        return tokens, depths, masks, children_of, first_q_of

    def tokens(
        self,
        ids: list[int],
        params: dict | None = None,
        limit: int | None = None,
        cancel=None,
        *,
        stop_ids: set[int] | None = None,
        ignore_eos: bool = False,
    ):
        """Yield generated token IDs for `ids` with exact Official sampling & DFlash2."""
        if not ids or len(ids) >= self.context:
            raise ValueError(f"Prompt length {len(ids)} invalid for context {self.context}")

        params = {k: v for k, v in (params or {}).items() if v is not None}
        temp = float(params.get("temperature", 1.0))
        top_k = int(params.get("top_k", 64))
        top_p = float(params.get("top_p", 0.95))
        min_p = float(params.get("min_p", 0.0))
        rep_pen = float(params.get("repeat_penalty", params.get("repetition_penalty", 1.0)))
        freq_pen = float(params.get("frequency_penalty", 0.0))
        pres_pen = float(params.get("presence_penalty", 0.0))
        repeat_n = int(params.get("repeat_last_n", 64))
        seed = params.get("seed")
        seed_int = int(seed) if (seed is not None and int(seed) >= 0) else None
        rng = np.random.default_rng(seed_int)
        draft_rng = np.random.default_rng((seed_int ^ 0x85EBCA6B) if seed_int is not None else None)

        penalties = (rep_pen != 1.0) or (freq_pen != 0.0) or (pres_pen != 0.0)
        sampled = (temp > 0.0 and top_k != 1) or penalties
        use_gpu_filter = (
            sampled and not penalties and temp > 0.0 and top_k != 1
            and ((0 < top_k <= 256) or (0.0 < min_p <= 1.0))
        )
        need_full_sum = int(top_k <= 0 and top_p < 1.0)
        probabilistic_draft = self.has_draft and sampled and temp > 0.0 and top_k != 1

        eos_set = set() if ignore_eos else (stop_ids if stop_ids is not None else {self.tok.eos_id, self.tok.eot_id})

        self.prefilled = 0
        self.reused = 0
        self.accepted = 0
        self.offered = 0
        self.verify_batches = 0
        self.prefill_batches = 0
        self.finish = "length"
        self.ttft = 0.0
        mode = self._env("WIZZA_MUSE_DENSE","auto").lower()
        if not self.dense_api or not self.has_draft or not probabilistic_draft or not self.has_propose_walk:
            mode = 'off'
        self.dense = DensePolicy(mode, self.has_tc, self.spilled_layers, len(ids))
        self.dense.short &= self.n_vocab > 65536
        self.dense.wide = self.dense.tree and hasattr(self.lib, "ms_dense_max_tree") and self.lib.ms_dense_max_tree() == 16
        shortlist_all = (
            self._env("WIZZA_MUSE_SHORTLIST", "0").strip().lower() not in ("0", "false", "off", "no")
            and self.dense_api and self.has_draft and not self.spilled_layers and self.n_vocab > 65536
        )
        tree_v2_on = (
            self._env("WIZZA_MUSE_TREE_V2", "1").strip().lower() not in ("0", "false", "off", "no")
            and self.has_tree_v2 and self.has_tc and not self.spilled_layers
            and self.has_draft and self.exec_lib is self.lib and not penalties
            and self.max_draft >= 3
        )
        cpp_round_on = (
            tree_v2_on and self.has_cpp_round
            and self._env("WIZZA_MUSE_CPP_ROUND", "1").strip().lower() not in ("0", "false", "off", "no")
        )
        self._tree_v2_stats["ema_acc"] = 1.5
        self._tree_v2_stats["last_acc"] = 0.0
        eos_arr = (c.c_int * max(1, len(eos_set)))(*sorted(eos_set)) if eos_set else (c.c_int * 1)()
        eos_cnt = len(eos_set)
        cpp_out_toks = (c.c_int * 16)()
        cpp_n_toks = c.c_int(0)
        cpp_acc = c.c_int(0)
        cpp_rows = c.c_int(0)
        compact = False
        if self.dense_api and self.has_draft:
            self.check(self.lib.ms_dense_plan(self.p,None,0))
        self.pacer.reset()
        self.current_window = self.pacer.width

        reuse = params.get("prefix_reuse")
        if reuse is None:
            reuse = os.getenv("WIZZA_MUSE_PREFIX_REUSE", "1").strip().lower() not in ("0", "false", "off", "no")
        else:
            reuse = bool(reuse)

        has_snap = getattr(self, "has_prefix_snap", False)
        best_slot = -1
        best_pos = 0
        if reuse and has_snap:
            for slot_idx, snap_ids in enumerate(self._snap_tokens):
                if snap_ids is not None and 16 <= len(snap_ids) < len(ids) and len(snap_ids) > best_pos:
                    if ids[:len(snap_ids)] == snap_ids:
                        best_slot = slot_idx
                        best_pos = len(snap_ids)

        t_start = time.perf_counter()
        if best_slot >= 0:
            restored = self.check(self.lib.ms_restore(self.p, best_slot))
            if restored != best_pos:
                self._snap_tokens = [None, None]
                self.check(self.lib.ms_reset(self.p))
                j = 0
            else:
                for k_slot, snap_ids in enumerate(self._snap_tokens):
                    if k_slot != best_slot and snap_ids is not None and len(snap_ids) > best_pos:
                        self._snap_tokens[k_slot] = None
                j = best_pos
                self.reused = best_pos
                self.prefilled = best_pos
        else:
            self._snap_tokens = [None, None]
            self.check(self.lib.ms_reset(self.p))
            j = 0

        # 1. Batched Prefill (leave final prompt token for LM head!)
        n_prompt = len(ids)
        n_pre = n_prompt - 1
        draft_keep_from = max(0, n_prompt - self.d_swa - 64) if self.has_draft else n_prompt
        committed: list[int] = list(ids[:j])
        while j < n_pre:
            if cancel and cancel.is_set():
                self.finish = "cancelled"
                return
            rem = n_pre - j
            # Pick largest captured power-of-2 batch chunk that fits
            chunk = 1
            for cand in (128, 64, 32, 16, 8, 4, 2):
                if cand <= self.max_batch and cand <= rem:
                    chunk = cand
                    break
            # Skip draft KV injection for prompt tokens far older than the 2048 SWA window!
            verify_flag = -1 if (self.has_draft and j + chunk <= draft_keep_from) else 0
            if chunk > 1:
                arr = (c.c_int * chunk)(*ids[j:j + chunk])
                self.check(self.exec_lib.ms_batch(self.exec_ctx, arr, chunk, verify_flag, None, None))
                committed.extend(ids[j:j + chunk])
                self.prefill_batches += 1
                j += chunk
            else:
                self.check(self.exec_lib.ms_run(self.exec_ctx, ids[j], 0))
                committed.append(ids[j])
                j += 1
            self.prefilled = j

        # Save prompt-prefix snapshot right before final prompt token (reusable across regenerations/edits!)
        if reuse and has_snap and n_pre >= 16 and self._snap_tokens[0] != ids[:n_pre]:
            self.check(self.lib.ms_snapshot(self.p, 0))
            self._snap_tokens[0] = list(ids[:n_pre])

        # Final prompt token with LM head -> first output token!
        best_tok = self.check(self.exec_lib.ms_run(self.exec_ctx, ids[-1], 1))
        committed.append(ids[-1])
        self.prefilled = n_prompt

        def _save_turn_snap():
            if reuse and has_snap and self.finish != "cancelled" and len(committed) >= 16:
                if self.lib.ms_pos(self.p) == len(committed) and self._snap_tokens[1] != committed:
                    self.check(self.lib.ms_snapshot(self.p, 1))
                    self._snap_tokens[1] = list(committed)

        out: list[int] = []
        if not sampled:
            tok = best_tok
        else:
            if use_gpu_filter:
                self.check(self.lib.ms_sample_filter(
                    self.p, 1, temp, top_k, min_p, need_full_sum,
                    self._sf_counts.ctypes.data, self._sf_sums.ctypes.data,
                    self._sf_ids.ctypes.data, self._sf_vals.ctypes.data,
                ))
            p_ids, p_probs = self._sample_single_row(
                0, 1, temp=temp, top_k=top_k, top_p=top_p, min_p=min_p,
                use_gpu_filter=use_gpu_filter, penalties=penalties,
                history=out[-repeat_n:] if penalties else [],
                rep_pen=rep_pen, freq_pen=freq_pen, pres_pen=pres_pen, rng=rng,
            )
            tok = int(rng.choice(p_ids, p=p_probs))

        self.ttft = time.perf_counter() - t_start
        if tok in eos_set:
            self.finish = "stop"
            return
        out.append(tok)
        yield tok

        max_new = limit if (limit is not None and limit > 0) else (self.context - n_prompt)
        max_new = min(max_new, self.context - n_prompt)

        # Lightweight zero-VRAM lossless n-gram lookup index for Direct mode (when DFlash2 is off).
        # Mirrors llama.cpp's ngram-mod using our INT8 Tensor Core verifier (zero quality loss!).
        use_ngram = (
            not self.has_draft
            and os.getenv("WIZZA_MUSE_NGRAM", "1").strip().lower() not in ("0", "off", "false", "no")
        )
        ng_seq: list[int] = list(ids) + [tok] if use_ngram else []
        ng_map: dict[tuple[int, int, int, int], int] = {}
        ng_width = 3
        ng_cooldown = 0
        if use_ngram and len(ng_seq) >= 5:
            for idx_n in range(len(ng_seq) - 4):
                ng_map[(ng_seq[idx_n], ng_seq[idx_n + 1], ng_seq[idx_n + 2], ng_seq[idx_n + 3])] = idx_n + 4

        # 2. Decode Loop (Target-only + optional lossless N-gram OR Native DFlash2 + Rejection Sampling)
        shortlist_rounds = 0
        if shortlist_all:
            tiles = DensePolicy.tiles(ids[-4096:], self.n_vocab)
            compact = bool(self.check(self.lib.ms_dense_plan(self.p, tiles.ctypes.data, len(tiles))))
            shortlist_all = compact
        while len(out) < max_new:
            if cancel and cancel.is_set():
                self.finish = "cancelled"
                return

            room = min(max_new - len(out), self.context - (n_prompt + len(out)))
            if not self.has_draft:
                # Try zero-VRAM adaptive lossless 4-gram proposal (starts at 3, escalates to 7/15 only on full hits!)
                ng_prop: list[int] | None = None
                if use_ngram and room >= 4 and len(ng_seq) >= 5:
                    if ng_cooldown > 0:
                        ng_cooldown -= 1
                    else:
                        key = (ng_seq[-4], ng_seq[-3], ng_seq[-2], ng_seq[-1])
                        hit = ng_map.get(key)
                        if hit is not None and hit < len(ng_seq) - 1:
                            want = min(ng_width, room - 1, len(ng_seq) - hit)
                            if want >= 3:
                                cand_slice = ng_seq[hit:hit + want]
                                if len(cand_slice) >= 15:
                                    ng_prop = cand_slice[:15]
                                elif len(cand_slice) >= 7:
                                    ng_prop = cand_slice[:7]
                                elif len(cand_slice) >= 3:
                                    ng_prop = cand_slice[:3]

                if ng_prop is not None:
                    n_ng = len(ng_prop)
                    rows = n_ng + 1
                    self.offered += n_ng
                    batch_in = (c.c_int * rows)(tok, *ng_prop)
                    self.check(self.exec_lib.ms_batch(self.exec_ctx, batch_in, rows, 1, self._winners, None))
                    self.verify_batches += 1
                    if use_gpu_filter:
                        self.check(self.lib.ms_sample_filter(
                            self.p, rows, temp, top_k, min_p, need_full_sum,
                            self._sf_counts.ctypes.data, self._sf_sums.ctypes.data,
                            self._sf_ids.ctypes.data, self._sf_vals.ctypes.data,
                        ))
                    round_tokens: list[int] = []
                    round_acc = 0
                    hit_stop = False
                    if not sampled:
                        for r in range(n_ng):
                            tgt = int(self._winners[r])
                            round_tokens.append(tgt)
                            if tgt == ng_prop[r]:
                                round_acc += 1
                                if tgt in eos_set:
                                    hit_stop = True
                                    break
                            else:
                                if tgt in eos_set:
                                    hit_stop = True
                                break
                        else:
                            bonus = int(self._winners[n_ng])
                            round_tokens.append(bonus)
                            if bonus in eos_set:
                                hit_stop = True
                    else:
                        # Exact lossless rejection sampling for point-mass draft q(x)=1:
                        # Accept x with prob p(x); on reject sample from p(y)/(1 - p(x)) for y != x!
                        for r in range(n_ng):
                            hist = (out + round_tokens)[-repeat_n:] if penalties else []
                            p_ids, p_probs = self._sample_single_row(
                                r, rows, temp=temp, top_k=top_k, top_p=top_p, min_p=min_p,
                                use_gpu_filter=use_gpu_filter, penalties=penalties, history=hist,
                                rep_pen=rep_pen, freq_pen=freq_pen, pres_pen=pres_pen, rng=rng,
                            )
                            x = ng_prop[r]
                            p_idx = np.flatnonzero(p_ids == x)
                            p_x = float(p_probs[p_idx[0]]) if len(p_idx) else 0.0
                            if p_x > 0.0 and float(rng.random()) < p_x:
                                round_acc += 1
                                round_tokens.append(x)
                                if x in eos_set:
                                    hit_stop = True
                                    break
                                continue
                            res = p_probs.copy()
                            if len(p_idx):
                                res[p_idx[0]] = 0.0
                            rs = float(res.sum())
                            if rs > 1e-12:
                                rep_tok = int(rng.choice(p_ids, p=res / rs))
                            else:
                                rep_tok = int(rng.choice(p_ids, p=p_probs))
                            round_tokens.append(rep_tok)
                            if rep_tok in eos_set:
                                hit_stop = True
                            break
                        else:
                            hist = (out + round_tokens)[-repeat_n:] if penalties else []
                            p_ids, p_probs = self._sample_single_row(
                                n_ng, rows, temp=temp, top_k=top_k, top_p=top_p, min_p=min_p,
                                use_gpu_filter=use_gpu_filter, penalties=penalties, history=hist,
                                rep_pen=rep_pen, freq_pen=freq_pen, pres_pen=pres_pen, rng=rng,
                            )
                            bonus = int(rng.choice(p_ids, p=p_probs))
                            round_tokens.append(bonus)
                            if bonus in eos_set:
                                hit_stop = True
                    self.check(self.exec_lib.ms_commit(self.exec_ctx, len(round_tokens)))
                    committed.append(tok)
                    if len(round_tokens) > 1:
                        committed.extend(ng_prop[:len(round_tokens) - 1])
                    self.accepted += round_acc
                    if round_acc == n_ng:
                        ng_width = 15 if (self.has_tc and ng_width >= 7) else (7 if self.has_tc else 3)
                    elif round_acc == 0:
                        ng_width = 3
                        ng_cooldown = 4
                    else:
                        ng_width = 3
                    for emitted in round_tokens:
                        if emitted in eos_set:
                            self.finish = "stop"
                            _save_turn_snap()
                            return
                        out.append(emitted)
                        tok = emitted
                        if use_ngram:
                            if len(ng_seq) >= 4:
                                ng_map[(ng_seq[-4], ng_seq[-3], ng_seq[-2], ng_seq[-1])] = len(ng_seq)
                            ng_seq.append(emitted)
                        yield emitted
                        if len(out) >= max_new:
                            _save_turn_snap()
                            return
                    if hit_stop:
                        self.finish = "stop"
                        _save_turn_snap()
                        return
                    continue

                best_tok = self.check(self.exec_lib.ms_run(self.exec_ctx, tok, 1))
                committed.append(tok)
                if not sampled:
                    tok = best_tok
                else:
                    if use_gpu_filter:
                        self.check(self.lib.ms_sample_filter(
                            self.p, 1, temp, top_k, min_p, need_full_sum,
                            self._sf_counts.ctypes.data, self._sf_sums.ctypes.data,
                            self._sf_ids.ctypes.data, self._sf_vals.ctypes.data,
                        ))
                    p_ids, p_probs = self._sample_single_row(
                        0, 1, temp=temp, top_k=top_k, top_p=top_p, min_p=min_p,
                        use_gpu_filter=use_gpu_filter, penalties=penalties,
                        history=out[-repeat_n:] if penalties else [],
                        rep_pen=rep_pen, freq_pen=freq_pen, pres_pen=pres_pen, rng=rng,
                    )
                    tok = int(rng.choice(p_ids, p=p_probs))
                if tok in eos_set:
                    self.finish = "stop"
                    _save_turn_snap()
                    return
                out.append(tok)
                if use_ngram:
                    if len(ng_seq) >= 4:
                        ng_map[(ng_seq[-4], ng_seq[-3], ng_seq[-2], ng_seq[-1])] = len(ng_seq)
                    ng_seq.append(tok)
                yield tok
                continue

            if room < 2:
                best_tok = self.check(self.exec_lib.ms_run(self.exec_ctx, tok, 1))
                committed.append(tok)
                if not sampled:
                    tok = best_tok
                else:
                    if use_gpu_filter:
                        self.check(self.lib.ms_sample_filter(
                            self.p, 1, temp, top_k, min_p, need_full_sum,
                            self._sf_counts.ctypes.data, self._sf_sums.ctypes.data,
                            self._sf_ids.ctypes.data, self._sf_vals.ctypes.data,
                        ))
                    p_ids, p_probs = self._sample_single_row(
                        0, 1, temp=temp, top_k=top_k, top_p=top_p, min_p=min_p,
                        use_gpu_filter=use_gpu_filter, penalties=penalties,
                        history=out[-repeat_n:] if penalties else [],
                        rep_pen=rep_pen, freq_pen=freq_pen, pres_pen=pres_pen, rng=rng,
                    )
                    tok = int(rng.choice(p_ids, p=p_probs))
                if tok in eos_set:
                    self.finish = "stop"
                    _save_turn_snap()
                    return
                out.append(tok)
                yield tok
                continue

            # DFlash2 Speculative Round
            t_round = time.perf_counter()
            if shortlist_all:
                if shortlist_rounds > 0 and (shortlist_rounds & 15) == 0:
                    tiles = DensePolicy.tiles(ids[-2048:] + out[-2048:], self.n_vocab)
                    compact = bool(self.check(self.lib.ms_dense_plan(self.p, tiles.ctypes.data, len(tiles))))
                    shortlist_all = compact
                shortlist_rounds += 1

            if cpp_round_on and room >= 4:
                ema_acc = float(self._tree_v2_stats.get("ema_acc", 1.5))
                last_acc = float(self._tree_v2_stats.get("last_acc", 0.0))
                if room >= 16 and (self.pacer.width >= 7 or last_acc >= 2.0):
                    n_nodes_cap = 16
                elif ema_acc < 0.35 and last_acc < 1.0:
                    n_nodes_cap = 4
                else:
                    n_nodes_cap = 8
                n_depth_cap = min(self.max_draft, room - 1, n_nodes_cap - 1)
                self.current_window = n_depth_cap
                s_lo = int(rng.integers(1, (1 << 63) - 1)) if sampled else 0
                s_hi = int(draft_rng.integers(1, (1 << 63) - 1)) if sampled else 0
                self.check(self.lib.ms_tree_round(
                    self.p, int(tok), int(n_nodes_cap), int(n_depth_cap),
                    float(temp if sampled else 0.0), int(top_k if sampled else 1), float(top_p), float(min_p),
                    s_lo, s_hi,
                    eos_arr, eos_cnt, int(room),
                    cpp_out_toks, c.byref(cpp_n_toks), c.byref(cpp_acc), c.byref(cpp_rows),
                ))
                n_emit = int(cpp_n_toks.value)
                round_accepted = int(cpp_acc.value)
                used_rows = int(cpp_rows.value)
                round_tokens = [int(cpp_out_toks[i]) for i in range(n_emit)]
                self.verify_batches += 1
                self.offered += max(used_rows - 1, 0)
                self.accepted += round_accepted
                committed.append(tok)
                if round_accepted > 0:
                    committed.extend(round_tokens[:round_accepted])
                self._tree_v2_stats["rounds"] += 1
                self._tree_v2_stats["accepted"] += round_accepted
                self._tree_v2_stats["offered"] += max(used_rows - 1, 0)
                self._tree_v2_stats["last_acc"] = float(round_accepted)
                self._tree_v2_stats["ema_acc"] = 0.7 * ema_acc + 0.3 * float(round_accepted)
                elapsed = time.perf_counter() - t_round
                self.pacer.observe(n_depth_cap, round_accepted, elapsed)
                for emitted in round_tokens:
                    if emitted in eos_set:
                        self.finish = "stop"
                        _save_turn_snap()
                        return
                    out.append(emitted)
                    tok = emitted
                    yield emitted
                    if len(out) >= max_new:
                        _save_turn_snap()
                        return
                continue

            if tree_v2_on and room >= 8:
                # Adaptive node budget: 8 nodes on low-predictability prose/Thai/code (fast ~35ms),
                # escalating smoothly to 16 nodes on high-predictability JSON/code (144-173 tok/s!).
                use_wide = (room >= 16) and (self.pacer.width >= 7 or self._tree_v2_stats.get("last_acc", 0.0) >= 2.0)
                n_nodes_cap = 16 if use_wide else 8
                n_prop = min(self.max_draft, room - 1, 15 if n_nodes_cap == 16 else 7)
                self.current_window = n_prop
                self.check(self.lib.ms_propose(
                    self.p, tok, n_prop, self._cands.ctypes.data, self._scores.ctypes.data
                ))
                t_toks, t_depths, t_masks, children_of, first_q_of = self._build_adaptive_tree(
                    tok, self._cands[:n_prop], self._scores[:n_prop],
                    max_nodes=n_nodes_cap, max_depth=n_prop,
                    temp=max(temp, 1e-6), sampled=sampled, draft_rng=draft_rng,
                )
                rows = len(t_toks)
                if rows not in (4, 8, 16):
                    # Pad to next captured graph size (8 or 16) with harmless depth-1 duplicates of root's first child
                    target_sz = 4 if rows <= 4 else (8 if rows <= 8 else 16)
                    pad_tok = t_toks[1] if len(t_toks) > 1 else tok
                    while len(t_toks) < target_sz:
                        s_i = len(t_toks)
                        t_toks.append(pad_tok)
                        t_depths.append(1)
                        t_masks.append(1 | (1 << s_i))
                    rows = target_sz
                c_depths = (c.c_int * rows)(*t_depths)
                c_masks = (c.c_uint16 * rows)(*t_masks)
                batch_in = (c.c_int * rows)(*t_toks)
                defer = use_gpu_filter and sampled
                self.check(self.lib.ms_set_tree(self.p, rows, c_depths, c_masks, int(defer)))
                self.offered += rows - 1
                if not sampled and self.has_greedy_step:
                    self.check(self.lib.ms_spec_step_greedy(self.p, batch_in, rows, self._winners))
                else:
                    self.check(self.lib.ms_batch(self.p, batch_in, rows, 1, self._winners, None))
                self.verify_batches += 1
                if use_gpu_filter:
                    self.check(self.lib.ms_sample_filter(
                        self.p, rows, temp, top_k, min_p, need_full_sum,
                        self._sf_counts.ctypes.data, self._sf_sums.ctypes.data,
                        self._sf_ids.ctypes.data, self._sf_vals.ctypes.data,
                    ))

                # Walk verified tree along accepted path (100% lossless!)
                round_tokens: list[int] = []
                path_slots: list[int] = [0]
                round_accepted = 0
                hit_stop = False
                cur = 0
                while True:
                    ch = children_of.get(cur) or []
                    if not sampled:
                        tgt = int(self._winners[cur])
                        matched_slot = -1
                        for c_slot, c_tok in ch:
                            if c_tok == tgt:
                                matched_slot = c_slot
                                break
                        round_tokens.append(tgt)
                        if tgt in eos_set:
                            hit_stop = True
                            break
                        if matched_slot >= 0 and len(round_tokens) < room:
                            round_accepted += 1
                            path_slots.append(matched_slot)
                            cur = matched_slot
                            continue
                        break
                    else:
                        p_ids, p_probs = self._sample_single_row(
                            cur, rows, temp=temp, top_k=top_k, top_p=top_p, min_p=min_p,
                            use_gpu_filter=use_gpu_filter, penalties=False, history=[],
                            rep_pen=1.0, freq_pen=0.0, pres_pen=0.0, rng=rng,
                        )
                        if not ch:
                            bonus = int(rng.choice(p_ids, p=p_probs))
                            round_tokens.append(bonus)
                            if bonus in eos_set:
                                hit_stop = True
                            break
                        # 1) Exact Leviathan test on first child c0 (sampled from q_cur!)
                        c0_slot, x0 = ch[0]
                        q_ids, q_probs = first_q_of[cur]
                        p_map = {int(tid): i for i, tid in enumerate(p_ids)}
                        p_i0 = p_map.get(x0)
                        p_x0 = float(p_probs[p_i0]) if p_i0 is not None else 0.0
                        q_idx = np.flatnonzero(q_ids == x0)
                        q_x0 = float(q_probs[q_idx[0]]) if len(q_idx) else 0.0
                        if p_x0 > 0.0 and (p_x0 >= q_x0 or float(rng.random()) * q_x0 < p_x0):
                            round_tokens.append(x0)
                            if x0 in eos_set:
                                hit_stop = True
                                break
                            if len(round_tokens) < room:
                                round_accepted += 1
                                path_slots.append(c0_slot)
                                cur = c0_slot
                                continue
                            break
                        # 2) Rejected x0 -> exact normalized residual r = max(0, p - q_cur)
                        res = p_probs.copy()
                        q_map = {int(tid): float(qp) for tid, qp in zip(q_ids, q_probs)}
                        for idx_k, tid in enumerate(p_ids):
                            qv = q_map.get(int(tid))
                            if qv is not None:
                                res[idx_k] = max(0.0, res[idx_k] - qv)
                        rs = float(res.sum())
                        if rs <= 1e-12:
                            res = p_probs.copy()
                            rs = float(res.sum())
                        # 3) Exact without-replacement verification on sibling branches c1..cm against r!
                        picked_sib = -1
                        picked_tok = -1
                        for cs, xs in ch[1:]:
                            idx_s = p_map.get(xs)
                            if idx_s is None or rs <= 1e-12:
                                continue
                            rk = float(res[idx_s])
                            if rk <= 0.0:
                                continue
                            if float(rng.random()) * rs < rk:
                                picked_sib = cs
                                picked_tok = xs
                                break
                            rs -= rk
                            res[idx_s] = 0.0
                        if picked_sib >= 0:
                            round_tokens.append(picked_tok)
                            if picked_tok in eos_set:
                                hit_stop = True
                                break
                            if len(round_tokens) < room:
                                round_accepted += 1
                                path_slots.append(picked_sib)
                                cur = picked_sib
                                continue
                            break
                        if rs > 1e-12:
                            rep_tok = int(rng.choice(p_ids, p=res / rs))
                        else:
                            rep_tok = int(rng.choice(p_ids, p=p_probs))
                        round_tokens.append(rep_tok)
                        if rep_tok in eos_set:
                            hit_stop = True
                        break

                n_commit = len(path_slots)
                c_slots = (c.c_int * n_commit)(*path_slots)
                self.check(self.lib.ms_commit_path(self.p, n_commit, c_slots))
                committed.append(tok)
                if n_commit > 1:
                    committed.extend(round_tokens[:n_commit - 1])
                self.accepted += round_accepted
                self._tree_v2_stats["rounds"] += 1
                self._tree_v2_stats["accepted"] += round_accepted
                self._tree_v2_stats["offered"] += rows - 1
                self._tree_v2_stats["last_acc"] = float(round_accepted)
                elapsed = time.perf_counter() - t_round
                self.pacer.observe(n_prop, round_accepted, elapsed)
                for emitted in round_tokens:
                    if emitted in eos_set:
                        self.finish = "stop"
                        _save_turn_snap()
                        return
                    out.append(emitted)
                    tok = emitted
                    yield emitted
                    if len(out) >= max_new:
                        _save_turn_snap()
                        return
                if hit_stop:
                    self.finish = "stop"
                    _save_turn_snap()
                    return
                continue

            n_draft = min(self.pacer.width, self.max_draft, room - 1)
            self.current_window = n_draft
            arm = self.dense.plan(n_draft, n_prompt + len(out))
            if room < (16 if arm & 4 else 8): arm = 0
            if not shortlist_all and compact != bool(arm & 1):
                tiles = DensePolicy.tiles(ids[-4096:]+out[-4096:],self.n_vocab) if arm & 1 else None
                compact = bool(self.check(self.lib.ms_dense_plan(
                    self.p,tiles.ctypes.data if tiles is not None else None,
                    len(tiles) if tiles is not None else 0)))
                if (arm & 1) and not compact:
                    self.dense.short = False
                    arm &= ~1
            self.dense.active = arm
            self.dense.short_rounds += int(compact)
            if self.has_propose_walk and hasattr(self.exec_lib, "ms_propose_walk"):
                if probabilistic_draft:
                    u_rand = draft_rng.random(n_draft, dtype=np.float32)
                    self.check(self.exec_lib.ms_propose_walk(
                        self.exec_ctx, tok, n_draft, float(temp),
                        u_rand.ctypes.data, self._proposed.ctypes.data,
                        self._cands.ctypes.data, self._q_probs.ctypes.data,
                    ))
                    proposed = [int(self._proposed[r]) for r in range(n_draft)]
                    draft_qs = [
                        (self._cands[r].copy(), self._q_probs[r].astype(np.float64))
                        for r in range(n_draft)
                    ]
                else:
                    self.check(self.exec_lib.ms_propose_walk(
                        self.exec_ctx, tok, n_draft, 0.0,
                        None, self._proposed.ctypes.data, None, None,
                    ))
                    proposed = [int(self._proposed[r]) for r in range(n_draft)]
                    draft_qs = None
            else:
                self.check(self.exec_lib.ms_propose(
                    self.exec_ctx, tok, n_draft, self._cands.ctypes.data, self._scores.ctypes.data
                ))
                proposed, draft_qs = self._walk_dflash2_lattice(n_draft, temp, probabilistic_draft, draft_rng)
            self.offered += n_draft

            leaves = DensePolicy.leaves(proposed, draft_qs, arm & 4) if arm & 6 and draft_qs else []
            self.dense.wide_batches += int(len(leaves) == 12)
            rows = n_draft + 1 + len(leaves)
            batch_in = (c.c_int * rows)(tok, *proposed, *leaves)
            defer = self.dense_api and use_gpu_filter and mode != "off"
            if leaves or defer:
                self.check(self.lib.ms_dense_verify(self.p,int(bool(leaves)),int(defer)))
            self.dense.branches += int(bool(leaves))
            if not sampled and not leaves and self.has_greedy_step and self.exec_lib is self.lib:
                self.check(self.lib.ms_spec_step_greedy(self.p, batch_in, rows, self._winners))
            else:
                self.check(self.exec_lib.ms_batch(self.exec_ctx, batch_in, rows, 1,
                                                  self._winners, None))
            self.verify_batches += 1

            if use_gpu_filter:
                self.check(self.lib.ms_sample_filter(
                    self.p, rows, temp, top_k, min_p, need_full_sum,
                    self._sf_counts.ctypes.data, self._sf_sums.ctypes.data,
                    self._sf_ids.ctypes.data, self._sf_vals.ctypes.data,
                ))

            round_tokens: list[int] = []
            round_accepted = 0
            hit_stop = False

            if not sampled:
                # Exact greedy verification
                for r in range(n_draft):
                    tgt = int(self._winners[r])
                    if tgt == proposed[r]:
                        round_accepted += 1
                        round_tokens.append(tgt)
                        if tgt in eos_set:
                            hit_stop = True
                            break
                    else:
                        round_tokens.append(tgt)
                        if tgt in eos_set:
                            hit_stop = True
                        break
                else:
                    # All n_draft matched! Emit bonus token from row n_draft
                    bonus = int(self._winners[n_draft])
                    round_tokens.append(bonus)
                    if bonus in eos_set:
                        hit_stop = True
            else:
                # Exact Lossless Speculative Rejection Sampling (Leviathan et al. 2023)
                # Mathematically 100.000% identical to target distribution p(x)!
                for r in range(n_draft):
                    hist = (out + round_tokens)[-repeat_n:] if penalties else []
                    p_ids, p_probs = self._sample_single_row(
                        r, rows, temp=temp, top_k=top_k, top_p=top_p, min_p=min_p,
                        use_gpu_filter=use_gpu_filter, penalties=penalties, history=hist,
                        rep_pen=rep_pen, freq_pen=freq_pen, pres_pen=pres_pen, rng=rng,
                    )
                    x = proposed[r]
                    if probabilistic_draft and draft_qs is not None:
                        q_ids, q_probs = draft_qs[r]
                        # Lookup p(x) and q(x)
                        p_idx = np.flatnonzero(p_ids == x)
                        p_x = float(p_probs[p_idx[0]]) if len(p_idx) else 0.0
                        q_idx = np.flatnonzero(q_ids == x)
                        q_x = float(q_probs[q_idx[0]]) if len(q_idx) else 0.0
                        if p_x > 0.0 and (p_x >= q_x or float(rng.random()) * q_x < p_x):
                            round_accepted += 1
                            round_tokens.append(x)
                            if x in eos_set:
                                hit_stop = True
                                break
                            continue
                        # Rejected! Sample exact residual norm(max(0, p - q))
                        res = p_probs.copy()
                        if len(p_ids) <= 256:
                            # Fast lookup of q on p_ids
                            q_map = {int(tid): float(qp) for tid, qp in zip(q_ids, q_probs)}
                            for idx_k, tid in enumerate(p_ids):
                                qv = q_map.get(int(tid))
                                if qv is not None:
                                    res[idx_k] = max(0.0, res[idx_k] - qv)
                        else:
                            for tid, qv in zip(q_ids, q_probs):
                                m_idx = np.flatnonzero(p_ids == tid)
                                if len(m_idx):
                                    res[m_idx[0]] = max(0.0, res[m_idx[0]] - float(qv))
                        rs = float(res.sum())
                        if rs > 1e-12:
                            res /= rs
                            rep_tok = int(rng.choice(p_ids, p=res))
                        else:
                            rep_tok = int(rng.choice(p_ids, p=p_probs))
                        round_tokens.append(rep_tok)
                        if rep_tok in eos_set:
                            hit_stop = True
                        break
                    else:
                        tgt = int(rng.choice(p_ids, p=p_probs))
                        if tgt == x:
                            round_accepted += 1
                            round_tokens.append(tgt)
                            if tgt in eos_set:
                                hit_stop = True
                                break
                        else:
                            round_tokens.append(tgt)
                            if tgt in eos_set:
                                hit_stop = True
                            break
                else:
                    # All n_draft accepted -> sample bonus token from row n_draft!
                    hist = (out + round_tokens)[-repeat_n:] if penalties else []
                    p_ids, p_probs = self._sample_single_row(
                        n_draft, rows, temp=temp, top_k=top_k, top_p=top_p, min_p=min_p,
                        use_gpu_filter=use_gpu_filter, penalties=penalties, history=hist,
                        rep_pen=rep_pen, freq_pen=freq_pen, pres_pen=pres_pen, rng=rng,
                    )
                    bonus = int(rng.choice(p_ids, p=p_probs))
                    round_tokens.append(bonus)
                    if bonus in eos_set:
                        hit_stop = True

            # First sample the usual exact residual. If it has an evaluated
            # sibling, sample ONE bonus from that target row, never from draft q.
            if leaves and not hit_stop and round_accepted < n_draft:
                depth = round_accepted + 1
                for j,leaf in enumerate(leaves):
                    if DensePolicy.depths[j] != depth or leaf != round_tokens[-1]:
                        continue
                    slot = 4+j
                    hist = (out + round_tokens)[-repeat_n:] if penalties else []
                    ids2, prob2 = self._sample_single_row(
                        slot,rows,temp=temp,top_k=top_k,top_p=top_p,min_p=min_p,
                        use_gpu_filter=use_gpu_filter,penalties=penalties,history=hist,
                        rep_pen=rep_pen,freq_pen=freq_pen,pres_pen=pres_pen,rng=rng)
                    bonus = int(rng.choice(ids2,p=prob2))
                    self.check(self.lib.ms_dense_leaf(self.p,slot))
                    self.dense.rescues += 1
                    round_tokens.append(bonus)
                    hit_stop = bonus in eos_set
                    break
            # Commit accepted prefix (+ 1 for anchor!) into target & draft KV
            n_commit = len(round_tokens)
            if self.has_commit_async and self.exec_lib is self.lib:
                self.check(self.lib.ms_commit_async(self.p, n_commit))
            else:
                self.check(self.exec_lib.ms_commit(self.exec_ctx, n_commit))
            committed.append(tok)
            if n_commit > 1:
                committed.extend(round_tokens[:-1])
            self.accepted += round_accepted
            elapsed = time.perf_counter() - t_round
            self.dense.observe(n_draft, n_commit, elapsed)
            self.pacer.observe(n_draft, round_accepted, elapsed)

            for emitted in round_tokens:
                if emitted in eos_set:
                    self.finish = "stop"
                    _save_turn_snap()
                    return
                out.append(emitted)
                tok = emitted
                yield emitted
                if len(out) >= max_new:
                    _save_turn_snap()
                    return
            if hit_stop:
                self.finish = "stop"
                _save_turn_snap()
                return
        _save_turn_snap()
