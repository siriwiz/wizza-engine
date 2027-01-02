"""Wizza Native Qwen4 (40L) & Flash Next (48L) CUDA Decoder.
Select the matching HyperCore library or the direct CUDA plugin. Both read GGUF quant formats.
Supports all 30 GGUF formats, RTX 20/30/40/50 (Windows & Linux), exact Qwen4 BPE
tokenization directly from GGUF, 2-slot exact Prefix Snapshot Reuse, optional DFlash2
speculative decoding with exact recurrent-state rollback, and Official Qwen4 sampling
(temperature, top_p, top_k, min_p, repeat_penalty, presence_penalty).
"""
from __future__ import annotations

import ctypes as c
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
import time
from typing import Any
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
NATIVE_REL = Path("bin/qwen4-native-v2") / ("qwen4.dll" if os.name == "nt" else "qwen4.so")

def _shared_assets(is_flash: bool) -> Path:
    """Use the same external library as model discovery and the web launcher."""
    server_dir = str(ROOT / "server")
    if server_dir not in sys.path:
        sys.path.insert(0, server_dir)
    from wizza_library import library
    family = "qwen38-flashnext" if is_flash else "qwen4-35b-a3b"
    return library(ROOT) / "_shared" / family


_GGUF_SCALAR = {
    0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2),
    4: ("<I", 4), 5: ("<i", 4), 6: ("<f", 4), 7: ("<?", 1),
    10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8),
}
_SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)


class WizzaTelemetryStruct(c.Structure):
    """Exact binary layout matching `wizza_telemetry_t` in `native-v2/runtime/include/wizza/runtime_abi.h` (112 bytes)."""
    _fields_ = [
        ("struct_size", c.c_uint32),
        ("abi_version", c.c_uint32),
        ("context_requested", c.c_uint32),
        ("context_allocated", c.c_uint32),
        ("context_used", c.c_uint32),
        ("prefix_reused_tokens", c.c_uint32),
        ("verify_rows_active", c.c_uint32),
        ("draft_window_active", c.c_uint32),
        ("draft_accepted", c.c_uint64),
        ("draft_offered", c.c_uint64),
        ("expert_local_hits", c.c_uint64),
        ("expert_peer_hits", c.c_uint64),
        ("expert_misses", c.c_uint64),
        ("expert_cpu_offloads", c.c_uint64),
        ("peer_bytes_transferred", c.c_uint64),
        ("staged_host_bytes", c.c_uint64),
        ("ttft_ms", c.c_double),
        ("decode_tok_s", c.c_double),
    ]


def load_pack_tokenizer_data(pack_dir: str | Path):
    """Load exact tokenizer arrays directly from AutoPack `pack/tokenizer/` (fast, zero GGUF scan)."""
    tdir = Path(pack_dir) / "tokenizer"
    v_p = tdir / "vocab.json"
    m_p = tdir / "merges.txt"
    if not (v_p.is_file() and m_p.is_file()):
        return None
    vocab_map = json.loads(v_p.read_text(encoding="utf-8"))
    if isinstance(vocab_map, list):
        toks = vocab_map
    else:
        n = max(vocab_map.values()) + 1 if vocab_map else 0
        toks = [""] * n
        for k, idx in vocab_map.items():
            toks[int(idx)] = k
    merges = [ln for ln in m_p.read_text(encoding="utf-8").splitlines() if ln and not ln.startswith("#version")]
    tt_p = tdir / "token_type.json"
    types = np.array(json.loads(tt_p.read_text(encoding="utf-8")), dtype=np.int32) if tt_p.is_file() else None
    meta: dict[str, Any] = {}
    tj_p = tdir / "tokenizer.json"
    if tj_p.is_file():
        tj = json.loads(tj_p.read_text(encoding="utf-8"))
        sp = tj.get("special_ids") or {}
        if isinstance(sp, dict):
            meta.update(sp)
    return meta, toks, merges, types


def scan_gguf_vocab(path: str | Path):
    """Read GGUF KV metadata + tokenizer arrays directly from shard 0 (zero llama.cpp)."""
    path = Path(path).resolve()
    m = _SHARD_RE.search(path.name)
    if m and int(m.group(1)) != 1:
        cnt = int(m.group(2))
        stem = path.name[:m.start()]
        path = path.with_name(f"{stem}-00001-of-{cnt:05d}.gguf")

    meta: dict[str, Any] = {}
    vocab_tokens: list[str] | None = None
    vocab_merges: list[str] | None = None
    vocab_types: np.ndarray | None = None

    with path.open("rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"Not a GGUF file: {path}")
        _ver, _n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

        def read_str() -> str:
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", "replace")

        def read_val(vt: int, key: str = ""):
            if vt == 8:
                return read_str()
            if vt == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                if key == "tokenizer.ggml.tokens":
                    return [read_str() for _ in range(cnt)]
                if key == "tokenizer.ggml.merges":
                    return [read_str() for _ in range(cnt)]
                if key == "tokenizer.ggml.token_type":
                    return np.frombuffer(f.read(4 * cnt), dtype="<i4").copy()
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

        for _ in range(n_kv):
            k = read_str()
            vt = struct.unpack("<I", f.read(4))[0]
            v = read_val(vt, k)
            if k == "tokenizer.ggml.tokens":
                vocab_tokens = v
            elif k == "tokenizer.ggml.merges":
                vocab_merges = v
            elif k == "tokenizer.ggml.token_type":
                vocab_types = v
            elif v is not None:
                meta[k] = v

    if vocab_tokens is None or vocab_merges is None:
        raise ValueError(f"Missing tokenizer metadata in GGUF: {path}")
    return meta, vocab_tokens, vocab_merges, vocab_types


class Qwen4Tokenizer:
    """Exact Qwen2/Qwen3/Qwen4 Byte-Level BPE tokenizer loaded directly from GGUF."""

    _PRE_PAT = (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
        r"|[^\r\n\p{L}\p{N}]?\p{L}+"
        r"|\p{N}"
        r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
        r"|\s*[\r\n]+"
        r"|\s+(?!\S)"
        r"|\s+"
    )

    def __init__(self, tokens: list[str], merges: list[str], token_types: np.ndarray | None, meta: dict[str, Any]):
        import regex
        self.tokens = tokens
        self.vocab_size = len(tokens)
        self.vocab = {tok: i for i, tok in enumerate(tokens)}
        self.eos_id = int(meta.get("tokenizer.ggml.eos_token_id", 248044))
        self.pad_id = int(meta.get("tokenizer.ggml.padding_token_id", self.eos_id))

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

        self.special_ids: set[int] = set()
        self.special_map: dict[str, int] = {}
        self.special_tokens = self.special_map
        for i, tok in enumerate(tokens):
            is_sp = (token_types is not None and int(token_types[i]) in (3, 4)) or (
                tok.startswith("<|") and tok.endswith("|>")
            ) or tok in ("<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>")
            if is_sp:
                self.special_ids.add(i)
                self.special_map[tok] = i

        self._pieces: list[bytes] = []
        for i, s in enumerate(tokens):
            if i in self.special_ids:
                self._pieces.append(s.encode("utf-8"))
            else:
                try:
                    self._pieces.append(bytes(self._u2b[ch] for ch in s))
                except KeyError:
                    self._pieces.append(s.encode("utf-8"))

        sp_sorted = sorted((s for s in self.special_map if s), key=len, reverse=True)
        self._special_re = re.compile("|".join(re.escape(s) for s in sp_sorted)) if sp_sorted else None

        self.id_im_start = self.vocab.get("<|im_start|>", 248045)
        self.id_im_end = self.vocab.get("<|im_end|>", 248046)
        self.id_endoftext = self.vocab.get("<|endoftext|>", 248044)
        self.id_think_open = self.vocab.get("<think>", 248068)
        self.id_think_close = self.vocab.get("</think>", 248069)
        self.stop_ids = {self.eos_id, self.id_im_end, self.id_endoftext}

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

    def encode(self, text: str, *, allow_special: bool = True) -> list[int]:
        if not allow_special or self._special_re is None:
            return self._encode_ordinary(text)
        ids: list[int] = []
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
            raw = b"".join(self._pieces[i] for i in ids if 0 <= i < self.vocab_size and i not in self.special_ids)
        else:
            raw = b"".join(self._pieces[i] for i in ids if 0 <= i < self.vocab_size)
        return raw.decode("utf-8", "replace")


def format_qwen4_chat(
    messages: list[dict[str, Any]],
    *,
    reasoning_effort: str = "off",
    tools: list[dict[str, Any]] | None = None,
    direct_answer: bool = True,
    add_generation_prompt: bool = True,
    family: str = "qwen4",
) -> str:
    """Format OpenAI-style chat messages for Qwen4-35B-A3B & Qwen3.8-Flash-Next."""
    eff_map = {
        "none": "off", "off": "off", "false": "off", "0": "off",
        "low": "low", "medium": "low", "high": "high", "max": "xhigh", "xhigh": "xhigh",
    }
    eff = "off" if direct_answer else eff_map.get(str(reasoning_effort or "off").strip().lower(), "low")

    # The two GGUF families have different generation delimiters and effort
    # prompts. Keep the native renderer independent of executable templates.
    flash = family == "flashnext"
    if flash:
        if str(reasoning_effort).strip().lower() == "medium" and not direct_answer:
            eff = "medium"
        sys_parts = []
        if eff in ("high", "xhigh"):
            sys_parts.append(
                "Reasoning effort is set to xhigh. Please think carefully through the task, "
                "validate key assumptions, consider plausible alternatives, and prioritize "
                "correctness, consistency, and clarity in the final answer."
            )
        elif eff == "low":
            sys_parts.append(
                "Reasoning effort is set to low. Keep your thinking brief and focused, "
                "moving directly to the conclusion without unnecessary elaboration."
            )
    else:
        sys_parts = [f"Reasoning effort is set to {eff}."]
    non_sys: list[dict[str, Any]] = []
    for m in messages:
        role = str(m.get("role") or "user")
        content = m.get("content") or ""
        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") in ("text", "input_text"))
        if role in ("system", "developer") and (flash or tools):
            if content.strip():
                sys_parts.append(content.strip())
        else:
            if role == "developer":
                role = "system"
            if flash and role == "user":
                content = content.strip()
            non_sys.append(dict(m, role=role, content=str(content)))

    if tools:
        tool_lines = [
            "# Tools",
            "You may call one or more functions to assist with the user query.",
            "You are provided with function signatures within <tools></tools> XML tags:",
            "<tools>",
        ]
        for t in tools:
            tool_lines.append(json.dumps(t, ensure_ascii=False))
        tool_lines.append("</tools>")
        tool_lines.append(
            "For each function call, return a json object with function name and arguments within "
            '<tool_call></tool_call> XML tags:\n<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>'
        )
        sys_parts.append("\n".join(tool_lines))

    out: list[str] = []
    if sys_parts:
        out.append("<|im_start|>system\n" + "\n\n".join(sys_parts) + "<|im_end|>\n")
    for idx, m in enumerate(non_sys):
        role = m["role"]
        content = m["content"]
        if role == "tool":
            out.append(f"<|im_start|>user\n<tool_response>\n{content}\n</tool_response><|im_end|>\n")
        elif role == "assistant":
            # Preserve the calls that produced subsequent tool responses (OpenAI history).
            for call in m.get("tool_calls") or []:
                fn = call.get("function") if isinstance(call, dict) else None
                if not isinstance(fn, dict) or not fn.get("name"):
                    continue
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except ValueError:
                        pass
                body = json.dumps({"name": fn["name"], "arguments": args}, ensure_ascii=False)
                content += ("\n" if content else "") + "<tool_call>\n" + body + "\n</tool_call>"
            is_last_prefill = (idx == len(non_sys) - 1) and not add_generation_prompt
            if is_last_prefill:
                out.append(f"<|im_start|>assistant\n{content}")
            else:
                out.append(f"<|im_start|>assistant\n{content}<|im_end|>\n")
        else:
            out.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")

    if add_generation_prompt:
        if not flash:
            out.append("<|im_start|>assistant\n<think>" + ("</think>" if direct_answer else ""))
        elif direct_answer:
            out.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        else:
            out.append("<|im_start|>assistant\n<think>\n")
    return "".join(out)


def _sample_from_logits(
    logits: np.ndarray,
    *,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
    repeat_penalty: float = 1.0,
    presence_penalty: float = 0.0,
    frequency_penalty: float = 0.0,
    seen_counts: dict[int, int] | None = None,
    rng: np.random.Generator | None = None,
) -> int:
    x = logits
    if seen_counts and (repeat_penalty != 1.0 or presence_penalty != 0.0 or frequency_penalty != 0.0):
        x = logits.astype(np.float32, copy=True)
        idx = np.fromiter(seen_counts.keys(), dtype=np.int64)
        idx = idx[(idx >= 0) & (idx < x.shape[0])]
        if idx.size:
            if repeat_penalty != 1.0:
                v = x[idx]
                x[idx] = np.where(v > 0.0, v / repeat_penalty, v * repeat_penalty)
            if presence_penalty != 0.0:
                x[idx] -= presence_penalty
            if frequency_penalty != 0.0:
                x[idx] -= frequency_penalty * np.fromiter((seen_counts[int(i)] for i in idx), dtype=np.float32)

    if temperature <= 1e-6:
        return int(np.argmax(x))

    # Fast narrow candidate shortlist BEFORE exp/argsort (avoids 25ms full-248K sort!)
    k_eff = int(top_k) if (top_k and 0 < top_k < x.shape[0]) else x.shape[0]
    cand_idx = np.argpartition(x, -k_eff)[-k_eff:]
    sub = x[cand_idx].astype(np.float32, copy=False) / float(temperature)
    mx = float(np.max(sub))
    probs = np.exp(sub - mx)
    probs_sum = float(np.sum(probs))
    if not math.isfinite(probs_sum) or probs_sum <= 0.0:
        return int(cand_idx[int(np.argmax(sub))])
    probs /= probs_sum

    if min_p and min_p > 0.0:
        pmax = float(np.max(probs))
        probs[probs < pmax * float(min_p)] = 0.0

    if top_p and 0.0 < top_p < 1.0:
        order = np.argsort(probs)[::-1]
        sorted_p = probs[order]
        csum = np.cumsum(sorted_p)
        keep = csum <= float(top_p)
        keep[0] = True
        cut = int(np.sum(keep))
        cand_idx = cand_idx[order[:cut]]
        probs = sorted_p[:cut]

    s = float(np.sum(probs))
    if not math.isfinite(s) or s <= 0.0:
        return int(cand_idx[0])
    probs /= s
    gen = rng or np.random.default_rng()
    return int(cand_idx[int(gen.choice(probs.shape[0], p=probs))])


def _full_vocab_probs(
    logits: np.ndarray,
    *,
    temperature: float,
    top_k: int,
    top_p: float,
    min_p: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact normalized target probabilities over the full vocabulary."""
    k_eff = int(top_k) if (top_k and 0 < top_k < logits.shape[0]) else logits.shape[0]
    if k_eff < logits.shape[0]:
        cand_idx = np.argpartition(logits, -k_eff)[-k_eff:]
        sub = logits[cand_idx].astype(np.float32, copy=False) / float(temperature)
    else:
        cand_idx = np.arange(logits.shape[0], dtype=np.int32)
        sub = logits.astype(np.float32, copy=False) / float(temperature)
    mx = float(np.max(sub))
    probs = np.exp(sub - mx)
    s = float(np.sum(probs))
    if not math.isfinite(s) or s <= 0.0:
        best = int(cand_idx[int(np.argmax(sub))])
        return np.array([best], dtype=np.int32), np.array([1.0], dtype=np.float32)
    probs /= s
    if min_p and min_p > 0.0:
        pmax = float(np.max(probs))
        keep_mask = probs >= pmax * float(min_p)
        if not np.any(keep_mask):
            best = int(cand_idx[int(np.argmax(probs))])
            return np.array([best], dtype=np.int32), np.array([1.0], dtype=np.float32)
        cand_idx = cand_idx[keep_mask]
        probs = probs[keep_mask]
    if top_p and 0.0 < top_p < 1.0:
        order = np.argsort(probs)[::-1]
        sorted_p = probs[order]
        csum = np.cumsum(sorted_p)
        keep = csum <= float(top_p)
        keep[0] = True
        cut = int(np.sum(keep))
        cand_idx = cand_idx[order[:cut]]
        probs = sorted_p[:cut]
    elif cand_idx.shape[0] > 2048:
        # Prune negligible zero-mass tail only after full normalization so rejection math stays fast.
        nz = probs > 0.0
        cand_idx = cand_idx[nz]
        probs = probs[nz]
    s2 = float(np.sum(probs))
    if not math.isfinite(s2) or s2 <= 0.0:
        best = int(cand_idx[0])
        return np.array([best], dtype=np.int32), np.array([1.0], dtype=np.float32)
    probs /= s2
    return np.ascontiguousarray(cand_idx, dtype=np.int32), np.ascontiguousarray(probs, dtype=np.float32)


def _filter_shortlist_probs(
    cand_idx: np.ndarray,
    cand_logits: np.ndarray,
    *,
    temperature: float,
    top_k: int,
    top_p: float,
    min_p: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact normalized target probabilities over a sorted-descending top-K shortlist."""
    if top_k and 0 < top_k < cand_idx.shape[0]:
        cand_idx = cand_idx[:top_k]
        cand_logits = cand_logits[:top_k]
    sub = cand_logits.astype(np.float32, copy=False) / float(temperature)
    mx = float(np.max(sub))
    probs = np.exp(sub - mx)
    s = float(np.sum(probs))
    if not math.isfinite(s) or s <= 0.0:
        out_p = np.zeros(cand_idx.shape[0], dtype=np.float32)
        out_p[0] = 1.0
        return cand_idx, out_p
    probs /= s

    if min_p and min_p > 0.0:
        pmax = float(np.max(probs))
        probs[probs < pmax * float(min_p)] = 0.0

    if top_p and 0.0 < top_p < 1.0:
        order = np.argsort(probs)[::-1]
        sorted_p = probs[order]
        csum = np.cumsum(sorted_p)
        keep = csum <= float(top_p)
        keep[0] = True
        cut = int(np.sum(keep))
        cand_idx = cand_idx[order[:cut]]
        probs = sorted_p[:cut]

    s2 = float(np.sum(probs))
    if not math.isfinite(s2) or s2 <= 0.0:
        out_p = np.zeros(cand_idx.shape[0], dtype=np.float32)
        out_p[0] = 1.0
        return cand_idx, out_p
    probs /= s2
    return cand_idx, probs


def _window_probabilities(ids, scores, temperature, top_p, min_p):
    """Vectorized version of _filter_shortlist_probs. Input is already top-k.
    Match float32 reductions, cutoff ties, min-p ordering and row packing.
    The native acceptor renormalizes in float64 as in _acceptance.
    """
    original_ids = ids
    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        scaled = scores.astype(np.float32, copy=False) / float(temperature)
        probs = np.exp(scaled - scaled.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
    if min_p > 0:
        probs[probs < probs.max(axis=1, keepdims=True) * float(min_p)] = 0
    if 0 < top_p < 1:
        order = np.argsort(probs, axis=1)[:, ::-1]
        ids = np.take_along_axis(ids, order, axis=1)
        probs = np.take_along_axis(probs, order, axis=1)
        keep = probs.cumsum(axis=1) <= float(top_p)
        keep[:, 0] = True
        probs[~keep] = 0
    # Preserve the original deterministic fallback on unusable logits.
    bad = ~(probs.sum(axis=1) > 0)
    if bad.any():
        ids = ids.copy()
        ids[bad] = original_ids[bad]
        probs[bad] = 0
        probs[bad, 0] = 1
    return np.ascontiguousarray(ids), np.ascontiguousarray(probs)


def _draw_proposals(ids, scores, temperature, rng):
    """Each row is conditioned on the deterministic selector path, fixed
    before sampling. Merge duplicate token IDs to obtain the actual q."""
    proposals = []
    for idx, logits in zip(ids, scores):
        scaled = logits.astype(np.float64) / temperature
        mass = np.exp(scaled - scaled.max())
        mass /= mass.sum()
        law = {}
        for token, p in zip(idx.tolist(), mass.tolist()):
            law[token] = law.get(token, 0.) + p
        proposals.append((int(rng.choice(idx, p=mass)), law))
    return proposals


def _acceptance(target_ids, probs, candidate, law):
    """Accept mass min(p,q), then return target-only residual on rejection."""
    total = float(probs.sum(dtype=np.float64))
    residual = probs.astype(np.float64) / total
    accept = 0.
    for j, token in enumerate(target_ids.tolist()):
        q = law.get(token, 0.)
        if token == candidate and q > 0.:
            accept = min(1., residual[j] / q)
        residual[j] = max(0., residual[j] - q)
    return accept, residual


class VerifiedLookup:
    """Wizza Core v4 Chrono-Suffix N-gram Drafter (8-way trigram + 32K cross-turn memory +
    propose_after Lookup Chaining). Works cleanly for BOTH Greedy and Sampled decoding!"""

    _chrono_ids: list[int] = []
    _chrono_tri: dict[tuple[int, int, int], list[int]] = {}

    def __init__(self, min_match: int = 3, max_match: int = 32):
        self.ids: list[int] = []
        self.tri: dict[tuple[int, int, int], list[int]] = {}
        self.min_match = min_match
        self.max_match = max_match
        self.pause = 0

    def seed_prompt(self, prompt_ids: list[int]):
        """Index prompt tokens so edits/quotes/JSON/code match on token 1!"""
        for tok in prompt_ids:
            self.append(int(tok))

    def archive(self):
        """Persist recent turn suffix into cross-turn Chrono-Suffix ring (32K tokens)."""
        if len(self.ids) < 4:
            return
        take = self.ids[-16384:]
        cids = VerifiedLookup._chrono_ids
        ctri = VerifiedLookup._chrono_tri
        if len(cids) + len(take) > 32768:
            cids[:] = cids[-16384:]
            ctri.clear()
            for i in range(2, len(cids)):
                k = (cids[i - 2], cids[i - 1], cids[i])
                lst = ctri.get(k)
                if lst is None:
                    ctri[k] = [i + 1]
                else:
                    lst.insert(0, i + 1)
                    if len(lst) > 8:
                        lst.pop()
        for tok in take:
            cids.append(tok)
            n = len(cids)
            if n >= 3:
                k = (cids[n - 3], cids[n - 2], cids[n - 1])
                lst = ctri.get(k)
                if lst is None:
                    ctri[k] = [n]
                else:
                    lst.insert(0, n)
                    if len(lst) > 8:
                        lst.pop()

    def append(self, token: int):
        ids = self.ids
        if len(ids) >= 524288:
            self.archive()
            self.tri.clear()
            ids.clear()
        ids.append(token)
        n = len(ids)
        if n >= 3:
            key = (ids[n - 3], ids[n - 2], ids[n - 1])
            lst = self.tri.get(key)
            if lst is None:
                self.tri[key] = [n]
            else:
                lst.insert(0, n)
                if len(lst) > 8:
                    lst.pop()

    def _match(self, tail: list[int], maximum: int, min_req: int) -> tuple[int, ...]:
        if len(tail) < min_req or maximum <= 0:
            return ()
        key = (tail[-3], tail[-2], tail[-1])
        best_len = 0
        best_ep = 0
        best_src = None
        ids = self.ids
        hlen = len(ids)
        tlen = len(tail)
        # 1. Search current turn (8-way trigram, most recent first)
        for ep in self.tri.get(key, ()):
            if ep >= hlen or ep < 3:
                continue
            if ids[ep - 1] != tail[-1] or ids[ep - 2] != tail[-2] or ids[ep - 3] != tail[-3]:
                continue
            ml = 3
            lim = min(self.max_match, ep, tlen)
            while ml < lim and ids[ep - 1 - ml] == tail[tlen - 1 - ml]:
                ml += 1
            if ml > best_len:
                best_len = ml
                best_ep = ep
                best_src = ids
                if best_len >= self.max_match:
                    break
        # 2. Cross-turn Chrono-Suffix fallback (require >= 4-token match)
        if best_len < 4 and tlen >= 4:
            cids = VerifiedLookup._chrono_ids
            clen = len(cids)
            for ep in VerifiedLookup._chrono_tri.get(key, ()):
                if ep >= clen or ep < 4:
                    continue
                if cids[ep - 1] != tail[-1] or cids[ep - 2] != tail[-2] or cids[ep - 3] != tail[-3]:
                    continue
                ml = 3
                lim = min(self.max_match, ep, tlen)
                while ml < lim and cids[ep - 1 - ml] == tail[tlen - 1 - ml]:
                    ml += 1
                if ml >= 4 and ml > best_len:
                    best_len = ml
                    best_ep = ep
                    best_src = cids
                    if best_len >= self.max_match:
                        break
        if best_len < min_req or best_src is None:
            return ()
        n = min(maximum, len(best_src) - best_ep)
        return tuple(best_src[best_ep:best_ep + n]) if n >= 2 else ()

    def candidate(self, maximum: int, *, min_req: int = 4) -> tuple[int, ...]:
        if self.pause:
            self.pause -= 1
            return ()
        if maximum < 2 or len(self.ids) < min_req:
            return ()
        return self._match(self.ids[-self.max_match:], maximum, max(self.min_match, min_req))

    def propose_after(self, extra: list[int], maximum: int, *, min_req: int = 5) -> tuple[int, ...]:
        if self.pause or maximum <= 0 or not extra:
            return ()
        tail = self.ids[-(self.max_match):] + extra
        return self._match(tail[-self.max_match:], maximum, min_req)

    def result(self, accepted: int, offered: int):
        if offered <= 0:
            return
        if accepted == 0:
            self.pause = min(16, self.pause + 6)
        elif accepted < offered - 1:
            self.pause = min(8, self.pause + 2)
        else:
            self.pause = 0


class DecodeRace:
    """Time useful target rows on this device, quant combination and request.

    Width zero runs the same sampling policy through the target alone.
    Windows are sampled only during model work, excluding caller delays.
    """
    def __init__(self, maximum, adaptive=False, sampled=False, previous=None, cost_probe=True):
        self.maximum = maximum
        self.options = list(dict.fromkeys([0, min(2, maximum), min(4, maximum), maximum]))
        if adaptive and maximum > 1:
            self.options.insert(0,"confidence")
            if sampled:
                self.options.insert(0,"sampled")
        self.policy = self.options[0]
        self.stage = "calibration"
        self.samples = {}
        self.seconds = 0.0
        self.committed = self.rounds = self.since = 0
        self.best = self.challenger = 0
        # Cost indexed by actual verification rows (anchor included).
        # Confidence windows can be shorter than the requested maximum.
        self.cost_probe = cost_probe
        self.cost = {}
        self.high_yield = 0
        self.backoff = os.getenv("WIZZA_Q4_PROBE_BACKOFF", "1") != "0"
        # Never transfer KV, sampled tokens, RNG or a partial measurement.
        # Reuse only settled timing on the same decoder and scheduling class.
        if previous is not None and previous.stage != "calibration" and previous.options == self.options:
            self.samples = previous.samples.copy()
            self.cost = previous.cost.copy()
            self.policy = self.best = previous.best
            self.challenger = previous.challenger
            self.stage = "settled"

    @property
    def width(self):
        return self.maximum if isinstance(self.policy, str) else self.policy

    def record(self, accepted, elapsed, offered=None):
        if elapsed <= 0:
            return
        if offered is None:
            offered = self.width
        width = offered + 1
        # Retain each policy separately. Use measured time per emitted token
        # when choosing the next probe, without transferring tokens or KV.
        key = (self.policy, width)
        hits, seconds, visits = self.cost.get(key, (0., 0., 0))
        self.cost[key] = (.9 * hits + accepted + 1, .9 * seconds + elapsed, visits + 1)
        self.committed += accepted + 1
        self.rounds += 1
        self.seconds += elapsed
        speed = self.committed / self.seconds
        # A clearly slower calibration arm should not monopolize short
        # responses. This changes scheduling, never the generation limit.
        if self.rounds < 6:
            if self.rounds < 3 or self.stage == "settled" or not self.samples:
                return
            if speed >= .68 * max(self.samples.values()):
                return
        w = self.policy
        old = self.samples.get(w, speed)
        # A fast full window should not repeatedly stall for a series of
        # direct probes. Delay probes only after sustained high acceptance.
        # Falling acceptance, latency spikes and other modes immediately
        # restore the usual cadence. This never changes a token limit.
        if (self.backoff and self.stage == "settled" and self.maximum >= 4
                and w == self.maximum and self.committed >= self.rounds * (1 + .8*w)
                and speed >= .85 * old):
            self.high_yield = min(self.high_yield + 1, 3)
        else:
            self.high_yield = 0
        cadence = 1536 if self.high_yield == 3 else 384
        self.samples[w] = old * 0.4 + speed * 0.6
        self.since += self.committed
        self.committed = self.rounds = 0
        self.seconds = 0.0
        if self.stage == "calibration" and len(self.samples) < len(self.options):
            self.policy = self.options[len(self.samples)]
            return
        if self.stage == "calibration":
            self.best = max(self.samples, key=self.samples.get)
            if self.samples[self.best] < self.samples[0] * 1.03:
                self.best = 0
            self.since = 0
        elif self.stage == "probe":
            if speed > self.samples[self.best] * 1.05:
                self.best = w
                self.samples[w] = speed
            self.since = 0
        elif (self.since >= (192 if (self.best != self.maximum and self.best != "confidence") else cadence)
              or (self.since >= 96 and (speed < 0.72 * old or (speed > 1.25 * old and self.best != self.maximum and self.best != "confidence")))):
            self.stage = "probe"
            self.challenger = (self.challenger + 1) % len(self.options)
            if self.options[self.challenger] == self.best:
                self.challenger = (self.challenger + 1) % len(self.options)
            probe = self.options[self.challenger]
            if self.cost_probe and self.maximum>2 and self.challenger%2:
                # Probe a neighboring fixed width only when actual variable
                # windows have enough observations to justify that trial.
                candidates = [(tokens / seconds, rows - 1)
                              for (policy, rows), (tokens, seconds, visits) in self.cost.items()
                              if visits >= 6 and rows > 1 and rows <= self.maximum+1
                              and policy == "confidence" and rows-1 != self.best]
                if candidates:
                    speed_hint, candidate = max(candidates)
                    if speed_hint > 1.05*self.samples[self.best]:
                        probe = candidate
            self.policy = probe
            return
        self.policy = self.best
        self.stage = "settled"


def native_library_path() -> Path:
    # An explicit QA binary takes precedence. Keep the installed DLL as the
    # default until model-level measurements qualify the side-by-side build.
    p = ROOT / NATIVE_REL
    if not NATIVE_REL.is_absolute() and os.getenv("WIZZA_Q4_PIPELINE") == "1":
        p = p.with_name("qwen4-pipeline" + p.suffix)
    return p


class WizzaHcInfoStruct(c.Structure):
    """Exact binary layout matching `wizza_hc_info_t` in `native-v2/runtime/include/wizza/hypercore_abi.h`."""
    _fields_ = [
        ("n_layers", c.c_int32),
        ("hidden_size", c.c_int32),
        ("vocab_size", c.c_int32),
        ("n_experts", c.c_int32),
        ("n_expert_used", c.c_int32),
        ("max_context", c.c_int32),
        ("expert_slots", c.c_int32),
        ("expert_cache_mib", c.c_int32),
        ("kv_resident", c.c_int32),
        ("vram_free_mib", c.c_int32),
        ("pool_workers", c.c_int32),
        ("has_draft", c.c_int32),
        ("kv_mode", c.c_char * 16),
    ]


class WizzaHcDoneStruct(c.Structure):
    """Exact binary layout matching `wizza_hc_done_t` in `native-v2/runtime/include/wizza/hypercore_abi.h`."""
    _fields_ = [
        ("state", c.c_int32),
        ("produced", c.c_int32),
        ("prompt_tokens", c.c_int32),
        ("prompt_read", c.c_int32),
        ("reused", c.c_int32),
        ("prompt_ms", c.c_double),
        ("decode_ms", c.c_double),
        ("draft_accepted", c.c_int64),
        ("draft_offered", c.c_int64),
        ("expert_hits", c.c_int64),
        ("expert_lookups", c.c_int64),
        ("expert_offloads", c.c_int64),
        ("chain_accepted", c.c_int64),
        ("chain_offered", c.c_int64),
        ("sfx_accepted", c.c_int64),
        ("sfx_offered", c.c_int64),
        ("decode_windows", c.c_int64),
        ("finish", c.c_char * 32),
        ("error", c.c_char * 512),
    ]


def _host_ram_gib() -> float:
    if sys.platform == "win32":
        class _MS(c.Structure):
            _fields_ = [
                ("dwLength", c.c_ulong), ("dwMemoryLoad", c.c_ulong),
                ("ullTotalPhys", c.c_ulonglong), ("ullAvailPhys", c.c_ulonglong),
                ("ullTotalPageFile", c.c_ulonglong), ("ullAvailPageFile", c.c_ulonglong),
                ("ullTotalVirtual", c.c_ulonglong), ("ullAvailVirtual", c.c_ulonglong),
                ("ullAvailExtendedVirtual", c.c_ulonglong),
            ]
        ms = _MS()
        ms.dwLength = c.sizeof(_MS)
        try:
            if c.windll.kernel32.GlobalMemoryStatusEx(c.byref(ms)):
                return ms.ullTotalPhys / (1024.0 ** 3)
        except Exception:
            pass
    elif sys.platform.startswith("linux"):
        try:
            for ln in Path("/proc/meminfo").read_text("ascii").splitlines():
                if ln.startswith("MemTotal:"):
                    return int(ln.split()[1]) / (1024.0 ** 2)
        except Exception:
            pass
    return 64.0


def _gpu_vram_gib() -> float:
    try:
        candidates = ["libnvidia-ml.so.1"] if sys.platform.startswith("linux") else [
            r"C:\Windows\System32\nvml.dll",
            r"C:\Program Files\NVIDIA Corporation\NVSMI\nvml.dll",
            "nvml.dll",
        ]
        nvml = None
        for p in candidates:
            if p in ("nvml.dll", "libnvidia-ml.so.1") or os.path.isfile(p):
                try:
                    nvml = c.CDLL(p)
                    break
                except OSError:
                    continue
        if nvml and nvml.nvmlInit_v2() == 0:
            h = c.c_void_p()
            if nvml.nvmlDeviceGetHandleByIndex_v2(c.c_uint(0), c.byref(h)) == 0:
                class _Mem(c.Structure):
                    _fields_ = [("total", c.c_ulonglong), ("free", c.c_ulonglong), ("used", c.c_ulonglong)]
                mi = _Mem()
                if nvml.nvmlDeviceGetMemoryInfo(h, c.byref(mi)) == 0 and mi.total > 0:
                    return mi.total / (1024.0 ** 3)
    except Exception:
        pass
    return 12.0


def _gpu_cc(hint: str = "") -> int:
    raw = str(hint or os.environ.get("WIZZA_GPU_CC", "")).strip()
    if raw.isdigit():
        val = int(raw)
        if val >= 50:
            return val
    try:
        candidates = ["libnvidia-ml.so.1"] if sys.platform.startswith("linux") else [
            r"C:\Windows\System32\nvml.dll",
            r"C:\Program Files\NVIDIA Corporation\NVSMI\nvml.dll",
            "nvml.dll",
        ]
        nvml = None
        for p in candidates:
            if p in ("nvml.dll", "libnvidia-ml.so.1") or os.path.isfile(p):
                try:
                    nvml = c.CDLL(p)
                    break
                except OSError:
                    continue
        if nvml and nvml.nvmlInit_v2() == 0:
            h = c.c_void_p()
            if nvml.nvmlDeviceGetHandleByIndex_v2(c.c_uint(0), c.byref(h)) == 0:
                maj, min_ = c.c_int(0), c.c_int(0)
                if nvml.nvmlDeviceGetCudaComputeCapability(h, c.byref(maj), c.byref(min_)) == 0 and maj.value > 0:
                    return int(maj.value) * 10 + int(min_.value)
    except Exception:
        pass
    return 89


def _locate_ple_shard(target_path: Path, is_flash: bool) -> Path | None:
    tools_dir = str(ROOT / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    try:
        import wizza_autopack as _pack
        parts = _pack.resolve_shards(target_path)
        for p in parts:
            g = _pack.cached_header(p)
            if any(t.name == "per_layer_token_embd.weight" for t in g.tensors):
                return p
    except Exception:
        pass
    m = _SHARD_RE.search(target_path.name)
    if m and int(m.group(1)) == 1 and int(m.group(2)) >= 2:
        cnt = int(m.group(2))
        stem = target_path.name[:m.start()]
        sh2 = target_path.with_name(f"{stem}-00002-of-{cnt:05d}.gguf")
        if sh2.is_file():
            return sh2
    for pat in ("*.ple", "*PLE*.gguf", "*ple*.gguf"):
        hits = [h for h in target_path.parent.glob(pat) if h.resolve() != target_path.resolve()]
        if hits:
            return max(hits, key=lambda x: x.stat().st_size)
    return None


def _total_model_gib(target_path: Path, ple_path: Path | None) -> float:
    seen: set[Path] = set()
    total = 0
    m = _SHARD_RE.search(target_path.name)
    if m:
        cnt = int(m.group(2))
        stem = target_path.name[:m.start()]
        for i in range(1, cnt + 1):
            p = target_path.with_name(f"{stem}-{i:05d}-of-{cnt:05d}.gguf")
            if p.is_file():
                rp = p.resolve()
                if rp not in seen:
                    seen.add(rp)
                    total += p.stat().st_size
    elif target_path.is_file():
        rp = target_path.resolve()
        seen.add(rp)
        total += target_path.stat().st_size
    if ple_path and ple_path.is_file():
        rp = ple_path.resolve()
        if rp not in seen:
            total += ple_path.stat().st_size
    return total / (1024.0 ** 3)


def _format_hc_sampling_keys(params: dict[str, Any]) -> str:
    keys: list[str] = []
    t = params.get("temperature")
    if isinstance(t, (int, float)) and not isinstance(t, bool) and float(t) > 0.0:
        keys.append(f"temperature={float(t)!r}")
    tp = params.get("top_p")
    if isinstance(tp, (int, float)) and not isinstance(tp, bool) and 0.0 < float(tp) < 1.0:
        keys.append(f"top_p={float(tp)!r}")
    tk = params.get("top_k")
    if isinstance(tk, int) and not isinstance(tk, bool) and tk >= 0:
        keys.append(f"top_k={tk if 1 <= tk <= 64 else 64}")
    mp = params.get("min_p")
    if isinstance(mp, (int, float)) and not isinstance(mp, bool) and 0.0 < float(mp) <= 1.0:
        keys.append(f"min_p={float(mp)!r}")
    pen_on = False
    rep = params.get("repetition_penalty", params.get("repeat_penalty"))
    for val, wire_k, neutral in (
        (rep, "penalty_repeat", 1.0),
        (params.get("frequency_penalty"), "penalty_freq", 0.0),
        (params.get("presence_penalty"), "penalty_present", 0.0),
    ):
        if isinstance(val, (int, float)) and not isinstance(val, bool) and float(val) != neutral:
            keys.append(f"{wire_k}={float(val)!r}")
            pen_on = True
    if pen_on:
        pln = params.get("penalty_last_n")
        keys.append(f"penalty_last_n={pln if isinstance(pln, int) and pln > 0 else 64}")
    seed = params.get("seed")
    if isinstance(seed, int) and not isinstance(seed, bool) and seed > 0:
        keys.append(f"seed={seed}")
    lb = params.get("logit_bias")
    if isinstance(lb, dict) and lb:
        pairs = []
        for k, v in lb.items():
            try:
                pairs.append(f"{int(k)}:{float(v):.4f}")
            except (ValueError, TypeError):
                pass
        if pairs:
            keys.append("logit_bias=" + ",".join(pairs))
    return (" " + " ".join(keys)) if keys else ""


def _load_q4_lib() -> c.CDLL:
    p = native_library_path()
    if not p.is_file():
        raise FileNotFoundError(f"Missing Wizza Native Qwen4/FlashNext library: {p}")
    lib = c.CDLL(str(p))
    if hasattr(lib, "q4_cache_layout"):
        lib.q4_cache_layout.argtypes = [c.c_void_p, c.POINTER(c.c_int), c.POINTER(c.c_int)]
        lib.q4_cache_layout.restype = c.c_int
    if hasattr(lib, "q4_prepare_sampling"):
        lib.q4_prepare_sampling.argtypes = [c.c_void_p, c.c_int, c.c_int]
        lib.q4_adjust_logits.argtypes = [c.c_void_p, c.c_int, c.c_float, c.c_float, c.c_float]
    if hasattr(lib, "q4_adjust_logits_batch"):
        lib.q4_adjust_logits_batch.argtypes = [c.c_void_p, c.POINTER(c.c_int), c.c_int, c.c_float, c.c_float, c.c_float]
        lib.q4_adjust_logits_batch.restype = c.c_int
        lib.q4_commit_counts.argtypes = [c.c_void_p, c.POINTER(c.c_int), c.c_int]
        lib.q4_commit_counts.restype = c.c_int
    lib.q4_abi.restype = c.c_int
    lib.q4_uses_llamacpp.restype = c.c_int
    lib.q4_max_draft.restype = c.c_int
    if hasattr(lib, "q4_max_lookup"):
        lib.q4_max_lookup.restype = c.c_int
    if hasattr(lib, "q4_lookup_cap"):
        lib.q4_lookup_cap.argtypes = [c.c_void_p, c.c_int]
        lib.q4_lookup_cap.restype = c.c_int
    lib.q4_last_error.restype = c.c_char_p
    lib.q4_open.argtypes = [c.c_char_p, c.c_int, c.c_char_p, c.c_char_p]
    lib.q4_open.restype = c.c_void_p
    lib.q4_open_pack.argtypes = [c.c_char_p, c.c_char_p, c.c_int, c.c_char_p, c.c_char_p]
    lib.q4_open_pack.restype = c.c_void_p
    lib.q4_pack_active.argtypes = [c.c_void_p]
    lib.q4_pack_active.restype = c.c_int
    lib.q4_close.argtypes = [c.c_void_p]
    lib.q4_reset.argtypes = [c.c_void_p]
    lib.q4_info.argtypes = [
        c.c_void_p, c.POINTER(c.c_int), c.POINTER(c.c_int), c.POINTER(c.c_int),
        c.POINTER(c.c_int), c.POINTER(c.c_int), c.POINTER(c.c_int), c.POINTER(c.c_int),
    ]
    lib.q4_info.restype = c.c_int
    lib.q4_prefill.argtypes = [c.c_void_p, c.POINTER(c.c_int), c.c_int]
    lib.q4_prefill.restype = c.c_int
    lib.q4_step.argtypes = [c.c_void_p, c.c_int]
    lib.q4_step.restype = c.c_int
    lib.q4_step_verify.argtypes = [c.c_void_p, c.POINTER(c.c_int), c.c_int, c.POINTER(c.c_int)]
    lib.q4_step_verify.restype = c.c_int
    if hasattr(lib, "q4_lane_state"):
        lib.q4_lane_state.argtypes = [c.c_void_p, c.c_int, c.c_int]
        lib.q4_lane_state.restype = c.c_int
    if hasattr(lib, "q4_greedy_run"):
        ip = c.POINTER(c.c_int)
        lib.q4_greedy_run.argtypes = [c.c_void_p, c.c_int, c.c_int, c.c_int,
            ip, c.c_int, ip, c.c_int, c.c_int, c.c_int, ip, c.POINTER(c.c_double)]
        lib.q4_greedy_run.restype = c.c_int
    if hasattr(lib, "q4_greedy_run16"):
        ip = c.POINTER(c.c_int)
        lib.q4_greedy_run16.argtypes = [c.c_void_p, c.c_int, c.c_int, c.c_int,
            ip, c.c_int, ip, c.c_int, c.c_int, c.c_int, ip, c.POINTER(c.c_double)]
        lib.q4_greedy_run16.restype = c.c_int
    if hasattr(lib, "q4_step_verify_lookup"):
        lib.q4_step_verify_lookup.argtypes = lib.q4_step_verify.argtypes
        lib.q4_step_verify_lookup.restype = c.c_int
    lib.q4_verify_commit.argtypes = [c.c_void_p, c.c_int]
    lib.q4_verify_commit.restype = c.c_int
    lib.q4_logits.argtypes = [c.c_void_p, c.c_int, c.POINTER(c.c_float), c.c_int]
    lib.q4_logits.restype = c.c_int
    lib.q4_top_k.argtypes = [c.c_void_p, c.c_int, c.c_int, c.POINTER(c.c_int), c.POINTER(c.c_float)]
    lib.q4_top_k.restype = c.c_int
    lib.q4_top_k_batch.argtypes = [c.c_void_p, c.c_int, c.c_int, c.POINTER(c.c_int), c.POINTER(c.c_float)]
    lib.q4_top_k_batch.restype = c.c_int
    lib.q4_snap_save.argtypes = [c.c_void_p, c.c_int]
    lib.q4_snap_save.restype = c.c_int
    lib.q4_snap_restore.argtypes = [c.c_void_p, c.c_int]
    lib.q4_snap_restore.restype = c.c_int
    lib.q4_draft_open.argtypes = [c.c_void_p, c.c_char_p, c.c_char_p]
    lib.q4_draft_open.restype = c.c_int
    lib.q4_draft_propose.argtypes = [c.c_void_p, c.c_int, c.c_int, c.POINTER(c.c_int)]
    lib.q4_draft_propose.restype = c.c_int
    if hasattr(lib, "q4_proposal_rows"):
        lib.q4_proposal_rows.argtypes = [c.c_void_p, c.POINTER(c.c_int), c.POINTER(c.c_float)]
        lib.q4_proposal_rows.restype = c.c_int
    if hasattr(lib, "q4_propose_v2") and hasattr(lib, "q4_reject_v2"):
        ip, fp, dp = c.POINTER(c.c_int), c.POINTER(c.c_float), c.POINTER(c.c_double)
        prefix = [c.c_uint64, c.c_uint64, c.c_int, c.c_int]
        lib.q4_propose_v2.argtypes = prefix + [c.c_double, ip, fp, ip, dp]
        lib.q4_propose_v2.restype = c.c_int
        lib.q4_reject_v2.argtypes = prefix + [ip, ip, fp, c.c_int, ip, dp, ip]
        lib.q4_reject_v2.restype = c.c_int
        lib.propose_v2 = lib.q4_propose_v2
        lib.reject_v2 = lib.q4_reject_v2
    if hasattr(lib, "q4_draft_propose_adaptive"):
        lib.q4_draft_propose_adaptive.argtypes = [*lib.q4_draft_propose.argtypes, c.c_float]
        lib.q4_draft_propose_adaptive.restype = c.c_int
    if hasattr(lib, "q4_telemetry"):
        lib.q4_telemetry.argtypes = [c.c_void_p, c.POINTER(WizzaTelemetryStruct)]
        lib.q4_telemetry.restype = c.c_int
    if hasattr(lib, "q4_hc_available"):
        lib.q4_hc_available.argtypes = [c.c_int]
        lib.q4_hc_available.restype = c.c_int
        lib.q4_hc_open.argtypes = [
            c.c_int, c.c_int, c.POINTER(c.c_char_p), c.POINTER(c.c_char_p),
            c.c_char_p, c.c_char_p, c.c_int,
        ]
        lib.q4_hc_open.restype = c.c_void_p
        lib.q4_hc_get_info.argtypes = [c.c_void_p, c.POINTER(WizzaHcInfoStruct)]
        lib.q4_hc_get_info.restype = c.c_int
        lib.q4_hc_start_request.argtypes = [c.c_void_p, c.c_char_p, c.c_char_p, c.c_int]
        lib.q4_hc_start_request.restype = c.c_int
        lib.q4_hc_poll_tokens.argtypes = [
            c.c_void_p, c.POINTER(c.c_int32), c.c_int, c.POINTER(WizzaHcDoneStruct), c.c_int,
        ]
        lib.q4_hc_poll_tokens.restype = c.c_int
        lib.q4_hc_cancel.argtypes = [c.c_void_p]
        lib.q4_hc_cancel.restype = None
        lib.q4_hc_command.argtypes = [c.c_void_p, c.c_char_p, c.c_char_p, c.c_int, c.c_int]
        lib.q4_hc_command.restype = c.c_int
        lib.q4_hc_close.argtypes = [c.c_void_p]
        lib.q4_hc_close.restype = None
    if lib.q4_abi() != 1 or lib.q4_uses_llamacpp() != 0:
        raise RuntimeError("Invalid Wizza Qwen4/FlashNext native library ABI")
    return lib


class Qwen4Decoder:
    """In-process Wizza Native Qwen4 (40L) & Flash Next (48L) decoder."""

    def __init__(
        self,
        target_gguf: str | Path,
        max_context: int = 262144,
        *,
        pack_dir: str | Path | None = None,
        expert_profile: str | Path | None = None,
        draft_pack: str | Path | None = None,
        draft_vocab: str | Path | None = None,
        enable_draft: bool = True,
        log_dir: str | Path | None = None,
        extra_env: dict[str, str] | None = None,
    ):
        t0 = time.perf_counter()
        self._extra_env = {str(k): str(v) for k, v in (extra_env or {}).items()}
        self.target_path = Path(target_gguf).resolve()
        self.pack_dir = Path(pack_dir).resolve() if (pack_dir and Path(pack_dir).is_dir()) else None
        self.lib = _load_q4_lib()
        self._hc_active = False
        self._hc_handle = None
        self._hc_info: WizzaHcInfoStruct | None = None
        self._hc_last_done: WizzaHcDoneStruct | None = None
        self._hc_progress = None
        self._hc_log_path: Path | None = None

        tok_data = load_pack_tokenizer_data(self.pack_dir) if self.pack_dir else None
        if tok_data is not None:
            meta, toks, merges, types = tok_data
        else:
            meta, toks, merges, types = scan_gguf_vocab(self.target_path)
        self.meta = meta
        self.tok = Qwen4Tokenizer(toks, merges, types, meta)

        prof_s = str(Path(expert_profile).resolve()) if (expert_profile and Path(expert_profile).is_file()) else ""
        if not prof_s:
            _n_l = self._infer_trunk_layers()
            _fam_dir = _shared_assets(_n_l >= 48)
            for _cand in (
                self.target_path.parent / "expert-profile.bin",
                self.target_path.parent.parent / "expert-profile.bin",
                _fam_dir / "expert-profile.bin",
            ):
                if _cand.is_file():
                    prof_s = str(_cand.resolve())
                    break
        ldir_s = str(Path(log_dir).resolve()) if log_dir else str(ROOT / "logs")
        self._route_path = None
        self.code_rows = None
        self.code_language = None

        # Prefer full in-process Wizza HyperCore DLL (qwen4_hc_q4lite / qwen4_hc_flashnext) when available.
        if (
            os.getenv("WIZZA_Q4_LEGACY_CORE", "0") != "1"
            and hasattr(self.lib, "q4_hc_available")
            and self._try_open_hypercore(
                int(max_context), prof_s, draft_pack, draft_vocab, enable_draft, ldir_s, t0
            )
        ):
            return

        if (os.getenv("WIZZA_Q4_LEARN") == "1" and self.pack_dir
                and hasattr(self.lib,"q4_profile_read")):
            import qwen4_routes
            try:
                self._route_path = qwen4_routes.cache_name(
                    Path(ldir_s) / "expert-profiles", self.target_path, self.pack_dir)
                qwen4_routes.load(self._route_path)
                prof_s = str(self._route_path)
            except (OSError, ValueError, struct.error, OverflowError):
                pass
        pack_s = str(self.pack_dir) if (self.pack_dir and (self.pack_dir / "dense.bin").is_file() and (self.pack_dir / "index.txt").is_file()) else ""
        self.handle = self.lib.q4_open_pack(
            pack_s.encode("utf-8"),
            str(self.target_path).encode("utf-8"),
            int(max_context),
            prof_s.encode("utf-8"),
            ldir_s.encode("utf-8"),
        )
        if not self.handle:
            err = self.lib.q4_last_error()
            raise RuntimeError(f"q4_open_pack failed: {err.decode('utf-8', 'replace') if err else 'unknown error'}")

        self.pack_active = bool(self.lib.q4_pack_active(self.handle))
        self.exec_lib, self.exec_ctx = self.lib, self.handle
        nL, H, V, E, U, MC, SL = [c.c_int() for _ in range(7)]
        self.lib.q4_info(
            self.handle, c.byref(nL), c.byref(H), c.byref(V),
            c.byref(E), c.byref(U), c.byref(MC), c.byref(SL),
        )
        self.n_layers = nL.value
        self.hidden_size = H.value
        self.vocab_size = V.value
        self.n_experts = E.value
        self.n_used = U.value
        self.max_context = MC.value
        self.cache_slots = SL.value
        self.kv_mode = "f16"
        if hasattr(self.lib,"q4_compact_kv"):
            self.lib.q4_compact_kv.argtypes = [c.c_void_p]
            self.lib.q4_compact_kv.restype = c.c_int
            if self.lib.q4_compact_kv(self.handle):
                self.kv_mode = "int8"
        self.peer_slots = 0
        if hasattr(self.lib, "q4_peer_slots"):
            self.lib.q4_peer_slots.argtypes = [c.c_void_p]
            self.lib.q4_peer_slots.restype = c.c_int
            self.peer_slots = self.lib.q4_peer_slots(self.handle)
        self.tune_verify = False
        self._verify_history = {}
        self.family = "flashnext" if self.n_layers >= 48 else "qwen4"
        self.expert_profile = prof_s or None

        self.code_rows = None
        self.has_draft = False
        self.draft_pack: str | None = None
        self.max_draft = 7
        self.max_lookup = int(self.lib.q4_max_lookup()) if hasattr(self.lib, "q4_max_lookup") else self.max_draft
        if enable_draft and draft_pack and Path(draft_pack).is_file():
            dv_s = str(Path(draft_vocab).resolve()) if (draft_vocab and Path(draft_vocab).is_file()) else ""
            rc = self.lib.q4_draft_open(
                self.handle,
                str(Path(draft_pack).resolve()).encode("utf-8"),
                dv_s.encode("utf-8"),
            )
            if rc == 0:
                self.has_draft = True
                self.draft_pack = str(Path(draft_pack).resolve())

        if self.has_draft and hasattr(self.lib,"q4_begin_rows"):
            self.lib.q4_begin_rows.argtypes = [c.c_void_p,c.POINTER(c.c_int),c.c_int,c.POINTER(c.c_int),c.c_int]
            try:
                from wizza_phases import CodeRows, language
                self.code_rows = CodeRows(self.tok, dv_s)
                self.code_language = language
            except ImportError:
                pass  # Standalone DLL clients can use prompt rows without the server.
        self._logits_buf = np.empty(self.vocab_size, dtype=np.float32)
        self._topk_ids = np.empty((16, 64), dtype=np.int32)
        self._topk_vals = np.empty((16, 64), dtype=np.float32)
        self._snap_tokens: list[list[int]] = [[], []]
        self._snap_next: list[int] = [-1, -1]
        self._snap_lru = 0
        self._persist = None
        directory = os.getenv("WIZZA_Q4_PREFIX_DIR")
        if directory and hasattr(self.lib, "q4_snapshot_views_v2"):
            from qwen4_prefix import PrefixFile, CACHE_ERRORS
            try:
                self._persist = PrefixFile(self,directory,dv_s if self.has_draft else "")
            except CACHE_ERRORS:
                pass

        # Live stats updated per request
        self.prefilled = 0
        self.reused = 0
        self.ttft = 0.0
        self.finish = "stop"
        self.accepted = 0
        self.offered = 0
        self.prefill_batches = 0
        self.lookup_batches = self.lookup_offered = self.lookup_accepted = 0
        self.verify_batches = 0
        self.verify_seconds = self.draft_seconds = self.commit_seconds = 0.0
        self.active_width = 0
        self.boot_s = time.perf_counter() - t0

    def _infer_trunk_layers(self) -> int:
        bc = int(self.meta.get("qwen4exp.block_count") or 0)
        nx = int(self.meta.get("qwen4exp.nextn_predict_layers") or 0)
        if bc > 0:
            trunk = bc - nx
            if trunk in (40, 48):
                return trunk
        if self.pack_dir and (self.pack_dir / "wizza_pack_meta.json").is_file():
            try:
                pm = json.loads((self.pack_dir / "wizza_pack_meta.json").read_text("utf-8"))
                pbc = int(pm.get("n_layers") or pm.get("block_count") or 0)
                if pbc in (40, 48):
                    return pbc
            except Exception:
                pass
        return 48 if "flash" in self.target_path.name.lower() or "flash" in str(self.target_path.parent).lower() else 40

    def _try_open_hypercore(
        self,
        max_context: int,
        prof_s: str,
        draft_pack: str | Path | None,
        draft_vocab: str | Path | None,
        enable_draft: bool,
        ldir_s: str,
        t0: float,
    ) -> bool:
        n_layers = self._infer_trunk_layers()
        if n_layers not in (40, 48) or self.lib.q4_hc_available(n_layers) != 1:
            return False
        is_flash = n_layers >= 48

        # Auto-locate or build pure-Wizza AutoPack if not already provided.
        pack_dir = self.pack_dir
        if not (pack_dir and (pack_dir / "dense.bin").is_file() and (pack_dir / "index.txt").is_file()):
            pack_dir = None
            for cand in (
                self.target_path.parent / "pack",
                self.target_path.parent / f".pack-{self.target_path.stem}",
                self.target_path.parent.parent / "pack",
            ):
                if (cand / "dense.bin").is_file() and (cand / "index.txt").is_file():
                    pack_dir = cand.resolve()
                    break
        if pack_dir is None and os.getenv("WIZZA_AUTOPACK", "1") != "0":
            try:
                tools_dir = str(ROOT / "tools")
                if tools_dir not in sys.path:
                    sys.path.insert(0, tools_dir)
                from wizza_autopack import ensure_wizza_pack
                res = ensure_wizza_pack(
                    self.target_path,
                    self.target_path.parent / "pack",
                    direct_views=True,
                    allow_projection_copy=False,
                    log=lambda m: print(m, flush=True),
                )
                pack_dir = res.pack_dir.resolve()
            except Exception:
                return False
        if pack_dir is None or not (pack_dir / "dense.bin").is_file() or not (pack_dir / "index.txt").is_file():
            return False

        def _env(key: str, default: str = "") -> str:
            if key in os.environ:
                return os.environ[key]
            return self._extra_env.get(key, default)

        ple_path = _locate_ple_shard(self.target_path, is_flash)
        ram_gib = _host_ram_gib()
        vram_gib = _gpu_vram_gib()
        total_gib = _total_model_gib(self.target_path, ple_path)
        ple_io = _env("WIZZA_PLE_IO") or ("mmap" if total_gib <= ram_gib * 0.80 else "direct")

        gguf_ctx = int(self.meta.get("qwen4exp.context_length") or 0)
        cap_ctx = 131072 if is_flash else 262144
        eff_ctx = int(max_context) if (max_context and max_context > 0) else cap_ctx
        if gguf_ctx > 0:
            eff_ctx = min(eff_ctx, gguf_ctx)
        eff_ctx = max(1024, eff_ctx)

        logical = os.cpu_count() or 12
        if logical == 24:
            # Dual-CCD 12C/24T (e.g. Ryzen 9 7900): keep barrier-synced pool inside a single L3 CCD.
            def_workers = "6" if is_flash else "5"
            def_host_core = "last" if is_flash else "first"
        else:
            phys = max(2, logical // 2) if logical >= 8 else max(2, logical)
            def_workers = str(min(8, max(2, phys - 1)))
            def_host_core = "first" if phys <= 8 else "last"
        # Default to micro on RTX SM >= 75 hosts; callers may explicitly set balanced/wide/off.
        raw_profile = _env("WIZZA_RTX_PROFILE", "micro").strip().lower()
        rtx_profile = "" if raw_profile in ("0", "off", "false", "none") else raw_profile
        rtx_micro = rtx_profile == "micro"
        micro_q4 = rtx_micro and not is_flash and ram_gib >= 48 and vram_gib >= 10.5
        if micro_q4 and "WIZZA_PLE_IO" not in os.environ and "WIZZA_PLE_IO" not in self._extra_env:
            ple_io = _env("WIZZA_MICRO_Q4_PLE_IO", "ram")
        micro_flash = rtx_micro and is_flash and vram_gib >= 10.5
        if micro_flash and ram_gib >= 60 and "WIZZA_PLE_IO" not in os.environ and "WIZZA_PLE_IO" not in self._extra_env:
            ple_io = _env("WIZZA_MICRO_FLASH_PLE_IO", ple_io)
        rtx_balanced = not is_flash and rtx_profile in ("balanced", "wide", "micro")
        rtx_flash = is_flash and rtx_profile in ("wide", "micro")
        pool_workers = _env("WIZZA_POOL_WORKERS") or def_workers
        host_core = _env("WIZZA_HOST_CORE") or def_host_core

        args = [
            "wizza-hc", "--serve",
            "--pack", str(pack_dir),
            "--native", str(self.target_path),
        ]
        if not is_flash:
            proj_bin = pack_dir / "native_projections.bin"
            dense_gguf = proj_bin if proj_bin.is_file() else self.target_path
            args.extend(["--native-dense-gguf", str(dense_gguf)])
        if ple_path is not None:
            args.extend(["--ple-gguf", str(ple_path), "--ple-io", ple_io])
        if not prof_s:
            fam_dir_prof = _shared_assets(is_flash)
            for cand_prof in (
                self.target_path.parent / "expert-profile.bin",
                self.target_path.parent.parent / "expert-profile.bin",
                fam_dir_prof / "expert-profile.bin",
            ):
                if cand_prof.is_file():
                    prof_s = str(cand_prof.resolve())
                    break
        if prof_s:
            args.extend(["--expert-profile", prof_s])
        args.extend(["--expert-cache", "auto", "--pcie-frac", _env("WIZZA_PCIE_FRAC", "0")])

        df_p = Path(draft_pack).resolve() if (enable_draft and draft_pack and Path(draft_pack).is_file()) else None
        dv_p = Path(draft_vocab).resolve() if (draft_vocab and Path(draft_vocab).is_file()) else None
        if enable_draft and (df_p is None or dv_p is None):
            fam_dir = _shared_assets(is_flash)
            cand_df = fam_dir / "dflash2" / "dflash2-q4.pack"
            if df_p is None and cand_df.is_file():
                df_p = cand_df.resolve()
            if dv_p is None:
                for cand_dv in (fam_dir / "draft_vocab.bin", fam_dir / "mtp" / "draft_vocab.bin"):
                    if cand_dv.is_file():
                        dv_p = cand_dv.resolve()
                        break

        # IQ packs need two allocated verify rows even for a one-token step.
        # Select target-only when either sidecar is unavailable. No MTP,
        # neural or suffix proposals are permitted on this path.
        if df_p is None or dv_p is None:
            df_p = dv_p = None
            args.extend(["--spec", "2", "--suffix-draft", "0"])
        else:
            default_conf = (
                "0.35" if (is_flash and rtx_profile == "wide")
                else ("0.30" if is_flash else ("0.26" if micro_q4 else ("0.30" if (rtx_balanced and not rtx_micro) else "0.20")))
            )
            args.extend([
                "--draft", "dflash2",
                "--draft-model", str(df_p),
                "--draft-tap", "output" if is_flash else "block-input",
                "--draft-fallback", "none",
                "--spec", _env("WIZZA_SPEC", "8"),
                "--draft-cap", _env("WIZZA_DRAFT_CAP", "8"),
                "--draft-conf", _env("WIZZA_DRAFT_CONF", default_conf),
            ])
            if dv_p is not None:
                args.extend(["--mtp-draft-vocab", str(dv_p)])
            # This is target capacity. DFlash2 still predicts at most seven IDs.
            default_target_rows = "8" if vram_gib < 10.0 else "16"
            target_rows = int(_env("WIZZA_RTX_TARGET_ROWS", default_target_rows))
            if target_rows not in (8, 12, 16):
                raise ValueError("WIZZA_RTX_TARGET_ROWS must be 8, 12 or 16")
            sizes = {8: "8", 12: "12", 16: "12,16"}[target_rows]
            chain_max = "8" if target_rows == 16 else "4"
            args.extend(["--lookup-chain", _env("WIZZA_LOOKUP_CHAIN", chain_max), "--lookup-max-t", str(target_rows), "--lookup-sizes", sizes])

        if is_flash:
            pf_max = "auto:8192" if vram_gib < 11.0 else ("auto:24576" if vram_gib >= 23.0 else "auto:16384")
            args.extend(["--prefill", pf_max, "--kv", "int8"])
            if vram_gib < 40.0:
                kv_res = "8192" if vram_gib < 10.0 else ("65536" if vram_gib >= 22.0 else "16384")
                args.extend(["--kv-resident", str(min(int(kv_res), eff_ctx))])
            flash_res_default = "448" if vram_gib < 10.0 else ("704" if vram_gib <= 16.0 else "768")
            if micro_flash:
                flash_res_default = _env("WIZZA_MICRO_FLASH_RESERVE_MIB", "512")
            reserve_mib = _env("WIZZA_VRAM_RESERVE_MIB", flash_res_default)
            conv_mib = _env("WIZZA_CONV_CACHE_MIB", "512" if ram_gib < 20.0 else ("2048" if ram_gib >= 32.0 else "1024"))
            conv_free = _env("WIZZA_CONV_MIN_FREE_MIB", "2048" if ram_gib < 20.0 else ("6144" if ram_gib >= 32.0 else "4096"))
        else:
            pf_max = "auto:8192" if vram_gib < 11.0 else ("auto:32768" if vram_gib >= 23.0 else "auto:24576")
            args.extend(["--prefill", pf_max, "--kv", "int8", "--kv-grow"])
            reserve_default = "448" if vram_gib < 10.0 else ("640" if vram_gib <= 16.0 else "768")
            if micro_q4:
                reserve_default = _env("WIZZA_MICRO_Q4_RESERVE_MIB", "480")
            reserve_mib = _env("WIZZA_VRAM_RESERVE_MIB", reserve_default)
            conv_mib = _env("WIZZA_CONV_CACHE_MIB", "512" if ram_gib < 20.0 else ("6144" if ram_gib >= 32.0 else "2048"))
            conv_free = _env("WIZZA_CONV_MIN_FREE_MIB", "2048" if ram_gib < 20.0 else ("8192" if ram_gib >= 32.0 else "4096"))

        args.extend([
            "--max-context", str(eff_ctx),
            "--vram-reserve-mib", reserve_mib,
            "--conversation-cache-mib", conv_mib,
            "--conversation-cache-min-free-mib", conv_free,
            "--host-core", host_core,
            "--pool-workers", pool_workers,
        ])

        gpu_cc = _gpu_cc(_env("WIZZA_GPU_CC"))
        sm89_def = "1" if gpu_cc == 89 else "0"
        l2_pf_def = "1" if gpu_cc in (89, 90) else "0"
        gdn_tc_def = "1" if gpu_cc >= 80 else "0"
        if is_flash:
            env_defaults = {
                "WIZZA_SM89_PERF": sm89_def,
                "WIZZA_QFUSE": "0",
                "WIZZA_ROUTE_WIN": "1",
                "WIZZA_DF2_EARLY_LAUNCH": "1",
                "WIZZA_DF2_GEMM_TC": "1",
                "WIZZA_ADAPT_NOWAIT": "0",
                "WIZZA_SPEC_PROB": "1",
                "WIZZA_SPEC_PROB_GATE": "top",
                "WIZZA_VERIFY_ASYNC_LAUNCH": "1",
                "WIZZA_L2_PF": l2_pf_def,
                "WIZZA_SELECT_TWO_PASS": "1",
                "WIZZA_PF_HC_REGION": "1",
                "WIZZA_PREFILL_LEND_PCT": "95" if vram_gib < 10.0 else "90",
                "WIZZA_ROUTE_PRIOR": "2.2",
                "WIZZA_ROUTE_PRIOR_MIN_RANK": "2",
                "WIZZA_TOPP_ENERGY": "0.85",
                "WIZZA_TOPP_MIN_K": "3",
                "WIZZA_TOPP_COALESCE": "1",
                "WIZZA_ROUTE_TAIL_SKIP": "0",
                "WIZZA_GDN_TC": gdn_tc_def,
                "WIZZA_GDN_TC_NP": "1",
                "WIZZA_VERIFY_DEVICE_HITS": "1",
                "WIZZA_DF2_INDEXED_HEAD": "1",
                "WIZZA_DF2_CB_HOST": "1",
                "WIZZA_DF2_CB_PRUNED_VRAM": "1",
                "WIZZA_DF2_CTX_ROWS": "1024",
                "WIZZA_DF2_PHASE": "1",
                "WIZZA_MTP_PRIORITY": "1",
                "WIZZA_CHRONO_SUFFIX": "1",
                "WIZZA_Q_STREAM": "1",
                "WIZZA_PREFILL_WARM_CACHE": "1",
                "WIZZA_KV_EARLY_PF": "1",
                "WIZZA_WATCHDOG_S": "0",
            }
        else:
            env_defaults = {
                "WIZZA_SM89_PERF": sm89_def,
                "WIZZA_SPEC_COST": "0",
                "WIZZA_DF2_PHASE": "0",
                "WIZZA_DF2_CB_HOST": "1",
                "WIZZA_MTP_PRIORITY": "1",
                "WIZZA_CHRONO_SUFFIX": "1",
                "WIZZA_EMB_REUSE_ACCOUNT": "1",
                "WIZZA_MEGAKERNEL": "0",
                "WIZZA_DEV_HITS_OVERLAP": "0",
                "WIZZA_FUSE_WAIT": "0",
                "WIZZA_DRAFT_AUTO_LANG": "0",
                "WIZZA_DRAFT_KEEP": "0",
                "WIZZA_PLE_BG_WARM": "0" if ram_gib < 20.0 else "1",
                "WIZZA_HC_Q8": "1",
                "WIZZA_QFUSE": "0",
                "WIZZA_ROUTE_WIN": "1",
                "WIZZA_DF2_HEAD_Q4": "1",
                "WIZZA_DF2_INDEXED_HEAD": "1",
                "WIZZA_DF2_CB_PRUNED_VRAM": "1",
                "WIZZA_DF2_CTX_ROWS": "1024",
                "WIZZA_PREFILL_WARM_CACHE": "1",
                "WIZZA_KV_EARLY_PF": "1",
                "WIZZA_DF2_EARLY_LAUNCH": "1",
                "WIZZA_DF2_GEMM_TC": "1",
                "WIZZA_ADAPT_NOWAIT": "0",
                "WIZZA_VERIFY_ASYNC_LAUNCH": "1",
                "WIZZA_L2_PF": l2_pf_def,
                "WIZZA_SPEC_PROB": "1",
                "WIZZA_SPEC_PROB_GATE": "top",
                "WIZZA_SELECT_TWO_PASS": "1",
                "WIZZA_PF_FUSED": "1",
                "WIZZA_PF_FUSED_KQ": "1",
                "WIZZA_PF_HC_REGION": "1",
                "WIZZA_PREFILL_LEND_PCT": "95",
                "WIZZA_GDN_TC": gdn_tc_def,
                "WIZZA_GDN_TC_NP": "2",
                "WIZZA_VERIFY_DEVICE_HITS": "1",
                "WIZZA_CPU_IQ_ALL_EXACT1": "1",
                "WIZZA_PLE_HOT_CACHE": "1",
                "WIZZA_FAST_WARM_ADAPT": "1",
                "WIZZA_FUSED_PICK": "1",
                "WIZZA_MERGE_TAIL": "1",
                "WIZZA_COPY": "1",
                "WIZZA_ANCHORS": "1",
                "WIZZA_KDOWN": "1",
                "WIZZA_FUSE_HITS": "1",
                "WIZZA_LFUSE": "1",
                "WIZZA_QIL": "1",
                "WIZZA_KQ512_MIN": "2",
                "WIZZA_Q_STREAM": "1",
                "WIZZA_DF2_LOOKUP_SKIP": "8",
                "WIZZA_ROUTE_PRIOR": "0",
                "WIZZA_TOPP_ENERGY": "0",
                "WIZZA_TOPP_COALESCE": "0",
                "WIZZA_ROUTE_TAIL_SKIP": "0",
                "WIZZA_WATCHDOG_S": "0",
            }
        # Allow explicit caller/user WIZZA_* env overrides (especially during tuning & benchmarking).
        env_map = dict(env_defaults)
        if rtx_balanced:
            env_map.update(WIZZA_FUSE_WAIT="1", WIZZA_PREFILL_CPU_SHARE="0.62")
        if rtx_micro:
            # Default RTX-MICRO fast path. Keep caller and AutoTune overrides below.
            env_map.update(WIZZA_FUSE_HITS="1", WIZZA_VERIFY_ROW_BITS="1",
                           WIZZA_VERIFY_COLD_ONLY="1", WIZZA_VERIFY_EARLY_CPU="2",
                           WIZZA_V3_UNION="1", WIZZA_DF2_CHAIN_FULL="1",
                           WIZZA_V3_VERIFY_WINDOW="0" if is_flash else "1")
            if is_flash and ram_gib >= 60:
                env_map["WIZZA_PREFILL_CPU_SHARE"] = "auto"
        if rtx_flash:
            env_map.update(WIZZA_FUSE_WAIT="1")
            if gpu_cc >= 80:
                env_map["WIZZA_GDN_TC_NP"] = "2"
        for k, v in self._extra_env.items():
            if k.startswith(("WIZZA_", "CUDA_")):
                env_map[k] = v
        for k, v in os.environ.items():
            if k.startswith(("WIZZA_", "CUDA_")):
                env_map[k] = v

        if df_p is None:
            env_map.update(WIZZA_DRAFT_AUTO_LANG="0", WIZZA_CHRONO_SUFFIX="0",
                           WIZZA_SPEC_PROB="0", WIZZA_V3_VERIFY_WINDOW="0")
        Path(ldir_s).mkdir(parents=True, exist_ok=True)
        log_path = Path(ldir_s) / ("flashnext-hypercore.log" if is_flash else "qwen4-hypercore.log")
        self._hc_log_path = log_path
        c_argv = (c.c_char_p * len(args))(*[a.encode("utf-8") for a in args])
        env_items = [f"{k}={v}".encode("utf-8") for k, v in env_map.items()]
        c_envp = (c.c_char_p * (len(env_items) + 1))(*env_items, None)
        err_buf = c.create_string_buffer(1024)
        handle = self.lib.q4_hc_open(
            n_layers, len(args), c_argv, c_envp,
            str(log_path).encode("utf-8"), err_buf, len(err_buf),
        )
        if not handle:
            msg = err_buf.value.decode("utf-8", "replace")
            raise RuntimeError(f"HyperCore {n_layers}L open failed: {msg}")

        info = WizzaHcInfoStruct()
        status = self.lib.q4_hc_get_info(handle, c.byref(info))
        if status != 0 or info.n_layers != n_layers:
            self.lib.q4_hc_close(handle)
            raise RuntimeError(
                f"HyperCore geometry mismatch: expected {n_layers} layers, "
                f"reported {info.n_layers} (status {status})"
            )
        self._hc_active = True
        self._hc_handle = handle
        self._hc_info = info
        self._hc_last_done = None
        self._hc_env = env_map
        self.handle = handle
        self.exec_lib, self.exec_ctx = self.lib, handle
        self.pack_dir = pack_dir
        self.pack_active = True
        self.n_layers = int(info.n_layers)
        self.hidden_size = int(info.hidden_size or (2560 if is_flash else 2048))
        self.vocab_size = int(info.vocab_size or self.tok.vocab_size)
        self.n_experts = int(info.n_experts or (512 if is_flash else 256))
        self.n_used = int(info.n_expert_used or 8)
        self.max_context = int(info.max_context or eff_ctx)
        self.cache_slots = int(info.expert_slots or 0)
        self.kv_mode = info.kv_mode.decode("ascii", "replace") or "int8"
        self.peer_slots = 0
        self.tune_verify = False
        self._verify_history = {}
        self.family = "flashnext" if is_flash else "qwen4"
        self.expert_profile = prof_s or None
        self.has_draft = bool(df_p is not None and info.has_draft)
        self.draft_pack = str(df_p) if df_p else None
        self.max_draft = 7
        self.max_lookup = 15
        self._snap_tokens = [[], []]
        self._snap_next = [-1, -1]
        self._snap_lru = 0
        self._persist = None
        if self.has_draft and dv_p is not None:
            srv_dir = str(ROOT / "server")
            if srv_dir not in sys.path:
                sys.path.insert(0, srv_dir)
            try:
                from wizza_phases import CodeRows, language
                self.code_rows = CodeRows(self.tok, str(dv_p))
                self.code_language = language
            except Exception:
                pass
        self.prefilled = 0
        self.reused = 0
        self.ttft = 0.0
        self.finish = "stop"
        self.accepted = 0
        self.offered = 0
        self.prefill_batches = 0
        self.lookup_batches = self.lookup_offered = self.lookup_accepted = 0
        self.verify_batches = 0
        self.verify_seconds = self.draft_seconds = self.commit_seconds = 0.0
        self.active_width = 0
        self.boot_s = time.perf_counter() - t0
        return True

    def clear_cache(self) -> None:
        if getattr(self, "_hc_active", False) and self._hc_handle:
            rep = c.create_string_buffer(256)
            self.lib.q4_hc_command(self._hc_handle, b"CLEAR", rep, len(rep), 10000)

    def _tokens_hypercore(self, prompt_ids: list[int], params: dict[str, Any], max_tokens: int | None = None, cancel_ev=None):
        t_start = time.perf_counter()
        self._hc_progress = None
        self.prefilled = 0
        self.reused = 0
        self.ttft = 0.0
        self.finish = "stop"
        self.accepted = 0
        self.offered = 0
        self.prefill_batches = 1
        self.lookup_batches = self.lookup_offered = self.lookup_accepted = 0
        self.verify_batches = 0
        self.verify_seconds = self.draft_seconds = self.commit_seconds = 0.0
        self.active_width = 0
        self._hc_last_done = None

        no_reuse = bool(params.get("no_reuse")) or os.getenv("WIZZA_NO_PROMPT_REUSE") == "1"
        if no_reuse:
            self.clear_cache()

        limit = int(max_tokens) if (max_tokens and max_tokens > 0) else (self.max_context - len(prompt_ids) - 8)
        limit = max(1, min(limit, max(1, self.max_context - len(prompt_ids) - 8)))
        keys_str = _format_hc_sampling_keys(params)
        if no_reuse:
            keys_str += " ckpt=0"

        if self.has_draft and self.code_rows is not None and self.code_language is not None:
            recent = [t for t in prompt_ids[-8192:] if t not in self.tok.special_ids]
            tail_txt = self.tok.decode(recent)[-8192:]
            lang = self.code_language(tail_txt)
            if self._hc_env.get("WIZZA_DF2_PHASE", "1") != "0":
                if not params.get("direct_answer", False) and self.tok.id_think_close > 0:
                    keys_str += f" wz_end={int(self.tok.id_think_close)}"
                if lang:
                    keys_str += " wz_code=1"
            if lang and self._hc_env.get("WIZZA_DF2_CODE_ROWS", "1") != "0":
                crows = self.code_rows.select(tail_txt, lang)
                if crows:
                    keys_str += " wz_rows=" + ",".join(map(str, crows))

        ids_csv = ",".join(str(int(t)) for t in prompt_ids)
        gen_line = f"GEN {limit}{keys_str} {ids_csv}".encode("utf-8")
        err_buf = c.create_string_buffer(512)
        if self.lib.q4_hc_start_request(self._hc_handle, gen_line, err_buf, len(err_buf)) != 0:
            raise RuntimeError(f"HyperCore start failed: {err_buf.value.decode('utf-8', 'replace')}")

        tok_buf = (c.c_int32 * 128)()
        done_st = WizzaHcDoneStruct()
        cancel_sent = False
        first_seen = False
        emitted = 0
        stop_ids = self.tok.stop_ids
        try:
            while True:
                if cancel_ev is not None and cancel_ev.is_set() and not cancel_sent:
                    self.lib.q4_hc_cancel(self._hc_handle)
                    cancel_sent = True
                got = self.lib.q4_hc_poll_tokens(self._hc_handle, tok_buf, 128, c.byref(done_st), 50)
                if got < 0:
                    raise RuntimeError("HyperCore poll failed")
                # Never publish the mutable buffer passed to the next native poll.
                # PP counts absolute prompt positions, DONE reports only newly read rows.
                self.prefilled = len(prompt_ids) if got or done_st.state == 1 else min(
                    len(prompt_ids), max(self.prefilled, done_st.reused, done_st.prompt_read))
                self.reused = int(done_st.reused)
                self._hc_progress = WizzaHcDoneStruct.from_buffer_copy(done_st)
                for i in range(got):
                    tid = int(tok_buf[i])
                    if not first_seen:
                        first_seen = True
                        self.ttft = time.perf_counter() - t_start
                    if tid in stop_ids:
                        self.finish = "stop"
                        if not cancel_sent:
                            self.lib.q4_hc_cancel(self._hc_handle)
                            cancel_sent = True
                        return
                    yield tid
                    emitted += 1
                    if emitted >= limit:
                        self.finish = "length"
                        return
                if done_st.state != 0:
                    if done_st.state < 0:
                        msg = done_st.error.decode("utf-8", "replace") or "HyperCore request failed"
                        raise RuntimeError(msg)
                    break
        finally:
            if done_st.state == 0 and self._hc_handle:
                if not cancel_sent:
                    self.lib.q4_hc_cancel(self._hc_handle)
                drain_end = time.perf_counter() + 10.0
                while done_st.state == 0 and time.perf_counter() < drain_end:
                    self.lib.q4_hc_poll_tokens(self._hc_handle, tok_buf, 128, c.byref(done_st), 20)
            self._hc_last_done = done_st
            self._hc_progress = None
            self.reused = int(done_st.reused)
            self.accepted = int(done_st.draft_accepted)
            self.offered = int(done_st.draft_offered)
            self.lookup_accepted = int(done_st.chain_accepted + done_st.sfx_accepted)
            self.lookup_offered = int(done_st.chain_offered + done_st.sfx_offered)
            self.verify_batches = int(done_st.decode_windows)
            self.verify_seconds = float(done_st.decode_ms) / 1000.0 if done_st.decode_ms > 0 else 0.0
            if done_st.finish:
                self.finish = done_st.finish.decode("ascii", "replace") or self.finish
            if done_st.prompt_ms > 0 and not first_seen:
                self.ttft = float(done_st.prompt_ms) / 1000.0
            if self.verify_batches > 0:
                self.active_width = min(self.max_draft, max(0, int(round(self.offered / self.verify_batches))))

    def window_stats(self):
        # Timings end at the existing synchronous ABI boundaries. No extra
        # device fences or callbacks, and no time spent yielding to clients.
        n = self.verify_batches
        return dict(
            lookup_batches=self.lookup_batches,
            lookup_accepted=self.lookup_accepted,
            lookup_offered=self.lookup_offered,
            target_verify_ms=round(1000 * self.verify_seconds / n, 3) if n else None,
            draft_propose_ms=round(1000 * self.draft_seconds / n, 3) if n else None,
            verify_commit_ms=round(1000 * self.commit_seconds / n, 3) if n else None,
            tokens_per_verify=round(1 + self.accepted / n, 3) if n else None,
        )

    def cache_layout(self):
        if getattr(self, "_hc_active", False):
            return dict(
                expert_cache_slots=self.cache_slots,
                expert_slots_active=self.cache_slots,
                expert_slots_fixed=self.cache_slots,
                expert_slots_elastic=0,
            )
        if not hasattr(self.lib, "q4_cache_layout"):
            return {}
        fixed, used = c.c_int(), c.c_int()
        slots = self.lib.q4_cache_layout(self.handle, c.byref(fixed), c.byref(used))
        return dict(expert_cache_slots=slots, expert_slots_active=used.value,
                    expert_slots_fixed=fixed.value, expert_slots_elastic=slots-fixed.value)

    def telemetry(self) -> dict[str, int]:
        if getattr(self, "_hc_active", False):
            d = self._hc_progress or self._hc_last_done
            hits = int(d.expert_hits) if d else 0
            look = int(d.expert_lookups) if d else 0
            misses = max(0, look - hits)
            return {
                "requested_context": self.max_context,
                "allocated_context": self.max_context,
                "used_context": min(self.max_context, self.prefilled + (int(d.produced) if d else 0)),
                "draft_window_active": int(self.active_width),
                "prefix_reused_tokens": int(self.reused),
                "expert_local_hits": hits,
                "expert_remote_hits": 0,
                "expert_misses": misses,
                "expert_cpu_offloads": int(d.expert_offloads) if d else misses,
                "staged_host_bytes": 0,
                "draft_offered": int(d.draft_offered) if d else 0,
                "draft_accepted": int(d.draft_accepted) if d else 0,
                "peer_faults": 0,
            }
        st = WizzaTelemetryStruct()
        st.struct_size = c.sizeof(WizzaTelemetryStruct)
        if self.handle and self.lib.q4_telemetry(self.handle, c.byref(st)) == 0:
            return {
                "requested_context": int(st.context_requested),
                "allocated_context": int(st.context_allocated),
                "used_context": int(st.context_used),
                "draft_window_active": int(st.draft_window_active),
                "prefix_reused_tokens": int(st.prefix_reused_tokens),
                "expert_local_hits": int(st.expert_local_hits),
                "expert_remote_hits": int(st.expert_peer_hits),
                "expert_misses": int(st.expert_misses),
                "expert_cpu_offloads": int(st.expert_cpu_offloads),
                "staged_host_bytes": int(st.staged_host_bytes),
                "draft_offered": int(st.draft_offered),
                "draft_accepted": int(st.draft_accepted),
                "peer_faults": 0,
            }
        return {}

    def _sample_row(self, row_idx: int, greedy_tok: int, params: dict[str, Any], seen: dict[int, int], rng) -> int:
        temp = float(params.get("temperature", 0.0) or 0.0)
        rep = float(params.get("repetition_penalty", params.get("repeat_penalty", 1.0)) or 1.0)
        pres = float(params.get("presence_penalty", 0.0) or 0.0)
        freq = float(params.get("frequency_penalty", 0.0) or 0.0)
        top_k = int(params.get("top_k", 0) or 0)
        top_p = float(params.get("top_p", 1.0) if params.get("top_p") is not None else 1.0)
        min_p = float(params.get("min_p", 0.0) or 0.0)
        if temp <= 1e-6 and rep == 1.0 and pres == 0.0 and freq == 0.0:
            return int(greedy_tok)
        # Fast GPU Top-64 path (0.04ms, 512 bytes D2H) — exact for top_k in 1..64 OR when min_p prunes rank > 64!
        if rep == 1.0 and pres == 0.0 and freq == 0.0:
            req_k = top_k if (0 < top_k <= 64) else 64
            kk = self.lib.q4_top_k(
                self.handle, int(row_idx), req_k,
                self._topk_ids[0].ctypes.data_as(c.POINTER(c.c_int)),
                self._topk_vals[0].ctypes.data_as(c.POINTER(c.c_float)),
            )
            if kk > 0:
                short_vals = self._topk_vals[0, :kk]
                short_exact = (0 < top_k <= 64) or (
                    min_p > 0.0 and kk >= 64
                    and math.exp(float(short_vals[kk - 1] - short_vals[0]) / temp) < min_p
                )
                if short_exact:
                    c_idx, probs = _filter_shortlist_probs(
                        self._topk_ids[0, :kk], short_vals,
                        temperature=temp, top_k=top_k, top_p=top_p, min_p=min_p,
                    )
                    return int(c_idx[int(rng.choice(probs.shape[0], p=probs))])
        self.lib.q4_logits(self.handle, int(row_idx), self._logits_buf.ctypes.data_as(c.POINTER(c.c_float)), self.vocab_size)
        return _sample_from_logits(
            self._logits_buf,
            temperature=temp,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            repeat_penalty=rep,
            presence_penalty=pres,
            frequency_penalty=freq,
            seen_counts=seen,
            rng=rng,
        )

    def tokens(self, prompt_ids: list[int], params: dict[str, Any], max_tokens: int | None = None, cancel_ev=None):
        """Yield generated token IDs with exact 2-slot Prefix Snapshot Reuse & Official sampling."""
        if getattr(self, "_hc_active", False):
            yield from self._tokens_hypercore(prompt_ids, params, max_tokens, cancel_ev)
            return
        if getattr(self,"_multiplexing",False):
            raise RuntimeError("Decoder is running a continuous batch")
        # Continuous lanes can be created without the single-session constructor.
        # Bind once per generator so its library and model handle stay paired.
        ops = getattr(self, "exec_lib", self.lib)
        ctx = getattr(self, "exec_ctx", self.handle)
        t_start = time.perf_counter()
        self.prefilled = len(prompt_ids)
        self.reused = 0
        self.finish = "stop"
        self.accepted = 0
        self.offered = 0
        self.prefill_batches = 0
        self.lookup_batches = self.lookup_offered = self.lookup_accepted = 0
        self.verify_batches = 0
        self.verify_seconds = self.draft_seconds = self.commit_seconds = 0.0
        self.active_width = 0

        seed = params.get("seed")
        rng = np.random.default_rng(int(seed)) if seed is not None else np.random.default_rng()
        seen: dict[int, int] = {}

        # 1. Prefix Snapshot Reuse check (exact token prefix match across 2 slots!)
        if getattr(self,"_persist",None) and not self._snap_lru:
            from qwen4_prefix import CACHE_ERRORS
            try:
                if self._persist.restore(self,prompt_ids,0):
                    self._snap_lru=1
            except CACHE_ERRORS:
                pass
        best_slot = -1
        best_len = 0
        for s in (0, 1):
            stoks = self._snap_tokens[s]
            if stoks and len(stoks) < len(prompt_ids) and prompt_ids[:len(stoks)] == stoks:
                if len(stoks) > best_len:
                    best_len = len(stoks)
                    best_slot = s

        if best_slot >= 0 and self.lib.q4_snap_restore(self.handle, best_slot) == 0:
            self.reused = best_len
            tail = prompt_ids[best_len:]
        else:
            self.lib.q4_reset(self.handle)
            tail = prompt_ids

        self.dynamic_rows = 0
        if self.has_draft and hasattr(self.lib,"q4_begin_rows"):
            recent = [t for t in prompt_ids[-8192:] if t not in self.tok.special_ids]
            code = ()
            if self.code_rows is not None:
                text = self.tok.decode(recent)[-8192:]
                code = self.code_rows.select(text, self.code_language(text))
            self.dynamic_rows = self.lib.q4_begin_rows(self.handle,
                (c.c_int*len(recent))(*recent),len(recent),(c.c_int*len(code))(*code),len(code))
            if self.dynamic_rows < 0:
                raise RuntimeError("Invalid draft vocabulary")
        # 2. Prefill uncached prompt tokens
        gpu_penalties = False
        if hasattr(self.lib, "q4_prepare_sampling"):
            k = int(params.get("top_k", 0) or 0)
            sampled = float(params.get("temperature", 0) or 0) > 1e-6
            rep = float(params.get("repetition_penalty", params.get("repeat_penalty", 1.0)) or 1.0)
            pres = float(params.get("presence_penalty", 0) or 0)
            freq = float(params.get("frequency_penalty", 0) or 0)
            short = (k if 0 < k <= 64 else 64) if sampled else 0
            penalized = rep != 1.0 or pres != 0.0 or freq != 0.0
            gpu_penalties = bool(penalized and (short or not sampled) and rep > 0)
            if self.lib.q4_prepare_sampling(self.handle, short, int(gpu_penalties)) != 0:
                raise RuntimeError("Could not initialize target sampling")
        arr = (c.c_int * len(tail))(*tail)
        greedy0 = ops.q4_prefill(ctx, arr, len(tail))
        if greedy0 < 0:
            raise RuntimeError(f"q4_prefill failed: {self.lib.q4_last_error()}")
        self.prefill_batches = (len(tail) + 7) // 8

        # Save snapshot right after prompt prefill into rotating slot (if prompt >= 16 tokens)
        if len(prompt_ids) >= 16 and not getattr(self,"_batch_lane",False):
            slot = self._snap_lru & 1
            self._snap_lru += 1
            self._snap_tokens[slot] = []
            if self.lib.q4_snap_save(self.handle, slot) == 0:
                self._snap_tokens[slot] = list(prompt_ids)
                self._snap_next[slot] = greedy0

        tok = self._sample_row(0, greedy0, params, seen, rng)
        self.ttft = time.perf_counter() - t_start

        limit = max_tokens if (max_tokens and max_tokens > 0) else (self.max_context - len(prompt_ids))
        limit = max(1, min(int(limit), self.max_context - len(prompt_ids)))

        temp = float(params.get("temperature", 0.0) or 0.0)
        rep = float(params.get("repetition_penalty", params.get("repeat_penalty", 1.0)) or 1.0)
        pres = float(params.get("presence_penalty", 0.0) or 0.0)
        freq = float(params.get("frequency_penalty", 0.0) or 0.0)
        top_k = int(params.get("top_k", 0) or 0)
        top_p = float(params.get("top_p", 1.0) if params.get("top_p") is not None else 1.0)
        min_p = float(params.get("min_p", 0.0) or 0.0)
        penalized = (rep != 1.0 or pres != 0.0 or freq != 0.0)
        has_batch_pen = hasattr(self.lib, "q4_adjust_logits_batch") and hasattr(self.lib, "q4_commit_counts")
        spec_penalties = bool(penalized and gpu_penalties and has_batch_pen)
        is_greedy = (temp <= 1e-6 and (not penalized or spec_penalties))
        is_lossless_sampled = (temp > 1e-6 and (not penalized or spec_penalties))
        use_spec = self.has_draft and (is_greedy or is_lossless_sampled)
        # Core v3: Enable zero-overhead C++ Philox Coupled Rejection Sampling by default
        # whenever the native runtime exports propose_v2/reject_v2 (opt-out: WIZZA_Q4_SAMPLE_V2=0).
        sample_v2 = (use_spec and is_lossless_sampled and hasattr(ops, "reject_v2")
                     and hasattr(ops, "propose_v2") and os.getenv("WIZZA_Q4_SAMPLE_V2", "1") != "0")
        self.sampled_windows_v2 = 0
        if sample_v2:
            sample_key = int(seed) if seed is not None else int.from_bytes(os.urandom(8), "little")
            q_mass = (c.c_double * (7 * 16))()
            answer = c.c_int()
            ip, fp = c.POINTER(c.c_int), c.POINTER(c.c_float)
        self.verify_tuner = None
        if use_spec and getattr(self, "tune_verify", False):
            if hasattr(self.lib, "q4_cache_layout"):
                size_class = max(0, (max(1, len(prompt_ids)) - 1).bit_length() - 10)
                key = (size_class, is_greedy, top_k, temp, top_p, min_p)
                history = self._verify_history
                self.verify_tuner = DecodeRace(
                    self.max_draft, hasattr(self.lib, "q4_draft_propose_adaptive"),
                    is_lossless_sampled and hasattr(self.lib, "q4_proposal_rows"),
                    previous=history.get(key),
                    cost_probe=hasattr(self.lib, "q4_sample_window") and
                    os.getenv("WIZZA_Q4_COST_PROBE", "1") != "0")
                if key not in history and len(history) >= 16:
                    del history[next(iter(history))]
                history[key] = self.verify_tuner
            elif is_greedy:
                from wizza_host_policy import VerifyTuner
                self.verify_tuner = VerifyTuner(self.max_draft)
        spec_rounds = 0
        spec_acc_total = 0

        emitted = 0
        draft_buf = (c.c_int * 16)()
        q_ids = np.empty((7, 16), dtype=np.int32)
        q_scores = np.empty((7, 16), dtype=np.float32)
        in_buf = (c.c_int * 16)()
        out_buf = (c.c_int * 16)()

        max_lookup = getattr(self, "max_lookup", self.max_draft)
        lookup16_on = (max_lookup > 7 and os.getenv("WIZZA_Q4_LOOKUP16", "1") != "0")
        lookup_min_greedy = int(os.getenv("WIZZA_Q4_LOOKUP_MIN", "4"))
        lookup_min_sample = int(os.getenv("WIZZA_Q4_LOOKUP_MIN_SAMPLE", "5"))
        lookup = (VerifiedLookup() if use_spec and not penalized
                  and hasattr(self.lib, "q4_step_verify_lookup")
                  and os.getenv("WIZZA_Q4_LOOKUP", "1") != "0" else None)
        # Retain the sampler and penalty path verbatim. An older DLL remains usable.
        use_greedy16 = bool(lookup16_on and hasattr(self.lib, "q4_greedy_run16"))
        native = (use_spec and is_greedy and not penalized
                  and (use_greedy16 or hasattr(self.lib, "q4_greedy_run"))
                  and os.getenv("WIZZA_Q4_NATIVE_LOOP", "1") != "0")
        burst = (native and lookup is not None and not use_greedy16 and hasattr(ops, "sequence")
                 and not getattr(self, "_batch_lane", False)
                 and os.getenv("WIZZA_NATIVE_BURST", "1") != "0")
        if burst:
            if ops.reset_history(ctx):
                raise RuntimeError("Native suffix state unavailable")
            lookup = None
            sources = (c.c_int * 4)()
        self.gpu_windows = 0
        use_sample16 = bool(lookup16_on and hasattr(self.lib, "q4_sample_window16"))
        device_sampling = bool(sample_v2 and 0 <= top_k <= 64 and not penalized
            and (use_sample16 or hasattr(self.lib, "q4_sample_window")) and hasattr(ops,"q4_draft_propose_adaptive")
            and os.getenv("WIZZA_Q4_GPU_SAMPLE", "1") != "0")
        if device_sampling:
            vp, ci, cd = c.c_void_p, c.c_int, c.c_double
            sample_window = self.lib.q4_sample_window16 if use_sample16 else self.lib.q4_sample_window
            sample_window.argtypes = [vp]*5 + [c.c_uint64]*2 + [ci]*4 + [ip,ci,ci,cd,cd,cd,ip,ci,ip,c.POINTER(cd)]
            sample_window.restype = ci
        self.native_sample_calls = 0
        use_seq16 = bool(use_sample16 and hasattr(self.lib, "q4_sample_sequence16"))
        seq = (device_sampling and lookup is not None
               and (use_seq16 or hasattr(self.lib, "q4_sample_sequence"))
               and hasattr(ops,"q4_step_verify_lookup") and not getattr(self,"_batch_lane",False)
               and os.getenv("WIZZA_NATIVE_BURST", "1") != "0"
               and os.getenv("WIZZA_Q4_NATIVE_LOOP","1") != "0")
        if seq:
            begin = self.lib.q4_sample_begin
            begin.argtypes = [vp,ip,ci]
            direct_history = self.lib.q4_sample_direct
            direct_history.argtypes = [vp,ci]
            sequence = self.lib.q4_sample_sequence16 if use_seq16 else self.lib.q4_sample_sequence
            sequence.argtypes = ([vp]*6 + [c.c_uint64]*2 + [ci]*5 + [cd]*3
                                 + [ip,ci,ci,ci,ip,c.POINTER(cd),ip])
            sequence.restype = ci
            seed_ids = np.ascontiguousarray(prompt_ids, dtype=np.int32)
            if begin(self.handle,seed_ids.ctypes.data_as(ip),len(seed_ids)) == 0:
                sources = (ci * 4)()
                lookup = None
            else:
                seq = False
                use_seq16 = False
        if lookup is not None:
            lookup.seed_prompt(prompt_ids)
        row_stride = 18 if (use_greedy16 or use_sample16 or use_seq16) else 10
        if native or device_sampling:
            stops = (c.c_int * len(self.tok.stop_ids))(*self.tok.stop_ids)
            result = (c.c_int * 80)()
            timing = (c.c_double * 12)()
        try:
          while emitted < limit:
            if cancel_ev is not None and cancel_ev.is_set():
                self.finish = "cancelled"
                return
            if tok in self.tok.stop_ids:
                self.finish = "stop"
                return
            yield tok
            seen[tok] = seen.get(tok, 0) + 1
            emitted += 1
            if emitted >= limit:
                self.finish = "length"
                return

            if lookup is not None:
                lookup.append(tok)
            tuner = self.verify_tuner
            width = tuner.width if tuner else self.max_draft
            if use_spec and width > 0 and (limit - emitted) >= 2:
                started = time.perf_counter()
                requested = min(width, limit - emitted - 1)
                lookup_req = min(max_lookup if lookup16_on else width, limit - emitted - 1)
                if lookup16_on and hasattr(self.lib, "q4_lookup_cap"):
                    lookup_req = max(requested, int(self.lib.q4_lookup_cap(self.handle, lookup_req)))
                policy = getattr(tuner, "policy", None)
                coupled_sampled = (policy == "sampled") or (
                    policy is None and is_lossless_sampled and hasattr(self.lib, "q4_proposal_rows")
                    and os.getenv("WIZZA_Q4_COUPLED_SAMPLE", "1") != "0"
                )
                adaptive = (policy in ("confidence", "sampled")) or (
                    coupled_sampled and hasattr(ops, "q4_draft_propose_adaptive")
                )
                chained_lookup = False
                repeat = lookup.candidate(lookup_req, min_req=lookup_min_sample if is_lossless_sampled else lookup_min_greedy) if lookup is not None else ()
                native_round = bool(native and not (use_greedy16 and lookup is not None and not repeat))
                if seq:
                    stable = not tuner or getattr(tuner, "stage", "") == "settled"
                    average = ((self.draft_seconds+self.verify_seconds+self.commit_seconds)
                               / max(1,self.verify_batches))
                    rounds = 2 if stable and spec_rounds >= 10 and average < .045 else 1
                    seq_req = lookup_req if use_seq16 else requested
                    ran = sequence(self.handle,ctx,ops.q4_draft_propose_adaptive,
                        ops.q4_step_verify,ops.q4_step_verify_lookup,ops.q4_verify_commit,
                        sample_key,emitted,tok,seq_req,int(adaptive),int(coupled_sampled),
                        top_k,temp,top_p,min_p,stops,len(stops),limit-emitted,rounds,
                        result,timing,sources)
                    if ran < 0:
                        raise RuntimeError(f"Native sampled sequence failed ({ran})")
                    self.native_sample_calls += 1
                    self.gpu_windows += ran
                    self.sampled_windows_v2 += ran
                    n_d = 0
                elif device_sampling:
                    win_req = (lookup_req if use_sample16 else requested) if repeat else requested
                    if repeat:
                        draft_buf[:len(repeat)] = repeat
                    ran = sample_window(self.handle, ctx, ops.q4_draft_propose_adaptive,
                        ops.q4_step_verify_lookup if repeat else ops.q4_step_verify, ops.q4_verify_commit,
                        sample_key, emitted, tok, win_req, int(adaptive), int(coupled_sampled),
                        draft_buf, len(repeat), top_k, temp, top_p, min_p, stops, len(stops), result, timing)
                    if ran < 0:
                        raise RuntimeError(f"Native sample window failed ({ran}): {self.lib.q4_last_error()}")
                    self.gpu_windows += ran
                    self.sampled_windows_v2 += ran
                    n_d = 0
                elif burst:
                    # Keep calibration and trial windows single-round. Limit
                    # streaming latency with a measured two-round budget.
                    stable = not tuner or getattr(tuner, "stage", "") == "settled"
                    average = ((self.draft_seconds + self.verify_seconds + self.commit_seconds)
                               / max(1, self.verify_batches))
                    rounds = 2 if stable and spec_rounds >= 10 and average < .045 else 1
                    ran = ops.sequence(ctx, tok, requested, int(adaptive), stops, len(stops),
                                       limit-emitted, rounds, result, timing, sources)
                    if ran < 0:
                        raise RuntimeError(f"Native sequence failed ({ran})")
                    if cancel_ev is not None and cancel_ev.is_set():
                        self.finish = "cancelled"
                        return
                    n_d = 0
                elif native_round:
                    if repeat:
                        draft_buf[:len(repeat)] = repeat
                    rounds = 1 if (cancel_ev is not None or lookup is not None or tuner is not None
                                   or spec_rounds < 10) else 4
                    if use_greedy16:
                        ran = self.lib.q4_greedy_run16(ctx, tok, lookup_req if repeat else requested, int(adaptive),
                            draft_buf, len(repeat), stops, len(stops), limit-emitted, rounds, result, timing)
                    else:
                        ran = ops.q4_greedy_run(ctx, tok, requested, int(adaptive),
                            draft_buf, len(repeat), stops, len(stops), limit-emitted, rounds, result, timing)
                    if ran < 0:
                        raise RuntimeError(f"Native greedy verification {ran}: {self.lib.q4_last_error()}")
                    n_d = 0
                elif repeat:
                    n_d = len(repeat)
                    draft_buf[:n_d] = repeat
                elif adaptive:
                    conf_floor = 0.22 if coupled_sampled else 0.25
                    n_d = ops.q4_draft_propose_adaptive(ctx, tok, requested, draft_buf, conf_floor)
                else:
                    n_d = ops.q4_draft_propose(ctx, tok, requested, draft_buf)
                if n_d < 0 or n_d > max(requested, lookup_req):
                    raise RuntimeError(f"Draft failed: {self.lib.q4_last_error()}")
                if not native_round and not device_sampling and n_d > 0:
                    proposals = None
                    proposed_count = 0
                    if coupled_sampled and not repeat:
                        rows = self.lib.q4_proposal_rows(self.handle,
                            q_ids.ctypes.data_as(c.POINTER(c.c_int)),
                            q_scores.ctypes.data_as(c.POINTER(c.c_float)))
                        if rows == n_d and np.isfinite(q_scores[:rows]).all():
                            if sample_v2:
                                rc = ops.propose_v2(sample_key, emitted, rows, 16, temp,
                                                    q_ids.ctypes.data_as(ip), q_scores.ctypes.data_as(fp),
                                                    draft_buf, q_mass)
                                if rc != rows:
                                    raise RuntimeError(f"Invalid draft probabilities ({rc})")
                                proposed_count = 16
                            else:
                                proposals = _draw_proposals(q_ids[:rows], q_scores[:rows], temp, rng)
                                for i, (token, _) in enumerate(proposals):
                                    draft_buf[i] = token
                    # Lookup-Chaining on Greedy: extend DFlash2 proposals up to EcoSpec `lookup_req` (<=15)!
                    if is_greedy and not repeat and lookup is not None and 0 < n_d < lookup_req:
                        chained = lookup.propose_after([int(draft_buf[i]) for i in range(n_d)], lookup_req - n_d)
                        if chained:
                            for ci, ct in enumerate(chained):
                                draft_buf[n_d + ci] = ct
                            n_d += len(chained)
                            chained_lookup = True
                    in_buf[0] = tok
                    for i in range(n_d):
                        in_buf[i + 1] = draft_buf[i]
                    M = 1 + n_d
                    self.active_width = n_d
                    verify_start = time.perf_counter()
                    verify = ops.q4_step_verify_lookup if (repeat or chained_lookup) else ops.q4_step_verify
                    r = verify(ctx, in_buf, M, out_buf)
                    if r != M:
                        raise RuntimeError(f"q4_step_verify failed: {self.lib.q4_last_error()}")
                    verify_end = time.perf_counter()

                    if spec_penalties:
                        if self.lib.q4_adjust_logits_batch(self.handle, in_buf, M, rep, pres, freq) != 0:
                            raise RuntimeError("Could not adjust speculative batch penalties")
                    if is_greedy:
                        if spec_penalties:
                            kk = self.lib.q4_top_k_batch(
                                self.handle, M, 1,
                                self._topk_ids.ctypes.data_as(c.POINTER(c.c_int)),
                                self._topk_vals.ctypes.data_as(c.POINTER(c.c_float)),
                            )
                            if kk != 1:
                                raise RuntimeError("Incomplete penalized greedy shortlist")
                            g_ids = self._topk_ids.ravel()[:M]
                            for i in range(M):
                                out_buf[i] = int(g_ids[i])
                        acc = 0
                        for i in range(n_d):
                            if out_buf[i] == draft_buf[i]:
                                acc += 1
                            else:
                                break
                        next_tok = int(out_buf[acc])
                    else:
                        # Exact lossless speculative rejection sampling (100% identical to target Official distribution,
                        # including top_k == 0 and top_k > 64!).
                        req_k = top_k if (0 < top_k <= 64) else 64
                        kk = self.lib.q4_top_k_batch(
                            self.handle, M, req_k,
                            self._topk_ids.ctypes.data_as(c.POINTER(c.c_int)),
                            self._topk_vals.ctypes.data_as(c.POINTER(c.c_float)),
                        )
                        acc = 0
                        next_tok = int(out_buf[0])
                        if kk != req_k:
                            raise RuntimeError("Incomplete target shortlist")
                        # Native ABI packs rows with stride K, even for a larger backing buffer.
                        ids = self._topk_ids.ravel()[:M*kk].reshape(M, kk)
                        scores = self._topk_vals.ravel()[:M*kk].reshape(M, kk)
                        short_exact = (0 < top_k <= 64) or (
                            min_p > 0.0 and kk >= 64
                            and bool(np.all(np.exp((scores[:, -1] - scores[:, 0]) / float(temp)) < float(min_p)))
                        )
                        if sample_v2 and short_exact:
                            target_ids, target_probs = _window_probabilities(ids, scores, temp, top_p, min_p)
                            acc = ops.reject_v2(sample_key, emitted, n_d, kk, draft_buf,
                                                target_ids.ctypes.data_as(ip), target_probs.ctypes.data_as(fp),
                                                proposed_count, q_ids.ctypes.data_as(ip), q_mass, c.byref(answer))
                            if not 0 <= acc <= n_d:
                                raise RuntimeError(f"Invalid speculative residual ({acc})")
                            next_tok = answer.value
                            self.sampled_windows_v2 += 1
                        else:
                            # Exact per-row rejection sampling: uses top-64 when provably exact for that row,
                            # otherwise lazily reads full vocab logits for exact support (handles top_k=0, min_p=0!).
                            def _row_dist(row_i: int):
                                sv = scores[row_i]
                                if (0 < top_k <= 64) or (
                                    min_p > 0.0 and kk >= 64
                                    and math.exp(float(sv[-1] - sv[0]) / float(temp)) < float(min_p)
                                ):
                                    return _filter_shortlist_probs(
                                        ids[row_i], sv,
                                        temperature=temp, top_k=top_k, top_p=top_p, min_p=min_p,
                                    )
                                self.lib.q4_logits(
                                    self.handle, int(row_i),
                                    self._logits_buf.ctypes.data_as(c.POINTER(c.c_float)),
                                    self.vocab_size,
                                )
                                return _full_vocab_probs(
                                    self._logits_buf,
                                    temperature=temp, top_k=top_k, top_p=top_p, min_p=min_p,
                                )

                            if proposals is None and coupled_sampled and proposed_count > 0:
                                # Reconstruct per-row draft law from q_ids/q_mass populated by propose_v2!
                                q_m = np.ctypeslib.as_array(q_mass).reshape(7, 16)
                                proposals = []
                                for ri in range(n_d):
                                    law_i: dict[int, float] = {}
                                    for tj in range(proposed_count):
                                        tid = int(q_ids[ri, tj])
                                        pm = float(q_m[ri, tj])
                                        if pm > 0.0:
                                            law_i[tid] = law_i.get(tid, 0.0) + pm
                                    proposals.append((int(draft_buf[ri]), law_i))
                            rejected = False
                            for i in range(n_d):
                                c_idx, probs = _row_dist(i)
                                dt = int(draft_buf[i])
                                law = proposals[i][1] if proposals else {dt: 1.}
                                prob, residual = _acceptance(c_idx, probs, dt, law)
                                if rng.random() < prob:
                                    acc += 1
                                else:
                                    mass = residual.sum()
                                    if not mass > 0:
                                        raise RuntimeError("Invalid speculative residual")
                                    next_tok = int(rng.choice(c_idx, p=residual/mass))
                                    rejected = True
                                    break
                            if not rejected:
                                # All n_d draft tokens accepted -> sample bonus token from row n_d!
                                c_idx, probs = _row_dist(n_d)
                                next_tok = int(c_idx[int(rng.choice(probs.shape[0], p=probs))])

                    # A verified window may extend past EOS. Only the anchor
                    # and visible pre-EOS prefix belong to the live state.
                    for i in range(acc):
                        if draft_buf[i] in self.tok.stop_ids:
                            next_tok = int(draft_buf[i])
                            acc = i
                            break
                    commit_start = time.perf_counter()
                    if spec_penalties:
                        if self.lib.q4_commit_counts(self.handle, in_buf, 1 + acc) != 0:
                            raise RuntimeError("Could not commit penalty counts")
                    if ops.q4_verify_commit(ctx, 1 + acc) != 0:
                        raise RuntimeError("Target commit failed")
                    self.draft_seconds += verify_start - started
                    self.verify_seconds += verify_end - verify_start
                    self.commit_seconds += time.perf_counter() - commit_start
                completed = ran if native_round or device_sampling else int(n_d > 0)
                for j in range(completed):
                    if native_round or device_sampling:
                        if j:
                            if cancel_ev is not None and cancel_ev.is_set():
                                self.finish = "cancelled"
                                return
                            yield tok
                            seen[tok] = seen.get(tok, 0) + 1
                            emitted += 1
                        n_d, acc, next_tok = result[j*row_stride:j*row_stride+3]
                        draft_buf[:acc] = result[j*row_stride+3:j*row_stride+3+acc]
                        self.active_width = n_d
                        self.draft_seconds += timing[j*3]
                        self.verify_seconds += timing[j*3+1]
                        self.commit_seconds += timing[j*3+2]
                    self.verify_batches += 1
                    self.offered += n_d
                    self.accepted += acc
                    spec_rounds += 1
                    spec_acc_total += acc
                    if repeat or chained_lookup or ((burst or seq) and sources[j]):
                        self.lookup_batches += 1
                        self.lookup_offered += n_d
                        self.lookup_accepted += acc
                        if lookup is not None:
                            lookup.result(acc, n_d)
                    elif tuner and requested == width and (adaptive or n_d == width):
                        elapsed = sum(timing[j*3:j*3+3]) if (burst or device_sampling) else time.perf_counter() - started
                        if isinstance(tuner, DecodeRace):
                            tuner.record(acc, elapsed, n_d)
                        else:
                            tuner.record(acc, elapsed)
                    # Adaptive circuit-breaker: disable speculative verify if acceptance too low
                    if not isinstance(tuner, DecodeRace) and spec_rounds == 10 and (spec_acc_total / spec_rounds) < 1.2:
                        use_spec = False

                    for i in range(acc):
                        if cancel_ev is not None and cancel_ev.is_set():
                            self.finish = "cancelled"
                            return
                        dtok = int(draft_buf[i])
                        if dtok in self.tok.stop_ids:
                            self.finish = "stop"
                            return
                        yield dtok
                        seen[dtok] = seen.get(dtok, 0) + 1
                        if lookup is not None:
                            lookup.append(dtok)
                        emitted += 1
                        if emitted >= limit:
                            self.finish = "length"
                            return
                    tok = next_tok
                if completed:
                    continue

            if tuner and width == 0:
                if burst and ops.reset_history(ctx):
                    raise RuntimeError("Failed to retire speculative history")
                started = time.perf_counter()
            if seq and (width == 0 or limit - emitted < 2):
                if direct_history(self.handle, tok):
                    raise RuntimeError("Native sample history update failed")
            self.active_width = 0
            g = ops.q4_step(ctx, tok)
            if g < 0:
                raise RuntimeError(f"q4_step failed: {self.lib.q4_last_error()}")
            if gpu_penalties:
                if self.lib.q4_adjust_logits(self.handle, tok, rep, pres, freq) != 0:
                    raise RuntimeError("Could not update target penalties")
                ids, scores = self._topk_ids[0], self._topk_vals[0]
                k = (top_k if 0 < top_k <= 64 else 64) if temp > 1e-6 else 1
                if self.lib.q4_top_k(self.handle, 0, k, ids.ctypes.data_as(c.POINTER(c.c_int)),
                                      scores.ctypes.data_as(c.POINTER(c.c_float))) != k:
                    raise RuntimeError("Incomplete adjusted shortlist")
                if k == 1:
                    tok = int(ids[0])
                else:
                    ci, probs = _filter_shortlist_probs(ids[:k], scores[:k], temperature=temp,
                                                         top_k=top_k, top_p=top_p, min_p=min_p)
                    tok = int(ci[int(rng.choice(len(probs), p=probs))])
            else:
                tok = self._sample_row(0, g, params, seen, rng)
            if tuner and width == 0:
                tuner.record(0, time.perf_counter() - started)
        finally:
          if lookup is not None:
            lookup.archive()

    def continuous(self,requests,quantum=64):
        from qwen4_batch import continuous
        return continuous(self,requests,quantum)

    def close(self) -> None:
        if getattr(self, "_hc_active", False) and getattr(self, "_hc_handle", None):
            self.lib.q4_hc_close(self._hc_handle)
            self._hc_handle = None
            self.handle = None
            self._hc_active = False
            return
        if getattr(self, "handle", None):
            if getattr(self,"_persist",None) and self._snap_lru:
                from qwen4_prefix import CACHE_ERRORS
                try:
                    self._persist.save(self,(self._snap_lru-1)&1)
                except CACHE_ERRORS:
                    pass
            if getattr(self, "_route_path", None) and hasattr(self, "n_experts"):
                import qwen4_routes
                try:
                    qwen4_routes.record(self)
                except (OSError, ValueError, struct.error, OverflowError):
                    pass
            self.lib.q4_close(self.handle)
            self.handle = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
