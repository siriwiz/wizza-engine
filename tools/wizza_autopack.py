"""
WIZZA ENGINE v2.5.22 | ZERO-CONFIG PURE WIZZA AUTO-PACKER
======================================================
Wizza pack builder for Qwen4-35B-A3B (40L) & Qwen3.8-Flash-Next (48L)
and any `qwen4exp` GGUF quantization (single-shard or multi-shard, split mid-layer, Hadamard APR).

Key advantages:
  - Zero external `gguf` package dependency (pure stdlib GGUF v2/v3 parser + NumPy vectorized dequant).
  - NemoChonk Nano shares its byte-preserving native pack backend with AutoTune.
  - Supports ALL GGML quant types (F32/F16/BF16, Q4_0/Q4_1/Q5_0/Q5_1/Q8_0, Q2_K..Q6_K,
    IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ4_NL/IQ4_XS, MXFP4, NVFP4, Q2_0/42, APR trellis).
  - Automatic lossless/round-to-nearest-even BF16/F16/F32 dense conversion with NaN/Inf guards.
  - Dynamic expert count detection (256, 512, or pruned models) + zero-copy GGUF expert offsets.
  - Self-contained GGUF tokenizer & Jinja chat template exporter (`pack/tokenizer/`).
  - Per-file atomic index publishing, a checksummed manifest and GGUF source fingerprint
    tracking (`wizza_pack_meta.json`) that automatically invalidates & repacks if the GGUF changes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import sys
import time
import tempfile
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import numpy as np

# ---------------------------------------------------------------------------
# GGUF Constants & GGML Type Table (exact match to native-v2 gguf_reader.hpp)
# ---------------------------------------------------------------------------
GGUF_MAGIC = b"GGUF"

# GGUF metadata value types
_MV_UINT8 = 0
_MV_INT8 = 1
_MV_UINT16 = 2
_MV_INT16 = 3
_MV_UINT32 = 4
_MV_INT32 = 5
_MV_FLOAT32 = 6
_MV_BOOL = 7
_MV_STRING = 8
_MV_ARRAY = 9
_MV_UINT64 = 10
_MV_INT64 = 11
_MV_FLOAT64 = 12

_SCALAR_FMT: dict[int, tuple[str, int]] = {
    _MV_UINT8: ("<B", 1),
    _MV_INT8: ("<b", 1),
    _MV_UINT16: ("<H", 2),
    _MV_INT16: ("<h", 2),
    _MV_UINT32: ("<I", 4),
    _MV_INT32: ("<i", 4),
    _MV_FLOAT32: ("<f", 4),
    _MV_BOOL: ("<?", 1),
    _MV_UINT64: ("<Q", 8),
    _MV_INT64: ("<q", 8),
    _MV_FLOAT64: ("<d", 8),
}

# GGML type id -> (name, block_elements, block_bytes)
GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
    40: ("NVFP4", 64, 36),
    41: ("Q1_0", 128, 18),
    42: ("Q2_0", 64, 18),
    43: ("F8_E4M3", 1, 1),
    143: ("PTQ1_0", 128, 28),
    144: ("TQ2_T", 128, 34),
    145: ("TQK6", 128, 26),
    146: ("TQK7", 128, 30),
    147: ("TQP5", 128, 42),
    148: ("TQP6", 128, 50),
    149: ("TQP7", 128, 58),
}

FLOAT_TYPES = {"F32", "F16", "BF16"}
PACK_ALIGN = 64
SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
# Pack-internal IDs only. Keep in sync with native-v2/engine/include/wizza/mixed_gu.hpp.
# One ID per ordered pair leaves the existing shard and offset grammar unchanged.
MIXED_GU = {pair: 200 + i for i, pair in enumerate((
    (12, 13), (13, 12), (13, 14), (14, 13), (8, 14), (14, 8), (19, 29),
    (29, 19), (17, 21), (21, 17), (17, 22), (22, 17), (16, 17), (17, 16),
))}


# Unscaled roles with both CPU vec_dot and CUDA row_dot implementations.
SPLIT_ROLES = frozenset((2,3,6,7,8,10,11,12,13,14,16,17,18,19,20,21,22,23,29,39,40,41,42,144,145,146,147,148,149))


def side_scales(names):
    return any("_exps" in name and "scale" in name for name in names)


def gu_format(gate: int, up: int, down=None) -> int:
    # Raw NVFP4 GGUFs keep their block scales inline. Even equal GU roles
    # need a split ID so a legacy external scale tail is never read.
    if gate == up and gate != 40 and down != 40:
        return gate if gate in GGML_TYPES else -1
    # A format ID is internal to native_experts.txt. Never use it as a GGUF type.
    if (gate, up) in MIXED_GU:
        return MIXED_GU[gate, up]
    if gate in SPLIT_ROLES and up in SPLIT_ROLES:
        def slot(t):
            return t-96 if 144 <= t <= 149 else t
        return 256 + slot(gate) * 64 + slot(up)
    return -1


EXPERT_TENSOR_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")
BLK_PREFIX_RE = re.compile(r"^blk\.\d+\.")

# Target float form expected by native-v2 kernels inside `dense.bin`
DENSE_TARGET_FORM: dict[str, str] = {
    "ffn_gate_inp.weight": "BF16",
    "ffn_gate_inp_shexp.weight": "BF16",
    "hc_attn_down.weight": "BF16",
    "hc_attn_up.weight": "BF16",
    "hc_attn_inject.weight": "BF16",
    "hc_ffn_down.weight": "BF16",
    "hc_ffn_up.weight": "BF16",
    "hc_ffn_inject.weight": "BF16",
    "output_hc_down.weight": "BF16",
    "output_hc_up.weight": "BF16",
    "indexer.k_proj.weight": "BF16",
    "indexer.q_proj.weight": "BF16",
    "ssm_alpha.weight": "BF16",
    "ssm_beta.weight": "BF16",
    "ple_key.weight": "BF16",
    "ple_value.weight": "BF16",
    "ple_conv1d.weight": "F16",
    "attn_q_norm.weight": "F32",
    "attn_k_norm.weight": "F32",
    "hc_attn_norm.weight": "F32",
    "hc_ffn_norm.weight": "F32",
    "output_hc_norm.weight": "F32",
    "indexer.q_norm.weight": "F32",
    "indexer.k_norm.weight": "F32",
    "ple_norm_conv.weight": "F32",
    "ple_norm_key.weight": "F32",
    "ple_norm_query.weight": "F32",
    "ssm_a": "F32",
    "ssm_conv1d.weight": "F32",
    "ssm_dt.bias": "F32",
    "ssm_norm.weight": "F32",
}

# Types served natively from GGUF by `NativeDense` for `blk.1.ple_key.weight`
NATIVE_PLE_KEY_TYPES = {"Q2_0", "Q8_0", "IQ3_XXS", "IQ4_XS"}
INDEX_KIND = {"F32": 2, "BF16": 4, "F16": 5}
EXCLUDED_PACK_TENSORS = {"per_layer_token_embd.weight"}

# Qwen4 / Qwen3.5 byte-level BPE pre-tokenization pattern (matches WizzaTokenizer)
QWEN4_PRE_PATTERN = (
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)

# GGML IQ4_NL / IQ4_XS non-linear 4-bit lookup table
_KVALUES_IQ4NL = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)
# OCP E2M1 FP4 lookup table (MXFP4)
_KVALUES_MXFP4 = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


# ---------------------------------------------------------------------------
# Self-Contained Bounds-Checked GGUF v2/v3 Reader
# ---------------------------------------------------------------------------
@dataclass
class GgufTensor:
    name: str
    dims: tuple[int, ...]
    type_id: int
    offset: int  # relative to shard data_start

    @property
    def type_name(self) -> str:
        info = GGML_TYPES.get(self.type_id)
        return info[0] if info else f"TYPE_{self.type_id}"

    @property
    def elements(self) -> int:
        n = 1
        for d in self.dims:
            n *= d
        return n

    @property
    def nbytes(self) -> int:
        info = GGML_TYPES.get(self.type_id)
        if info is None:
            raise ValueError(f"{self.name}: unsupported GGML type id {self.type_id}")
        _, blk_elems, blk_bytes = info
        if blk_elems == 1:
            return self.elements * blk_bytes
        if not self.dims or (self.dims[0] % blk_elems) != 0:
            raise ValueError(f"{self.name}: dim0={self.dims[0] if self.dims else 0} not divisible by {blk_elems}")
        rows = self.elements // self.dims[0]
        return rows * (self.dims[0] // blk_elems) * blk_bytes


class WizzaGgufFile:
    """Fast zero-dependency GGUF v2/v3 metadata & tensor directory parser."""

    def __init__(self, path: Path, *, load_arrays: set[str] | None = None) -> None:
        self.path = Path(path)
        self.file_size = self.path.stat().st_size
        self.version = 0
        self.metadata: dict[str, Any] = {}
        self.tensors: list[GgufTensor] = []
        self.data_start = 0
        self._load_arrays = load_arrays
        self._parse()

    def _parse(self) -> None:
        with self.path.open("rb") as fh:
            if fh.read(4) != GGUF_MAGIC:
                raise ValueError(f"{self.path.name}: not a valid GGUF file (bad magic)")
            self.version = struct.unpack("<I", fh.read(4))[0]
            if self.version not in (2, 3):
                raise ValueError(f"{self.path.name}: unsupported GGUF version {self.version}")
            n_tensors, n_kv = struct.unpack("<QQ", fh.read(16))

            def read_str() -> str:
                slen = struct.unpack("<Q", fh.read(8))[0]
                return fh.read(slen).decode("utf-8", errors="replace")

            def read_val(vtype: int, keep: bool) -> Any:
                sc = _SCALAR_FMT.get(vtype)
                if sc is not None:
                    fmt, sz = sc
                    raw = fh.read(sz)
                    return struct.unpack(fmt, raw)[0] if keep else None
                if vtype == _MV_STRING:
                    slen = struct.unpack("<Q", fh.read(8))[0]
                    if keep:
                        return fh.read(slen).decode("utf-8", errors="replace")
                    fh.seek(slen, os.SEEK_CUR)
                    return None
                if vtype == _MV_ARRAY:
                    elem_t, count = struct.unpack("<IQ", fh.read(12))
                    sc_e = _SCALAR_FMT.get(elem_t)
                    if sc_e is not None:
                        fmt, sz = sc_e
                        total = count * sz
                        if not keep:
                            fh.seek(total, os.SEEK_CUR)
                            return None
                        raw = fh.read(total)
                        if count == 0:
                            return []
                        # Fast bulk unpack for large numeric arrays (e.g. token_type)
                        dt_map = {
                            _MV_UINT8: "<u1", _MV_INT8: "<i1",
                            _MV_UINT16: "<u2", _MV_INT16: "<i2",
                            _MV_UINT32: "<u4", _MV_INT32: "<i4",
                            _MV_FLOAT32: "<f4", _MV_BOOL: "?",
                            _MV_UINT64: "<u8", _MV_INT64: "<i8",
                            _MV_FLOAT64: "<f8",
                        }
                        return np.frombuffer(raw, dtype=dt_map[elem_t]).tolist()
                    if elem_t == _MV_STRING:
                        if not keep:
                            for _ in range(count):
                                slen = struct.unpack("<Q", fh.read(8))[0]
                                fh.seek(slen, os.SEEK_CUR)
                            return None
                        out_s: list[str] = []
                        for _ in range(count):
                            slen = struct.unpack("<Q", fh.read(8))[0]
                            out_s.append(fh.read(slen).decode("utf-8", errors="replace"))
                        return out_s
                    # Nested arrays (rare)
                    if not keep:
                        for _ in range(count):
                            read_val(elem_t, False)
                        return None
                    return [read_val(elem_t, True) for _ in range(count)]
                raise ValueError(f"{self.path.name}: unknown GGUF metadata type {vtype}")

            for _ in range(n_kv):
                key = read_str()
                vtype = struct.unpack("<I", fh.read(4))[0]
                if vtype == _MV_ARRAY:
                    keep = (self._load_arrays is None) or (key in self._load_arrays) or key.startswith("prism.hadamard.signs.")
                    val = read_val(vtype, keep)
                    if keep:
                        self.metadata[key] = val
                else:
                    self.metadata[key] = read_val(vtype, True)

            for _ in range(n_tensors):
                tname = read_str()
                ndims = struct.unpack("<I", fh.read(4))[0]
                dims = struct.unpack(f"<{ndims}Q", fh.read(8 * ndims))
                tid, off = struct.unpack("<IQ", fh.read(12))
                self.tensors.append(GgufTensor(name=tname, dims=tuple(int(d) for d in dims), type_id=int(tid), offset=int(off)))

            align = int(self.metadata.get("general.alignment", 32) or 32)
            pos = fh.tell()
            self.data_start = ((pos + align - 1) // align) * align


# ---------------------------------------------------------------------------
# Pure-NumPy Vectorized GGML Dequantizers & IEEE Exact Float Converters
# ---------------------------------------------------------------------------
def _f32_to_bf16_rne(arr_f32: np.ndarray) -> np.ndarray:
    """Exact IEEE 754 round-to-nearest-even float32 -> uint16 BF16."""
    x = np.ascontiguousarray(arr_f32, dtype=np.float32).reshape(-1)
    if not np.isfinite(x).all():
        raise ValueError("non-finite (NaN/Inf) weight values encountered during BF16 conversion")
    u = x.view(np.uint32).astype(np.uint32, copy=True)
    # Round-to-nearest-even: add 0x7FFF + LSB of target BF16 mantissa
    rounding_bias = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    bf16 = ((u + rounding_bias) >> np.uint32(16)).astype("<u2")
    return bf16


def _f32_to_f16_checked(arr_f32: np.ndarray, name: str) -> np.ndarray:
    x = np.ascontiguousarray(arr_f32, dtype=np.float32).reshape(-1)
    if not np.isfinite(x).all():
        raise ValueError(f"{name}: non-finite values cannot be converted to F16")
    with np.errstate(over="ignore"):
        h = x.astype("<f2")
    if not np.isfinite(h).all():
        raise ValueError(f"{name}: value exceeds F16 range")
    return h


def _unpack_scales_k4(sc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decode GGML Q4_K / Q5_K 12-byte packed 6-bit scale & min arrays (shape [..., 12])."""
    s0 = sc[..., 0:4] & 0x3F
    m0 = sc[..., 4:8] & 0x3F
    s1 = (sc[..., 8:12] & 0x0F) | ((sc[..., 0:4] >> 6) << 4)
    m1 = (sc[..., 8:12] >> 4) | ((sc[..., 4:8] >> 6) << 4)
    scales = np.concatenate([s0, s1], axis=-1).astype(np.float32)
    mins = np.concatenate([m0, m1], axis=-1).astype(np.float32)
    return scales, mins


def dequantize_to_f32(raw_u8: np.ndarray, type_name: str, n_elems: int) -> np.ndarray:
    """Pure-NumPy vectorized GGML dequantizer for float & quantized dense tensors."""
    raw = np.ascontiguousarray(raw_u8, dtype=np.uint8).reshape(-1)
    if type_name == "F32":
        return raw.view("<f4").astype(np.float32, copy=False)
    if type_name == "F16":
        return raw.view("<f2").astype(np.float32)
    if type_name == "BF16":
        return (raw.view("<u2").astype(np.uint32) << np.uint32(16)).view(np.float32)

    if type_name == "Q8_0":
        nb = n_elems // 32
        b = raw.reshape(nb, 34)
        d = b[:, :2].copy().view("<f2").astype(np.float32)  # (nb, 1)
        qs = b[:, 2:].view(np.int8).astype(np.float32)      # (nb, 32)
        return (d * qs).reshape(-1)

    if type_name == "Q4_0":
        nb = n_elems // 32
        b = raw.reshape(nb, 18)
        d = b[:, :2].copy().view("<f2").astype(np.float32)
        qs = b[:, 2:]
        lo = (qs & 0x0F).astype(np.float32) - 8.0
        hi = (qs >> 4).astype(np.float32) - 8.0
        return (d * np.concatenate([lo, hi], axis=1)).reshape(-1)

    if type_name == "Q4_1":
        nb = n_elems // 32
        b = raw.reshape(nb, 20)
        d = b[:, 0:2].copy().view("<f2").astype(np.float32)
        m = b[:, 2:4].copy().view("<f2").astype(np.float32)
        qs = b[:, 4:]
        lo = (qs & 0x0F).astype(np.float32)
        hi = (qs >> 4).astype(np.float32)
        return (d * np.concatenate([lo, hi], axis=1) + m).reshape(-1)

    if type_name == "Q5_0":
        nb = n_elems // 32
        b = raw.reshape(nb, 22)
        d = b[:, 0:2].copy().view("<f2").astype(np.float32)
        qh = b[:, 2:6].copy().view("<u4")  # (nb, 1)
        qs = b[:, 6:]                      # (nb, 16)
        shifts_lo = np.arange(16, dtype=np.uint32)[None, :]
        shifts_hi = np.arange(16, 32, dtype=np.uint32)[None, :]
        xh0 = (((qh >> shifts_lo) & 1) << 4).astype(np.int32)
        xh1 = (((qh >> shifts_hi) & 1) << 4).astype(np.int32)
        lo = ((qs & 0x0F).astype(np.int32) | xh0) - 16
        hi = ((qs >> 4).astype(np.int32) | xh1) - 16
        return (d * np.concatenate([lo, hi], axis=1).astype(np.float32)).reshape(-1)

    if type_name == "Q5_1":
        nb = n_elems // 32
        b = raw.reshape(nb, 24)
        d = b[:, 0:2].copy().view("<f2").astype(np.float32)
        m = b[:, 2:4].copy().view("<f2").astype(np.float32)
        qh = b[:, 4:8].copy().view("<u4")
        qs = b[:, 8:]
        shifts_lo = np.arange(16, dtype=np.uint32)[None, :]
        shifts_hi = np.arange(16, 32, dtype=np.uint32)[None, :]
        xh0 = (((qh >> shifts_lo) & 1) << 4).astype(np.int32)
        xh1 = (((qh >> shifts_hi) & 1) << 4).astype(np.int32)
        lo = ((qs & 0x0F).astype(np.int32) | xh0)
        hi = ((qs >> 4).astype(np.int32) | xh1)
        return (d * np.concatenate([lo, hi], axis=1).astype(np.float32) + m).reshape(-1)

    if type_name == "IQ4_NL":
        nb = n_elems // 32
        b = raw.reshape(nb, 18)
        d = b[:, :2].copy().view("<f2").astype(np.float32)
        qs = b[:, 2:]
        lo = _KVALUES_IQ4NL[qs & 0x0F]
        hi = _KVALUES_IQ4NL[qs >> 4]
        return (d * np.concatenate([lo, hi], axis=1)).reshape(-1)

    if type_name == "IQ4_XS":
        nb = n_elems // 256
        b = raw.reshape(nb, 136)
        d = b[:, 0:2].copy().view("<f2").astype(np.float32)            # (nb, 1)
        scales_h = b[:, 2:4].copy().view("<u2")                        # (nb, 1)
        scales_l = b[:, 4:8]                                           # (nb, 4)
        qs = b[:, 8:136].reshape(nb, 8, 16)                            # (nb, 8, 16)
        idx = np.arange(8, dtype=np.uint32)
        sl = ((scales_l[:, idx // 2] >> ((idx % 2) * 4)) & 0x0F).astype(np.int32)
        sh = (((scales_h >> (2 * idx[None, :])) & 0x03) << 4).astype(np.int32)
        ls = (sl | sh) - 32                                            # (nb, 8)
        dl = d[:, :, None] * ls[:, :, None].astype(np.float32)         # (nb, 8, 1)
        lo = _KVALUES_IQ4NL[qs & 0x0F]
        hi = _KVALUES_IQ4NL[qs >> 4]
        return (dl * np.concatenate([lo, hi], axis=2)).reshape(-1)

    if type_name == "Q4_K":
        nb = n_elems // 256
        b = raw.reshape(nb, 144)
        d = b[:, 0:2].copy().view("<f2").astype(np.float32)            # (nb, 1)
        dmin = b[:, 2:4].copy().view("<f2").astype(np.float32)         # (nb, 1)
        sc, mn = _unpack_scales_k4(b[:, 4:16])                         # (nb, 8)
        qs = b[:, 16:144].reshape(nb, 4, 32)
        lo = (qs & 0x0F).astype(np.float32)
        hi = (qs >> 4).astype(np.float32)
        # Interleave 8 sub-blocks of 32: [lo0, hi0, lo1, hi1, lo2, hi2, lo3, hi3]
        vals = np.stack([lo, hi], axis=2).reshape(nb, 8, 32)
        out = (d[:, :, None] * sc[:, :, None]) * vals - (dmin[:, :, None] * mn[:, :, None])
        return out.reshape(-1)

    if type_name == "Q5_K":
        nb = n_elems // 256
        b = raw.reshape(nb, 176)
        d = b[:, 0:2].copy().view("<f2").astype(np.float32)
        dmin = b[:, 2:4].copy().view("<f2").astype(np.float32)
        sc, mn = _unpack_scales_k4(b[:, 4:16])
        qh = b[:, 16:48]                                               # (nb, 32)
        qs = b[:, 48:176].reshape(nb, 4, 32)
        out = np.empty((nb, 8, 32), dtype=np.float32)
        for j in range(4):
            u1 = np.uint8(1 << (2 * j))
            u2 = np.uint8(1 << (2 * j + 1))
            q_lo = (qs[:, j, :] & 0x0F).astype(np.int32) + np.where((qh & u1) != 0, 16, 0)
            q_hi = (qs[:, j, :] >> 4).astype(np.int32) + np.where((qh & u2) != 0, 16, 0)
            out[:, 2 * j, :] = (d * sc[:, 2 * j:2 * j + 1]) * q_lo - (dmin * mn[:, 2 * j:2 * j + 1])
            out[:, 2 * j + 1, :] = (d * sc[:, 2 * j + 1:2 * j + 2]) * q_hi - (dmin * mn[:, 2 * j + 1:2 * j + 2])
        return out.reshape(-1)

    if type_name == "Q6_K":
        nb = n_elems // 256
        b = raw.reshape(nb, 210)
        ql = b[:, 0:128].reshape(nb, 2, 64)
        qh = b[:, 128:192].reshape(nb, 2, 32)
        sc = b[:, 192:208].view(np.int8).astype(np.float32).reshape(nb, 2, 8)
        d = b[:, 208:210].copy().view("<f2").astype(np.float32)        # (nb, 1)
        out = np.empty((nb, 2, 128), dtype=np.float32)
        for n in range(2):
            l0 = ql[:, n, 0:32]
            l1 = ql[:, n, 32:64]
            h = qh[:, n, 0:32]
            q1 = ((l0 & 0x0F) | (((h >> 0) & 3) << 4)).astype(np.int32) - 32
            q2 = ((l1 & 0x0F) | (((h >> 2) & 3) << 4)).astype(np.int32) - 32
            q3 = ((l0 >> 4) | (((h >> 4) & 3) << 4)).astype(np.int32) - 32
            q4 = ((l1 >> 4) | (((h >> 6) & 3) << 4)).astype(np.int32) - 32
            s = sc[:, n, :]  # (nb, 8)
            s_exp = np.repeat(s, 16, axis=1)  # (nb, 128)
            q_all = np.concatenate([q1, q2, q3, q4], axis=1).astype(np.float32)
            out[:, n, :] = d * s_exp * q_all
        return out.reshape(-1)

    if type_name == "Q2_K":
        nb = n_elems // 256
        b = raw.reshape(nb, 84)
        scales = b[:, 0:16]
        qs = b[:, 16:80].reshape(nb, 2, 32)
        d = b[:, 80:82].copy().view("<f2").astype(np.float32)
        dmin = b[:, 82:84].copy().view("<f2").astype(np.float32)
        sc = (scales & 0x0F).astype(np.float32)
        mn = (scales >> 4).astype(np.float32)
        out = np.empty((nb, 16, 16), dtype=np.float32)
        for n in range(2):
            q = qs[:, n, :]
            for sh_i in range(4):
                sh = sh_i * 2
                base = n * 8 + sh_i * 2
                q0 = ((q[:, 0:16] >> sh) & 3).astype(np.float32)
                q1 = ((q[:, 16:32] >> sh) & 3).astype(np.float32)
                out[:, base, :] = (d * sc[:, base:base + 1]) * q0 - (dmin * mn[:, base:base + 1])
                out[:, base + 1, :] = (d * sc[:, base + 1:base + 2]) * q1 - (dmin * mn[:, base + 1:base + 2])
        return out.reshape(-1)

    if type_name == "Q3_K":
        nb = n_elems // 256
        b = raw.reshape(nb, 110)
        hmask = b[:, 0:32]
        qs = b[:, 32:96].reshape(nb, 2, 32)
        sc_raw = b[:, 96:108]
        d = b[:, 108:110].copy().view("<f2").astype(np.float32)
        # Decode 16 6-bit scales from 12 bytes
        s_lo = np.concatenate([sc_raw[:, 0:8] & 0x0F, sc_raw[:, 0:8] >> 4], axis=1)
        s_hi = np.concatenate([
            (sc_raw[:, 8:12] >> 0) & 3,
            (sc_raw[:, 8:12] >> 2) & 3,
            (sc_raw[:, 8:12] >> 4) & 3,
            (sc_raw[:, 8:12] >> 6) & 3,
        ], axis=1)
        sc = ((s_lo | (s_hi << 4)).astype(np.int32) - 32).astype(np.float32)  # (nb, 16)
        out = np.empty((nb, 16, 16), dtype=np.float32)
        m_bit = 0
        for n in range(2):
            q = qs[:, n, :]
            for sh_i in range(4):
                sh = sh_i * 2
                mask = np.uint8(1 << m_bit)
                m_bit += 1
                base = n * 8 + sh_i * 2
                h0 = np.where((hmask[:, 0:16] & mask) != 0, 0, 4)
                h1 = np.where((hmask[:, 16:32] & mask) != 0, 0, 4)
                q0 = ((q[:, 0:16] >> sh) & 3).astype(np.int32) - h0
                q1 = ((q[:, 16:32] >> sh) & 3).astype(np.int32) - h1
                out[:, base, :] = (d * sc[:, base:base + 1]) * q0.astype(np.float32)
                out[:, base + 1, :] = (d * sc[:, base + 1:base + 2]) * q1.astype(np.float32)
        return out.reshape(-1)

    if type_name == "MXFP4":
        nb = n_elems // 32
        b = raw.reshape(nb, 17)
        e = b[:, 0].astype(np.int32)
        # E8M0 scale: 2^(e - 127)
        scale = np.ldexp(np.ones((nb, 1), dtype=np.float32), e[:, None] - 127)
        qs = b[:, 1:]
        lo = _KVALUES_MXFP4[qs & 0x0F]
        hi = _KVALUES_MXFP4[qs >> 4]
        return (scale * np.concatenate([lo, hi], axis=1)).reshape(-1)

    if type_name == "Q2_0":
        # PrismML ternary 2-bit: 64 elements = 2B fp16 scale + 16B packed 2-bit codes (-1, 0, +1, 0)
        nb = n_elems // 64
        b = raw.reshape(nb, 18)
        d = b[:, 0:2].copy().view("<f2").astype(np.float32)
        qs = b[:, 2:18]
        lut = np.array([-1.0, 0.0, 1.0, 0.0], dtype=np.float32)
        c0 = lut[(qs >> 0) & 3]
        c1 = lut[(qs >> 2) & 3]
        c2 = lut[(qs >> 4) & 3]
        c3 = lut[(qs >> 6) & 3]
        return (d * np.concatenate([c0, c1, c2, c3], axis=1)).reshape(-1)

    raise ValueError(
        f"Dense tensor dequantization for type '{type_name}' is not built in yet "
        f"(only small dense/HC/router projections need conversion; routed experts stay native)."
    )


# ---------------------------------------------------------------------------
# Multi-Shard Model Loader & Source Fingerprinting
# ---------------------------------------------------------------------------
def resolve_shards(primary: Path) -> list[Path]:
    p = Path(primary).resolve()
    m = SHARD_RE.search(p.name)
    if not m:
        if not p.is_file():
            raise FileNotFoundError(f"GGUF not found: {p}")
        return [p]
    total = int(m.group(2))
    prefix = p.name[:m.start()]
    shards = [p.with_name(f"{prefix}-{i:05d}-of-{total:05d}.gguf") for i in range(1, total + 1)]
    missing = [str(s) for s in shards if not s.is_file()]
    if missing:
        raise FileNotFoundError("Missing GGUF shard(s): " + ", ".join(missing))
    return shards


def _fast_file_signature(p: Path) -> dict[str, Any]:
    st = p.stat()
    sz = st.st_size
    h = hashlib.sha256()
    with p.open("rb") as fh:
        h.update(fh.read(min(65536, sz)))
        if sz > 65536:
            fh.seek(max(0, sz - 65536))
            h.update(fh.read(65536))
    return {
        "name": p.name,
        "size": sz,
        "head_tail_sha256": h.hexdigest(),
    }


def compute_source_fingerprint(primary: Path) -> list[dict[str, Any]]:
    return [_fast_file_signature(s) for s in resolve_shards(primary)]


def _index_digests(index: bytes, experts: bytes) -> dict[str, str]:
    return {"index.txt": hashlib.sha256(index).hexdigest(),
            "native_experts.txt": hashlib.sha256(experts).hexdigest()}


def _atomic_bytes(path: Path, data: bytes) -> None:
    """Do not expose a partially written table or manifest."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _publish_manifest(path: Path, data: dict[str, Any]) -> None:
    _atomic_bytes(path, (json.dumps(data, indent=2) + "\n").encode("utf-8"))


def _check_tokenizer(out: Path, meta: dict[str, Any]) -> None:
    tok = out / "tokenizer"
    tokens = meta["tokenizer.ggml.tokens"]
    if json.loads((tok / "vocab.json").read_text("utf-8")) != {s: i for i, s in enumerate(tokens)}:
        raise ValueError("Existing tokenizer vocabulary differs from GGUF")
    if json.loads((tok / "token_type.json").read_text("utf-8")) != (meta.get("tokenizer.ggml.token_type") or [1] * len(tokens)):
        raise ValueError("Existing token types differ from GGUF")
    if (tok / "merges.txt").read_text("utf-8").splitlines() != (meta.get("tokenizer.ggml.merges") or []):
        raise ValueError("Existing tokenizer merges differ from GGUF")
    if (tok / "chat_template.jinja").read_text("utf-8") != (meta.get("tokenizer.chat_template") or "").replace("\r\n", "\n"):
        raise ValueError("Existing chat template differs from GGUF")
    cfg = json.loads((tok / "tokenizer.json").read_text("utf-8"))
    if cfg.get("vocab_size") != len(tokens):
        raise ValueError("Tokenizer size differs from GGUF")
    for key in ("tokenizer.ggml.eos_token_id", "tokenizer.ggml.bos_token_id", "tokenizer.ggml.padding_token_id"):
        if key in meta and meta[key] != cfg.get("special_ids", {}).get(key):
            raise ValueError(f"Tokenizer mismatch for {key}")


def _copy_dense_bytes(source: Any, dest: Any, nbytes: int, name: str, verify: bool) -> None:
    """Stream native float tensors with bounded memory, preserving every byte."""
    while nbytes:
        size = min(nbytes, 4 << 20)
        block = source.read(size)
        if len(block) != size:
            raise IOError(f"Short GGUF read for {name}")
        if verify:
            if dest.read(size) != block:
                raise ValueError(f"dense.bin differs from GGUF at {name}")
        elif dest.write(block) != size:
            raise IOError(f"Short dense.bin write for {name}")
        nbytes -= size


def pack_is_valid(pack_dir: Path, primary_gguf: Path) -> tuple[bool, str]:
    """Check source samples, index digests and pool size. Use --verify-index for a full audit."""
    # Nemo uses the GGUF tokenizer. Do not interpret its native rows as Qwen rows.
    if (pack_dir / "experts.ncidx").is_file() or (
            (pack_dir / "wizza_pack_meta.json").is_file() and not (pack_dir / "tokenizer").is_dir()):
        try:
            if _is_nemo(primary_gguf):
                _nemo_result(primary_gguf, pack_dir, "verify", None)
                return True, "verified NemoChonk native pack"
        except (OSError, ValueError, KeyError, struct.error) as exc:
            return False, str(exc)
    req = [
        pack_dir / "dense.bin",
        pack_dir / "index.txt",
        pack_dir / "native_experts.txt",
        pack_dir / "tokenizer" / "vocab.json",
        pack_dir / "tokenizer" / "merges.txt",
        pack_dir / "tokenizer" / "tokenizer.json",
    ]
    for f in req:
        if not f.is_file() or f.stat().st_size == 0:
            return False, f"missing {f.name}"

    if not (pack_dir/"experts.bin").is_file():
        for line in (pack_dir/"native_experts.txt").read_text("utf8",errors="replace").splitlines():
            fields = line.split()
            if len(fields) >= 8 and fields[0].isdigit() and (fields[1] == "40" or
                    (fields[2] == "40" and fields[1].isdigit() and int(fields[1]) < 200)):
                return False, "obsolete external NVFP4 scale tail"
    meta_p = pack_dir / "wizza_pack_meta.json"
    if meta_p.is_file():
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            cur = compute_source_fingerprint(primary_gguf)
            if meta.get("source_shards") != cur:
                return False, "source GGUF changed since pack was built"
            if "projection_views" in meta and (meta["projection_views"] != 1 or meta.get("projection_bytes")
                    or meta.get("arch") != "qwen4exp" or meta.get("n_layers") != 40):
                return False, "invalid projection view metadata"
            if meta.get("projection_bytes") and meta.get("projection_version") not in (2, 3):
                return False, "projection layout changed"
            if meta.get("projection_bytes"):
                sidecar = pack_dir / "native_projections.bin"
                if not sidecar.is_file():
                    return False, "missing native_projections.bin"
                if sidecar.stat().st_size != meta["projection_bytes"]:
                    return False, "native projection size mismatch"
            if "projection_index" in meta:
                try:
                    matches = meta.get("projection_views") and meta["projection_index"] == _direct_layout(primary_gguf)
                except (ValueError, OSError, struct.error):
                    matches = False
                if not matches:
                    return False, "direct projection layout mismatch"
            if meta.get("arch") == "qwen4exp" and meta.get("n_layers") == 40 and b".attn_qkv_gate.weight" in (pack_dir / "index.txt").read_bytes():
                return False, "fused projections need splitting"
            if meta.get("arch") == "qwen4exp" and meta.get("n_layers") == 41:
                head = WizzaGgufFile(primary_gguf, load_arrays=set())
                if (head.metadata.get("qwen4exp.nextn_predict_layers") == 1 and
                        any(t.name == "blk.40.nextn.eh_proj.weight" for t in head.tensors)):
                    return False, "pack includes a separate NextN head"
            if meta.get("schema") not in (1, 2):
                return False, "unsupported pack manifest"
            if (meta["schema"] == 2 or "dense_bytes" in meta) and meta.get("dense_bytes") != (pack_dir / "dense.bin").stat().st_size:
                return False, "dense.bin size mismatch"
            if meta["schema"] == 2:
                digests = _index_digests((pack_dir / "index.txt").read_bytes(),
                                         (pack_dir / "native_experts.txt").read_bytes())
                if digests != meta.get("index_sha256"):
                    return False, "native index digest mismatch"
            return True, "verified (wizza_pack_meta.json matches)"
        except Exception as exc:
            return False, f"meta check failed: {exc}"

    # Pre-existing legacy pack: confirm primary GGUF name matches native_experts.txt header
    try:
        hdr = (pack_dir / "native_experts.txt").read_text(encoding="utf-8", errors="replace").splitlines()[0]
        if primary_gguf.name in hdr:
            return True, "verified (existing compatible pack)"
        return False, f"existing pack targets a different GGUF than {primary_gguf.name}"
    except Exception as exc:
        return False, f"cannot read native_experts.txt: {exc}"


# ---------------------------------------------------------------------------
# Tensor Conversion & Pack Generation
# ---------------------------------------------------------------------------
def _target_form(name: str) -> str | None:
    return DENSE_TARGET_FORM.get(BLK_PREFIX_RE.sub("", name))


def _needs_dense_pack(t: GgufTensor) -> bool:
    """True when `t` must be stored in `dense.bin` (float or converted small projection)."""
    tname = t.type_name
    if t.name == "blk.1.ple_key.weight":
        return tname not in NATIVE_PLE_KEY_TYPES
    form = _target_form(t.name)
    if form is not None:
        return True
    return tname in FLOAT_TYPES


def _convert_dense_tensor(t: GgufTensor, raw_u8: np.ndarray, compat_bf16: bool) -> tuple[int, bytes, dict[str, Any] | None]:
    """Return `(index_kind, payload_bytes, conversion_record_or_None)`."""
    src_type = t.type_name
    dst_form = _target_form(t.name)
    if dst_form is None or dst_form == src_type:
        if src_type not in INDEX_KIND:
            raise ValueError(f"{t.name}: expected float tensor for dense.bin, got {src_type}")
        return INDEX_KIND[src_type], bytes(raw_u8), None

    vals = dequantize_to_f32(raw_u8, src_type, t.elements)
    rec: dict[str, Any] = {"name": t.name, "src_type": src_type, "dst_type": dst_form}

    if dst_form == "BF16":
        if src_type == "F32":
            u32 = vals.view(np.uint32)
            if not np.any(u32 & np.uint32(0xFFFF)):
                if not np.isfinite(vals).all():
                    raise ValueError(f"{t.name}: F32 tensor contains NaN/Inf")
                bf = (u32 >> np.uint32(16)).astype("<u2")
                rec.update(method="exact f32->bf16 (zero low bits)", exact=True, max_abs_err=0.0)
                return INDEX_KIND["BF16"], bf.tobytes(), rec
        if not compat_bf16:
            raise ValueError(f"{t.name} is {src_type}, needs BF16 (enable compat_bf16)")
        bf = _f32_to_bf16_rne(vals)
        back = (bf.astype(np.uint32) << np.uint32(16)).view(np.float32)
        err = float(np.max(np.abs(vals - back))) if vals.size else 0.0
        rec.update(method="dequantize->bf16 round-to-nearest-even", exact=(err == 0.0), max_abs_err=err)
        return INDEX_KIND["BF16"], bf.tobytes(), rec

    if dst_form == "F16":
        f16 = _f32_to_f16_checked(vals, t.name)
        err = float(np.max(np.abs(vals - f16.astype(np.float32)))) if vals.size else 0.0
        rec.update(method="f32->f16 round-to-nearest-even", exact=(err == 0.0), max_abs_err=err)
        return INDEX_KIND["F16"], f16.tobytes(), rec

    if dst_form == "F32":
        if not np.isfinite(vals).all():
            raise ValueError(f"{t.name}: non-finite values in F32 widening")
        rec.update(method=f"{src_type.lower()}->f32 exact widening", exact=(src_type in FLOAT_TYPES), max_abs_err=0.0)
        return INDEX_KIND["F32"], np.ascontiguousarray(vals, dtype="<f4").tobytes(), rec

    raise ValueError(f"{t.name}: unsupported target form {dst_form}")


def _export_tokenizer(meta: dict[str, Any], tok_dir: Path) -> None:
    """Export `vocab.json`, `token_type.json`, `merges.txt`, `chat_template.jinja`, `tokenizer.json`."""
    tokens = meta.get("tokenizer.ggml.tokens")
    if not tokens:
        raise ValueError("GGUF metadata missing 'tokenizer.ggml.tokens'")
    token_types = meta.get("tokenizer.ggml.token_type") or ([1] * len(tokens))
    merges = meta.get("tokenizer.ggml.merges") or []
    chat_tmpl = meta.get("tokenizer.chat_template") or ""

    tok_dir.mkdir(parents=True, exist_ok=True)
    vocab = {tok: i for i, tok in enumerate(tokens)}
    (tok_dir / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    (tok_dir / "token_type.json").write_text(json.dumps(list(token_types)), encoding="utf-8")
    (tok_dir / "merges.txt").write_text("\n".join(str(m) for m in merges), encoding="utf-8", newline="\n")
    (tok_dir / "chat_template.jinja").write_text(str(chat_tmpl), encoding="utf-8", newline="\n")

    special_ids: dict[str, int] = {}
    for k in ("tokenizer.ggml.eos_token_id", "tokenizer.ggml.padding_token_id", "tokenizer.ggml.bos_token_id"):
        if k in meta and meta[k] is not None:
            special_ids[k] = int(meta[k])

    pre = str(meta.get("tokenizer.ggml.pre") or "qwen4")
    tok_meta = {
        "model": str(meta.get("tokenizer.ggml.model") or "gpt2"),
        "pre": pre,
        "vocab_size": len(tokens),
        "n_merges": len(merges),
        "special_ids": special_ids,
        "add_bos_token": bool(meta.get("tokenizer.ggml.add_bos_token", False)),
        "ignore_merges": True,
        "pre_pattern": QWEN4_PRE_PATTERN,
        "pre_pattern_source": "Wizza Auto-Pack Qwen4/Qwen3.8 Byte-Level BPE",
    }
    (tok_dir / "tokenizer.json").write_text(json.dumps(tok_meta, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def _build_hadamard_spec(meta: dict[str, Any], n_layers: int) -> str | None:
    """Generate `hadamard.txt` if the GGUF declares APR `prism.hadamard.*` metadata."""
    blk = int(meta.get("prism.hadamard.block", 0) or 0)
    if blk <= 0:
        return None
    lines = ["# wizza hadamard v1 -- generated by tools/wizza_autopack.py", f"block {blk}"]
    for k, v in sorted(meta.items()):
        if k.startswith("prism.hadamard.signs.") and isinstance(v, list) and v:
            width = k.split(".")[-1]
            signs = " ".join("+1" if float(x) >= 0 else "-1" for x in v)
            lines.append(f"signs {width} {signs}")
    gu_mask = meta.get("prism.hadamard.gu_layers")
    dn_mask = meta.get("prism.hadamard.down_layers")
    for l in range(n_layers):
        g_on = 1 if (gu_mask is None or (l < len(gu_mask) and int(gu_mask[l]) != 0)) else 0
        d_on = 1 if (dn_mask is None or (l < len(dn_mask) and int(dn_mask[l]) != 0)) else 0
        if g_on or d_on:
            lines.append(f"layer {l} {g_on} {g_on} {d_on}")
    return "\n".join(lines) + "\n"


def _build_engram_token_map(meta: dict[str, Any]) -> np.ndarray | None:
    for key in ("qwen4exp.engram_token_map", "engram.token_map"):
        val = meta.get(key)
        if isinstance(val, list) and val:
            return np.asarray(val, dtype="<i4")
    return None


def _sort_tensor_key(name: str) -> tuple[int, int, str]:
    """Deterministic clean ordering: globals first, then blk.0, blk.1, ... in numerical order."""
    if not name.startswith("blk."):
        return (0, -1, name)
    m = re.match(r"^blk\.(\d+)\.(.*)$", name)
    if m:
        return (1, int(m.group(1)), m.group(2))
    return (2, 0, name)


@dataclass
class AutoPackResult:
    pack_dir: Path
    primary_gguf: Path
    rebuilt: bool
    n_layers: int
    n_expert: int
    dense_bytes: int
    n_tensors: int
    n_converted: int
    elapsed_s: float
    reason: str


# The two final mixer weights are outside blk.* but served by the same
# native Q8 loader as the trunk. Keep this in sync with projection_views().
OUTPUT_MIXER = frozenset({"output_hc_down.weight", "output_hc_up.weight"})


def _split_qwen4_projections(where):
    """Expose contiguous row ranges, retaining the source quant and absolute byte layout."""
    layout = {
        'attn_qkv_gate': (2048, 'attn_qkv', 8192, 'attn_gate', 4096),
        'ssm_beta_alpha': (2048, 'ssm_beta', 32, 'ssm_alpha', 32),
        'hc_attn_down_inject': (8192, 'hc_attn_down', 256, 'hc_attn_inject', 4),
        'hc_ffn_down_inject': (8192, 'hc_ffn_down', 256, 'hc_ffn_inject', 4),
    }
    changed = False
    for name in sorted(list(where)):
        m = re.fullmatch(r'(blk\.\d+\.)(\w+)\.weight', name)
        if not m or m[2] not in layout:
            continue
        g, src = where.pop(name)
        width, a, na, b, nb = layout[m[2]]
        if src.dims != (width, na + nb):
            raise ValueError(f"Unexpected Qwen4 projection {name}: {src.dims}")
        offset = src.offset
        for part, rows in ((a, na), (b, nb)):
            key = m[1] + part + '.weight'
            if key in where:
                raise ValueError(f"Duplicate Qwen4 projection {key}")
            t = GgufTensor(key, (width, rows), src.type_id, offset)
            where[key] = g, t
            changed = True
            offset += t.nbytes
        if offset != src.offset + src.nbytes:
            raise ValueError(f"Invalid row alignment for {name}")
    return changed


@lru_cache(maxsize=64)
def _header(path, size, mtime):
    return WizzaGgufFile(path, load_arrays=set())


def cached_header(path):
    st = path.stat()
    return _header(path.resolve(), st.st_size, st.st_mtime_ns)


def _is_nemo(primary: Path) -> bool:
    return cached_header(primary).metadata.get("general.architecture") == "nemochonk"


def _nemo_result(primary: Path, folder: Path | None, mode: str | None,
                 log: Callable[[str], None] | None) -> AutoPackResult:
    """Use the native worker's layout, cache location and integrity checks."""
    start = time.perf_counter()
    root = Path(__file__).resolve().parents[1]
    server = root / "server"
    if str(server) not in sys.path:
        sys.path.insert(0, str(server))
    from wizza_nemo import ensure_pack, pack_folder

    out = folder if folder is not None else pack_folder(primary, root)
    # Native packs already include the index. An upgrade must not rewrite weights.
    index, _, status = ensure_pack(primary, out, "verify" if mode == "upgrade" else mode)
    meta = json.loads((index.parent / "wizza_pack_meta.json").read_bytes())
    if log:
        log(f"[wizza-pack] NemoChonk {status}: {index.parent} "
            f"({meta['moe_layers']} x {meta['n_expert']} experts, original GGUF quant)")
    return AutoPackResult(pack_dir=index.parent, primary_gguf=primary, rebuilt=status == "built",
                          n_layers=meta["n_layers"], n_expert=meta["n_expert"],
                          dense_bytes=meta["dense_bytes"], n_tensors=meta["n_tensors"],
                          n_converted=meta["n_converted"], elapsed_s=round(time.perf_counter()-start, 3),
                          reason=f"NemoChonk native pack {status}")


def _projection_layout(where):
    """Describe the CUDA view directory without duplicating or requantizing weights."""
    rows = []
    for name in sorted(where):
        g, t = where[name]
        if len(t.dims) != 2 or not (name.startswith("blk.") or name in OUTPUT_MIXER):
            continue
        if EXPERT_TENSOR_RE.match(name):
            continue
        absolute = g.data_start + t.offset
        if t.nbytes <= 0 or absolute + t.nbytes > g.file_size:
            raise ValueError(f"Invalid projection range for {name}")
        rows.append((name, t.type_id, t.dims, absolute, t.nbytes))
    if not rows:
        raise ValueError("Empty direct projection directory")
    end = 0
    for name, _, _, offset, size in sorted(rows, key=lambda r: r[3]):
        if offset < end:
            raise ValueError(f"Overlapping projection {name}")
        end = offset + size
    return {"count": len(rows), "bytes": sum(r[4] for r in rows),
            "output_mixer": [r[0] for r in rows if r[0] in OUTPUT_MIXER],
            "layout_sha256": hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()}


def _direct_layout(primary):
    g = cached_header(primary)
    where = {t.name: (g, t) for t in g.tensors}
    if len(where) != len(g.tensors):
        raise ValueError("Duplicate GGUF tensor")
    blocks = g.metadata.get("qwen4exp.block_count")
    if blocks == 41 and g.metadata.get("qwen4exp.nextn_predict_layers") == 1 and "blk.40.nextn.eh_proj.weight" in where:
        where = {k: v for k, v in where.items() if not k.startswith("blk.40.")}
    elif blocks != 40:
        raise ValueError("Invalid direct projection trunk")
    _split_qwen4_projections(where)
    return _projection_layout(where)


def _native_projections(views, path, audit, meta, layers):
    """A trunk-only --native-dense-gguf supplies split names to existing CUDA binaries."""
    def string(s):
        data = s.encode()
        return struct.pack('<Q', len(data)) + data

    geometry = {k: v for k, v in meta.items() if k.startswith('qwen4exp.') and type(v) is int and v >= 0}
    geometry.pop('qwen4exp.nextn_predict_layers', None)
    geometry['qwen4exp.block_count'] = layers
    header = bytearray(struct.pack('<4sIQQ', b'GGUF', 3, len(views), 1 + len(geometry)))
    header += string('general.architecture') + struct.pack('<I', 8) + string('qwen4exp')
    for key, val in geometry.items():
        header += string(key) + struct.pack('<IQ', 10, val)
    size = 0
    for _, t in views:
        header += string(t.name) + struct.pack('<IQQIQ', 2, *t.dims, t.type_id, size)
        size += (t.nbytes + 31) & ~31
    header += bytes(-len(header) % 32)
    with path.open('rb' if audit else 'wb') as out:
        def emit(data):
            if audit:
                if out.read(len(data)) != data:
                    raise ValueError(f"Native projection mismatch in {path.name}")
            else:
                out.write(data)
        emit(header)
        for g, t in views:
            with g.path.open('rb') as source:
                source.seek(g.data_start + t.offset)
                remaining = t.nbytes
                while remaining:
                    buf = source.read(min(remaining, 4 << 20))
                    if not buf:
                        raise EOFError(t.name)
                    emit(buf)
                    remaining -= len(buf)
            emit(bytes(-t.nbytes % 32))
        if audit and out.read(1):
            raise ValueError(f"Trailing data in {path.name}")
    return len(header) + size


def build_wizza_pack(
    primary_gguf: Path,
    pack_dir: Path,
    *,
    compat_bf16: bool = True,
    force: bool = False,
    log: Callable[[str], None] | None = None,
    index_mode: str | None = None,
    direct_views: bool = False,
    allow_projection_copy: bool = True,
) -> AutoPackResult:
    """
    Build or audit a HyperCore or NemoChonk native `pack/` directory.
    Index audits compare offsets and dense bytes before writing any tables.
    """
    def emit(msg: str) -> None:
        if log is not None:
            log(msg)

    t0 = time.perf_counter()
    primary = Path(primary_gguf).resolve()
    out = Path(pack_dir).resolve()

    if index_mode not in (None, "verify", "upgrade", "repair") or (force and index_mode):
        raise ValueError("Choose one index action or a full build")
    if _is_nemo(primary):
        return _nemo_result(primary, out, "force" if force else index_mode, log)
    audit = index_mode is not None
    if not force and not audit:
        ok, why = pack_is_valid(out, primary)
        if why == "direct projection layout mismatch":
            raise ValueError("Direct projection layout mismatch. Verify the GGUF before rebuilding.")
        if ok:
            return AutoPackResult(
                pack_dir=out,
                primary_gguf=primary,
                rebuilt=False,
                n_layers=0,
                n_expert=0,
                dense_bytes=(out / "dense.bin").stat().st_size,
                n_tensors=0,
                n_converted=0,
                elapsed_s=round(time.perf_counter() - t0, 3),
                reason=why,
            )

    shards = resolve_shards(primary)
    primary = shards[0]
    signature = compute_source_fingerprint(primary)
    emit(f"[wizza-pack] Scanning {len(shards)} GGUF shard(s): {primary.name}")

    # Load only arrays consumed by this pack format.
    want_arrays = {
        "tokenizer.ggml.tokens",
        "tokenizer.ggml.token_type",
        "tokenizer.ggml.merges",
        "qwen4exp.engram_token_map",
        "engram.token_map",
        "prism.hadamard.gu_layers",
        "prism.hadamard.down_layers",
    }
    files: list[WizzaGgufFile] = []
    for idx, sp in enumerate(shards):
        # Hadamard sign vectors have dynamic names and are retained by the reader.
        g = WizzaGgufFile(sp, load_arrays=want_arrays if idx == 0 else set())
        files.append(g)

    meta0 = files[0].metadata
    arch = str(meta0.get("general.architecture") or "").strip().lower()
    if arch != "qwen4exp":
        raise ValueError(f"Auto-Pack supports 'qwen4exp' HyperCore models (got general.architecture='{arch}')")

    # Validate multi-shard split consistency
    if len(files) > 1:
        total_t = meta0.get("split.tensors.count")
        for i, g in enumerate(files):
            if g.metadata.get("split.count") != len(files) or g.metadata.get("split.no") != i:
                raise ValueError(f"{g.path.name}: split.count/split.no mismatch")
        if total_t is not None and sum(len(g.tensors) for g in files) != int(total_t):
            raise ValueError("split.tensors.count does not match total tensors across shards")

    # Build unified tensor directory with strict bounds & duplicate verification
    where: dict[str, tuple[WizzaGgufFile, GgufTensor]] = {}
    for g in files:
        for t in g.tensors:
            nb = t.nbytes
            if g.data_start + t.offset + nb > g.file_size:
                raise ValueError(f"{g.path.name}: truncated tensor '{t.name}'")
            if t.name in where:
                raise ValueError(f"{g.path.name}: duplicate tensor '{t.name}'")
            where[t.name] = (g, t)

    # AtomicChat split Qwen4 can include a separate NextN head at index 40.
    # Keep original file offsets for the trunk and leave all source bytes intact.
    has_nextn = (meta0.get("qwen4exp.block_count") == 41
            and meta0.get("qwen4exp.nextn_predict_layers") == 1
            and "blk.40.nextn.eh_proj.weight" in where)
    if has_nextn:
        where = {n: ref for n, ref in where.items() if not n.startswith("blk.40.")}
        emit("[wizza-pack] Detected 40 target layers + 1 NextN head. Indexing the target only.")

    # Discover all routed MoE expert layers dynamically (works for 40L/256E, 48L/512E, or pruned!)
    split = False
    if has_nextn or meta0.get("qwen4exp.block_count") == 40:
        split = _split_qwen4_projections(where)
    # For a capable runtime, keep only the dense conversions and indexes.
    # Older builds still need the same contiguous projection GGUF as before.
    previous = {}
    if audit and (out / "wizza_pack_meta.json").is_file():
        previous = json.loads((out / "wizza_pack_meta.json").read_bytes())
        direct_views = direct_views or previous.get("projection_views") == 1
    use_views = direct_views and (has_nextn or split) and all(
        g.path == primary for name, (g, _) in where.items() if name.startswith("blk.") or name in OUTPUT_MIXER)
    needs_projections = (has_nextn or split) and not use_views
    if audit and direct_views and not use_views:
        raise ValueError("Unsupported direct projection layout for index recovery")
    if needs_projections and not audit and not allow_projection_copy:
        raise ValueError("Unsupported direct projection layout. Refusing to duplicate GGUF weights.")
    experts_by_layer: dict[int, dict[str, tuple[WizzaGgufFile, GgufTensor]]] = {}
    for name, (g, t) in where.items():
        m = EXPERT_TENSOR_RE.match(name)
        if m:
            layer_i = int(m.group(1))
            role = m.group(2)
            experts_by_layer.setdefault(layer_i, {})[role] = (g, t)

    if not experts_by_layer:
        raise ValueError(f"{primary.name}: no routed MoE expert tensors (blk.*.ffn_*_exps.weight) found")

    n_layers = max(experts_by_layer.keys()) + 1
    if len(experts_by_layer) != n_layers:
        missing_l = sorted(set(range(n_layers)) - set(experts_by_layer.keys()))
        raise ValueError(f"Missing MoE expert layer(s): {missing_l}")

    n_expert = 0
    for l in range(n_layers):
        roles = experts_by_layer[l]
        for r in ("gate", "up", "down"):
            if r not in roles:
                raise ValueError(f"Layer {l} missing ffn_{r}_exps.weight")
        # GGUF shape for 3D expert tensor is (ne0, ne1, n_expert)
        ne_l = roles["gate"][1].dims[-1]
        if n_expert == 0:
            n_expert = ne_l
        elif ne_l != n_expert:
            raise ValueError(f"Layer {l} has {ne_l} experts, expected {n_expert}")

    emit(f"[wizza-pack] Detected qwen4exp ({n_layers} layers, {n_expert} experts/layer) — packing dense weights & index...")

    if not audit:
        out.mkdir(parents=True, exist_ok=True)
    dense_tmp = out / "dense.bin.tmp"
    index_tmp = out / "index.txt.tmp"
    ne_tmp = out / "native_experts.txt.tmp"
    conv_tmp = out / "conversions.json.tmp"
    tok_tmp = out / "tokenizer.tmp"
    if not audit and tok_tmp.exists():
        shutil.rmtree(tok_tmp, ignore_errors=True)

    # Open read-only binary handles for all shards (zero mmap buffer-lifetime pitfalls)
    fhs = {g.path: g.path.open("rb") for g in files}

    conversions: list[dict[str, Any]] = []
    index_rows: list[str] = []
    cur_off = 0
    max_ndims = 2

    try:
        non_expert_names = sorted(
            [n for n in where if not EXPERT_TENSOR_RE.match(n) and n not in EXCLUDED_PACK_TENSORS],
            key=_sort_tensor_key,
        )
        for n in non_expert_names:
            if len(where[n][1].dims) > 2:
                max_ndims = max(max_ndims, len(where[n][1].dims))

        index_ver = 4 if max_ndims >= 3 else 3
        zeros = b"\x00" * PACK_ALIGN

        with ((out / "dense.bin").open("rb") if audit else dense_tmp.open("wb")) as df:
            for name in non_expert_names:
                g, t = where[name]
                ne0 = t.dims[0] if len(t.dims) >= 1 else 0
                ne1 = t.dims[1] if len(t.dims) >= 2 else 0
                ne2 = t.dims[2] if len(t.dims) >= 3 else 0

                if _needs_dense_pack(t):
                    fh_in = fhs[g.path]
                    start = g.data_start + t.offset
                    fh_in.seek(start)
                    pad = (-cur_off) & (PACK_ALIGN - 1)
                    if pad:
                        if audit:
                            df.seek(pad, os.SEEK_CUR)
                        else:
                            df.write(zeros[:pad])
                        cur_off += pad
                    src_off = cur_off
                    if t.type_name in FLOAT_TYPES and _target_form(name) in (None, t.type_name):
                        kind, nb = INDEX_KIND[t.type_name], t.nbytes
                        _copy_dense_bytes(fh_in, df, nb, name, audit)
                    else:
                        buf = fh_in.read(t.nbytes)
                        if len(buf) != t.nbytes:
                            raise IOError(f"{g.path.name}: short read on tensor '{t.name}'")
                        kind, payload, rec = _convert_dense_tensor(
                            t, np.frombuffer(buf, dtype=np.uint8), compat_bf16=compat_bf16)
                        if rec is not None:
                            rec["shard"] = g.path.name
                            conversions.append(rec)
                        nb = len(payload)
                        if audit:
                            if df.read(nb) != payload:
                                raise ValueError(f"dense.bin mismatch at {name}")
                        else:
                            df.write(payload)
                    cur_off += nb
                    if index_ver >= 4:
                        index_rows.append(f"{name} 0 {kind} {src_off} {nb} {src_off} {nb} {ne0} {ne1} {ne2} 0 0 1 0 0 0 0 0 0 0")
                    else:
                        index_rows.append(f"{name} 0 {kind} {src_off} {nb} {src_off} {nb} {ne0} {ne1} 0 0 1 0 0 0 0 0 0 0")
                else:
                    # Shape-only entry: served directly from GGUF by NativeDense / NativeHead / NativeEmbedding
                    dst_at = ((cur_off + PACK_ALIGN - 1) // PACK_ALIGN) * PACK_ALIGN
                    if index_ver >= 4:
                        index_rows.append(f"{name} 0 0 0 0 {dst_at} 0 {ne0} {ne1} {ne2} 8 0 32 0 0 0 0 0 0 0")
                    else:
                        index_rows.append(f"{name} 0 0 0 0 {dst_at} 0 {ne0} {ne1} 8 0 32 0 0 0 0 0 0 0")

            # Final align pad so pool size is exact multiple of 64
            end_pad = (-cur_off) & (PACK_ALIGN - 1)
            if end_pad:
                if not audit:
                    df.write(zeros[:end_pad])
                cur_off += end_pad
            if not audit:
                df.flush()
                os.fsync(df.fileno())
    finally:
        for fh in fhs.values():
            fh.close()

    # Build native_experts.txt (v3, v4 if a layer spans shards, v5 if Hadamard-folded)
    if side_scales(where):
        raise ValueError("External expert scales require the GGUF backend")
    had_text = _build_hadamard_spec(meta0, n_layers)
    split_inside_layer = False
    ne_lines: list[str] = []
    running_off = 0
    for l in range(n_layers):
        roles = experts_by_layer[l]
        g_g, t_g = roles["gate"]
        g_u, t_u = roles["up"]
        g_d, t_d = roles["down"]
        if (n_expert <= 0 or len(t_g.dims) != 3 or t_g.dims != t_u.dims or
                t_d.dims != (t_g.dims[1], t_g.dims[0], n_expert)):
            raise ValueError(f"Layer {l}: expert gate, up and down shapes disagree")
        for proj in (t_g, t_u, t_d):
            if proj.dims[0] % GGML_TYPES[proj.type_id][1]:
                raise ValueError(f"Unsupported block alignment in {proj.name}")
        gu_type = gu_format(t_g.type_id, t_u.type_id, t_d.type_id)
        if gu_type < 0 or (gu_type >= 200 and (n_layers not in (40, 48) or had_text is not None)):
            raise ValueError(f"Layer {l}: unsupported gate ({t_g.type_name}) and up ({t_u.type_name})")
        d_type = t_d.type_id
        gate_bytes = t_g.nbytes // n_expert
        up_bytes = t_u.nbytes // n_expert
        down_bytes = t_d.nbytes // n_expert
        blob_bytes = gate_bytes + up_bytes + down_bytes
        gate_off = g_g.data_start + t_g.offset
        up_off = g_u.data_start + t_u.offset
        down_off = g_d.data_start + t_d.offset

        sh_names = [
            "" if g_g.path == primary else g_g.path.name,
            "" if g_u.path == primary else g_u.path.name,
            "" if g_d.path == primary else g_d.path.name,
        ]
        shard_col = ""
        if sh_names[0] == sh_names[1] == sh_names[2]:
            if sh_names[0]:
                shard_col = " " + sh_names[0]
        else:
            split_inside_layer = True
            shard_col = " " + ",".join(sh_names)

        ne_lines.append(f"{l} {gu_type} {d_type} {running_off} {blob_bytes} {gate_off} {up_off} {down_off}{shard_col}")
        running_off += blob_bytes * n_expert

    ne_ver = 5 if had_text is not None else (4 if split_inside_layer else 3)
    ne_header = (
        f"# wizza native experts v{ne_ver}: layer gu_type d_type offset blob_bytes gate_off up_off down_off [shard] "
        f"(n_expert {n_expert}, total {running_off}; absolute offsets in {primary.name}, or in the named shard beside it)\n"
    )

    idx_header = (
        f"# wizza pack index v{index_ver} -- generated by tools/wizza_autopack.py from {primary.name}\n"
        f"# align {PACK_ALIGN} pool {cur_off} tensors {len(index_rows)}\n"
    )

    meta_payload = {
        "schema": 2,
        "tool": "tools/wizza_autopack.py",
        "wizza_version": "2.5.22",
        "arch": arch,
        "n_layers": n_layers,
        "n_expert": n_expert,
        "dense_bytes": cur_off,
        "n_tensors": len(index_rows),
        "n_converted": len(conversions),
        "source_shards": signature,
    }
    if use_views:
        meta_payload["projection_views"] = 1
        layout = meta_payload["projection_index"] = _projection_layout(where)
        if "projection_index" in previous and previous["projection_index"] != layout:
            raise ValueError("Direct projection layout mismatch. Verify the GGUF before rebuilding.")
        emit(f"[wizza-pack] Direct GGUF: {layout['count']} projection views, "
             f"{len(layout['output_mixer'])} output mixer weights, no sidecar")
    if needs_projections:
        # The CUDA loader enumerates every eligible matrix in its dense input, including
        # any NextN tail. Supply only trunk matrices. Experts stay in the source GGUF.
        path = out / ("native_projections.bin" if audit else "native_projections.bin.tmp")
        # A v2 cache may be audited even after loss of its manifest. Only
        # accept the old directory when the entire file verifies byte for byte.
        mixer = {n for n in OUTPUT_MIXER if n in where and where[n][1].type_name == "Q8_0"}
        if audit and mixer:
            cached = WizzaGgufFile(path, load_arrays=set())
            if not any(t.name in OUTPUT_MIXER for t in cached.tensors):
                mixer.clear()
        views = [where[n] for n in non_expert_names
                 if (n.startswith("blk.") or n in mixer) and len(where[n][1].dims) == 2]
        meta_payload["projection_version"] = 3 if mixer else 2
        meta_payload["projection_bytes"] = _native_projections(views, path, audit, meta0, n_layers)
    if audit:
        if (out / "dense.bin").stat().st_size != cur_off:
            raise ValueError("dense.bin length differs from the generated index")
        _check_tokenizer(out, meta0)
        token_map = _build_engram_token_map(meta0)
        map_path = out / "engram_token_map.bin"
        if map_path.exists() != (token_map is not None) or (
                token_map is not None and map_path.read_bytes() != token_map.tobytes()):
            raise ValueError("Engram token map differs from GGUF")
        names = ("index.txt", "native_experts.txt")
        if index_mode == "repair":
            raw = [(header + "\n".join(rows) + "\n").encode("utf-8")
                   for header, rows in ((idx_header, index_rows), (ne_header, ne_lines))]
        else:
            raw = [(out / name).read_bytes() for name in names]
            for data, expected, label in zip(raw, (index_rows, ne_lines), names):
                lines = data.decode("utf-8").splitlines()
                rows = [line.split() for line in lines if line.strip() and not line.lstrip().startswith("#")]
                if rows != [line.split() for line in expected]:
                    raise ValueError(f"{label} does not match GGUF layout")
            idx = raw[0].decode("utf-8").splitlines()
            ne = raw[1].decode("utf-8").splitlines()
            if (len(idx) < 2 or not ne or not idx[0].endswith(" from " + primary.name)
                    or not re.match(rf"^# (?:strata|wizza) pack index v{index_ver}\b", idx[0])
                    or idx[1] != idx_header.splitlines()[1]
                    or ne[0].replace("# strata ", "# wizza ", 1) != ne_header.rstrip()):
                raise ValueError("Unexpected index version, source name, or layout header")
        if (out / "hadamard.txt").exists() != (had_text is not None):
            raise ValueError("Hadamard layout mismatch")
        if had_text is not None and (out / "hadamard.txt").read_text("utf-8") != had_text:
            raise ValueError("Hadamard signs mismatch")
        if compute_source_fingerprint(primary) != signature:
            raise ValueError("GGUF changed during verification")
        meta_payload["index_sha256"] = _index_digests(*raw)
        if index_mode == "repair":
            for name, data in zip(names, raw):
                _atomic_bytes(out / name, data)
        if index_mode != "verify":
            _publish_manifest(out / "wizza_pack_meta.json", meta_payload)
        reason = {"verify": "index verified", "upgrade": "index verified and manifest upgraded",
                  "repair": "native tables regenerated from GGUF"}[index_mode]
        emit(f"[wizza-pack] {reason}: {len(index_rows)} tensors, {n_layers*n_expert} experts, {cur_off} dense bytes")
        return AutoPackResult(out, primary, False, n_layers, n_expert, cur_off, len(index_rows),
                              len(conversions), round(time.perf_counter() - t0, 3), reason)

    if compute_source_fingerprint(primary) != signature:
        raise ValueError("GGUF changed while building the pack")
    _export_tokenizer(meta0, tok_tmp)
    tok_dst = out / "tokenizer"
    if tok_dst.exists():
        shutil.rmtree(tok_dst)
    tok_tmp.replace(tok_dst)

    # Optional Engram token map
    tmap = _build_engram_token_map(meta0)
    tmap_dst = out / "engram_token_map.bin"
    if tmap is not None:
        tmap_tmp = out / "engram_token_map.bin.tmp"
        tmap_tmp.write_bytes(tmap.tobytes())
        tmap_tmp.replace(tmap_dst)
    elif tmap_dst.exists():
        tmap_dst.unlink()

    # Optional Hadamard spec
    had_dst = out / "hadamard.txt"
    if had_text is not None:
        had_tmp = out / "hadamard.txt.tmp"
        had_tmp.write_text(had_text, encoding="utf-8", newline="\n")
        had_tmp.replace(had_dst)
    elif had_dst.exists():
        had_dst.unlink()

    # Write index, conversions, meta, then publish dense.bin and FINALLY native_experts.txt
    index_tmp.write_text(idx_header + "\n".join(index_rows) + "\n", encoding="utf-8", newline="\n")
    conv_payload = {
        "schema": 1,
        "tool": "tools/wizza_autopack.py",
        "compat_bf16": bool(compat_bf16),
        "source_shards": [{"name": s.name, "size": s.stat().st_size} for s in shards],
        "tensors": conversions,
    }
    conv_tmp.write_text(json.dumps(conv_payload, indent=1) + "\n", encoding="utf-8", newline="\n")

    ne_tmp.write_text(ne_header + "\n".join(ne_lines) + "\n", encoding="utf-8", newline="\n")

    if needs_projections:
        (out / "native_projections.bin.tmp").replace(out / "native_projections.bin")
    dense_tmp.replace(out / "dense.bin")
    index_tmp.replace(out / "index.txt")
    conv_tmp.replace(out / "conversions.json")
    meta_payload["index_sha256"] = _index_digests((out / "index.txt").read_bytes(), ne_tmp.read_bytes())
    ne_tmp.replace(out / "native_experts.txt")
    _publish_manifest(out / "wizza_pack_meta.json", meta_payload)

    elapsed = round(time.perf_counter() - t0, 2)
    emit(
        f"[wizza-pack] Ready in {elapsed:.1f}s -> {out} "
        f"(dense={cur_off / 1048576:.1f} MiB, {len(index_rows)} tensors, {len(conversions)} converted, "
        f"{n_layers}L x {n_expert}E)"
    )
    return AutoPackResult(
        pack_dir=out,
        primary_gguf=primary,
        rebuilt=True,
        n_layers=n_layers,
        n_expert=n_expert,
        dense_bytes=cur_off,
        n_tensors=len(index_rows),
        n_converted=len(conversions),
        elapsed_s=elapsed,
        reason="packed successfully",
    )


def ensure_wizza_pack(
    primary_gguf: Path,
    pack_dir: Path | None = None,
    *,
    direct_views: bool = False,
    allow_projection_copy: bool = True,
    force: bool = False,
    log: Callable[[str], None] | None = None,
) -> AutoPackResult:
    """Ensure a valid Wizza `pack/` exists for `primary_gguf`, auto-packing if needed."""
    p = Path(primary_gguf).resolve()
    if _is_nemo(p):
        return _nemo_result(p, Path(pack_dir).resolve() if pack_dir is not None else None,
                            "force" if force else None, log)
    target = Path(pack_dir).resolve() if pack_dir is not None else (p.parent / "pack")
    if not force and (target / "wizza_pack_meta.json").is_file():
        ok, reason = pack_is_valid(target, p)
        if ok:
            if direct_views:
                meta = json.loads((target / "wizza_pack_meta.json").read_bytes())
                if meta.get("projection_views") == 1 and "projection_index" not in meta:
                    return build_wizza_pack(p, target, index_mode="upgrade", log=log,
                                            direct_views=True, allow_projection_copy=False)
            return AutoPackResult(target, p, False, 0, 0, (target / "dense.bin").stat().st_size, 0, 0, 0, reason)
        if reason == "direct projection layout mismatch":
            raise ValueError("Direct projection layout mismatch. Verify the GGUF before rebuilding.")
        if direct_views and reason in {"missing native_projections.bin", "native projection size mismatch"}:
            # Audit every dense byte, tokenizer and both indexes before changing the manifest.
            # Leave any partial sidecar alone. A failed audit must not overwrite user weights.
            meta = json.loads((target / "wizza_pack_meta.json").read_bytes())
            if (meta.get("schema") in (1, 2) and meta.get("arch") == "qwen4exp"
                    and meta.get("n_layers") == 40 and meta.get("source_shards") == compute_source_fingerprint(p)):
                return build_wizza_pack(p, target, index_mode="upgrade", log=log,
                                        direct_views=True, allow_projection_copy=False)
        if reason in {"missing index.txt", "missing native_experts.txt", "native index digest mismatch"}:
            # Only reuse a matching source. Never fall back to overwriting weights on audit failure.
            meta = json.loads((target / "wizza_pack_meta.json").read_text("utf-8"))
            if meta.get("schema") == 2 and meta.get("source_shards") == compute_source_fingerprint(p):
                return build_wizza_pack(p, target, index_mode="repair", log=log,
                                        direct_views=direct_views, allow_projection_copy=allow_projection_copy)
    return build_wizza_pack(p, target, compat_bf16=True, force=force, log=log, direct_views=direct_views,
                            allow_projection_copy=allow_projection_copy)


def _cli_main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Wizza Engine v2.5.22 | Auto-Packer for qwen4exp and NemoChonk GGUFs")
    ap.add_argument("--gguf", required=True, help="Path to primary .gguf (or shard 00001-of-NNNNN)")
    ap.add_argument("--out", default="", help="Output pack directory (default: <gguf-dir>/pack)")
    actions = ap.add_mutually_exclusive_group()
    actions.add_argument("--force", action="store_true", help="Force rebuild even if existing pack is valid")
    actions.add_argument("--verify-index", dest="index_mode", action="store_const", const="verify",
                         help="Read-only GGUF layout and dense payload audit")
    actions.add_argument("--repair-index", dest="index_mode", action="store_const", const="repair",
                         help="Regenerate native indexes after checking existing dense bytes and tokenizer")
    actions.add_argument("--upgrade-index", dest="index_mode", action="store_const", const="upgrade", help="Audit and add index checksums without rewriting weights")
    ap.add_argument("--direct-views", action="store_true",
                    help="Use a 40+1 GGUF trunk in place (requires projection-views-v1 in the runtime)")
    ap.add_argument("--no-compat-bf16", action="store_true", help="Refuse quantized->BF16 dense conversions")
    ns = ap.parse_args(argv)

    gguf_p = Path(ns.gguf).resolve()
    try:
        if _is_nemo(gguf_p):
            _nemo_result(gguf_p, Path(ns.out).resolve() if ns.out else None,
                         "force" if ns.force else ns.index_mode, print)
            return 0
    except (OSError, ValueError, KeyError, struct.error) as exc:
        print(f"[wizza-pack] {exc}", file=sys.stderr)
        return 1
    out_p = Path(ns.out).resolve() if ns.out else (gguf_p.parent / "pack")
    res = build_wizza_pack(
        gguf_p,
        out_p,
        compat_bf16=(not ns.no_compat_bf16),
        force=ns.force,
        index_mode=ns.index_mode,
        direct_views=ns.direct_views,
        log=lambda m: print(m, flush=True),
    )
    if not res.rebuilt and not ns.index_mode:
        print(f"[wizza-pack] Already valid ({res.reason}): {res.pack_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
