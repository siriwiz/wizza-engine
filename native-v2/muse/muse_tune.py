"""Per-installation Muse Glimmer Native v2 measurements. No chat data goes into probes or cache."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

from muse_native_decoder import MuseDecoder, NATIVE_REL

ROOT = Path(__file__).resolve().parents[2]

PROBES = (
    "Give a short example in Python of a generator that streams chunks from a file.",
    "Explain in everyday language how a refrigerator moves heat from one place to another.",
    "Return the first forty multiples of three as a JSON array.",
)


def _stamp(path: Path) -> list:
    st = path.stat()
    return [str(path.resolve()), st.st_size, st.st_mtime_ns]


def profile_path(cfg: dict, context: int, draft: Path | str | None = None) -> Path:
    target = Path(cfg["muse_target"]).resolve()
    files: list[Path] = []
    for cand in (
        target,
        Path(draft).resolve() if draft else None,
        ROOT / NATIVE_REL,
        Path(__file__),
        Path(__file__).with_name("muse_native_decoder.py"),
    ):
        if cand is not None and cand.is_file():
            files.append(cand)
    extra_env = cfg.get("env") or {}
    env_keys = (
        "WIZZA_MUSE_KV",
        "WIZZA_MUSE_DENSE",
        "WIZZA_MUSE_WAIT",
        "WIZZA_MUSE_DRAFT_WINDOW",
        "WIZZA_MUSE_TP",
        "WIZZA_MUSE_GPUS",
        "WIZZA_RTX_PROFILE",
    )
    env_sig = [os.getenv(k, extra_env.get(k, "")) for k in env_keys]
    key = [
        cfg.get("muse_hardware"),
        env_sig,
        int(context),
        [_stamp(p) for p in files],
    ]
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode("utf-8")).hexdigest()
    return ROOT / "cache" / "muse-autotune" / f"{digest}.json"


def save(path: Path, result: dict) -> None:
    tmp = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as f:
            tmp = Path(f.name)
            json.dump(result, f)
        tmp.replace(path)
    except OSError:
        if tmp is not None:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass


def measure(d) -> tuple[list[list[int]], float]:
    params = dict(temperature=0, top_k=1, seed=42, prefix_reuse=False)
    list(d.tokens(d.tok.encode("Write a list of ten flowers."), params, 12))
    outputs: list[list[int]] = []
    seconds = 0.0
    for prompt in PROBES:
        ids = d.tok.encode(prompt)
        start = time.perf_counter()
        outputs.append(list(d.tokens(ids, params, 48)))
        elapsed = time.perf_counter() - start
        seconds += max(0.0, elapsed - float(getattr(d, "ttft", 0.0)))
    count = sum(max(0, len(seq) - 1) for seq in outputs)
    if count < 48 or seconds <= 0.0:
        raise ValueError("Calibration sample too short")
    return outputs, round(count / seconds, 3)


def _reset_stats(d) -> None:
    for attr in ("prefilled", "accepted", "offered", "verify_batches", "prefill_batches"):
        if hasattr(d, attr):
            setattr(d, attr, 0)


def _load_cache(path: Path) -> dict | None:
    try:
        saved = json.loads(path.read_bytes())
        winner = saved["winner"]
        rates = saved["rates"]
        if winner not in ("direct", "dflash2") or not isinstance(rates, dict):
            return None
        r0 = float(rates["0"])
        if not (0.0 < r0 < 1e6):
            return None
        if winner == "dflash2":
            rdf = float(rates["dflash2"])
            if saved.get("exact") is not True or not (1.03 * r0 < rdf < 1e6):
                return None
        return saved
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return None


def _emit(tag: str, message: str) -> None:
    try:
        from wizza_native_display import event
        event(tag, message)
    except Exception:
        pass


def select(cfg: dict, context: int):
    target = cfg["muse_target"]
    draft = cfg.get("muse_draft")
    extra_env = cfg.get("env")
    draft_win_env = os.getenv("WIZZA_MUSE_DRAFT_WINDOW", "").strip()
    fixed_win = int(draft_win_env) if draft_win_env.isdigit() else None
    df_env = os.getenv("WIZZA_MUSE_DFLASH2", "auto").strip().lower()
    race_env = os.getenv("WIZZA_MUSE_RACE", "1").strip().lower()

    def open_direct(source: str, rates: dict | None = None, **extra):
        d = MuseDecoder(target, context, draft=None, draft_window=None, extra_env=extra_env)
        _reset_stats(d)
        info = dict(source=source, winner="direct", window=0, confidence=False, rates=rates or {})
        info.update(extra)
        return d, info

    def format_rates(r_direct: float, r_df: float, winner: str, win: int) -> dict[str, float]:
        out = {"0": r_direct, "dflash2": r_df}
        if winner == "dflash2" and win > 0:
            out[str(win)] = r_df
        return out

    if not draft or df_env in ("0", "off", "false", "no"):
        return open_direct("direct")

    draft_path = Path(draft)
    if not draft_path.is_file() or context < 128:
        return open_direct("unavailable")

    should_race = bool(cfg.get("muse_race")) and df_env in ("", "auto") and race_env not in ("0", "off", "false", "no") and fixed_win is None
    if not should_race:
        d_df = None
        try:
            d_df = MuseDecoder(target, context, draft=draft, draft_window=fixed_win, extra_env=extra_env)
            _reset_stats(d_df)
            win = int(fixed_win or getattr(d_df, "max_draft", 0))
            return d_df, dict(source="forced", winner="dflash2", window=win, confidence=False, rates={})
        except (RuntimeError, ValueError, OSError, MemoryError, KeyError) as exc:
            if d_df is not None:
                d_df.close()
            _emit("WARN", f"Muse DFlash2 unavailable ({type(exc).__name__}) · falling back to Direct")
            return open_direct("fallback", error=type(exc).__name__)

    path = profile_path(cfg, context, draft_path)
    cached = _load_cache(path)
    if cached is not None:
        rates = dict(cached["rates"])
        if cached["winner"] == "direct":
            return open_direct("cached", rates, exact=bool(cached.get("exact", False)))
        d_df = None
        try:
            d_df = MuseDecoder(target, context, draft=draft, draft_window=fixed_win, extra_env=extra_env)
            if not getattr(d_df, "has_draft", False):
                d_df.close()
                return open_direct("unavailable", rates)
            _reset_stats(d_df)
            win = int(getattr(d_df, "max_draft", 0))
            rdf = float(rates["dflash2"])
            return d_df, dict(
                source="cached",
                winner="dflash2",
                window=win,
                confidence=False,
                exact=True,
                rates=format_rates(float(rates["0"]), rdf, "dflash2", win),
            )
        except (RuntimeError, ValueError, OSError, MemoryError, KeyError) as exc:
            if d_df is not None:
                d_df.close()
            _emit("WARN", f"Muse DFlash2 unavailable ({type(exc).__name__}) · falling back to Direct")
            return open_direct("fallback", rates, error=type(exc).__name__)

    # Uncached measured race: Direct vs DFlash2
    r_direct = 0.0
    d_ref = None
    d_df = None
    try:
        _emit("TUNE", f"Comparing Muse Direct and DFlash2 · {context:,} context")
        d_ref = MuseDecoder(target, context, draft=None, draft_window=None, extra_env=extra_env)
        ref_out, r_direct = measure(d_ref)
        d_ref.close()
        d_ref = None

        d_df = MuseDecoder(target, context, draft=draft, draft_window=fixed_win, extra_env=extra_env)
        if not getattr(d_df, "has_draft", False):
            d_df.close()
            d_df = None
            return open_direct("unavailable", {"0": r_direct})

        df_out, r_df = measure(d_df)
        exact = df_out == ref_out
        winner = "dflash2" if (exact and r_df > 1.03 * r_direct) else "direct"
        win = int(getattr(d_df, "max_draft", 0))
        saved_rates = {"0": r_direct, "dflash2": r_df}
        save(path, dict(winner=winner, exact=exact, rates=saved_rates, window=(win if winner == "dflash2" else 0), context=int(context)))

        if winner == "dflash2":
            _reset_stats(d_df)
            return d_df, dict(
                source="measured",
                winner="dflash2",
                window=win,
                confidence=False,
                exact=True,
                rates=format_rates(r_direct, r_df, "dflash2", win),
            )
        d_df.close()
        d_df = None
        return open_direct(
            "measured",
            saved_rates,
            exact=exact,
            reason=("mismatch" if not exact else "slower"),
        )
    except (RuntimeError, ValueError, OSError, MemoryError, KeyError) as exc:
        if d_ref is not None:
            d_ref.close()
        if d_df is not None:
            d_df.close()
        _emit("WARN", f"Muse DFlash2 unavailable ({type(exc).__name__}) · falling back to Direct")
        print(f"[wizza] WARN: {exc}", flush=True)
        return open_direct("fallback", ({"0": r_direct} if r_direct > 0.0 else {}), error=type(exc).__name__)
