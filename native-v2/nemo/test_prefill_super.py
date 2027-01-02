"""Wave 2 verification: super-chunk overlapped prefill parity and throughput."""
import ctypes as c
import os
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "server"))
sys.path.insert(0, str(ROOT / "native-v2" / "nemo"))

MODEL = ROOT / "models" / "mistral5-nano-ud-iq2-xxs" / "NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"


def _run_prefill_logits(ids, stream_pf):
    from nemo_native_decoder import Decoder
    saved = os.environ.get("WIZZA_NEMO_STREAM_PREFILL")
    os.environ["WIZZA_NEMO_STREAM_PREFILL"] = str(stream_pf)
    try:
        d = Decoder(MODEL, context=131072, draft=None)
        try:
            L, p, ok = d.lib, d.p, d.check
            ok(L.nc_reset(p))
            n = len(ids)
            if stream_pf > 0 and n - 1 >= 64:
                j = 0
                while j < n - 1:
                    rem = (n - 1) - j
                    if j < 2048:
                        rem = min(rem, 2048 - j)
                    if rem >= 64:
                        take = min(d.stream_prefill_max, rem)
                        arr = (c.c_int * take)(*ids[j:j + take])
                        got = ok(L.nc_prefill(p, arr, take))
                        assert got == take, f"short prefill {got} != {take}"
                        j += take
                    else:
                        ok(L.nc_run(p, ids[j], 0))
                        j += 1
            else:
                for tok in ids[:-1]:
                    ok(L.nc_run(p, tok, 0))
            t0 = time.perf_counter()
            best = ok(L.nc_run(p, ids[-1], 1))
            dt_last = time.perf_counter() - t0
            logits = np.empty(262144, dtype=np.float32)
            ok(L.nc_logits(p, logits.ctypes.data))
            return best, logits, dt_last
        finally:
            d.close()
    finally:
        if saved is None:
            os.environ.pop("WIZZA_NEMO_STREAM_PREFILL", None)
        else:
            os.environ["WIZZA_NEMO_STREAM_PREFILL"] = saved


def _bench_prefill(ids, label, pf_prof=False, draft=None):
    from nemo_native_decoder import Decoder
    saved_sp = os.environ.get("WIZZA_NEMO_STREAM_PREFILL")
    saved_pr = os.environ.get("WIZZA_NEMO_PF_PROF")
    os.environ["WIZZA_NEMO_STREAM_PREFILL"] = "auto"
    os.environ["WIZZA_NEMO_PF_PROF"] = "1" if pf_prof else "0"
    try:
        d = Decoder(MODEL, context=131072, draft=draft)
        try:
            t0 = time.perf_counter()
            out = list(d.tokens(ids, dict(temperature=0, top_k=1, seed=42), 16, reuse=False))
            dt = time.perf_counter() - t0 - d.ttft
            dec = max(0, len(out) - 1) / max(1e-6, dt)
            pf = len(ids) / max(1e-6, d.ttft)
            print(f"[{label}] n={len(ids)} sp_max={d.stream_prefill_max} "
                  f"ttft={d.ttft:.3f}s prefill={pf:.1f} tok/s dec={dec:.1f} tok/s "
                  f"hits={100.0*d.hits/max(1,d.lookups):.1f}% out={out[:8]}", flush=True)
            return out, pf, d.ttft
        finally:
            d.close()
    finally:
        for k, old in (("WIZZA_NEMO_STREAM_PREFILL", saved_sp), ("WIZZA_NEMO_PF_PROF", saved_pr)):
            if old is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old


def main():
    from nemo_native_decoder import Decoder
    if not MODEL.is_file():
        print("SKIP: model not found")
        return
    d = Decoder(MODEL, context=4096, draft=None)
    try:
        seed = d.encode("Explain how GPU tensor cores accelerate quantized matrix multiplication in large language models. Include memory bandwidth math.")
    finally:
        d.close()
    base_ids = (seed * 800)

    if "--bench-only" not in sys.argv:
        # Parity checks against non-streaming reference (n=64, 512; and 2048/4096 stream vs stream=512).
        for n in (64, 512):
            ids = base_ids[:n]
            b_ref, l_ref, _ = _run_prefill_logits(ids, 0)
            b_new, l_new, _ = _run_prefill_logits(ids, 4096)
            cos = float(np.dot(l_ref, l_new) / (np.linalg.norm(l_ref) * np.linalg.norm(l_new) + 1e-12))
            max_diff = float(np.max(np.abs(l_ref - l_new)))
            print(f"[PARITY n={n}] ref={b_ref} new={b_new} cos={cos:.7f} max_diff={max_diff:.5f}", flush=True)
            assert cos >= 0.998, f"cos too low at n={n}: {cos}"
            assert b_ref == b_new, f"greedy mismatch at n={n}: {b_ref} vs {b_new}"

        for n in (2048, 4096):
            ids = base_ids[:n]
            b_s512, l_s512, _ = _run_prefill_logits(ids, 512)
            b_new, l_new, _ = _run_prefill_logits(ids, 4096)
            cos = float(np.dot(l_s512, l_new) / (np.linalg.norm(l_s512) * np.linalg.norm(l_new) + 1e-12))
            print(f"[PARITY n={n} vs sp512] s512={b_s512} sp4096={b_new} cos={cos:.7f}", flush=True)
            assert cos >= 0.998, f"cos too low at n={n}: {cos}"
            assert b_s512 == b_new, f"greedy mismatch at n={n}: {b_s512} vs {b_new}"

        # Warm-cache streaming prefill parity (regression test for n_borrow=64 vs pf_invalidate_tail threads).
        from nemo_native_decoder import Decoder as _Dec
        d_cold = _Dec(MODEL, context=131072, draft=None)
        try:
            os.environ["WIZZA_NEMO_STREAM_PREFILL"] = "0"
            d_w = d_cold
            L, p, ok = d_w.lib, d_w.p, d_w.check
            # Warm cache thoroughly with 3 short requests before running nc_prefill(96)!
            for txt in (
                "Give a short example in Python of a generator that streams chunks from a file.",
                "Explain in everyday language how a refrigerator moves heat from one place to another.",
                "Return the first forty multiples of three as a JSON array.",
            ):
                list(d_w.tokens(d_w.encode(txt), dict(temperature=0, top_k=1, seed=42), 48, reuse=False))
            warm_ids = base_ids[:96]
            ok(L.nc_reset(p))
            for tok in warm_ids[:-1]:
                ok(L.nc_run(p, tok, 0))
            b_wref = ok(L.nc_run(p, warm_ids[-1], 1))
            l_wref = np.empty(262144, dtype=np.float32)
            ok(L.nc_logits(p, l_wref.ctypes.data))
            # Now run streaming prefill on the SAME warm cache (all borrow_start..borrow_start+n_borrow-1 live!)
            ok(L.nc_reset(p))
            arr = (c.c_int * 95)(*warm_ids[:95])
            assert ok(L.nc_prefill(p, arr, 95)) == 95
            b_wnew = ok(L.nc_run(p, warm_ids[95], 1))
            l_wnew = np.empty(262144, dtype=np.float32)
            ok(L.nc_logits(p, l_wnew.ctypes.data))
            cos_w = float(np.dot(l_wref, l_wnew) / (np.linalg.norm(l_wref) * np.linalg.norm(l_wnew) + 1e-12))
            max_dw = float(np.max(np.abs(l_wref - l_wnew)))
            print(f"[PARITY warm n=96] ref={b_wref} new={b_wnew} cos={cos_w:.7f} max_diff={max_dw:.5f}", flush=True)
            assert cos_w >= 0.997 and b_wref == b_wnew, f"warm-cache prefill mismatch: {b_wref} vs {b_wnew} cos={cos_w}"
        finally:
            os.environ.pop("WIZZA_NEMO_STREAM_PREFILL", None)
            d_cold.close()

    draft_arg = "pack" if "--draft" in sys.argv else None
    use_prof = "--prof" in sys.argv
    _bench_prefill(base_ids[:4096], "PP4K", pf_prof=use_prof, draft=draft_arg)
    if "--long" in sys.argv:
        _bench_prefill(base_ids[:14926], "PP14.9K", pf_prof=use_prof, draft=draft_arg)
    print("PASS Wave 2 prefill super-chunk verification", flush=True)


if __name__ == "__main__":
    main()
