"""Wave 3 verification: Standalone DMTP-5 rescore accuracy, greedy parity vs Direct, and speed vs DFlash2."""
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
MTP_Q4 = ROOT / "models" / "mistral5-nano-iq2-xxs" / "mtp-NemoChonk-Wizza-Q4.gguf"
PROMPTS = [
    ("Coding", "Write a compact Python LRU cache class using OrderedDict with get and put methods."),
    ("JSON", "Return a JSON array of the first 25 Fibonacci numbers."),
    ("Reasoning", "A bat and a ball cost $1.10 total. The bat costs $1.00 more than the ball. Explain step by step how much the ball costs."),
]


def bench_mode(label, draft_mode, env_extra=None):
    from nemo_native_decoder import Decoder
    env_extra = env_extra or {}
    saved = {k: os.environ.get(k) for k in env_extra}
    for k, v in env_extra.items():
        os.environ[k] = v
    try:
        d = Decoder(MODEL, context=131072, draft=draft_mode)
        try:
            outs = {}
            tot_tok = 0
            tot_s = 0.0
            tot_acc = 0
            tot_off = 0
            for name, text in PROMPTS:
                ids = d.encode(text)
                t0 = time.perf_counter()
                out = list(d.tokens(ids, dict(temperature=0, top_k=1, seed=42), 96, reuse=False))
                dt = time.perf_counter() - t0 - d.ttft
                outs[name] = out
                tot_tok += max(0, len(out) - 1)
                tot_s += max(1e-6, dt)
                tot_acc += d.accepted
                tot_off += d.offered
            rate = tot_tok / max(1e-6, tot_s)
            acc_pct = 100.0 * tot_acc / max(1, tot_off) if tot_off else 0.0
            print(f"[{label}] dec={rate:.2f} tok/s accept={tot_acc}/{tot_off} ({acc_pct:.1f}%) "
                  f"slots={d.slots} dmtp={getattr(d, 'dmtp_active', False)} vmm={d.vmm_stats()}", flush=True)
            return outs, rate, acc_pct
        finally:
            d.close()
    finally:
        for k, old in saved.items():
            if old is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old


def test_rescore_probe():
    import wizza_nemo as pack
    from nemo_native_decoder import Decoder
    orig_native = pack.NATIVE
    probe_rel = Path("bin/nemo-native-v2") / ("probe.dll" if os.name == "nt" else "probe.so")
    if (ROOT / probe_rel).is_file():
        pack.NATIVE = str(probe_rel)
    try:
        d = Decoder(MODEL, context=4096, draft="dmtp5")
    finally:
        pack.NATIVE = orig_native
    try:
        L = d.lib
        assert getattr(d, "dmtp_active", False), "DMTP-5 did not activate"
        if not hasattr(L, "nc_dmtp_rescore_probe"):
            print("SKIP rescore probe: production DLL without WIZZA_NEMO_TEST")
            return
        L.nc_dmtp_rescore_probe.argtypes = [c.c_void_p, c.c_void_p, c.c_void_p, c.c_int, c.POINTER(c.c_int), c.POINTER(c.c_float)]
        ids = d.encode("Explain why TCP uses a three-way handshake.")
        d.check(L.nc_reset(d.p))
        for tok in ids[:-1]:
            d.check(L.nc_run(d.p, tok, 0))
        d.check(L.nc_run(d.p, ids[-1], 1))
        logits = np.empty(262144, dtype=np.float32)
        d.check(L.nc_logits(d.p, logits.ctypes.data))
        cands = np.argsort(-logits)[:64].astype(np.int32)
        out_tok = c.c_int(-1)
        out_prob = c.c_float(-1.0)
        rc = L.nc_dmtp_rescore_probe(d.p, None, cands.ctypes.data, 64, c.byref(out_tok), c.byref(out_prob))
        assert rc == 0, f"rescore probe failed rc={rc}"
        ref_tok = int(cands[0])
        sub = logits[cands]
        ref_prob = float(1.0 / np.sum(np.exp(sub - sub.max())))
        err = abs(out_prob.value - ref_prob)
        print(f"[RESCORE_PROBE] ref_tok={ref_tok} got_tok={out_tok.value} ref_p={ref_prob:.6f} got_p={out_prob.value:.6f} err={err:.2e}")
        assert out_tok.value == ref_tok and err < 1e-4, f"Rescore mismatch: {out_tok.value} vs {ref_tok}, err={err}"
        print("PASS DMTP-5 exact rescore matches tiled Q5_K target LM head (<1e-4)")
    finally:
        d.close()


def main():
    assert MODEL.is_file() and MTP_Q4.is_file(), "Missing model or MTP Q4 sidecar"
    if "--rescore" in sys.argv:
        test_rescore_probe()
    ref_outs, ref_rate, _ = bench_mode("DIRECT", None)
    dmtp_outs, dmtp_rate, dmtp_acc = bench_mode("DMTP-5", "dmtp5", {"WIZZA_NEMO_MTP_Q4": str(MTP_Q4)})
    for name, _ in PROMPTS:
        assert dmtp_outs[name] == ref_outs[name], (
            f"Greedy mismatch on {name}!\nref ={ref_outs[name][:20]}\ndmtp={dmtp_outs[name][:20]}"
        )
    print(f"PASS DMTP-5 100% bit-exact greedy parity vs Direct! ({ref_rate:.2f} -> {dmtp_rate:.2f} tok/s, acc={dmtp_acc:.1f}%)")
    if "--compare-dflash" in sys.argv:
        df_outs, df_rate, df_acc = bench_mode("DFLASH2", "pack")
        for name, _ in PROMPTS:
            assert df_outs[name] == ref_outs[name], f"DFlash2 mismatch on {name}"
        print(f"SUMMARY: Direct={ref_rate:.2f} | DMTP-5={dmtp_rate:.2f} ({dmtp_acc:.1f}%) | DFlash2={df_rate:.2f} ({df_acc:.1f}%)")


if __name__ == "__main__":
    main()
