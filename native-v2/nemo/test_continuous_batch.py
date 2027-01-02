"""Wave 4 verification: Continuous batching (p=2, p=4) bit-exact parity vs p=1, park/restore, and aggregate tok/s."""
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
PROMPTS = [
    "List the planets in the solar system in order from the Sun.",
    "Write a Python function to reverse a singly linked list.",
    "Explain briefly what causes ocean tides on Earth.",
    "Return a JSON object with keys name, version, and features.",
]


def _run_solo(d, ids, n_gen):
    L, p, ok = d.lib, d.p, d.check
    ok(L.nc_reset(p))
    for tok in ids[:-1]:
        ok(L.nc_run(p, tok, 0))
    t0 = time.perf_counter()
    tok = ok(L.nc_run(p, ids[-1], 1))
    out = [tok]
    for _ in range(n_gen - 1):
        tok = ok(L.nc_run(p, tok, 1))
        out.append(tok)
    dt = time.perf_counter() - t0
    return out, len(out) / max(1e-6, dt)


def _run_concurrent(d, id_lists, n_gen):
    L, p, ok = d.lib, d.p, d.check
    ns = len(id_lists)
    assert ok(L.nc_set_slots(p, ns)) == ns
    cur_tok = [0] * ns
    for s, ids in enumerate(id_lists):
        arr = (c.c_int * len(ids))(*ids)
        cur_tok[s] = ok(L.nc_slot_prefill(p, s, arr, len(ids)))
    outs = [[t] for t in cur_tok]
    t0 = time.perf_counter()
    slot_arr = (c.c_int * ns)(*range(ns))
    tok_arr = (c.c_int * ns)()
    best_arr = (c.c_int * ns)()
    for _ in range(n_gen - 1):
        for s in range(ns):
            tok_arr[s] = cur_tok[s]
        ok(L.nc_slot_step_batch(p, slot_arr, tok_arr, ns, best_arr, None))
        for s in range(ns):
            cur_tok[s] = best_arr[s]
            outs[s].append(best_arr[s])
    dt = time.perf_counter() - t0
    agg = (ns * (n_gen - 1)) / max(1e-6, dt)
    return outs, agg


def _test_park_restore(d, ids, ref_out):
    L, p, ok = d.lib, d.p, d.check
    ok(L.nc_set_slots(p, 2))
    pref = ids[:-1]
    arr = (c.c_int * len(pref))(*pref)
    ok(L.nc_slot_prefill(p, 0, arr, len(pref)))
    park_id = L.nc_slot_park(p, 0, arr, len(pref))
    assert park_id > 0, f"slot_park failed: {park_id}"
    ok(L.nc_slot_discard(p, 0))
    assert L.nc_slot_pos(p, 0) == 0
    # Restore onto slot 1!
    got_pos = ok(L.nc_slot_restore(p, 1, c.c_uint64(park_id)))
    assert got_pos == len(pref), f"restore pos {got_pos} != {len(pref)}"
    slot_arr = (c.c_int * 1)(1)
    tok_arr = (c.c_int * 1)(ids[-1])
    best_arr = (c.c_int * 1)()
    out = []
    for i in range(len(ref_out)):
        ok(L.nc_slot_step_batch(p, slot_arr, tok_arr, 1, best_arr, None))
        out.append(best_arr[0])
        tok_arr[0] = best_arr[0]
    assert out == ref_out, f"Park/restore mismatch!\nref={ref_out[:12]}\ngot={out[:12]}"
    print(f"PASS Park->Discard->Restore (slot 0 -> slot 1, {len(pref)} tok) 100% bit-exact!", flush=True)


def main():
    from nemo_native_decoder import Decoder
    assert MODEL.is_file(), "Model not found"
    n_gen = 32
    d = Decoder(MODEL, context=16384, draft=None)
    try:
        id_lists = [d.encode(p) for p in PROMPTS]
        ref_outs = []
        p1_rates = []
        for s, ids in enumerate(id_lists):
            out, rate = _run_solo(d, ids, n_gen)
            ref_outs.append(out)
            p1_rates.append(rate)
        p1_avg = sum(p1_rates) / len(p1_rates)
        print(f"[p=1 solo avg] {p1_avg:.2f} tok/s", flush=True)

        for ns in (2, 4):
            outs, agg = _run_concurrent(d, id_lists[:ns], n_gen)
            for s in range(ns):
                assert outs[s] == ref_outs[s], (
                    f"p={ns} slot {s} mismatch!\nref={ref_outs[s][:12]}\ngot={outs[s][:12]}"
                )
            print(f"[p={ns} concurrent] agg={agg:.2f} tok/s ({agg/p1_avg:.2f}x vs p=1) — 100% bit-exact!", flush=True)

        _test_park_restore(d, id_lists[0], ref_outs[0][:16])
        # Verify p=1 still works cleanly after restoring max_slots=1
        d.check(d.lib.nc_set_slots(d.p, 1))
        out_after, rate_after = _run_solo(d, id_lists[0], n_gen)
        assert out_after == ref_outs[0]
        print(f"PASS p=1 zero-regression check ({rate_after:.2f} tok/s)", flush=True)
    finally:
        d.close()


if __name__ == "__main__":
    main()
