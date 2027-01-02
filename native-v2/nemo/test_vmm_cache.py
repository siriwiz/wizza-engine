"""Wave 1 verification: Elastic VMM handle exchange, admission guard, and real model parity."""
import ctypes as c
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "server"))
sys.path.insert(0, str(ROOT / "native-v2" / "nemo"))

PROBE_DLL = ROOT / "bin" / "nemo-native-v2" / ("probe.dll" if os.name == "nt" else "probe.so")
MODEL = ROOT / "models" / "mistral5-nano-ud-iq2-xxs" / "NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"


def test_vmm_probe():
    L = c.CDLL(str(PROBE_DLL))
    L.nc_error.restype = c.c_char_p
    L.nc_vmm_probe.argtypes = [c.c_int, c.POINTER(c.c_size_t)]
    stats = (c.c_size_t * 9)()
    rc = L.nc_vmm_probe(131072, stats)
    if rc == 1:
        print("SKIP VMM probe: CUDA VMM unsupported on this device/driver")
        return False
    assert rc == 0, f"nc_vmm_probe failed rc={rc} err={L.nc_error()} stats={list(stats)}"
    gran, m0, m1, m2, br, rt, p0, p1, p2 = list(stats)
    print(f"PASS VMM handle exchange: gran={gran>>20}MiB kv {m0>>20}->{m1>>20}->{m2>>20}MiB "
          f"pool {p0>>20}->{p1>>20}->{p2>>20}MiB borrowed={br} returned={rt}")
    assert m0 == 0 and m1 > 0 and m2 == 0 and p2 == p0 and br > 0 and rt == br
    return True


def test_admit_probe():
    L = c.CDLL(str(PROBE_DLL))
    L.nc_error.restype = c.c_char_p
    L.nc_admit_probe.argtypes = [c.c_int] * 6 + [c.c_void_p, c.c_void_p]
    import numpy as np
    count, hot_lim, n = 48, 36, 10
    # Warm 36 hot experts [0..35] with 4 repeated rounds
    seq = []
    for _ in range(4):
        for b in range(0, 36, 10):
            row = [(b + k) % 36 for k in range(10)]
            seq.extend(row)
    # Inject 24 distinct one-off cold experts [100..123] (1 use each)
    for b in range(3):
        row = [100 + b * 10 + k for k in range(10)]
        seq.extend(row)
    rounds = len(seq) // n
    arr = np.array(seq, dtype=np.int32)
    keys = np.full(count, -1, dtype=np.int32)
    rc = L.nc_admit_probe(count, hot_lim, 2, 16, n, rounds, arr.ctypes.data, keys.ctypes.data)
    assert rc == 0, f"nc_admit_probe failed rc={rc} err={L.nc_error()}"
    hot_set = set(keys[:hot_lim].tolist())
    preserved = sum(1 for e in range(36) if e in hot_set)
    cold_leaked = sum(1 for e in hot_set if e >= 100)
    print(f"PASS Admission guard: hot_preserved={preserved}/36 cold_leaked_into_hot={cold_leaked}")
    assert preserved == 36 and cold_leaked == 0, f"Expected all 36 hot preserved; got {preserved}, leaked {cold_leaked}"


def test_real_model_parity():
    if not MODEL.is_file():
        print("SKIP real model parity: model not found")
        return
    from nemo_native_decoder import Decoder

    prompt = "Explain in three crisp bullets why hash tables achieve O(1) average lookup."

    def run_cfg(label, env_over):
        saved = {k: os.environ.get(k) for k in env_over}
        for k, v in env_over.items():
            os.environ[k] = v
        try:
            d = Decoder(MODEL, context=131072, draft=None)
            try:
                vmm = d.vmm_stats()
                ids = d.encode(prompt)
                t0 = time.perf_counter()
                out = list(d.tokens(ids, dict(temperature=0, top_k=1, seed=42), 48, reuse=False))
                dt = time.perf_counter() - t0 - d.ttft
                rate = max(0, len(out) - 1) / max(1e-6, dt)
                hit_pct = 100.0 * d.hits / max(1, d.lookups)
                print(f"[{label}] slots={d.slots} spare={d.spare_slots} vmm={vmm} "
                      f"hit={hit_pct:.1f}% dec={rate:.2f} tok/s ttft={d.ttft*1000:.1f}ms out={len(out)}")
                return out, d.slots, vmm, rate
            finally:
                d.close()
        finally:
            for k, old in saved.items():
                if old is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = old

    base_out, base_slots, _, base_rate = run_cfg(
        "LEGACY", {"WIZZA_NEMO_ELASTIC_KV": "0", "WIZZA_NEMO_ADMIT_MARGIN": "0", "WIZZA_NEMO_SCRATCH_SLOTS": "0"}
    )
    new_out, new_slots, new_vmm, new_rate = run_cfg(
        "WAVE1_VMM_ADMIT", {"WIZZA_NEMO_ELASTIC_KV": "1", "WIZZA_NEMO_ADMIT_MARGIN": "1.6"}
    )
    assert new_out == base_out, f"Token mismatch!\nbase={base_out[:16]}\nnew ={new_out[:16]}"
    print(f"PASS Real model bit-exact parity! slots {base_slots}->{new_slots} (+{new_slots-base_slots}), "
          f"decode {base_rate:.2f}->{new_rate:.2f} tok/s")


if __name__ == "__main__":
    test_vmm_probe()
    test_admit_probe()
    if "--model" in sys.argv:
        test_real_model_parity()
