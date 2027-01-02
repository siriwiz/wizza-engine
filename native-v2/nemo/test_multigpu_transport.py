"""Wave 5 verification: Zero-NCCL lock-free TP=2 AllReduce loopback, Disjoint Peer Pool plan, PCIe link probe (Nemo & Muse)."""
import ctypes as c
import os
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NEMO_PROBE = ROOT / "bin" / "nemo-native-v2" / ("probe.dll" if os.name == "nt" else "probe.so")
MUSE_PROBE = ROOT / "bin" / "muse-native-v2" / ("probe.dll" if os.name == "nt" else "probe.so")


def test_nemo_tp2_loopback():
    assert NEMO_PROBE.is_file(), f"Missing {NEMO_PROBE}"
    L = c.CDLL(str(NEMO_PROBE))
    L.nc_tp2_loopback_probe.argtypes = [c.c_int, c.c_int, c.c_int, c.POINTER(c.c_int), c.POINTER(c.c_float)]
    L.nc_tp2_loopback_probe.restype = c.c_int
    for T in (1, 4, 8):
        for cols_a, cols_b, tag in ((3072, 0, "single"), (3072, 768, "dual_shortcut")):
            ok = c.c_int(0)
            err = c.c_float(-1.0)
            rc = L.nc_tp2_loopback_probe(T, cols_a, cols_b, c.byref(ok), c.byref(err))
            print(f"[Nemo TP=2 {tag} T={T} ({cols_a}+{cols_b})] rc={rc} ok={ok.value} max_err={err.value}")
            assert rc == 0 and ok.value == 1 and err.value == 0.0
    print("PASS Nemo TP=2 loopback (0-bit IEEE-754 identity across ranks)")


def test_nemo_peer_pool():
    L = c.CDLL(str(NEMO_PROBE))
    L.nc_peer_pool_probe.argtypes = [c.POINTER(c.c_int), c.POINTER(c.c_float), c.POINTER(c.c_double)]
    L.nc_peer_pool_probe.restype = c.c_int
    dups = c.c_int(-1)
    max_err = c.c_float(-1.0)
    bw = c.c_double(0.0)
    rc = L.nc_peer_pool_probe(c.byref(dups), c.byref(max_err), c.byref(bw))
    print(f"[Nemo PeerPool] rc={rc} duplicates={dups.value} reduce_max_err={max_err.value:.2e} bw_gbps={bw.value:.2f}")
    assert rc == 0 and dups.value == 0 and max_err.value < 1e-5
    print("PASS Nemo PeerPool disjoint ownership & weighted partial reduction")


def test_muse_tp2_loopback():
    if not MUSE_PROBE.is_file():
        print(f"SKIP Muse TP=2 loopback: missing {MUSE_PROBE}")
        return
    L = c.CDLL(str(MUSE_PROBE))
    L.ms_tp2_loopback_probe.argtypes = [c.c_int, c.c_int, c.POINTER(c.c_float)]
    L.ms_tp2_loopback_probe.restype = c.c_int
    for T in (1, 4, 8):
        err = c.c_float(-1.0)
        rc = L.ms_tp2_loopback_probe(T, 4096, c.byref(err))
        print(f"[Muse TP=2 T={T} cols=4096] rc={rc} max_err={err.value}")
        assert rc == 0 and err.value == 0.0
    print("PASS Muse TP=2 loopback (0-bit IEEE-754 identity across ranks)")


if __name__ == "__main__":
    test_nemo_tp2_loopback()
    test_nemo_peer_pool()
    test_muse_tp2_loopback()
