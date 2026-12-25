"""Resolve CUDA ordinals in a disposable process. NVML indices need not match CUDA."""
import ctypes as ct
import json
import os
import subprocess
import sys
import uuid


def cuda_order():
    cuda = ct.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
    count = ct.c_int()
    if cuda.cuInit(0) or cuda.cuDeviceGetCount(ct.byref(count)):
        return []
    ordered = []
    for i in range(count.value):
        dev, identity = ct.c_int(), ct.create_string_buffer(16)
        if cuda.cuDeviceGet(ct.byref(dev), i) or cuda.cuDeviceGetUuid(identity, dev):
            return []
        ordered.append("GPU-" + str(uuid.UUID(bytes=identity.raw)))
    return ordered


def visible(cards, env):
    """Return visible physical GPUs in the order CUDA will use. Never widen a mask."""
    mask = env.get("CUDA_VISIBLE_DEVICES", os.getenv("CUDA_VISIBLE_DEVICES"))
    if mask is None:
        return list(cards)
    tokens = [v.strip() for v in mask.split(",")]
    if not all(v.isdecimal() or v.startswith("GPU-") for v in tokens):
        return []
    if any(getattr(g, "uuid", "") for g in cards):
        # CUDA resolves UUID prefixes, FASTEST_FIRST, PCI ordering and truncated masks.
        try:
            out = subprocess.check_output([sys.executable, "-I", "-B", __file__],
                    env={**os.environ, **env}, timeout=12, stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            order = json.loads(out)
            by_id = {g.uuid: g for g in cards if g.uuid}
            if not order or len(order) != len(tokens) or len(set(order)) != len(order):
                return []
            return [by_id[u] for u in order]
        except (OSError, KeyError, ValueError, TypeError, subprocess.SubprocessError):
            return []
    # Synthetic profiles and old NVML installations without UUIDs.
    by_index = {str(g.index): g for g in cards}
    if len(set(tokens)) != len(tokens) or any(t not in by_index for t in tokens):
        return []
    return [by_index[t] for t in tokens]


def nvlink(a, b):
    """Require an active NVLink and bidirectional read/write support on this pair."""
    if not a.uuid or not b.uuid:
        return False
    try:
        lib = ct.CDLL("nvml.dll" if os.name == "nt" else "libnvidia-ml.so.1")
        if lib.nvmlInit_v2():
            return False
        try:
            handles = [ct.c_void_p(), ct.c_void_p()]
            for gpu, h in zip((a, b), handles):
                if lib.nvmlDeviceGetHandleByUUID(gpu.uuid.encode(), ct.byref(h)):
                    return False
                state = ct.c_uint()
                if not any(lib.nvmlDeviceGetNvLinkState(h, i, ct.byref(state)) == 0
                           and state.value == 1 for i in range(18)):
                    return False
            for src, dst in (handles, handles[::-1]):
                for cap in (0, 1, 2):  # NVML_P2P_CAPS_INDEX_READ, WRITE, NVLINK
                    status = ct.c_int(-1)
                    if lib.nvmlDeviceGetP2PStatus(src, dst, cap, ct.byref(status)) or status.value:
                        return False
            return True
        finally:
            lib.nvmlShutdown()
    except (AttributeError, OSError):
        return False


if __name__ == "__main__":
    print(json.dumps(cuda_order()))
