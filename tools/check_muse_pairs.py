"""On-device projection parity. Uses synthetic tensors and never loads a model."""
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
import wizza_dense_rtx as rtx
from wizza_autotune import probe_hardware


def check(folder, gpu, dest, packed):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu.uuid,
               WIZZA_DENSE_PACK=str(int(bool(packed))), WIZZA_DENSE_V2=str(int(bool(packed))),
               WIZZA_DENSE_TYPE_MASK=rtx.mask(packed))
    env["PATH"] = os.pathsep.join([str(folder), str(folder.parent), env.get("PATH", "")])
    proc = subprocess.run([str(folder/"wizza-dense-pairs.exe"), str(dest)],
                          cwd=dest.parent, env=env, capture_output=True, text=True, errors="replace",
                          timeout=600, creationflags=rtx.NO_WINDOW)
    if proc.returncode:
        raise RuntimeError(proc.stderr[-750:])
    types = set(rtx.TYPES) | rtx.PLAIN
    expected = set(product(types, types, (1,32)))
    cpu = set()
    for line in proc.stdout.splitlines():
        a,b,n,x,y = line.split()
        expected.remove((int(a),int(b),int(n)))
        for ty,field in ((int(a),x),(int(b),y)):
            _,backend,active = field.split(":")
            if backend == "cpu":
                cpu.add(ty)
            if backend not in ("cpu","cuda") or int(active) != int(ty in packed):
                raise ValueError("unexpected dispatch "+line)
    if expected or dest.stat().st_size != len(types)**2*2*33*256*4:
        raise ValueError("incomplete pair run")
    return hashlib.sha256(dest.read_bytes()).hexdigest(), sorted(cpu)


def main():
    folder = ROOT/"bin/muse-rtx-v2"
    devices = probe_hardware(ROOT).visible_gpus()
    if not devices:
        raise RuntimeError("No visible GPU")
    for gpu in devices:
        if gpu.cc not in rtx.TARGETS or not gpu.uuid:
            raise RuntimeError(f"Unsupported GPU #{gpu.index} SM{gpu.cc}")
        with tempfile.TemporaryDirectory(prefix="wizza-pair-") as d:
            results = [check(folder,gpu,Path(d)/"output.bin",mask)
                       for mask in (set(),set(rtx.TYPES),{2,12,17,21})]
        if any(result != results[0] for result in results):
            raise ValueError(f"GPU #{gpu.index} inconsistent output or dispatch")
        print(json.dumps(dict(gpu=gpu.name, sm=gpu.cc, ordered_pairs=(len(rtx.TYPES)+len(rtx.PLAIN))**2,
                              columns=[1,32], layouts=["ordinary","packed","mixed"],
                              cpu_type_ids=results[0][1], sha256=results[0][0])))


if __name__ == "__main__":
    main()
