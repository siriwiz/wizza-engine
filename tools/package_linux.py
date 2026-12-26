"""Stage Linux x86-64 server assets without models, local configuration, logs or caches."""
import argparse
import hashlib
import os
import subprocess
from pathlib import Path
import shutil
from zipfile import ZipFile

import wizza_builtin as qwen
import wizza_flashnext as flash

ROOT = Path(__file__).resolve().parents[1]


def install(out, source, name):
    path = out / name
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, path)
    if path.suffix in {".py", ".sh"}:
        path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
    path.chmod(0o755 if name == "bin/strata-vision" or name.startswith("bin/wizza-") or name.endswith(".sh") else 0o644)


def stage(out, build, cuda, wheels):
    out.mkdir(parents=True, exist_ok=False)
    (out / "models").mkdir()
    for pattern in ("LICENSE", "README.md", "start-wizza-linux.sh", "docs/release-2.5.11.md",
                    "docs/release-2.5.13.md", "docs/release-2.5.14.md", "docs/release-2.5.15.md", "docs/vision-notices.txt",
                    "tools/setup_studio_files.py", "tools/check_quality.py", "tools/check_model_list.py", "tools/check_2514.py", "tools/check_worker_tune.py", "native-v2/AUTO-PACK-RTX.md",
                    "config/wizza-qwen*.json", "tools/wizza*.py", "server/wizza*.py",
                    "web/*.css", "web/*.js", "web/*.html", "web/*.svg", "web/*.woff2",
                    "web/*.png", "web/chat-licenses.txt", "web/comparison.json"):
        matches = list(ROOT.glob(pattern))
        if not matches:
            raise FileNotFoundError(pattern)
        for f in matches:
            install(out, f, f.relative_to(ROOT).as_posix())
    install(out, build/"strata-vision", "bin/strata-vision")
    for family, name in (("q4_lite","wizza-engine"), ("flash_next","wizza-flashnext")):
        install(out, build/family/"wizza-engine", "bin/"+name)
    for mod in (qwen, flash):
        install(out, ROOT/mod.BUNDLE, mod.BUNDLE.as_posix())
        with ZipFile(out/mod.BUNDLE) as z:
            for member, (size, digest) in mod.FILES.items():
                if z.getinfo(member).file_size != size:
                    raise ValueError(member)
                with z.open(member) as src:
                    if hashlib.file_digest(src, "sha256").hexdigest() != digest:
                        raise ValueError(member)
    for lib in ("libcudart.so.12","libcublas.so.12","libcublasLt.so.12"):
        install(out, cuda/"lib64"/lib, "bin/"+lib)
    install(out, cuda/"LICENSE", "bin/NVIDIA-CUDA-LICENSE.txt")
    # An older worker can load the stock quant but reject mixed gate/up pairs.
    for name in ("wizza-engine", "wizza-flashnext"):
        probe = subprocess.run([str((out/"bin"/name).resolve()), "--wizza-pack-features"],
                               env=dict(os.environ, LD_LIBRARY_PATH=str((out/"bin").resolve())),
                               capture_output=True, text=True, timeout=30, check=True)
        if "split-gu-v2" not in (probe.stdout+" "+probe.stderr).split():
            raise ValueError(f"{name} lacks the v2.5.13 mixed gate/up kernels")
    for wheel in wheels.glob("*.whl"):
        install(out, wheel, "bin/wheels/"+wheel.name)
    for tag in ("cp312","cp314"):
        for name in ("numpy","regex","markupsafe","pillow"):
            if not list((out/"bin/wheels").glob(f"{name}-*-{tag}-{tag}-*x86_64.whl")):
                raise ValueError(f"Missing {tag} {name}")
    if not list((out/"bin/wheels").glob("jinja2-*-py3-none-any.whl")):
        raise ValueError("Missing Jinja2")
    entries = []
    for path in sorted(out.rglob("*")):
        if path.is_file():
            with path.open("rb") as stream:
                entries.append(hashlib.file_digest(stream, "sha256").hexdigest()+"  "+path.relative_to(out).as_posix())
    (out/"SHA256SUMS").write_text("\n".join(entries)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out","build","cuda","wheels"):
        parser.add_argument(arg,type=Path)
    stage(**vars(parser.parse_args()))
