"""Build the Muse dense CUDA worker for one NVIDIA compute capability on this host.

Use an x64 VS developer shell on Windows, or a native Linux shell with a
compatible host compiler. Build separately for each CPU architecture and SM.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
COMMIT = "414ec44fc9d2cb3577891a0d00d0991860e3f0bf"
SHA = "8ef68d2de9347e0f124356058210c0600385f44d3c3561f7ebf31aa9bc23661f"
PATCHES = ["muse-sm89.patch", "muse-fast.patch"]


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def record(folder: Path, cc: int, *, tested=False, universal=False, qualification=None):
    binary = "llama-server.exe" if os.name == "nt" else "llama-server"
    if not (folder / binary).is_file():
        raise RuntimeError("Missing llama-server executable")
    libraries = [p for p in folder.iterdir() if p.is_file() and
                 (p.name == binary or p.suffix == ".dll" or ".so" in p.name)]
    if not any("ggml-cuda" in p.name for p in libraries):
        raise RuntimeError("No CUDA library produced")
    meta = dict(commit=COMMIT, layout="iq2-xs-planes-v1", cc=cc, system=sys.platform,
                machine=platform.machine().lower(), tested=tested,
                sha256={p.name: sha(p) for p in sorted(libraries)},
                patches={p: sha(HERE / p) for p in PATCHES})
    if os.name == "nt" and (folder.parent / "build.ninja").is_file():
        flags = (folder.parent / "build.ninja").read_text(encoding="utf-8", errors="replace").lower()
        for isa in ("avx512", "avx2", "avx"):
            if f"/arch:{isa}" in flags:
                meta["cpu_isa"] = isa
                break
    if universal:
        meta.update(layout="dense-stripes-v2", tested=bool(qualification), qualification=qualification)
        meta["auto_layout"] = True
        meta["patches"]["universal-dense.patch"] = sha(HERE / "universal-dense.patch")
    else:
        meta["patches"]["muse-dense.patch"] = sha(HERE / "muse-dense.patch")
    (folder / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def build_avx2(work: Path, jobs: int):
    """Build the CPU spill library from the same sources and ABI as the base worker."""
    build = work / "avx2"
    subprocess.run(["cmake", "-S", str(work / "src"), "-B", str(build), "-G", "Ninja",
                    "-DCMAKE_BUILD_TYPE=Release", "-DGGML_CUDA=OFF", "-DGGML_NATIVE=OFF",
                    "-DGGML_AVX=ON", "-DGGML_AVX2=ON", "-DGGML_AVX512=OFF",
                    "-DGGML_CCACHE=OFF", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF",
                    "-DLLAMA_BUILD_TOOLS=OFF", "-DLLAMA_BUILD_SERVER=OFF", "-DLLAMA_OPENSSL=OFF",
                    "-DBUILD_SHARED_LIBS=ON"], check=True)
    subprocess.run(["cmake", "--build", str(build), "--target", "ggml-cpu",
                    "-j", str(max(1, jobs))], check=True)


def package_rtx(work: Path):
    """Include the parity tester. Device qualification is done after installation."""
    folder = work / "build/bin"
    libs = work / "build/ggml/src"
    source = work / "src"
    shutil.copy2(source / "LICENSE", folder)
    shutil.copytree(source / "licenses", folder / "licenses", dirs_exist_ok=True)
    subprocess.run(["cl", "/nologo", "/O2", "/EHsc", "/std:c++17", "/MD",
                    "/I" + str(source / "ggml/include"), str(HERE / "tests/universal_graph.cpp"),
                    str(libs / "ggml-base.lib"), str(libs / "ggml-cuda/ggml-cuda.lib"),
                    "/Fe:" + str(folder / "wizza-dense-check.exe")], cwd=work, check=True)
    subprocess.run(["cl", "/nologo", "/O2", "/EHsc", "/std:c++17", "/MD",
                    "/I" + str(source / "ggml/include"), str(HERE / "tests/paired_graph.cpp"),
                    str(libs / "ggml-base.lib"), str(libs / "ggml-cpu.lib"), str(libs / "ggml-cuda/ggml-cuda.lib"),
                    "/Fe:" + str(folder / "wizza-dense-pairs.exe")], cwd=work, check=True)
    avx = folder / "avx2"
    avx.mkdir(exist_ok=True)
    for src in (work / "avx2/bin/ggml-cpu.dll", folder / "llama-server.exe"):
        shutil.copy2(src, avx)
    names = sorted(p for p in folder.rglob("*") if p.suffix.lower() in {".exe", ".dll"})
    manifest = dict(layout="dense-stripes-v2", commit=COMMIT, system="win32", machine="amd64",
                    targets=[75, 86, 89, 120], auto_layout=True, qualification="on-device-v1",
                    sha256={p.relative_to(folder).as_posix(): sha(p) for p in names},
                    patches={k: sha(HERE / k) for k in PATCHES + ["universal-dense.patch", "rtx-types.patch"]})
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(folder)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("work", type=Path, help="New directory for sources and build output")
    ap.add_argument("--archive", type=Path, help="Use the pinned tarball already on disk")
    ap.add_argument("--sm", type=int, help="Default is the first local GPU")
    ap.add_argument("--device", type=int, default=0, help="Local NVIDIA device for validation")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--rtx", action="store_true", help="Cross-build shared Windows Dense v2 worker. Qualification runs on each host.")
    ap.add_argument("--configure-only", action="store_true")
    ap.add_argument("--install", action="store_true", help="Copy into an unused bin/muse-auto-v2-smXX folder")
    layout = ap.add_mutually_exclusive_group()
    layout.add_argument("--universal", action="store_true", default=True, help="Dense v2 (default)")
    layout.add_argument("--legacy-v1", action="store_false", dest="universal", help="Reproduce v1 for comparison only")
    args = ap.parse_args()
    if args.configure_only and args.install:
        ap.error("Choose a configure-only run or an installation")
    if args.rtx and (args.install or not args.universal or args.sm or sys.platform != "win32"):
        ap.error("--rtx is a Windows Dense v2 cross build. Do not use --sm or --install.")
    cc = 75 if args.rtx else args.sm
    if not cc:
        cap = subprocess.check_output(["nvidia-smi", "--query-gpu=compute_cap",
                                       "--format=csv,noheader", "-i", str(args.device)], text=True).strip()
        cc = int(cap.replace(".", ""))
    if cc < 75:
        ap.error(f"SM {cc} has no Dense Pack build target. Use the original runtime.")
    targets = subprocess.check_output(["nvcc", "--list-gpu-code"], text=True)
    if str(cc) not in re.findall(r"sm_(\d+)", targets):
        ap.error(f"Installed CUDA toolkit cannot compile SM {cc}")
    if args.rtx:
        for sm in (75, 86, 89, 120):
            if f"sm_{sm}" not in targets.split():
                ap.error(f"CUDA toolkit cannot compile SM{sm}")
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=False)
    src, build = work / "src", work / "build"
    archive = args.archive or work / "source.tar.gz"
    if not args.archive:
        subprocess.run(["curl.exe" if os.name == "nt" else "curl", "-fSL", "--retry", "2",
                        f"https://codeload.github.com/ggml-org/llama.cpp/tar.gz/{COMMIT}",
                        "-o", str(archive)], check=True)
    if sha(archive) != SHA:
        raise ValueError("Pinned llama.cpp source does not match expected SHA-256")
    src.mkdir()
    subprocess.run(["tar", "-xzf", str(archive.resolve()), "-C", str(src), "--strip-components", "1"], check=True)
    for patch in PATCHES + (["universal-dense.patch"] if args.universal else ["muse-dense.patch"]) + (["rtx-types.patch"] if args.rtx else []):
        subprocess.run(["git", "apply", "--no-index", str(HERE / patch)], cwd=src, check=True)
    arch = "75-real;86-real;89-real;120-real;120-virtual" if args.rtx else str(cc)
    cpu = ["-DGGML_NATIVE=OFF", "-DGGML_AVX512=OFF", "-DGGML_AVX2=OFF", "-DGGML_AVX=OFF",
           "-DGGML_F16C=OFF", "-DGGML_FMA=OFF", "-DGGML_BMI2=OFF", "-DGGML_SSE42=OFF"] if args.rtx else ["-DGGML_NATIVE=ON"]
    subprocess.run(["cmake", "-S", str(src), "-B", str(build), "-G", "Ninja",
                    "-DCMAKE_BUILD_TYPE=Release", "-DGGML_CUDA=ON", f"-DCMAKE_CUDA_ARCHITECTURES={arch}",
                    *cpu, "-DGGML_CUDA_GRAPHS=ON", "-DLLAMA_BUILD_TESTS=OFF",
                    "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_BUILD_TOOLS=ON", "-DLLAMA_BUILD_SERVER=ON",
                    "-DLLAMA_BUILD_UI=OFF", "-DLLAMA_OPENSSL=OFF", "-DGGML_CCACHE=OFF",
                    "-DLLAMA_BUILD_COMMON=ON", "-DBUILD_SHARED_LIBS=ON"], check=True)
    if args.configure_only:
        return
    subprocess.run(["cmake", "--build", str(build), "--target", "llama-server",
                    "-j", str(max(1, args.jobs))], check=True)
    folder = build / "bin"
    shutil.copy2(src / "LICENSE", folder)
    shutil.copytree(src / "licenses", folder / "licenses", dirs_exist_ok=True)
    if args.rtx:
        build_avx2(work, args.jobs)
        package_rtx(work)
        return
    qualification = None
    if args.universal and args.install:
        local = subprocess.check_output(["nvidia-smi", "--query-gpu=compute_cap",
                                         "--format=csv,noheader", "-i", str(args.device)], text=True).strip()
        if int(local.replace(".", "")) != cc:
            ap.error("Install and validate on the target GPU. Cross builds may omit --install.")
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
        sys.path.insert(0, str(HERE / "tests"))
        from qualify_dense import qualify
        qualification = qualify(work)
    record(folder, cc, universal=args.universal, qualification=qualification)
    if args.install:
        dest = HERE.parent / "bin" / (f"muse-auto-v2-sm{cc}" if args.universal else f"muse-dense-sm{cc}")
        import tempfile
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
            stage = Path(temp) / "worker"
            shutil.copytree(folder, stage, symlinks=True)
            stage.rename(dest)
        folder = dest
    print(folder)


if __name__ == "__main__":
    main()
