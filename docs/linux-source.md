# Wizza Engine v2.5.22 on Linux x86-64

## Prebuilt server

Keep both Linux parts together in an empty folder. On Ubuntu 24.04 install the NVIDIA driver and Python 3.12 with venv. The package contains wheels for CPython 3.12 and 3.14. The Linux package runs the local API and Studio. Desktop is packaged for Windows.

```bash
cat wizza-engine-v2.5.22-linux-x64.tar.gz.00{1,2} | tar -xz
cd wizza-engine
sha256sum -c SHA256SUMS
bin/wizza-runtime-v2/wizza-runtime verify-all
bash start-wizza-linux.sh /path/to/model.gguf
```

Open [Studio](http://127.0.0.1:8090/). Keep split GGUF files together and pass the first shard. Set WIZZA_MODELS to reuse a library on another drive. Use an empty install directory when upgrading from older builds.

## Prerequisites

For a source build use Linux x86-64 with Python 3.11+ and venv, a current NVIDIA driver, CUDA 12.9 toolkit including nvcc, cuobjdump and cuBLAS, CMake, Ninja, g++, git, curl, tar and util-linux. Put the toolkit bin directory on PATH. The build needs network access for dependencies unless already cached.

```bash
bash build-linux.sh
```

Use `bash build-linux.sh --universal --verify` to compile SM75, SM86, SM89 and SM120 with compute_120 PTX and run GPU checks. Use binutils for the ELF import audit. To use the bundled drafts from a downloaded release, copy the draft files and indexes in bin/ or use `python3 tools/linux_drafts.py --source /path/to/release/bin`. The target weights are separate.

## Validation

Physical tests ran on an RTX 4070 SUPER with Ubuntu 24.04 under WSL2. The other architectures were checked in the binary images. Performance depends on the model, GPU and available memory. [Verification and licenses](provenance.md)
