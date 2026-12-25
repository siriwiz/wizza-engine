# Wizza Engine v2.5.13 for Windows and Linux

## What's new

- Qwen4-35B-A3B and Qwen3.8 Flash Next can mix 29 native expert formats in either gate/up order, including the six Trellis types and block-scaled NVFP4. The launcher checks tensor dimensions, the selected worker and the actual GGUF shards. Existing fast paths stay first.
- Auto Pack reads the original expert rows. An NVFP4 GGUF with inline scales no longer gets charged an extra 16 bytes per expert for a separate scale record. The old external-scale layout remains distinct.
- DFlash2 AutoTune compares the current plan with compatible local DF2P v1 files and, when memory allows, an alternative selector placement. It checks the target family, tap plan, tensor shapes, fused groups, GPU memory and measured output. Standard Q4 stays available offline.
- The context window, token budget, sampling settings and target quantization are unchanged by these trials. No GGUF download, new draft generation or second copy of the model is required.

## Using it

Extract the Windows archive to a fresh folder. Keep all original GGUF shards together. Select the first shard in WIZZA.cmd or Wizza Desktop. The release ships the two AllBits workers alongside the existing workers. Update the launcher, packer and workers together.

For optional local drafts use a `dflash2` or `draft` folder beside the target, its shared family `dflash2` folder or `cache/dflash2`. Only matching DF2P v1 packs are candidates. Matrices can be Q4_0, Q8_0 or a compatible mixture. Use the original selector dimensions and preserve fused Q/K/V and gate/up data types. A Muse GGUF draft cannot be used in place of a DF2P file.

The first launch can take several minutes. The additional tuning phase has a five-minute measurement budget. Each candidate uses fresh worker processes and local synthetic prompts. A warm-up and three 320-token samples per seed are confined to calibration. New candidates need identical token sequences, unchanged expert slot count and fused coverage, no aggregate prefill regression for either seed and at least 2% lower mean decode time across the two seeds. A failed start restores the previous plan. Results are cached in `cache/native-dflash2`. Set `WIZZA_DFLASH2_AUTO=0` to bypass the new phase. An explicit custom draft or selector placement takes precedence.

## Linux x86-64

Download [the Linux server](https://github.com/siriwiz/wizza-engine/releases/download/v2.5.13/wizza-engine-v2.5.13-linux-x64.tar.gz) and its matching `.sha256` file into the same directory. Use an NVIDIA driver compatible with CUDA 12.9 and CPython 3.12 or 3.14 with venv. Wizza includes the CUDA runtime libraries, offline Python wheels and two DFlash2 Q4 helpers. The workers target SM 75, 86, 89 and 120 with compute 120 PTX. Each Linux worker includes the mixed kernels directly.

```bash
sha256sum -c wizza-engine-v2.5.13-linux-x64.tar.gz.sha256
tar -xzf wizza-engine-v2.5.13-linux-x64.tar.gz
cd wizza-engine-v2.5.13-linux-x64
sha256sum -c SHA256SUMS
```

Place both original GGUF shards for your chosen model together under `models/`. Run one of the commands below, changing the folder name to match yours. The first launch creates a local virtual environment and may spend several minutes on calibration. Keep the model on the Linux filesystem for faster file access where possible.

```bash
bash start-wizza-linux.sh models/qwen4-35b-a3b-iq4-xs-atomic --mode focus
# Or use Flash Next
bash start-wizza-linux.sh models/qwen38-flashnext-iq2-xs --mode focus
```

Open [Studio](http://127.0.0.1:8090/) or connect a client to `http://127.0.0.1:8090/v1`. The server binds to loopback. For a remote host, forward port 8090 over SSH. Linux includes the two native engines only. Keep the GGUF weights separate from the runtime. See [multi-GPU settings](release-2.5.11.md) for device selection.

## Scope

The 841 ordered pairs are gate and up matrix formats within each supported MoE geometry. Qwen4 admits 29 down types. Flash Next admits 16 because its 640-element down rows cannot hold whole 256-element blocks. Extra scale tensors, mixed Hadamard layouts and other unsupported geometries need the appropriate GGUF backend. Native support requires compatible GGUF metadata, tokenizer, CUDA runtime, driver, RAM and VRAM. The Windows download includes Desktop. The Linux download provides the API and browser Studio for these two native model families.

See [Auto Pack on RTX](../native-v2/AUTO-PACK-RTX.md) for the supported types and CUDA checks.

## Windows verification on an RTX 4070 SUPER, 12 GB

The CUDA pair test executed all 841 ordered gate/up pairs per family using synthetic rows, one down type per pair. It checked CPU and CUDA byte offsets for 24,389 Qwen4 and 13,456 Flash Next layouts and verified partner-independent CUDA gate/up results and interleaved prefill. The standalone homogeneous tests ran 841 and 464 groups respectively. These tests exercise kernels and layouts. They do not constitute inference on 37,845 checkpoints.

The router also passed 119 simulated device and header cases using real worker capability probes. The physical GPU used for inference was the RTX 4070 SUPER. Other RTX models have no measured performance claim in this release.

The API comparison used four short requests after a warm-up, with Native High, seed 42, temperature 0, a 32,768-token maximum and no prompt reuse. We checked arithmetic (802), 12 JSON records, Thai arithmetic (35) and the guaranteed draw count (7). Decode includes thinking tokens. Pooled rates use total output tokens divided by total decode time. Model load and first-use tuning time are excluded.

| Explicit AllBits worker, same Q4 draft | v2.5.12 tok/s | v2.5.13 tok/s | Strict format and answer, old → new |
| --- | ---: | ---: | ---: |
| AtomicChat Qwen4 IQ4_XS | 218.53 | 227.59 | 1/4 → 1/4 |
| Flash Next IQ2_XS | 148.55 | 150.27 | 4/4 → 4/4 |

All four results were numerically correct for each model in both worker runs. Qwen4 used Markdown or extra explanation on three replies. Its four visible replies matched byte for byte between workers. These are single short runs with the worker and draft pinned for isolation. Small differences can reflect run-to-run noise.

### Normal startup with AutoTune

Two runs per version, alternating old/new and new/old. Each version answered eight requests per model using the same prompts as the worker comparison. The default route used the existing direct Qwen4 and standard Flash Next executables.

| Model | Decode tok/s, old → new | Prefill tok/s, old → new | Strict score, old → new | Identical visible replies |
| --- | ---: | ---: | ---: | ---: |
| AtomicChat IQ4_XS | 239.02 → 246.57 | 240.18 → 238.98 | 2/8 → 2/8 | 8/8 |
| Flash Next IQ2_XS | 142.88 → 152.82 | 220.67 → 219.50 | 7/8 → 8/8 | 7/8 |

The strict checks require a bare integer for math and logic, a matching Thai answer with a single number, and a matching parsed JSON array. These are short local checks. The results do not establish speed or quality on every GPU, quantization or workload.

## Linux verification

We extracted the published Linux archive into a clean directory and verified all 69 entries in its internal manifest. The test machine ran Ubuntu 24.04 under WSL2, CPython 3.12, a single RTX 4070 SUPER 12 GB and 30.9 GiB of guest RAM. The GGUF shards were on a Windows volume mounted under WSL. CPython 3.14 was separately checked for offline installation, imports and CLI startup.

Each family passed all 841 gate/up pairs on synthetic CUDA rows, with one aligned down type per pair. The tests checked offsets for 24,389 Qwen4 layouts and 13,456 Flash Next layouts. We also probed all 841 gate/up pairs through each packaged worker. The draft selection tests covered Q4, Q8 and mixed Q4/Q8 files. Live inference used the supplied Q4 drafts.

The API smoke test used greedy sampling, seed 42 and high reasoning. Each model received the same multiplication question, Thai geography question and five-element JSON array request. The strict format check rejects Markdown fences. These three requests per model do not establish comparative performance or general accuracy.

| Model | Context | Correct values | Strict format and value | Active draft |
| --- | ---: | ---: | ---: | --- |
| AtomicChat Qwen4 IQ4_XS | 256K | 3/3 | 2/3 | DFlash2 Q4 |
| Flash Next IQ2_XS | 128K | 3/3 | 3/3 | DFlash2 Q4 |

Qwen4 returned the right array inside a Markdown code block. Flash Next returned raw JSON. All six responses ended normally and accepted draft tokens. Initial startup including Auto Pack and first-run calibration took 475 seconds for Qwen4 and 510 seconds for Flash Next on this setup.

Qwen4 kept the original plan because moving the selector to VRAM changed calibration tokens, reduced expert slots and increased prefill time. Some decode alternatives were skipped under the separate calibration time budget. Flash Next read experts from the memory-mapped GGUF files because its full CPU expert arena exceeded guest RAM. The default draft completed calibration, but the alternative placement did not finish loading within the remaining 52 seconds. AutoTune cached the safe plan. The five-minute limit applies to the DFlash2 comparison only. It does not change generation limits.

Bare-metal Ubuntu Server 26.04, dual-GPU NVLink and other RTX generations still need hardware validation.
