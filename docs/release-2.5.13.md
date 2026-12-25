# Wizza Engine v2.5.13 for Windows

## What's new

- Qwen4-35B-A3B and Qwen3.8 Flash Next can mix 29 native expert formats in either gate/up order, including the six Trellis types and block-scaled NVFP4. The launcher checks tensor dimensions, the selected worker and the actual GGUF shards. Existing fast paths stay first.
- Auto Pack reads the original expert rows. An NVFP4 GGUF with inline scales no longer gets charged an extra 16 bytes per expert for a separate scale record. The old external-scale layout remains distinct.
- DFlash2 AutoTune compares the current plan with compatible local DF2P v1 files and, when memory allows, an alternative selector placement. It checks the target family, tap plan, tensor shapes, fused groups, GPU memory and measured output. Standard Q4 stays available offline.
- The context window, token budget, sampling settings and target quantization are unchanged by these trials. No GGUF download, new draft generation or second copy of the model is required.

## Using it

Extract the Windows archive to a fresh folder. Keep all original GGUF shards together. Select the first shard in WIZZA.cmd or Wizza Desktop. The release ships the two AllBits workers alongside the existing workers. Update the launcher, packer and workers together.

For optional local drafts use a `dflash2` or `draft` folder beside the target, its shared family `dflash2` folder or `cache/dflash2`. Only matching DF2P v1 packs are candidates. Matrices can be Q4_0, Q8_0 or a compatible mixture. Use the original selector dimensions and preserve fused Q/K/V and gate/up data types. A Muse GGUF draft cannot be used in place of a DF2P file.

The first launch can take several minutes. The additional tuning phase has a five-minute measurement budget. Each candidate uses fresh worker processes and local synthetic prompts. A warm-up and three 320-token samples per seed are confined to calibration. New candidates need identical token sequences, unchanged expert slot count and fused coverage, no aggregate prefill regression for either seed and at least 2% lower mean decode time across the two seeds. A failed start restores the previous plan. Results are cached in `cache/native-dflash2`. Set `WIZZA_DFLASH2_AUTO=0` to bypass the new phase. An explicit custom draft or selector placement takes precedence.

## Scope

The 841 ordered pairs are gate and up matrix formats within each supported MoE geometry. Qwen4 admits 29 down types. Flash Next admits 16 because its 640-element down rows cannot hold whole 256-element blocks. Extra scale tensors, mixed Hadamard layouts and other unsupported geometries need the appropriate GGUF backend. Native support requires compatible GGUF metadata, tokenizer, CUDA runtime, driver, RAM and VRAM. This build targets Windows x64. The Linux package is unchanged.

See [Auto Pack on RTX](../native-v2/AUTO-PACK-RTX.md) for the supported types and CUDA checks.

## Verification on an RTX 4070 SUPER, 12 GB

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
