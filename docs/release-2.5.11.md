# Wizza Engine v2.5.11

## What's new

- Native Qwen4 and Flash Next can compare NVLink P2P against Remote Cache when a model needs a second GPU. The first launch on an eligible pair runs short synthetic prompts and saves the decision locally. No chat history is sent to the benchmark.
- AutoTune respects the visible CUDA devices, including reordered lists and GPU UUIDs. Physical indices in telemetry can differ from the process-local indices in CUDA.
- The Linux x86-64 archive includes both native engines, both DFlash2 Q4 helpers, CUDA 12 runtime libraries, Studio and offline Python wheels. Model weights are separate.

## Which path runs?

The baseline assigns additional experts to a helper GPU and returns results via host memory. Wizza only probes direct peer access on an automatically selected pair with NVML evidence of an active NVLink and bidirectional P2P capability. It checks the engine's peer initialization at startup. A manual layer split or peer layout keeps its own policy. Three or more active GPUs keep Remote Cache.

For an eligible pair, Wizza compares the same three synthetic prompts using seed 42 and repeats in reverse order with seed 73 if the first comparison passes. Selection requires matching token hashes on all six samples, at least 2% lower mean decode time ratio, no slower task across the two rounds, and no increase in total prefill time or combined time on either round. These checks cover the calibration samples. Individual applications and loads can vary. No user token budget, reasoning setting or target weights are changed.

Inspect `autotune.gpu_transport` in `/api/wizza/telemetry` and the Multi-GPU startup log. `nvidia-smi topo -m` shows the physical topology. An NVLink bridge alone does not establish which transport a running process uses. Setting `WIZZA_CALIBRATION=0` skips link trials. A failed direct startup retries Remote Cache. Remove the relevant `cache/autotune/link-*.json` with the server stopped to repeat the comparison.

## Linux server

Use an x86-64 Linux host with an NVIDIA RTX GPU, a driver compatible with CUDA 12.9, and CPython 3.12 or 3.14 with venv. The archive targets SM 75, 86, 89 and 120. Run these commands in the extracted directory.

```bash
sha256sum -c SHA256SUMS
bash start-wizza-linux.sh models/qwen4-35b-a3b-iq4-xs-atomic --mode focus
```

Place the original GGUF shards in that directory before starting. For Flash Next use its GGUF directory instead. The launcher creates a local virtual environment from the included wheels. Studio and the API bind to loopback on port 8090 by default. For a remote server use SSH port forwarding. The Windows Desktop application and universal GGUF backend are separate from this Linux package.

The archive includes NVIDIA CUDA runtime components under the terms in `bin/NVIDIA-CUDA-LICENSE.txt`. See the individual wheel and model licenses for third-party terms.

## Validation scope

This build targets a single RTX 4070 SUPER test machine and synthetic multi-GPU profiles. Dual RTX 3090 NVLink throughput and native Ubuntu Server 26.04 have not been verified on physical hardware.
