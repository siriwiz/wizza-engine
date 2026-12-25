# Muse Glimmer · Native Dense v2

Dense Pack is restricted to the `muse-glimmer` architecture in the GGUF header. The model picker, manual pack command, automatic disk cache and native selector share this restriction.

## Windows launcher

Windows x64 v2.5.12 keeps previously qualified single-GPU builds, including the SM89 AVX-512 path. The shared Muse worker includes SM75, SM86, SM89 and SM120 code. It uses an x64 CPU baseline and a separate AVX2 build for CPU spill. Keep the worker folders and the CUDA runtime libraries under `bin` together.

On the first launch with a new GPU, driver, worker or combination of tensor types, the shared worker compares standard and packed projections in both orders. It checks byte-for-byte output parity on ten shapes per eligible type. It only enables a type when both the decode and prefill groups hold their speed in both runs and their combined time improves by at least 2%. Any other type retains standard storage. This microbenchmark cannot guarantee an end-to-end speedup. Validation and load errors retain the prior CUDA fallback.

`WIZZA_DENSE_RUNTIME=rtx` requests the shared build for testing. Set `WIZZA_MUSE_DRAFT` to a local compatible draft path to override automatic discovery. A manual choice is still subject to the memory and context limits. The launcher never selects another target to satisfy a draft. When the draft is too large, automatic discovery can choose a smaller compatible assistant while keeping the target window. The original target can also run alone.

The portable worker includes SM86 and SM89 device code and PTX for SM75, SM80 and SM90 among other targets. [NVIDIA's driver can compile compatible PTX on first use](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/index.html). Allow extra time on first launch. Release inference checks used an RTX 4070 SUPER. Linux ARM64 systems such as DGX Spark require a separate build.

Run `WIZZA.cmd muse`. The older `muse dense` shortcut does the same thing. For a particular quant, select its main GGUF in the menu or run `WIZZA.cmd run "path-to-file.gguf"`. Keep split files together and select the first part.

The default window is 65,536 tokens shared by the prompt, chat template, history, reasoning and reply. Use `WIZZA.cmd muse 32k` for shorter chats on smaller GPUs or `WIZZA.cmd muse 256k` to select the full window. Add `check` to preview a plan with currently free memory. Set `muse_context` in `config/wizza-muse-glimmer-30b.json` to 32768, 65536 or 262144 to change the default for the menu and shortcut.

For a faster 256K session on a memory-constrained GPU, run `WIZZA.cmd muse 256k fast`. Use `WIZZA.cmd muse 256k fast check` for a preview. This option leaves the 64K default unchanged. It keeps the original GGUF and enables Q8_0 KV on supported single-GPU spill plans. Cache quantization can change answers. For full-precision KV, use `WIZZA.cmd muse 256k`.

On a compatible layout, Fast moves the leading sliding-window layers to the CPU and keeps all global attention layers on the GPU. It uses native AutoFit when the estimated GPU budget is insufficient. If the full-precision plan already fits on GPU, Wizza retains it.

At startup Wizza checks the allocated slot against the requested size. The long preset uses GPU and CPU memory when needed and skips DFlash2 on spill because the native memory probe cannot size the paired draft reliably. Long inputs may take several minutes to read. Performance shows live prefill progress.

- The shortcut uses the last saved launcher choice if it is a complete Muse target. Otherwise it prefers the largest Muse file that fits in free GPU memory, then the smallest candidate. AutoTune budgets runtime overhead after selecting the target. Explicit paths always take priority.
- Place a matching DFlash2 GGUF alongside the target, in a nearby draft folder or under models/. The matcher reads model identity, target layer indices, embedding width, selector dimensions and vocabulary from headers. Names on disk can change. It prefers local files and uses available memory to break ties. Without a compatible draft or sufficient memory the target can run alone.
- The solver keeps BF16 or FP16 KV, sizes the prompt batch from available memory and hidden layer taps, and can move layers to the CPU. Fixed presets allocate their entire window at startup. The adaptive verifier uses the draft block size as its upper bound. A slow-start retry uses previous timings for this device and model. The timing cache lives under `cache/muse/`.
- Look for `Muse Dense v2` and the worker filename in the startup log. `WIZZA.cmd muse stock` disables packing. `muse fixed` uses a fixed draft width. `WIZZA_DENSE_V2=0` skips native v2 while retaining the disk cache. The original v1 binary is retained for reproducibility only.

## What the worker handles

The graph test covers 22 storage types with both MMVQ and MMQ. These are tensor formats. A GGUF filename describes a mixture of formats and one file may use multiple paths.

```
IQ1_S  IQ2_XXS  IQ2_XS  IQ2_S  IQ3_XXS  IQ3_S  IQ4_NL  IQ4_XS
Q1_0   Q2_0     Q4_0    Q4_1   Q5_0     Q5_1   Q8_0
Q2_K   Q3_K     Q4_K    Q5_K   Q6_K     MXFP4  NVFP4
```

The loader repacks immutable, 128-byte-aligned, contiguous 2D attention and FFN projections in GPU memory. Width must be divisible by 512 and at least 1024. Height must be divisible by 128. IQ2_XS uses the original planes. The other supported types use stripes of 512 values per row, with unchanged quant blocks. The kernels use the original reduction order. The few-row MMQ code accounts for the physical row offset in both the ring buffer and the WMMA path. CPU layers, embeddings, unsupported types, views, large or irregular shapes and allocations without temporary scratch retain normal storage. The worker does not convert the target model to another bit depth. No disk copy is needed for native packing.

The model architecture still has to be supported by the pinned backend. There is no new MMQ kernel here for IQ1_M, floating-point weights or other unlisted types. Layer splits use the intersection of the safe tensor types across the selected devices. FP32, FP16, BF16, FP8 E4M3, IQ1_M, TQ1_0, TQ2_0 and PTQ1_0 retain their original layouts and can use CPU operations depending on backend support. Runtime timings can affect adaptive speculative decoding. Identical kernel tests do not guarantee identical complete responses.

## Build and qualify a worker

A native worker requires a supported NVIDIA target (SM75 or newer), matching system and CPU architecture, and local GPU qualification. CUDA Toolkit support varies by release. No individual machine validates all GPU series.

When a worker is missing, Wizza can build locally from the pinned `cache/dense-source.tar.gz` archive. It checks the SHA-256 before extraction. This requires CUDA Toolkit, CMake, Ninja, Git, tar, an appropriate C++ compiler and build space. The first build may take several minutes. No automatic download occurs. `WIZZA_DENSE_BUILD=0` disables compilation. A missing or incompatible worker uses the GGUF route and a lossless file cache when possible. The fallback still requires a compatible backend and driver.

For a manual build in an x64 Visual Studio developer shell or Linux build environment run

```sh
python native-muse/build_dense.py build-muse-v2 --install
```

Use a fresh directory. Supply `--archive PATH` to work offline. The default applies the two common patches and the independent universal CUDA patch. `--legacy-v1` is reserved for reproducing the old layout. Installation requires exact output agreement across 220 graph cases and verified MMVQ and MMQ dispatches for 22 tensor types. The result is published under `bin/muse-auto-v2-smNN/`. A compiler supporting another target can cross-build with `--sm NN` without installing. Build and validate on the actual deployment host.


## Reproduction

Use a Visual Studio x64 developer shell with CUDA 12.9, CMake and Ninja. Run `python native-muse/build_dense.py work-rtx --rtx --archive cache/dense-source.tar.gz` and copy the resulting `work-rtx/build/bin` tree into `bin/muse-rtx-v2`. The shared build contains a qualification executable and manifest. Run `python tools/check_muse_rtx.py` for the offline matrix. It varies synthetic file sizes independently of storage type and checks selection logic. Run `python tools/check_muse_pairs.py` with the Windows package to verify each visible GPU. Its `native-muse/tests/paired_graph.cpp` helper exercises two projections for each ordered format pair. Neither test represents a full GGUF inference benchmark.
