# Wizza Engine v2.5.12

## What's new for Windows x64

- Muse Glimmer can use Native Dense v2 on Turing, Ampere, Ada and Blackwell RTX hardware. The new worker includes SM75, SM86, SM89 and SM120a code. It selects the CPU library by instruction support. A previously qualified single-GPU build takes priority.
- AutoTune reads projection formats from both GGUF headers. A target and its DFlash2 assistant can use different quantizations. Wizza checks the assistant's base identity, layer taps, selector, vocabulary dimensions and requested window. When the default draft exceeds the memory budget, it looks for a compatible smaller one. The target can run on its own.
- The shared worker compares packed and ordinary results and timings locally. For a GPU split, only formats qualified on every selected device can be packed. Driver, device and worker changes invalidate calibration. No changes to the requested generation budget, weight quantization or default KV precision.
- Native packing works in device memory. Keep the original GGUF files. The portable fallback retains its previous disk cache behavior.

## Verification

The [Dense guide](universal-dense.md) lists the 22 accelerated projection types and the standard paths. A GGUF can contain multiple types. The tests cover weight formats supported as projection inputs by this backend. Q8_1 and Q8_K are intermediate dot-product formats. Arbitrary GGUF architectures and incompatible DFlash2 files are outside this scope.

- `python tools/check_muse_rtx.py` runs the offline planner matrix and simulated two-GPU checks.
- `python tools/check_muse_pairs.py` runs synthetic projection pairs on each visible supported device. Run it while the engine is idle. It compares the output bytes for ordinary, packed and mixed layouts and reports any CPU types. A pair consists of two projections on the same input. This test does not load model checkpoints.

On an RTX 4070 SUPER, all 900 ordered pairs of 30 input formats produced byte-identical output in all three layouts at 1 and 32 columns. The TQ1_0, TQ2_0 and PTQ1_0 operators ran on CPU. The other 27 formats ran on CUDA. There were 220 additional graph cases across 22 packable types. The planner covered 3,600 synthetic model and hardware combinations and 16 ordered dual-GPU configurations.

### Local API comparison

Ryzen 9 7900, 64 GB RAM, RTX 4070 SUPER 12 GB. The local AtomicChat Muse Glimmer 1.5 30B IQ2_S GGUF was paired with Q4_0 DFlash2 when it fit. Tests used direct mode, seed 42, temperature 0 and unchanged output defaults. Four tasks per run covered arithmetic, Thai, JSON and HTML. Rates are total generated tokens divided by total native evaluation seconds, excluding the warm-up. Each automatic route ran twice in reversed order. The shared worker ran once per context as a separate diagnostic.

| Window | Draft | v2.5.11 tok/s | v2.5.12 Auto tok/s | Shared worker tok/s |
| --- | --- | ---: | ---: | ---: |
| 32K | DFlash2 | 95.33 | 94.99 | 88.07 |
| 64K | N-Gram | 41.22 | 41.24 | 41.55 |

Both automatic versions selected the same SM89 worker. All 16 scored outputs per version passed the task checks. Fifteen of the sixteen matched byte for byte. One generated HTML page had different content and prices. HTML checks covered structure and required elements. Window sizes describe configuration, with short input prompts. The 32K difference was −0.36%, within the observed baseline range. These results do not establish a universal speed or quality guarantee. Turing, Ampere, Blackwell and physical multi-GPU machines have not been benchmarked here. The Windows update does not add Muse to the Linux runtime.
