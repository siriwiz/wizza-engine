# AMD Radeon: the HIP backend (Wizza)

Wizza builds for AMD wave32 GPUs (RDNA2 / RDNA3 / RDNA4) through the HIP
backend, opt-in via `-DWIZZA_ENABLE_HIP=ON`. The CUDA build remains the
default and is unchanged when the option is off.

## Requirements

- Linux with the `amdgpu` kernel driver.
- ROCm with `hip`, `hipBLAS` and the HIP compiler, e.g. ROCm 10.2 at
  `/opt/rocm` (HIP compiler `/opt/rocm/llvm/bin/clang++`).
- `hipBLASLt` is **optional**: if it is not installed, the build reports
  "hipBLASLt not found; solution-table dispatch is unavailable" and uses
  plain hipBLAS. `rocBLAS` is optional for the same reason.

## Build

```sh
cd native-v2
./build-linux-hip.sh q4_lite        # Qwen4-35B-A3B (40L)
./build-linux-hip.sh flash_next     # Qwen3.8-Flash-Next (48L)
./build-linux-hip.sh                # both
HIP_ARCHS="gfx1201" JOBS=3 ./build-linux-hip.sh q4_lite
```

Outputs are copied to `../bin/wizza-engine` (q4_lite) and
`../bin/wizza-flashnext` (flash_next). Build directories are
`native-v2/build-hip-<geometry>` (git-ignored).

Default architecture is `gfx1201` (RX 9070 / 9070 XT, Radeon AI PRO
R9700). Other wave32 architectures accepted by the backend include
`gfx1100`, `gfx1101`, `gfx1200` and unvalidated ones; see
`engine/cmake/wizza_hip_backend.cmake`.

## What has been tested

One machine: RX 9070 XT 16 GB (`gfx1201`), Ryzen 5 9600X, 32 GB RAM, PCIe
5.0 x16, CachyOS, ROCm 10.2. Other cards have not been run with Wizza.

- `q4_lite` and `flash_next` build and link. Only `q4_lite` has run a model.
- `check_expert_cuda`, `check_mixed_cuda` and `check_mixed_cuda --all-pairs`
  pass on the card for `q4_lite`.
- Qwen4-35B-A3B AD-IQ4_XS with the AutoTune plan (256K context, INT8 KV,
  2048 MiB VRAM reserve). Measured on the v2.5.10 base; a shorter run on
  v2.5.15 gave the same range:

| Measurement | Result |
| --- | --- |
| Prompt reading, 29K to 230K tokens | about 1,600 tokens/s |
| Second turn on the same context, up to 230K | starts in 0.2 to 0.4 s |
| Decode, greedy code | 114 to 157 tokens/s |
| Needle in 7K, 29K, 119K and 230K tokens | found in all four |
| HumanEval, greedy, no thinking | 150 to 154 of 164 across settings |

- The engine's gfx12 defaults change some output text. HumanEval scored
  152/164 with them and 154/164 without, at 186 and 169 tokens/s.
- `WIZZA_DETERMINISTIC=1` repeats text between boots only with
  `WIZZA_ROUTE_PRIOR=0` and `WIZZA_TOPP_ENERGY=0` and the same VRAM plan.
- An NVIDIA build could not be run on this machine.

## HIP differences from the CUDA build

- `WIZZA_ENABLE_HIP=ON` does not enable CUDA and does not require
  `CUDAToolkit`; `.cu` sources compile as HIP through
  `include/wizza/hip_compat/` (the `cuda_*` names are mapped to HIP).
- Blackwell FP4 / MXFP8 kernels (`wizza_pf_fp4`) use the `*_absent.cpp`
  stubs on HIP.
- `gdn_chunk.cu` (Volta GDN prompt chunk) and `src/program/rtx_tune.cpp`
  (RTX expert calibration probe) are CUDA-only and excluded on HIP.
- No `--use_fast_math` / `--extended-lambda` on HIP sources.
- `hip_unsloth_wmma.cu` / `hip_unsloth_dp4a.cu`, `wmma_gemm.cu`,
  `moe_f16_kq.cu` and `moe_p1a.cu` are compiled on HIP.
- `WIZZA_VERIFY_MAX_T` stays 8 (the CUDA value); Strata's HIP default
  of 16 was not adopted.
- `elementwise.cu` and `quantize_act.cu` compile with `-ffp-contract=off`:
  FMA contraction would change Q8_K tie rounding and the embedding gather.

## Credit

The HIP backend, `hip_compat` shim and HIP kernels imported here come
from Strata v0.2.25 — <https://github.com/Niko1221/Strata> — under the
MIT licence (`native-v2/LICENSE`). The three `src/kernels/hip` files also
carry the Strata copyright notice in their headers. The architecture lists
in `engine/cmake/wizza_hip_backend.cmake` record Strata's card reports, not
Wizza test results.

`moe_f16_kq.cu` and `moe_p1a.cu` are adapted from gufo (MIT, Copyright (c)
2026 gufo contributors); their headers keep that notice.
