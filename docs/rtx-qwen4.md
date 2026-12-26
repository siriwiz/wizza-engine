# RTX expert tuning for Qwen4 Focus

The combined Qwen4 runtime includes the expert probe on Windows and Linux. No separate RTX executable is required.

In PowerShell, set the mode for the current terminal before opening WIZZA.

```powershell
$env:WIZZA_RTX_MODE = 'trial'
.\WIZZA.cmd
```

Choose the Qwen4 Focus preset with DFlash2. The launcher reads the expert table from the local pack. It validates all 40 offsets, multiplies each layer's actual slot width by 256 experts and checks the reported total. For split packs with a native projection file it estimates resident VRAM separately from PLE. The native allocator still checks live free memory, includes the reserve and packs the ranked experts in order.

- `auto` keeps the configured executable. Builds containing the RTX tuner can probe at startup. Older executables ignore the new flag.
- `trial` requests the integrated probe. A Windows allbits worker must pass the model layout and kernel checks before it can replace the current route. Linux uses its combined worker.
- `consistent` uses the configured executable, fixes the draft cost policy, routes misses through the GPU and disables CPU prefill sharing and adaptive fetch. With automatic cache sizing it also rounds a conservative expert budget to 128-slot steps when there is room. The allocator checks free VRAM again. This diagnostic can slow down long prompts. Check repeatability on the target rig.
- `off` bypasses the launcher probe. Clear the terminal setting with `Remove-Item Env:WIZZA_RTX_MODE`.

The probe runs locally at startup with synthetic inputs, before graph capture. It measures the current grouped CUDA layout against an alternative for each supported pair of GGML types in the pack (gate/up 12, 13 or 23 with down 12 to 14, dimensions 2048 by 512). Other formats, strided launches, converted slots, large groups, APR, multiple devices and explicit layout overrides retain existing behavior. Only the process that measured a choice uses it. The tuner makes no changes to sampling or output limits.

Each pair must produce finite, byte-identical outputs on all three test shapes. On each shape the alternative needs at least 8 wins in 10 alternating pairs of CUDA event measurements and a median time ratio at most 0.97. Look for `wizza RTX:` in the engine log. A retained default means the alternative failed a gate. These checks cover sampled kernels. Measure actual answers and time to completion before replacing an installed executable.

Run `python tools/check_rtx.py` for the planner tests and build the CMake target `check_mixed_cuda` for the device tests.
