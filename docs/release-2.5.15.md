# Wizza Engine 2.5.15

## What’s new

- Automatic DFlash2 routing now compares Direct and Allbits locally when both support the model. Qwen4 and Flash Next use their own worker pairs. The check uses device capability, model layout, CPU placement and free memory.
- Calibration checks five reference answers separately from timing. It tests cache eviction, record lookup, arithmetic, Python output and JSON sorting. In both launch orders Allbits must pass at least four of five and miss no answer that Direct got right. Scalar checks grade the first answer line, JSON checks the entire response. Different wording on the open-ended speed prompts no longer vetoes the comparison.
- The launcher measures code, structured output and long input. It compares equal token counts in forward and reverse order. Allbits needs at least 2% higher pooled decode and no increase in total prefill plus decode time. A quality tie-break applies when Allbits passes every check and Direct misses the same item twice. In that case, Wizza accepts up to 2% lower pooled decode and 2% longer total time within the noise band, with a 10% limit on individual pass slowdowns.
- The comparison rejects large single-run slowdowns and excessive graph or staging costs. It allows up to 4% variation per task across both passes and normally up to 2% slower pooled decode in one pass. A failed Allbits launch retries Direct. Models requiring Allbits keep their compatible route.

## First start

Probes run sequentially on synthetic inputs before the server is ready. Each worker warms up and answers five short questions. Each timed sample generates 384 tokens. The long input is 16,384 tokens, or up to 102,897 for streaming KV, within the configured context. Probe lengths only affect calibration. Serving preserves the user's context, output limit, reasoning budget, sampling and weights.

The worker comparison has a six-minute deadline. It is separate from any existing CPU or draft calibration. The console shows the selected worker, PLE mode and three measured decode rates, reference scores and decision reason. Records under `cache/autotune/worker-*.json` contain timing, reference results, token hashes and memory measurements. The launcher checks the stored measurements again on reuse. Results expire after seven days and failed probes retry after an hour. Set `WIZZA_WORKER_TUNE=0` to skip only this comparison.

## Scope

The pair check runs for automatically routed single-GPU native DFlash2 sessions. It preserves custom executables, multi-GPU placement, target-only requests and formats with only one compatible worker. The standard Linux package ships a combined worker per model family. Paired evaluation requires two compatible executables on disk. No changes to compiled CUDA targets.

The minimum launch headroom is the packed expert size plus 6 GiB, with an 8 GiB minimum. When headroom is limited, Direct is preferred if compatible. The launcher stops its temporary probe if available host RAM falls below 2 GiB. A probe can reject a configuration because of load fluctuations or differences in numerical rounding. These checks do not certify performance on every workload.
