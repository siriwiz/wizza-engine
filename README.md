<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/wizza-dark.svg">
    <img src="docs/assets/wizza-light.svg" width="560" alt="Wizza Engine">
  </picture>
  <br>
  Local AI. Maximum performance.
</p>

<p align="center">
  <a href="https://github.com/siriwiz/wizza-engine/releases/tag/v2.5.21"><img src="https://img.shields.io/badge/Release-v2.5.21-BEFF39?style=for-the-badge&amp;labelColor=141614&amp;logo=github&amp;logoColor=BEFF39" alt="Release v2.5.21"></a>
  <a href="#get-started"><img src="https://img.shields.io/badge/Windows-CUDA%2012-DEF7A8?style=for-the-badge&amp;labelColor=141614&amp;logo=nvidia&amp;logoColor=DEF7A8" alt="Windows CUDA 12"></a>
  <a href="https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF"><img src="https://img.shields.io/badge/Qwen4-AtomicChat-FFDC66?style=for-the-badge&amp;labelColor=141614&amp;logo=huggingface&amp;logoColor=FFDC66" alt="Qwen4 on AtomicChat"></a>
  <br>
  <a href="docs/hardware-tuning.md"><img src="https://img.shields.io/badge/AutoTune-Built%20in-BEFF39?style=for-the-badge&amp;labelColor=141614" alt="AutoTune Built in"></a>
  <a href="server/wizza_server.py"><img src="https://img.shields.io/badge/API-OpenAI%20%2B%20Anthropic-DEF7A8?style=for-the-badge&amp;labelColor=141614" alt="API OpenAI + Anthropic"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-ECEFED?style=for-the-badge&amp;labelColor=141614" alt="License MIT"></a>
</p>

<p align="center">
  <a href="#get-started">Download</a> &nbsp; · &nbsp;
  <a href="#models">Models</a> &nbsp; · &nbsp;
  <a href="docs/provenance.md">Verify builds</a> &nbsp; · &nbsp;
  <a href="https://discord.gg/g6qUgwgpQ">Discord</a>
</p>

![Wizza Desktop showing a local Qwen4 chat and GPU telemetry](docs/assets/wizza-desktop.png)

## Get started

[What's new in v2.5.21](docs/release-2.5.21.md)

| Platform | Download | First step |
| --- | --- | --- |
| Windows 10/11 x64 | [Desktop part 1](https://github.com/siriwiz/wizza-engine/releases/download/v2.5.21/wizza-engine-v2.5.21-windows-x64.7z.001) + [part 2](https://github.com/siriwiz/wizza-engine/releases/download/v2.5.21/wizza-engine-v2.5.21-windows-x64.7z.002) | Save both together. Extract `.001` with [7-Zip](https://www.7-zip.org/). |
| Linux x64 | [Server part 1](https://github.com/siriwiz/wizza-engine/releases/download/v2.5.21/wizza-engine-v2.5.21-linux-x64.tar.gz.001) + [part 2](https://github.com/siriwiz/wizza-engine/releases/download/v2.5.21/wizza-engine-v2.5.21-linux-x64.tar.gz.002) | [Extract both parts](docs/linux-source.md#prebuilt-server) for all four models. Use Python 3.12 or 3.14 with venv. |
| Linux build | [Source](https://github.com/siriwiz/wizza-engine/archive/refs/tags/v2.5.21.tar.gz) | Install the [build tools](docs/linux-source.md#prerequisites), then run `bash build-linux.sh`. |

Use a current NVIDIA driver. Download your target GGUF separately and keep all shards together with their original names. Auto Pack prepares the model on first use. AutoTune checks your GPU, CPU and available memory.

**Windows** · Extract into a new folder. Open `Wizza Desktop.exe`, select a model and click **Start engine**. Already have the files? Point Desktop to your existing models folder.

**Linux** · From the extracted directory, replace the example path with your model folder.

```bash
bash start-wizza-linux.sh models/qwen4-35b-a3b-iq4-xs-atomic
```

Open [Studio](http://127.0.0.1:8090/) or point an OpenAI-compatible client at `http://127.0.0.1:8090/v1`.

## Models

**All four models support multiple GGUF quantizations.** The table shows one example per model. Choose a quant that fits your VRAM and system RAM.

| Model | Example quant | Source |
| --- | --- | --- |
| Qwen4 35B A3B | [AD-IQ4_XS](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/tree/main) | AtomicChat |
| Qwen3.8 Flash Next | [IQ2_XS](https://huggingface.co/SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF/tree/main/IQ2_XS) | SC117 |
| Muse Glimmer 1.5 30B | [IQ2_S](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF/blob/main/Muse-Glimmer-1.5-30B-Uncensored-IQ2_S.gguf) | AtomicChat |
| NemoChonk Nano 95B A7B | [IQ2_XXS](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF/tree/main/NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ2_XXS) | AtomicChat |

[Qwen4 benchmark](benchmarks/qwen4-iq4-xs-native-high.json) · [Hardware tuning](docs/hardware-tuning.md) · [Desktop and LAN](desktop/electron/README.md) · [DFlash2 sources](docs/provenance.md#built-in-draft-weights)

### Optional workload profiles

`tools/bench_profiles.py` is a standalone benchmark client for an already running server. It does not change startup, AutoTune or model files.

```bash
python tools/bench_profiles.py --profile chat
python tools/bench_profiles.py --profile long-context --contexts 8k,32k --repeat 3 --output long.json
python tools/bench_profiles.py --profile all --output profiles.json
```

Profiles cover short chat, long-context prefill with a needle and warm follow-up, an offline agentic tool conversation, parallel 2/4 requests, and optional quality checks with `--baseline` comparison. Use `--base-url` for a different port and set `WIZZA_API_KEY` if auth is enabled. Results print as a small card and one-line summary, and `--output` or `--json` emits the full JSON.

## Credits

- **Engine** · [siriwiz](https://github.com/siriwiz) · [Strata](https://github.com/Niko1221/Strata) ([Niko1221](docs/licenses/Strata-MIT.txt), [JetBrains](LICENSE)) · [ggml](native-v2/runtime/third_party/ggml/LICENSE) · [llama.cpp](docs/licenses/ggml-legacy-MIT.txt)
- **Vision** · [Atomic Engine, Strata and PolyStrata](docs/vision-notices.txt) (VecSzn).
- **Models and GGUFs** · Qwen, Muse, Mistral, AtomicChat and SC117.
- **[DFlash2 drafts](docs/provenance.md#built-in-draft-weights)** · RadixArk, incoai, AtomicChat and TensorFold. NemoChonk (2026 - Mistral).
- **App** · NVIDIA CUDA, Python, Electron, Chromium and [chat libraries](web/chat-licenses.txt).

Wizza is [MIT licensed](LICENSE). Bundled software and weights retain their own licenses.
