<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/wizza-dark.svg">
    <img src="docs/assets/wizza-light.svg" width="560" alt="Wizza Engine">
  </picture>
  <br>
  Local AI. Maximum performance.
</p>

<p align="center">
  <a href="https://github.com/siriwiz/wizza-engine/releases/tag/v2.5.15"><img src="https://img.shields.io/badge/Release-v2.5.15-BEFF39?style=for-the-badge&amp;labelColor=141614&amp;logo=github&amp;logoColor=BEFF39" alt="Release v2.5.15"></a>
  <a href="https://github.com/siriwiz/wizza-engine/releases/download/v2.5.15/wizza-engine-v2.5.15-windows-x64.7z"><img src="https://img.shields.io/badge/Windows-CUDA%2012-DEF7A8?style=for-the-badge&amp;labelColor=141614&amp;logo=nvidia&amp;logoColor=DEF7A8" alt="Windows CUDA 12"></a>
  <a href="https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF"><img src="https://img.shields.io/badge/Qwen4-AtomicChat-FFDC66?style=for-the-badge&amp;labelColor=141614&amp;logo=huggingface&amp;logoColor=FFDC66" alt="Qwen4 on AtomicChat"></a>
  <br>
  <a href="docs/hardware-tuning.md"><img src="https://img.shields.io/badge/AutoTune-Built%20in-BEFF39?style=for-the-badge&amp;labelColor=141614" alt="AutoTune Built in"></a>
  <a href="server/wizza_server.py"><img src="https://img.shields.io/badge/API-OpenAI%20%2B%20Anthropic-DEF7A8?style=for-the-badge&amp;labelColor=141614" alt="API OpenAI + Anthropic"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-ECEFED?style=for-the-badge&amp;labelColor=141614" alt="License MIT"></a>
</p>

## Wizza Desktop for Windows

Wizza Engine 2.5.15 compares Direct and Allbits for Qwen4 and Flash Next on compatible single-GPU RTX setups. AutoTune checks reference answers and speed, then saves its choice. First launch can take several minutes.

[Download Wizza Engine v2.5.15 with Desktop](https://github.com/siriwiz/wizza-engine/releases/download/v2.5.15/wizza-engine-v2.5.15-windows-x64.7z) · [What’s new](docs/release-2.5.15.md) · [Setup](#installation)

[Linux x86-64 server with DFlash2](https://github.com/siriwiz/wizza-engine/releases/download/v2.5.15/wizza-engine-v2.5.15-linux-x64.tar.gz) · [Linux instructions](#installation)

Choose a model, start the engine and chat in one window. Open **Telemetry** beside a reply to see prefill speed, decode speed and free VRAM. The sliders in the header open per-model settings.

![Wizza Desktop running AtomicChat Qwen4 with live telemetry beside a chat](docs/assets/wizza-desktop.png)

*The screenshot shows a single reply. For pooled throughput across seven tasks, see the [Native High benchmark](benchmarks/qwen4-iq4-xs-native-high.json).*

For OpenCode on a trusted LAN, open **Settings > Connection**, generate a key and enable LAN access. Copy the LAN URL and key to OpenCode. [Setup](desktop/electron/README.md#lan-access-for-opencode)

## Models

| Model | Edition | Files |
| --- | --- | --- |
| [Qwen4 35B A3B](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) | [AtomicChat · Uncensored](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) | [All GGUF files · AtomicChat](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/tree/main) |
| Qwen3.8 Flash-Next | [SC117 · Abliterated](https://huggingface.co/SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF) | [IQ2_XS · Both parts](https://huggingface.co/SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF/tree/main/IQ2_XS) |
| Muse Glimmer 1.5 30B | [AtomicChat · Uncensored](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF) | [IQ2_S · GGUF](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF/blob/main/Muse-Glimmer-1.5-30B-Uncensored-IQ2_S.gguf) |
| Mistral 5 Nano 95B A7B | [AtomicChat · Uncensored](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF) | [IQ2_XXS · GGUF](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF/blob/main/NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ2_XXS/NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ2_XXS.gguf) |

## Installation

The Windows setup below requires Windows 10 or 11 (64-bit), an NVIDIA GPU with a current driver and 50 GB of free space.

**1. Download [Wizza for Windows](https://github.com/siriwiz/wizza-engine/releases/download/v2.5.15/wizza-engine-v2.5.15-windows-x64.7z)**

Extract the archive with [7-Zip](https://www.7-zip.org/) into a writable folder. Keep the extracted folders together. The Windows download includes CUDA and separate offline DFlash2 helpers for Qwen4 and Flash Next.

**2. Add a model**

Open [Qwen4 35B A3B on AtomicChat](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) and choose [Files and versions](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/tree/main). For the benchmark setup, download both `AD-IQ4_XS` shards (22.63 GB and 12.80 GB). Keep both in `models/qwen4-35b-a3b-iq4-xs-atomic` with their original names. Wizza reads from both files after setup. If you already have the GGUF files, you can select their existing folder in the launcher.

**3. Open Wizza Desktop.exe**

Double-click `Wizza Desktop.exe` beside `WIZZA.cmd`. Open the model menu at the top left, click **Refresh** if needed, choose a model and click **Start engine**. Use **Stop engine** to unload a model started here. If Wizza is already running on port 8090, Desktop connects to it and the original launcher keeps control.

**Console and browser option**

The Windows download includes Python, PDF and Office readers and a CPU vision encoder. For Qwen4, attaching the first image in Studio automatically downloads the matching 899 MB vision projector if needed. Keep `cache/vision` for offline use. Text and documents work without downloading the projector.

Run `WIZZA.cmd`. In the launcher, choose **Select model**, pick your model and choose a mode if prompted. Select **Start engine** and keep PowerShell open. When the engine is ready, open [Wizza Studio](http://127.0.0.1:8090/). Choose **High** or **Extra High** in chat for reasoning. For the model's own thinking template, enable **Settings → Generation → Qwen4 native thinking**.

Double-click **MONITOR.cmd** to open the dashboard in a maximized window with a draggable title bar. You can also open a second terminal and run `.\WIZZA.cmd monitor` for live performance, or select **3 · Performance** while a model is running. Scroll with the mouse wheel, arrows or Page Up/Down. Home and End jump to the top and bottom. Space pauses the display, W opens Studio and Q returns without stopping inference. Use `.\WIZZA.cmd monitor --once` for a snapshot. The host expert allocation and GPU cache can contain the same weights. CPU share describes routing on the last decode.

<details>
<summary>Already have Qwen4 GGUF files?</summary>

Skip the model download. Put every original shard for one Qwen4 35B A3B model in its own folder under `models`. Keep the original filenames. If you have a trunk-only model, keep its matching `.ple` file too.

Run `.\WIZZA.cmd` and select the model. Wizza prepares the files on first use and selects DFlash2 for compatible models. [Offline setup](docs/qwen4-builtin.md)

</details>

<details>
<summary>Using Qwen3.8 Flash Next instead?</summary>

Download both [IQ2_XS shards](https://huggingface.co/SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF/tree/main/IQ2_XS) to `models/qwen38-flashnext-iq2-xs/IQ2_XS`.

Keep both files together. Allow at least 75 GB of free space for this setup. Run <code>.\WIZZA.cmd</code> and select Flash Next. Wizza prepares the model and chooses settings for your hardware. [Flash Next setup](docs/flashnext-builtin.md)

</details>

<details>
<summary>Upgrading from an earlier version</summary>

Extract the new Windows archive into a fresh folder. Reuse your `models` and `cache/vision` folders. Keep the new `python`, `bin` and `config` folders. Back up any custom settings.

</details>

<details>
<summary>Muse Glimmer on Windows</summary>

Use the Windows archive and the first two commands in step 2. Place the Muse GGUF in `models/muse-glimmer-1.5-30b/`. Wizza selects a [CUDA worker](docs/universal-dense.md) for your hardware. The Windows package targets GeForce RTX 20, 30, 40 and 50 series. Memory requirements depend on the model and context size. AutoTune checks the tensor formats of both the model and its optional DFlash2 draft. Different quantizations can work together. The shared Dense v2 worker checks output parity and timing on first use.

| Window | PowerShell |
| --- | --- |
| 64K · Default | `.\WIZZA.cmd muse` |
| 32K | `.\WIZZA.cmd muse 32k` |
| 256K | `.\WIZZA.cmd muse 256k` |
| 256K · Fast | `.\WIZZA.cmd muse 256k fast` |

Fast can use Q8 KV to save GPU memory. Answers may differ.

</details>

<details>
<summary>Linux installation</summary>

Extract `wizza-engine-v2.5.15-linux-x64.tar.gz` and open its directory. Run `sha256sum -c SHA256SUMS` before starting. Use a current NVIDIA driver, Python 3.12 or 3.14 and the matching `python3-venv`. The package includes CUDA runtime libraries, offline Python wheels and separate Qwen4 and Flash Next DFlash2 helpers. Supply your own model shards. Start the local API and Studio with

```bash
bash start-wizza-linux.sh models/qwen4-35b-a3b-iq4-xs-atomic --mode focus
```

For Flash Next, pass the folder containing its GGUF shards instead. The first run creates a local virtual environment. The Linux runtime covers native Qwen4 and Flash Next, with browser access on the server at `127.0.0.1:8090`. See [multi-GPU selection and verification](docs/release-2.5.11.md).

**Building from source**

The source tree excludes the trained drafter archives. Copy `bin/qwen4-dflash2-v1.zip` and `bin/flashnext-dflash2-v1.zip` from a runtime package for DFlash2.

With Git, Python 3.10+, CMake, Ninja and the NVIDIA CUDA Toolkit installed, run the following commands.

```bash
git clone --depth 1 --branch v2.5.15 https://github.com/siriwiz/wizza-engine.git
cd wizza-engine
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U huggingface_hub jinja2 regex numpy
hf download AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF --include 'Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-*-of-00002.gguf' --local-dir models/qwen4-35b-a3b-iq4-xs-atomic
CUDA_ARCHS=native bash native-v2/build-dgx-spark.sh q4_lite
bash start-wizza-linux.sh models/qwen4-35b-a3b-iq4-xs-atomic
```

Open [localhost:8090](http://127.0.0.1:8090/) once the engine is ready.

</details>

### Offline checks

The hardware-independent checks in `tools/check_*.py` run without a GPU or model files:

```bash
python -m pip install -r requirements.txt
python tools/run_checks.py
```

Scripts that need a live server, a GPU, a GGUF file or Playwright are listed as skipped; run those directly when the required setup is available.
