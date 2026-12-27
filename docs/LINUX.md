# Wizza on Linux

## Dependencies

This page covers a source checkout. The packaged NVIDIA server carries its own
runtime, see [release-2.5.13.md](release-2.5.13.md).

The launch script uses `.venv/bin/python` when it exists, otherwise `python3`.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

The engine is built on first server start when `bin/` has none: CUDA on NVIDIA
hosts, HIP on AMD ROCm hosts (see [AMD_HIP.md](AMD_HIP.md)). Setting `CUDA_ARCHS`
selects the CUDA build even when no NVIDIA GPU is visible. `mistral5` and `nemo`
instead build the native-nemo CUDA binary (`bin/nemo-cuda-v2/wizza-gguf`) when
it is missing, and never trigger the engine or HIP builds. The menu does not build
the engine: start the server from the script once before using `menu`.

## Commands

```sh
./start-wizza-linux.sh                  # start the server (Qwen4 Hyper)
./start-wizza-linux.sh focus            # or turbo, lossless, flashnext, a .gguf path
./start-wizza-linux.sh menu             # launcher (WIZZA.cmd)
./start-wizza-linux.sh menu models      # any WIZZA.cmd argument works after `menu`
./start-wizza-linux.sh monitor          # live monitor (MONITOR.cmd)
./start-wizza-linux.sh monitor --once   # print one snapshot
./start-wizza-linux.sh stop             # stop the server and engine
```

Where the console says `WIZZA.cmd`, use `./start-wizza-linux.sh menu`.

## Images

Images need the CPU encoder at `bin/strata-vision`, see
[vision-notices.txt](vision-notices.txt). The first image attached in Studio downloads
the 899 MB projector into `cache/vision`. For API-only use, run
`.venv/bin/python tools/setup_studio_files.py` once or start the server with
`WIZZA_VISION_DOWNLOAD=1`.

## Stopping

Ctrl+C in the server terminal, or `stop` from any terminal. `stop` sends
SIGTERM to this installation's server and engine, then SIGKILL to whatever is
still running after a bounded wait. It only signals your own processes that run
this folder's `server/wizza_server.py` or a binary under its `bin/`. Another
program holding port 8090 is reported and left running.

## Monitor keys

| Key | Action |
| --- | --- |
| Up / Down | Scroll |
| Page Up / Page Down | Scroll a page |
| Home / End | Top / bottom |
| Space | Pause or resume |
| R | Refresh |
| W | Open Studio |
| Q, 0 or Esc | Back |

In the menu, the arrows move the selection, Enter selects and Esc goes back.
