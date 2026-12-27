#!/usr/bin/env bash
# Wizza Engine v2.5.16 · Linux API, Studio, menu and monitor
#   start-wizza-linux.sh [mode | model folder | file.gguf] [server args]
#   start-wizza-linux.sh menu [args]        launcher, same arguments as WIZZA.cmd
#   start-wizza-linux.sh monitor [--once]   same as MONITOR.cmd
#   start-wizza-linux.sh stop               stop this installation's server and engine
# See docs/LINUX.md.
set -euo pipefail
cd "$(dirname "$0")"
TARGET="${1:-hyper}"
shift || true

PY=python3
if [[ -x .venv/bin/python ]]; then PY=.venv/bin/python; fi

if [[ "$TARGET" == stop ]]; then
  # Stopping needs only the standard library.
  exec "$PY" tools/wizza_ctl.py stop "$@"
fi

if [[ -d bin/wheels ]]; then
  # Offline runtime. Never install packages into the user's global Python.
  export LD_LIBRARY_PATH="$PWD/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  if [[ ! -x .venv/bin/python3 ]]; then
    # Select an interpreter matching the bundled offline wheels.
    for candidate in "${WIZZA_PYTHON:-python3}" python3.12 python3.14; do
      if "$candidate" -c 'import sys; sys.exit(sys.implementation.name != "cpython" or sys.version_info[:2] not in ((3, 12), (3, 14)))' 2>/dev/null; then
        "$candidate" -m venv .venv && break
      fi
    done
    [[ -x .venv/bin/python3 ]] || { echo "Install CPython 3.12 or 3.14 with venv." >&2; exit 1; }
  fi
  PY=.venv/bin/python3
  if ! "$PY" -c 'import pip, sys; sys.exit(sys.version_info[:2] not in ((3, 12), (3, 14)))' 2>/dev/null; then
    echo "Use a fresh runtime directory with CPython 3.12 or 3.14 and the matching venv package." >&2
    exit 1
  fi
  if ! "$PY" -c 'import jinja2, numpy, regex; from PIL import Image, ImageOps' 2>/dev/null; then
    "$PY" -m pip install --no-index --find-links=bin/wheels jinja2 numpy regex pillow
  fi
  if [[ -f bin/strata-vision && ! -x bin/strata-vision ]]; then chmod u+x bin/strata-vision; fi
  for file in wizza-engine wizza-flashnext qwen4-dflash2-v1.zip flashnext-dflash2-v1.zip; do
    [[ -s bin/$file ]] || { echo "Incomplete Linux runtime. Missing bin/$file" >&2; exit 1; }
  done
elif ! "$PY" -c 'import jinja2, numpy, regex'; then
  echo "Missing Python dependencies. Create the virtual environment with:" >&2
  echo "  python3 -m venv .venv" >&2
  echo "  .venv/bin/python -m pip install -r requirements.txt" >&2
  exit 1
fi

case "$TARGET" in
  menu) exec "$PY" server/wizza_launcher.py "$@" ;;
  monitor) exec "$PY" server/wizza_launcher.py monitor "$@" ;;
esac

if [[ ! -d bin/wheels ]]; then
  if [[ "$TARGET" == mistral5 || "$TARGET" == nemo ]]; then
    if [[ ! -x bin/nemo-cuda-v2/wizza-gguf ]]; then
      CUDA_ARCHS="${CUDA_ARCHS:-native}" bash native-nemo/build-cuda-linux.sh
    fi
  else
    # An explicit CUDA_ARCHS asks for the CUDA build even when no NVIDIA GPU is visible.
    if [[ -n "${CUDA_ARCHS:-}" || -e /dev/nvidiactl ]] || nvidia-smi -L >/dev/null 2>&1; then
      if [[ ! -x bin/wizza-engine ]]; then
        CUDA_ARCHS="${CUDA_ARCHS:-native}" bash native-v2/build-dgx-spark.sh
      fi
    else
      BINARY=wizza-engine GEOMETRY=q4_lite
      case "$TARGET" in
        flashnext|flash-next|qwen38|sc117) BINARY=wizza-flashnext GEOMETRY=flash_next ;;
      esac
      if [[ ! -x "bin/$BINARY" ]]; then
        if [[ -e /dev/kfd ]] && [[ -d /opt/rocm || -n "${ROCM_PREFIX:-}" ]]; then
          bash native-v2/build-linux-hip.sh "$GEOMETRY"
        else
          echo "No NVIDIA GPU and no AMD ROCm (/dev/kfd with /opt/rocm or ROCM_PREFIX) found." >&2
          exit 1
        fi
      fi
    fi
  fi
fi
if [[ -d bin/nemo-cuda-v2 ]]; then
  export LD_LIBRARY_PATH="$PWD/bin/nemo-cuda-v2${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
exec "$PY" server/wizza_server.py --model "$TARGET" "$@"
