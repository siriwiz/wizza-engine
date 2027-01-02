#!/usr/bin/env bash
# Wizza Engine v2.5.22 headless Linux API and Studio
set -euo pipefail
cd "$(dirname "$0")"
TARGET="${1:-qwen4}"
shift || true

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
else
  PY="${WIZZA_PYTHON:-python3}"
  if [[ -x .venv/bin/python3 ]]; then PY=.venv/bin/python3; fi
fi
if [[ "${WIZZA_RUNTIME_HOST:-1}" == 1 ]]; then
  [[ -x bin/wizza-runtime-v2/wizza-runtime && -s bin/wizza-runtime-v2/wizza_runtime.so ]] || {
    echo "Build the Wizza native runtime first with bash build-linux.sh" >&2
    exit 1
  }
fi
exec "$PY" server/wizza_server.py --model "$TARGET" "$@"
