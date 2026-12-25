#!/usr/bin/env bash
# Wizza Engine v2.5.11 · headless Linux API and Studio
set -euo pipefail
cd "$(dirname "$0")"
TARGET="${1:-hyper}"
shift || true

if [[ -d bin/wheels ]]; then
  # Offline runtime. Never install packages into the user's global Python.
  export LD_LIBRARY_PATH="$PWD/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  if [[ ! -x .venv/bin/python3 ]]; then
    python3 -m venv .venv || { echo "Install python3-venv for your Python version." >&2; exit 1; }
  fi
  PY=.venv/bin/python3
  if ! "$PY" -c 'import jinja2, numpy, regex' 2>/dev/null; then
    "$PY" -m pip install --no-index --find-links=bin/wheels jinja2 numpy regex
  fi
  for file in wizza-engine wizza-flashnext qwen4-dflash2-v1.zip flashnext-dflash2-v1.zip; do
    [[ -s bin/$file ]] || { echo "Incomplete Linux runtime. Missing bin/$file" >&2; exit 1; }
  done
else
  PY=python3
  if [[ ! -x bin/wizza-engine && "$TARGET" != mistral5 ]]; then
    CUDA_ARCHS="${CUDA_ARCHS:-native}" bash native-v2/build-dgx-spark.sh
  fi
fi
exec "$PY" server/wizza_server.py --model "$TARGET" "$@"
