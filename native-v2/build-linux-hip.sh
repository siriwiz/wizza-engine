#!/usr/bin/env bash
# ==============================================================================
# WIZZA ENGINE v2.3 — NATIVE LINUX AMD (HIP) BUILD
# ==============================================================================
# Builds native Linux binaries with HIP for AMD wave32 GPUs (default gfx1201,
# RX 9070 / 9070 XT). Requires ROCm with hip, hipBLAS and the HIP compiler
# (e.g. /opt/rocm). hipBLASLt is optional; without it the solution-table
# dispatch is unavailable.
#
# Usage:
#   ./build-linux-hip.sh                 # builds both Qwen4 (40L) & Flash-Next (48L)
#   ./build-linux-hip.sh q4_lite        # Qwen4-35B-A3B only
#   ./build-linux-hip.sh flash_next     # Qwen3.8-Flash-Next only
#   HIP_ARCHS="gfx1201" JOBS=3 ./build-linux-hip.sh q4_lite
# ==============================================================================
set -euo pipefail
cd "$(dirname "$0")"

TARGET="${1:-all}"
HIP_ARCHS="${HIP_ARCHS:-gfx1201}"
JOBS="${JOBS:-3}"
ROCM_PREFIX="${ROCM_PREFIX:-/opt/rocm}"
HIP_COMPILER="${HIP_COMPILER:-${ROCM_PREFIX}/llvm/bin/clang++}"

build_one() {
  local geo="$1"
  local bdir="build-hip-${geo}"
  local out_name="wizza-engine"
  if [[ "$geo" == "flash_next" ]]; then
    out_name="wizza-flashnext"
  fi
  echo "[WIZZA HIP] Configuring geometry=${geo} archs=${HIP_ARCHS} jobs=${JOBS}..."
  cmake -S engine -B "${bdir}" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DWIZZA_GEOMETRY="${geo}" \
    -DWIZZA_ENABLE_HIP=ON \
    -DCMAKE_HIP_ARCHITECTURES="${HIP_ARCHS}" \
    -DCMAKE_HIP_COMPILER="${HIP_COMPILER}" \
    -DCMAKE_PREFIX_PATH="${ROCM_PREFIX}"
  cmake --build "${bdir}" --target wizza -j "${JOBS}"
  mkdir -p ../bin
  cp -f "${bdir}/wizza-engine" "../bin/${out_name}"
  chmod +x "../bin/${out_name}"
  echo "[WIZZA HIP] Installed ../bin/${out_name}"
}

if [[ "$TARGET" == "all" ]]; then
  build_one q4_lite
  build_one flash_next
else
  build_one "$TARGET"
fi
