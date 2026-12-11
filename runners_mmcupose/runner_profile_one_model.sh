#!/usr/bin/env bash
set -euo pipefail

# Edit this path (relative to models/ and logs/, without .h/.txt extension).
MODEL_RELPATH="compressed/int8/GF_woa/mars_e300_GF_woa_lstm_set_A"

RUNNER_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TFLM_ROOT="$(cd "${RUNNER_ROOT}/.." && pwd)"
PROFILE_BIN="${TFLM_ROOT}/bazel-bin/runners_mmcupose/profile_mem_lat"

if [[ $# -ge 1 ]]; then
  MODEL_RELPATH="$1"
fi

MODEL_SYMBOL="$(basename "${MODEL_RELPATH}")"
LOG_FILE="${RUNNER_ROOT}/logs/${MODEL_RELPATH}.txt"

export TFLM_PROFILE_LOGS_ROOT="${RUNNER_ROOT}/logs"
# Prefer full relpath so compressed vs compressed_3lstms do not collide by stem.
export TFLM_PROFILE_MODEL="${MODEL_RELPATH}"

if [[ ! -x "${PROFILE_BIN}" ]]; then
  echo "profile_mem_lat not found; run ./runner_build.sh first" >&2
  exit 1
fi

python3 "${RUNNER_ROOT}/generate_models_registry.py"

cd "${RUNNER_ROOT}"
echo "Profiling model: ${MODEL_SYMBOL}"
echo "Model path: ${MODEL_RELPATH}"
echo "Log file: ${LOG_FILE}"
"${PROFILE_BIN}"
echo "Wrote log: ${LOG_FILE}"
