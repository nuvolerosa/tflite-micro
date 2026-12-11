#!/usr/bin/env bash
set -euo pipefail

RUNNER_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TFLM_ROOT="$(cd "${RUNNER_ROOT}/.." && pwd)"
PROFILE_BIN="${TFLM_ROOT}/bazel-bin/runners_mmcupose/profile_mem_lat"

export TFLM_PROFILE_LOGS_ROOT="${RUNNER_ROOT}/logs"
# Optional: export TFLM_PROFILE_MODEL=mars_e300_GF_woa_lstm_set_A

if [[ ! -x "${PROFILE_BIN}" ]]; then
  echo "Building profile_mem_lat..."
  (cd "${TFLM_ROOT}" && bazel build //runners_mmcupose:profile_mem_lat)
fi

python3 "${RUNNER_ROOT}/generate_models_registry.py"
# dynamic models under compressed/dynamic/ are excluded by default
cd "${RUNNER_ROOT}"
"${PROFILE_BIN}"
echo "Logs written under ${TFLM_PROFILE_LOGS_ROOT}"
