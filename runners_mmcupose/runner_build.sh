#!/usr/bin/env bash
set -euo pipefail

RUNNER_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TFLM_ROOT="$(cd "${RUNNER_ROOT}/.." && pwd)"
PROFILE_BIN="${TFLM_ROOT}/bazel-bin/runners_mmcupose/profile_mem_lat"

echo "Building profile_mem_lat..."
(cd "${TFLM_ROOT}" && bazel build //runners_mmcupose:profile_mem_lat)

echo "Built: ${PROFILE_BIN}"
