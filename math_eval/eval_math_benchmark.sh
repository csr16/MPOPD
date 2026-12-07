#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MPOPD_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-python3}"
CHECKPOINTS_ROOT="${CHECKPOINTS_ROOT:-${MPOPD_ROOT}/checkpoints}"
RESULTS_ROOT="${RESULTS_ROOT:-${MPOPD_ROOT}/eval_results}"
EVAL_SCRIPT="${EVAL_SCRIPT:-${SCRIPT_DIR}/eval_math.py}"
BENCHMARK_SCRIPT="${SCRIPT_DIR}/eval_math_benchmark.py"
EVAL_N="${EVAL_N:-32}"
EVAL_CUDA_VISIBLE_DEVICES="${EVAL_CUDA_VISIBLE_DEVICES:-}"
EVAL_ENABLE_THINKING="${EVAL_ENABLE_THINKING:-false}"
EVAL_RESULTS_SUBDIR="${EVAL_RESULTS_SUBDIR:-}"

cmd=(
  "${PYTHON_BIN}" "${BENCHMARK_SCRIPT}"
  --checkpoints-root "${CHECKPOINTS_ROOT}"
  --results-root "${RESULTS_ROOT}"
  --eval-script "${EVAL_SCRIPT}"
  --n "${EVAL_N}"
)

if [[ -n "${EVAL_RESULTS_SUBDIR}" ]]; then
  cmd+=(--results-subdir "${EVAL_RESULTS_SUBDIR}")
fi

if [[ -n "${EVAL_CUDA_VISIBLE_DEVICES}" ]]; then
  cmd+=(--cuda-visible-devices "${EVAL_CUDA_VISIBLE_DEVICES}")
fi

case "${EVAL_ENABLE_THINKING,,}" in
  1|true|yes|y|on)
    cmd+=(--enable_thinking)
    ;;
esac

"${cmd[@]}" "$@"
