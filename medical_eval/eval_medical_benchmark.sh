#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MPOPD_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-python3}"
CHECKPOINTS_ROOT="${CHECKPOINTS_ROOT:-${MPOPD_ROOT}/checkpoints}"
RESULTS_ROOT="${RESULTS_ROOT:-${MPOPD_ROOT}/eval_results}"
EVAL_SCRIPT="${EVAL_SCRIPT:-${SCRIPT_DIR}/eval_medical.py}"
BENCHMARK_SCRIPT="${SCRIPT_DIR}/eval_medical_benchmark.py"
EVAL_CUDA_VISIBLE_DEVICES="${EVAL_CUDA_VISIBLE_DEVICES:-}"
EVAL_ENABLE_THINKING="${EVAL_ENABLE_THINKING:-false}"
EVAL_RESULTS_SUBDIR="${EVAL_RESULTS_SUBDIR:-medical}"

cmd=(
  "${PYTHON_BIN}" "${BENCHMARK_SCRIPT}"
  --checkpoints-root "${CHECKPOINTS_ROOT}"
  --results-root "${RESULTS_ROOT}"
  --eval-script "${EVAL_SCRIPT}"
  --results-subdir "${EVAL_RESULTS_SUBDIR}"
)

if [[ -n "${EVAL_CUDA_VISIBLE_DEVICES}" ]]; then
  cmd+=(--cuda-visible-devices "${EVAL_CUDA_VISIBLE_DEVICES}")
fi

case "${EVAL_ENABLE_THINKING,,}" in
  1|true|yes|y|on)
    cmd+=(--enable_thinking)
    ;;
esac

if [[ -n "${EVAL_MAX_TOKENS:-}" ]]; then
  cmd+=(--max_tokens "${EVAL_MAX_TOKENS}")
fi

if [[ -n "${EVAL_TEMPERATURE:-}" ]]; then
  cmd+=(--temperature "${EVAL_TEMPERATURE}")
fi

if [[ -n "${EVAL_TOP_P:-}" ]]; then
  cmd+=(--top_p "${EVAL_TOP_P}")
fi

if [[ -n "${EVAL_MEDICAL_N:-}" ]]; then
  cmd+=(--n "${EVAL_MEDICAL_N}")
fi

"${cmd[@]}" "$@"
