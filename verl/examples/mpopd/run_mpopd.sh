#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MPOPD_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
cd "$MPOPD_ROOT"
export PYTHONPATH="${MPOPD_ROOT}/verl${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1

exec python3 -m verl.trainer.main_ppo \
  --config-dir "${MPOPD_ROOT}/configs" \
  --config-name math \
  "$@"
