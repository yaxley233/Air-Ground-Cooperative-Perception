#!/usr/bin/env bash
# Resolve the experiment modules relative to this checkout.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export OMP_WAIT_POLICY=PASSIVE CUBLAS_WORKSPACE_CONFIG=:4096:8
export TORCH_HOME="$ROOT/runtime/weights_cache"
export PYTHONPATH="$ROOT/src:$ROOT/scripts:$ROOT/scripts/navigation:$ROOT/scripts/perception:$ROOT/scripts/capture${PYTHONPATH:+:$PYTHONPATH}"
exec "${PYTHON:-python3}" -u "$@"
