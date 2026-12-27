#!/bin/bash
set -euo pipefail
cd "${OV_CACHE:-/tmp}"
exec "$PY" "$PRUNING_ROOT/hpc/inner/measure_runner_speed.py"
