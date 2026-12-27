#!/bin/bash
set -euo pipefail
cd "${OV_CACHE:-/tmp}"
exec "$PY" "$PRUNING_ROOT/hpc/inner/measure_env_speed.py"
