#!/bin/bash
set -euo pipefail
# Isaac sends crash dumps and anonymous usage data to its maker unless it is told not to. A dump names the user's folders.
export OMNI_CRASHREPORTER_ENABLED=0 OMNI_TELEMETRY_DISABLE_ANONYMOUS_DATA=1
cd "${OV_CACHE:-/tmp}"
exec "$PY" "$PRUNING_ROOT/hpc/inner/measure_step_response.py"
