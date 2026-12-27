#!/bin/bash
set -euo pipefail
cd "$PRUNING_ROOT"
exec "$PY" tools/run_env_speed_ladder.py --batch-dir "$PRUNING_BATCH_DIR"
