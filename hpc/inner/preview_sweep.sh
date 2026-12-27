#!/bin/bash
set -euo pipefail
cd "$PRUNING_ROOT"
exec "$PY" tools/run_preview_sweep.py --batch-dir "$PRUNING_BATCH_DIR"
