#!/bin/bash
set -euo pipefail
# Isaac sends crash dumps and anonymous usage data to its maker unless it is told not to. A dump names the user's folders.
export OMNI_CRASHREPORTER_ENABLED=0 OMNI_TELEMETRY_DISABLE_ANONYMOUS_DATA=1
cd "$PRUNING_ROOT"
# Resolve the promoted asset explicitly so both report paths retain provenance. PRUNING_ROBOT names another robot of
# config/robot/ur5e_pruner.yaml; without it the run uses the default one. An unknown name prints nothing, and the
# unset fields below stop the script.
readarray -t asset_fields < <("$PY" -c '
import os
from isaaclab_pruning.robot import load_ur5e_pruner_config, repository_root, robot_environment
named = robot_environment(os.environ.get("PRUNING_ROBOT"))
c = load_ur5e_pruner_config()["usd"]
print(named.get("PRUNING_ASSET_ID", c["asset_id"]))
print(named.get("PRUNING_USD", repository_root() / c["relative_path"]))
print(named.get("PRUNING_USD_EVIDENCE", repository_root() / c["import_evidence"]))
')
export PRUNING_ASSET_ID="${asset_fields[0]}"
export PRUNING_USD="${asset_fields[1]}"
export PRUNING_USD_EVIDENCE="${asset_fields[2]}"
"$PY" tools/check_isaac_render_stack.py \
    --lock docs/ENVIRONMENT.lock.json --output "$PRUNING_RENDER_DIR/preflight.json"

# Diagnose control and contacts in the same allocation. A failed smoke remains
# failed; it does not prohibit a separately labeled rendered demonstration.
if [[ "${PRUNING_RUN_ENV_SMOKE:-1}" == 1 ]]; then
    "$PY" hpc/inner/smoke_env.py || echo "Environment smoke failed; preserving its evidence."
fi
if [[ "${PRUNING_SMOKE_ONLY:-0}" == 1 ]]; then
    "$PY" -c 'import json,os,sys; r=json.load(open(os.environ["BENCH_OUT"])); print("Environment smoke ok:",r.get("ok")); sys.exit(0 if r.get("ok") is True else 1)'
    exit 0
fi
if [[ "${PRUNING_ROS2_LOOP:-0}" == 1 ]]; then
    # Isaac Sim's bundled ROS 2 Humble (rclpy for its own Python), appended so nothing it ships
    # shadows the simulator's packages. The controller and the C++ gate run in the SIL container.
    ROS_CORE="$(dirname "$PY")/../lib/python3.12/site-packages/isaacsim/exts/isaacsim.ros2.core/humble"
    [[ -d "$ROS_CORE/rclpy" ]] || { echo "Isaac Sim bundled ROS 2 not found at $ROS_CORE" >&2; exit 2; }
    export ROS_DISTRO=humble RMW_IMPLEMENTATION=rmw_fastrtps_cpp ROS_LOCALHOST_ONLY=1
    export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$ROS_CORE/lib"
    export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$ROS_CORE/rclpy"
    export ROS_LOG_DIR="${ROS_LOG_DIR:-$PRUNING_RENDER_DIR/ros_log}"
fi
"$PY" hpc/inner/render_pruning_workflow.py

# A preview-only run records no frames, so the validator below has nothing to read. Its driver
# (tools/run_preview_sweep.py) checks the preview files itself, in its own process.
if [[ "${PRUNING_PREVIEW_ONLY:-0}" == 1 ]]; then
    exit 0
fi

# Kit can close the interpreter with exit 0 after an application error.
# This independent process validates fresh output instead of trusting that exit.
"$PY" tools/validate_isaac_render.py "$PRUNING_RENDER_DIR"
