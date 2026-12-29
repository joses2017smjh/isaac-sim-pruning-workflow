#!/bin/bash
#SBATCH --job-name=prune-arm-cpu
#SBATCH --account=eecs
#SBATCH --partition=dgxh,share
#SBATCH --constraint=el9
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --array=0-3
# The simulator's physics on a CPU: no GPU is asked for. One arm and one start pose per task
# (tools/queue_corrected_arm.py submits it from a frozen snapshot; hpc/inner/measure_corrected_arm.py is the run).
set -euo pipefail
BATCH="${1:?requires frozen batch directory}"
export PRUNING_ROOT="$BATCH/code" BHL_STACK=v60
source /nfs/hpc/share/$USER/Humanoid_Lite/bhl-robustness-ladder/slurm/_env.sh
setup_node_cache
readarray -t RUN < <(/usr/bin/python3 -c '
import json, sys
run = json.load(open(sys.argv[1]))["runs"][int(sys.argv[2])]
print(run["name"]); print(run["arm"]); print(run["pose"])
[print(f"{key}={value}") for key, value in sorted(run["robot_environment"].items())]' "$BATCH/plan.json" "$SLURM_ARRAY_TASK_ID")
OUT="$BATCH/runs/${RUN[0]}"
[[ -e "$OUT.json" ]] && { echo "this run exists and is not repeated: $OUT.json" >&2; exit 2; }
ROBOT=()
for pair in "${RUN[@]:3}"; do ROBOT+=(--env "$pair"); done
# Its own home: tasks on one node must not share the simulator's cache files.
HOME_DIR=$(mktemp -d "$TMPDIR/arm_cpu_XXXXXX")
trap 'command rm -rf "$HOME_DIR"' EXIT
SCRATCH=()
[[ -d "/scratch/$USER" ]] && SCRATCH=(--bind "/scratch/$USER")
echo "node $(hostname) run ${RUN[0]} job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
apptainer exec --cleanenv --home "$HOME_DIR:/home/run" --bind "/nfs/hpc/share/$USER" "${SCRATCH[@]}" --pwd "$HOME_DIR" \
  --env PRUNING_ROOT="$PRUNING_ROOT" --env BENCH_OUT="$OUT.json" --env OMP_NUM_THREADS=4 \
  --env PRUNING_ARM_NAME="${RUN[1]}" --env PRUNING_ARM_POSE="${RUN[2]}" --env PYTHONDONTWRITEBYTECODE=1 \
  --env OMNI_CRASHREPORTER_ENABLED=0 --env OMNI_TELEMETRY_DISABLE_ANONYMOUS_DATA=1 \
  --env OMNI_KIT_ACCEPT_EULA=YES --env WARP_CACHE_PATH="$HOME_DIR/warp" \
  --env SLURM_JOB_ID="$SLURM_JOB_ID" --env SLURMD_NODENAME="$SLURMD_NODENAME" "${ROBOT[@]}" \
  "$SIF" timeout -k 15 780 "$PY" "$PRUNING_ROOT/hpc/inner/measure_corrected_arm.py" > "$OUT.log" 2>&1 || true
grep "^ARM " "$OUT.log"
