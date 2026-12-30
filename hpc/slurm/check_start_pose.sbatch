#!/bin/bash
#SBATCH --job-name=prune-start-cpu
#SBATCH --account=eecs
#SBATCH --partition=share,dgxh
#SBATCH --constraint=el9
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:40:00
# The simulator's physics on a CPU: no GPU is asked for. Starts from a list, one process each
# (hpc/inner/check_start_pose.py), as an array over the list's shards.
#   sbatch --array=1-8 hpc/slurm/check_start_pose.sbatch <clean clone> <list.json> <output folder>
set -euo pipefail
export PRUNING_ROOT="${1:?requires a clean clone}" BHL_STACK=v60
LIST="${2:?requires a list of starts}"
OUT="${3:?requires an output folder}"
test -z "$(git -C "$PRUNING_ROOT" status --porcelain --untracked-files=no)" || { echo "the clone has changes" >&2; exit 2; }
source /nfs/hpc/share/$USER/Humanoid_Lite/bhl-robustness-ladder/slurm/_env.sh
setup_node_cache
mkdir -p "$OUT"
HOME_DIR=$(mktemp -d "$TMPDIR/start_cpu_XXXXXX")
trap 'command rm -rf "$HOME_DIR"' EXIT
SCRATCH=()
[[ -d "/scratch/$USER" ]] && SCRATCH=(--bind "/scratch/$USER")
echo "node $(hostname) code $(git -C "$PRUNING_ROOT" rev-parse HEAD) shard ${SLURM_ARRAY_TASK_ID:-1}/${SLURM_ARRAY_TASK_COUNT:-1}"
/usr/bin/python3 - "$LIST" "${SLURM_ARRAY_TASK_ID:-1}" "${SLURM_ARRAY_TASK_COUNT:-1}" <<'PY' > "$HOME_DIR/todo"
import json, sys
rows = json.load(open(sys.argv[1]))["starts"][int(sys.argv[2]) - 1 :: int(sys.argv[3])]
for row in rows:
    joints, error = row["joints_rad"], row["map_error_m"]
    way = [",".join(map(repr, row["quat_wxyz"])), row["standoff_m"], ",".join(map(repr, row["seed_w_m"]))] \
        if row.get("quat_wxyz") else ["-"] * 3
    print(row["target"][4:].replace("_", " "), row["start"], ",".join(map(repr, joints)) if joints else "-",
          ",".join(map(repr, error)), *way)
PY
# The list may name another robot of config/robot/ur5e_pruner.yaml; without one it is the default robot.
readarray -t ROBOT < <(/usr/bin/python3 -c '
import json, sys
for key, value in sorted(json.load(open(sys.argv[1])).get("robot_environment", {}).items()):
    print("--env"); print(f"{key}={sys.argv[2]}/{value}" if "/" in value else f"{key}={value}")' "$LIST" "$PRUNING_ROOT")
while read -r TREE VERTEX START_NAME JOINTS ERROR QUAT STANDOFF SEED; do
  NAME="tree${TREE}_${VERTEX}_${START_NAME}"
  [[ -e "$OUT/$NAME.json" ]] && { echo "this start was checked already and is not repeated: $NAME" >&2; continue; }
  START=(--env PRUNING_START_NAME="$START_NAME" --env PRUNING_MAP_ERROR_M="$ERROR")
  [[ $JOINTS == - ]] || START+=(--env PRUNING_START_JOINTS_RAD="$JOINTS")
  [[ $QUAT == - ]] || START+=(--env PRUNING_PLANNED_TOOL_QUAT="$QUAT" --env PRUNING_STANDOFF_M="$STANDOFF" \
    --env PRUNING_SEED_W_M="$SEED")
  apptainer exec --cleanenv --home "$HOME_DIR:/home/run" --bind "/nfs/hpc/share/$USER" "${SCRATCH[@]}" \
    --pwd "$HOME_DIR" --env PRUNING_ROOT="$PRUNING_ROOT" --env BENCH_OUT="$OUT/$NAME.json" --env OMP_NUM_THREADS=4 \
    --env OMNI_CRASHREPORTER_ENABLED=0 --env OMNI_TELEMETRY_DISABLE_ANONYMOUS_DATA=1 \
    --env PYTHONDONTWRITEBYTECODE=1 --env OMNI_KIT_ACCEPT_EULA=YES --env WARP_CACHE_PATH="$HOME_DIR/warp" \
    --env PRUNING_TARGET_TREE="$TREE" --env PRUNING_COMPONENT_VERTEX="$VERTEX" "${START[@]}" "${ROBOT[@]}" \
    --env SLURM_JOB_ID="$SLURM_JOB_ID" --env SLURMD_NODENAME="$SLURMD_NODENAME" \
    "$SIF" timeout -k 15 300 "$PY" "$PRUNING_ROOT/hpc/inner/check_start_pose.py" > "$OUT/$NAME.log" 2>&1 < /dev/null || true
  grep "^START " "$OUT/$NAME.log" || echo "START $NAME left no result"
done < "$HOME_DIR/todo"
