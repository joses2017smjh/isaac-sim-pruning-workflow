#!/bin/bash
#SBATCH --job-name=prune-env-cpu
#SBATCH --account=eecs
#SBATCH --partition=dgxh,share
#SBATCH --constraint=el9
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:45:00
# The simulator's physics on a CPU: no GPU is asked for. hpc/inner/check_training_env.py is the run.
#   sbatch hpc/slurm/training_env_check.sbatch <clone> <report.json> [train|held_out]
set -euo pipefail
export PRUNING_ROOT="${1:?requires a clone}" BHL_STACK=v60
OUT="${2:?requires a report file}"
[[ -e "$OUT" ]] && { echo "$OUT exists; not repeated" >&2; exit 2; }
source /nfs/hpc/share/$USER/Humanoid_Lite/bhl-robustness-ladder/slurm/_env.sh
setup_node_cache
readarray -t ROBOT < <(PYTHONPATH="$PRUNING_ROOT/source/isaaclab_pruning" /nfs/hpc/share/$USER/miniforge3/envs/depth-env/bin/python -c '
from isaaclab_pruning.policies.protocol import load_training_protocol
from isaaclab_pruning.robot import robot_environment
[print(f"--env\n{key}={value}") for key, value in sorted(robot_environment(load_training_protocol().robot).items())]')
HOME_DIR=$(mktemp -d "$TMPDIR/env_cpu_XXXXXX")
trap 'command rm -rf "$HOME_DIR"' EXIT
SCRATCH=()
[[ -d "/scratch/$USER" ]] && SCRATCH=(--bind "/scratch/$USER")
echo "node $(hostname) job $SLURM_JOB_ID code $(git -C "$PRUNING_ROOT" rev-parse HEAD)"
apptainer exec --cleanenv --home "$HOME_DIR:/home/run" --bind "/nfs/hpc/share/$USER" "${SCRATCH[@]}" --pwd "$HOME_DIR" \
  --env PRUNING_ROOT="$PRUNING_ROOT" --env PRUNING_SPLIT="${3:-train}" --env BENCH_OUT="$OUT" --env OMP_NUM_THREADS=6 --env PYTHONDONTWRITEBYTECODE=1 \
  --env OMNI_CRASHREPORTER_ENABLED=0 --env OMNI_TELEMETRY_DISABLE_ANONYMOUS_DATA=1 \
  --env OMNI_KIT_ACCEPT_EULA=YES --env WARP_CACHE_PATH="$HOME_DIR/warp" \
  --env SLURM_JOB_ID="$SLURM_JOB_ID" --env SLURMD_NODENAME="$SLURMD_NODENAME" "${ROBOT[@]}" \
  "$SIF" timeout -k 15 2520 "$PY" "$PRUNING_ROOT/hpc/inner/check_training_env.py" > "$OUT.log" 2>&1 || true
grep "^ENV " "$OUT.log"
