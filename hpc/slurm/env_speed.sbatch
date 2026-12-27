#!/bin/bash
#SBATCH --job-name=prune-env-speed
#SBATCH --account=eecs
#SBATCH --partition=gpu,ampere
#SBATCH --constraint=a40|rtx8000
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=00:35:00
# One allocation that times the training environment at a ladder of copy counts, one process per rung
# (tools/queue_env_speed.py submits it; tools/run_env_speed_ladder.py is the loop). A speed measurement:
# no policy, no learning, no checkpoint. Not an array.
set -euo pipefail
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  echo "the speed ladder is one allocation, never an array" >&2
  exit 2
fi
export PRUNING_BATCH_DIR="${1:?requires frozen batch directory}"
export PRUNING_ROOT="$PRUNING_BATCH_DIR/code"
# When the allocation ends: Slurm's own figure, or 35 minutes from this line less a little for the start.
export ENV_SPEED_END_UNIX="${SLURM_JOB_END_TIME:-$(( $(date +%s) + 35 * 60 - 20 ))}"
export ENV_SPEED_GPU="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)"
export BHL_STACK=v60
source /nfs/hpc/share/$USER/Humanoid_Lite/bhl-robustness-ladder/slurm/_env.sh
setup_node_cache
export PYTHONPATH="$PRUNING_ROOT/source/isaaclab_pruning"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export BHL_FORWARD_VARS="$BHL_FORWARD_VARS PRUNING_ROOT PRUNING_BATCH_DIR ENV_SPEED_END_UNIX ENV_SPEED_GPU SLURM_JOB_ID SLURMD_NODENAME OPENBLAS_NUM_THREADS MKL_NUM_THREADS"
echo "node $(hostname) gpu ${ENV_SPEED_GPU:-unknown} job $SLURM_JOB_ID ends $(date -d @"$ENV_SPEED_END_UNIX" +%T)"
bhl_exec "$PRUNING_ROOT/hpc/inner/env_speed_ladder.sh"
