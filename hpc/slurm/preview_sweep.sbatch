#!/bin/bash
#SBATCH --job-name=prune-preview-sweep
#SBATCH --account=eecs
#SBATCH --partition=gpu,ampere
#SBATCH --constraint=a40|rtx8000
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=00:35:00
# One allocation that records previews of a frozen plan's spurs, one recorder process per spur, until the list
# or the time runs out (tools/queue_preview_sweep.py submits it; tools/run_preview_sweep.py is the loop).
# Not an array: an array would reserve the time limit once per spur. Nothing here is graded.
set -euo pipefail
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  echo "a preview sweep is one allocation, never an array" >&2
  exit 2
fi
export PRUNING_BATCH_DIR="${1:?requires frozen batch directory}"
export PRUNING_ROOT="$PRUNING_BATCH_DIR/code"
# When the allocation ends: Slurm's own figure, or the minutes reserved (35 unless given) from this line, less a
# little for the start. The submission's --time and this second argument come from the same number.
export PREVIEW_SWEEP_END_UNIX="${SLURM_JOB_END_TIME:-$(( $(date +%s) + ${2:-35} * 60 - 20 ))}"
export PREVIEW_SWEEP_GPU="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)"
export BHL_STACK=v60
source /nfs/hpc/share/$USER/Humanoid_Lite/bhl-robustness-ladder/slurm/_env.sh
setup_node_cache
export PYTHONPATH="$PRUNING_ROOT/source/isaaclab_pruning"
export ENABLE_CAMERAS=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export BHL_FORWARD_VARS="$BHL_FORWARD_VARS PRUNING_ROOT PRUNING_BATCH_DIR PREVIEW_SWEEP_END_UNIX PREVIEW_SWEEP_GPU SLURM_JOB_ID SLURMD_NODENAME OPENBLAS_NUM_THREADS MKL_NUM_THREADS"
echo "node $(hostname) gpu ${PREVIEW_SWEEP_GPU:-unknown} job $SLURM_JOB_ID ends $(date -d @"$PREVIEW_SWEEP_END_UNIX" +%T)"
bhl_exec "$PRUNING_ROOT/hpc/inner/preview_sweep.sh"
