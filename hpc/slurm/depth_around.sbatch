#!/bin/bash
#SBATCH --job-name=prune-depth-around
#SBATCH --account=eecs
#SBATCH --partition=share,dgxh
#SBATCH --constraint=el9
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=00:40:00
#SBATCH --array=1-38
# CPU only, no simulator. One share of the held-back recordings (tools/score_depth_around.py).
# Arguments: a clean clone with a link to the recordings (artifacts), and a new directory for the parts.
set -euo pipefail
SHARES=38
CODE="${1:?requires a clone}" OUT="${2:?requires an output directory}"
cd "$CODE"
test -z "$(git status --porcelain --untracked-files=no)" || { echo "the clone has changes" >&2; exit 2; }
unset LD_LIBRARY_PATH
export PYTHONPATH="/nfs/hpc/share/$USER/sil-pydeps:source/isaaclab_pruning" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"/nfs/hpc/share/$USER/miniforge3/envs/depth-env/bin/python" tools/score_depth_around.py follow \
    --shard "$SLURM_ARRAY_TASK_ID/$SHARES" --output "$OUT/part_$SLURM_ARRAY_TASK_ID.json"
