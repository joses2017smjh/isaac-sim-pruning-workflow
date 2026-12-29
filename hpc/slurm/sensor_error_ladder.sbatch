#!/bin/bash
#SBATCH --job-name=prune-sensor-errors
#SBATCH --partition=share,dgxh
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=01:00:00
#SBATCH --array=1-24
# CPU only, no simulator. One share of the listed recordings with every sensor error (tools/sensor_error_ladder.py).
# Arguments: a clean clone with a link to the recordings (artifacts), a JSON list of runs, a new directory for the parts.
set -euo pipefail
SHARES=24
CODE="${1:?requires a clone}" RUNS="${2:?requires a list of runs}" OUT="${3:?requires an output directory}"
cd "$CODE"
unset LD_LIBRARY_PATH
export PYTHONPATH="/nfs/hpc/share/$USER/sil-pydeps:source/isaaclab_pruning" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"/nfs/hpc/share/$USER/miniforge3/envs/depth-env/bin/python" tools/sensor_error_ladder.py --runs "$RUNS" \
    --shard "$SLURM_ARRAY_TASK_ID/$SHARES" --output "$OUT/part_$SLURM_ARRAY_TASK_ID.json"
