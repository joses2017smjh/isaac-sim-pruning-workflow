#!/bin/bash
#SBATCH --job-name=prune-arm-forecast
#SBATCH --partition=share,dgxh
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:25:00
#SBATCH --array=1-23
# CPU only, no simulator. One share of the recorded layouts, followed from both rest poses with the planner's geometry
# (tools/plan_arm_repeats.py forecast-part). First argument: a clean clone with the commit to run and links to the
# recordings (artifacts, third_party/src). Second: a new directory for the parts, outside the repository.
set -euo pipefail
CODE="${1:?requires a clone}" OUT="${2:?requires an output directory}"
cd "$CODE"
unset LD_LIBRARY_PATH
export PYTHONPATH="/nfs/hpc/share/$USER/sil-pydeps" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"/nfs/hpc/share/$USER/miniforge3/envs/depth-env/bin/python" tools/plan_arm_repeats.py forecast-part \
    --shard "$SLURM_ARRAY_TASK_ID/$SLURM_ARRAY_TASK_COUNT" --output "$OUT/part_$SLURM_ARRAY_TASK_ID.json"
