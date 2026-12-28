#!/bin/bash
#SBATCH --job-name=prune-arm-forecast
#SBATCH --partition=share,dgxh
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:25:00
#SBATCH --array=1-23
#SBATCH --constraint=el9
# CPU only, no simulator. One share of the recorded layouts, followed from both rest poses with the planner's geometry
# (tools/plan_arm_repeats.py forecast-part). First argument: a clean clone with the commit to run and links to the
# recordings (artifacts, third_party/src). Second: a new directory for the parts, outside the repository.
# el9 only: the simulator's Python, which reads the orchard, does not start on the older nodes without its container.
# The number of shares is fixed here, not taken from the array, so that some shares can be run again by themselves.
set -euo pipefail
SHARES=23
CODE="${1:?requires a clone}" OUT="${2:?requires an output directory}"
cd "$CODE"
unset LD_LIBRARY_PATH
export PYTHONPATH="/nfs/hpc/share/$USER/sil-pydeps" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"/nfs/hpc/share/$USER/miniforge3/envs/depth-env/bin/python" tools/plan_arm_repeats.py forecast-part \
    --shard "$SLURM_ARRAY_TASK_ID/$SHARES" --output "$OUT/part_$SLURM_ARRAY_TASK_ID.json"
