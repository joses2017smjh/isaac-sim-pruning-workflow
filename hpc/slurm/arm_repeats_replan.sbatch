#!/bin/bash
#SBATCH --job-name=prune-arm-replan
#SBATCH --partition=share,dgxh
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:30:00
#SBATCH --array=1-48
#SBATCH --constraint=el9
# CPU only, no simulator. One share of the planner's pool of 442 spurs, searched for a planned approach from the
# corrected arm's rest pose (tools/plan_arm_repeats.py replan-part). The planner's own search took 12.9 CPU-hours over
# the pool, and at most 15 minutes for one spur. Arguments as for arm_repeats_forecast.sbatch.
set -euo pipefail
SHARES=48
CODE="${1:?requires a clone}" OUT="${2:?requires an output directory}"
cd "$CODE"
unset LD_LIBRARY_PATH
export PYTHONPATH="/nfs/hpc/share/$USER/sil-pydeps" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"/nfs/hpc/share/$USER/miniforge3/envs/depth-env/bin/python" tools/plan_arm_repeats.py replan-part \
    --shard "$SLURM_ARRAY_TASK_ID/$SHARES" --output "$OUT/part_$SLURM_ARRAY_TASK_ID.json"
