#!/bin/bash
#SBATCH --job-name=prune-track-bench
#SBATCH --partition=share,dgxh
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --array=1-16
# CPU only, no simulator. One share of the listed recordings through every tracker (tools/tracking_benchmark.py).
# Arguments: a clean clone with a link to the recordings (artifacts), a JSON list of runs, a new directory for the
# parts, and optionally the joined tracker's settings, which are then the only candidate besides the reference.
set -euo pipefail
SHARES=16
CODE="${1:?requires a clone}" RUNS="${2:?requires a list of runs}" OUT="${3:?requires an output directory}"
EXTRA=()
if [[ -n "${4:-}" ]]; then EXTRA=(--trackers baseline reference --combined "$4"); fi
cd "$CODE"
unset LD_LIBRARY_PATH
export PYTHONPATH="/nfs/hpc/share/$USER/sil-pydeps" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
"/nfs/hpc/share/$USER/miniforge3/envs/depth-env/bin/python" tools/tracking_benchmark.py --runs "$RUNS" \
    --shard "$SLURM_ARRAY_TASK_ID/$SHARES" --output "$OUT/part_$SLURM_ARRAY_TASK_ID.json" "${EXTRA[@]}"
