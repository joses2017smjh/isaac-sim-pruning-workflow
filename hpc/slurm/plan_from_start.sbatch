#!/bin/bash
#SBATCH --job-name=prune-approach-cpu
#SBATCH --account=eecs
#SBATCH --partition=share
#SBATCH --constraint=el9
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=05:00:00
# tools/plan_from_start.py over a group of spurs, one spur and one core per part, no GPU. The two inputs hold orchard
# geometry and stay outside the repository: known_map_planner.stream_export and orchard_ground.stream_ground, stored.
# The number of parts is an argument, so that a lost part can be run again by itself (--array=17).
#   sbatch --array=1-228 hpc/slurm/plan_from_start.sbatch <clean clone> <export.npz> <ground.npz> <output folder> \
#     unseen 228
set -euo pipefail
CODE="${1:?requires a clean clone}"
EXPORT="${2:?requires the stored orchard}"
GROUND="${3:?requires the stored ground}"
OUT="${4:?requires an output folder}"
GROUP="${5:?requires a group: development or unseen}"
PARTS="${6:?requires the number of parts}"
test -z "$(git -C "$CODE" status --porcelain --untracked-files=no)" || { echo "the clone has changes" >&2; exit 2; }
mkdir -p "$OUT"
cd "$CODE"
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
echo "node $(hostname) code $(git rev-parse HEAD) group $GROUP part $SLURM_ARRAY_TASK_ID/$PARTS"
"/nfs/hpc/share/$USER/miniforge3/envs/depth-env/bin/python" tools/plan_from_start.py run \
  --group "$GROUP" --shard "$SLURM_ARRAY_TASK_ID/$PARTS" --export "$EXPORT" --ground "$GROUND" \
  --output "$OUT/part_$SLURM_ARRAY_TASK_ID.json"
