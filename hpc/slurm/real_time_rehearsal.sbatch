#!/bin/bash
#SBATCH --job-name=prune-real-time
#SBATCH --partition=share
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --time=01:15:00
# CPU only. The scored run of docs/EVAL_PROTOCOL_REAL_TIME_2026-12-28.md: builds the gate and the arm's side from a clean
# clone and runs every level and kind twenty times, eight at once.
#   sbatch hpc/slurm/real_time_rehearsal.sbatch <clean clone> <output folder>
# A trial, which is never scored: FIRST_SEED=7 REPEATS=1 sbatch ...
set -euo pipefail
CODE="${1:?requires a clean clone}"
OUT="${2:?requires an output folder}"
FIRST_SEED="${FIRST_SEED:-20261228}"
REPEATS="${REPEATS:-20}"
KIND="${KIND:-all}"  # all, or holes for docs/EVAL_PROTOCOL_HOLES_2026-12-28.md
IMAGE="${IMAGE:-/nfs/hpc/share/$USER/containers/pruning_sil_humble_control.sif}"
test -z "$(git -C "$CODE" status --porcelain --untracked-files=no)" || { echo "the clone has changes" >&2; exit 2; }
test ! -e "$OUT" || { echo "$OUT exists; refusing to overwrite" >&2; exit 2; }
mkdir -p "$OUT"
BUILD=$(mktemp -d -p /tmp real-time.XXXXXX)
trap 'rm -rf "$BUILD"' EXIT
echo "node $(hostname) code $(git -C "$CODE" rev-parse HEAD) first seed $FIRST_SEED repeats $REPEATS start $(date -Is)"
# Apptainer takes the home folder only as --home. ROS writes its logs below it.
apptainer exec --cleanenv --home "$BUILD" --bind /nfs/hpc/share/"$USER" --env PYTHONNOUSERSITE=1,ROS_LOCALHOST_ONLY=1 \
  --env OPENBLAS_NUM_THREADS=1,OMP_NUM_THREADS=1 "$IMAGE" bash -c "
  set -eo pipefail
  source /opt/ros/humble/setup.bash
  cd $BUILD
  colcon build --base-paths $CODE/ros2 --packages-select pruning_sil_msgs pruning_sil_cpp pruning_arm_control \
    --event-handlers console_direct- --cmake-args -DCMAKE_BUILD_TYPE=RelWithDebInfo
  source install/setup.bash
  build/pruning_arm_control/test_command_watch
  cd $CODE
  for k in 1 2 3 4 5 6 7 8; do
    ROS_DOMAIN_ID=\$((50 + k)) python3 tools/rehearse_real_time.py --install $BUILD/install --kind $KIND \
      --seed $FIRST_SEED --repeats $REPEATS \
      --shard \$k/8 --output $OUT/part_\$k.json > $OUT/part_\$k.log 2>&1 &
  done
  wait
"
ls -la "$OUT"
echo "end $(date -Is)"
