#!/bin/bash
#SBATCH --job-name=prune-arm-side
#SBATCH --partition=share
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=00:40:00
# CPU only. The scored run of docs/EVAL_PROTOCOL_ARM_SIDE_2026-12-28.md: builds the gate and the arm's side from a clean
# clone, replays the gate bags through the managed gate, and runs every scenario ten times, four at once.
#   sbatch hpc/slurm/arm_side_rehearsal.sbatch <clean clone> <output folder>
# A trial, which is never scored: FIRST_SEED=7 REPEATS=1 sbatch ...
set -euo pipefail
CODE="${1:?requires a clean clone}"
OUT="${2:?requires an output folder}"
FIRST_SEED="${FIRST_SEED:-20261228}"
REPEATS="${REPEATS:-10}"
IMAGE="${IMAGE:-/nfs/hpc/share/$USER/containers/pruning_sil_humble_control.sif}"
test -z "$(git -C "$CODE" status --porcelain --untracked-files=no)" || { echo "the clone has changes" >&2; exit 2; }
test ! -e "$OUT" || { echo "$OUT exists; refusing to overwrite" >&2; exit 2; }
mkdir -p "$OUT"
BUILD=$(mktemp -d -p /tmp arm-side.XXXXXX)
trap 'rm -rf "$BUILD"' EXIT
echo "node $(hostname) code $(git -C "$CODE" rev-parse HEAD) first seed $FIRST_SEED repeats $REPEATS start $(date -Is)"
# Apptainer takes the home folder only as --home. ROS writes its logs below it.
apptainer exec --cleanenv --home "$BUILD" --bind /nfs/hpc/share/"$USER" --env PYTHONNOUSERSITE=1,ROS_LOCALHOST_ONLY=1 \
  --env OPENBLAS_NUM_THREADS=1,OMP_NUM_THREADS=1 "$IMAGE" bash -c "
  set -eo pipefail
  source /opt/ros/humble/setup.bash
  cd $BUILD
  colcon build --base-paths $CODE/ros2 --packages-select pruning_sil_msgs pruning_sil_cpp pruning_sil pruning_arm_control \
    --event-handlers console_direct- --cmake-args -DCMAKE_BUILD_TYPE=RelWithDebInfo
  source install/setup.bash
  build/pruning_arm_control/test_command_watch
  cd $CODE
  export PYTHONPATH=$CODE/source/isaaclab_pruning:$CODE/ros2/pruning_sil:\$PYTHONPATH
  ROS_DOMAIN_ID=50 python3 tools/gate_bags.py check --output $OUT/managed_gate_bags.json \
    --gate $BUILD/install/pruning_sil_cpp/lib/pruning_sil_cpp/managed_safety_gate_node
  for k in 1 2 3 4; do
    ROS_DOMAIN_ID=\$((50 + k)) python3 tools/rehearse_arm_side.py --install $BUILD/install --scenario all \
      --seed $FIRST_SEED --repeats $REPEATS \
      --shard \$k/4 --output $OUT/part_\$k.json > $OUT/part_\$k.log 2>&1 &
  done
  wait
"
ls -la "$OUT"
echo "end $(date -Is)"
