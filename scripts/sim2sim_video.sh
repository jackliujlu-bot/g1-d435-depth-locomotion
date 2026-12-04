#!/bin/bash
# MuJoCo 里看一眼: 真机楼梯 (20cm 高 / 28cm 踏面 / 3 级 / 平台 60cm / 宽 1m), 录视频。
#   用法: ./scripts/sim2sim_video.sh [student.pt] [vx]
set -e
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
ST=$(realpath "${1:-$REPO/checkpoints/student_sB.pt}")
mkdir -p "$REPO/runs"
MUJOCO_GL=${MUJOCO_GL:-egl} python "$DEPTH_SCRIPTS"/sim2sim_depth.py --student "$ST" --step_h 0.2 --tread 0.28 --n_steps 3 --platform 0.6 \
  --stair_width 1.0 --vx ${2:-0.5} --governor --trials 1 --seconds 15 --video "$REPO/runs/sim2sim_stairs.mp4"
echo "视频: $REPO/runs/sim2sim_stairs.mp4"
