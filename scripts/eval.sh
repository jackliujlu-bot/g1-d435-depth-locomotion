#!/bin/bash
# MuJoCo 22 项验收 (对应 7 条需求), 部署端设置与真机 controller 相同:
#   摇杆斜率 2.0 m/s² (ACC_LIM), 航向保持 PI (Kp 2.0, HOLD_KI=1)。
#   用法: ./scripts/eval.sh <student.pt> [种子偏移 0/100/200] [--quick]
#   评老师: ./scripts/eval.sh <teacher.pt> 0 --teacher
set -e
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$LAB"
CK=$(realpath "$1"); SO=${2:-0}; shift; shift || true
NAME=$(basename "$CK" .pt)
mkdir -p "$REPO/runs"
HOLD_KI=${HOLD_KI:-1} ACC_LIM=${ACC_LIM:-2.0} python scripts/depth/eval_v8_suite.py --student "$CK" --seed_offset $SO \
  --out "$REPO/runs/accept_${NAME}_s${SO}.json" --jobs ${JOBS:-20} "$@" | tee "$REPO/runs/accept_${NAME}_s${SO}.log"
