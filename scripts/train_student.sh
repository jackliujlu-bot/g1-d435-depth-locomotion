#!/bin/bash
# 深度学生蒸馏 (DAgger): 老师 soupU2 → 学生 (D435 深度 36x64 + 本体感觉, CNN+GRU), 再取 3 个存档平均得到 sB。
#   用法: GPU=0 ./scripts/train_student.sh [老师.pt]
#   默认老师用仓库里的 checkpoints/teacher_soupU2.pt; 学生从 checkpoints/student_soup7_init.pt 初始化。
# 原实验: 单卡 2048 环境约 4.5 s/轮; 训到约 2900 轮就停了, 用 2000/2250/2500 三个存档。
set -e
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$LAB"
TEACHER=${1:-$REPO/checkpoints/teacher_soupU2.pt}
mkdir -p "$REPO/runs"
env $V8U_FLAGS G1_SELF_OCC=1 CUDA_VISIBLE_DEVICES=${GPU:-0} python scripts/depth/distill.py --headless \
  --teacher "$TEACHER" --init "$REPO/checkpoints/student_soup7_init.pt" \
  --num_envs ${NENV:-2048} --iters 3000 --beta_iters 300 --seed 5 \
  --log_dir "$LAB/logs/distill" --run_name dagger_u2
D=$(ls -d $LAB/logs/distill/*_dagger_u2 | tail -1)
python "$REPO/scripts/avg_student.py" "$REPO/runs/student_sB.pt" $D/student_2000.pt $D/student_2250.pt $D/student_2500.pt
