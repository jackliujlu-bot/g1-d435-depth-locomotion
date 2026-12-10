#!/bin/bash
# 从 GitHub Release 下载全部中间存档 (约 190 MB), 并摆成训练脚本能续训的目录结构:
#   老师 17 个阶段终点 → unitree_rl_lab/logs/rsl_rl/g1_depth_teacher/2000-01-01_00-00-00_teacher_<阶段>/model_<轮数>.pt
#                       (有了它们, ./scripts/train_teacher.sh <任意阶段> 都能直接开始)
#   学生 DAgger 2000/2250/2500 → checkpoints/extra/ (平均后就是 sB)
#   soup7 (54x96) 的 ONNX → checkpoints/extra/
#   训练过程原始数据 training_logs.tar.gz (58 MB, TensorBoard 曲线/参数/全部验收结果/终端输出) → checkpoints/extra/
#   用法: ./scripts/download_checkpoints.sh [只下这些文件名...]
set -e
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
URL=https://github.com/jackliujlu-bot/g1-d435-depth-locomotion/releases/download/checkpoints-v1
FILES=${*:-$(curl -fsSL $URL/SHA256SUMS | awk '{print $2}')}
mkdir -p "$REPO/checkpoints/extra"; cd "$REPO/checkpoints/extra"
curl -fsSL -o SHA256SUMS $URL/SHA256SUMS
for f in $FILES; do
  [ -f "$f" ] || { echo "下载 $f"; curl -fL --retry 3 -o "$f" "$URL/$f"; }
done
grep -F -f <(printf '%s\n' $FILES) SHA256SUMS | sha256sum -c -
for f in $FILES; do
  case $f in teacher_*_model_*.pt)
    stage=${f#teacher_}; stage=${stage%%_model_*}; it=${f##*_model_}
    d=$TEACHER_LOGS/2000-01-01_00-00-00_teacher_$stage; mkdir -p "$d"
    ln -sf "$REPO/checkpoints/extra/$f" "$d/model_$it"
    echo "  $d/model_$it";;
  esac
done
