#!/bin/bash
# 导出学生为 ONNX (含 GRU 隐状态), 并校验 ONNX 与 PyTorch 输出一致。
#   用法: ./scripts/export.sh [student.pt] [输出目录]
set -e
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$LAB"
ST=$(realpath "${1:-$REPO/checkpoints/student_sB.pt}")
OUT=$(realpath -m "${2:-$REPO/runs/export_sB}")
python scripts/depth/export_student_onnx.py --student "$ST" --out "$OUT" --deploy_yaml "$REPO/assets/deploy.yaml"
sha256sum "$OUT/policy.onnx"
