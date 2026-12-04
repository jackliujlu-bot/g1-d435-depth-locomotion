#!/bin/bash
# 不装 Isaac 的最小环境: 只拉 unitree_ros (G1 的 MuJoCo 模型), 装 requirements-mujoco.txt。
# 之后就能跑 sim2sim_video.sh / eval.sh / export.sh (训练仍需要 setup.sh + Isaac Lab)。
#   用法: python3 -m venv .venv && source .venv/bin/activate && ./scripts/setup_mujoco.sh
set -e
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO"
if [ ! -d third_party/unitree_ros ]; then
  mkdir -p third_party
  git clone --depth 1 https://github.com/unitreerobotics/unitree_ros.git third_party/unitree_ros
fi
pip install -r requirements-mujoco.txt
mkdir -p tmp runs
echo "完成。之后每次新开终端先: source scripts/env.sh"
