#!/bin/bash
# 不装 Isaac 的最小环境: 只拉 unitree_ros (G1 的 MuJoCo 模型), 装 requirements-mujoco.txt。
# 之后就能跑 sim2sim_video.sh / eval.sh / export.sh (训练仍需要 setup.sh + Isaac Lab)。
#   用法: python3 -m venv .venv && source .venv/bin/activate && ./scripts/setup_mujoco.sh
set -e
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO"
# unitree_ros 很大, 只稀疏检出 G1 的模型目录; 网络不稳时自动重试
if [ ! -f third_party/unitree_ros/robots/g1_description/g1_29dof_rev_1_0.xml ]; then
  mkdir -p third_party
  for i in 1 2 3 4 5; do
    rm -rf third_party/unitree_ros
    git clone --depth 1 --filter=blob:none --sparse https://github.com/unitreerobotics/unitree_ros.git third_party/unitree_ros \
      && git -C third_party/unitree_ros sparse-checkout set robots/g1_description && break
    echo "克隆失败, 重试 ($i/5)"; sleep 5
  done
  test -f third_party/unitree_ros/robots/g1_description/g1_29dof_rev_1_0.xml
fi
pip install -r requirements-mujoco.txt
mkdir -p tmp runs
echo "完成。之后每次新开终端先: source scripts/env.sh"
