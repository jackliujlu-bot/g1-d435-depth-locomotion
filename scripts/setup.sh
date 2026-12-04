#!/bin/bash
# 一键准备代码: 拉取上游 unitree_rl_lab (固定提交) 和 unitree_ros, 覆盖本仓库的改动。
# 前提: 已装好 Isaac Sim 5.1 + Isaac Lab 2.3 的 python 环境并已激活 (见 README 第 1 步)。
set -e
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO"

UPSTREAM_COMMIT=4960b84732b0c2ec593dccbfe963fda1bcd7b1e3
if [ ! -d unitree_rl_lab ]; then
  git clone https://github.com/unitreerobotics/unitree_rl_lab.git
fi
git -C unitree_rl_lab checkout -q $UPSTREAM_COMMIT

if [ ! -d third_party/unitree_ros ]; then
  mkdir -p third_party
  git clone --depth 1 https://github.com/unitreerobotics/unitree_ros.git third_party/unitree_ros
fi

# 覆盖本项目的代码 (新任务 g1/depth、深度学生脚本、NaN 防护、URDF 资产路径)
cp -r overlay/. unitree_rl_lab/

pip install mujoco onnx onnxruntime pyyaml
mkdir -p tmp usd_cache runs
echo "完成。之后每次新开终端先: source scripts/env.sh"
