#!/bin/bash
# 一键准备代码: 拉取上游 unitree_rl_lab (固定提交) 和 unitree_ros, 覆盖本仓库的改动。
# 前提: 已装好 Isaac Sim 5.1 + Isaac Lab 2.3 的 python 环境并已激活 (见 README 第 1 步)。
set -e
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO"

UPSTREAM_COMMIT=4960b84732b0c2ec593dccbfe963fda1bcd7b1e3
if [ ! -d unitree_rl_lab/.git ]; then
  # unitree_rl_lab/ 可能已存在 (download_checkpoints.sh 先建了 logs/), 所以先克隆到临时目录再合并
  rm -rf _upstream_tmp
  git clone https://github.com/unitreerobotics/unitree_rl_lab.git _upstream_tmp
  mkdir -p unitree_rl_lab && cp -rn _upstream_tmp/. unitree_rl_lab/ && rm -rf _upstream_tmp
fi
git -C unitree_rl_lab checkout -q $UPSTREAM_COMMIT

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

# 覆盖本项目的代码 (新任务 g1/depth、深度学生脚本、NaN 防护、URDF 资产路径)
cp -r overlay/. unitree_rl_lab/

pip install mujoco onnx onnxruntime pyyaml
mkdir -p tmp usd_cache runs
echo "完成。之后每次新开终端先: source scripts/env.sh"
