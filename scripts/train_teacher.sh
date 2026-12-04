#!/bin/bash
# 老师 (特权高度扫描) 训练链, 与原始实验完全相同的阶段顺序、续训存档和开关。
#   用法: GPUS=0,1 ./scripts/train_teacher.sh [起始阶段名]     例: ./scripts/train_teacher.sh v8u
#   只想要最终老师可直接用 checkpoints/teacher_soupU2.pt, 跳过本脚本。
#   想从 v3 之后开始: 把 checkpoints/teacher_v3_model_7999.pt 放成
#     $TEACHER_LOGS/2000-01-01_00-00-00_teacher_v3/model_7999.pt, 再 ./scripts/train_teacher.sh v8
# 每个阶段: 从上一阶段的某个存档续训到目标轮数 (最后一个存档就是下一阶段的起点)。
# 2 卡分布式, 每卡 4096 环境; 原实验在 4090 x2 上每 500 轮约 1 小时。
set -e
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$LAB"
GPUS=${GPUS:-0,1}
NPROC=$(echo $GPUS | tr ',' '\n' | wc -l)
START_AT=${1:-v2}

# 分布式训练时 rank1 也会建一个空的同名目录 → 删掉, 免得续训时按名字匹配到空目录
clean_empty() { for d in $TEACHER_LOGS/*_teacher_$1; do ls $d/model_*.pt >/dev/null 2>&1 || rm -rf "$d"; done; }

# stage <名字> <从哪个阶段续训|-> <起始存档轮数> <目标轮数> [开关...]
started=0
stage() {
  local name=$1 from=$2 start=$3 target=$4; shift 4
  [ "$name" = "$START_AT" ] && started=1
  [ $started = 1 ] || { echo "跳过 $name"; return; }
  local iters=$((target - start + 1))
  local resume=""
  [ "$from" != "-" ] && resume="--resume --load_run .*_teacher_${from}\$ --checkpoint model_${start}.pt"
  echo "=== 老师阶段 $name: 从 ${from}/model_${start} 训到 model_${target} ($iters 轮), 开关: $*"
  env "$@" CUDA_VISIBLE_DEVICES=$GPUS python -m torch.distributed.run --nproc_per_node=$NPROC --master_port=29618 \
    scripts/rsl_rl/train.py --headless --distributed --task Unitree-G1-29dof-Depth-Teacher --num_envs 4096 \
    --max_iterations $iters --run_name teacher_$name $resume
  clean_empty $name
  ls $TEACHER_LOGS/*_teacher_$name/model_${target}.pt
}

B="G1_V8C=1 G1_V8F=1 G1_V8G=1 G1_V8H=1"   # 逐步累加的开关, 见 docs/TRAINING_LOG.md
stage v2   -    0     4000                                   # 从零: 平地+楼梯课程, 世界系速度跟踪
stage v3   v2   4000  7999                                   # 机体系速度跟踪 + 朝向对准 (修"侧着/倒着走")
stage v8   v3   7999  8500  G1_V8=1                          # v8 场景: 静止站立/指令突变/家居/多尺寸楼梯/推/背负/深度伪影
stage v8b  v8   8500  9000  G1_V8=1
stage v8c  v8b  9000  9500  G1_V8=1 G1_V8C=1                 # 紧的横向速度跟踪 (修直走横漂)
stage v8d  v8c  9500  10000 G1_V8=1 G1_V8C=1
stage v8e  v8d  10000 10500 G1_V8=1 G1_V8C=1
stage v8f  v8e  10500 11000 G1_V8=1 G1_V8C=1 G1_V8F=1        # 原地转向进度奖励
stage v8g  v8f  11000 11500 G1_V8=1 G1_V8C=1 G1_V8F=1 G1_V8G=1   # 加大转向奖励 + 慢速前进进度奖励
stage v8h  v8g  11500 12500 G1_V8=1 $B                       # 转向时的步态奖励
stage v8i  v8h  12500 13000 G1_V8=1 $B G1_V8I=1 G1_INIT_LEVEL=6  # 线速度 L1 跟踪; 续训时地形从 6 级起步
stage v8l  v8i  13000 13500 G1_V8=1 $B G1_V8I=1 G1_V8J=1 G1_V8K=1 G1_SS_P=0.4 G1_SS_GRACE=1.0 G1_INIT_LEVEL=6  # 楼梯急停/指令模式
stage v8n  v8l  13500 15000 G1_V8=1 $B G1_V8I=1 G1_V8J=1 G1_V8K=1 G1_SS_P=0.4 G1_SS_GRACE=0 G1_STAND_GRACE=0.8 G1_INIT_LEVEL=6  # 急停缓冲
stage v8r  v8n  15000 16750 G1_V8=1 $B G1_V8I=1 G1_V8J=1 G1_V8K=1 G1_V8Q=1 G1_EDGE_W=0 G1_SS_P=0.6 G1_SS_MULTI=1 G1_SS_EDGE=1 \
  G1_SS_EDGE_P=0.15 G1_SS_GRACE=0 G1_STAND_GRACE=1.0 G1_SS_DESC=1 G1_INIT_LEVEL=6   # 台阶边沿/多次急停/下楼急停
stage v8s  v8r  16750 17250 G1_V8=1 $B G1_V8I=1 G1_V8J=1 G1_V8K=1 G1_V8Q=1 G1_EDGE_W=0 G1_SS_P=0.6 G1_SS_MULTI=1 G1_SS_EDGE=1 \
  G1_SS_EDGE_P=0.15 G1_SS_GRACE=0 G1_STAND_GRACE=1.0 G1_SS_DESC=1 G1_SS_DESC_P=0.4 G1_INIT_LEVEL=6

# v8u_init: v8s/model_17250 的动作噪声 std ×0.75 (降低探索, 精修阶段)
if [ "$START_AT" = "v8u" ] || [ $started = 1 ]; then
  started=1
  D=$TEACHER_LOGS/2000-01-01_00-00-00_teacher_v8u_init; mkdir -p $D
  python "$REPO/scripts/make_v8u_init.py" $TEACHER_LOGS/*_teacher_v8s/model_17250.pt $D/model_17250.pt
fi
stage v8u  v8u_init 17250 18250 $V8U_FLAGS                   # L1 加重, 熵 0.001, KL 0.005

# 最终老师 = v8u 18000 + 18250 权重平均
python "$REPO/scripts/avg_teacher.py" "$REPO/runs/teacher_soupU2.pt" \
  $TEACHER_LOGS/*_teacher_v8u/model_18000.pt $TEACHER_LOGS/*_teacher_v8u/model_18250.pt
