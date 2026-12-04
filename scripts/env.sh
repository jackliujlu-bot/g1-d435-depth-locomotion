# 每次新开终端: source scripts/env.sh   (先激活你的 Isaac Lab python 环境)
export REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export LAB=$REPO/unitree_rl_lab
export UNITREE_ROS_DIR=$REPO/third_party/unitree_ros
export DEPTH_SCRIPTS=$REPO/overlay/scripts/depth   # MuJoCo 验收/视频/导出 (不需要 Isaac)
export PYTHONPATH=$LAB/source/unitree_rl_lab:$PYTHONPATH
export OMNI_KIT_ACCEPT_EULA=YES
# URDF→USD 缓存和临时文件放在仓库目录 (根分区小的机器上很有用)
export TMPDIR=$REPO/tmp
export G1_USD_DIR=$REPO/usd_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TEACHER_LOGS=$LAB/logs/rsl_rl/g1_depth_teacher

# 最终老师 (soupU2 的 v8u 阶段) 和学生蒸馏用的全部训练开关
V8U_FLAGS="G1_V8=1 G1_V8C=1 G1_V8F=1 G1_V8G=1 G1_V8H=1 G1_V8I=1 G1_V8J=1 G1_V8K=1 G1_V8Q=1 G1_EDGE_W=0 \
G1_SS_P=0.6 G1_SS_MULTI=1 G1_SS_EDGE=1 G1_SS_EDGE_P=0.15 G1_SS_GRACE=0 G1_STAND_GRACE=1.0 G1_SS_DESC=1 \
G1_SS_DESC_P=0.4 G1_L1_W=-2.0 G1_ENT=0.001 G1_KL=0.005 G1_INIT_LEVEL=6"
