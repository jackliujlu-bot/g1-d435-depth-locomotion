# G1 29dof · D435 深度端到端行走（上下楼梯 / 家居场景 / 急停转向）

Unitree G1（29 自由度）用头部 Intel RealSense D435i 的**深度图直接**输出关节动作：不建图、不用里程计、不用雷达。
训练路线是 **老师（特权高度图，PPO）→ 学生（深度图，DAgger 蒸馏）→ 权重平均**，在 MuJoCo 里做跨引擎验收，再用 C++ 部署到机器人 PC2。

![sB 在 MuJoCo 里走真机尺寸楼梯 (20 cm / 28 cm / 3 级, 0.5 m/s)](docs/media/sB_stairs.gif)

本仓库包含复现所需的全部代码、每一步的命令、最终模型和训练过程记录（[docs/TRAINING_LOG.md](docs/TRAINING_LOG.md)）。

| 内容 | 位置 |
|---|---|
| Isaac Lab 任务、奖励、地形（对官方 unitree_rl_lab 的改动） | [overlay/](overlay/) |
| 一键脚本：环境、老师训练链、学生蒸馏、验收、导出 | [scripts/](scripts/) |
| 最终模型 | [checkpoints/](checkpoints/)；全部中间存档（老师 17 个阶段终点、学生 DAgger 存档、soup7 ONNX）在 [Release checkpoints-v1](https://github.com/jackliujlu-bot/g1-d435-depth-locomotion/releases/tag/checkpoints-v1)，用 `scripts/download_checkpoints.sh` 下载 |
| 最终验收的原始日志（3 组种子） | [docs/eval_logs/](docs/eval_logs/) |
| 训练过程原始数据：全部 47 个老师 run、学生蒸馏 / RL 微调 run 的 TensorBoard 曲线和参数，118 次验收结果，训练终端输出 | [Release 里的 training_logs.tar.gz](https://github.com/jackliujlu-bot/g1-d435-depth-locomotion/releases/tag/checkpoints-v1)（58 MB）；验收历史一览表见 [docs/EVAL_HISTORY.md](docs/EVAL_HISTORY.md) |
| 真机 C++ 控制器（ONNX Runtime + librealsense + unitree_sdk2） | [deploy/](deploy/)，说明见 [deploy/DEPLOYMENT.md](deploy/DEPLOYMENT.md) |
| 训练过程、每一轮改了什么、为什么、结果 | [docs/TRAINING_LOG.md](docs/TRAINING_LOG.md) |

## 最终结果（MuJoCo 验收，3 组随机种子）

验收共 22 项，对应 7 条需求：直走不偏、零指令静止站立、指令跟踪、家居场景、抗踏空/推/背 5 kg、楼梯上急停和突然转弯、各种尺寸楼梯。

| 模型 | 每组得分 | 全部试次失败率 |
|---|---|---|
| 老师 soupU2（看真值高度图） | 21 / 22 / 21 | 2.8%（504 次） |
| **学生 sB（只看深度图，部署用）** | 20 / 21 / 18 | **2.4%**（504 次） |

学生没过的项每次都不一样，基本是 6 次里摔 1 次的偶发失败（背 5 kg 上楼、上楼途中转弯）。另外"下楼段急停 2–3 s 后脚速 ≤0.05"这一项老师和学生都还没稳定通过：下楼刚起步时急停，机器人会多走一两步才站住。

## 傻瓜式复现

### 最快：不装 Isaac，只用 MuJoCo 跑现成权重（任意 Linux，CPU 也行）
```bash
git clone https://github.com/jackliujlu-bot/g1-d435-depth-locomotion.git
cd g1-d435-depth-locomotion
python3 -m venv .venv && source .venv/bin/activate
./scripts/setup_mujoco.sh                                   # 拉 unitree_ros (G1 的 MuJoCo 模型), pip 装 requirements-mujoco.txt
source scripts/env.sh
./scripts/sim2sim_video.sh checkpoints/student_sB.pt 0.5    # → runs/sim2sim_stairs.mp4
./scripts/export.sh checkpoints/student_sB.pt               # → runs/export_sB/policy.onnx
./scripts/eval.sh checkpoints/student_sB.pt 0 --quick       # 22 项验收 (默认 20 进程并行, 机器小就 JOBS=4)
```
`python3 -m venv` 报 ensurepip 不可用时：`apt install python3-venv`，或改用 `pip install --user virtualenv && virtualenv .venv`。只有 CPU 的机器先装 CPU 版 torch 省下载：`pip install torch --index-url https://download.pytorch.org/whl/cpu`。
快速验收每项只跑 3 次，摔 1 次就不过，所以 sB 在不同机器 / 种子上一般是 18–21/22（例：一台全新笔记本、CPU 版 torch 从 GitHub 克隆后跑出 19/22，耗时约 25 分钟）；比较模型要用完整验收 + 3 组种子。
没有 GPU / EGL 的机器：在命令前加 `MUJOCO_GL=osmesa`（需要 `apt install libosmesa6`）。

下面是完整流程（训练需要 Isaac Lab）。

### 0. 需要什么
- Linux + NVIDIA GPU。原实验：老师 2 张 48 GB 卡，每卡 4096 个环境；学生 1 张卡，2048 个环境。显存小就把环境数调小。
- [Isaac Sim 5.1 + Isaac Lab 2.3](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html)，rsl-rl 3.0.1（Isaac Lab 自带）。
- 只想跑 MuJoCo 验收或导出 ONNX 的话，不需要训练用的 GPU。

### 1. 准备代码（一次）
```bash
git clone https://github.com/jackliujlu-bot/g1-d435-depth-locomotion.git
cd g1-d435-depth-locomotion
source <你的 Isaac Lab python 环境>/bin/activate
./scripts/setup.sh          # 拉官方 unitree_rl_lab@4960b84 和 unitree_ros, 覆盖本仓库改动, 装 mujoco/onnx
source scripts/env.sh       # 以后每次新开终端都要先执行这句
```

### 2. 先看现成模型（几分钟）
```bash
./scripts/sim2sim_video.sh checkpoints/student_sB.pt 0.5    # MuJoCo 真机楼梯 (20cm/28cm/3级) 录视频 → runs/sim2sim_stairs.mp4
./scripts/eval.sh checkpoints/student_sB.pt 0 --quick       # 快速 22 项验收 (约 20 分钟, 20 进程并行)
./scripts/eval.sh checkpoints/student_sB.pt 0               # 完整验收 (约 1 小时); 换种子用 100 / 200
./scripts/eval.sh checkpoints/teacher_soupU2.pt 0 --teacher # 验收老师
```

### 3. 训练学生（单卡，约 4 小时）
直接用仓库里的老师 `checkpoints/teacher_soupU2.pt`：
```bash
GPU=0 ./scripts/train_student.sh
#  → unitree_rl_lab/logs/distill/*_dagger_u2/student_*.pt, 每 250 轮存一次
#  → 结束后自动把 2000/2250/2500 三个存档平均成 runs/student_sB.pt
./scripts/eval.sh runs/student_sB.pt 0
```
单个存档之间成绩波动很大（快速验收 15–21/22 来回跳），**一定要用几个相邻存档平均**，再用完整验收、3 组种子挑。

### 4. 从零训练老师（2 卡，约 2–3 天）
```bash
GPUS=0,1 ./scripts/train_teacher.sh          # 从 v2 一路训到 v8u, 最后平均成 runs/teacher_soupU2.pt
GPUS=0,1 ./scripts/train_teacher.sh v8       # 或者从中间某个阶段开始 (需要上一阶段的存档)
```
从任意阶段开始：先下载全部阶段终点存档，脚本会自动摆到续训目录里：
```bash
./scripts/download_checkpoints.sh            # 约 190 MB
GPUS=0,1 ./scripts/train_teacher.sh v8u      # 例: 只重跑最后的精修阶段 (约 2 小时)
```
各阶段存档：`teacher_<阶段>_model_<轮数>.pt`，v2 4000、v3 7999、v8 8500 … v8s 17250、v8u 18000/18250，和 `train_teacher.sh` 里每一行一一对应。
每个阶段开了哪些开关、为什么开，见 [docs/TRAINING_LOG.md](docs/TRAINING_LOG.md)。

> 训练开关都是**环境变量**（`G1_V8=1`、`G1_SS_P=0.6` 等），不在命令行参数里。脚本已经按原实验写好了，自己改的话注意别漏。

### 分析训练过程
```bash
./scripts/download_checkpoints.sh training_logs.tar.gz && tar xzf checkpoints/extra/training_logs.tar.gz -C runs/
tensorboard --logdir runs/training_logs        # teacher/ 老师各阶段, distill/ 学生蒸馏, rlft/ RL 微调
```
`teacher/` 里也有没进最终链的分支（v8j/k/m/o/p/q/t/w、v8x–v9e），对应 TRAINING_LOG 里"没进最终链的尝试"。

### 5. 导出和部署
```bash
./scripts/export.sh checkpoints/student_sB.pt     # → runs/export_sB/policy.onnx, 脚本会自检 ONNX 与 PyTorch 输出误差 (~1e-6)
```
用 torch 2.7（原实验版本）导出与 `deploy/policy_sB.onnx` 逐字节相同（SHA256 d38e7c52…b0b2）；其他 torch 版本导出的文件字节不同，但数值一致。

真机部署（编译、离线回放测试、只读预检、遥控器操作、安全注意事项）见 [deploy/DEPLOYMENT.md](deploy/DEPLOYMENT.md)。
**sB 还没有在真机上闭环跑过**，上机务必先挂吊架、从 0.5 m/s 开始。

## 关键设计（细节见 TRAINING_LOG）
- **老师**：本体感觉 ×5 帧 + 步态相位 + 187 点特权高度扫描，PPO。地形课程含上下楼梯（3–25 cm）、窄楼梯（宽 0.6–2 m、1–5 级、平台 0.3–1.5 m）、方块、碎石、斜坡、软垫、家居障碍（门槛/地垫/线缆/单级台阶/小坡）。
- **学生**：深度图 36×64（水平 FOV 87°，25 Hz，带真机噪声模型和手臂自遮挡）+ 本体感觉 → CNN + GRU(256) → 29 维动作；另有一个辅助头重建脚下和前方的高度图，部署时用它按地形起伏自动限速（平地 1.5 m/s，台阶 0.6 m/s）。
- **部署端指令处理（训练、验收、真机三处一致）**：摇杆线速度斜率 2.0 m/s²，松杆减速到 |v|<0.1 直接归零；不给转向时开航向保持，用 PI 控制（Kp 2.0、Ki 1.0）。积分项是必须的：学生本身有转向偏置，只用 P 控制时 1 m/s 直走 14 s 会横向偏 0.48 m，加积分后 0.04 m。
- **权重平均（soup）**：老师和学生的最终版都是相邻几个存档的权重平均，比任何单个存档都稳。

## 致谢
基于 [unitreerobotics/unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab)、[Isaac Lab](https://github.com/isaac-sim/IsaacLab)、[rsl_rl](https://github.com/leggedrobotics/rsl_rl)、[MuJoCo](https://github.com/google-deepmind/mujoco)。机器人模型来自 [unitree_ros](https://github.com/unitreerobotics/unitree_ros)。
