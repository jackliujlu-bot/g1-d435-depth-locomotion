# sB 深度端到端行走 · 真机部署说明

PC2 目录：把本目录拷到机器人 PC2 的 `~/g1_sB_depth`，然后编译：
```bash
cd ~/g1_sB_depth && mkdir -p build && cd build
cmake .. -DUNITREE_SDK2_ROOT=<unitree_sdk2 目录> -DONNXRUNTIME_ROOT=<aarch64 onnxruntime 目录> && make -j4
./replay_test ../policy_sB.onnx ../tests/data/ref_sB_stairs.f32   # 离线回放, 误差应 < 1e-4
```

## 这是什么
- 策略：sB（DAgger 学生第 2000/2250/2500 轮权重平均，老师 soupU2）。输入是头部 D435i 深度图（重采样到 36×64）加本体感觉，不用雷达，也不用高度图。
- 网络：CNN + GRU，带隐状态。ONNX 的 SHA256 是 `d38e7c52…b0b2`。
- 摇杆：线速度斜率 2.0 m/s²，松杆减速到 |v|<0.1 直接归零；航向保持为 PI（Kp 2.0，Ki 1.0），与 MuJoCo 验收设置相同。
- 运行频率：策略 50 Hz，电机指令 500 Hz，深度 25 Hz。
- 地形限速：网络会同时重建脚下的高度图，按地形起伏自动限制前进速度。平地最高 1.5 m/s，台阶处降到 0.6 m/s。
- 程序框架沿用本机上一版已验证的 D435i 部署：debug/rawcmd 接管、阻尼起步、A/R1/R2 按键、退出后恢复 ai 服务。

## 待在 PC2 上重做的验证（sB，2026-12-03）
- 编译后运行 `build/replay_test policy_sB.onnx tests/data/ref_sB_stairs.f32`（420 步 MuJoCo 真机楼梯数据），动作误差应 < 1e-4。
- `--audit` 模式检查相机重采样（目标 36×64）。

## soup7 版本当时的验证记录（2026-11-23，仅供参考）
| 项目 | 结果 |
|---|---|
| 离线回放：MuJoCo 420 步传感器数据经 C++ 观测拼接、ONNX、GRU | 动作最大误差 5.7e-6，**通过** |
| 深度重采样几何（合成图） | **通过** |
| 真机只读预检（相机、IMU、遥控器、实时推理，不发电机指令） | 深度有效像素 98.9%，推理 0.9 ms，**通过** |
| 真机闭环 | **未做**，需要你在现场操作 |

## 上机步骤
1. **机器人挂上吊架**，脚刚好离地或轻触地面。准备好遥控器，旁边要有人。
2. 确认没有其它控制器在跑。`launch.py` 会自动拒绝同时启动。
3. 先做只读预检：
   ```bash
   cd ~/g1_sB_depth && python3 launch.py --audit
   ```
   看最后一行是否是 `AUDIT_DONE`，并检查 `depth_valid_min` 在 0.8 以上、`policy_latency_ms_max` 小于 5。
4. 启动。首次建议 `--vx_max 0.5`：
   ```bash
   cd ~/g1_sB_depth && python3 launch.py --vx_max 0.5
   ```
   启动后机器人处于**阻尼**状态，不会自己动。
5. 遥控器操作：
   - **A**：2 秒平滑到训练默认姿态，再用 2 秒接入策略（零速度，原地踏步）。接入后躯干倾角保持在 10° 以内 1 秒，就会 `stand_ready=true`（策略站立时一直在原地踏步，所以不看关节速度）。
   - **R1**（需 stand_ready）：进入摇杆控制。
     - 左摇杆前后：前进 0 到 vx_max，后退最大 0.5 m/s；
     - 左摇杆左右：横移 ±0.3 m/s；
     - 右摇杆左右：转向 ±wz_max。
   - **R2，或 L1+R1+Select**：立即阻尼。任何时候有异常都先按这个。
   - 躯干倾斜超过 45° 时，程序会自动进入阻尼。
6. 停止程序：
   ```bash
   kill -TERM $(python3 -c "import json;print(json.load(open('launch.json'))['pid'])")
   ```
   程序会先发 0.5 秒阻尼，再退出并恢复 ai 服务。

## 建议的测试顺序
1. 吊架上按 A，看原地踏步是否平稳，持续 30 秒以上。
2. 吊架放低，脚着地，平地低速走（vx_max 0.5）。
3. 平地走稳以后，上垫子。
4. 然后上台阶（1m 宽、3 级 20cm）。先 0.5 m/s，正对台阶，从 1–2 m 外起步。
5. 都稳了，再提高 `--vx_max`：0.8 → 1.0 → 1.5。

## 日志（每次运行的 live_*/ 目录）
- `control.csv`：50 Hz 的指令、限速、倾角、推理耗时、深度帧龄。
- `policy_records.f32`：每个策略步记录 12 个标量，以及 q、dq、四元数、陀螺、指令、动作、目标、力矩。
- `depth_records.f32`：5 Hz 的 54×96 深度图（米），每帧前面带一个时间戳。
- `status.json`、`failure.json`：运行状态和出错原因。

## 已知风险
- 仿真里的弱项：比真机更难的 1m 宽、25cm 台阶约 77%；20cm 软地面约 85%。你的真机台阶是 20cm。
- 相机外参用的是训练时的标称值。和本机上一版标定值相差约 1cm、0.4°，在训练的随机化范围内。
- 相机掉线（深度帧超过 150 ms 没更新，或者有效像素少于 15%）时：沿用上一帧好图，摇杆指令自动归零、原地踏步，后台自动重连相机；10 s 内没恢复则进入阻尼（程序不退出，相机好了再按 A）。事件记录在 `camera_events.csv`。
- PC2 每次开机后，启动控制器前先执行（关闭相机 USB 省电，需要 sudo），然后运行 `build/camera_reset` 让相机重新接入生效：
  ```bash
  echo "8086:0b3a:k" | sudo tee /sys/module/usbcore/parameters/quirks
  ```
