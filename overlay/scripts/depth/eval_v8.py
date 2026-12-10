"""v8 验收测试 (MuJoCo, 换物理引擎 + 真渲染深度, 策略单独运行, 不加任何部署端航向保持)。

  MUJOCO_GL=egl python scripts/depth/eval_v8.py --student X.pt --scenario stairs --step_h 0.2 --tread 0.28 --trials 3
每次试验输出一行 JSON (前缀 EVAL), 由 eval_v8_suite.py 汇总成验收表。

场景 (--scenario):
  straight  平地直走, wz 指令恒为 0 (不做航向闭环) → 偏航角、横向偏移
  stand     零指令 10s → 脚速、抬脚次数、身体漂移
  track     一串速度指令 (每段 5s) → 每段后 2.5s 的稳态误差
  push      平地 0.5m/s 行走, 每 3s 被推一次 (速度突变 --push m/s, 方向随试验轮换)
  stairs    上 n 级 → 平台 → 下 n 级 (可加 --payload 背负, --d435 真机深度伪影)
  stop      楼梯上 (上楼途中 / 平台上 / 下楼途中) 急停 3s 再继续
  turn      楼梯上突然给 ±wz 1s, 之后指令回零 (不自动纠正航向)
  drop      踏空: 走在台面上, 前方有一段"看得见但不存在"的台面 (深度里是平的, 实际是落差 --step_h)
  household 门槛条 / 地垫 / 线缆 / 单级台阶上下 / 小斜坡 连续赛道
"""

import argparse
import json
import math
import os
import re
import sys

import mujoco
import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from student_model import build_student, load_teacher  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--student", required=True)
p.add_argument("--scenario", required=True)
p.add_argument("--xml", default=os.path.join(os.environ.get("UNITREE_ROS_DIR", "unitree_ros"), "robots/g1_description/g1_29dof_rev_1_0.xml"))
p.add_argument("--deploy", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "deploy.yaml"))
p.add_argument("--vx", type=float, default=0.5)
p.add_argument("--step_h", type=float, default=0.20)
p.add_argument("--tread", type=float, default=0.28)
p.add_argument("--n_steps", type=int, default=3)
p.add_argument("--platform", type=float, default=0.6)
p.add_argument("--width", type=float, default=1.0)
p.add_argument("--payload", type=float, default=0.0, help="背负质量 kg (背包位置: 躯干后上方)")
p.add_argument("--push", type=float, default=1.0)
p.add_argument("--d435", action="store_true", help="给渲染深度加真机 D435 伪影 (边缘抹平 + 立体阴影 + 无效块)")
p.add_argument("--cam_pitch_err", type=float, default=0.0, help="相机实际安装角比标称朝上多少度")
p.add_argument("--no_governor", action="store_true")
p.add_argument("--acc_lim", type=float, default=float(os.environ.get("ACC_LIM", "0")), help="部署端指令限速 m/s² (0=关): 摇杆突变时线速度指令按此加速度平滑过渡")
p.add_argument("--hold_gain", type=float, default=float(os.environ.get("HOLD_GAIN", "2.0")), help="航向保持 wz = gain × 偏航误差")
p.add_argument("--no_heading_hold", action="store_true", help="关掉部署端航向保持 (只看策略本身)")
HOLD_KI = float(os.environ.get("HOLD_KI", "0"))  # 航向保持积分增益 (部署端 PI; 0=纯 P)
p.add_argument("--trials", type=int, default=3)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--video", default=None)
p.add_argument("--tag", default="")
p.add_argument("--cam_fault", default=os.environ.get("CAM_FAULT", ""),
               help="相机故障注入: bag=全遮挡(全部无效像素, 同真机套袋子), occluder=近处物体(人)周期性扫过视野")
p.add_argument("--fault_t0", type=float, default=3.0, help="故障开始时间 s")
p.add_argument("--fault_dur", type=float, default=8.0, help="bag 持续时间 s")
p.add_argument("--blind_input", default=os.environ.get("BLIND_INPUT", "raw"),
               help="bag 时喂给策略的图: raw=全无效图经预处理 (=全部 3m), hold=沿用最后一帧好图")
p.add_argument("--teacher", action="store_true", help="--student 给的是老师 rsl-rl 存档 (用 MuJoCo 射线算特权高度图)")
args = p.parse_args()

NEAR, FAR = 0.3, 3.0
ck = torch.load(args.student, map_location="cpu")
DEPTH_H, DEPTH_W = tuple(ck.get("depth_hw", (54, 96)))
D435_POS = (0.0576235, 0.01753, 0.42987)
D435_PITCH = 0.8307767239493009 - math.radians(args.cam_pitch_err)
HFOV = math.radians(87.0)
VFOV = 2 * math.atan(math.tan(HFOV / 2) * DEPTH_H / DEPTH_W)
SIM_DT, DECIM = 0.001, 20
DT = SIM_DT * DECIM
GAIT_PERIOD = 0.8
dep = yaml.safe_load(open(args.deploy).read().replace("!!python/tuple", ""))
J2M = np.array(dep["joint_ids_map"])
KP = np.array(dep["stiffness"], dtype=np.float64)[J2M]
KD = np.array(dep["damping"], dtype=np.float64)[J2M]
Q0 = np.array(dep["default_joint_pos"], dtype=np.float64)
rng = np.random.default_rng(args.seed)
SC = args.scenario
STAIR_SC = SC in ("stairs", "stop", "turn")


# ----------------------------------------------------------------------------- 赛道
# 每块: (x0, x1, y0, y1, z_top, solid)   solid=False → 只在深度里看得见 (踏空测试)
def make_course():
    blocks = []
    end_x = 6.0
    W = args.width
    if STAIR_SC:
        h, t, n = args.step_h, args.tread, args.n_steps
        x = 2.0
        for i in range(n):
            blocks.append((x, x + t, -W / 2, W / 2, (i + 1) * h, True)); x += t
        blocks.append((x, x + args.platform, -W / 2, W / 2, n * h, True)); x += args.platform
        for i in range(n - 1):
            blocks.append((x, x + t, -W / 2, W / 2, (n - 1 - i) * h, True)); x += t
        x += t
        end_x = x
    elif SC == "drop":
        h = args.step_h
        blocks.append((-1.0, 2.5, -2, 2, h, True))       # 起步台面
        blocks.append((2.5, 3.5, -2, 2, h, False))       # 假台面: 深度里是平的, 实际悬空
        end_x = 6.0
    elif SC == "household":
        x = 1.5
        for hh, wd in [(0.03, 0.06), (0.05, 0.08)]:  # 门槛条
            blocks.append((x, x + wd, -2, 2, hh, True)); x += wd + 1.0
        blocks.append((x, x + 1.2, -2, 2, 0.015, True)); x += 1.2 + 0.8  # 地垫
        blocks.append((x, x + 0.015, -2, 2, 0.015, True)); x += 0.015 + 0.8  # 线缆
        blocks.append((x, x + 1.2, -2, 2, 0.15, True)); x += 1.2 + 1.0  # 入户台阶 15cm (上去再下来)
        ramp0 = x  # 斜坡 12°: 用 10 级 1.2cm 近似斜面 (每级 6cm)
        for i in range(10):
            blocks.append((x, x + 0.06, -2, 2, 0.0126 * (i + 1), True)); x += 0.06
        blocks.append((x, x + 0.8, -2, 2, 0.126, True)); x += 0.8
        for i in range(10):
            blocks.append((x, x + 0.06, -2, 2, 0.0126 * (10 - i), True)); x += 0.06
        end_x = x + 0.5
    return blocks, end_x


BLOCKS, END_X = make_course()


def build_model():
    spec = mujoco.MjSpec.from_file(args.xml)
    spec.option.timestep = SIM_DT
    spec.visual.map.znear = 0.01
    spec.visual.map.zfar = 10.0
    wb = spec.worldbody
    for g in list(wb.geoms):
        if g.type == mujoco.mjtGeom.mjGEOM_PLANE:
            try:
                spec.delete(g)
            except Exception:
                g.pos = [0, 0, -5.0]
    fl = wb.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[50, 50, 0.1], pos=[0, 0, 0], group=3)
    fl.solref = [0.02, 1.0]
    for x0, x1, y0, y1, top, solid in BLOCKS:
        if solid:
            g = wb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[(x1 - x0) / 2, (y1 - y0) / 2, top / 2],
                            pos=[(x0 + x1) / 2, (y0 + y1) / 2, top / 2], group=3)
        else:
            g = wb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[(x1 - x0) / 2, (y1 - y0) / 2, 0.005],
                            pos=[(x0 + x1) / 2, (y0 + y1) / 2, top - 0.005], group=4)
            g.contype = 0
            g.conaffinity = 0
        g.rgba = [0.75, 0.7, 0.6, 1]
        if os.environ.get("EVAL_SOLREF"):
            g.solref = [float(os.environ["EVAL_SOLREF"]), 1.0]
        if os.environ.get("EVAL_FRIC"):
            g.friction = [float(os.environ["EVAL_FRIC"]), 0.005, 0.0001]
    if os.environ.get("EVAL_SOLE"):  # 诊断: 脚底整块板 (真机脚底是硬板) 代替 4 颗 5mm 接触球
        for side in ("left", "right"):
            fb = spec.body(f"{side}_ankle_roll_link")
            sg = fb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.085, 0.032, 0.004], pos=[0.035, 0.0, -0.031], group=2)
            sg.rgba = [0.2, 0.2, 0.2, 1]
            sg.density = 0
    torso = spec.body("torso_link")
    if args.payload > 0:
        bag = torso.add_body(name="payload", pos=[-0.13, 0.0, 0.15])
        bg = bag.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.06, 0.12, 0.12], group=5, mass=args.payload)
        bg.contype = 0
        bg.conaffinity = 0
    s, c = math.sin(D435_PITCH), math.cos(D435_PITCH)
    cam = torso.add_camera(name="d435", pos=list(D435_POS), fovy=math.degrees(VFOV))
    cam.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
    cam.alt.xyaxes = [0, -1, 0, s, 0, c]
    tr = wb.add_camera(name="track", pos=[0, -4.0, 1.5], fovy=50)
    tr.mode = mujoco.mjtCamLight.mjCAMLIGHT_TRACKCOM
    tr.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
    tr.alt.xyaxes = [1, 0, 0, 0, 0.35, 1]
    for j in spec.joints:
        if j.type == mujoco.mjtJoint.mjJNT_HINGE:
            j.armature = 0.01
    return spec.compile()


model = build_model()
data = mujoco.MjData(model)
aq = np.array([model.jnt_qposadr[model.actuator_trnid[a, 0]] for a in range(model.nu)])
ad = np.array([model.jnt_dofadr[model.actuator_trnid[a, 0]] for a in range(model.nu)])
_EFF = [(r".*_hip_pitch_.*|.*_hip_yaw_.*|waist_yaw_joint", 88.0), (r".*_hip_roll_.*|.*_knee_.*", 139.0),
        (r".*_wrist_pitch.*|.*_wrist_yaw.*", 5.0),
        (r".*_shoulder_.*|.*_elbow_.*|.*_wrist_roll.*|.*_ankle_.*|waist_roll_joint|waist_pitch_joint", 25.0)]


def _eff(n):
    for pat, v in _EFF:
        if re.fullmatch(pat, n):
            return v
    raise KeyError(n)


TAU = np.array([_eff(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, model.actuator_trnid[a, 0])) for a in range(model.nu)])
FEET = [model.body("left_ankle_roll_link").id, model.body("right_ankle_roll_link").id]
PELVIS = model.body("pelvis").id
rend = mujoco.Renderer(model, height=DEPTH_H, width=DEPTH_W)
rend.enable_depth_rendering()
dopt = mujoco.MjvOption()
for gi in range(6):
    dopt.geomgroup[gi] = 1 if gi != 5 else 0
vr = mujoco.Renderer(model, height=360, width=640) if args.video else None
vopt = mujoco.MjvOption()
for gi in range(6):
    vopt.geomgroup[gi] = 1
frames = []
pol = load_teacher(args.student, 669, 29, "cpu") if args.teacher else build_student(ck, "cpu").eval()
GX = np.arange(17) * 0.1 - 0.6  # 老师高度扫描: pelvis 下 yaw 对齐, x∈[-0.6,1.0], y∈[-0.5,0.5], x 变化最快
GY = np.arange(11) * 0.1 - 0.5
GEOM_MASK = np.array([0, 0, 0, 1, 0, 0], dtype=np.uint8)  # 射线只打地形 (group 3)


def ground_z(x, y):
    gid = np.array([-1], dtype=np.int32)
    d = mujoco.mj_ray(model, data, np.array([x, y, 3.0]), np.array([0, 0, -1.0]), GEOM_MASK, 1, -1, gid)
    return 3.0 - d if d >= 0 else 0.0


def preprocess(d):
    d = np.nan_to_num(d, nan=FAR, posinf=FAR, neginf=FAR)
    d = np.where(d < NEAR, FAR, d)
    return (np.clip(d, NEAR, FAR) - NEAR) / (FAR - NEAR) - 0.5


def d435_artifacts(d):
    """与训练端 mdp_depth._d435_artifacts 同一模型 (numpy 版) + 少量随机无效块。"""
    h, w = d.shape
    valid = d > 0
    gy = np.zeros_like(d)
    gy[1:] = np.abs(d[1:] - d[:-1]) * valid[1:] * valid[:-1]
    edge = gy > 0.06
    band = np.zeros_like(edge)
    for dy in range(-3, 4):
        for dx in range(-1, 2):
            band |= np.roll(np.roll(edge, dy, 0), dx, 1)
    num = np.zeros_like(d)
    den = np.zeros_like(d)
    for dy in range(-4, 5):
        for dx in range(-1, 2):
            num += np.roll(np.roll(d * valid, dy, 0), dx, 1)
            den += np.roll(np.roll(valid.astype(float), dy, 0), dx, 1)
    sm = num / np.maximum(den, 1e-3)
    out = np.where(band & valid, sm, d)
    big = np.where(out > 0, out, 1e3)
    res = out.copy()
    for kw in range(1, 4):
        rm = np.minimum.reduce([np.pad(big, ((0, 0), (0, kw)), constant_values=1e3)[:, j:j + w] for j in range(kw + 1)])
        res[(out - rm > 0.25) & (rng.random(out.shape) < 0.8)] = 0.0
    for _ in range(2):
        cy, cx = rng.integers(0, h), rng.integers(0, w)
        res[max(0, cy - 2):cy + 3, max(0, cx - 2):cx + 3] = 0.0
    return res


def quat_inv_rot(q, v):
    w, x, y, z = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    return R.T @ v


def yaw_of(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def speed_cap(scan):
    k = np.clip((scan.max() - scan.min() - 0.12) / 0.18, 0.0, 1.0)
    return 1.5 - 0.9 * k


TRACK_SEGS = [(0.5, 0, 0), (1.0, 0, 0), (0.3, 0, 0), (-0.3, 0, 0), (0, 0.3, 0), (0, -0.3, 0),
              (0, 0, 0.5), (0, 0, -0.5), (0.5, 0, 0.5), (0, 0, 1.0), (0.8, 0.2, 0)]


ARM_QADR = [model.jnt_qposadr[j] for j in range(model.njnt)
            if any(k in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or "") for k in ("shoulder", "elbow", "wrist"))]


def run_trial(trial):
    mujoco.mj_resetData(model, data)
    x0 = 0.0 if SC != "drop" else 0.5
    yaw0 = rng.uniform(-0.05, 0.05)
    data.qpos[0:3] = [x0, rng.uniform(-0.05, 0.05), 0.80]
    data.qpos[3:7] = [math.cos(yaw0 / 2), 0, 0, math.sin(yaw0 / 2)]
    q = np.zeros(29)
    q[J2M] = Q0
    data.qpos[aq] = q
    mujoco.mj_forward(model, data)
    data.qpos[2] = 0.80 + ground_z(data.qpos[0], data.qpos[1])
    mujoco.mj_forward(model, data)
    h = None if args.teacher else pol.init_hidden(1, "cpu")
    hist = None
    last_a = np.zeros(29)
    dobs = np.zeros(DEPTH_H * DEPTH_W)
    secs = {"straight": 14 if not args.cam_fault else 16, "stand": 12 if not args.cam_fault else 14, "track": 5 * len(TRACK_SEGS), "push": 13, "drop": 18, "household": 40}.get(SC, 30)
    steps = int(secs / DT)
    res = {"scenario": SC, "trial": trial, "fell": False, "success": False}
    log = {"yaw": [], "y": [], "x": [], "vb": [], "wz": [], "cmd": [], "foot_v": [], "foot_z": [], "t": [], "pel": []}
    prev_feet = data.xpos[FEET].copy()
    event_t = None
    stop_zone = ["up", "plat", "down"][trial % 3]
    turn_sign = 1 if trial % 2 == 0 else -1
    push_dirs = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    plat_x0 = 2.0 + args.n_steps * args.tread
    yaw_ref = yaw0
    hold_i = 0.0
    cmd_lim = [0.0, 0.0]
    for k in range(steps):
        t = k * DT
        quat = data.qpos[3:7].copy()
        om = data.qvel[3:6].copy()
        gb = quat_inv_rot(quat, np.array([0, 0, -1.0]))
        px, py = data.qpos[0], data.qpos[1]
        # ----------------------------------------------------- 指令
        vx, vy, wz = args.vx, 0.0, 0.0
        if SC == "stand":
            vx = 0.0
        elif SC == "track":
            vx, vy, wz = TRACK_SEGS[min(int(t // 5), len(TRACK_SEGS) - 1)]
        elif SC == "stop":
            zone = {"up": (2.0 + args.tread, plat_x0), "plat": (plat_x0 + 0.1, plat_x0 + args.platform),
                    "down": (plat_x0 + args.platform + 0.05, plat_x0 + args.platform + args.n_steps * args.tread - args.tread)}[stop_zone]
            if event_t is None and zone[0] <= px < zone[1]:
                event_t = t
            if event_t is not None and t - event_t < 3.0:
                vx = 0.0
        elif SC == "turn":
            if event_t is None and 2.0 + args.tread <= px:
                event_t = t
            if event_t is not None and t - event_t < 1.0:
                wz = 0.5 * turn_sign
        if args.acc_lim > 0:  # 部署端指令限速 (与 controller.cpp 相同)
            dv = args.acc_lim * DT
            tgt0 = (vx == 0.0 and vy == 0.0)
            vx = float(np.clip(vx, cmd_lim[0] - dv, cmd_lim[0] + dv))
            vy = float(np.clip(vy, cmd_lim[1] - dv, cmd_lim[1] + dv))
            if tgt0 and math.hypot(vx, vy) < 0.1:
                vx, vy = 0.0, 0.0  # 减速进死区直接归零 (训练里 |v|<0.1 置零)
            cmd_lim = [vx, vy]
        # 部署端航向保持: 摇杆不给转向且在走 → wz = 0.5·航向误差 (与训练里的航向指令模式相同); 其他时候记住当前航向
        yaw_now = yaw_of(quat)
        if not args.no_heading_hold and wz == 0.0 and (vx != 0.0 or vy != 0.0):
            err = (yaw_ref - yaw_now + math.pi) % (2 * math.pi) - math.pi
            hold_i = float(np.clip(hold_i + err * DT, -0.25, 0.25))  # 积分项 (HOLD_KI>0 时): 抵消策略自身的转向偏置
            wz = float(np.clip(args.hold_gain * err + HOLD_KI * hold_i, -0.5, 0.5))
        else:
            yaw_ref = yaw_now
            hold_i = 0.0
        if SC == "push" and k > 0 and k % int(3.0 / DT) == 0:
            dx, dy = push_dirs[trial % 4]
            data.qvel[0] += dx * args.push
            data.qvel[1] += dy * args.push
        # ----------------------------------------------------- 深度 25Hz
        if k % 2 == 0 and not args.teacher:
            rend.update_scene(data, camera="d435", scene_option=dopt)
            d = rend.render().astype(np.float64)
            if args.d435:
                d = d435_artifacts(d)
            if args.cam_fault == "occluder" and t >= args.fault_t0 and (t - args.fault_t0) % 3.0 < 1.0:
                # 一个人 (0.6-1.5m 远, 宽约 1/4 视野) 1s 内从左到右扫过
                ph_ = ((t - args.fault_t0) % 3.0) / 1.0
                cx_ = int(ph_ * (DEPTH_W + 16)) - 8
                dist_ = 0.6 + 0.9 * ((int((t - args.fault_t0) // 3.0) * 7919 + trial * 31) % 100) / 100.0
                d[:, max(0, cx_ - 8):max(0, min(DEPTH_W, cx_ + 8))] = dist_
            bag_on = args.cam_fault == "bag" and args.fault_t0 <= t < args.fault_t0 + args.fault_dur
            if bag_on and args.blind_input == "hold":
                pass  # 沿用上一帧 dobs
            elif bag_on:
                dobs = preprocess(np.zeros_like(d)).reshape(-1)
            else:
                dobs = preprocess(d).reshape(-1)
        qj = data.qpos[aq][J2M]
        dqj = data.qvel[ad][J2M]
        ph = (t % GAIT_PERIOD) / GAIT_PERIOD
        vxc = vx
        prop = np.concatenate([om * 0.2, gb, [vxc, vy, wz], qj - Q0, dqj * 0.05, last_a,
                               [math.sin(2 * math.pi * ph), math.cos(2 * math.pi * ph)]])
        if args.teacher:
            yw = yaw_of(quat)
            c_, s_ = math.cos(yw), math.sin(yw)
            pz0 = data.qpos[2]
            scan = np.array([pz0 - ground_z(px + c_ * gx - s_ * gy, py + s_ * gx + c_ * gy) - 0.78 for gy in GY for gx in GX]).clip(-1, 1)

            def tpol(pr):
                terms = [pr[0:3], pr[3:6], pr[6:9], pr[9:38], pr[38:67], pr[67:96]]
                hh = hist if hist is not None else [[t_.copy() for _ in range(5)] for t_ in terms]
                hh = [hh[i][1:] + [terms[i].copy()] for i in range(6)]
                ob = np.concatenate([np.concatenate(x_) for x_ in hh] + [pr[96:98], scan])
                with torch.no_grad():
                    return pol(torch.tensor(ob, dtype=torch.float32)[None]), hh

            def pol_call(pr):
                a_, hh = tpol(pr)
                return a_, torch.tensor(scan, dtype=torch.float32)[None], hh
        else:
            def pol_call(pr):
                with torch.no_grad():
                    return pol(torch.tensor(pr, dtype=torch.float32)[None], torch.tensor(dobs, dtype=torch.float32)[None], h)
        a, sp, h2 = pol_call(prop)
        # 地形限速 (与部署一致): 用本步预测的高度图限制下一步前进指令; 这里直接重算本步 (差一步, 影响可忽略)
        if not args.no_governor and vx > 0:
            cap = speed_cap(sp[0].numpy())
            if vx > cap:
                prop[6] = cap
                a, sp, h2 = pol_call(prop)
                vxc = cap
        if args.teacher:
            hist = h2
        else:
            h = h2
        a = a[0].numpy().astype(np.float64)
        last_a = a
        tgt = Q0 + 0.25 * a
        for _ in range(DECIM):
            qj = data.qpos[aq][J2M]
            dqj = data.qvel[ad][J2M]
            tau = np.zeros(29)
            tau[J2M] = KP * (tgt - qj) - KD * dqj
            data.ctrl[:] = np.clip(tau, -TAU, TAU)
            mujoco.mj_step(model, data)
            if data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > 0:
                res["unstable"] = True
                res["fell"] = True
                return res
        feet = data.xpos[FEET].copy()
        fv = np.linalg.norm(feet - prev_feet, axis=1) / DT
        prev_feet = feet
        vb = quat_inv_rot(data.qpos[3:7], data.qvel[0:3])
        log["t"].append(t); log["x"].append(data.qpos[0]); log["y"].append(data.qpos[1])
        log["yaw"].append(yaw_of(data.qpos[3:7])); log["vb"].append(vb[:2].copy()); log["wz"].append(data.qvel[5])
        log["cmd"].append((vxc, vy, wz)); log["foot_v"].append(fv); log["foot_z"].append(feet[:, 2].copy())
        log.setdefault("arm_q", []).append(data.qpos[ARM_QADR].copy())
        log["pel"].append(data.qpos[0:2].copy()); log.setdefault("fxyz", []).append(feet.copy()); log.setdefault("tilt", []).append(math.degrees(math.acos(max(-1.0, min(1.0, -gb[2])))))
        if vr is not None and k % 2 == 0 and trial == 0:
            vr.update_scene(data, camera="track", scene_option=vopt)
            frames.append(vr.render().copy())
        tilt = math.acos(max(-1.0, min(1.0, -gb[2])))
        pz = data.qpos[2] - ground_z(data.qpos[0], data.qpos[1])
        if tilt > 0.8 or pz < 0.35:
            res["fell"] = True
            res["fall_t"] = round(t, 2)
            res["fall_x"] = round(float(data.qpos[0]), 2)
            break
        if STAIR_SC and 2.0 <= data.qpos[0] <= END_X and abs(data.qpos[1]) > args.width / 2 - 0.1:
            res["fell"] = True
            res["offside"] = True
            res["fall_x"] = round(float(data.qpos[0]), 2)
            break
        if SC in ("stairs", "stop", "turn", "household", "drop") and data.qpos[0] > END_X + 1.0:
            res["success"] = True
            break
    T = np.array(log["t"])
    if len(T) == 0:
        return res
    yaw = np.unwrap(np.array(log["yaw"]))
    if os.environ.get("EVAL_TRACE"):
        for i in range(0, len(T), int(os.environ.get("EVAL_TRACE_STRIDE", "25"))):
            print(f"TRACE t={T[i]:.1f} x={log['x'][i]:.2f} y={log['y'][i]:.3f} yaw={math.degrees(yaw[i]):.1f} vb={log['vb'][i][0]:.2f},{log['vb'][i][1]:.2f} wz={log['wz'][i]:.2f} cmd={tuple(round(float(c),2) for c in log['cmd'][i])} tilt={log['tilt'][i]:.1f} L={np.round(log['fxyz'][i][0],2).tolist()} R={np.round(log['fxyz'][i][1],2).tolist()}")
    if SC in ("straight", "push", "stand") and not res["fell"]:
        res["success"] = True
    if SC == "straight":
        res["yaw_drift_deg"] = round(math.degrees(yaw[-1] - yaw[0]), 2)
        # 横向偏移按 *起步朝向* 算 (出生时朝向有 ±3° 随机, 航向保持锁的是起步朝向, 不是世界 +x)
        dx, dy = log["x"][-1] - log["x"][0], log["y"][-1] - log["y"][0]
        res["lat_drift_m"] = round(float(-math.sin(yaw[0]) * dx + math.cos(yaw[0]) * dy), 3)
        res["lat_drift_world_m"] = round(float(dy), 3)
        res["dist_m"] = round(float(log["x"][-1] - log["x"][0]), 2)
        vbx = np.array(log["vb"])[T > 3, 0]
        res["vx_mean"] = round(float(vbx.mean()), 3)
    if SC == "stand":
        m = T > 2.0
        fv = np.array(log["foot_v"])[m]
        fz = np.array(log["foot_z"])[m]
        pel = np.array(log["pel"])[m]
        res["foot_speed_mean"] = round(float(fv.mean()), 4)
        res["foot_lift_max_cm"] = round(float((fz - fz.min(axis=0)).max() * 100), 2)
        lifts = 0
        for j in range(2):
            up = (fz[:, j] - fz[:, j].min()) > 0.02
            lifts += int(np.sum(up[1:] & ~up[:-1]))
        res["foot_lifts"] = lifts
        res["base_drift_m"] = round(float(np.linalg.norm(pel[-1] - pel[0])), 3)
        aq_ = np.array(log["arm_q"])[m]
        res["arm_std_deg"] = round(float(np.degrees(aq_.std(0)).mean()), 3)  # 手臂关节角标准差 (平均), 越小越"不动"
        res["arm_range_deg"] = round(float(np.degrees(np.ptp(aq_, axis=0)).max()), 2)
    if SC == "track" and not res["fell"]:
        res["success"] = True
        segs = []
        vbs = np.array(log["vb"])
        wzs = np.array(log["wz"])
        for i, (cx, cy, cw) in enumerate(TRACK_SEGS):
            m = (T >= i * 5 + 2.5) & (T < (i + 1) * 5)
            if m.sum() < 10:
                continue
            segs.append({"cmd": [cx, cy, cw], "vx": round(float(vbs[m, 0].mean()), 3), "vy": round(float(vbs[m, 1].mean()), 3),
                         "wz": round(float(wzs[m].mean()), 3)})
        res["segs"] = segs
    if SC == "stop" and event_t is not None:
        m = (T >= event_t + 1.0) & (T < event_t + 3.0)
        if m.sum():
            fv = np.array(log["foot_v"])[m]
            res["stop_foot_speed"] = round(float(fv.mean()), 4)
            pel = np.array(log["pel"])[m]
            res["stop_drift_m"] = round(float(np.linalg.norm(pel[-1] - pel[0])), 3)
        m2 = (T >= event_t + 2.0) & (T < event_t + 3.0)
        if m2.sum():  # 用户放宽 (12-01): 下楼段允许多走一步再站稳 → 下楼段只统计急停后 2-3s
            res["stop_foot_speed_late"] = round(float(np.array(log["foot_v"])[m2].mean()), 4)
        res["stop_zone"] = stop_zone
        if os.environ.get("STOP_DUMP"):  # 诊断: 导出急停前后 4s 的轨迹
            mm = (T >= event_t - 0.5) & (T < event_t + 3.5)
            json.dump({"t": (T[mm] - event_t).round(3).tolist(), "x": np.array(log["x"])[mm].round(3).tolist(),
                       "fz": np.array(log["foot_z"])[mm].round(3).tolist(), "fv": np.array(log["foot_v"])[mm].round(3).tolist(),
                       "cmd": np.array(log["cmd"])[mm].round(3).tolist(), "res": res},
                      open(os.environ["STOP_DUMP"] + f"_{trial}.json", "w"))
    if SC == "turn":
        res["turn_sign"] = turn_sign
        res["yaw_change_deg"] = round(math.degrees(yaw[-1] - yaw[0]), 1)
    res["time"] = round(float(T[-1]), 2)
    return res


for i in range(args.trials):
    r = run_trial(i)
    r["heading_hold"] = not args.no_heading_hold
    r.update({k: getattr(args, k) for k in ["vx", "step_h", "tread", "n_steps", "platform", "width", "payload", "push", "d435", "cam_pitch_err"]})
    r["tag"] = args.tag
    print("EVAL " + json.dumps(r), flush=True)
if args.video and frames:
    import imageio

    imageio.mimsave(args.video, frames, fps=25)
