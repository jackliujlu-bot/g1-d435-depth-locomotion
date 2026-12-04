"""MuJoCo 深度 sim2sim: 换一个物理引擎 + 真渲染深度图 (会看到机器人自己的手脚) 验证学生策略。

赛道: 平地 3m → N 级上楼梯 (高 h, 踏面 tread) → 平台 2m → N 级下楼梯 → 平地 3m
  MUJOCO_GL=egl python scripts/depth/sim2sim_depth.py --student student_X.pt --step_h 0.20 --vx 1.5 --governor
输出: RESULT ... success=.. fall=.. (多次试验), 可选 --video out.mp4

观测/动作/PD 与 Isaac 训练逐项对齐 (joint_ids_map 等来自 params/deploy.yaml)。
"""

import argparse
import math
import os
import sys

import mujoco
import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from student_model import DepthStudent, build_student, load_teacher  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--student", required=True)
parser.add_argument("--teacher", default=None, help="改用老师策略 (平地上高度扫描=0), 用于区分动力学问题和感知问题")
parser.add_argument("--deploy", default=None, help="deploy.yaml (默认用老师训练导出的)")
parser.add_argument("--xml", default=os.path.join(os.environ.get("UNITREE_ROS_DIR", "unitree_ros"), "robots/g1_description/g1_29dof_rev_1_0.xml"))
parser.add_argument("--step_h", type=float, default=0.15)
parser.add_argument("--tread", type=float, default=0.30)
parser.add_argument("--n_steps", type=int, default=6)
parser.add_argument("--platform", type=float, default=2.0, help="顶部平台深度 (m)")
parser.add_argument("--mats", type=float, default=0.0, help=">0: 不放楼梯, 改为沿路随机铺这个厚度 (±30%%) 的软垫子, 一部分叠两层")
parser.add_argument("--vx", type=float, default=1.0)
parser.add_argument("--governor", action="store_true")
parser.add_argument("--trials", type=int, default=10)
parser.add_argument("--seconds", type=float, default=25.0)
parser.add_argument("--hide_body", action="store_true", help="深度图里不渲染机器人自身 (对照 Isaac 射线相机)")
parser.add_argument("--depth_noise", type=float, default=0.0, help="深度高斯噪声系数 k (σ=k·z²), 0=干净")
parser.add_argument("--floor_solref", type=float, default=0.02, help="地面接触 solref 时间常数, 越大越软")
parser.add_argument("--video", default=None)
parser.add_argument("--stair_width", type=float, default=4.0, help="楼梯宽度 (m), 走出两侧算失败")
parser.add_argument("--start_x", type=float, default=0.0)
parser.add_argument("--start_y", type=float, default=0.0)
parser.add_argument("--start_yaw", type=float, default=0.0)
parser.add_argument("--dump_depth", default=None, help="保存第一帧深度图 (npy) 后退出")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

# ----------------------------------------------------------------------------- 常量 (与训练一致)
NEAR, FAR = 0.3, 3.0
DEPTH_H, DEPTH_W = tuple(torch.load(args.student, map_location="cpu").get("depth_hw", (36, 64)))  # 分辨率跟随学生
D435_POS = (0.0576235, 0.01753, 0.42987)
D435_PITCH = 0.8307767239493009 - math.radians(float(os.environ.get("S2S_CAM_UP_DEG", "0")))
HFOV = math.radians(87.0)
VFOV = 2 * math.atan(math.tan(HFOV / 2) * DEPTH_H / DEPTH_W)
SIM_DT, DECIM = 0.001, 20  # 显式 PD 在 5ms 下对腕/踝等小惯量关节不稳定; 1ms 子步, 策略仍为 50Hz
GAIT_PERIOD = 0.8

dep_path = args.deploy or os.path.join(os.path.dirname(os.path.abspath(__file__)), "deploy.yaml")
dep = yaml.safe_load(open(dep_path).read().replace("!!python/tuple", ""))
J2M = np.array(dep["joint_ids_map"])  # Isaac 第 i 个关节 → MuJoCo/SDK 电机编号
# 注意: deploy.yaml 里 stiffness/damping 是 SDK(电机) 顺序, default_joint_pos 是 Isaac 顺序 → 增益要换成 Isaac 顺序
KP = np.array(dep["stiffness"], dtype=np.float64)[J2M]
KD = np.array(dep["damping"], dtype=np.float64)[J2M]
Q0 = np.array(dep["default_joint_pos"], dtype=np.float64)
ASCALE = 0.25


def preprocess_depth(d):
    """与 mdp_depth.preprocess_depth 完全一致。"""
    d = np.nan_to_num(d, nan=FAR, posinf=FAR, neginf=FAR)
    d = np.where(d < NEAR, FAR, d)
    d = np.clip(d, NEAR, FAR)
    return (d - NEAR) / (FAR - NEAR) - 0.5


def speed_cap(scan):
    rough = scan.max() - scan.min()
    k = np.clip((rough - 0.12) / (0.30 - 0.12), 0.0, 1.0)
    return 1.5 + (0.6 - 1.5) * k


# ----------------------------------------------------------------------------- 场景
def build_model():
    spec = mujoco.MjSpec.from_file(args.xml)
    spec.option.timestep = SIM_DT
    spec.visual.map.znear = 0.01
    spec.visual.map.zfar = 10.0
    wb = spec.worldbody
    # 去掉 xml 自带的地面 (如果有), 换成我们的
    for g in list(wb.geoms):
        if g.type == mujoco.mjtGeom.mjGEOM_PLANE:
            try:
                spec.delete(g)
            except Exception:
                g.pos = [0, 0, -5.0]  # 删不掉就沉下去
    floor = wb.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[50, 50, 0.1], pos=[0, 0, 0], group=3)
    floor.solref = [args.floor_solref, 1.0]
    floor.rgba = [0.6, 0.6, 0.6, 1]
    # 楼梯: 方块堆 (每级一个从地面到台阶顶的实心块)
    h, t, n = args.step_h, args.tread, args.n_steps
    x = 3.0
    course = []  # (x0, x1, top_z)
    for i in range(n):
        top = (i + 1) * h
        course.append((x, x + t, top))
        x += t
    plat_x0 = x
    course.append((x, x + args.platform, n * h))
    x += args.platform
    for i in range(n):
        top = (n - 1 - i) * h
        course.append((x, x + t, top))
        x += t
    end_x = x
    if args.mats > 0:
        mrng = np.random.default_rng(args.seed + 1000)
        mx = 1.5
        while mx < end_x:
            L = mrng.uniform(0.6, 1.6); th = args.mats * mrng.uniform(0.7, 1.3)
            g = wb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[L / 2, mrng.uniform(0.5, 1.0), (th + 0.2) / 2],
                            pos=[mx + L / 2, mrng.uniform(-0.3, 0.3), th - (th + 0.2) / 2], group=3)  # 下沉 20cm, 防止软接触穿透薄垫
            g.quat = [math.cos(a := mrng.uniform(-0.3, 0.3) / 2), 0, 0, math.sin(a)]
            g.solref = [0.05, 1.0]; g.rgba = [0.3, 0.45, 0.7, 1]
            if mrng.random() < 0.3:
                th2 = args.mats * mrng.uniform(0.7, 1.3)
                g2 = wb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[L / 3, 0.4, (th2 + 0.2) / 2], pos=[mx + L / 2, 0.0, th + th2 - (th2 + 0.2) / 2], group=3)
                g2.solref = [0.05, 1.0]; g2.rgba = [0.7, 0.4, 0.3, 1]
            mx += L + mrng.uniform(0.2, 1.0)
        course = []  # 无楼梯
    for x0, x1, top in course:
        if top <= 1e-6:
            continue
        g = wb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[(x1 - x0) / 2, args.stair_width / 2, top / 2],
                        pos=[(x0 + x1) / 2, 0, top / 2], group=3)
        g.solref = [args.floor_solref, 1.0]
        g.rgba = [0.75, 0.7, 0.6, 1]
    # D435: 挂在 torso_link, 前向 = 机体 +x 绕 y 向下 pitch
    torso = spec.body("torso_link")
    s, c = math.sin(D435_PITCH), math.cos(D435_PITCH)
    cam = torso.add_camera(name="d435", pos=list(D435_POS), fovy=math.degrees(VFOV))
    cam.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
    cam.alt.xyaxes = [0, -1, 0, s, 0, c]
    # 跟拍相机 (录像用)
    track = wb.add_camera(name="track", pos=[0, -4.0, 1.5], fovy=50)
    track.mode = mujoco.mjtCamLight.mjCAMLIGHT_TRACKCOM
    track.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
    track.alt.xyaxes = [1, 0, 0, 0, 0.35, 1]
    for j in spec.joints:
        if j.type == mujoco.mjtJoint.mjJNT_HINGE:
            j.armature = 0.01
    model = spec.compile()

    def ground_z(px):
        for x0, x1, top in course:
            if x0 <= px < x1:
                return top
        return 0.0

    return model, ground_z, plat_x0, end_x, course


model, ground_z, plat_x0, end_x, course = build_model()
if os.environ.get("S2S_FRIC"): model.geom_friction[:, 0] = float(os.environ["S2S_FRIC"])
data = mujoco.MjData(model)

# 关节 / 执行器索引 (MuJoCo 顺序 = SDK 电机顺序)
act_joint_qadr = np.array([model.jnt_qposadr[model.actuator_trnid[a, 0]] for a in range(model.nu)])
act_joint_dadr = np.array([model.jnt_dofadr[model.actuator_trnid[a, 0]] for a in range(model.nu)])
# 力矩上限: 与 Isaac 的 ImplicitActuatorCfg(effort_limit_sim) 完全一致 (assets/robots/unitree.py)
import re  # noqa: E402

_EFFORT = [(r".*_hip_pitch_.*|.*_hip_yaw_.*|waist_yaw_joint", 88.0), (r".*_hip_roll_.*|.*_knee_.*", 139.0),
           (r".*_wrist_pitch.*|.*_wrist_yaw.*", 5.0),
           (r".*_shoulder_.*|.*_elbow_.*|.*_wrist_roll.*|.*_ankle_.*|waist_roll_joint|waist_pitch_joint", 25.0)]


def _effort(name):
    for pat, v in _EFFORT:
        if re.fullmatch(pat, name):
            return v
    raise KeyError(name)


TAU_MAX = np.array([_effort(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, model.actuator_trnid[a, 0])) for a in range(model.nu)])
if os.environ.get("S2S_STRENGTH"): TAU_MAX = TAU_MAX * float(os.environ["S2S_STRENGTH"])
assert model.nu == 29, model.nu

depth_r = mujoco.Renderer(model, height=DEPTH_H, width=DEPTH_W)
depth_r.enable_depth_rendering()
depth_opt = mujoco.MjvOption()
for gi in range(6):
    depth_opt.geomgroup[gi] = 1  # 默认 group 3 不渲染, 这里全部打开 (地形在 group 3)
vis_opt = mujoco.MjvOption()
for gi in range(6):
    vis_opt.geomgroup[gi] = 1
hide_opt = mujoco.MjvOption()
for gi in range(6):
    hide_opt.geomgroup[gi] = 1 if gi == 3 else 0
if args.hide_body:
    for gi in range(6):
        depth_opt.geomgroup[gi] = 1 if gi == 3 else 0  # 只渲染地形 (group 3)
video_r = mujoco.Renderer(model, height=360, width=640) if args.video else None
frames = []

dev = "cpu"
ck = torch.load(args.student, map_location=dev)
pol = build_student(ck, dev).eval()
assert tuple(pol.depth_hw) == (DEPTH_H, DEPTH_W)
pd = ck["prop_dim"]
teacher = load_teacher(args.teacher, 669, 29, "cpu") if args.teacher else None
rng = np.random.default_rng(args.seed)


def quat_rotate_inv(q, v):
    w, x, y, z = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    return R.T @ v


def yaw_of(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


REF = []
if os.environ.get("S2S_DUMP_REF"):
    import atexit
    atexit.register(lambda: np.save(os.environ["S2S_DUMP_REF"], np.stack(REF)) if REF else None)


_DQ = []
def run_trial(trial):
    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = [args.start_x, args.start_y + rng.uniform(-0.1, 0.1), 0.80 + ground_z(args.start_x)]
    yaw0 = args.start_yaw + rng.uniform(-0.1, 0.1)
    data.qpos[3:7] = [math.cos(yaw0 / 2), 0, 0, math.sin(yaw0 / 2)]
    q_mj = np.zeros(29)
    q_mj[J2M] = Q0
    data.qpos[act_joint_qadr] = q_mj
    mujoco.mj_forward(model, data)
    h = pol.init_hidden(1, dev)
    hist = None  # 老师的 5 帧历史 (每个观测项各自 oldest→newest)
    last_a = np.zeros(29)
    depth_obs = np.zeros(DEPTH_H * DEPTH_W)
    steps = int(args.seconds / (SIM_DT * DECIM))
    fell, success = False, False
    max_x = 0.0
    max_absy = 0.0
    cmds, tilts = [], []
    vx_cmd = args.vx
    for k in range(steps):
        quat = data.qpos[3:7].copy()
        omega_b = data.qvel[3:6].copy()  # free joint 角速度在机体系
        grav_b = quat_rotate_inv(quat, np.array([0.0, 0.0, -1.0]))
        qj = data.qpos[act_joint_qadr][J2M]  # Isaac 顺序
        dqj = data.qvel[act_joint_dadr][J2M]
        wz = float(np.clip(0.5 * (((0.0 - yaw_of(quat)) + math.pi) % (2 * math.pi) - math.pi), -1.0, 1.0))
        phase = (k * SIM_DT * DECIM) % GAIT_PERIOD / GAIT_PERIOD
        # 深度 25Hz
        if k % 2 == 0:
            depth_r.update_scene(data, camera="d435", scene_option=depth_opt)
            d = depth_r.render().astype(np.float64)
            if args.depth_noise > 0:
                d = d + rng.standard_normal(d.shape) * args.depth_noise * d * d
            depth_obs = preprocess_depth(d).reshape(-1)
            d_last = d.copy()
            if args.dump_depth and k >= int(os.environ.get("S2S_DUMP_K", "0")):
                depth_r.update_scene(data, camera="d435", scene_option=hide_opt)
                d_hidden = depth_r.render().astype(np.float64)
                np.save(args.dump_depth, np.stack([d, d_hidden]))
                print(f"[sim2sim] dumped depth {d.shape} min={d.min():.2f} max={d.max():.2f}", flush=True)
                sys.exit(0)
        prop = np.concatenate([omega_b * 0.2, grav_b, [vx_cmd, 0.0, wz], qj - Q0, dqj * 0.05, last_a,
                               [math.sin(2 * math.pi * phase), math.cos(2 * math.pi * phase)]])
        if teacher is not None:
            terms = [omega_b * 0.2, grav_b, np.array([vx_cmd, 0.0, wz]), qj - Q0, dqj * 0.05, last_a]
            if hist is None:
                hist = [[t.copy() for _ in range(5)] for t in terms]
            for i, t in enumerate(terms):
                hist[i] = hist[i][1:] + [t.copy()]
            scan = np.full(187, data.qpos[2] - ground_z(data.qpos[0]) - 0.78)
            tob = np.concatenate([np.concatenate(hh) for hh in hist] + [[math.sin(2 * math.pi * phase), math.cos(2 * math.pi * phase)], np.clip(scan, -1, 1)])
            with torch.no_grad():
                a = teacher(torch.tensor(tob, dtype=torch.float32)[None])
            scan_pred = torch.tensor(scan, dtype=torch.float32)[None]
        else:
          with torch.no_grad():
            a, scan_pred, h = pol(torch.tensor(prop, dtype=torch.float32)[None],
                                  torch.tensor(depth_obs, dtype=torch.float32)[None], h)
        a = a[0].numpy().astype(np.float64)
        if os.environ.get("S2S_DUMP_REF") and trial == 0:
            REF.append(np.concatenate([data.qpos[act_joint_qadr], data.qvel[act_joint_dadr], quat, omega_b, prop[6:9], [k],
                                       d_last.reshape(-1), a, [float(scan_pred[0].max() - scan_pred[0].min())], data.qpos[0:3].copy()]).astype(np.float32))
        _DQ.append(a.copy()); a = _DQ.pop(0) if len(_DQ) > int(os.environ.get("S2S_DELAY", "0")) else np.zeros(29)
        if os.environ.get("S2S_ZERO"):
            a = np.zeros(29)
        if trial == 0 and k < 3 and os.environ.get("S2S_DEBUG"):
            worst = int(np.argmax(np.abs(qj - Q0)))
            print(f"[dbg] worst_isaac_joint={worst} mj={J2M[worst]} name={mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, model.actuator_trnid[J2M[worst], 0])} KP={KP[worst]} KD={KD[worst]} TAU={TAU_MAX[J2M[worst]]}", flush=True)
            print(f"[dbg] k={k} |a|max={np.abs(a).max():.2f} grav={np.round(grav_b, 2)} omega={np.round(omega_b, 2)} "
                  f"qrel_max={np.abs(qj - Q0).max():.3f} depth_mean={depth_obs.mean():.3f}", flush=True)
        if args.governor:
            vx_cmd = min(args.vx, speed_cap(scan_pred[0].numpy())) if args.vx > 0 else args.vx
        cmds.append(vx_cmd)
        last_a = a
        q_tgt = Q0 + ASCALE * a  # Isaac 顺序
        for _ in range(DECIM):
            qj = data.qpos[act_joint_qadr][J2M]
            dqj = data.qvel[act_joint_dadr][J2M]
            tau_isaac = KP * (q_tgt - qj) - KD * dqj
            tau = np.zeros(29)
            tau[J2M] = tau_isaac
            tau = np.clip(tau, -TAU_MAX, TAU_MAX)
            data.ctrl[:] = tau
            mujoco.mj_step(model, data)
            if data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > 0:
                raise RuntimeError("mujoco unstable")
        if video_r is not None and k % 2 == 0 and trial == 0:
            video_r.update_scene(data, camera="track", scene_option=vis_opt)
            frames.append(video_r.render().copy())
        px, pz = data.qpos[0], data.qpos[2]
        if os.environ.get("S2S_TRACE") and trial == 0 and k % 25 == 0:
            vb = quat_rotate_inv(data.qpos[3:7], data.qvel[0:3])
            print(f"[trace] t={k * 0.02:5.1f} x={px:5.2f} y={data.qpos[1]:5.2f} yaw={math.degrees(yaw_of(data.qpos[3:7])):6.1f} "
                  f"vx_b={vb[0]:5.2f} vy_b={vb[1]:5.2f} wz={data.qvel[5]:5.2f} wz_cmd={wz:5.2f} z={pz:.2f} "
                  f"|a|={np.abs(a).mean():.2f}", flush=True)
        max_x = max(max_x, px)
        tilt = math.acos(max(-1.0, min(1.0, -grav_b[2])))
        tilts.append(tilt)
        if tilt > 0.8 or pz - ground_z(px) < 0.35:
            fell = True
            break
        max_absy = max(max_absy, abs(data.qpos[1]))
        if not os.environ.get("S2S_NO_OFFSIDE") and 3.0 <= px <= end_x and abs(data.qpos[1]) > args.stair_width / 2 - 0.15:
            fell = True  # 走出楼梯侧边
            off_side.append(trial)
            break
        if px > end_x + 1.5:
            success = True
            break
    absy.append(max_absy)
    return success, fell, max_x, float(np.mean(cmds)), (k + 1) * SIM_DT * DECIM


def safe_trial(i):
    try:
        return run_trial(i)
    except RuntimeError as e:
        print(f"[sim2sim] trial {i}: {e}", flush=True)
        return False, True, 0.0, args.vx, 0.0


off_side, absy = [], []
res = [safe_trial(i) for i in range(args.trials)]
n_unstable = sum(1 for r in res if r[4] == 0.0)
succ = np.mean([r[0] for r in res])
fall = np.mean([r[1] for r in res])
print(
    f"RESULT mujoco h={args.step_h:.2f} tread={args.tread:.2f} vx={args.vx:.1f} gov={int(args.governor)} "
    f"hide_body={int(args.hide_body)} noise={args.depth_noise} soft={args.floor_solref} "
    f"success={succ:.2f} fall={fall:.2f} max_x={np.mean([r[2] for r in res]):.2f}/{end_x + 1.5:.1f} "
    f"mean_cmd={np.mean([r[3] for r in res]):.2f} time={np.mean([r[4] for r in res]):.1f}s n={args.trials} unstable={n_unstable} width={args.stair_width} off_side={len(off_side)} max_absy={max(absy) if absy else 0:.2f}",
    flush=True,
)
if args.video and frames:
    import imageio

    imageio.mimsave(args.video, frames, fps=25)
    print(f"[sim2sim] video {args.video}", flush=True)
