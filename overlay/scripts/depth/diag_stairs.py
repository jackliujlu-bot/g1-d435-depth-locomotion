"""固定台阶高度的楼梯诊断: 登顶率 / 摔倒率 / 原地踏步率。

  python scripts/depth/diag_stairs.py --headless --ckpt model_X.pt --step_h 0.20 --dir up
  python scripts/depth/diag_stairs.py --headless --student student_X.pt --step_h 0.20 --dir up
输出一行: RESULT dir=up h=0.20 v=1.0 climb=.. fall=.. stuck=.. n=..
"""

import argparse
import math
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", default=None, help="老师 rsl-rl checkpoint")
parser.add_argument("--student", default=None, help="学生 checkpoint")
parser.add_argument("--step_h", type=float, default=0.15)
parser.add_argument("--dir", choices=["up", "down"], default="up")
parser.add_argument("--vx", type=float, default=1.0)
parser.add_argument("--num_envs", type=int, default=128)
parser.add_argument("--seconds", type=float, default=12.0)
parser.add_argument("--governor", action="store_true", help="地形限速: 按高度图起伏限制前进速度")
parser.add_argument("--debug_rough", action="store_true", help="打印预测/真实高度图起伏随时间变化")
parser.add_argument("--fail_analysis", action="store_true", help="摔倒原因分析: 摔在第几级 / 摔前是否踢台阶 / 膝髋力矩是否饱和")
parser.add_argument("--clean_depth", action="store_true", help="学生用无噪声深度图 (诊断噪声影响)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

# 学生分辨率从 checkpoint 读取, 并在导入环境之前设置 (DepthParams 在导入时读取 G1_DEPTH_RES)
def _set_depth_res_from_ckpt(path):
    if not path:
        return
    import torch as _t
    _hw = _t.load(path, map_location="cpu").get("depth_hw")
    if _hw:
        os.environ["G1_DEPTH_RES"] = f"{_hw[0]}x{_hw[1]}"
        print(f"[depth_res] {os.environ['G1_DEPTH_RES']}", flush=True)

_set_depth_res_from_ckpt(args.student)
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import isaaclab.terrains as terrain_gen  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import unitree_rl_lab.tasks  # noqa: E402, F401
from student_model import DepthStudent, build_student, load_teacher  # noqa: E402
from unitree_rl_lab.tasks.locomotion.robots.g1.depth.mdp_depth import DepthParams, ground_z_under_pelvis  # noqa: E402

task = "Unitree-G1-29dof-Depth-Distill" if args.student else "Unitree-G1-29dof-Depth-Teacher"
cfg = parse_env_cfg(task, device="cuda:0", num_envs=args.num_envs)
h = args.step_h
St = terrain_gen.MeshInvertedPyramidStairsTerrainCfg if args.dir == "up" else terrain_gen.MeshPyramidStairsTerrainCfg
g = cfg.scene.terrain.terrain_generator
g.sub_terrains = {"s": St(proportion=1.0, step_height_range=(h, h), step_width=0.30, platform_width=3.0, border_width=1.0)}
g.num_rows, g.num_cols, g.curriculum = 2, 4, False
cfg.scene.terrain.max_init_terrain_level = None
cfg.curriculum.terrain_levels = None
cfg.events.push_robot = None
if args.clean_depth:
    cfg.observations.student.depth.params = {"noise": False}
cfg.episode_length_s = args.seconds + 1.0
c = cfg.commands.base_velocity
c.ranges.lin_vel_x = (args.vx, args.vx)
c.ranges.lin_vel_y = (0.0, 0.0)
c.rel_standing_envs = 0.0
c.resampling_time_range = (100.0, 100.0)
env = gym.make(task, cfg=cfg)
u = env.unwrapped
dev = u.device
obs, _ = env.reset()
n = u.num_envs
act_dim = u.action_manager.total_action_dim

if args.student:
    ck = torch.load(args.student, map_location=dev)
    pol = build_student(ck, dev).eval()
    hid = pol.init_hidden(n, dev)
    pd = ck["prop_dim"]
else:
    pol = load_teacher(args.ckpt, obs["policy"].shape[1], act_dim, dev)

robot = u.scene["robot"]
start_xy = robot.data.root_pos_w[:, :2].clone()
start_gz = ground_z_under_pelvis(u).clone()
max_dz = torch.zeros(n, device=dev)
alive = torch.ones(n, dtype=torch.bool, device=dev)
fell = torch.zeros(n, dtype=torch.bool, device=dev)
max_dist = torch.zeros(n, device=dev)
steps = int(args.seconds / u.step_dt)
cmd_term = u.command_manager.get_term("base_velocity")


def speed_cap(scan):
    """地形限速 (训练/部署共用规则): rough = 高度图 max-min; <=0.12m → 1.5 m/s, >=0.30m → 0.6 m/s, 中间线性。"""
    rough = scan.max(dim=1).values - scan.min(dim=1).values
    k = ((rough - 0.12) / (0.30 - 0.12)).clamp(0.0, 1.0)
    return 1.5 + (0.6 - 1.5) * k


cap_sum, cap_n = 0.0, 0
yaw_err_sum, yaw_err_n = 0.0, 0
if args.fail_analysis:
    cs = u.scene.sensors["contact_forces"]
    feet_ids = cs.find_bodies(".*_ankle_roll_link")[0]
    jn = robot.joint_names
    kj = [jn.index(x) for x in jn if ("knee" in x or "hip_pitch" in x)]
    tau_lim = robot.data.joint_effort_limits[0, kj] if hasattr(robot.data, "joint_effort_limits") else None
    n_stumble = torch.zeros(n, device=dev)
    last_stumble_t = torch.full((n,), -100.0, device=dev)
    sat_steps = torch.zeros(n, device=dev)
    alive_steps = torch.zeros(n, device=dev)
    fall_dist = torch.zeros(n, device=dev)
    fall_t = torch.zeros(n, device=dev)
    prev_dist = torch.zeros(n, device=dev)  # 上一步的位置 (摔倒那一步环境已被 reset)
with torch.no_grad():
    for t in range(steps):
        if args.student:
            so = obs["student"]
            a, scan_pred, hid = pol(so[:, :pd], so[:, pd:], hid)
            scan_for_cap = scan_pred
        else:
            a = pol(obs["policy"])
            scan_for_cap = obs["policy"][:, -187:]
        if args.debug_rough and args.student and t % 25 == 0 and alive.any():
            st = obs["scan_target"]
            rp = (scan_pred.max(1).values - scan_pred.min(1).values)[alive].mean().item()
            rt = (st.max(1).values - st.min(1).values)[alive].mean().item()
            err = (scan_pred - st)[alive].abs().mean().item()
            print(f"ROUGH t={t * u.step_dt:.1f}s alive={alive.float().mean():.2f} pred={rp:.3f} true={rt:.3f} mae={err:.3f}", flush=True)
        if args.governor:
            cap = speed_cap(scan_for_cap)
            cmd_term.vel_command_b[:, 0] = torch.minimum(torch.full_like(cap, args.vx), cap)
            cap_sum += float(cmd_term.vel_command_b[alive, 0].mean()) if alive.any() else 0.0
            cap_n += 1
        obs, rew, term, trunc, _ = env.step(a)
        if t * u.step_dt > 3.0 and alive.any():
            e = torch.atan2(torch.sin(cmd_term.heading_target - robot.data.heading_w), torch.cos(cmd_term.heading_target - robot.data.heading_w)).abs()
            yaw_err_sum += float(e[alive].mean())
            yaw_err_n += 1
        if args.fail_analysis:
            f = cs.data.net_forces_w[:, feet_ids]
            st = ((torch.norm(f[..., :2], dim=-1) > 3.0 * f[..., 2].abs()) & (torch.norm(f[..., :2], dim=-1) > 5.0)).any(dim=1) & alive
            n_stumble += st.float()
            last_stumble_t = torch.where(st, torch.full_like(last_stumble_t, t * u.step_dt), last_stumble_t)
            if tau_lim is not None:
                tq = robot.data.applied_torque[:, kj].abs()
                sat_steps += ((tq >= 0.95 * tau_lim).any(dim=1) & alive).float()
            alive_steps += alive.float()
            newly = term & alive
            fall_dist = torch.where(newly, prev_dist, fall_dist)
            fall_t = torch.where(newly, torch.full_like(fall_t, t * u.step_dt), fall_t)
        fell |= term & alive
        alive &= ~(term | trunc)
        gz = ground_z_under_pelvis(u)
        dz = gz - start_gz
        max_dz = torch.where(alive, torch.maximum(max_dz, dz.abs()), max_dz)
        dist = torch.norm(robot.data.root_pos_w[:, :2] - start_xy, dim=1)
        max_dist = torch.where(alive, torch.maximum(max_dist, dist), max_dist)
        if args.fail_analysis:
            prev_dist = torch.where(alive, dist, prev_dist)
n_steps = int((8.0 / 2 - 1.0 - 1.5) / 0.30)
target = 0.8 * n_steps * h
climb = (max_dz >= target) & ~fell
stuck = (~climb) & (~fell)
print(
    f"RESULT {'clean ' if args.clean_depth else ''}{'gov ' if args.governor else ''}dir={args.dir} h={h:.2f} v={args.vx:.1f} climb={climb.float().mean():.3f} "
    f"fall={fell.float().mean():.3f} stuck={stuck.float().mean():.3f} mean_dist={max_dist.mean():.2f} n={n} yaw_err={math.degrees(yaw_err_sum / max(1, yaw_err_n)):.0f}deg" + (f" mean_cmd={cap_sum / max(1, cap_n):.2f}" if args.governor else ""),
    flush=True,
)
if args.fail_analysis:
    fl = fell
    ok = ~fell
    def m(x, mask):
        return float(x[mask].mean()) if mask.any() else float("nan")
    step_idx = ((fall_dist - 1.5) / 0.30).clamp(min=-1).floor()
    hist = {int(k): int((step_idx[fl] == k).sum()) for k in torch.unique(step_idx[fl]).tolist()} if fl.any() else {}
    stumble_1s = ((fall_t - last_stumble_t) < 1.0) & fl
    print(f"FAIL n_fall={int(fl.sum())} fall_at_step(-1=platform)={hist} "
          f"stumble_within_1s_before_fall={float(stumble_1s.sum()) / max(1, int(fl.sum())):.2f} "
          f"stumbles_per_s fall={m(n_stumble / (alive_steps * u.step_dt).clamp(min=1e-3), fl):.2f} ok={m(n_stumble / (alive_steps * u.step_dt).clamp(min=1e-3), ok):.2f} "
          f"knee_hip_torque_sat_frac fall={m(sat_steps / alive_steps.clamp(min=1), fl):.3f} ok={m(sat_steps / alive_steps.clamp(min=1), ok):.3f}", flush=True)
env.close()
app.close()
