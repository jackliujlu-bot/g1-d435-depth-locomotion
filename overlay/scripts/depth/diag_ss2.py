"""Isaac 里 (训练用的模拟器) 平地上固定指令的跟踪诊断: 区分 "策略本身不会" 和 "MuJoCo 跨引擎差异"。

  G1_V8=1 G1_V8C=1 python scripts/depth/diag_cmd.py --headless --ckpt model_X.pt
每组 32 个环境, 指令固定 8s, 统计后 4s 的平均机体速度。
"""

import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", required=True)
parser.add_argument("--per", type=int, default=32)
parser.add_argument("--n", type=int, default=1024)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import isaaclab.terrains as terrain_gen  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import unitree_rl_lab.tasks  # noqa: E402, F401
from student_model import load_teacher  # noqa: E402

# 窄楼梯上急停诊断 (Isaac): G1_V8J=1 G1_SS_P=1 (每回合在台阶上急停一次) vs G1_SS_P=0 (不停)
task = "Unitree-G1-29dof-Depth-Teacher"
cfg = parse_env_cfg(task, device="cuda:0", num_envs=args.n)
g = cfg.scene.terrain.terrain_generator
g.sub_terrains = {"narrow": g.sub_terrains["narrow"]}
g.sub_terrains["narrow"].proportion = 1.0
g.num_rows, g.num_cols = 10, 8
cfg.scene.terrain.max_init_terrain_level = 9
cfg.curriculum.terrain_levels = None
cfg.events.push_robot = None
cfg.episode_length_s = 15.0
cfg.commands.base_velocity.resampling_time_range = (100.0, 100.0)
env = gym.make(task, cfg=cfg)
u = env.unwrapped
dev = u.device
obs, _ = env.reset()
pol = load_teacher(args.ckpt, obs["policy"].shape[1], u.action_manager.total_action_dim, dev)
term = u.command_manager.get_term("base_velocity")
robot = u.scene["robot"]
n = args.n
lvl = u.scene.terrain.terrain_levels.clone()
done = torch.zeros(n, dtype=torch.bool, device=dev)
fell = torch.zeros(n, dtype=torch.bool, device=dev)
trig = torch.zeros(n, dtype=torch.bool, device=dev)
fell_after = torch.zeros(n, dtype=torch.bool, device=dev)
fall_age = torch.full((n,), -1.0, device=dev)
v_trig = torch.full((n,), -1.0, device=dev)
f_dy = torch.full((n,), -1.0, device=dev)
f_roll = torch.zeros(n, device=dev); f_pitch = torch.zeros(n, device=dev)
f_cmd = torch.zeros(n, device=dev)
desc = torch.zeros(n, dtype=torch.bool, device=dev)
_hs = u.scene.sensors["height_scanner"]
_rx = _hs.ray_starts[0, :, 0]
_front = _rx > 0.45; _back = _rx < 0.0
_fid = robot.find_bodies(".*_ankle_roll_link")[0]
fv_sum = torch.zeros(n, device=dev); fv_n = torch.zeros(n, device=dev)
x1 = torch.full((n,), float("nan"), device=dev); x3 = torch.full((n,), float("nan"), device=dev)
with torch.no_grad():
    for t in range(int(14.5 / u.step_dt)):
        age0 = term.ss_age.clone()
        dy0 = (robot.data.root_pos_w[:, 1] - u.scene.env_origins[:, 1]).abs()
        g0 = robot.data.projected_gravity_b.clone()
        cmd0 = u.command_manager.get_command("base_velocity")[:, 0].clone()
        vx0 = robot.data.root_lin_vel_b[:, 0].clone()
        obs, _, te, tr, _ = env.step(pol(obs["policy"]))
        if hasattr(term, "ss_age"):
            trig |= (age0 < 50) & ~done
        new = (te | tr) & ~done
        fell |= te & ~done
        just = (age0 < 0.03) & (v_trig < 0)
        v_trig = torch.where(just, vx0, v_trig)
        hz = torch.nan_to_num(_hs.data.ray_hits_w[..., 2], nan=0.0, posinf=0.0, neginf=0.0)
        dz = hz[:, _front].mean(1) - hz[:, _back].mean(1)
        desc = torch.where(just, dz < -0.05, desc)
        win = (age0 >= 1.0) & (age0 < 3.0) & ~done & ~(te | tr)
        fvn = robot.data.body_lin_vel_w[:, _fid, :].norm(dim=-1).mean(1)
        fv_sum += fvn * win; fv_n += win.float()
        px = robot.data.root_pos_w[:, 0]
        x1 = torch.where(win & torch.isnan(x1), px, x1); x3 = torch.where(win, px, x3)
        fa = te & ~done & trig
        f_dy = torch.where(fa, dy0, f_dy); f_roll = torch.where(fa, g0[:, 1], f_roll); f_pitch = torch.where(fa, g0[:, 0], f_pitch)
        f_cmd = torch.where(fa, cmd0, f_cmd)
        fall_age = torch.where(fa, age0, fall_age)
        fell_after |= fa
        done |= new
for name, m in [("all", torch.ones(n, dtype=torch.bool, device=dev)), ("lvl>=6", lvl >= 6)]:
    k = m.float().sum().clamp(min=1)
    print(f"SS {name}: n={int(m.sum())} fell={float((fell & m).float().sum() / k):.3f} triggered={float((trig & m).float().sum() / k):.3f} "
          f"fell_after_stop={float((fell_after & m).float().sum() / (trig & m).float().sum().clamp(min=1)):.3f}", flush=True)
a = fall_age[fall_age >= 0]
if len(a):
    import numpy as np
    h = np.histogram(a.cpu().numpy(), bins=[0, 0.5, 1.0, 1.5, 2.5, 3.5, 5, 99])
    print("SS fall time after stop (s) hist:", list(zip(h[1][:-1].tolist(), h[0].tolist())), flush=True)
m = fall_age >= 0
vt = v_trig[trig]
for nm_, mm in [("ascending/flat", trig & ~desc), ("descending", trig & desc)]:
    print(f"SS {nm_}: n={int(mm.sum())} fell_after_stop={float((fell_after & mm).float().sum() / mm.float().sum().clamp(min=1)):.3f}", flush=True)
ok = trig & (fv_n > 50) & ~fell_after
fvm = fv_sum / fv_n.clamp(min=1); dr = (x3 - x1).abs()
for nm_, mm in [("asc/flat", ok & ~desc), ("desc", ok & desc), ("asc/flat lvl>=6", ok & ~desc & (lvl >= 6)), ("desc lvl>=6", ok & desc & (lvl >= 6))]:
    k = mm.float().sum().clamp(min=1)
    print(f"SS2 {nm_}: n={int(mm.sum())} footv(1-3s) mean={float(fvm[mm].mean()):.3f} frac>0.05={float(((fvm > 0.05) & mm).float().sum() / k):.2f} drift mean={float(dr[mm].mean()):.3f}", flush=True)
print(f"SS speed at stop: mean={float(vt.mean()):.2f} p90={float(vt.quantile(0.9)):.2f}", flush=True)
print(f"SS speed at stop for fallers: mean={float(v_trig[m].mean()):.2f}  non-fallers={float(v_trig[trig & ~m].mean()):.2f}", flush=True)
print(f"SS fallers: |dy| mean={float(f_dy[m].mean()):.2f} frac|dy|>0.25={float((f_dy[m] > 0.25).float().mean()):.2f}  "
      f"roll-dominant={float((f_roll[m].abs() > f_pitch[m].abs()).float().mean()):.2f} pitch_fwd={float((f_pitch[m] > 0).float().mean()):.2f} cmd_at_fall_zero={float((f_cmd[m].abs() < 0.05).float().mean()):.2f}", flush=True)
env.close()
app.close()
