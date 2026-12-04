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
parser.add_argument("--sample", action="store_true", help="不固定指令, 统计训练时指令分布")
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

CMDS = [(0.0, 0.0, 0.5), (0.0, 0.0, -0.5), (0.0, 0.0, 1.0), (0.0, 0.0, 0.3), (0.0, 0.3, 0.0), (0.5, 0.0, 0.0), (0.0, 0.0, 0.0)]
task = "Unitree-G1-29dof-Depth-Teacher"
n = args.per * len(CMDS)
cfg = parse_env_cfg(task, device="cuda:0", num_envs=n)
g = cfg.scene.terrain.terrain_generator
g.sub_terrains = {"f": terrain_gen.MeshPlaneTerrainCfg(proportion=1.0)}
g.num_rows, g.num_cols, g.curriculum = 2, 4, False
cfg.scene.terrain.max_init_terrain_level = None
cfg.curriculum.terrain_levels = None
cfg.events.push_robot = None
cfg.episode_length_s = 10.0
c = cfg.commands.base_velocity
if args.sample:
    g.sub_terrains = {"f": terrain_gen.MeshPlaneTerrainCfg(proportion=1.0)}
if not args.sample:
  c.resampling_time_range = (100.0, 100.0)
if not args.sample:
  c.rel_standing_envs = 0.0
  c.rel_heading_envs = 0.0
env = gym.make(task, cfg=cfg)
u = env.unwrapped
dev = u.device
obs, _ = env.reset()
pol = load_teacher(args.ckpt, obs["policy"].shape[1], u.action_manager.total_action_dim, dev)
term = u.command_manager.get_term("base_velocity")
C = torch.tensor(CMDS, device=dev).repeat_interleave(args.per, 0)
robot = u.scene["robot"]
acc = torch.zeros(n, 3, device=dev)
k = 0
fell = torch.zeros(n, dtype=torch.bool, device=dev)


def force():
    term.vel_command_b[:] = C
    term.is_heading_env[:] = False
    term.is_standing_env[:] = False
    if hasattr(term, "raw_vx"):
        term.raw_vx[:] = C[:, 0]


if args.sample:
    cnt = {}
    with torch.no_grad():
        for t in range(int(20.0 / u.step_dt)):
            obs, _, _, _, _ = env.step(pol(obs["policy"]))
            cm = u.command_manager.get_command("base_velocity")
            lin = cm[:, :2].norm(dim=1); w = cm[:, 2].abs()
            for name, m in [("stand", (lin < 0.1) & (w < 0.1)), ("spin", (lin < 0.1) & (w >= 0.1)),
                            ("spin<0.7", (lin < 0.1) & (w >= 0.1) & (w < 0.7)), ("lat", (cm[:, 0].abs() < 0.1) & (cm[:, 1].abs() >= 0.1))]:
                cnt[name] = cnt.get(name, 0) + float(m.float().mean())
    T = int(20.0 / u.step_dt)
    print("DIST " + " ".join(f"{k}={v / T:.3f}" for k, v in cnt.items()), flush=True)
    env.close(); app.close(); sys.exit(0)
force()
obs = u.observation_manager.compute()
with torch.no_grad():
    for t in range(int(8.0 / u.step_dt)):
        force()
        obs, _, te, tr, _ = env.step(pol(obs["policy"]))
        fell |= te
        if t * u.step_dt > 4.0:
            acc[:, :2] += robot.data.root_lin_vel_b[:, :2]
            acc[:, 2] += robot.data.root_ang_vel_b[:, 2]
            k += 1
acc /= max(k, 1)
for i, cm in enumerate(CMDS):
    s = slice(i * args.per, (i + 1) * args.per)
    m = acc[s].mean(0).tolist()
    print(f"DIAG cmd={cm} -> vx={m[0]:.3f} vy={m[1]:.3f} wz={m[2]:.3f} fell={fell[s].float().mean():.2f}", flush=True)
env.close()
app.close()
