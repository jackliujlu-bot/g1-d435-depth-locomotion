"""检查新地形: 画俯视高度图 + 在 Isaac 里确认窄楼梯地块的出生点/指令。"""
import argparse, os, sys
os.environ["G1_NARROW"] = "1"
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser(); p.add_argument("--num_envs", type=int, default=256); p.add_argument("--out", default="/tmp/narrow_check.png")
AppLauncher.add_app_launcher_args(p); args = p.parse_args(); args.headless = True
app = AppLauncher(args).app
import gymnasium as gym, numpy as np, torch, math
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import unitree_rl_lab.tasks  # noqa
from unitree_rl_lab.tasks.locomotion.robots.g1.depth.narrow_stairs import narrow_stairs_terrain, NarrowStairsTerrainCfg, mats_terrain, MatsTerrainCfg
from unitree_rl_lab.tasks.locomotion.robots.g1.depth import mdp_depth as dm
from isaaclab_tasks.utils import parse_env_cfg

fig, axs = plt.subplots(2, 3, figsize=(15, 9))
for ax, (fn, c, d) in zip(axs.flat, [(narrow_stairs_terrain, NarrowStairsTerrainCfg(size=(8, 8)), d) for d in (0.2, 0.6, 0.9)] + [(mats_terrain, MatsTerrainCfg(size=(8, 8)), d) for d in (0.2, 0.6, 0.9)]):
    np.random.seed(int(d * 100))
    meshes, origin = fn(d, c)
    polys, zs = [], []
    for m in meshes:
        top = m.vertices[:, 2].max()
        f = m.faces[np.all(np.isclose(m.vertices[m.faces][:, :, 2], top), axis=1)]
        for tri in f:
            polys.append(m.vertices[tri][:, :2]); zs.append(top)
    o = np.argsort(zs)
    pc = PolyCollection([polys[i] for i in o], array=np.array(zs)[o], cmap="viridis", edgecolors="none")
    ax.add_collection(pc); ax.set_xlim(0, 8); ax.set_ylim(0, 8); ax.set_aspect("equal")
    ax.plot(origin[0], origin[1], "r*", ms=14); fig.colorbar(pc, ax=ax, label="z (m)")
    ax.set_title(f"{fn.__name__.split(chr(95))[0]} difficulty={d}")
plt.tight_layout(); plt.savefig(args.out, dpi=80); print("[check] saved", args.out)

cfg = parse_env_cfg("Unitree-G1-29dof-Depth-Distill", device="cuda:0", num_envs=args.num_envs)
print("[check] sub_terrains:", {k: v.proportion for k, v in cfg.scene.terrain.terrain_generator.sub_terrains.items()})
import traceback
try:
  env = gym.make("Unitree-G1-29dof-Depth-Distill", cfg=cfg);   u = env.unwrapped
  obs, _ = env.reset()
except Exception:
  traceback.print_exc(); sys.stdout.flush(); raise
m = dm.narrow_mask(u); r = u.scene["robot"]; cmd = u.command_manager.get_term("base_velocity")
print(f"[check] narrow envs {int(m.sum())}/{u.num_envs}, cols={sorted(set(u.scene.terrain.terrain_types[m].tolist()))}")
dy = (r.data.root_pos_w[m, 1] - u.scene.env_origins[m, 1]).abs()
dx = (r.data.root_pos_w[m, 0] - u.scene.env_origins[m, 0])
print(f"[check] narrow spawn |dy| max {dy.max():.3f}, dx range [{dx.min():.2f},{dx.max():.2f}]")
print(f"[check] narrow cmd vx [{cmd.vel_command_b[m,0].min():.2f},{cmd.vel_command_b[m,0].max():.2f}] vy max {cmd.vel_command_b[m,1].abs().max():.2f} heading max {cmd.heading_target[m].abs().max():.2f}")
print(f"[check] other cmd vx [{cmd.vel_command_b[~m,0].min():.2f},{cmd.vel_command_b[~m,0].max():.2f}] heading max {cmd.heading_target[~m].abs().max():.2f}")
for _ in range(30):
    obs, *_ = env.step(torch.zeros(u.num_envs, u.action_manager.total_action_dim, device=u.device))
print("[check] stepped 30 OK, nan obs:", int(torch.isnan(obs["student"]).any()))
env.close(); app.close()
