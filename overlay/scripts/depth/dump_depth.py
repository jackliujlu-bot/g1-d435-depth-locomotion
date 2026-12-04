"""检查仿真 D435 深度图: 存 干净 / 加噪 两组图 + 观测维度。"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--steps", type=int, default=40)
parser.add_argument("--out", default="depth_check.png")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import unitree_rl_lab.tasks  # noqa: E402, F401
from unitree_rl_lab.tasks.locomotion.robots.g1.depth.mdp_depth import DepthParams, preprocess_depth  # noqa: E402

task = "Unitree-G1-29dof-Depth-Distill"
cfg = parse_env_cfg(task, device="cuda:0", num_envs=args.num_envs)
cfg.scene.terrain.max_init_terrain_level = 9
env = gym.make(task, cfg=cfg)
u = env.unwrapped
obs, _ = env.reset()
for k, v in obs.items():
    print(f"[dump] obs group {k}: {tuple(v.shape)}")
act = torch.zeros(u.num_envs, u.action_manager.total_action_dim, device=u.device)
for _ in range(args.steps):
    obs, *_ = env.step(act)
H, W = DepthParams.height, DepthParams.width
cam = u.scene.sensors["depth_camera"]
raw = cam.data.output["distance_to_image_plane"].squeeze(-1)
clean = preprocess_depth(raw).cpu().numpy()
noisy = obs["student"][:, -H * W :].view(-1, H, W).cpu().numpy()
r = raw.cpu().numpy()
print(f"[dump] raw depth: min {np.nanmin(r):.2f} max {np.nanmax(r):.2f} zero-frac {(r <= 0).mean():.3f}")
print(f"[dump] camera pos_w[0] {cam.data.pos_w[0].tolist()}  root {u.scene['robot'].data.root_pos_w[0].tolist()}")
k = min(8, u.num_envs)
fig, ax = plt.subplots(2, k, figsize=(2.4 * k, 3.4))
for i in range(k):
    ax[0, i].imshow(clean[i], cmap="viridis", vmin=-0.5, vmax=0.5)
    ax[1, i].imshow(noisy[i], cmap="viridis", vmin=-0.5, vmax=0.5)
    ax[0, i].set_title(f"env{i} lvl{int(u.scene.terrain.terrain_levels[i])}", fontsize=7)
    for a in ax[:, i]:
        a.axis("off")
ax[0, 0].text(-8, 18, "clean", rotation=90, fontsize=8)
ax[1, 0].text(-8, 18, "noisy", rotation=90, fontsize=8)
plt.tight_layout()
plt.savefig(args.out, dpi=130)
print(f"[dump] saved {args.out}")
env.close()
app.close()
