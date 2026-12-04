"""在 Isaac 里用学生走路, 存 '纯地形' vs '加自遮挡' 深度图对比, 检查前臂投影位置。"""
import argparse, os, sys
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser(); p.add_argument("--student", required=True); p.add_argument("--out", default="occ_isaac.png")
AppLauncher.add_app_launcher_args(p); a = p.parse_args()
import torch as _t
os.environ["G1_DEPTH_RES"] = "x".join(str(v) for v in _t.load(a.student, map_location="cpu").get("depth_hw", (36, 64)))
app = AppLauncher(a).app
import gymnasium as gym, numpy as np, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from isaaclab_tasks.utils import parse_env_cfg
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import unitree_rl_lab.tasks  # noqa
from student_model import build_student
from unitree_rl_lab.tasks.locomotion.robots.g1.depth import mdp_depth as dm
t = "Unitree-G1-29dof-Depth-Distill"
cfg = parse_env_cfg(t, device="cuda:0", num_envs=8); cfg.scene.terrain.max_init_terrain_level = 0
env = gym.make(t, cfg=cfg); u = env.unwrapped; obs, _ = env.reset()
ck = torch.load(a.student, map_location=u.device); pol = build_student(ck, u.device).eval(); hid = pol.init_hidden(8, u.device); pd = ck["prop_dim"]
frames = []
with torch.no_grad():
    for k in range(150):
        so = obs["student"]; act, _, hid = pol(so[:, :pd], so[:, pd:], hid)
        obs, *_ = env.step(act)
        if k in (60, 80, 100, 120, 140):
            d = u.scene.sensors["depth_camera"].data.output["distance_to_image_plane"].squeeze(-1)
            d = torch.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)
            occ = dm.add_self_occlusion(u, d)
            frames.append((k, d[0].cpu().numpy(), occ[0].cpu().numpy()))
f, ax = plt.subplots(3, len(frames), figsize=(3 * len(frames), 4.6))
for j, (k, d0, d1) in enumerate(frames):
    ax[0, j].imshow(np.clip(d0, 0.3, 3), vmin=0.3, vmax=3); ax[0, j].set_title(f"t={k*0.02:.1f}s terrain", fontsize=8)
    ax[1, j].imshow(np.clip(d1, 0.3, 3), vmin=0.3, vmax=3); ax[1, j].set_title("with forearms", fontsize=8)
    m = np.abs(d1 - d0) > 0.05; ax[2, j].imshow(m, cmap="gray"); ax[2, j].set_title(f"occluded {m.mean()*100:.1f}%", fontsize=8)
    [x.axis("off") for x in ax[:, j]]
plt.tight_layout(); plt.savefig(a.out, dpi=100); print("[occ] saved", a.out, flush=True)
env.close(); app.close()
