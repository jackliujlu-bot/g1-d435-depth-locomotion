"""检查脚下地形射线: 脚底高度、脚下地面、pelvis 下地面。"""
from isaaclab.app import AppLauncher
import argparse
p = argparse.ArgumentParser(); AppLauncher.add_app_launcher_args(p); a = p.parse_args()
app = AppLauncher(a).app
import gymnasium as gym, torch
from isaaclab_tasks.utils import parse_env_cfg
import unitree_rl_lab.tasks  # noqa
from unitree_rl_lab.tasks.locomotion.robots.g1.depth import mdp_depth as dm
t = "Unitree-G1-29dof-Depth-Teacher"
cfg = parse_env_cfg(t, device="cuda:0", num_envs=8); cfg.scene.terrain.max_init_terrain_level = 9
env = gym.make(t, cfg=cfg); u = env.unwrapped; env.reset()
r = u.scene["robot"]; ids = r.find_bodies(".*_ankle_roll_link")[0]
for s in range(30):
    env.step(torch.zeros(8, 29, device=u.device))
    if s in (0, 10, 29):
        fz = r.data.body_pos_w[:, ids, 2]; gz = dm.ground_z_under_feet(u); pz = dm.ground_z_under_pelvis(u)
        print(f"CHECK step{s} foot_z={fz[:4].tolist()} ground_feet={gz[:4].tolist()} pelvis_ground={pz[:4].tolist()} root_z={r.data.root_pos_w[:4,2].tolist()}", flush=True)
        print("CHECK raw left hits", u.scene.sensors["left_foot_scanner"].data.ray_hits_w[:4, 0].tolist(), flush=True)
env.close(); app.close()
