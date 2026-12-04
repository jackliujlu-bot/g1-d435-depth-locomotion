"""DAgger 蒸馏: 老师(真值高度扫描 MLP) → 学生(D435 深度图 + 本体 → CNN + GRU)。

学生执行动作 (前期以概率 beta 混用老师动作), 老师在同一状态给标准答案。
损失 = 动作 MSE + aux_w × 高度扫描重建 MSE。
"""

import argparse
import os
import sys
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Unitree-G1-29dof-Depth-Distill")
parser.add_argument("--teacher", required=True, help="老师 model_*.pt")
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--iters", type=int, default=8000)
parser.add_argument("--steps", type=int, default=24, help="每次迭代的 rollout 长度 (= BPTT 长度)")
parser.add_argument("--lr", type=float, default=5e-4)
parser.add_argument("--aux_w", type=float, default=0.5)
parser.add_argument("--aux_near_w", type=float, default=1.0, help="脚下区域 (相机盲区) 高度重建的相对权重")
parser.add_argument("--beta_iters", type=int, default=500, help="beta 从 1 线性退火到 0 的迭代数")
parser.add_argument("--resume", default=None)
parser.add_argument("--init", default=None, help="只加载学生权重 (不加载优化器/迭代数)")
parser.add_argument("--log_dir", default="logs/distill")
parser.add_argument("--run_name", default="student")
parser.add_argument("--seed", type=int, default=1)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from datetime import datetime  # noqa: E402
from torch.utils.tensorboard import SummaryWriter  # noqa: E402

from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import unitree_rl_lab.tasks  # noqa: E402, F401
from student_model import DepthStudent, load_teacher, near_feet_weights  # noqa: E402
from unitree_rl_lab.tasks.locomotion.robots.g1.depth.mdp_depth import DepthParams  # noqa: E402


def main():
    env_cfg = parse_env_cfg(args.task, device="cuda:0", num_envs=args.num_envs)
    env_cfg.seed = args.seed
    env = gym.make(args.task, cfg=env_cfg)
    uenv = env.unwrapped
    dev = uenv.device

    obs, _ = env.reset()
    uenv.episode_length_buf = torch.randint_like(uenv.episode_length_buf, high=int(uenv.max_episode_length))
    t_dim = obs["policy"].shape[1]
    s_dim = obs["student"].shape[1]
    depth_dim = DepthParams.height * DepthParams.width
    prop_dim = s_dim - depth_dim
    scan_dim = obs["scan_target"].shape[1]
    act_dim = uenv.action_manager.total_action_dim
    print(f"[distill] teacher_obs={t_dim} student_obs={s_dim} (prop {prop_dim} + depth {depth_dim}) scan={scan_dim} act={act_dim}")

    teacher = load_teacher(args.teacher, t_dim, act_dim, dev)
    depth_hw = (DepthParams.height, DepthParams.width)
    student = DepthStudent(prop_dim, act_dim, scan_dim, depth_hw=depth_hw).to(dev)
    scan_w = near_feet_weights(scan_dim, args.aux_near_w, dev)
    print(f"[distill] depth_hw={depth_hw} aux_near_w={args.aux_near_w}", flush=True)
    opt = torch.optim.Adam(student.parameters(), lr=args.lr)
    it0 = 0
    if args.init:
        student.load_state_dict(torch.load(args.init, map_location=dev)["student"])
        print(f"[distill] init weights from {args.init}", flush=True)
    if args.resume:
        ck = torch.load(args.resume, map_location=dev)
        student.load_state_dict(ck["student"])
        opt.load_state_dict(ck["opt"])
        it0 = ck["iter"] + 1

    log_dir = os.path.join(args.log_dir, datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + "_" + args.run_name)
    os.makedirs(log_dir, exist_ok=True)
    with open(os.path.join(log_dir, "args.txt"), "w") as f:
        f.write(" ".join(sys.argv))
    writer = SummaryWriter(log_dir)

    n = uenv.num_envs
    h = student.init_hidden(n, dev)
    ep_len_acc, ep_cnt, fall_cnt = 0.0, 0, 0

    for it in range(it0, args.iters):
        t0 = time.time()
        beta = max(0.0, 1.0 - it / max(1, args.beta_iters))
        use_teacher = (torch.rand(n, 1, device=dev) < beta).float()
        h = h.detach()
        loss_a, loss_s = 0.0, 0.0
        for _ in range(args.steps):
            so = torch.nan_to_num(obs["student"])
            with torch.no_grad():
                a_t = teacher(torch.nan_to_num(obs["policy"]))
            a_s, scan_pred, h = student(so[:, :prop_dim], so[:, prop_dim:], h)
            loss_a = loss_a + torch.mean(torch.square(a_s - a_t))
            loss_s = loss_s + torch.mean(scan_w * torch.square(scan_pred - torch.nan_to_num(obs["scan_target"])))
            act = use_teacher * a_t + (1 - use_teacher) * a_s.detach()
            obs, rew, term, trunc, extras = env.step(act)
            done = term | trunc
            if done.any():
                ep_cnt += int(done.sum())
                fall_cnt += int((term & ~trunc).sum())
                h = h * (~done).float().view(1, n, 1)
        loss_a = loss_a / args.steps
        loss_s = loss_s / args.steps
        loss = loss_a + args.aux_w * loss_s
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()

        dt = time.time() - t0
        if it % 10 == 0:
            lvl = float(uenv.scene.terrain.terrain_levels.float().mean())
            fall_rate = fall_cnt / max(1, ep_cnt)
            writer.add_scalar("loss/action", loss_a.item(), it)
            writer.add_scalar("loss/scan", loss_s.item(), it)
            writer.add_scalar("train/beta", beta, it)
            writer.add_scalar("train/terrain_level", lvl, it)
            writer.add_scalar("train/fall_rate", fall_rate, it)
            writer.add_scalar("perf/steps_per_s", n * args.steps / dt, it)
            print(
                f"[distill] it {it} loss_a {loss_a.item():.4f} loss_scan {loss_s.item():.4f} beta {beta:.2f} "
                f"terrain {lvl:.2f} fall {fall_rate:.3f} ({n * args.steps / dt:.0f} steps/s)",
                flush=True,
            )
            ep_cnt, fall_cnt = 0, 0
        if it % 250 == 0 or it == args.iters - 1:
            torch.save({"student": student.state_dict(), "opt": opt.state_dict(), "iter": it,
                        "prop_dim": prop_dim, "act_dim": act_dim, "scan_dim": scan_dim, "depth_hw": depth_hw},
                       os.path.join(log_dir, f"student_{it}.pt"))
    env.close()


if __name__ == "__main__":
    main()
    app.close()
