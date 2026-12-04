"""阶段 C: 学生 (深度 CNN+GRU) 的循环 PPO 微调。

- actor = 蒸馏好的学生, 加可学习的动作噪声 std
- critic = 老师 checkpoint 里的 critic (特权观测, 同一个 'critic' 观测组) → 价值一开始就准
- 额外 BC 正则: λ·MSE(学生均值, 老师动作), λ 从 bc_start 线性降到 bc_end
- 保留辅助高度扫描重建损失, 防止感知表征退化
"""

import argparse
import os
import sys
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Unitree-G1-29dof-Depth-Distill")
parser.add_argument("--teacher", required=True)
parser.add_argument("--student", required=True)
parser.add_argument("--num_envs", type=int, default=2048)
parser.add_argument("--iters", type=int, default=4000)
parser.add_argument("--steps", type=int, default=24)
parser.add_argument("--lr", type=float, default=1e-4)
parser.add_argument("--init_std", type=float, default=0.2)
parser.add_argument("--epochs", type=int, default=4)
parser.add_argument("--minibatches", type=int, default=4)
parser.add_argument("--clip", type=float, default=0.2)
parser.add_argument("--gamma", type=float, default=0.99)
parser.add_argument("--lam", type=float, default=0.95)
parser.add_argument("--entropy", type=float, default=0.0)
parser.add_argument("--desired_kl", type=float, default=0.005)
parser.add_argument("--bc_start", type=float, default=1.0)
parser.add_argument("--bc_end", type=float, default=0.1)
parser.add_argument("--bc_iters", type=int, default=2000)
parser.add_argument("--aux_w", type=float, default=0.5)
parser.add_argument("--aux_near_w", type=float, default=1.0, help="脚下区域高度重建的相对权重")
parser.add_argument("--critic_warmup", type=int, default=50, help="前若干次迭代只更新 critic")
parser.add_argument("--clearance", type=float, default=None, help="覆盖摆动脚抬脚高度目标 (相对脚下地形, 默认 0.10)")
parser.add_argument("--stumble_w", type=float, default=None, help="覆盖踢台阶惩罚权重 (默认 -1)")
parser.add_argument("--governor", action="store_true", help="训练中用真值高度图做地形限速 (部署时用学生预测的高度图)")
parser.add_argument("--log_dir", default="logs/rlft")
parser.add_argument("--run_name", default="rlft")
parser.add_argument("--seed", type=int, default=3)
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
import torch.nn as nn  # noqa: E402
from datetime import datetime  # noqa: E402
from torch.utils.tensorboard import SummaryWriter  # noqa: E402

from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import unitree_rl_lab.tasks  # noqa: E402, F401
from student_model import DepthStudent, load_teacher, near_feet_weights  # noqa: E402


def load_critic(path, obs_dim, device, hidden=(512, 256, 128)):
    sd = torch.load(path, map_location=device)["model_state_dict"]
    layers, d = [], obs_dim
    for hd in hidden:
        layers += [nn.Linear(d, hd), nn.ELU()]
        d = hd
    layers.append(nn.Linear(d, 1))
    critic = nn.Sequential(*layers).to(device)
    critic.load_state_dict({k[len("critic."):]: v for k, v in sd.items() if k.startswith("critic.")})
    return critic


def speed_cap(scan):
    """地形限速规则 (与 diag_stairs.py / 部署共用): rough<=0.12m → 1.5 m/s, >=0.30m → 0.6 m/s, 中间线性。"""
    rough = scan.max(dim=1).values - scan.min(dim=1).values
    k = ((rough - 0.12) / (0.30 - 0.12)).clamp(0.0, 1.0)
    return 1.5 + (0.6 - 1.5) * k


def main():
    cfg = parse_env_cfg(args.task, device="cuda:0", num_envs=args.num_envs)
    cfg.seed = args.seed
    if args.clearance is not None:
        cfg.rewards.feet_clearance.params["target_height"] = args.clearance
        print(f"[rlft] feet_clearance target -> {args.clearance}", flush=True)
    if args.stumble_w is not None:
        cfg.rewards.feet_stumble.weight = args.stumble_w
        print(f"[rlft] feet_stumble weight -> {args.stumble_w}", flush=True)
    env = gym.make(args.task, cfg=cfg)
    u = env.unwrapped
    dev = u.device
    obs, _ = env.reset()
    if os.environ.get("G1_NARROW") == "1":
        from unitree_rl_lab.tasks.locomotion.robots.g1.depth import mdp_depth as dm
        m = dm.narrow_mask(u); r = u.scene["robot"]; c = u.command_manager.get_term("base_velocity")
        dy = (r.data.root_pos_w[m, 1] - u.scene.env_origins[m, 1]).abs()
        print(f"[rlft] narrow envs {int(m.sum())}/{u.num_envs} cols {sorted(set(u.scene.terrain.terrain_types[m].tolist()))} "
              f"spawn|dy|max {dy.max().item():.3f} vx [{c.vel_command_b[m,0].min().item():.2f},{c.vel_command_b[m,0].max().item():.2f}] "
              f"vy|max| {c.vel_command_b[m,1].abs().max().item():.2f} heading|max| {c.heading_target[m].abs().max().item():.2f} "
              f"| others heading|max| {c.heading_target[~m].abs().max().item():.2f}", flush=True)
    u.episode_length_buf = torch.randint_like(u.episode_length_buf, high=int(u.max_episode_length))
    n = u.num_envs
    T = args.steps

    ck = torch.load(args.student, map_location=dev)
    pd = ck["prop_dim"]
    scan_dim = obs["scan_target"].shape[1]
    student = DepthStudent(pd, ck["act_dim"], scan_dim, depth_hw=tuple(ck.get("depth_hw", (36, 64)))).to(dev)
    sd = ck["student"]
    if ck["scan_dim"] != scan_dim:
        # 辅助重建头输出维度变了 (例如加了远视距高度图): 只重新初始化它的最后一层
        last = [k for k in sd if k.startswith("scan_head.") and sd[k].shape[0] == ck["scan_dim"]]
        sd = {k: v for k, v in sd.items() if k not in last}
        print(f"[rlft] scan_dim {ck['scan_dim']} -> {scan_dim}, re-init {last}", flush=True)
    missing = student.load_state_dict(sd, strict=False)
    print(f"[rlft] load student: {missing}", flush=True)
    scan_w = near_feet_weights(scan_dim, args.aux_near_w, dev)
    log_std = nn.Parameter(torch.full((ck["act_dim"],), float(torch.log(torch.tensor(args.init_std))), device=dev))
    teacher = load_teacher(args.teacher, obs["policy"].shape[1], ck["act_dim"], dev)
    critic = load_critic(args.teacher, obs["critic"].shape[1], dev)

    opt_a = torch.optim.Adam(list(student.parameters()) + [log_std], lr=args.lr)
    opt_c = torch.optim.Adam(critic.parameters(), lr=args.lr)
    lr = args.lr

    log_dir = os.path.join(args.log_dir, datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + "_" + args.run_name)
    os.makedirs(log_dir, exist_ok=True)
    with open(os.path.join(log_dir, "args.txt"), "w") as f:
        f.write(" ".join(sys.argv))
    writer = SummaryWriter(log_dir)

    cmd_term = u.command_manager.get_term("base_velocity")
    orig_vx = cmd_term.vel_command_b[:, 0].clone()

    def apply_governor(done_mask):
        if not args.governor:
            return
        # 刚 reset 的环境: 指令已重新采样, 记下原始 vx
        if done_mask is not None and done_mask.any():
            orig_vx[done_mask] = cmd_term.vel_command_b[done_mask, 0]
        cap = speed_cap(torch.nan_to_num(obs["scan_target"]))
        if hasattr(cmd_term, "vx_cap"):  # v8: 指令内部限速 (指令会在回合中途重采样)
            cmd_term.vx_cap = cap
            return
        # 只限制前进速度; 后退/慢速指令不受影响
        cmd_term.vel_command_b[:, 0] = torch.where(orig_vx > 0, torch.minimum(orig_vx, cap), orig_vx)

    apply_governor(None)
    h = student.init_hidden(n, dev)
    ep_rew = torch.zeros(n, device=dev)
    ep_len = torch.zeros(n, device=dev)
    done_rews, done_lens, n_eps, n_falls = [], [], 0, 0

    S = obs["student"].shape[1]
    buf_so = torch.zeros(T, n, S, device=dev)
    buf_co = torch.zeros(T, n, obs["critic"].shape[1], device=dev)
    buf_scan = torch.zeros(T, n, obs["scan_target"].shape[1], device=dev)
    buf_ta = torch.zeros(T, n, ck["act_dim"], device=dev)
    buf_a = torch.zeros(T, n, ck["act_dim"], device=dev)
    buf_lp = torch.zeros(T, n, device=dev)
    buf_v = torch.zeros(T, n, device=dev)
    buf_r = torch.zeros(T, n, device=dev)
    buf_d = torch.zeros(T, n, device=dev)
    buf_mask = torch.ones(T, n, device=dev)  # 该步之前是否 reset (用于 GRU 隐状态清零)

    for it in range(args.iters):
        t0 = time.time()
        h0 = h.detach().clone()
        prev_done = torch.zeros(n, device=dev)
        with torch.no_grad():
            for t in range(T):
                so = torch.nan_to_num(obs["student"])
                co = torch.nan_to_num(obs["critic"])
                buf_mask[t] = 1.0 - prev_done
                h = h * buf_mask[t].view(1, n, 1)
                mu, _, h = student(so[:, :pd], so[:, pd:], h)
                std = log_std.exp()
                dist = torch.distributions.Normal(mu, std)
                a = dist.sample()
                buf_so[t], buf_co[t] = so, co
                buf_scan[t] = torch.nan_to_num(obs["scan_target"])
                buf_ta[t] = teacher(torch.nan_to_num(obs["policy"]))
                buf_a[t], buf_lp[t] = a, dist.log_prob(a).sum(-1)
                buf_v[t] = critic(co).squeeze(-1)
                obs, rew, term, trunc, extras = env.step(a)
                apply_governor((term | trunc))
                rew = torch.nan_to_num(rew)
                done = (term | trunc).float()
                # time-out bootstrap (与 rsl-rl 相同: 用该步之前的价值近似, 因为 obs 已是 reset 之后的)
                if trunc.any():
                    rew = rew + args.gamma * buf_v[t] * trunc.float() * (~term).float()
                buf_r[t], buf_d[t] = rew, done
                prev_done = done
                ep_rew += rew
                ep_len += 1
                if done.any():
                    idx = done.bool()
                    done_rews.append(ep_rew[idx].mean().item())
                    done_lens.append(ep_len[idx].mean().item())
                    n_eps += int(idx.sum())
                    n_falls += int((term & ~trunc).sum())
                    ep_rew[idx] = 0
                    ep_len[idx] = 0
            last_v = critic(torch.nan_to_num(obs["critic"])).squeeze(-1)
            h = h * (1.0 - prev_done).view(1, n, 1)
            # GAE
            adv = torch.zeros(T, n, device=dev)
            gae = torch.zeros(n, device=dev)
            for t in reversed(range(T)):
                nv = last_v if t == T - 1 else buf_v[t + 1]
                nd = buf_d[t]
                delta = buf_r[t] + args.gamma * nv * (1 - nd) - buf_v[t]
                gae = delta + args.gamma * args.lam * (1 - nd) * gae
                adv[t] = gae
            ret = adv + buf_v
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        bc_w = args.bc_start + (args.bc_end - args.bc_start) * min(1.0, it / max(1, args.bc_iters))
        env_perm = torch.randperm(n, device=dev)
        mb = n // args.minibatches
        stats = {"pg": 0.0, "v": 0.0, "bc": 0.0, "aux": 0.0, "kl": 0.0}
        for ep in range(args.epochs):
            for m in range(args.minibatches):
                ids = env_perm[m * mb:(m + 1) * mb]
                # critic
                v = critic(buf_co[:, ids]).squeeze(-1)
                vloss = torch.mean(torch.square(v - ret[:, ids]))
                opt_c.zero_grad()
                vloss.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                opt_c.step()
                stats["v"] += vloss.item()
                if it < args.critic_warmup:
                    continue
                # actor: 沿序列重跑 GRU
                hh = h0[:, ids]
                mus, scans = [], []
                for t in range(T):
                    hh = hh * buf_mask[t, ids].view(1, -1, 1)
                    so = buf_so[t, ids]
                    mu, sp, hh = student(so[:, :pd], so[:, pd:], hh)
                    mus.append(mu)
                    scans.append(sp)
                mu = torch.stack(mus)
                sp = torch.stack(scans)
                std = log_std.exp()
                dist = torch.distributions.Normal(mu, std)
                lp = dist.log_prob(buf_a[:, ids]).sum(-1)
                ratio = torch.exp(lp - buf_lp[:, ids])
                a_ = adv[:, ids]
                pg = -torch.mean(torch.min(ratio * a_, torch.clamp(ratio, 1 - args.clip, 1 + args.clip) * a_))
                bc = torch.mean(torch.square(mu - buf_ta[:, ids]))
                aux = torch.mean(scan_w * torch.square(sp - buf_scan[:, ids]))
                ent = dist.entropy().sum(-1).mean()
                loss = pg + bc_w * bc + args.aux_w * aux - args.entropy * ent
                opt_a.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(list(student.parameters()) + [log_std], 1.0)
                opt_a.step()
                with torch.no_grad():
                    kl = torch.mean(buf_lp[:, ids] - lp).abs().item()
                # 自适应学习率
                if kl > args.desired_kl * 2.0:
                    lr = max(1e-5, lr / 1.5)
                elif kl < args.desired_kl / 2.0:
                    lr = min(args.lr * 3, lr * 1.5)
                for g in opt_a.param_groups:
                    g["lr"] = lr
                stats["pg"] += pg.item()
                stats["bc"] += bc.item()
                stats["aux"] += aux.item()
                stats["kl"] += kl
        k = args.epochs * args.minibatches
        dt = time.time() - t0
        if it % 10 == 0:
            mr = sum(done_rews) / max(1, len(done_rews))
            ml = sum(done_lens) / max(1, len(done_lens))
            fr = n_falls / max(1, n_eps)
            lvl = float(u.scene.terrain.terrain_levels.float().mean())
            for key, val in stats.items():
                writer.add_scalar(f"loss/{key}", val / k, it)
            writer.add_scalar("train/ep_reward", mr, it)
            writer.add_scalar("train/ep_len", ml, it)
            writer.add_scalar("train/fall_rate", fr, it)
            writer.add_scalar("train/terrain_level", lvl, it)
            writer.add_scalar("train/std", log_std.exp().mean().item(), it)
            writer.add_scalar("train/lr", lr, it)
            print(
                f"[rlft] it {it} rew {mr:.2f} len {ml:.0f} fall {fr:.3f} terrain {lvl:.2f} std {log_std.exp().mean():.3f} "
                f"bc {stats['bc'] / k:.4f} v {stats['v'] / k:.4f} kl {stats['kl'] / k:.4f} lr {lr:.1e} bc_w {bc_w:.2f} "
                f"({n * T / dt:.0f} steps/s)",
                flush=True,
            )
            done_rews, done_lens, n_eps, n_falls = [], [], 0, 0
        if it % 250 == 0 or it == args.iters - 1:
            torch.save({"student": student.state_dict(), "log_std": log_std.detach(), "critic": critic.state_dict(),
                        "iter": it, "prop_dim": pd, "act_dim": ck["act_dim"], "scan_dim": scan_dim, "depth_hw": tuple(ck.get("depth_hw", (36, 64)))},
                       os.path.join(log_dir, f"student_{it}.pt"))
    env.close()


if __name__ == "__main__":
    main()
    app.close()
