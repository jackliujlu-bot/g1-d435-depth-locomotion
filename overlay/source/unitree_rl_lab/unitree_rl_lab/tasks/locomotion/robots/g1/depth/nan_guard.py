"""PhysX 偶尔让个别环境变 NaN, 一个 NaN 观测就能毁掉整次 PPO 更新。异常环境: 观测/奖励清零并立即重置。"""
import torch


class NanGuardVecEnvWrapper:
    def __init__(self, env):
        self.env = env
        self.num_caught = 0

    def __getattr__(self, name):
        return getattr(self.env, name)

    def _clean(self, obs):
        bad = None
        for k in obs.keys():
            t = obs[k]
            b = ~torch.isfinite(t).all(dim=-1)
            # PhysX 爆炸时数值可能仍是有限的大数 (速度 1e4 ...), 同样视为异常
            b = b | (t.abs() > 1e3).any(dim=-1)
            bad = b if bad is None else (bad | b)
            obs[k] = torch.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0)
        return obs, bad

    def get_observations(self):
        obs = self.env.get_observations()
        obs, _ = self._clean(obs)
        return obs

    def step(self, actions):
        actions = torch.nan_to_num(actions, nan=0.0, posinf=0.0, neginf=0.0)
        obs, rew, dones, extras = self.env.step(actions)
        obs, bad = self._clean(obs)
        # 正常每步奖励 |r| < ~2 (已乘 dt); 爆炸环境的 L1/L2 惩罚可达 1e6+, 会毁掉价值函数
        bad = bad | ~torch.isfinite(rew) | (rew.abs() > 20.0)
        if bad.any():
            ids = bad.nonzero(as_tuple=False).squeeze(-1)
            self.num_caught += len(ids)
            print(f"[nan_guard] reset {len(ids)} envs (total {self.num_caught})", flush=True)
            self.env.unwrapped._reset_idx(ids)
            for k in obs.keys():
                obs[k][ids] = 0.0
            rew = torch.where(bad, torch.zeros_like(rew), rew)
            dones = dones.clone()
            dones[ids] = 1
        return obs, rew, dones, extras
