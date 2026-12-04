"""学生网络 (深度 CNN + 本体 MLP → GRU → 动作 / 高度扫描重建) 与老师加载。"""

import torch
import torch.nn as nn

DEPTH_H, DEPTH_W = 36, 64


class DepthEncoder(nn.Module):
    def __init__(self, out_dim=64, hw=(DEPTH_H, DEPTH_W)):
        super().__init__()
        self.hw = tuple(hw)
        self.pool = nn.AdaptiveAvgPool2d((5, 8))  # 任意分辨率 → 5x8 (36x64 时为恒等)
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 5, stride=2, padding=2), nn.ELU(),   # 18x32
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ELU(),  # 9x16
            nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ELU(),  # 5x8
            nn.Flatten(),
            nn.Linear(32 * 5 * 8, out_dim), nn.ELU(),
        )

    def forward(self, d):
        x = self.net[:6](d.view(-1, 1, self.hw[0], self.hw[1]))
        if x.shape[-2:] != (5, 8):
            x = self.pool(x)
        return self.net[6:](x)


class DepthStudent(nn.Module):
    def __init__(self, prop_dim, act_dim, scan_dim, hidden=256, depth_hw=(DEPTH_H, DEPTH_W)):
        super().__init__()
        self.hidden = hidden
        self.depth_hw = tuple(depth_hw)
        self.enc = DepthEncoder(64, depth_hw)
        self.prop = nn.Sequential(nn.Linear(prop_dim, 128), nn.ELU())
        self.gru = nn.GRU(64 + 128, hidden, num_layers=1)
        self.act_head = nn.Sequential(nn.Linear(hidden + 128, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(), nn.Linear(128, act_dim))
        self.scan_head = nn.Sequential(nn.Linear(hidden, 256), nn.ELU(), nn.Linear(256, scan_dim))

    def init_hidden(self, n, device):
        return torch.zeros(1, n, self.hidden, device=device)

    def forward(self, prop, depth, h):
        """单步: prop (N,P), depth (N,H*W), h (1,N,hid) → action, scan_pred, h'"""
        p = self.prop(prop)
        z = torch.cat([self.enc(depth), p], dim=-1)
        y, h = self.gru(z.unsqueeze(0), h)
        y = y.squeeze(0)
        return self.act_head(torch.cat([y, p], dim=-1)), self.scan_head(y), h


def load_teacher(path, obs_dim, act_dim, device, hidden=(512, 256, 128)):
    """从 rsl-rl checkpoint 重建老师 actor (MLP, ELU)。"""
    sd = torch.load(path, map_location=device)["model_state_dict"]
    layers, d = [], obs_dim
    for hd in hidden:
        layers += [nn.Linear(d, hd), nn.ELU()]
        d = hd
    layers.append(nn.Linear(d, act_dim))
    actor = nn.Sequential(*layers).to(device)
    actor.load_state_dict({k[len("actor."):]: v for k, v in sd.items() if k.startswith("actor.")})
    actor.eval()
    for p in actor.parameters():
        p.requires_grad_(False)
    return actor


class StudentExport(nn.Module):
    """ONNX 导出用: 输入 (obs, h) → 输出 (action, h', scan_pred)。"""

    def __init__(self, student, prop_dim):
        super().__init__()
        self.s = student
        self.prop_dim = prop_dim

    def forward(self, obs, h):
        a, scan, h2 = self.s(obs[:, : self.prop_dim], obs[:, self.prop_dim :], h)
        return a, h2, scan


def build_student(ck, device="cpu"):
    """从 checkpoint 字典重建学生 (兼容旧 ckpt: 无 depth_hw 时默认 36x64)。"""
    st = DepthStudent(ck["prop_dim"], ck["act_dim"], ck["scan_dim"], depth_hw=tuple(ck.get("depth_hw", (DEPTH_H, DEPTH_W)))).to(device)
    st.load_state_dict(ck["student"])
    return st


def near_feet_weights(scan_dim, w_near=3.0, device="cpu"):
    """辅助重建损失权重: 187 维高度图里 pelvis 附近 x∈[-0.3,0.4] (脚下/脚前, 相机盲区) 的点加权。
    网格: x∈[-0.6,1.0] 17 列 (x 变化最快), y 11 行; 之后的远视距点权重 1。"""
    w = torch.ones(scan_dim, device=device)
    for iy in range(11):
        for ix in range(17):
            x = -0.6 + 0.1 * ix
            if -0.3 - 1e-6 <= x <= 0.4 + 1e-6:
                w[iy * 17 + ix] = w_near
    return w / w.mean()
