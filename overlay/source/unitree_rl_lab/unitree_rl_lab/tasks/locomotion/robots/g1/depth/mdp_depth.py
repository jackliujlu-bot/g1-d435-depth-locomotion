"""G1 端到端深度感知: 自定义观测 / 奖励 / 终止项。"""

from __future__ import annotations

import math
import os
import torch
import torch.nn.functional as F
from typing import TYPE_CHECKING

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse, wrap_to_pi

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

FOOT_SOLE_OFFSET = 0.035  # ankle_roll_link 原点到脚底的高度 (近似)


# --------------------------------------------------------------------------------------
# 地面高度工具
# --------------------------------------------------------------------------------------
def _hits_z(env, sensor_name: str, fallback: torch.Tensor) -> torch.Tensor:
    s = env.scene.sensors[sensor_name]
    z = s.data.ray_hits_w[..., 2]
    bad = ~torch.isfinite(z)
    if bad.any():
        z = torch.where(bad, fallback.unsqueeze(-1).expand_as(z) if fallback.dim() == 1 else fallback, z)
    return z


def ground_z_under_pelvis(env: ManagerBasedRLEnv) -> torch.Tensor:
    s = env.scene.sensors["height_scanner"]
    if not hasattr(env, "_depth_center_ray"):
        env._depth_center_ray = int(torch.argmin(torch.norm(s.ray_starts[0, :, :2], dim=-1)).item())
    root_z = env.scene["robot"].data.root_pos_w[:, 2]
    z = _hits_z(env, "height_scanner", root_z - 0.78)
    return z[:, env._depth_center_ray]


def ground_z_under_feet(env: ManagerBasedRLEnv) -> torch.Tensor:
    root_z = env.scene["robot"].data.root_pos_w[:, 2] - 0.78
    zl = _hits_z(env, "left_foot_scanner", root_z)[:, 0]
    zr = _hits_z(env, "right_foot_scanner", root_z)[:, 0]
    return torch.stack([zl, zr], dim=1)


# --------------------------------------------------------------------------------------
# 观测
# --------------------------------------------------------------------------------------
def height_scan_rel(env: ManagerBasedRLEnv, offset: float = 0.78, sensor_name: str = "height_scanner") -> torch.Tensor:
    """pelvis_z - 地面z - offset, 平地≈0, 裁剪到 ±1。"""
    root_z = env.scene["robot"].data.root_pos_w[:, 2]
    z = _hits_z(env, sensor_name, root_z - offset)
    return (root_z.unsqueeze(1) - z - offset).clamp(-1.0, 1.0)


class DepthParams:
    """深度图预处理参数 —— 真机预处理必须用同一组值。"""

    near = 0.3
    far = 3.0
    # 分辨率可用环境变量覆盖, 例如 G1_DEPTH_RES=54x96 (训练/部署必须一致)
    height, width = (int(v) for v in os.environ.get("G1_DEPTH_RES", "36x64").split("x"))


def preprocess_depth(d: torch.Tensor) -> torch.Tensor:
    """真机/仿真共用: 无效(0/nan/inf/过近) → far, 裁剪, 归一化到 [-0.5, 0.5]。 d: (N,H,W) 米。"""
    p = DepthParams
    d = torch.nan_to_num(d, nan=p.far, posinf=p.far, neginf=p.far)
    d = torch.where(d < p.near, torch.full_like(d, p.far), d)
    d = d.clamp(p.near, p.far)
    return (d - p.near) / (p.far - p.near) - 0.5


def _depth_state(env, n, h, w, device):
    st = getattr(env, "_depth_noise_state", None)
    if st is None:
        st = {
            "buf": torch.zeros(8, n, h, w, device=device),  # 处理后帧的环形缓冲
            "ptr": 0,
            "delay": torch.randint(0, 4, (n,), device=device),
            "theta": torch.zeros(n, 3, device=device),  # 每回合固定的外参扰动 (dy像素, dx像素, roll rad)
            "last_ep": torch.zeros(n, dtype=torch.long, device=device),
        }
        env._depth_noise_state = st
    return st


def depth_image(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("depth_camera"),
    noise: bool = True,
    dist_noise_k: float = 0.002,
    edge_hole_prob: float = 0.4,
    num_patches: int = 4,
    max_delay: int = 3,
    drop_prob: float = 0.02,
    pitch_px: float = 1.3,
    roll_rad: float = 0.035,
    blur_prob: float = 0.3,
    self_occlusion: bool = bool(int(os.environ.get("G1_SELF_OCC", "0"))),
) -> torch.Tensor:
    """D435 深度图 (64x36) + 真机噪声模型, 展平输出 (N, H*W)。"""
    cam = env.scene.sensors[sensor_cfg.name]
    d = cam.data.output["distance_to_image_plane"].squeeze(-1)  # (N,H,W)
    n, h, w = d.shape
    dev = d.device
    if self_occlusion:
        d = add_self_occlusion(env, torch.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0))
    if not noise:
        return preprocess_depth(d).reshape(n, -1)

    st = _depth_state(env, n, h, w, dev)
    # 新回合 → 重采样延迟和外参扰动
    new_ep = env.episode_length_buf <= 1
    if new_ep.any():
        k = int(new_ep.sum())
        st["delay"][new_ep] = torch.randint(0, max_delay + 1, (k,), device=dev)
        st["theta"][new_ep, 0] = (torch.rand(k, device=dev) * 2 - 1) * (4.5 if V8 else pitch_px)  # v8: ±5° 安装角误差 (真机实测偏 4-6°)
        st["theta"][new_ep, 1] = (torch.rand(k, device=dev) * 2 - 1) * 0.5
        st["theta"][new_ep, 2] = (torch.rand(k, device=dev) * 2 - 1) * roll_rad

    d = torch.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0).clone()
    valid = d > 0
    # 1) 距离平方噪声
    d = d + torch.randn_like(d) * dist_noise_k * d * d
    # 2) 台阶边缘空洞
    gx = torch.zeros_like(d)
    gy = torch.zeros_like(d)
    gx[:, :, 1:] = (d[:, :, 1:] - d[:, :, :-1]).abs()
    gy[:, 1:, :] = (d[:, 1:, :] - d[:, :-1, :]).abs()
    edge = (torch.maximum(gx, gy) > 0.12) & (torch.rand_like(d) < edge_hole_prob)
    d[edge] = 0.0
    # 3) 随机块状空洞
    ys = torch.arange(h, device=dev).view(1, 1, h, 1)
    xs = torch.arange(w, device=dev).view(1, 1, 1, w)
    cy = torch.randint(0, h, (n, num_patches, 1, 1), device=dev)
    cx = torch.randint(0, w, (n, num_patches, 1, 1), device=dev)
    ry = torch.randint(1, 5, (n, num_patches, 1, 1), device=dev)
    rx = torch.randint(1, 5, (n, num_patches, 1, 1), device=dev)
    on = torch.rand(n, num_patches, 1, 1, device=dev) < 0.5
    patch = ((ys - cy).abs() <= ry) & ((xs - cx).abs() <= rx) & on
    d[patch.any(dim=1)] = 0.0
    d[~valid] = 0.0
    if V8:
        d = _d435_artifacts(st, d, new_ep)
    # 4) 预处理 (与真机共用)
    x = preprocess_depth(d)
    # 5) 随机模糊
    blur = torch.rand(n, device=dev) < blur_prob
    if blur.any():
        xb = F.avg_pool2d(x[blur].unsqueeze(1), 3, stride=1, padding=1, count_include_pad=False).squeeze(1)
        x[blur] = xb
    # 6) 外参扰动 (每回合固定的小平移 + roll), grid_sample
    th = st["theta"]
    c, s = torch.cos(th[:, 2]), torch.sin(th[:, 2])
    aff = torch.zeros(n, 2, 3, device=dev)
    aff[:, 0, 0] = c
    aff[:, 0, 1] = -s * h / w
    aff[:, 1, 0] = s * w / h
    aff[:, 1, 1] = c
    aff[:, 0, 2] = th[:, 1] * 2.0 / w
    aff[:, 1, 2] = th[:, 0] * 2.0 / h
    grid = F.affine_grid(aff, (n, 1, h, w), align_corners=False)
    x = F.grid_sample(x.unsqueeze(1), grid, mode="nearest", padding_mode="border", align_corners=False).squeeze(1)
    # 7) 延迟 + 掉帧
    st["ptr"] = (st["ptr"] + 1) % st["buf"].shape[0]
    drop = torch.rand(n, device=dev) < drop_prob
    prev = st["buf"][(st["ptr"] - 1) % st["buf"].shape[0]]
    st["buf"][st["ptr"]] = torch.where(drop.view(n, 1, 1), prev, x)
    # 新回合的环境: 用当前帧填满缓冲, 避免读到上一回合
    if new_ep.any():
        st["buf"][:, new_ep] = st["buf"][st["ptr"], new_ep].unsqueeze(0)
    idx = (st["ptr"] - st["delay"]) % st["buf"].shape[0]
    out = st["buf"][idx, torch.arange(n, device=dev)]
    if V8:
        # 8) 相机掉线/卡顿: 偶发 0.3-1.2s 沿用旧帧 (真机看门狗行为), 逼策略短时间盲走也不摔
        bl = st.setdefault("black", torch.zeros(n, dtype=torch.long, device=dev))
        fr = st.setdefault("frozen", torch.zeros_like(out))
        bl[new_ep] = 0
        start = (bl == 0) & (torch.rand(n, device=dev) < 0.003)
        if start.any():
            bl[start] = torch.randint(15, 60, (int(start.sum()),), device=dev)
            fr[start] = out[start]
        active = bl > 0
        out = torch.where(active.view(n, 1, 1), fr, out)
        bl[active] -= 1
    return out.reshape(n, -1)


V8 = os.environ.get("G1_V8", "0") == "1"


def _d435_artifacts(st, d: torch.Tensor, new_ep: torch.Tensor) -> torch.Tensor:
    """真机 D435 立体深度的两种主要伪影 (2026-11-23 真机日志对比得出), d: (N,H,W) 米, 0=无效。
    1) 边缘抹平: 台阶边缘 (尤其往下看的台阶沿) 被插值成斜坡 → 每回合 60% 环境开启, 带宽随机
    2) 立体阴影: 近物体左侧一条无效带 (左目为参考), 宽 1-4 像素"""
    n, h, w = d.shape
    dev = d.device
    if "smear" not in st:
        st["smear"] = torch.rand(n, device=dev) < 0.6
        st["shadow_w"] = torch.randint(1, 5, (n,), device=dev)
    k = int(new_ep.sum())
    if k:
        st["smear"][new_ep] = torch.rand(k, device=dev) < 0.6
        st["shadow_w"][new_ep] = torch.randint(1, 5, (k,), device=dev)
    valid = (d > 0).float()
    x = d.unsqueeze(1)
    # 1) 边缘抹平
    gy = torch.zeros_like(d)
    gy[:, 1:, :] = (d[:, 1:, :] - d[:, :-1, :]).abs() * valid[:, 1:, :] * valid[:, :-1, :]
    edge = (gy > 0.06).float().unsqueeze(1)
    band = F.max_pool2d(edge, (7, 3), stride=1, padding=(3, 1)) > 0
    num = F.avg_pool2d(x * valid.unsqueeze(1), (9, 3), stride=1, padding=(4, 1), count_include_pad=False)
    den = F.avg_pool2d(valid.unsqueeze(1), (9, 3), stride=1, padding=(4, 1), count_include_pad=False)
    smooth = num / den.clamp(min=1e-3)
    sm = band & st["smear"].view(n, 1, 1, 1) & (valid.unsqueeze(1) > 0)
    x = torch.where(sm, smooth, x)
    # 2) 立体阴影: 右边 k 像素内有明显更近的点 → 当前像素无效
    big = torch.where(x > 0, x, torch.full_like(x, 1e3))
    out = x.clone()
    for kw in range(1, 5):
        right_min = -F.max_pool2d(-F.pad(big, (0, kw), value=1e3), (1, kw + 1), stride=1)[..., :w]
        shadow = (x - right_min > 0.25) & (st["shadow_w"].view(n, 1, 1, 1) >= kw) & (torch.rand_like(x) < 0.8)
        out = torch.where(shadow, torch.zeros_like(out), out)
    return out.squeeze(1)



def add_self_occlusion(env, d: torch.Tensor, radius: float = 0.045, hand_ext: float = 0.10, n_pts: int = 10) -> torch.Tensor:
    """把机器人自己的前臂/手 (肘→腕→手) 按胶囊体投影进深度图 (Isaac 射线相机看不到机器人自身, 真机/MuJoCo 能看到)。
    d: (N,H,W) 米 (0=无效)。返回新张量。"""
    cam = env.scene.sensors["depth_camera"]
    robot = env.scene["robot"]
    if not hasattr(env, "_occ_ids"):
        env._occ_ids = (robot.find_bodies(["left_elbow_link", "right_elbow_link"], preserve_order=True)[0],
                        robot.find_bodies(["left_wrist_yaw_link", "right_wrist_yaw_link"], preserve_order=True)[0])
    el_ids, wr_ids = env._occ_ids
    n, h, w = d.shape
    dev = d.device
    elbow = robot.data.body_pos_w[:, el_ids]  # (N,2,3)
    wrist = robot.data.body_pos_w[:, wr_ids]
    seg = wrist - elbow
    tip = wrist + hand_ext * seg / seg.norm(dim=-1, keepdim=True).clamp(min=1e-4)
    t = torch.linspace(0.0, 1.0, n_pts, device=dev).view(1, 1, n_pts, 1)
    pts = (elbow.unsqueeze(2) + t * (tip - elbow).unsqueeze(2)).reshape(n, -1, 3)  # (N,2*n_pts,3)
    # 世界系 → 相机系 (world 约定: x 前, y 左, z 上)
    q = cam.data.quat_w_world  # (N,4) wxyz
    rel = pts - cam.data.pos_w.unsqueeze(1)
    pc = quat_apply_inverse(q.unsqueeze(1).expand(-1, pts.shape[1], -1).reshape(-1, 4), rel.reshape(-1, 3)).reshape(n, -1, 3)
    x = pc[..., 0].clamp(min=1e-3)
    f = (w / 2.0) / math.tan(math.radians(87.0) / 2.0)
    u = (w - 1) / 2.0 - f * pc[..., 1] / x   # 列 (左→右)
    v = (h - 1) / 2.0 - f * pc[..., 2] / x   # 行 (上→下)
    rpx = (f * radius / x).clamp(min=0.5)
    valid = pc[..., 0] > 0.05
    ys = torch.arange(h, device=dev).view(1, h, 1).float()
    xs = torch.arange(w, device=dev).view(1, 1, w).float()
    zmin = torch.full((n, h, w), 1e3, device=dev, dtype=d.dtype)
    for i in range(pts.shape[1]):  # 逐点累积, 显存只占一张图
        inside = ((xs - u[:, i, None, None]) ** 2 + (ys - v[:, i, None, None]) ** 2 <= rpx[:, i, None, None] ** 2) & valid[:, i, None, None]
        zmin = torch.where(inside, torch.minimum(zmin, x[:, i, None, None].expand_as(zmin)), zmin)
    occ = zmin < 1e2
    dd = torch.where(d > 0, d, torch.full_like(d, 1e3))
    out = torch.where(occ & (zmin < dd), zmin, d)
    return out

# --------------------------------------------------------------------------------------
# 奖励
# --------------------------------------------------------------------------------------
def _heading_frame_vel(env, command_name):
    term = env.command_manager.get_term(command_name)
    asset = env.scene["robot"]
    cmd = term.vel_command_b[:, :2]
    yaw = asset.data.heading_w
    hd = torch.where(term.is_heading_env, term.heading_target, yaw)
    c, s = torch.cos(hd), torch.sin(hd)
    vw = asset.data.root_lin_vel_w[:, :2]
    v = torch.stack([c * vw[:, 0] + s * vw[:, 1], -s * vw[:, 0] + c * vw[:, 1]], dim=1)
    return cmd, v


def track_lin_vel_heading_exp(env: ManagerBasedRLEnv, std: float, command_name: str = "base_velocity") -> torch.Tensor:
    """在 *指令朝向* 坐标系里跟踪线速度: 侧着走 / 转圈 / 原地踏步都拿不到分。"""
    cmd, v = _heading_frame_vel(env, command_name)
    return torch.exp(-torch.sum(torch.square(cmd - v), dim=1) / std**2)


def _body_frame_vel(env, command_name):
    """指令 (机体 yaw 系) 与机体 yaw 系实际线速度。"""
    asset = env.scene["robot"]
    cmd = env.command_manager.get_command(command_name)[:, :2]
    yaw = asset.data.heading_w
    c, s = torch.cos(yaw), torch.sin(yaw)
    vw = asset.data.root_lin_vel_w[:, :2]
    v = torch.stack([c * vw[:, 0] + s * vw[:, 1], -s * vw[:, 0] + c * vw[:, 1]], dim=1)
    return cmd, v


def track_lin_vel_body_exp(env: ManagerBasedRLEnv, std: float, command_name: str = "base_velocity") -> torch.Tensor:
    """v3: 在 *机体朝向* 坐标系里跟踪线速度 → 必须面朝前方行走 (相机只看前方)。"""
    cmd, v = _body_frame_vel(env, command_name)
    return torch.exp(-torch.sum(torch.square(cmd - v), dim=1) / std**2)


def heading_alignment(env: ManagerBasedRLEnv, std: float = 0.5, command_name: str = "base_velocity") -> torch.Tensor:
    """v3: 机体朝向对准指令朝向 (防止转 90° 沿楼梯走、侧着走、倒着走)。"""
    term = env.command_manager.get_term(command_name)
    err = wrap_to_pi(term.heading_target - env.scene["robot"].data.heading_w)
    r = torch.exp(-torch.square(err) / std**2)
    return torch.where(term.is_heading_env, r, torch.ones_like(r))


def narrow_heading_err_sq(env: ManagerBasedRLEnv, max_err: float = 1.0, command_name: str = "base_velocity") -> torch.Tensor:
    """v8c: 窄楼梯地块上 朝向误差² (惩罚项)。v8 老师学会了斜着 (偏 40°) 上窄楼梯, 1m 宽的楼梯会走出侧边。"""
    term = env.command_manager.get_term(command_name)
    err = wrap_to_pi(term.heading_target - env.scene["robot"].data.heading_w).abs().clamp(max=max_err)
    return torch.square(err) * (term.is_heading_env & narrow_mask(env)).float()


def narrow_offline(env: ManagerBasedRLEnv, free: float = 0.15, max_dev: float = 0.8, command_name: str = "base_velocity") -> torch.Tensor:
    """v8d: 窄楼梯地块上 偏离楼梯中线的距离 (惩罚项)。窄楼梯放在平地上, 老师学会了到楼梯前拐 40° 绕过去走。
    急转弯的回合 (朝向目标偏离 >0.15rad) 不罚。"""
    term = env.command_manager.get_term(command_name)
    dy = (env.scene["robot"].data.root_pos_w[:, 1] - env.scene.env_origins[:, 1]).abs()
    pen = (dy - free).clamp(min=0.0, max=max_dev)
    straight = term.heading_target.abs() < 0.15
    return pen * (narrow_mask(env) & straight).float()


def _tracking_gate(env, command_name="base_velocity"):
    cmd, v = _body_frame_vel(env, command_name)
    if V8C:
        # v8c: 原地转也算 "在走" (要迈步才能转), 转速误差也进系数
        wc = env.command_manager.get_command(command_name)[:, 2]
        wa = env.scene["robot"].data.root_ang_vel_w[:, 2]
        moving = (torch.norm(cmd, dim=1) > 0.1) | (wc.abs() > 0.15)
        return torch.exp(-(torch.sum(torch.square(cmd - v), dim=1) + 1.0 * torch.square(wc - wa)) / 0.25) * moving
    moving = torch.norm(cmd, dim=1) > 0.1
    return torch.exp(-torch.sum(torch.square(cmd - v), dim=1) / 0.25) * moving


def feet_gait_gated(
    env: ManagerBasedRLEnv, period: float, offset: list[float], sensor_cfg: SceneEntityCfg, threshold: float = 0.55
) -> torch.Tensor:
    """双脚交替 (全局时钟, 策略观测里有同一相位), 乘速度跟踪系数防止原地踏步。"""
    cs = env.scene.sensors[sensor_cfg.name]
    is_contact = cs.data.current_contact_time[:, sensor_cfg.body_ids] > 0
    phase = ((env.episode_length_buf * env.step_dt) % period / period).unsqueeze(1)
    leg_phase = (phase + torch.tensor(offset, device=env.device).unsqueeze(0)) % 1.0
    stance = leg_phase < threshold
    r = (~(stance ^ is_contact)).float().sum(dim=1)
    return r * _tracking_gate(env)


def feet_clearance_terrain(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, target_height: float = 0.10, std: float = 0.04
) -> torch.Tensor:
    """摆动脚相对 *脚下地形* 的抬脚高度 (每只脚一根射线, 楼梯上也成立)。脚不动不给分。"""
    asset = env.scene[asset_cfg.name]
    fz = asset.data.body_pos_w[:, asset_cfg.body_ids, 2]
    gz = ground_z_under_feet(env)
    h = fz - gz - FOOT_SOLE_OFFSET
    vxy = torch.norm(asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2], dim=2)
    swing = torch.tanh(3.0 * vxy)
    deficit = (target_height - h).clamp(min=0.0)
    r = torch.sum(swing * torch.exp(-torch.square(deficit) / std**2), dim=1) / 2.0
    return r * _tracking_gate(env)


def feet_flat_contact(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """着地时脚掌放平 (惩罚)。"""
    asset = env.scene[asset_cfg.name]
    cs = env.scene.sensors[sensor_cfg.name]
    contact = cs.data.current_contact_time[:, sensor_cfg.body_ids] > 0
    q = asset.data.body_quat_w[:, asset_cfg.body_ids]  # (N,2,4)
    g = torch.tensor([0.0, 0.0, -1.0], device=env.device).expand(q.shape[0], q.shape[1], 3)
    gb = quat_apply_inverse(q.reshape(-1, 4), g.reshape(-1, 3)).reshape(q.shape[0], q.shape[1], 3)
    tilt = torch.sum(torch.square(gb[..., :2]), dim=-1)
    return torch.sum(tilt * contact, dim=1)


def feet_stumble(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """踢到台阶立面 (水平力远大于竖直力)。"""
    cs = env.scene.sensors[sensor_cfg.name]
    f = cs.data.net_forces_w[:, sensor_cfg.body_ids]
    fz = f[..., 2].abs()
    fxy = torch.norm(f[..., :2], dim=-1)
    return torch.any((fxy > 3.0 * fz) & (fxy > 5.0), dim=1).float()


def arm_swing_contralateral(env: ManagerBasedRLEnv, k: float = 0.7, std: float = 0.2) -> torch.Tensor:
    """对侧摆臂: 左肩pitch ≈ k·右髋pitch, 右肩pitch ≈ k·左髋pitch (都相对默认姿态)。"""
    asset = env.scene["robot"]
    if not hasattr(env, "_arm_swing_ids"):
        names = asset.joint_names
        env._arm_swing_ids = [
            names.index(n)
            for n in ["left_shoulder_pitch_joint", "right_shoulder_pitch_joint", "left_hip_pitch_joint", "right_hip_pitch_joint"]
        ]
    ls, rs, lh, rh = env._arm_swing_ids
    q = asset.data.joint_pos - asset.data.default_joint_pos
    err = torch.square(q[:, ls] - k * q[:, rh]) + torch.square(q[:, rs] - k * q[:, lh])
    cmd = env.command_manager.get_command("base_velocity")
    return torch.exp(-err / std**2) * (torch.norm(cmd[:, :2], dim=1) > 0.1)


def body_upright_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """某个刚体 (torso_link) 的重力投影 xy 分量平方。"""
    asset = env.scene[asset_cfg.name]
    q = asset.data.body_quat_w[:, asset_cfg.body_ids[0]]
    g = torch.tensor([0.0, 0.0, -1.0], device=env.device).expand(q.shape[0], 3)
    gb = quat_apply_inverse(q, g)
    return torch.sum(torch.square(gb[:, :2]), dim=1)


def base_height_terrain_l2(env: ManagerBasedRLEnv, target_height: float = 0.78) -> torch.Tensor:
    """相对 pelvis *正下方* 地面的身高。"""
    gz = ground_z_under_pelvis(env)
    if os.environ.get("G1_V8M", "0") == "1":
        # v8m: 零指令站立时参考 "两脚下较低那级" 的地面。骨盆正下方是上一级台阶、后脚还在下一级时,
        # 0.78m 的目标够不到 → 身体被持续往上往前顶, Isaac 里楼梯急停后 100% 向前栽倒 (0.5-1s 内)。
        gf = ground_z_under_feet(env).min(dim=1).values
        gz = torch.where(standing_mask(env), gf, gz)
    z = env.scene["robot"].data.root_pos_w[:, 2] - gz
    return torch.square(z - target_height)


# --------------------------------------------------------------------------------------
# 终止
# --------------------------------------------------------------------------------------
def pelvis_below_terrain(env: ManagerBasedRLEnv, minimum_height: float = 0.35) -> torch.Tensor:
    z = env.scene["robot"].data.root_pos_w[:, 2] - ground_z_under_pelvis(env)
    return z < minimum_height


# --------------------------------------------------------------------------------------
# 窄楼梯地形 (G1_NARROW=1): 这些地块上固定朝 +x 走, 出生在台面中线上
# --------------------------------------------------------------------------------------
def narrow_mask(env) -> torch.Tensor:
    """(num_envs,) bool: 该环境所在地块是不是 "narrow" 子地形 (按 Isaac 课程模式的列分配规则)。"""
    m = getattr(env, "_narrow_mask", None)
    if m is not None:
        return m
    import numpy as np

    tg = env.cfg.scene.terrain.terrain_generator
    tt = env.scene.terrain.terrain_types
    if tg is None or "narrow" not in tg.sub_terrains:
        m = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    else:
        names = list(tg.sub_terrains.keys())
        props = np.array([c.proportion for c in tg.sub_terrains.values()], dtype=np.float64)
        cs = np.cumsum(props / props.sum())
        cols = [int(np.min(np.where(i / tg.num_cols + 0.001 < cs)[0])) for i in range(tg.num_cols)]
        ncols = torch.tensor([i for i, c in enumerate(cols) if names[c] == "narrow"], device=tt.device)
        m = torch.isin(tt, ncols)
    env._narrow_mask = m
    return m


def _as_ids(env_ids, n, device):
    if env_ids is None or isinstance(env_ids, slice):
        return torch.arange(n, device=device)[env_ids if isinstance(env_ids, slice) else slice(None)]
    if not torch.is_tensor(env_ids):
        return torch.tensor(list(env_ids), device=device, dtype=torch.long)
    return env_ids


def reset_root_state_narrow(env, env_ids, pose_range, velocity_range, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """普通地块: 原样 reset_root_state_uniform; 窄楼梯地块: 出生在起点中线附近, 朝 +x。"""
    from isaaclab.envs import mdp as imdp
    from isaaclab.utils.math import quat_from_euler_xyz

    imdp.reset_root_state_uniform(env, env_ids, pose_range, velocity_range, asset_cfg)
    ids = _as_ids(env_ids, env.num_envs, env.device)
    ids = ids[narrow_mask(env)[ids]]
    if len(ids) == 0:
        return
    asset = env.scene[asset_cfg.name]
    n = len(ids)
    pos = env.scene.env_origins[ids].clone() + asset.data.default_root_state[ids, :3]
    pos[:, 0] += torch.empty(n, device=env.device).uniform_(-0.2, 0.2)
    pos[:, 1] += torch.empty(n, device=env.device).uniform_(-0.05, 0.05)
    yaw = torch.empty(n, device=env.device).uniform_(-0.3, 0.3)  # 起步时要先转正
    z = torch.zeros_like(yaw)
    quat = quat_from_euler_xyz(z, z, yaw)
    asset.write_root_pose_to_sim(torch.cat([pos, quat], dim=-1), env_ids=ids)


def make_narrow_velocity_command_cfg(base_cfg_cls):
    """包一层速度指令: 窄楼梯地块上 vy=0, 朝向目标≈+x, vx 前进 [0.3, 1.5]。其余地块不变。"""
    from isaaclab.utils import configclass

    base_cls = base_cfg_cls.class_type

    class NarrowAwareVelocityCommand(base_cls):
        def _resample_command(self, env_ids):
            super()._resample_command(env_ids)
            ids = _as_ids(env_ids, self.num_envs, self.device)
            ids = ids[narrow_mask(self._env)[ids]]
            if len(ids) == 0:
                return
            n = len(ids)
            self.vel_command_b[ids, 0] = torch.empty(n, device=self.device).uniform_(0.3, 1.5)
            self.vel_command_b[ids, 1] = 0.0
            if hasattr(self, "heading_target"):
                self.heading_target[ids] = torch.empty(n, device=self.device).uniform_(-0.1, 0.1)
            if hasattr(self, "is_heading_env"):
                self.is_heading_env[ids] = True
            if hasattr(self, "is_standing_env"):
                self.is_standing_env[ids] = False

    @configclass
    class NarrowAwareVelocityCommandCfg(base_cfg_cls):
        class_type: type = NarrowAwareVelocityCommand

    return NarrowAwareVelocityCommandCfg


# --------------------------------------------------------------------------------------
# v8 (G1_V8=1): 静止站立 / 精细跟踪 / 指令中途变化 / 动作延迟
# --------------------------------------------------------------------------------------
def standing_mask(env, command_name: str = "base_velocity") -> torch.Tensor:
    """指令为零 (|v|<0.1 且 |wz|<0.1) → 应该站着不动。"""
    cmd = env.command_manager.get_command(command_name)
    return (torch.norm(cmd[:, :2], dim=1) < 0.1) & (cmd[:, 2].abs() < 0.1)


def standing_settled_mask(env, command_name: str = "base_velocity") -> torch.Tensor:
    """v8k: 零指令, 且不在楼梯急停后的前 G1_SS_GRACE 秒 (让它先把这一步走完, 不要求瞬间冻住)。"""
    m = standing_mask(env, command_name)
    term = env.command_manager.get_term(command_name)
    age = getattr(term, "ss_age", None)
    if age is not None:
        m = m & (age >= float(os.environ.get("G1_SS_GRACE", "0")))
    za = getattr(term, "zero_age", None)
    if za is not None:
        # v8n: 任何 "走着突然停" 都给缓冲。诊断: 平地上急停也有 15% 在 0.5-1s 内向前栽倒 ——
        # stand_still_base 在指令归零的瞬间就按身体速度 (还有 0.7m/s) 重罚, 策略学会原地硬刹、不迈步接住重心。
        m = m & (za >= float(os.environ.get("G1_STAND_GRACE", "0")))
    return m


def stand_still_motion(env, asset_cfg: SceneEntityCfg, leg_cfg: SceneEntityCfg) -> torch.Tensor:
    """零指令时惩罚脚的运动 (原地踏步) 和腿关节速度。"""
    asset = env.scene[asset_cfg.name]
    fv = torch.norm(asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :], dim=-1).sum(dim=1)
    dq = asset.data.joint_vel[:, leg_cfg.joint_ids].abs().sum(dim=1)
    return (fv + 0.02 * dq) * standing_settled_mask(env)


def spin_progress(env: ManagerBasedRLEnv, command_name: str = "base_velocity") -> torch.Tensor:
    """v8f: 原地转 (|v|<0.1, |wz|≥0.1) 时 线性奖励 "往指令方向转了多少" (0..1)。
    指数型跟踪奖励在 "完全不转" 和 "转得不够" 之间几乎没有梯度, 老师学成了 "慢速原地转就站着"。"""
    cm = env.command_manager.get_command(command_name)
    wc = cm[:, 2]
    wa = env.scene["robot"].data.root_ang_vel_b[:, 2]
    spin = (torch.norm(cm[:, :2], dim=1) < 0.1) & (wc.abs() >= 0.1)
    prog = (wa * torch.sign(wc)).clamp(min=0.0) / wc.abs().clamp(min=0.1)
    return torch.minimum(prog, 2.0 - prog).clamp(min=0.0) * spin.float()


def slow_lin_progress(env: ManagerBasedRLEnv, command_name: str = "base_velocity") -> torch.Tensor:
    """v8g: 低速指令 (0.1≤|v|<0.5) 时 线性奖励 "沿指令方向走了多少" (三角形, 正好=1)。老师 0.3→0.21, -0.3→-0.15。"""
    cmd, v = _body_frame_vel(env, command_name)
    sp = torch.norm(cmd, dim=1)
    slow = (sp >= 0.1) & (sp < 0.5)
    prog = torch.sum(cmd * v, dim=1) / torch.square(sp.clamp(min=0.1))
    return torch.minimum(prog, 2.0 - prog).clamp(min=0.0) * slow.float()


def spin_gait(env: ManagerBasedRLEnv, period: float, offset: list[float], sensor_cfg: SceneEntityCfg, threshold: float = 0.55) -> torch.Tensor:
    """v8h: 原地转指令 (|v|<0.1, |wz|>=0.15) 时 按节拍迈步的奖励 (不乘跟踪系数)。
    诊断: 0.5rad/s 原地转时若真转起来总奖励 6.6 > 站着 4.5, 但策略停在 "双脚钉地" 的局部最优, 小扰动转不起来。
    先把它推到迈步模式, spin_progress 的梯度才能起作用。"""
    cs = env.scene.sensors[sensor_cfg.name]
    is_contact = cs.data.current_contact_time[:, sensor_cfg.body_ids] > 0
    phase = ((env.episode_length_buf * env.step_dt) % period / period).unsqueeze(1)
    leg_phase = (phase + torch.tensor(offset, device=env.device).unsqueeze(0)) % 1.0
    stance = leg_phase < threshold
    r = (~(stance ^ is_contact)).float().sum(dim=1) - 1.0
    cm = env.command_manager.get_command("base_velocity")
    spin = (torch.norm(cm[:, :2], dim=1) < 0.1) & (cm[:, 2].abs() >= 0.15)
    return r * spin.float()


def foot_edge(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, threshold: float = 0.03) -> torch.Tensor:
    """v8q: 支撑脚跨在台阶边沿上 (脚跟/脚中/脚尖三条射线的地面高差 > threshold) 的惩罚。
    MuJoCo 里急停失败的主因: 停在半步, 脚跟悬空只剩脚尖两颗接触球, 站着慢慢后仰/侧倒。"""
    cs = env.scene.sensors[sensor_cfg.name]
    f = cs.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0]  # (N,2)
    contact = f > 1.0
    fb = env.scene["robot"].data.root_pos_w[:, 2] - 0.78
    out = torch.zeros(env.num_envs, device=env.device)
    for i, name in enumerate(("left_foot_edge", "right_foot_edge")):
        z = _hits_z(env, name, fb)
        span = (z.max(dim=1)[0] - z.min(dim=1)[0] - threshold).clamp(0.0, 0.25)
        out = out + span * contact[:, i].float()
    if os.environ.get("G1_EDGE_DESC", "0") == "1":  # v9a: 只在下楼时 (前方 >0.45m 比身后低 >5cm) 罚: 上楼时会妨碍抬腿
        hs = env.scene.sensors["height_scanner"]
        rx = hs.ray_starts[0, :, 0]
        hz = torch.nan_to_num(hs.data.ray_hits_w[..., 2], nan=0.0, posinf=0.0, neginf=0.0)
        dz = hz[:, rx > 0.45].mean(1) - hz[:, rx < 0.0].mean(1)
        out = out * (dz < -0.05).float()
    return out


def track_lin_l1(env: ManagerBasedRLEnv, command_name: str = "base_velocity") -> torch.Tensor:
    """v8i: 线速度误差 L1 (惩罚项, 有指令时)。指数型奖励在 0.03m/s 的侧向偏置处几乎没梯度,
    v8h 直走 1.0m/s 时恒定 vy≈-0.04 → 14s 横漂 0.54m。L1 在零附近梯度恒定。"""
    cmd, v = _body_frame_vel(env, command_name)
    moving = torch.norm(cmd, dim=1) > 0.1
    return torch.sum((cmd - v).abs(), dim=1) * moving.float()


def stand_still_base(env: ManagerBasedRLEnv) -> torch.Tensor:
    """v8e: 零指令时 身体还在移动 (楼梯上急停后继续往前蹭 0.3m) → 惩罚躯干水平速度和转速。"""
    a = env.scene["robot"].data
    return (torch.norm(a.root_lin_vel_w[:, :2], dim=1) + 0.2 * a.root_ang_vel_w[:, 2].abs()) * standing_settled_mask(env)


def stair_stop_still(env, asset_cfg: SceneEntityCfg, command_name: str = "base_velocity") -> torch.Tensor:
    """v8x: 只在 楼梯急停 (ss_timer>0) 且已过 G1_SSS_GRACE 秒 时, 惩罚双脚速度 + 躯干水平速度。
    MuJoCo 36 次急停: 平台上停 0.002m/s, 上/下楼段停 80% 还在挪脚 (0.1-0.8m/s)。通用 stand_still 被平地零指令样本稀释。"""
    term = env.command_manager.get_term(command_name)
    tm = getattr(term, "ss_timer", None)
    if tm is None:
        return torch.zeros(env.num_envs, device=env.device)
    g = torch.full_like(term.ss_age, float(os.environ.get("G1_SSS_GRACE", "0.8")))
    if hasattr(term, "ss_desc"):  # v9b: 下楼段急停允许多走一步 (用户放宽的验收: 下楼段只看 2-3s)
        g = torch.where(term.ss_desc, float(os.environ.get("G1_SSS_GRACE_DESC", "0.8")), g)
    m = (tm > 0) & (term.ss_age >= g) & standing_mask(env, command_name)
    a = env.scene[asset_cfg.name].data
    fv = torch.norm(a.body_lin_vel_w[:, asset_cfg.body_ids, :], dim=-1).sum(dim=1)
    bv = torch.norm(a.root_lin_vel_w[:, :2], dim=1)
    return (fv + bv).clamp(max=3.0) * m.float()


def stand_still_contact(env, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """零指令时双脚都着地 → 奖励。"""
    cs = env.scene.sensors[sensor_cfg.name]
    both = (cs.data.current_contact_time[:, sensor_cfg.body_ids] > 0).all(dim=1)
    return both.float() * standing_settled_mask(env)


def track_ang_vel_z_fine(env, std: float = 0.25, command_name: str = "base_velocity") -> torch.Tensor:
    cmd = env.command_manager.get_command(command_name)
    wz = env.scene["robot"].data.root_ang_vel_w[:, 2]
    return torch.exp(-torch.square(cmd[:, 2] - wz) / std**2)


V8C = os.environ.get("G1_V8C", "0") == "1"
V8F = os.environ.get("G1_V8F", "0") == "1"
V8J = os.environ.get("G1_V8J", "0") == "1"
V8K = os.environ.get("G1_V8K", "0") == "1"


def make_v8_velocity_command_cfg(base_cfg_cls):
    """在窄楼梯指令之上再包一层 (G1_V8=1):
    - 所有地块: 指令 3-8s 重新采样 (回合中途变速/急停/转弯), |v|<0.1 的分量置零 (与摇杆死区一致)
    - 窄楼梯地块: 25% 急停 (站在楼梯上), 25% 转向 (朝向目标偏 ±0.6rad), 其余照常前进
    - 地形限速在指令内部做: 训练脚本设置 vx_cap (每个环境), 每步 vx = min(原始 vx, cap)"""
    from isaaclab.utils import configclass

    narrow_cfg = make_narrow_velocity_command_cfg(base_cfg_cls)
    base_cls = narrow_cfg.class_type

    class V8VelocityCommand(base_cls):
        def __init__(self, cfg, env):
            super().__init__(cfg, env)
            self.raw_vx = torch.zeros(self.num_envs, device=self.device)
            self.vx_cap = None
            self._in_reset = False
            # v8j: 按位置触发的楼梯急停 (机器人确实在台阶上时才停)
            self.ss_timer = torch.zeros(self.num_envs, device=self.device)
            self.ss_done = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
            self.ss_saved = torch.zeros(self.num_envs, 3, device=self.device)
            self.ss_saved_vx = torch.zeros(self.num_envs, device=self.device)
            self.ss_age = torch.full((self.num_envs,), 99.0, device=self.device)
            self.ss_desc = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            self._feet_ids = None
            self.zero_age = torch.full((self.num_envs,), 99.0, device=self.device)
            if V8J:
                self.metrics["stair_stop"] = torch.zeros(self.num_envs, device=self.device)

        def reset(self, env_ids=None):
            # 环境 reset 时 episode_length_buf 还没清零, 用标志区分"新回合第一段"
            if V8J:
                ids = _as_ids(env_ids, self.num_envs, self.device)
                self.ss_timer[ids] = 0.0
                self.ss_done[ids] = torch.rand(len(ids), device=self.device) > float(os.environ.get("G1_SS_P", "0.6"))
                self.ss_age[ids] = 99.0
            self._in_reset = True
            try:
                return super().reset(env_ids)
            finally:
                self._in_reset = False

        def _stair_stop(self):
            """v8j: 随机时刻的急停很少正好落在台阶中间 (MuJoCo 里上楼第 1-2 级急停 4/9 成功: 惯性冲出, 两脚卡在两级台阶间)。
            窄楼梯地块上, 机器人在台阶上 (骨盆比地面高 >0.84m 或 双脚都离地面 >9cm) 时以 2%/步 触发一次急停 1.5-3.5s, 之后恢复原指令。"""
            env = self._env
            if self._feet_ids is None:
                self._feet_ids = self.robot.find_bodies(".*_ankle_roll_link")[0]
            dt = env.step_dt
            oz = env.scene.env_origins[:, 2]
            rz = self.robot.data.root_pos_w[:, 2] - oz
            fz = self.robot.data.body_pos_w[:, self._feet_ids, 2].min(dim=1).values - oz
            on = (rz > 0.84) | (fz > 0.09)
            _any = os.environ.get("G1_SS_ANY", "")
            if _any == "flat":  # 诊断用: 只在平地段触发
                on = (rz < 0.80) & (fz < 0.06) & (self._env.episode_length_buf * dt > 1.0)
            nm = narrow_mask(env)
            p_step = torch.full((self.num_envs,), 0.02, device=self.device)
            _dz_ok = False
            if os.environ.get("G1_SS_DESC", "0") == "1":
                # v8o: 下楼起步 (前方地面低于身后 >5cm) 时更容易触发。MuJoCo 里下楼急停 0/3:
                # 在平台边缘刚要往下迈时急停, 0.15s 内摔倒; 训练里每步 2% 的触发大多在上楼段就用掉了 (下楼只占 14%)。
                hs = env.scene.sensors["height_scanner"]
                if not hasattr(self, "_ss_front"):
                    rx = hs.ray_starts[0, :, 0]
                    self._ss_front, self._ss_back = rx > 0.45, rx < 0.0
                hz = torch.nan_to_num(hs.data.ray_hits_w[..., 2], nan=0.0, posinf=0.0, neginf=0.0)
                dz = hz[:, self._ss_front].mean(1) - hz[:, self._ss_back].mean(1)
                _dz_ok = True
                p_step = torch.where(dz < -0.05, float(os.environ.get("G1_SS_DESC_P", "0.10")), p_step)
                if os.environ.get("G1_SS_DESC_ON", "0") == "1":
                    # v8y: 下楼段的任何位置都可触发 (原条件 骨盆>0.84m/双脚>9cm 在下面几级不成立)。
                    # MuJoCo: 第一级下行台阶急停后, 零指令下把剩下的楼梯一路走完 (漂移 0.3-0.8m)。
                    on = on | (dz < -0.05)
                _mdp = float(os.environ.get("G1_SS_MIDDESC_P", "0"))
                if _mdp > 0:  # v8z: 下楼途中 (已下过至少一级) 以 _mdp/步 触发急停。Isaac 诊断: 下到一半急停 80% 还在走 (脚速 0.25)
                    if not hasattr(self, "_ss_mid"):
                        self._ss_mid, self._ss_far = hs.ray_starts[0, :, 0].abs() < 0.1, hs.ray_starts[0, :, 0] < -0.3
                    middesc = (dz < -0.05) & ((hz[:, self._ss_mid].mean(1) - hz[:, self._ss_far].mean(1)) < -0.05)
                    on = on | middesc
                    p_step = torch.where(middesc, _mdp, p_step)
                if _any == "desc":  # 诊断用: 只在下楼途中 (已下过至少一级: 脚下比身后 0.3m 外低 >5cm, 前方更低) 触发
                    if not hasattr(self, "_ss_mid"):
                        self._ss_mid, self._ss_far = rx.abs() < 0.1, rx < -0.3
                    mid = hz[:, self._ss_mid].mean(1) - hz[:, self._ss_far].mean(1)
                    on = (dz < -0.05) & (mid < -0.05)
            if os.environ.get("G1_SS_EDGE", "0") == "1" and "left_foot_edge" in env.scene.sensors.keys():
                # v8r: 任一只脚正跨在台阶边沿上方 (脚跟/中/尖地面高差 >5cm, 即正要落到/刚落到台阶边上) 时高概率触发。
                # MuJoCo 上楼急停失败全是这一相位: 停在半步, 一只脚脚跟悬空, 冻住不动 ~0.8s 后后仰/侧倒。
                fb = self.robot.data.root_pos_w[:, 2] - 0.78
                straddle = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
                for nme in ("left_foot_edge", "right_foot_edge"):
                    z = _hits_z(env, nme, fb)
                    straddle = straddle | ((z.max(dim=1)[0] - z.min(dim=1)[0]) > 0.05)
                p_step = torch.where(straddle, torch.full_like(p_step, float(os.environ.get("G1_SS_EDGE_P", "0.25"))), p_step)
            trig = nm & on & ~self.ss_done & ~self.is_standing_env & (self.ss_timer <= 0) & (torch.rand(self.num_envs, device=self.device) < p_step)
            if trig.any():
                self.ss_saved[trig] = self.vel_command_b[trig]
                self.ss_saved_vx[trig] = self.raw_vx[trig]
                _d = [float(x) for x in os.environ.get("G1_SS_DUR", "1.5,3.5").split(",")]
                self.ss_timer[trig] = torch.empty(int(trig.sum()), device=self.device).uniform_(_d[0], _d[1])
                self.ss_done[trig] = True
                self.ss_age[trig] = 0.0
                self.ss_desc[trig] = (dz < -0.05)[trig] if _dz_ok else False
                self.is_standing_env[trig] = True
                self.metrics["stair_stop"][trig] = 1.0
            self.ss_age += dt
            active = self.ss_timer > 0
            self.ss_timer = torch.where(active, self.ss_timer - dt, self.ss_timer)
            end = active & (self.ss_timer <= 0) & self.is_standing_env
            if end.any():
                self.is_standing_env[end] = False
                self.vel_command_b[end] = self.ss_saved[end]
                self.raw_vx[end] = self.ss_saved_vx[end]
                if os.environ.get("G1_SS_MULTI", "0") == "1":  # v8r: 一个回合内可多次急停 (陡楼梯急停是最弱项, 样本太少)
                    self.ss_done[end] = torch.rand(int(end.sum()), device=self.device) > float(os.environ.get("G1_SS_P", "0.6"))

        def _resample_command(self, env_ids):
            super()._resample_command(env_ids)
            ids = _as_ids(env_ids, self.num_envs, self.device)
            if len(ids) == 0:
                return
            v = self.vel_command_b[ids]
            v[:, :2] = torch.where(v[:, :2].abs() < 0.1, torch.zeros_like(v[:, :2]), v[:, :2])
            v[:, 2] = torch.where(v[:, 2].abs() < 0.1, torch.zeros_like(v[:, 2]), v[:, 2])
            self.vel_command_b[ids] = v
            nm = narrow_mask(self._env)[ids]
            nid = ids[nm]
            if len(nid):
                r = torch.rand(len(nid), device=self.device)
                # 新回合的第一段一定前进 (否则刚出生就站着, 学不到上楼梯)
                fresh = (self._env.episode_length_buf[nid] < 5) | self._in_reset
                ps = 0.4 if V8F else 0.25  # v8f: 楼梯上急停多练
                stop = (r < ps) & ~fresh
                turn = (r >= ps) & (r < ps + 0.25) & ~fresh
                self.is_standing_env[nid] = stop
                yaw = self.robot.data.heading_w[nid]
                off = (torch.rand(len(nid), device=self.device) * 2 - 1) * 0.6
                self.heading_target[nid] = torch.where(turn, wrap_to_pi(yaw + off), self.heading_target[nid])
            if V8C:
                # v8c: 原始均匀采样里 "纯横移 / 原地转 / 小转向" 太少 (vx 落进死区的概率只有 5%),
                # 老师学成了 "vx≈0 就站着" → 纯横移 0.3 实测 0, 原地转 0.5 实测 0.03, 航向保持给的小 wz 也不理。
                oid = ids[~nm & ~self.is_standing_env[ids]]
                if len(oid):
                    k = len(oid)
                    r = torch.rand(k, device=self.device)
                    sgn = torch.where(torch.rand(k, device=self.device) < 0.5, -1.0, 1.0)
                    lat = r < 0.15
                    spin = (r >= 0.15) & (r < 0.27)
                    small = (r >= 0.27) & (r < 0.40)
                    v = self.vel_command_b[oid]
                    v[:, 0] = torch.where(lat | spin, torch.zeros_like(v[:, 0]), v[:, 0])
                    v[:, 1] = torch.where(lat, sgn * torch.empty(k, device=self.device).uniform_(0.15, 0.3),
                                          torch.where(spin, torch.zeros_like(v[:, 1]), v[:, 1]))
                    v[:, 2] = torch.where(spin, sgn * torch.empty(k, device=self.device).uniform_(0.2, 1.0),
                                          torch.where(small, sgn * torch.empty(k, device=self.device).uniform_(0.03, 0.3), v[:, 2]))
                    self.vel_command_b[oid] = v
                    # 纯横移用朝向保持 (和部署端一致); 原地转/小转向用直接 wz
                    self.is_heading_env[oid] = torch.where(lat, True, torch.where(spin | small, False, self.is_heading_env[oid]))
                    self.heading_target[oid] = torch.where(lat, self.robot.data.heading_w[oid], self.heading_target[oid])
            self.raw_vx[ids] = self.vel_command_b[ids, 0]

        def _update_command(self):
            if V8K:
                # v8k: 老师训练也加地形限速 (与部署/学生/验收同一规则): 高度图起伏 <=0.12m → 1.5, >=0.30m → 0.6 m/s。
                # 之前只有学生 rl_finetune 设了 vx_cap, 老师在窄楼梯上以最高 1.5m/s 练, 台阶上急停几乎都摔。
                sc = height_scan_rel(self._env)
                rough = sc.max(dim=1).values - sc.min(dim=1).values
                k = ((rough - 0.12) / 0.18).clamp(0.0, 1.0)
                self.vx_cap = 1.5 - 0.9 * k
            if V8J:
                self._stair_stop()
            super()._update_command()
            if self.vx_cap is not None:
                vx = torch.where(self.raw_vx > 0, torch.minimum(self.raw_vx, self.vx_cap), self.raw_vx)
                self.vel_command_b[:, 0] = torch.where(self.is_standing_env, torch.zeros_like(vx), vx)
            c = self.vel_command_b
            z = (torch.norm(c[:, :2], dim=1) < 0.1) & (c[:, 2].abs() < 0.1)
            self.zero_age = torch.where(z, self.zero_age + self._env.step_dt, torch.zeros_like(self.zero_age))

    @configclass
    class V8VelocityCommandCfg(base_cfg_cls):
        class_type: type = V8VelocityCommand

    globals()["V8VelocityCommand"] = V8VelocityCommand  # 配置序列化按 模块:类名 查找
    globals()["V8VelocityCommandCfg"] = V8VelocityCommandCfg
    return V8VelocityCommandCfg


def make_delayed_joint_position_action_cfg(base_cfg_cls, max_delay: int = 1):
    """关节位置动作 + 每回合随机 0..max_delay 个策略步的延迟 (真机通信/推理延迟)。"""
    from isaaclab.utils import configclass

    base_cls = base_cfg_cls.class_type

    class DelayedJointPositionAction(base_cls):
        def __init__(self, cfg, env):
            super().__init__(cfg, env)
            self._hist = torch.zeros(max_delay + 1, self.num_envs, self.action_dim, device=self.device)
            self._delay = torch.randint(0, max_delay + 1, (self.num_envs,), device=self.device)

        def process_actions(self, actions):
            self._hist = torch.roll(self._hist, 1, dims=0)
            self._hist[0] = actions
            delayed = self._hist[self._delay, torch.arange(self.num_envs, device=self.device)]
            super().process_actions(delayed)
            self._raw_actions[:] = actions  # last_action 观测仍是策略自己的输出

        def reset(self, env_ids=None):
            super().reset(env_ids)
            ids = _as_ids(env_ids, self.num_envs, self.device)
            self._hist[:, ids] = 0.0
            self._delay[ids] = torch.randint(0, max_delay + 1, (len(ids),), device=self.device)

    @configclass
    class DelayedJointPositionActionCfg(base_cfg_cls):
        class_type: type = DelayedJointPositionAction

    globals()["DelayedJointPositionAction"] = DelayedJointPositionAction
    globals()["DelayedJointPositionActionCfg"] = DelayedJointPositionActionCfg
    return DelayedJointPositionActionCfg
