"""额外地形 (G1_NARROW=1 时加入):

narrow_stairs_terrain: 沿 +x 的一串 "上 n 级 → 顶部平台 → 下 n 级" 窄台, 两侧是落差到地面。
    宽 0.6-2.0m (难度越高越窄), 1-5 级, 顶部平台 0.3-1.5m, 踏面 0.22-0.35m, 台高随难度 0.03-0.25m。
    每个台的级数/踏面/平台/高度/横向偏移各自随机, 台与台之间 0.8-2m 平地。
    起点 (origin) 在地块 -x 一侧, 机器人朝 +x 走 (指令在 mdp_depth 里约束)。
    真机场景 (宽 1m, 3 级 20cm, 踏面 25cm, 顶部 50cm) 落在这个分布中间。

mats_terrain: 平地上散放的垫子: 厚 1-6cm (难度越高越厚), 0.4-2.5m 大小, 部分叠放成两层,
    带随机朝向的边缘。用于学会跨垫子边缘、在垫子上/下过渡。
"""

from __future__ import annotations
import os

import math

import numpy as np
import trimesh

from isaaclab.terrains.sub_terrain_cfg import SubTerrainBaseCfg
from isaaclab.utils import configclass


def _box(cx, cy, cz, ex, ey, ez, yaw=0.0):
    b = trimesh.creation.box(extents=(ex, ey, ez))
    if yaw:
        b.apply_transform(trimesh.transformations.rotation_matrix(yaw, (0, 0, 1)))
    b.apply_translation((cx, cy, cz))
    return b


def _ground(sx, sy):
    return _box(sx / 2, sy / 2, -0.05, sx, sy, 0.1)  # 顶面 z=0


def narrow_stairs_terrain(difficulty: float, cfg: "NarrowStairsTerrainCfg"):
    sx, sy = cfg.size
    cy = sy / 2
    lo, hi = cfg.step_height_range
    h = lo + difficulty * (hi - lo)
    wl, wh = cfg.width_range
    meshes = [_ground(sx, sy)]
    x0 = cfg.start_x
    x = x0 + np.random.uniform(1.0, 1.8)  # 起步助跑段
    while True:
        n = int(np.random.randint(cfg.steps_range[0], cfg.steps_range[1] + 1))
        t = float(np.random.uniform(*cfg.tread_range))
        p = float(np.random.uniform(*cfg.platform_range))
        hh = h * np.random.uniform(0.85, 1.0)
        w = float(np.clip(wh - difficulty * (wh - wl) + np.random.uniform(-0.25, 0.25), wl, wh))
        yc = cy + np.random.uniform(-0.1, 0.1)
        length = 2 * n * t + p
        if x + length > sx - 0.3:
            break
        for i in range(n):  # 上
            top = (i + 1) * hh
            meshes.append(_box(x + t / 2, yc, top / 2, t, w, top))
            x += t
        top = n * hh  # 顶部平台
        meshes.append(_box(x + p / 2, yc, top / 2, p, w, top))
        x += p
        for i in range(n):  # 下
            top = (n - i - 1) * hh
            if top > 1e-4:
                meshes.append(_box(x + t / 2, yc, top / 2, t, w, top))
            x += t
        x += np.random.uniform(0.8, 2.0)
    return meshes, np.array([x0, cy, 0.0])


@configclass
class NarrowStairsTerrainCfg(SubTerrainBaseCfg):
    function = narrow_stairs_terrain
    step_height_range: tuple[float, float] = (0.03, 0.25)
    tread_range: tuple[float, float] = (0.22, 0.35)
    width_range: tuple[float, float] = (0.6, 2.0)
    platform_range: tuple[float, float] = tuple(float(v) for v in os.environ.get("G1_NARROW_PLAT", "0.3,1.5").split(","))
    steps_range: tuple[int, int] = (1, 5)
    start_x: float = 0.6


def mats_terrain(difficulty: float, cfg: "MatsTerrainCfg"):
    sx, sy = cfg.size
    lo, hi = cfg.thickness_range
    tmax = lo + difficulty * (hi - lo)
    meshes = [_ground(sx, sy)]
    # 中心垫 (出生点): 一半概率有
    z0 = 0.0
    if np.random.rand() < 0.5:
        th = np.random.uniform(lo, tmax)
        meshes.append(_box(sx / 2, sy / 2, th / 2, np.random.uniform(1.0, 2.0), np.random.uniform(1.0, 2.0), th))
        z0 = th
    for _ in range(int(np.random.randint(8, 16))):
        cx, cyy = np.random.uniform(0.5, sx - 0.5), np.random.uniform(0.5, sy - 0.5)
        if abs(cx - sx / 2) < 1.0 and abs(cyy - sy / 2) < 1.0:
            continue  # 别压在出生点上
        ex, ey = np.random.uniform(0.4, 2.5), np.random.uniform(0.4, 2.5)
        yaw = np.random.uniform(0, math.pi)
        th = np.random.uniform(lo, tmax)
        meshes.append(_box(cx, cyy, th / 2, ex, ey, th, yaw))
        if np.random.rand() < 0.3:  # 叠第二层
            th2 = np.random.uniform(lo, tmax)
            meshes.append(_box(cx + np.random.uniform(-0.2, 0.2), cyy + np.random.uniform(-0.2, 0.2),
                               th + th2 / 2, ex * 0.6, ey * 0.6, th2, yaw + np.random.uniform(-0.5, 0.5)))
    return meshes, np.array([sx / 2, sy / 2, z0])


@configclass
class MatsTerrainCfg(SubTerrainBaseCfg):
    function = mats_terrain
    thickness_range: tuple[float, float] = (0.01, 0.06)


def household_terrain(difficulty: float, cfg: "HouseholdTerrainCfg"):
    """家居场景 (G1_V8=1): 平地上随机摆放
    - 门槛条: 高 1-5cm、宽 3-10cm、长 0.8-3m, 随机朝向
    - 单级台阶 (路沿/入户台阶): 高 4-18cm 的大块平台, 上去再下来
    - 小斜坡: 坡度 5-15° 的楔形 (上坡 → 平台 → 下坡)
    - 地垫/地毯: 厚 0.5-3cm
    - 线缆: 直径 1-2cm 的细长条
    幅度随难度增大。出生点在中心 1.6m 见方的空地。"""
    sx, sy = cfg.size
    meshes = [_ground(sx, sy)]
    dmul = 0.4 + 0.6 * difficulty

    def free(cx, cyy, r):
        return abs(cx - sx / 2) > 0.8 + r or abs(cyy - sy / 2) > 0.8 + r

    for _ in range(int(np.random.randint(14, 26))):
        cx, cyy = np.random.uniform(0.6, sx - 0.6), np.random.uniform(0.6, sy - 0.6)
        yaw = np.random.uniform(0, math.pi)
        kind = np.random.choice(["sill", "step", "ramp", "rug", "cable"], p=[0.3, 0.25, 0.15, 0.15, 0.15])
        if kind == "sill":
            if not free(cx, cyy, 0.2):
                continue
            hh = np.random.uniform(0.01, 0.05 * dmul + 0.01)
            meshes.append(_box(cx, cyy, hh / 2, np.random.uniform(0.03, 0.10), np.random.uniform(0.8, 3.0), hh, yaw))
        elif kind == "step":
            ex, ey = np.random.uniform(0.6, 1.8), np.random.uniform(0.6, 2.0)
            if not free(cx, cyy, max(ex, ey) / 2):
                continue
            hh = np.random.uniform(0.04, 0.04 + 0.14 * dmul)
            meshes.append(_box(cx, cyy, hh / 2, ex, ey, hh, yaw))
        elif kind == "ramp":
            L = np.random.uniform(0.6, 1.5)
            if not free(cx, cyy, L + 0.5):
                continue
            ang = math.radians(np.random.uniform(5.0, 5.0 + 10.0 * dmul))
            top = L * math.tan(ang)
            wdt = np.random.uniform(0.8, 1.6)
            p = np.random.uniform(0.4, 1.0)
            # 楔形用 trimesh 凸包: 上坡 → 平台 → 下坡, 沿局部 x
            xs = [-L - p / 2, -p / 2, p / 2, L + p / 2]
            pts = []
            for y in (-wdt / 2, wdt / 2):
                pts += [(xs[0], y, 0), (xs[1], y, 0), (xs[1], y, top), (xs[2], y, top), (xs[2], y, 0), (xs[3], y, 0)]
            m = trimesh.convex.convex_hull(np.array(pts))
            m.apply_transform(trimesh.transformations.rotation_matrix(yaw, (0, 0, 1)))
            m.apply_translation((cx, cyy, 0))
            meshes.append(m)
        elif kind == "rug":
            if not free(cx, cyy, 0.0):
                continue
            hh = np.random.uniform(0.005, 0.005 + 0.025 * dmul)
            meshes.append(_box(cx, cyy, hh / 2, np.random.uniform(0.6, 2.5), np.random.uniform(0.5, 2.0), hh, yaw))
        else:
            if not free(cx, cyy, 0.0):
                continue
            hh = np.random.uniform(0.01, 0.02)
            meshes.append(_box(cx, cyy, hh / 2, hh, np.random.uniform(1.0, 3.0), hh, yaw))
    return meshes, np.array([sx / 2, sy / 2, 0.0])


@configclass
class HouseholdTerrainCfg(SubTerrainBaseCfg):
    function = household_terrain
