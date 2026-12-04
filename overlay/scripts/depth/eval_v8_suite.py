"""v8 验收套件: 并行跑 eval_v8.py 的全部场景, 汇总成验收表 (对照用户的 7 条要求)。

  python scripts/depth/eval_v8_suite.py --student X.pt --out runs/accept_X.json [--jobs 24] [--quick]
"""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--student", required=True)
p.add_argument("--out", required=True)
p.add_argument("--jobs", type=int, default=24)
p.add_argument("--quick", action="store_true", help="每项试验数减半, 楼梯网格缩小 (训练中途筛选存档用)")
p.add_argument("--teacher", action="store_true", help="评测老师存档")
p.add_argument("--seed_offset", type=int, default=0, help="所有试验的随机种子加上这个偏移 (换一组种子复验)")
args = p.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
Q = args.quick

REAL = dict(step_h=0.20, tread=0.28, n_steps=3, platform=0.6, width=1.0)  # 用户真机楼梯
jobs = []  # (组名, 参数 dict, trials)


def add(group, trials, **kw):
    jobs.append((group, kw, max(1, trials // 2) if Q else trials))


add("A1_straight", 4, scenario="straight", vx=0.5)
add("A1_straight", 4, scenario="straight", vx=1.0)
add("info_straight_nohold", 2, scenario="straight", vx=0.5, no_heading_hold=True)
add("A2_stand", 4, scenario="stand")
add("A3_track", 2, scenario="track")
add("A4_household", 6, scenario="household")
add("A5_push", 8, scenario="push", push=1.0)
add("A5_payload", 6, scenario="stairs", payload=5.0, **REAL)
add("A5_payload_stand", 2, scenario="stand", payload=5.0)
add("A5_drop10", 4, scenario="drop", step_h=0.10)
add("A5_drop15", 4, scenario="drop", step_h=0.15)
add("A6_stop", 6, scenario="stop", **REAL)
add("A6_turn", 6, scenario="turn", **{**REAL, "width": 4.0})
add("A7_real", 6, scenario="stairs", **REAL)
add("A7_real_d435", 6, scenario="stairs", d435=True, **REAL)
add("A7_real_pitch4", 4, scenario="stairs", cam_pitch_err=4.0, **REAL)
grid_h = [0.10, 0.15, 0.20] if not Q else [0.15, 0.20]
grid_t = [0.25, 0.28, 0.32, 0.38] if not Q else [0.25, 0.38]
for h in grid_h:
    for t in grid_t:
        for n in ([3, 5] if not Q else [4]):
            for w in ([1.0, 2.0] if not Q else [1.0]):
                add("A7_grid", 2, scenario="stairs", step_h=h, tread=t, n_steps=n, platform=0.6, width=w)


def run(job, seed):
    group, kw, trials = job
    cmd = [sys.executable, os.path.join(HERE, "eval_v8.py"), "--student", args.student, "--trials", str(trials), "--seed", str(seed), "--tag", group] + (["--teacher"] if args.teacher else [])
    for k, v in kw.items():
        if v is True:
            cmd.append(f"--{k}")
        else:
            cmd += [f"--{k}", str(v)]
    env = dict(os.environ, MUJOCO_GL=os.environ.get("MUJOCO_GL", "egl"), OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    out = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=7200)
    rows = [json.loads(l[5:]) for l in out.stdout.splitlines() if l.startswith("EVAL ")]
    if not rows:
        rows = [{"tag": group, "error": out.stderr[-500:], "fell": True, "success": False}]
    return rows


with ThreadPoolExecutor(args.jobs) as ex:
    all_rows = sum(ex.map(run, jobs, range(args.seed_offset, args.seed_offset + len(jobs))), [])

by = {}
for r in all_rows:
    by.setdefault(r["tag"], []).append(r)


def rate(g):
    rs = by.get(g, [])
    return (float(np.mean([r["success"] for r in rs])) if rs else float("nan")), len(rs)


checks = []


def check(name, value, ok, target):
    checks.append({"item": name, "value": value, "target": target, "pass": bool(ok)})


s = by.get("A1_straight", [])
yd = [abs(r.get("yaw_drift_deg", 99)) for r in s]
ld = [abs(r.get("lat_drift_m", 9)) for r in s]
check("1 直走14s 偏航角 |°| (最大)", round(max(yd), 2) if yd else None, yd and max(yd) <= 5.0 and all(r["success"] for r in s), "≤5°, 不摔")
check("1 直走14s 横向偏移 |m| (最大)", round(max(ld), 3) if ld else None, ld and max(ld) <= 0.30, "≤0.30m")
s = by.get("A2_stand", [])
check("2 零指令 抬脚次数/10s (平均)", round(float(np.mean([r.get("foot_lifts", 99) for r in s])), 2) if s else None,
      s and np.mean([r.get("foot_lifts", 99) for r in s]) <= 1.0, "≤1")
check("2 零指令 脚平均速度 m/s", round(float(np.mean([r.get("foot_speed_mean", 9) for r in s])), 4) if s else None,
      s and np.mean([r.get("foot_speed_mean", 9) for r in s]) <= 0.03, "≤0.03")
check("2 零指令 身体漂移 m (最大)", max([r.get("base_drift_m", 9) for r in s]) if s else None,
      s and max([r.get("base_drift_m", 9) for r in s]) <= 0.10, "≤0.10")
s = by.get("A3_track", [])
errs = {"vx": [], "vy": [], "wz": []}
for r in s:
    for sg in r.get("segs", []):
        cx, cy, cw = sg["cmd"]
        errs["vx"].append(abs(sg["vx"] - cx)); errs["vy"].append(abs(sg["vy"] - cy)); errs["wz"].append(abs(sg["wz"] - cw))
ok3 = s and all(r["success"] for r in s)
check("3 跟踪误差 vx 最大 m/s", round(max(errs["vx"]), 3) if errs["vx"] else None, ok3 and errs["vx"] and max(errs["vx"]) <= 0.12, "≤0.12")
check("3 跟踪误差 vy 最大 m/s", round(max(errs["vy"]), 3) if errs["vy"] else None, ok3 and errs["vy"] and max(errs["vy"]) <= 0.10, "≤0.10")
check("3 跟踪误差 wz 最大 rad/s", round(max(errs["wz"]), 3) if errs["wz"] else None, ok3 and errs["wz"] and max(errs["wz"]) <= 0.15, "≤0.15")
for g, name, tgt in [("A4_household", "4 家居赛道 (门槛/地垫/线缆/15cm台阶/12°坡) 成功率", 0.9),
                     ("A5_push", "5 被推 1.0m/s (前后左右, 每 3s 一次) 不摔率", 0.9),
                     ("A5_payload", "5 背 5kg 走真机楼梯 成功率", 0.9),
                     ("A5_payload_stand", "5 背 5kg 静止站立 不摔率", 1.0),
                     ("A5_drop10", "5 踏空 10cm (深度里看不见) 不摔率", 0.9),
                     ("A5_drop15", "5 踏空 15cm 不摔率", 0.8),
                     ("A6_stop", "6 楼梯上急停 3s 再走 (上楼/平台/下楼) 成功率", 0.95),
                     ("A6_turn", "6 上楼途中突然转弯 ±0.5rad/s 1s 成功率", 0.9),
                     ("A7_real", "7 真机楼梯 (20cm/28cm/3级/平台60cm/宽1m) 成功率", 0.95),
                     ("A7_real_d435", "7 真机楼梯 + D435 深度伪影 成功率", 0.8),
                     ("A7_real_pitch4", "7 真机楼梯 + 相机安装角偏 4° 成功率", 0.9),
                     ("A7_grid", "7 楼梯网格 (高10-20cm/踏面25-38cm/3,5级/宽1,2m) 总成功率", 0.9)]:
    v, nn = rate(g)
    check(name, f"{v:.2f} (n={nn})", nn and v >= tgt, f"≥{tgt:.2f}")
s = by.get("A6_stop", [])
# 用户放宽 (12-01): 下楼段急停允许多走一步再站稳 → 下楼段用急停后 2-3s 的脚速, 上楼/平台仍用 1-3s
sv = [(r.get("stop_foot_speed_late", r["stop_foot_speed"]) if r.get("stop_zone") == "down" else r["stop_foot_speed"]) for r in s if "stop_foot_speed" in r]
check("6 楼梯上急停时 脚平均速度 m/s (下楼段 2-3s)", round(float(np.mean(sv)), 4) if sv else None, sv and np.mean(sv) <= 0.05, "≤0.05")
cells = {}
for r in by.get("A7_grid", []):
    cells.setdefault((r["step_h"], r["tread"]), []).append(r["success"])
worst = min(((float(np.mean(v)), k) for k, v in cells.items()), default=(float("nan"), None))
check("7 楼梯网格 最差单元 (高,踏面)", f"{worst[0]:.2f} @ {worst[1]}", cells and worst[0] >= 0.66, "≥0.66")

n_pass = sum(c["pass"] for c in checks)
summary = {"student": args.student, "quick": Q, "pass": n_pass, "total": len(checks), "all_pass": n_pass == len(checks),
           "checks": checks, "grid_cells": {f"{k[0]}/{k[1]}": round(float(np.mean(v)), 2) for k, v in sorted(cells.items())},
           "rows": all_rows}
json.dump(summary, open(args.out, "w"), ensure_ascii=False, indent=1)
for c in checks:
    print(f"{'PASS' if c['pass'] else 'FAIL'}  {c['item']}: {c['value']}  (目标 {c['target']})")
print(f"ACCEPT {n_pass}/{len(checks)} all_pass={n_pass == len(checks)}  -> {args.out}")
