#!/usr/bin/env python3
"""启动 sB 深度行走控制器 (接管电机后处于阻尼等待, 不会自己站起来或走)。

  python3 launch.py               # 默认 vx_max=0.5 (首次上机建议)
  python3 launch.py --vx_max 1.0 --wz_max 0.8
  python3 launch.py --audit       # 只读预检, 不发电机指令
"""
import argparse
import datetime
import hashlib
import json
import subprocess
import time
from pathlib import Path

ONNX_SHA256 = "d38e7c52c6a900444f6fcd6a4cd223255108dbd04bea6618ba5d7d52e118b0b2"
p = argparse.ArgumentParser()
p.add_argument("--vx_max", type=float, default=0.5)
p.add_argument("--wz_max", type=float, default=0.8)
p.add_argument("--cam_pitch_up", type=float, default=0.0, help="相机实际比标称 47.6° 朝上的角度 (度), 按标称相机重新投影")
p.add_argument("--heading_hold", type=int, default=1, choices=[0, 1], help="1: 不给转向时用 IMU 航向保持直线 (默认开)")
p.add_argument("--audit", action="store_true")
args = p.parse_args()
if not (0 < args.vx_max <= 1.5 and 0 < args.wz_max <= 1.0):
    raise SystemExit("vx_max 必须在 (0,1.5], wz_max 在 (0,1.0]")
if not -10 <= args.cam_pitch_up <= 10:
    raise SystemExit("cam_pitch_up 必须在 [-10,10] 度")

root = Path(__file__).resolve().parent
model = root / "policy_sB.onnx"
binary = root / "build/g1_sB_depth"
if hashlib.sha256(model.read_bytes()).hexdigest() != ONNX_SHA256:
    raise SystemExit("policy_sB.onnx 校验失败 (不是 sB)")
if not binary.exists():
    raise SystemExit("先编译: cd build && cmake .. && make -j4")

if not args.audit:  # 拒绝和其它控制器同时运行
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            argv = (proc / "cmdline").read_bytes().split(b"\0")
        except (PermissionError, FileNotFoundError, ProcessLookupError):
            continue
        a0 = argv[0] if argv else b""
        if (a0.startswith(b"/home/unitree/") and b"/build/g1_" in a0) or a0.endswith(
            (b"/g1_stand_transition", b"/g1_depth_remote", b"/stock_shadow_controller", b"/original_controller",
             b"/raw_official", b"/raw_official_novy", b"/raw_official_vxonly")):
            raise SystemExit(f"已有控制器在运行 (pid {proc.name}: {a0.decode(errors='replace')}), 先停掉它")

ts = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8)))
session = root / (("audit_" if args.audit else "live_") + ts.strftime("%Y%m%d_%H%M%S"))
cmd = [str(binary), "--audit" if args.audit else "--arm", str(model), "eth0", str(session),
       "--vx_max", str(args.vx_max), "--wz_max", str(args.wz_max),
       "--cam_pitch_up", str(args.cam_pitch_up), "--heading_hold", str(args.heading_hold)]
log_path = session.with_suffix(".log")
if args.audit:
    out = subprocess.run(cmd, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=90)
    log_path.write_bytes(out.stdout)
    print(out.stdout.decode(errors="replace"))
    raise SystemExit(out.returncode)

with log_path.open("xb") as log:
    proc = subprocess.Popen(cmd, cwd=root, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True)
deadline = time.monotonic() + 20
while time.monotonic() < deadline:
    text = log_path.read_text(errors="replace")
    if proc.poll() is not None:
        raise SystemExit(f"控制器启动失败 (exit {proc.returncode}):\n{text[-3000:]}")
    if "CONTROL_READY" in text:
        break
    time.sleep(0.05)
else:
    proc.terminate()
    raise SystemExit("控制器 20s 内没有进入 CONTROL_READY, 已终止")
record = dict(pid=proc.pid, argv=cmd, session_dir=str(session), log=str(log_path), started=ts.isoformat(),
              onnx_sha256=ONNX_SHA256, binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
              remote={"A": "2s 到默认姿态, 再 2s 接入零速策略, 稳定 1s 后 stand_ready",
                      "R1": "stand_ready 后进入摇杆速度控制",
                      "R2 或 L1+R1+Select": "立即阻尼"},
              stop=f"kill -TERM {proc.pid}  (发 0.5s 阻尼后退出并恢复 ai 服务)")
(root / "launch.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
print(json.dumps(record, indent=2, ensure_ascii=False))
print(text.strip().splitlines()[-2] if text.strip() else "")
