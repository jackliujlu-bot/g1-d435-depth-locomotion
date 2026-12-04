"""导出深度学生为 ONNX (含 GRU 隐状态输入/输出), 并校验 ONNX 与 PyTorch 输出一致。

  python scripts/depth/export_student_onnx.py --student student_X.pt --out deploy_depth/<版本>

输出目录:
  policy.onnx       输入 obs (1, prop+H*W), h_in (1,1,256) → 输出 action (1,29), h_out (1,1,256), scan_pred (1,scan)
  policy_meta.yaml  观测布局、深度预处理参数、限速规则 (部署端必须严格按此构造输入)
"""

import argparse
import os
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from student_model import StudentExport, build_student  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--student", required=True)
p.add_argument("--out", required=True)
p.add_argument("--deploy_yaml", default=None, help="老师训练导出的 params/deploy.yaml (关节映射/增益/默认位姿)")
args = p.parse_args()

ck = torch.load(args.student, map_location="cpu")
st = build_student(ck).eval()
pd, scan_dim = ck["prop_dim"], ck["scan_dim"]
H, W = st.depth_hw
obs_dim = pd + H * W


class _MatPool(torch.nn.Module):
    """AdaptiveAvgPool2d 的精确等价线性映射 (ONNX 不支持非整除的自适应池化)。"""

    def __init__(self, pool, in_hw):
        super().__init__()
        n = in_hw[0] * in_hw[1]
        eye = torch.eye(n).view(n, 1, in_hw[0], in_hw[1])
        with torch.no_grad():
            m = pool(eye).view(n, -1)  # (in, out)
        self.register_buffer("m", m)
        self.out_hw = pool.output_size

    def forward(self, x):
        b, c, h, w = x.shape
        return (x.reshape(b * c, h * w) @ self.m).view(b, c, self.out_hw[0], self.out_hw[1])


with torch.no_grad():
    feat = st.enc.net[:6](torch.zeros(1, 1, H, W))
if feat.shape[-2:] != (5, 8):
    orig_pool = st.enc.pool
    st.enc.pool = _MatPool(orig_pool, tuple(feat.shape[-2:]))
    x = torch.randn(3, 32, *feat.shape[-2:])
    err = (st.enc.pool(x) - orig_pool(x)).abs().max().item()
    print(f"[export] pool {tuple(feat.shape[-2:])}→(5,8) 替换为矩阵乘, 误差 {err:.1e}")
    assert err < 1e-5
exp = StudentExport(st, pd).eval()
os.makedirs(args.out, exist_ok=True)
onnx_path = os.path.join(args.out, "policy.onnx")

obs = torch.randn(1, obs_dim) * 0.3
h = torch.zeros(1, 1, st.hidden)
torch.onnx.export(
    exp, (obs, h), onnx_path,
    input_names=["obs", "h_in"], output_names=["action", "h_out", "scan_pred"],
    opset_version=17,
    # torch>=2.9 默认改用 dynamo 导出器 (要 onnxscript, 图也不同); 固定用和原实验 (torch 2.7) 相同的老导出器
    **({"dynamo": False} if tuple(int(x) for x in torch.__version__.split(".")[:2]) >= (2, 5) else {}),
)
print(f"[export] wrote {onnx_path}")

# 校验: 连续 50 步 (隐状态在步间传递) 的 ONNX 与 PyTorch 输出一致
import onnxruntime as ort  # noqa: E402

sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
h_t = torch.zeros(1, 1, st.hidden)
h_o = np.zeros((1, 1, st.hidden), dtype=np.float32)
max_err = 0.0
rng = np.random.default_rng(0)
for k in range(50):
    o = rng.standard_normal((1, obs_dim)).astype(np.float32) * 0.3
    with torch.no_grad():
        a_t, h_t, s_t = exp(torch.from_numpy(o), h_t)
    a_o, h_o, s_o = sess.run(None, {"obs": o, "h_in": h_o})
    max_err = max(max_err, float(np.abs(a_o - a_t.numpy()).max()), float(np.abs(h_o - h_t.numpy()).max()))
print(f"[export] onnx vs torch max abs err over 50 recurrent steps: {max_err:.2e}")
assert max_err < 1e-4, "ONNX 与 PyTorch 输出不一致"

meta = {
    "source_checkpoint": os.path.abspath(args.student),
    "policy_hz": 50,
    "hidden_size": st.hidden,
    "hidden_reset": "回合开始/从其他状态切入时把 h 置零",
    "obs_layout": [
        ["base_ang_vel", 3, "IMU 角速度 (机体系) × 0.2"],
        ["projected_gravity", 3, "重力在机体系的投影 (单位向量)"],
        ["velocity_commands", 3, "[vx, vy, wz]; vx 需经过地形限速 (见 governor)"],
        ["joint_pos_rel", 29, "q - default_joint_pos (Isaac 关节顺序)"],
        ["joint_vel_rel", 29, "dq × 0.05 (Isaac 关节顺序)"],
        ["last_action", 29, "上一步网络输出 (未缩放)"],
        ["gait_phase", 2, "sin/cos(2π·(t mod 0.8)/0.8), t 为进入该状态后的时间"],
        ["depth", H * W, f"D435 深度 {H}x{W}, 行优先, 预处理见 depth"],
    ],
    "prop_dim": pd,
    "depth": {
        "height": H, "width": W, "hfov_deg": 87.0, "update_hz": 25,
        "near": 0.3, "far": 3.0,
        "preprocess": "无效(0/nan/inf)或 <near → far; clip 到 [near, far]; (d-near)/(far-near)-0.5",
        "camera_extrinsic_torso_link": {"xyz": [0.0576235, 0.01753, 0.42987], "pitch_rad": 0.8307767239493009},
        "image_type": "distance_to_image_plane (z 深度, 米)",
    },
    "action": {"scale": 0.25, "target": "q_target = default_joint_pos + 0.25 * action (Isaac 顺序)"},
    "governor": {
        "source": "scan_pred (学生重建的高度图, ONNX 输出)",
        "rough": "max(scan_pred) - min(scan_pred)",
        "rule": "rough<=0.12 → cap 1.5 m/s; rough>=0.30 → cap 0.6 m/s; 中间线性; 只限制前进 vx>0",
    },
    "scan_dim": scan_dim,
}
if args.deploy_yaml:
    dep = yaml.safe_load(open(args.deploy_yaml).read().replace("!!python/tuple", ""))
    meta["joint_ids_map"] = dep["joint_ids_map"]
    meta["default_joint_pos_isaac_order"] = dep["default_joint_pos"]
    meta["stiffness_sdk_order"] = dep["stiffness"]
    meta["damping_sdk_order"] = dep["damping"]
    meta["note"] = "stiffness/damping 是 SDK(电机)顺序; default_joint_pos 是 Isaac 顺序; joint_ids_map[i] = Isaac 第 i 个关节对应的 SDK 电机号"
with open(os.path.join(args.out, "policy_meta.yaml"), "w") as f:
    yaml.safe_dump(meta, f, allow_unicode=True, sort_keys=False)
print(f"[export] wrote {os.path.join(args.out, 'policy_meta.yaml')}")
