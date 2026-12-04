"""v8u 阶段的起点: 把老师存档的动作噪声 std 缩小到 0.75 倍 (原实验做法)。
用法: python make_v8u_init.py <输入 model_17250.pt> <输出 model_17250.pt>"""
import sys

import torch

c = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
c["model_state_dict"]["std"] = c["model_state_dict"]["std"] * 0.75
torch.save(c, sys.argv[2])
print("saved", sys.argv[2], "iter", c.get("iter"))
