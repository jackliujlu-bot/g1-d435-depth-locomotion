"""老师存档权重平均 (weight soup)。用法: python avg_teacher.py <输出.pt> <存档1.pt> <存档2.pt> ..."""
import sys

import torch

out = sys.argv[1]
cks = [torch.load(p, map_location="cpu", weights_only=False) for p in sys.argv[2:]]
o = dict(cks[-1])
sd = {}
for k, v in cks[0]["model_state_dict"].items():
    sd[k] = sum(c["model_state_dict"][k].float() for c in cks) / len(cks) if v.is_floating_point() else v
o["model_state_dict"] = sd
o.pop("optimizer_state_dict", None)
torch.save(o, out)
print("saved", out, len(cks))
