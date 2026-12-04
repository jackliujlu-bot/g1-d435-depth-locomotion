"""学生存档权重平均。用法: python avg_student.py <输出.pt> <student_A.pt> <student_B.pt> ..."""
import sys

import torch

out = sys.argv[1]
cks = [torch.load(p, map_location="cpu") for p in sys.argv[2:]]
o = dict(cks[0])
o["student"] = {k: (sum(c["student"][k].float() for c in cks) / len(cks) if v.is_floating_point() else v)
                for k, v in cks[0]["student"].items()}
o.pop("opt", None)
torch.save(o, out)
print("saved", out, len(cks))
