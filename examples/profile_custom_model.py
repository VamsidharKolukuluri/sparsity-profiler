"""Minimal library usage: profile any nn.Module and print the per-op table."""

import torch
from torch import nn

from sparsity_profiler import SparsityProfiler

model = nn.Sequential(
    nn.Conv2d(3, 16, 3, padding=1),
    nn.ReLU(),
    nn.Conv2d(16, 32, 3, padding=1),
    nn.ReLU(),
    nn.AdaptiveAvgPool2d(1),
    nn.Flatten(),
    nn.Linear(32, 10),
).eval()

prof = SparsityProfiler(model, thresholds=(1e-2,), dtypes=("fp16", "int8"))
with prof, torch.no_grad():
    for _ in range(4):
        model(torch.randn(8, 3, 32, 32))

s = prof.summary()
for op in s["ops"]:
    i = op["input"]
    print(
        f"{op['name']:>3} {op['op_type']:<18} in_sparsity={i['sparsity']:.2f} "
        f"2:4-ok={i['two_four_compliance']:.2f} "
        f"fp16 dense={i['bytes_per_item']['fp16']['dense']:.0f}B "
        f"bitmap={i['bytes_per_item']['fp16']['bitmap']:.0f}B"
    )
tr = s["totals"]["operand_traffic"]["fp16"]
print(f"operand traffic saving (best lossless, fp16): {tr['best_lossless_saving']:.1%}")
