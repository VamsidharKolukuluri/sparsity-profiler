import json

import torch
from torch import nn

from sparsity_profiler.cli import main
from sparsity_profiler.profiler import SparsityProfiler
from sparsity_profiler.report import build_report


def test_formats_command(capsys):
    main(["formats", "--rows", "64", "--cols", "64"])
    out = capsys.readouterr().out
    assert "bitmap=0.938" in out and "bitmap=0.875" in out


def test_report_from_synthetic_profile(tmp_path):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))
    prof = SparsityProfiler(model)
    with prof, torch.no_grad():
        model(torch.randn(4, 8))
    s = prof.summary()
    s["meta"] = {"activation": "ReLU", "params": 228, "samples": "synthetic"}
    s["metric"] = {"metric": "top1_imagenette", "value": 1.0, "n": 4}
    (tmp_path / "resnet50").mkdir()
    (tmp_path / "resnet50" / "profile.json").write_text(json.dumps(s))
    path = build_report(tmp_path)
    text = path.read_text()
    assert "ResNet-50" in text
    assert (tmp_path / "figures" / "format_savings.png").exists()
