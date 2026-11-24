import pytest
import torch
from torch import nn

from sparsity_profiler import formats as F
from sparsity_profiler.profiler import (
    SparsityProfiler,
    categorize,
    channels_last_matrix,
    two_four_groups,
    view_2d,
    weight_stats,
)


class Fixed(nn.Module):
    """Returns a fixed tensor regardless of input (lets us control activations exactly)."""

    def __init__(self, t):
        super().__init__()
        self.register_buffer("t", t)

    def forward(self, x):
        return self.t.expand(x.shape[0], *self.t.shape[1:]).clone()


def test_view_2d_shapes():
    assert view_2d(torch.zeros(2, 3, 4, 5)) == (2, 20, 3)
    assert view_2d(torch.zeros(2, 7, 16)) == (2, 7, 16)
    assert view_2d(torch.zeros(2, 16)) == (2, 1, 16)
    assert view_2d(torch.zeros(10)) == (1, 1, 10)


def test_channels_last_matrix_groups_along_channels():
    # (1, C=4, H=1, W=2): channel vectors at each pixel are [0,0,1,1] and [1,1,1,1]
    t = torch.tensor([[[[0.0, 1.0]], [[0.0, 1.0]], [[1.0, 1.0]], [[1.0, 1.0]]]])
    m = channels_last_matrix(t)
    assert m.shape == (2, 4)
    assert two_four_groups(m == 0) == (1, 2)


def test_two_four_groups_ignores_partial_tail():
    mask = torch.tensor([[1, 1, 0, 0, 1, 1]], dtype=torch.bool)
    assert two_four_groups(mask) == (1, 1)


def test_exact_counts_on_relu():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))
    x = torch.randn(5, 8)
    with torch.no_grad():
        h = model[0](x)
        expected_zeros = int((torch.relu(h) == 0).sum())
        expected_small = int((torch.relu(h).abs() <= 0.1).sum())
    prof = SparsityProfiler(model, thresholds=(0.1,))
    with prof, torch.no_grad():
        model(x)
    relu = prof.records["1"]
    assert relu.out.numel == 5 * 16
    assert relu.out.zeros == expected_zeros
    assert relu.out.near_zero[0.1] == expected_small
    # the input of the second Linear is the ReLU output
    assert prof.records["2"].inp.zeros == expected_zeros
    assert prof.items == 5


def test_byte_math_matches_formats_module():
    # 2 items of (rows=1, cols=8); item 0 has 6 zeros, item 1 has 2 zeros
    t = torch.tensor([[0, 0, 0, 0, 0, 0, 1, 2], [0, 3, 0, 4, 5, 6, 7, 8]], dtype=torch.float32)
    model = nn.Sequential(Fixed(t), nn.Linear(8, 2))
    prof = SparsityProfiler(model, dtypes=("fp16", "int8"))
    with prof, torch.no_grad():
        model(torch.zeros(2, 1))
    lin = prof.records["1"].inp
    nnz = 2 + 6
    for dt, b in (("fp16", 2), ("int8", 1)):
        assert lin.bytes[dt]["dense"] == 2 * 8 * b
        assert lin.bytes[dt]["bitmap"] == 2 * 1 + nnz * b
        assert lin.bytes[dt]["csr"] == nnz * (b + 1) + 2 * 2 * 4
        assert lin.bytes[dt]["coo"] == nnz * (b + 1 + 1)
        assert lin.bytes[dt]["two_four"] == 2 * F.two_four_bytes(8, b)
    # groups: item0 [0000][0012] -> both compliant; item1 [0304][5678] -> 1 of 2
    assert (lin.tf_compliant, lin.tf_groups) == (3, 4)
    assert lin.two_four_compliance == pytest.approx(0.75)
    # not fully 2:4 compliant -> best lossless excludes 2:4; per call min over formats
    best16 = min(lin.bytes["fp16"][f] for f in ("dense", "bitmap", "csr", "coo"))
    assert lin.best_bytes["fp16"] == best16
    summ = prof.summary()
    assert summ["totals"]["operand_input_sparsity"] == pytest.approx(8 / 16)
    tr = summ["totals"]["operand_traffic"]["fp16"]
    assert tr["bytes_per_item"]["dense"] == pytest.approx(16)
    assert tr["bitmap_saving"] == pytest.approx(1 - (2 + 16) / 2 / 16)


def test_conv_activation_channels_last_and_weight_stats():
    conv = nn.Conv2d(4, 8, 3, bias=False)
    with torch.no_grad():
        conv.weight.zero_()
        conv.weight[:, :2] = 1.0  # half of the input channels are zero
    ws = weight_stats(conv.weight, (0.0,), ("fp16",))
    assert ws.rows == 8 and ws.cols == 4 * 9
    assert ws.sparsity == pytest.approx(0.5)
    assert ws.bytes["fp16"]["dense"] == 8 * 36 * 2
    model = nn.Sequential(conv, nn.ReLU())
    prof = SparsityProfiler(model)
    x = torch.randn(3, 4, 6, 6)
    with prof, torch.no_grad():
        model(x)
    r = prof.records["0"]
    assert r.inp.rows_per_item == 36 and r.inp.cols == 4
    assert r.out.rows_per_item == 16 and r.out.cols == 8
    assert r.weight is not None and r.weight.zeros == 8 * 2 * 9


def test_shared_module_called_twice_counts_both_calls():
    relu = nn.ReLU()

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Linear(4, 4)
            self.relu = relu

        def forward(self, x):
            return self.relu(self.a(self.relu(x)))

    net = Net()
    prof = SparsityProfiler(net)
    with prof, torch.no_grad():
        net(torch.randn(2, 4))
    assert prof.records["relu"].inp.calls == 2
    assert prof.records["relu"].inp.numel == 16
    assert prof.items == 2


def test_multihead_attention_is_atomic():
    mha = nn.MultiheadAttention(8, 2, batch_first=True)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = mha

        def forward(self, x):
            return self.attn(x, x, x, need_weights=False)[0]

    net = Net()
    prof = SparsityProfiler(net)
    assert "attn" in prof.records and "attn.out_proj" not in prof.records
    with prof, torch.no_grad():
        net(torch.randn(2, 3, 8))
    assert prof.records["attn"].category == "attention"
    assert prof.records["attn"].inp.numel == 2 * 3 * 8


def test_detach_removes_hooks():
    model = nn.Sequential(nn.Linear(4, 4), nn.ReLU())
    prof = SparsityProfiler(model)
    with prof, torch.no_grad():
        model(torch.randn(1, 4))
    with torch.no_grad():
        model(torch.randn(1, 4))
    assert prof.records["1"].out.calls == 1


def test_categorize():
    assert categorize("layer1.conv1", nn.Conv2d(1, 1, 1)) == "conv"
    assert categorize("model.layers.0.mlp.down_proj", nn.Linear(1, 1)) == "mlp"
    assert categorize("model.layers.0.self_attn.q_proj", nn.Linear(1, 1)) == "attention"
    assert categorize("fc", nn.Linear(1, 1)) == "linear"
    assert categorize("act", nn.GELU()) == "activation"
    assert categorize("ln", nn.LayerNorm(4)) == "norm"
