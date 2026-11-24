import pytest
import torch
from torch import nn

from sparsity_profiler.profiler import SparsityProfiler
from sparsity_profiler.sparsify import ActivationSparsifier, default_targets


def _model():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(16, 64), nn.GELU(), nn.Linear(64, 8))


def test_default_targets_and_exclude():
    m = _model()
    assert list(default_targets(m)) == ["0", "2"]
    assert list(default_targets(m, exclude=["0"])) == ["2"]


def test_calibrated_threshold_hits_target_sparsity():
    m = _model()
    x = torch.randn(256, 16)
    sp = ActivationSparsifier(default_targets(m, exclude=["0"]), samples_per_call=10**6)
    sp.calibrate(lambda: m(x))
    prof = SparsityProfiler(m)
    for s in (0.25, 0.5, 0.75):
        sp.set_target(s)
        prof.reset()
        with sp, prof, torch.no_grad():
            m(x)
        # evaluated on the calibration data itself -> quantile is (almost) exact
        assert prof.records["2"].inp.sparsity == pytest.approx(s, abs=2e-3)
        assert prof.records["0"].inp.sparsity == 0.0  # excluded layer untouched


def test_target_zero_and_relu_natural_sparsity_are_noops():
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, 8))
    x = torch.randn(128, 16)
    with torch.no_grad():
        dense = m(x)
    sp = ActivationSparsifier(default_targets(m), samples_per_call=10**6)
    sp.calibrate(lambda: m(x))
    nat = sp.natural_sparsity()["2"]
    assert 0.3 < nat < 0.7
    sp.set_target(0.0)
    with sp, torch.no_grad():
        torch.testing.assert_close(m(x), dense)
    # below the natural ReLU sparsity the quantile is 0 -> the layer is left untouched
    sp.set_target(nat * 0.9)
    assert sp.taus["2"] == 0.0
    assert sp.taus["0"] > 0.0  # the dense raw-input layer does get a threshold


def test_hooks_removed_after_context():
    m = _model()
    x = torch.randn(32, 16)
    sp = ActivationSparsifier(default_targets(m))
    sp.calibrate(lambda: m(x))
    sp.set_target(0.9)
    with torch.no_grad():
        dense = m(x)
        with sp:
            sparse = m(x)
        after = m(x)
    assert not torch.allclose(dense, sparse)
    torch.testing.assert_close(dense, after)


def test_mha_self_attention_sparsifies_q_k_v_together():
    torch.manual_seed(0)
    mha = nn.MultiheadAttention(8, 2, batch_first=True)
    x = torch.randn(4, 5, 8)
    sp = ActivationSparsifier({"attn": mha}, samples_per_call=10**6)
    sp.calibrate(lambda: mha(x, x, x, need_weights=False))
    sp.set_target(0.5)
    tau = sp.taus["attn"]
    xs = x * (x.abs() > tau)
    with torch.no_grad():
        expected = mha(xs, xs, xs, need_weights=False)[0]
        with sp:
            got = mha(x, x, x, need_weights=False)[0]
    torch.testing.assert_close(got, expected)


def test_invalid_target():
    sp = ActivationSparsifier({})
    sp.calibrate(lambda: None)
    with pytest.raises(ValueError):
        sp.set_target(1.0)
