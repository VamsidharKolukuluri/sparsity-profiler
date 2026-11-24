import math

import pytest

from sparsity_profiler import formats as F


def test_idx_bytes_boundaries():
    assert F.idx_bytes(1) == 1
    assert F.idx_bytes(256) == 1
    assert F.idx_bytes(257) == 2
    assert F.idx_bytes(65536) == 2
    assert F.idx_bytes(65537) == 4
    with pytest.raises(ValueError):
        F.idx_bytes(0)


def test_dense_and_bitmap_bytes():
    # 4x8 matrix, 5 non-zeros, fp16
    assert F.dense_bytes(32, 2) == 64
    assert F.bitmap_bytes(32, 5, 2) == 4 + 10
    # bitmap rounds the mask up to whole bytes
    assert F.bitmap_bytes(9, 0, 1) == 2


def test_csr_coo_bytes():
    # rows=4, cols=8 -> 1-byte column index; 5 row pointers of 4 bytes
    assert F.csr_bytes(4, 8, 5, 2) == 5 * (2 + 1) + 5 * 4
    # coo: value + row idx (1B) + col idx (1B)
    assert F.coo_bytes(4, 8, 5, 2) == 5 * (2 + 1 + 1)
    # wide matrix needs 2-byte column indices
    assert F.csr_bytes(1, 1000, 10, 1) == 10 * (1 + 2) + 2 * 4


def test_two_four_bytes():
    # 16 elements fp16: 8 kept values * 2B + 8 * 2 bits = 16 + 2
    assert F.two_four_bytes(16, 2) == 18
    # int8: 8 + 2
    assert F.two_four_bytes(16, 1) == 10
    # padding up to multiple of 4
    assert F.two_four_bytes(14, 2) == F.two_four_bytes(16, 2)
    # asymptotic ratios: fp16 56.25%, int8 62.5% of dense
    n = 4096
    assert F.two_four_bytes(n, 2) / (2 * n) == pytest.approx(0.5625)
    assert F.two_four_bytes(n, 1) / n == pytest.approx(0.625)


def test_break_even_bitmap_closed_form():
    # bitmap beats dense iff d < 1 - 1/(8b)
    rows, cols = 64, 64
    assert F.break_even_density("bitmap", rows, cols, 2) == pytest.approx(1 - 1 / 16)
    assert F.break_even_density("bitmap", rows, cols, 1) == pytest.approx(1 - 1 / 8)


@pytest.mark.parametrize("fmt", ["bitmap", "csr", "coo"])
@pytest.mark.parametrize("b", [1, 2])
def test_break_even_is_consistent_with_byte_math(fmt, b):
    rows, cols = 32, 128
    n = rows * cols
    d = F.break_even_density(fmt, rows, cols, b)
    below = math.floor(d * n) - 1
    above = math.ceil(d * n) + 1
    dense = F.dense_bytes(n, b)
    if below >= 0:
        assert F.format_bytes(fmt, rows, cols, below, b) < dense
    if above <= n:
        assert F.format_bytes(fmt, rows, cols, above, b) > dense


def test_coo_never_wins_for_int8_with_two_byte_indices():
    # int8 values + 2B row + 2B col -> 5B/nnz: break-even = 1/5
    assert F.break_even_density("coo", 1000, 1000, 1) == pytest.approx(1 / 5)


def test_batched_bytes_equals_sum_of_items():
    rows, cols, b = 3, 16, 2
    nnz_items = [5, 0, 48]
    for fmt in F.FORMATS:
        total = sum(F.format_bytes(fmt, rows, cols, k, b) for k in nnz_items)
        assert F.batched_format_bytes(fmt, 3, rows, cols, sum(nnz_items), b) == total


def test_best_lossless_format():
    # fully dense -> dense wins
    assert F.best_lossless_format(8, 8, 64, 2)[0] == "dense"
    # very sparse -> a compressed format wins
    fmt, size = F.best_lossless_format(8, 8, 1, 2)
    assert fmt in {"csr", "coo", "bitmap"} and size < 128


def test_two_four_storage_equals_bitmap_at_half_density():
    # At exactly 50% density, 2:4 (2-bit index per kept value = 1 bit/element) costs the
    # same as a bitmap (1 bit/element) -- 2:4's benefit is regular compute, not storage.
    for b in (1, 2):
        n = 64 * 64
        assert F.two_four_bytes(n, b) == F.bitmap_bytes(n, n // 2, b)
