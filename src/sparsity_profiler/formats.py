"""Analytic memory model for dense vs. sparse tensor storage formats.

All functions are pure arithmetic on element counts, so they can be unit-tested
exactly and reused for weights or activations. A tensor is viewed as a 2-D
matrix of shape ``(rows, cols)``; for activations the profiler uses a
channels-last view (``cols`` = channel / hidden dimension), which is the layout
most sparse accelerators compress along.

Formats modelled
----------------
dense
    ``N * b`` bytes (``b`` = bytes per value, e.g. 2 for fp16, 1 for int8).
bitmap
    One presence bit per element plus packed non-zero values:
    ``ceil(N / 8) + nnz * b``.
csr
    Values + column indices + row pointers:
    ``nnz * (b + idx_bytes(cols)) + (rows + 1) * ptr_bytes``.
coo
    Values + (row, col) index pair per non-zero:
    ``nnz * (b + idx_bytes(rows) + idx_bytes(cols))``.
two_four
    NVIDIA-style 2:4 structured sparsity: half of the values are stored plus a
    2-bit position index per stored value: ``N/2 * b + ceil(N/2 * 2 / 8)``.
    The footprint is independent of the data; it is *lossless* only if every
    group of 4 consecutive elements along ``cols`` contains at least 2 zeros.

Index widths are the smallest of {1, 2, 4} bytes able to address the
dimension (``idx_bytes``); row pointers are 4 bytes (int32). These are modelling
choices, not measurements of any specific hardware.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

DTYPE_BYTES = {"fp32": 4, "fp16": 2, "bf16": 2, "int8": 1}
FORMATS = ("dense", "bitmap", "csr", "coo", "two_four")
PTR_BYTES = 4


def idx_bytes(dim: int) -> int:
    """Smallest power-of-two byte width (1, 2 or 4) that can index ``dim`` positions."""
    if dim <= 0:
        raise ValueError("dim must be positive")
    if dim <= 2**8:
        return 1
    if dim <= 2**16:
        return 2
    return 4


@dataclass(frozen=True)
class TensorShape2D:
    rows: int
    cols: int

    @property
    def numel(self) -> int:
        return self.rows * self.cols


def dense_bytes(numel: int, b: int) -> int:
    return numel * b


def bitmap_bytes(numel: int, nnz: int, b: int) -> int:
    return math.ceil(numel / 8) + nnz * b


def csr_bytes(rows: int, cols: int, nnz: int, b: int) -> int:
    return nnz * (b + idx_bytes(cols)) + (rows + 1) * PTR_BYTES


def coo_bytes(rows: int, cols: int, nnz: int, b: int) -> int:
    return nnz * (b + idx_bytes(rows) + idx_bytes(cols))


def two_four_bytes(numel: int, b: int) -> int:
    """2:4 structured footprint (data-independent). ``numel`` is padded up to a multiple of 4."""
    padded = math.ceil(numel / 4) * 4
    kept = padded // 2
    return kept * b + math.ceil(kept * 2 / 8)


def format_bytes(fmt: str, rows: int, cols: int, nnz: int, b: int) -> int:
    numel = rows * cols
    if fmt == "dense":
        return dense_bytes(numel, b)
    if fmt == "bitmap":
        return bitmap_bytes(numel, nnz, b)
    if fmt == "csr":
        return csr_bytes(rows, cols, nnz, b)
    if fmt == "coo":
        return coo_bytes(rows, cols, nnz, b)
    if fmt == "two_four":
        return two_four_bytes(numel, b)
    raise ValueError(f"unknown format {fmt!r}")


def all_format_bytes(rows: int, cols: int, nnz: int, b: int) -> dict[str, int]:
    return {f: format_bytes(f, rows, cols, nnz, b) for f in FORMATS}


def break_even_density(fmt: str, rows: int, cols: int, b: int) -> float:
    """Density ``d = nnz / N`` below which ``fmt`` is smaller than dense.

    Returns 0.0 if the format can never beat dense, and for ``two_four`` returns
    0.5 (the maximum density at which 2:4 can be lossless) if its fixed
    footprint is smaller than dense.
    """
    n = rows * cols
    dense = n * b
    if fmt == "dense":
        return 1.0
    if fmt == "bitmap":
        d = (dense - math.ceil(n / 8)) / (n * b)
    elif fmt == "csr":
        d = (dense - (rows + 1) * PTR_BYTES) / (n * (b + idx_bytes(cols)))
    elif fmt == "coo":
        d = dense / (n * (b + idx_bytes(rows) + idx_bytes(cols)))
    elif fmt == "two_four":
        return 0.5 if two_four_bytes(n, b) < dense else 0.0
    else:
        raise ValueError(f"unknown format {fmt!r}")
    return max(0.0, min(1.0, d))


def best_lossless_format(
    rows: int, cols: int, nnz: int, b: int, two_four_ok: bool = False
) -> tuple[str, int]:
    """Smallest lossless format for this tensor. 2:4 only counts if ``two_four_ok``."""
    sizes = all_format_bytes(rows, cols, nnz, b)
    if not two_four_ok:
        sizes.pop("two_four")
    fmt = min(sizes, key=lambda k: (sizes[k], k != "dense"))
    return fmt, sizes[fmt]


def batched_format_bytes(
    fmt: str, batch: int, rows_per_item: int, cols: int, nnz_total: int, b: int
) -> int:
    """Exact bytes to store ``batch`` independent tensors of shape ``(rows_per_item, cols)``.

    Each item is compressed separately (as a per-inference activation would be),
    so per-item overheads (bitmap rounding, CSR row pointers) are paid ``batch``
    times while the per-non-zero cost depends only on the total ``nnz``.
    """
    n = rows_per_item * cols
    if fmt == "dense":
        return batch * n * b
    if fmt == "bitmap":
        return batch * math.ceil(n / 8) + nnz_total * b
    if fmt == "csr":
        return nnz_total * (b + idx_bytes(cols)) + batch * (rows_per_item + 1) * PTR_BYTES
    if fmt == "coo":
        return nnz_total * (b + idx_bytes(rows_per_item) + idx_bytes(cols))
    if fmt == "two_four":
        return batch * two_four_bytes(n, b)
    raise ValueError(f"unknown format {fmt!r}")
