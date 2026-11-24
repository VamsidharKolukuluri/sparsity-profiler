"""Forward-hook based operator-level sparsity profiler.

Attach :class:`SparsityProfiler` to any ``torch.nn.Module``; every hooked
operator records, for its input activation and its output activation:

* element count, exact zeros, and near-zeros (``|x| <= t``) for each threshold ``t``;
* 2:4 compliance: fraction of 4-element groups along the channel/hidden axis
  that already contain at least two zeros (i.e. could be stored losslessly in
  NVIDIA-style 2:4 format);
* exact analytic storage bytes in every format of :mod:`sparsity_profiler.formats`
  at fp16 and int8, computed per call and summed.

Only counters are kept (no tensors are retained), so memory overhead is tiny.

Weight sparsity is measured once, statically, for every hooked module that
owns a ``weight`` (or ``in_proj_weight``) parameter.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field

import torch
from torch import nn

from . import formats

DEFAULT_THRESHOLDS: tuple[float, ...] = (1e-3, 1e-2, 1e-1)
DEFAULT_DTYPES: tuple[str, ...] = ("fp16", "int8")
COMPUTE_CATEGORIES = ("conv", "linear", "attention", "mlp")

# Modules whose children are not called through ``Module.__call__`` (the parent
# uses functional ops on the children's parameters), so the parent is the leaf.
ATOMIC_TYPES: tuple[type[nn.Module], ...] = (nn.MultiheadAttention,)
SKIP_TYPES: tuple[type[nn.Module], ...] = (nn.Identity, nn.Dropout)

_ACT_TYPES = (
    nn.ReLU,
    nn.ReLU6,
    nn.GELU,
    nn.SiLU,
    nn.Hardswish,
    nn.Hardsigmoid,
    nn.Sigmoid,
    nn.Tanh,
    nn.LeakyReLU,
    nn.ELU,
)
_NORM_TYPES = (nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)


def categorize(name: str, module: nn.Module) -> str:
    """Map a module to a coarse operator category used for grouping."""
    lname = name.lower()
    cls = type(module).__name__.lower()
    if isinstance(module, nn.MultiheadAttention) or (
        isinstance(module, nn.Linear) and any(k in lname for k in ("attn", "attention"))
    ):
        return "attention"
    if isinstance(module, nn.Linear) and any(k in lname for k in ("mlp", "ffn", "feed_forward")):
        return "mlp"
    if isinstance(module, nn.Conv2d | nn.Conv1d | nn.ConvTranspose2d):
        return "conv"
    if isinstance(module, nn.Linear):
        return "linear"
    if isinstance(module, _ACT_TYPES) or "activation" in cls or cls.endswith("act"):
        return "activation"
    if isinstance(module, _NORM_TYPES) or "norm" in cls:
        return "norm"
    if isinstance(module, nn.Embedding):
        return "embedding"
    if "pool" in cls:
        return "pool"
    return "other"


def view_2d(t: torch.Tensor) -> tuple[int, int, int]:
    """Return ``(batch, rows_per_item, cols)`` of the channels-last 2-D view of ``t``.

    * 4-D ``(B, C, H, W)``  -> rows = H*W, cols = C (channels-last, NHWC)
    * 3-D ``(B, L, D)``     -> rows = L,   cols = D
    * 2-D ``(B, F)``        -> rows = 1,   cols = F
    * 1-D / 0-D             -> batch = 1, rows = 1, cols = numel
    """
    if t.dim() <= 1:
        return 1, 1, max(1, t.numel())
    b = t.shape[0]
    if t.dim() == 4:
        return b, t.shape[2] * t.shape[3], t.shape[1]
    cols = t.shape[-1]
    rows = math.prod(t.shape[1:-1]) if t.dim() > 2 else 1
    return b, rows, cols


def channels_last_matrix(t: torch.Tensor) -> torch.Tensor:
    """Reshape ``t`` to ``(batch*rows, cols)`` consistent with :func:`view_2d`."""
    if t.dim() == 4:
        return t.permute(0, 2, 3, 1).reshape(-1, t.shape[1])
    if t.dim() <= 1:
        return t.reshape(1, -1)
    return t.reshape(-1, t.shape[-1])


def two_four_groups(zero_mask_2d: torch.Tensor) -> tuple[int, int]:
    """Count 4-element groups along the last axis with >= 2 zeros.

    Returns ``(compliant_groups, total_groups)``; a trailing partial group is ignored.
    """
    cols = zero_mask_2d.shape[-1]
    usable = (cols // 4) * 4
    if usable == 0:
        return 0, 0
    g = zero_mask_2d[:, :usable].reshape(-1, 4).sum(dim=1)
    return int((g >= 2).sum().item()), int(g.numel())


@dataclass
class TensorStats:
    """Accumulated statistics for one tensor site (e.g. ``layer1.0.conv1`` input)."""

    calls: int = 0
    items: int = 0
    numel: int = 0
    zeros: int = 0
    near_zero: dict[float, int] = field(default_factory=dict)
    tf_compliant: int = 0
    tf_groups: int = 0
    cols: int = 0
    rows_per_item: int = 0
    bytes: dict[str, dict[str, int]] = field(default_factory=dict)  # dtype -> fmt -> bytes
    best_bytes: dict[str, int] = field(default_factory=dict)  # dtype -> bytes (lossless best)
    shape: tuple[int, ...] = ()

    def update(self, t: torch.Tensor, thresholds: Sequence[float], dtypes: Sequence[str]) -> None:
        t = t.detach()
        batch, rows, cols = view_2d(t)
        zero_mask = t == 0
        z = int(zero_mask.sum().item())
        n = t.numel()
        a = t.abs()
        for th in thresholds:
            self.near_zero[th] = self.near_zero.get(th, 0) + int((a <= th).sum().item())
        mask2d = channels_last_matrix(zero_mask)
        comp, groups = two_four_groups(mask2d)
        self.tf_compliant += comp
        self.tf_groups += groups
        nnz = n - z
        lossless_24 = groups > 0 and comp == groups and (cols % 4 == 0)
        for dt in dtypes:
            b = formats.DTYPE_BYTES[dt]
            per = self.bytes.setdefault(dt, {f: 0 for f in formats.FORMATS})
            sizes = {
                f: formats.batched_format_bytes(f, batch, rows, cols, nnz, b)
                for f in formats.FORMATS
            }
            for f, v in sizes.items():
                per[f] += v
            lossless = {f: v for f, v in sizes.items() if f != "two_four" or lossless_24}
            self.best_bytes[dt] = self.best_bytes.get(dt, 0) + min(lossless.values())
        self.calls += 1
        self.items += batch
        self.numel += n
        self.zeros += z
        self.cols = cols
        self.rows_per_item = rows
        self.shape = tuple(t.shape[1:]) if t.dim() > 1 else tuple(t.shape)

    # ---- derived metrics -------------------------------------------------
    @property
    def density(self) -> float:
        return 1.0 - self.zeros / self.numel if self.numel else float("nan")

    @property
    def sparsity(self) -> float:
        return self.zeros / self.numel if self.numel else float("nan")

    def near_zero_frac(self, th: float) -> float:
        return self.near_zero.get(th, 0) / self.numel if self.numel else float("nan")

    @property
    def two_four_compliance(self) -> float:
        return self.tf_compliant / self.tf_groups if self.tf_groups else float("nan")

    def to_dict(self, n_items: int = 1) -> dict:
        """Serialise; byte counts are divided by ``n_items`` model-level inference items."""
        div = max(1, n_items)
        return {
            "shape": list(self.shape),
            "calls_per_item": self.calls / div,
            "numel_per_item": self.numel / div,
            "density": self.density,
            "sparsity": self.sparsity,
            "near_zero": {str(k): self.near_zero_frac(k) for k in sorted(self.near_zero)},
            "two_four_compliance": self.two_four_compliance,
            "bytes_per_item": {
                dt: {f: v / div for f, v in fm.items()} for dt, fm in self.bytes.items()
            },
            "best_lossless_bytes_per_item": {dt: v / div for dt, v in self.best_bytes.items()},
        }


@dataclass
class WeightStats:
    numel: int
    zeros: int
    near_zero: dict[float, int]
    rows: int
    cols: int
    two_four_compliance: float
    bytes: dict[str, dict[str, int]]

    @property
    def sparsity(self) -> float:
        return self.zeros / self.numel if self.numel else float("nan")

    def to_dict(self) -> dict:
        return {
            "numel": self.numel,
            "sparsity": self.sparsity,
            "near_zero": {str(k): v / self.numel for k, v in sorted(self.near_zero.items())},
            "rows": self.rows,
            "cols": self.cols,
            "two_four_compliance": self.two_four_compliance,
            "bytes": self.bytes,
        }


def weight_stats(
    w: torch.Tensor, thresholds: Sequence[float], dtypes: Sequence[str]
) -> WeightStats:
    """Static weight sparsity. Weights are viewed as ``(out, in * k * k)``; 2:4 groups run
    along the input (reduction) dimension, as in NVIDIA sparse tensor cores."""
    w = w.detach()
    mat = w.reshape(w.shape[0], -1) if w.dim() >= 2 else w.reshape(1, -1)
    rows, cols = mat.shape
    zero = mat == 0
    z = int(zero.sum().item())
    n = mat.numel()
    a = mat.abs()
    nz = {th: int((a <= th).sum().item()) for th in thresholds}
    comp, groups = two_four_groups(zero)
    by = {}
    for dt in dtypes:
        b = formats.DTYPE_BYTES[dt]
        by[dt] = formats.all_format_bytes(rows, cols, n - z, b)
    return WeightStats(
        numel=n,
        zeros=z,
        near_zero=nz,
        rows=rows,
        cols=cols,
        two_four_compliance=comp / groups if groups else float("nan"),
        bytes=by,
    )


def _first_tensor(obj) -> torch.Tensor | None:
    if isinstance(obj, torch.Tensor):
        return obj
    if isinstance(obj, list | tuple):
        for o in obj:
            r = _first_tensor(o)
            if r is not None:
                return r
    if isinstance(obj, dict):
        for o in obj.values():
            r = _first_tensor(o)
            if r is not None:
                return r
    if hasattr(obj, "last_hidden_state"):  # HF ModelOutput
        return obj.last_hidden_state
    return None


def iter_profiled_modules(model: nn.Module) -> Iterable[tuple[str, nn.Module]]:
    """Leaf modules plus atomic composites (e.g. ``nn.MultiheadAttention``)."""
    atomic_prefixes: list[str] = []
    for name, mod in model.named_modules():
        if any(name.startswith(p + ".") for p in atomic_prefixes):
            continue
        if isinstance(mod, SKIP_TYPES):
            continue
        if isinstance(mod, ATOMIC_TYPES):
            atomic_prefixes.append(name)
            yield name, mod
            continue
        if next(iter(mod.children()), None) is None and name:
            yield name, mod


@dataclass
class OpRecord:
    name: str
    op_type: str
    category: str
    order: int = -1
    inp: TensorStats = field(default_factory=TensorStats)
    out: TensorStats = field(default_factory=TensorStats)
    weight: WeightStats | None = None


class SparsityProfiler:
    """Attach forward hooks that accumulate per-operator sparsity statistics.

    Example::

        prof = SparsityProfiler(model)
        with prof:
            for x in loader:
                model(x)
        summary = prof.summary()
    """

    def __init__(
        self,
        model: nn.Module,
        thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
        dtypes: Sequence[str] = DEFAULT_DTYPES,
        include_weights: bool = True,
    ) -> None:
        self.model = model
        self.thresholds = tuple(thresholds)
        self.dtypes = tuple(dtypes)
        self.records: dict[str, OpRecord] = {}
        self._handles: list = []
        self._order = 0
        self.items = 0  # model-level inference items (batch elements) seen
        for name, mod in iter_profiled_modules(model):
            rec = OpRecord(name=name, op_type=type(mod).__name__, category=categorize(name, mod))
            if include_weights:
                w = getattr(mod, "weight", None)
                if w is None:
                    w = getattr(mod, "in_proj_weight", None)
                if isinstance(w, torch.Tensor) and w.dim() >= 1:
                    rec.weight = weight_stats(w, self.thresholds, self.dtypes)
            self.records[name] = rec
        self._modules = dict(iter_profiled_modules(model))

    # ---- hook management --------------------------------------------------
    def attach(self) -> SparsityProfiler:
        if self._handles:
            return self
        self._handles.append(
            self.model.register_forward_pre_hook(self._count_items, with_kwargs=True)
        )
        for name, mod in self._modules.items():
            self._handles.append(mod.register_forward_hook(self._make_hook(name), with_kwargs=True))
        return self

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def __enter__(self) -> SparsityProfiler:
        return self.attach()

    def __exit__(self, *exc) -> None:
        self.detach()

    @contextmanager
    def paused(self):
        self.detach()
        try:
            yield
        finally:
            self.attach()

    def reset(self) -> None:
        for rec in self.records.values():
            rec.inp = TensorStats()
            rec.out = TensorStats()
            rec.order = -1
        self._order = 0
        self.items = 0

    def _count_items(self, module, args, kwargs) -> None:
        x = args[0] if args else next(iter(kwargs.values()), None)
        if isinstance(x, torch.Tensor):
            self.items += int(x.shape[0]) if x.dim() > 0 else 1
        elif isinstance(x, list | tuple):
            self.items += len(x)
        else:
            self.items += 1

    def _make_hook(self, name: str):
        rec = self.records[name]

        def hook(module, args, kwargs, output):
            if rec.order < 0:
                rec.order = self._order
                self._order += 1
            x = _first_tensor(args)
            if x is None:
                x = _first_tensor(kwargs)
            if x is not None and x.is_floating_point():
                rec.inp.update(x, self.thresholds, self.dtypes)
            y = _first_tensor(output)
            if y is not None and y.is_floating_point():
                rec.out.update(y, self.thresholds, self.dtypes)

        return hook

    # ---- results ----------------------------------------------------------
    def ordered_records(self) -> list[OpRecord]:
        recs = [r for r in self.records.values() if r.order >= 0]
        return sorted(recs, key=lambda r: r.order)

    def summary(self) -> dict:
        """JSON-serialisable summary: per-op stats, per-category and model totals."""
        ops = []
        n = max(1, self.items)
        for r in self.ordered_records():
            ops.append(
                {
                    "name": r.name,
                    "op_type": r.op_type,
                    "category": r.category,
                    "order": r.order,
                    "input": r.inp.to_dict(n),
                    "output": r.out.to_dict(n),
                    "weight": r.weight.to_dict() if r.weight else None,
                }
            )
        return {
            "thresholds": list(self.thresholds),
            "dtypes": list(self.dtypes),
            "ops": ops,
            "items_seen": self.items,
            "categories": self.category_summary(),
            "totals": self.totals(),
        }

    def category_summary(self) -> dict[str, dict]:
        cats: dict[str, dict] = {}
        for r in self.ordered_records():
            c = cats.setdefault(
                r.category,
                {
                    "ops": 0,
                    "in_numel": 0,
                    "in_zeros": 0,
                    "out_numel": 0,
                    "out_zeros": 0,
                    "w_numel": 0,
                    "w_zeros": 0,
                },
            )
            c["ops"] += 1
            c["in_numel"] += r.inp.numel
            c["in_zeros"] += r.inp.zeros
            c["out_numel"] += r.out.numel
            c["out_zeros"] += r.out.zeros
            if r.weight:
                c["w_numel"] += r.weight.numel
                c["w_zeros"] += r.weight.zeros
        for c in cats.values():
            c["input_sparsity"] = c["in_zeros"] / c["in_numel"] if c["in_numel"] else None
            c["output_sparsity"] = c["out_zeros"] / c["out_numel"] if c["out_numel"] else None
            c["weight_sparsity"] = c["w_zeros"] / c["w_numel"] if c["w_numel"] else None
        return cats

    def totals(self) -> dict:
        """Model-level activation-traffic estimate.

        *Operand traffic* = bytes of every input activation read by a compute op
        (conv / linear / attention / mlp), per inference item. This approximates
        the activation bytes a MAC array must fetch, assuming no on-chip reuse
        across operators (an upper bound; see README limitations).
        """
        compute = [r for r in self.ordered_records() if r.category in COMPUTE_CATEGORIES]
        out: dict = {"compute_ops": len(compute)}
        numel = sum(r.inp.numel for r in compute)
        zeros = sum(r.inp.zeros for r in compute)
        out["operand_input_sparsity"] = zeros / numel if numel else None
        nz = {}
        for th in self.thresholds:
            s = sum(r.inp.near_zero.get(th, 0) for r in compute)
            nz[str(th)] = s / numel if numel else None
        out["operand_input_near_zero"] = nz
        n = max(1, self.items)
        traffic = {}
        for dt in self.dtypes:
            per_fmt = {f: 0.0 for f in formats.FORMATS}
            best = 0.0
            for r in compute:
                if not r.inp.calls:
                    continue
                for f in formats.FORMATS:
                    per_fmt[f] += r.inp.bytes[dt][f] / n
                best += r.inp.best_bytes[dt] / n
            dense = per_fmt["dense"]
            traffic[dt] = {
                "bytes_per_item": per_fmt,
                "best_lossless_bytes_per_item": best,
                "best_lossless_saving": 1 - best / dense if dense else None,
                "bitmap_saving": 1 - per_fmt["bitmap"] / dense if dense else None,
            }
        out["operand_traffic"] = traffic
        out["items_seen"] = self.items
        return out
