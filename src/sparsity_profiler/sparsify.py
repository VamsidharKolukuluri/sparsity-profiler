"""Training-free magnitude-threshold activation sparsification.

In the spirit of TEAL (Liu et al., 2024, "Training-Free Activation Sparsity in
Large Language Models", arXiv:2408.14690) and CATS (Lee et al., 2024, "CATS:
Contextually-Aware Thresholding for Sparsity in Large Language Models",
arXiv:2404.08763): the *input* activation of every selected compute operator
(``Conv*d``, ``Linear``, ``MultiheadAttention``) is zeroed wherever
``|x| <= tau_layer``. Each layer's ``tau`` is the ``s``-quantile of ``|x|``
measured on a held-out calibration set, so every sparsified layer hits a
target sparsity ``s`` (in expectation) regardless of its activation scale.

For a ReLU network where a layer is already more than ``s`` sparse, the
quantile is 0 and the strict ``> tau`` mask changes nothing: the method only
adds sparsity beyond what the architecture provides for free.

Simplifications versus the papers (documented in the README): one uniform
target ``s`` for all layers (TEAL additionally optimises per-layer levels with
a greedy search), no custom sparse kernels (we measure accuracy and model
memory traffic, not wall-clock speed-up), and for ``nn.MultiheadAttention``
only the QKV input projection is sparsified (its output projection is called
functionally and cannot be hooked).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import torch
from torch import nn

SPARSIFIABLE_TYPES: tuple[type[nn.Module], ...] = (
    nn.Conv1d,
    nn.Conv2d,
    nn.Linear,
    nn.MultiheadAttention,
)


def default_targets(model: nn.Module, exclude: Iterable[str] = ()) -> dict[str, nn.Module]:
    """All sparsifiable modules, skipping names that match an ``exclude`` entry exactly
    or as a dotted prefix, and skipping submodules of ``nn.MultiheadAttention``."""
    excl = tuple(exclude)
    out: dict[str, nn.Module] = {}
    mha_prefixes: list[str] = []
    for name, mod in model.named_modules():
        if any(name.startswith(p + ".") for p in mha_prefixes):
            continue
        if isinstance(mod, nn.MultiheadAttention):
            mha_prefixes.append(name)
        if not isinstance(mod, SPARSIFIABLE_TYPES):
            continue
        if any(name == e or name.startswith(e + ".") for e in excl):
            continue
        out[name] = mod
    return out


class ActivationSparsifier:
    """Calibrate per-layer magnitude thresholds and apply them with forward pre-hooks."""

    def __init__(
        self,
        targets: dict[str, nn.Module],
        max_samples_per_layer: int = 200_000,
        samples_per_call: int = 25_000,
        seed: int = 0,
    ) -> None:
        self.targets = targets
        self.max_samples = max_samples_per_layer
        self.samples_per_call = samples_per_call
        self.samples: dict[str, list[torch.Tensor]] = {n: [] for n in targets}
        self.call_order: list[str] = []
        self.taus: dict[str, float] = {n: 0.0 for n in targets}
        self.target_sparsity = 0.0
        self._handles: list = []
        self._gen = torch.Generator().manual_seed(seed)

    # ---- calibration -----------------------------------------------------
    def calibrate(self, run: Callable[[], None]) -> None:
        """Run ``run()`` (which performs forward passes) and record ``|x|`` samples."""
        handles = []
        per_call = self.samples_per_call

        def make(name):
            def pre(module, args):
                x = args[0]
                if name not in self.call_order:
                    self.call_order.append(name)
                flat = x.detach().abs().reshape(-1).float().cpu()
                if flat.numel() > per_call:
                    idx = torch.randint(0, flat.numel(), (per_call,), generator=self._gen)
                    flat = flat[idx]
                have = sum(t.numel() for t in self.samples[name])
                if have < self.max_samples:
                    self.samples[name].append(flat[: self.max_samples - have])

            return pre

        for name, mod in self.targets.items():
            handles.append(mod.register_forward_pre_hook(make(name)))
        try:
            with torch.no_grad():
                run()
        finally:
            for h in handles:
                h.remove()
        self._cat = {n: torch.cat(v) for n, v in self.samples.items() if v}
        self.samples = {n: [] for n in self.targets}

    def natural_sparsity(self) -> dict[str, float]:
        """Fraction of exact zeros per layer in the calibration sample."""
        return {n: float((v == 0).float().mean()) for n, v in self._cat.items()}

    def set_target(self, s: float) -> None:
        """Set every layer's threshold to the ``s``-quantile of its calibration ``|x|``."""
        if not 0.0 <= s < 1.0:
            raise ValueError("target sparsity must be in [0, 1)")
        self.target_sparsity = s
        for n in self.targets:
            v = self._cat.get(n)
            if s == 0.0 or v is None:
                self.taus[n] = 0.0
            else:
                self.taus[n] = float(torch.quantile(v, s))

    # ---- application -----------------------------------------------------
    def attach(self) -> ActivationSparsifier:
        if self._handles:
            return self
        for name, mod in self.targets.items():
            self._handles.append(mod.register_forward_pre_hook(self._make_hook(name)))
        return self

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def __enter__(self) -> ActivationSparsifier:
        return self.attach()

    def __exit__(self, *exc) -> None:
        self.detach()

    def _make_hook(self, name: str):
        def pre(module, args):
            tau = self.taus[name]
            if tau <= 0.0 or not args or not isinstance(args[0], torch.Tensor):
                return None
            x = args[0]
            sx = x * (x.abs() > tau)
            if isinstance(module, nn.MultiheadAttention):
                # self-attention passes the same tensor as query, key and value
                return tuple(sx if a is x else a for a in args)
            return (sx, *args[1:])

        return pre
