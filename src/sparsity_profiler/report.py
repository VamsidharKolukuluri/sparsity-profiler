"""Figures and a markdown report built from ``results/<model>/{profile,sweep}.json``."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import formats as F  # noqa: E402
from .profiler import COMPUTE_CATEGORIES  # noqa: E402

MODEL_ORDER = [
    "resnet50",
    "mobilenet_v2",
    "mobilenet_v3_large",
    "ssdlite320_mobilenet_v3_large",
    "vit_b_16",
    "qwen2.5-0.5b",
]
SHORT = {
    "resnet50": "ResNet-50",
    "mobilenet_v2": "MobileNetV2",
    "mobilenet_v3_large": "MobileNetV3-L",
    "ssdlite320_mobilenet_v3_large": "SSDlite-MBv3",
    "vit_b_16": "ViT-B/16",
    "qwen2.5-0.5b": "Qwen2.5-0.5B",
}
# fixed categorical order (one hue per model, never cycled) + marker as secondary encoding
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
MARKERS = ["o", "s", "^", "D", "v", "P"]
FMT_COLORS = {"bitmap": "#2a78d6", "csr": "#eb6834", "coo": "#1baf7a", "two_four": "#eda100"}
INK, MUTED, GRID = "#222222", "#6b6b6b", "#e4e4e4"


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 130,
            "font.size": 9,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "lines.linewidth": 2,
            "lines.markersize": 5,
            "legend.frameon": False,
        }
    )


def _load(out: Path, kind: str) -> dict[str, dict]:
    res = {}
    for m in MODEL_ORDER:
        p = out / m / f"{kind}.json"
        if p.exists():
            res[m] = json.loads(p.read_text())
    return res


def _compute_ops(prof: dict) -> list[dict]:
    return [o for o in prof["ops"] if o["category"] in COMPUTE_CATEGORIES]


def _two_four(prof: dict) -> float:
    ops = _compute_ops(prof)
    w = np.array([o["input"]["numel_per_item"] for o in ops])
    c = np.array([o["input"]["two_four_compliance"] for o in ops], dtype=float)
    ok = ~np.isnan(c)
    return float((w[ok] * c[ok]).sum() / w[ok].sum()) if ok.any() else float("nan")


def _weight_sparsity(prof: dict) -> float:
    n = z = 0.0
    for o in prof["ops"]:
        if o["weight"]:
            n += o["weight"]["numel"]
            z += o["weight"]["sparsity"] * o["weight"]["numel"]
    return z / n if n else float("nan")


# ----------------------------------------------------------------------------- figures
def fig_layer_sparsity(profiles: dict, path: Path) -> None:
    n = len(profiles)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(11, 3.0 * rows), squeeze=False)
    for ax, (m, p) in zip(axes.flat, profiles.items(), strict=False):
        ops = _compute_ops(p)
        x = np.arange(len(ops))
        zs = [o["input"]["sparsity"] for o in ops]
        nz = [o["input"]["near_zero"].get("0.01", np.nan) for o in ops]
        ax.plot(x, nz, color="#86b6ef", lw=1.5, label="|x| ≤ 0.01")
        ax.plot(x, zs, color="#1c5cab", lw=1.5, label="exact zero")
        ax.set_ylim(0, 1)
        ax.set_title(f"{SHORT[m]} ({p['meta']['activation']})", loc="left")
        ax.set_xlabel("compute op (forward order)")
        ax.set_ylabel("input sparsity")
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    axes.flat[0].legend(loc="upper left")
    fig.suptitle(
        "Per-operator input-activation sparsity of conv/linear/attention ops (real inputs)",
        x=0.01,
        ha="left",
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_heatmap(profiles: dict, path: Path, bins: int = 24) -> None:
    mat = []
    for p in profiles.values():
        zs = np.array([o["input"]["sparsity"] for o in _compute_ops(p)])
        idx = np.linspace(0, len(zs), bins + 1).astype(int)
        mat.append(
            [zs[a:b].mean() if b > a else np.nan for a, b in zip(idx[:-1], idx[1:], strict=True)]
        )
    fig, ax = plt.subplots(figsize=(10, 0.45 * len(mat) + 1.2))
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("blue", ["#f4f8fd", "#86b6ef", "#2a78d6", "#0d366b"])
    im = ax.imshow(np.array(mat), aspect="auto", cmap=cmap, vmin=0, vmax=1)
    ax.set_yticks(range(len(mat)), [SHORT[m] for m in profiles])
    ax.set_xticks([0, bins - 1], ["input", "output"])
    ax.set_xlabel(f"network depth (compute ops binned into {bins} groups)")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("exact-zero fraction")
    ax.set_title("Activation sparsity vs. depth", loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_format_savings(profiles: dict, path: Path) -> None:
    # 2:4 is omitted: it is lossy unless every 4-group already has 2 zeros (see table)
    fmts = ["bitmap", "csr", "coo"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    for ax, dt in zip(axes, ("fp16", "int8"), strict=True):
        x = np.arange(len(profiles))
        w = 0.8 / (len(fmts) + 1)
        for k, f in enumerate(fmts + ["best"]):
            vals = []
            for p in profiles.values():
                tr = p["totals"]["operand_traffic"][dt]
                b = tr["best_lossless_bytes_per_item"] if f == "best" else tr["bytes_per_item"][f]
                vals.append(b / tr["bytes_per_item"]["dense"])
            color = "#444444" if f == "best" else FMT_COLORS[f]
            label = "best lossless (per op)" if f == "best" else f
            ax.bar(x + (k - 1.5) * w, vals, w * 0.9, color=color, label=label)
        ax.axhline(1, color=INK, lw=1)
        ax.set_xticks(x, [SHORT[m] for m in profiles], rotation=20, ha="right")
        ax.set_title(f"{dt}: activation operand bytes / dense", loc="left")
        ax.set_ylim(0, 2.2)
    axes[0].set_ylabel("relative bytes (1.0 = dense; clipped at 2.2)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path)
    plt.close(fig)


def fig_break_even(profiles: dict, path: Path) -> None:
    """Relative footprint vs. density for each format, with each model's measured density."""
    rows, cols = 3136, 256  # e.g. a 56x56x256 ResNet feature map (channels-last)
    d = np.linspace(0, 1, 201)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, dt in zip(axes, ("fp16", "int8"), strict=True):
        b = F.DTYPE_BYTES[dt]
        dense = rows * cols * b
        for f in ("bitmap", "csr", "coo", "two_four"):
            y = [F.format_bytes(f, rows, cols, int(v * rows * cols), b) / dense for v in d]
            if f == "two_four":  # only lossless for density <= 0.5
                y = [v if dd <= 0.5 else np.nan for v, dd in zip(y, d, strict=True)]
            ax.plot(d, y, color=FMT_COLORS[f], label=f)
        ax.axhline(1, color=INK, lw=1)
        for i, (m, p) in enumerate(profiles.items()):
            dens = 1 - p["totals"]["operand_input_sparsity"]
            ax.axvline(dens, color=COLORS[i], lw=1, ls=":")
            ax.text(dens, 1.9 - 0.13 * i, SHORT[m], color=INK, fontsize=7, ha="center")
        ax.set_ylim(0, 2.0)
        ax.set_xlabel("activation density (non-zero fraction)")
        ax.set_title(f"{dt}: storage vs density ({rows}x{cols} tensor)", loc="left")
    axes[0].set_ylabel("bytes / dense bytes")
    axes[0].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _quality(row: dict, base: dict) -> float:
    """Quality retained relative to dense (1.0 = unchanged); ppl uses base/value."""
    if row["metric"] == "perplexity":
        return base["value"] / row["value"]
    return row["value"] / base["value"] if base["value"] else float("nan")


def fig_sweep(sweeps: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for m, s in sweeps.items():
        rows = s["rows"]
        base = rows[0]
        x1 = [r["sparsified_layer_input_sparsity"] for r in rows]
        x2 = [r["best_fp16_saving"] for r in rows]
        q = [_quality(r, base) for r in rows]
        kw = dict(color=COLORS[MODEL_ORDER.index(m)], marker=MARKERS[MODEL_ORDER.index(m)])
        axes[0].plot(x1, q, label=SHORT[m], **kw)
        axes[1].plot(x2, q, label=SHORT[m], **kw)
    axes[0].set_xlabel("achieved input sparsity of sparsified ops")
    axes[1].set_xlabel("est. activation operand traffic saved (fp16, best lossless format)")
    for ax in axes:
        ax.set_ylabel("quality retained vs dense")
        ax.set_ylim(0, 1.05)
        ax.set_xlim(0, 1)
    axes[0].set_title("Threshold sweep: quality vs sparsity", loc="left")
    axes[1].set_title("Quality vs memory-traffic saving", loc="left")
    axes[1].legend(loc="lower left")
    fig.text(
        0.01,
        0.01,
        "quality = top-1 / dense top-1 (classifiers), F1 vs dense detections (SSDlite), "
        "dense ppl / ppl (Qwen)",
        fontsize=7,
        color=MUTED,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path)
    plt.close(fig)


# ----------------------------------------------------------------------------- tables
def _pct(v) -> str:
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{100 * v:.1f}%"


def profile_table(profiles: dict) -> str:
    hdr = (
        "| Model | Act. | Params | Dense quality | Operand input sparsity (=0) "
        "| near-zero (abs ≤ 0.01) | 2:4-compliant groups | Weight sparsity "
        "| Dense fp16 act. MB/inf | "
        "Best lossless fp16 saving | Bitmap fp16 saving | Best lossless int8 saving |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|\n"
    )
    lines = []
    for m, p in profiles.items():
        t = p["totals"]
        tr16, tr8 = t["operand_traffic"]["fp16"], t["operand_traffic"]["int8"]
        met = p["metric"]
        q = (
            f"ppl {met['value']:.2f}"
            if met["metric"] == "perplexity"
            else ("(reference)" if met["metric"] == "det_agreement_f1" else f"{_pct(met['value'])}")
        )
        lines.append(
            f"| {SHORT[m]} | {p['meta']['activation']} | {p['meta']['params'] / 1e6:.1f}M | {q} "
            f"| {_pct(t['operand_input_sparsity'])} | {_pct(t['operand_input_near_zero']['0.01'])} "
            f"| {_pct(_two_four(p))} | {_pct(_weight_sparsity(p))} "
            f"| {tr16['bytes_per_item']['dense'] / 1e6:.2f} | {_pct(tr16['best_lossless_saving'])} "
            f"| {_pct(tr16['bitmap_saving'])} | {_pct(tr8['best_lossless_saving'])} |"
        )
    return hdr + "\n".join(lines) + "\n"


def category_table(profiles: dict) -> str:
    cats = ["conv", "linear", "attention", "mlp", "activation", "norm"]
    hdr = "| Model | " + " | ".join(cats) + " |\n|---|" + "---|" * len(cats) + "\n"
    lines = []
    for m, p in profiles.items():
        c = p["categories"]
        cells = [_pct(c[k]["input_sparsity"]) if k in c else "–" for k in cats]
        lines.append(f"| {SHORT[m]} | " + " | ".join(cells) + " |")
    return hdr + "\n".join(lines) + "\n"


def sweep_table(sweeps: dict) -> str:
    out = []
    for m, s in sweeps.items():
        rows = s["rows"]
        met = rows[0]["metric"]
        out.append(f"**{SHORT[m]}** ({met}; {s['meta']['samples']})\n")
        out.append(
            f"| target | achieved sparsity (sparsified ops) | {met} | fp16 traffic saved "
            "(best lossless) | int8 traffic saved |\n|---|---|---|---|---|"
        )
        for r in rows:
            v = f"{r['value']:.2f}" if met == "perplexity" else f"{100 * r['value']:.1f}%"
            out.append(
                f"| {r['target']:.2f} | {_pct(r['sparsified_layer_input_sparsity'])} | {v} "
                f"| {_pct(r['best_fp16_saving'])} | {_pct(r['best_int8_saving'])} |"
            )
        out.append("")
    return "\n".join(out) + "\n"


def pareto_summary(sweeps: dict, tol: float = 0.01) -> str:
    """Largest fp16 traffic saving whose quality stays within ``tol`` (relative) of dense."""
    hdr = (
        "| Model | Dense quality | Saving at dense (natural sparsity) "
        f"| Max saving with ≤{tol:.0%} relative quality loss "
        "| at target / achieved sparsity |\n|---|---|---|---|---|\n"
    )
    lines = []
    for m, s in sweeps.items():
        rows = s["rows"]
        base = rows[0]
        ok = [r for r in rows if _quality(r, base) >= 1 - tol]
        best = max(ok, key=lambda r: r["best_fp16_saving"])
        dq = f"ppl {base['value']:.2f}" if base["metric"] == "perplexity" else _pct(base["value"])
        lines.append(
            f"| {SHORT[m]} | {dq} | {_pct(base['best_fp16_saving'])} "
            f"| {_pct(best['best_fp16_saving'])} | {best['target']:.2f} / "
            f"{_pct(best['sparsified_layer_input_sparsity'])} |"
        )
    return hdr + "\n".join(lines) + "\n"


def build_report(out: Path) -> Path:
    _style()
    profiles = _load(out, "profile")
    sweeps = _load(out, "sweep")
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    parts = ["# Sparsity profiler results\n", "_Generated by `sparsity-profiler report`._\n"]
    if profiles:
        fig_layer_sparsity(profiles, figs / "layer_sparsity.png")
        fig_heatmap(profiles, figs / "depth_heatmap.png")
        fig_format_savings(profiles, figs / "format_savings.png")
        fig_break_even(profiles, figs / "break_even.png")
        parts += [
            "## Operator-level profile\n",
            "\n".join(f"- {SHORT[m]}: {p['meta']['samples']}" for m, p in profiles.items()),
            "\n",
            profile_table(profiles),
            "\n### Input sparsity by operator category\n",
            category_table(profiles),
            "\n![per-layer](figures/layer_sparsity.png)\n",
            "![heatmap](figures/depth_heatmap.png)\n",
            "![formats](figures/format_savings.png)\n",
            "![break-even](figures/break_even.png)\n",
        ]
    if sweeps:
        fig_sweep(sweeps, figs / "sweep_pareto.png")
        parts += [
            "## Magnitude-threshold sparsification sweep\n",
            pareto_summary(sweeps),
            "\n![sweep](figures/sweep_pareto.png)\n",
            sweep_table(sweeps),
        ]
    path = out / "REPORT.md"
    path.write_text("\n".join(parts))
    return path
