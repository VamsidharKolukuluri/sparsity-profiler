"""Interactive results explorer: a self-contained static page built from ``results/``.

``build_site`` reads only the committed result files (``results/<model>/profile.json`` and
``sweep.json``) plus the "Key findings" and "Limitations" bullets of ``README.md``, and writes
one ``index.html`` with inline CSS, JS and data (no CDN, no build step, works offline).
``serve`` exposes that directory on ``127.0.0.1`` with the standard-library HTTP server.
"""

from __future__ import annotations

import html
import json
import math
import re
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import formats as F
from .profiler import COMPUTE_CATEGORIES
from .report import MODEL_ORDER, SHORT, _pct, _quality, _two_four, _weight_sparsity

STATIC = Path(__file__).parent / "explorer_static"
FORMATS = ("bitmap", "csr", "coo", "two_four")
DTYPES = ("fp16", "int8")
QUALITY_TOL = 0.01  # "within 1 % relative quality" (same rule as report.pareto_summary)
HEATMAP_BINS = 24
CATEGORY_ORDER = [
    "conv",
    "linear",
    "attention",
    "mlp",
    "activation",
    "norm",
    "pool",
    "embedding",
    "other",
]


# ----------------------------------------------------------------------------- helpers
def _clean(o):
    """Replace NaN/inf with None so the payload is strict JSON."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [_clean(v) for v in o]
    return o


def _load_json(p: Path) -> dict:
    return json.loads(p.read_text())


def _view_2d(shape: list[int]) -> tuple[int, int]:
    """(rows, cols) per item for a recorded per-item ``shape`` (batch axis excluded).

    Mirrors ``profiler.view_2d``: (C, H, W) -> (H*W, C) channels-last, (L, D) -> (L, D),
    (F,) -> (1, F).
    """
    if len(shape) == 3:
        c, h, w = shape
        return h * w, c
    if len(shape) == 2:
        return shape[0], shape[1]
    return 1, max(1, math.prod(shape))


def _metric_label(metric: str) -> str:
    return {
        "top1_imagenette": "top-1 (Imagenette)",
        "det_agreement_f1": "detection agreement F1 vs dense",
        "perplexity": "perplexity (WikiText-2)",
    }.get(metric, metric)


def _fmt_quality(metric: dict) -> str:
    if metric["metric"] == "perplexity":
        return f"ppl {metric['value']:.2f}"
    if metric["metric"] == "det_agreement_f1":
        return "(reference)"
    return f"{_pct(metric['value'])} top-1"


# ----------------------------------------------------------------------------- data model
def _break_even(ops: list[dict]) -> dict:
    """Model-level bytes(density) = a + b * density for each format, per dtype.

    Every format's footprint is affine in nnz, so summing each compute op's coefficients
    (weighted by calls per inference) gives the exact whole-model curve, and the
    break-even density is where it crosses dense.
    """
    out = {}
    for dt in DTYPES:
        bpv = F.DTYPE_BYTES[dt]
        coef = {f: [0.0, 0.0] for f in ("dense", *FORMATS)}
        for o in ops:
            shape = o["input"]["shape"]
            rows, cols = _view_2d(shape)
            n = rows * cols
            k = o["input"]["numel_per_item"] / n  # tensors of this shape per inference
            coef["dense"][0] += k * n * bpv
            coef["bitmap"][0] += k * math.ceil(n / 8)
            coef["bitmap"][1] += k * n * bpv
            coef["csr"][0] += k * (rows + 1) * F.PTR_BYTES
            coef["csr"][1] += k * n * (bpv + F.idx_bytes(cols))
            coef["coo"][1] += k * n * (bpv + F.idx_bytes(rows) + F.idx_bytes(cols))
            coef["two_four"][0] += k * F.two_four_bytes(n, bpv)
        dense = coef["dense"][0]
        be = {}
        for f in ("bitmap", "csr", "coo"):
            a, b = coef[f]
            be[f] = max(0.0, min(1.0, (dense - a) / b)) if b else 0.0
        # 2:4 has a fixed footprint; it can only be lossless at density <= 0.5
        be["two_four"] = 0.5 if coef["two_four"][0] < dense else 0.0
        out[dt] = {"coef": coef, "break_even": be}
    return out


def _model_data(key: str, prof: dict | None, sweep: dict | None) -> dict:
    d: dict = {"key": key, "name": SHORT.get(key, key)}
    if prof is not None:
        t = prof["totals"]
        ops = [o for o in prof["ops"] if o["category"] in COMPUTE_CATEGORIES]
        d.update(
            activation=prof["meta"]["activation"],
            params=prof["meta"]["params"],
            weights=prof["meta"].get("weights"),
            samples=prof["meta"]["samples"],
            metric={
                "metric": prof["metric"]["metric"],
                "label": _metric_label(prof["metric"]["metric"]),
                "value": prof["metric"]["value"],
                "display": _fmt_quality(prof["metric"]),
            },
            sparsity=t["operand_input_sparsity"],
            density=1 - t["operand_input_sparsity"],
            near_zero=t["operand_input_near_zero"].get("0.01"),
            two_four=_two_four(prof),
            weight_sparsity=_weight_sparsity(prof),
            compute_ops=t["compute_ops"],
            traffic={
                dt: {
                    **t["operand_traffic"][dt]["bytes_per_item"],
                    "best": t["operand_traffic"][dt]["best_lossless_bytes_per_item"],
                    "best_saving": t["operand_traffic"][dt]["best_lossless_saving"],
                    "bitmap_saving": t["operand_traffic"][dt]["bitmap_saving"],
                }
                for dt in DTYPES
            },
            ops=[
                {
                    "name": o["name"],
                    "type": o["op_type"],
                    "cat": o["category"],
                    "shape": o["input"]["shape"],
                    "sparsity": o["input"]["sparsity"],
                    "near_zero": o["input"]["near_zero"].get("0.01"),
                    "two_four": o["input"]["two_four_compliance"],
                    "dense16": o["input"]["bytes_per_item"]["fp16"]["dense"],
                    "best16": o["input"]["best_lossless_bytes_per_item"]["fp16"],
                }
                for o in ops
            ],
            categories=[
                {
                    "cat": c,
                    "ops": v["ops"],
                    "input_sparsity": v["input_sparsity"],
                    "compute": c in COMPUTE_CATEGORIES,
                }
                for c, v in sorted(
                    prof["categories"].items(),
                    key=lambda kv: (
                        CATEGORY_ORDER.index(kv[0])
                        if kv[0] in CATEGORY_ORDER
                        else len(CATEGORY_ORDER)
                    ),
                )
            ],
            heatmap=_heatmap([o["input"]["sparsity"] for o in ops]),
            formats=_break_even(ops),
        )
    if sweep is not None:
        rows = sweep["rows"]
        base = rows[0]
        q = [_quality(r, base) for r in rows]
        ok = [i for i, r in enumerate(rows) if q[i] >= 1 - QUALITY_TOL]
        best = max(ok, key=lambda i: rows[i]["best_fp16_saving"]) if ok else None
        d["sweep"] = {
            "samples": sweep["meta"]["samples"],
            "metric": base["metric"],
            "metric_label": _metric_label(base["metric"]),
            "best_index": best,
            "rows": [
                {
                    "target": r["target"],
                    "achieved": r["sparsified_layer_input_sparsity"],
                    "value": r["value"],
                    "quality": q[i],
                    "fp16_saving": r["best_fp16_saving"],
                    "int8_saving": r["best_int8_saving"],
                }
                for i, r in enumerate(rows)
            ],
        }
    return d


def _heatmap(zs: list[float], bins: int = HEATMAP_BINS) -> list[float | None]:
    """Mean exact-zero input sparsity of compute ops binned by depth (as in report.fig_heatmap)."""
    n = len(zs)
    edges = [round(i * n / bins) for i in range(bins + 1)]
    out: list[float | None] = []
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        out.append(sum(zs[a:b]) / (b - a) if b > a else None)
    return out


def collect(results: Path) -> dict:
    """Everything the page shows, derived from the committed files under ``results``."""
    models = []
    for m in MODEL_ORDER:
        pp, sp = results / m / "profile.json", results / m / "sweep.json"
        if not pp.exists() and not sp.exists():
            continue
        models.append(
            _model_data(
                m,
                _load_json(pp) if pp.exists() else None,
                _load_json(sp) if sp.exists() else None,
            )
        )
    if not models:
        raise FileNotFoundError(f"no results/<model>/profile.json or sweep.json under {results}")
    readme = results.parent / "README.md"
    text = readme.read_text() if readme.exists() else ""
    return {
        "models": models,
        "findings": _md_bullets(text, "### Key findings"),
        "limitations": _md_bullets(text, "## Limitations"),
        "quality_tol": QUALITY_TOL,
    }


# ----------------------------------------------------------------------------- README text
def _md_inline(s: str) -> str:
    s = html.escape(s, quote=False)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<em>\1</em>", s)
    s = re.sub(r"\[([^\]]+)\]\(#[^)]*\)", r"\1", s)  # drop in-README anchors
    return s


def _md_bullets(text: str, heading: str) -> list[str]:
    """Top-level ``- `` bullets of the section that starts with ``heading`` (as HTML)."""
    lines = text.splitlines()
    try:
        start = next(i for i, ln in enumerate(lines) if ln.strip() == heading)
    except StopIteration:
        return []
    items: list[str] = []
    for ln in lines[start + 1 :]:
        if ln.startswith("#"):
            break
        if ln.startswith("- "):
            items.append(ln[2:].strip())
        elif items and ln.startswith("  ") and ln.strip():
            items[-1] += " " + ln.strip()
    return [_md_inline(i) for i in items]


# ----------------------------------------------------------------------------- page
def _overview_rows(data: dict) -> str:
    out = []
    for m in data["models"]:
        if "traffic" not in m:
            continue
        best = None
        if m.get("sweep") and m["sweep"]["best_index"] is not None:
            best = m["sweep"]["rows"][m["sweep"]["best_index"]]
        cells = [
            f'<th scope="row"><button class="link" data-pick="{m["key"]}">'
            f"{html.escape(m['name'])}</button></th>",
            f"<td>{html.escape(m['activation'])}</td>",
            f"<td>{html.escape(m['metric']['display'])}</td>",
            f'<td class="num" data-k="sparsity">{_pct(m["sparsity"])}</td>',
            f'<td class="num" data-k="near_zero">{_pct(m["near_zero"])}</td>',
            f'<td class="num" data-k="dense16">{m["traffic"]["fp16"]["dense"] / 1e6:.2f}</td>',
            f'<td class="num" data-k="best16">{_pct(m["traffic"]["fp16"]["best_saving"])}</td>',
            f'<td class="num" data-k="best8">{_pct(m["traffic"]["int8"]["best_saving"])}</td>',
            f'<td class="num" data-k="sweep16">{_pct(best["fp16_saving"]) if best else "–"}</td>',
        ]
        out.append(f'<tr data-model="{m["key"]}">' + "".join(cells) + "</tr>")
    return "\n".join(out)


def render(data: dict) -> str:
    payload = json.dumps(_clean(data), allow_nan=False, separators=(",", ":"))
    payload = payload.replace("</", "<\\/")
    tpl = (STATIC / "template.html").read_text()
    names = ", ".join(m["name"] for m in data["models"])
    return (
        tpl.replace("{{CSS}}", (STATIC / "style.css").read_text())
        .replace("{{JS}}", (STATIC / "app.js").read_text())
        .replace("{{OVERVIEW_ROWS}}", _overview_rows(data))
        .replace("{{FINDINGS}}", "\n".join(f"<li>{s}</li>" for s in data["findings"]))
        .replace("{{LIMITATIONS}}", "\n".join(f"<li>{s}</li>" for s in data["limitations"]))
        .replace("{{MODELS}}", html.escape(names))
        .replace("{{DATA}}", payload)
    )


def build_site(results: Path, site: Path) -> Path:
    """Write ``site/index.html`` from ``results`` and return its path."""
    site.mkdir(parents=True, exist_ok=True)
    path = site / "index.html"
    path.write_text(render(collect(results)), encoding="utf-8")
    return path


# ----------------------------------------------------------------------------- server
class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format, *args):  # noqa: A002 - signature fixed by the base class
        pass


def make_server(site: Path, host: str = "127.0.0.1", port: int = 8484) -> ThreadingHTTPServer:
    """HTTP server for ``site``; falls back to a free port if ``port`` is taken."""
    handler = partial(_QuietHandler, directory=str(site))
    try:
        return ThreadingHTTPServer((host, port), handler)
    except OSError:
        if port == 0:
            raise
        return ThreadingHTTPServer((host, 0), handler)


def serve(site: Path, host: str = "127.0.0.1", port: int = 8484, open_browser: bool = False):
    srv = make_server(site, host, port)
    url = f"http://{host}:{srv.server_address[1]}/"
    print(f"Results explorer: {url}  (serving {site}; Ctrl+C to stop)", flush=True)
    if open_browser:
        import webbrowser

        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        srv.server_close()
