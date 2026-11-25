"""The results explorer builds from the committed results and shows the same numbers."""

import json
import math
import re
import threading
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

import pytest

from sparsity_profiler import formats as F
from sparsity_profiler.cli import main
from sparsity_profiler.explorer import _view_2d, build_site, collect, make_server
from sparsity_profiler.profiler import COMPUTE_CATEGORIES
from sparsity_profiler.report import MODEL_ORDER, SHORT, _quality

RESULTS = Path(__file__).resolve().parents[1] / "results"


def _profile(m: str) -> dict:
    return json.loads((RESULTS / m / "profile.json").read_text())


def _sweep(m: str) -> dict:
    return json.loads((RESULTS / m / "sweep.json").read_text())


class _Overview(HTMLParser):
    """Collect ``{model: {data-k: cell text}}`` from the overview table."""

    def __init__(self):
        super().__init__()
        self.rows: dict[str, dict[str, str]] = {}
        self._model = self._k = None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "tr" and "data-model" in a:
            self._model = a["data-model"]
            self.rows[self._model] = {}
        elif tag == "td" and self._model and "data-k" in a:
            self._k = a["data-k"]

    def handle_endtag(self, tag):
        if tag == "td":
            self._k = None

    def handle_data(self, data):
        if self._k:
            self.rows[self._model][self._k] = data.strip()


@pytest.fixture(scope="module")
def page(tmp_path_factory) -> str:
    site = tmp_path_factory.mktemp("site")
    path = build_site(RESULTS, site)
    assert path == site / "index.html"
    return path.read_text()


def _payload(page: str) -> dict:
    m = re.search(r'<script type="application/json" id="data">(.*?)</script>', page, re.S)
    return json.loads(m.group(1).replace("<\\/", "</"))


def test_builds_all_six_models_from_committed_results(page):
    data = _payload(page)
    assert [m["key"] for m in data["models"]] == MODEL_ORDER
    for m in data["models"]:
        assert m["name"] in page
        assert m["ops"] and m["sweep"]["rows"]
    assert len(data["findings"]) >= 3 and len(data["limitations"]) >= 3
    assert "ReLU CNNs are sparse for free." in page


def test_page_is_self_contained(page):
    # no external scripts, stylesheets or fonts: must work offline
    assert not re.search(r"<(script|link|img)[^>]+(src|href)=", page)
    assert "@import" not in page and "url(http" not in page
    assert "NaN" not in _payload_text(page)


def _payload_text(page: str) -> str:
    return re.search(r'id="data">(.*?)</script>', page, re.S).group(1)


def test_overview_numbers_match_json(page):
    p = _Overview()
    p.feed(page)
    assert set(p.rows) == set(MODEL_ORDER)
    for m in MODEL_ORDER:
        prof, sweep = _profile(m), _sweep(m)
        t = prof["totals"]
        row = p.rows[m]
        assert row["sparsity"] == f"{100 * t['operand_input_sparsity']:.1f}%"
        assert row["near_zero"] == f"{100 * t['operand_input_near_zero']['0.01']:.1f}%"
        tr16 = t["operand_traffic"]["fp16"]
        assert row["dense16"] == f"{tr16['bytes_per_item']['dense'] / 1e6:.2f}"
        assert row["best16"] == f"{100 * tr16['best_lossless_saving']:.1f}%"
        best8 = t["operand_traffic"]["int8"]["best_lossless_saving"]
        assert row["best8"] == f"{100 * best8:.1f}%"
        # within-1 % point: same rule as report.pareto_summary, recomputed from sweep.json
        rows = sweep["rows"]
        ok = [r for r in rows if _quality(r, rows[0]) >= 0.99]
        best = max(ok, key=lambda r: r["best_fp16_saving"])
        assert row["sweep16"] == f"{100 * best['best_fp16_saving']:.1f}%"


def test_spot_values_from_readme_tables(page):
    # a few headline numbers as published in README.md, read back off the page
    p = _Overview()
    p.feed(page)
    assert p.rows["resnet50"]["sparsity"] == "47.7%"
    assert p.rows["resnet50"]["best16"] == "41.5%"
    assert p.rows["vit_b_16"]["sweep16"] == "39.4%"
    assert p.rows["qwen2.5-0.5b"]["dense16"] == "252.58"


def test_payload_matches_json():
    data = collect(RESULTS)
    for m in data["models"]:
        prof = _profile(m["key"])
        ops = [o for o in prof["ops"] if o["category"] in COMPUTE_CATEGORIES]
        assert len(m["ops"]) == prof["totals"]["compute_ops"] == len(ops)
        assert (
            m["traffic"]["fp16"]["dense"]
            == prof["totals"]["operand_traffic"]["fp16"]["bytes_per_item"]["dense"]
        )
        assert m["metric"]["value"] == prof["metric"]["value"]
        assert [r["value"] for r in m["sweep"]["rows"]] == [
            r["value"] for r in _sweep(m["key"])["rows"]
        ]
        assert m["name"] == SHORT[m["key"]]


@pytest.mark.parametrize("model", MODEL_ORDER)
def test_break_even_coefficients_reproduce_recorded_bytes(model):
    """Evaluating the per-model affine byte model at every op's own density gives the recorded
    per-op format bytes, so the curves and break-even points are exact for this model."""
    m = next(x for x in collect(RESULTS)["models"] if x["key"] == model)
    prof = _profile(model)
    ops = [o for o in prof["ops"] if o["category"] in COMPUTE_CATEGORIES]
    for f in ("bitmap", "csr", "coo"):
        got = 0.0
        for o in ops:
            rows, cols = _view_2d(o["input"]["shape"])
            n = rows * cols
            k = o["input"]["numel_per_item"] / n
            nnz = o["input"]["density"] * n
            a = {"bitmap": math.ceil(n / 8), "csr": (rows + 1) * F.PTR_BYTES, "coo": 0}[f]
            b = {
                "bitmap": 2,
                "csr": 2 + F.idx_bytes(cols),
                "coo": 2 + F.idx_bytes(rows) + F.idx_bytes(cols),
            }[f]
            got += k * (a + b * nnz)
        want = prof["totals"]["operand_traffic"]["fp16"]["bytes_per_item"][f]
        assert got == pytest.approx(want, rel=1e-9)
    # the whole-model coefficients are the sums used above; break-even is where they hit dense
    coef = m["formats"]["fp16"]["coef"]
    dense = coef["dense"][0]
    assert dense == pytest.approx(
        prof["totals"]["operand_traffic"]["fp16"]["bytes_per_item"]["dense"]
    )
    for f in ("bitmap", "csr", "coo"):
        d = m["formats"]["fp16"]["break_even"][f]
        assert coef[f][0] + coef[f][1] * d == pytest.approx(dense)
    # bitmap at fp16 breaks even at 1 - 1/16 for any shape
    assert m["formats"]["fp16"]["break_even"]["bitmap"] == pytest.approx(0.9375, abs=1e-3)


def test_server_serves_page_on_localhost(tmp_path):
    build_site(RESULTS, tmp_path)
    srv = make_server(tmp_path, "127.0.0.1", 0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        host, port = srv.server_address[:2]
        assert host == "127.0.0.1"
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as r:
            assert r.status == 200
            assert "Sparsity Results Explorer" in r.read().decode()
    finally:
        srv.shutdown()
        srv.server_close()


def test_cli_build_only(tmp_path, capsys):
    main(["serve", "--results", str(RESULTS), "--site", str(tmp_path), "--build-only"])
    assert (tmp_path / "index.html").exists()
    assert "index.html" in capsys.readouterr().out
