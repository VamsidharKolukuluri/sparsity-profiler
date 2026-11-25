"""Command-line interface: ``sparsity-profiler {profile,sweep,report,serve,formats}``."""

from __future__ import annotations

import argparse
from pathlib import Path

from .models import SPECS


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", required=True, nargs="+", choices=sorted(SPECS) + ["all"])
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--eval-per-class", type=int, default=50, help="Imagenette val imgs/class")
    p.add_argument("--calib-per-class", type=int, default=10, help="Imagenette train imgs/class")
    p.add_argument("--lm-eval-windows", type=int, default=32)
    p.add_argument("--lm-calib-windows", type=int, default=8)
    p.add_argument("--lm-seq-len", type=int, default=512)
    p.add_argument("--threads", type=int, default=4)


def _cfg(a):
    from .experiments import RunConfig

    return RunConfig(
        data_root=a.data_root,
        out_root=a.out,
        eval_per_class=a.eval_per_class,
        calib_per_class=a.calib_per_class,
        lm_eval_windows=a.lm_eval_windows,
        lm_calib_windows=a.lm_calib_windows,
        lm_seq_len=a.lm_seq_len,
        threads=a.threads,
    )


def _models(a) -> list[str]:
    return list(SPECS) if "all" in a.model else a.model


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="sparsity-profiler",
        description="Operator-level activation/weight sparsity profiling and memory modelling.",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("profile", help="profile activation/weight sparsity on real data")
    _add_common(p)

    s = sub.add_parser("sweep", help="magnitude-threshold activation sparsification sweep")
    _add_common(s)
    s.add_argument(
        "--targets",
        type=float,
        nargs="+",
        default=None,
        help="target per-layer sparsity levels (default: 0 .25 .4 .5 .6 .7 .8 .9)",
    )

    r = sub.add_parser("report", help="build figures + markdown report from results/")
    r.add_argument("--out", type=Path, default=Path("results"))

    v = sub.add_parser(
        "serve", help="build the interactive results explorer and serve it on 127.0.0.1"
    )
    v.add_argument("--results", type=Path, default=Path("results"), help="results directory")
    v.add_argument(
        "--site", type=Path, default=Path("build/explorer"), help="where to write index.html"
    )
    v.add_argument("--host", default="127.0.0.1")
    v.add_argument("--port", type=int, default=8484, help="falls back to a free port if taken")
    v.add_argument("--open", action="store_true", help="open the page in the default browser")
    v.add_argument("--build-only", action="store_true", help="write the site and exit")

    f = sub.add_parser("formats", help="print break-even densities for a matrix shape")
    f.add_argument("--rows", type=int, default=3136)
    f.add_argument("--cols", type=int, default=256)

    a = ap.parse_args(argv)
    if a.cmd == "profile":
        from .experiments import run_profile

        for m in _models(a):
            s_ = run_profile(m, _cfg(a))
            t = s_["totals"]
            print(
                f"{m}: operand input sparsity={t['operand_input_sparsity']:.3f} "
                f"best-lossless fp16 traffic saving="
                f"{t['operand_traffic']['fp16']['best_lossless_saving']:.3f} "
                f"{s_['metric']['metric']}={s_['metric']['value']:.4f}"
            )
    elif a.cmd == "sweep":
        from .experiments import DEFAULT_TARGETS, run_sweep

        for m in _models(a):
            run_sweep(m, _cfg(a), tuple(a.targets) if a.targets else DEFAULT_TARGETS)
    elif a.cmd == "report":
        from .report import build_report

        path = build_report(a.out)
        print(f"wrote {path}")
    elif a.cmd == "serve":
        from .explorer import build_site, serve

        path = build_site(a.results, a.site)
        print(f"wrote {path}")
        if not a.build_only:
            serve(a.site, a.host, a.port, open_browser=a.open)
    elif a.cmd == "formats":
        from . import formats as F

        print(f"matrix {a.rows} x {a.cols}: density below which format beats dense")
        for dt in ("fp16", "int8"):
            b = F.DTYPE_BYTES[dt]
            cells = [
                f"{fmt}={F.break_even_density(fmt, a.rows, a.cols, b):.3f}"
                for fmt in ("bitmap", "csr", "coo", "two_four")
            ]
            print(f"  {dt}: " + "  ".join(cells))


if __name__ == "__main__":
    main()
