"""End-to-end experiments: profile a model on real data, and sweep activation thresholds."""

from __future__ import annotations

import csv
import json
import math
import platform
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from . import data as D
from .models import ModelSpec, count_params, load_model
from .profiler import SparsityProfiler
from .sparsify import ActivationSparsifier, default_targets

DEFAULT_TARGETS = (0.0, 0.1, 0.25, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


@dataclass
class RunConfig:
    data_root: Path = Path("data")
    out_root: Path = Path("results")
    eval_per_class: int = 50  # Imagenette val images per class (x10 classes)
    calib_per_class: int = 10  # Imagenette *train* images per class for calibration
    lm_eval_windows: int = 32  # WikiText-2 test windows
    lm_calib_windows: int = 8  # WikiText-2 train windows
    lm_seq_len: int = 512
    batch_size: int = 25
    threads: int = 4
    det_score: float = 0.5
    det_iou: float = 0.5


# --------------------------------------------------------------------------- data
class Workload:
    """Preloaded evaluation + calibration batches and the task metric for one model."""

    def __init__(self, spec: ModelSpec, model, preprocess, cfg: RunConfig):
        self.spec, self.model, self.cfg = spec, model, cfg
        if spec.task == "lm":
            self.eval_batches = list(
                D.wikitext2_windows(preprocess, "test", cfg.lm_seq_len, cfg.lm_eval_windows).split(
                    1
                )
            )
            self.calib_batches = list(
                D.wikitext2_windows(
                    preprocess, "train", cfg.lm_seq_len, cfg.lm_calib_windows
                ).split(1)
            )
            self.sample_desc = (
                f"WikiText-2 test: {len(self.eval_batches)} x {cfg.lm_seq_len} tokens; "
                f"calibration: {len(self.calib_batches)} x {cfg.lm_seq_len} train tokens"
            )
        else:
            ev = D.imagenette_loader(
                cfg.data_root, "val", cfg.eval_per_class, preprocess, cfg.batch_size
            )
            ca = D.imagenette_loader(
                cfg.data_root, "train", cfg.calib_per_class, preprocess, cfg.batch_size
            )
            self.eval_batches = [(x, y) for x, y in ev]
            self.calib_batches = [x for x, _ in ca]
            n_ev = sum(len(y) for _, y in self.eval_batches)
            n_ca = sum(len(x) for x in self.calib_batches)
            self.sample_desc = (
                f"Imagenette-160 val: {n_ev} images ({cfg.eval_per_class}/class); "
                f"calibration: {n_ca} train images"
            )
        self.reference = None  # dense detector predictions (pseudo ground truth)

    def _forward(self, batch):
        if self.spec.task == "detect":
            x, _ = batch
            return self.model(list(x))
        if self.spec.task == "lm":
            return self.model(batch, labels=batch)
        x, _ = batch
        return self.model(x)

    def run_calibration(self) -> None:
        for b in self.calib_batches:
            if self.spec.task == "lm":
                self.model(b)
            elif self.spec.task == "detect":
                self.model(list(b))
            else:
                self.model(b)

    @torch.no_grad()
    def evaluate(self) -> dict:
        """Run the eval set once and return the task metric."""
        task = self.spec.task
        if task == "classify":
            idx = D.imagenet_indices()
            correct = total = 0
            for x, y in self.eval_batches:
                logits = self.model(x)[:, idx]
                correct += int((logits.argmax(1) == y).sum())
                total += len(y)
            return {"metric": "top1_imagenette", "value": correct / total, "n": total}
        if task == "lm":
            nll, ntok = 0.0, 0
            for ids in self.eval_batches:
                out = self.model(ids, labels=ids)
                k = ids.shape[1] - 1
                nll += float(out.loss) * k
                ntok += k
            return {"metric": "perplexity", "value": math.exp(nll / ntok), "n": ntok}
        # detection: agreement with the dense model's own confident predictions
        preds = []
        for x, _ in self.eval_batches:
            for p in self.model(list(x)):
                keep = p["scores"] >= self.cfg.det_score
                preds.append({k: v[keep] for k, v in p.items()})
        if self.reference is None:
            self.reference = preds
        f1, n_ref = detection_agreement(preds, self.reference, self.cfg.det_iou)
        return {"metric": "det_agreement_f1", "value": f1, "n": len(preds), "ref_boxes": n_ref}


def detection_agreement(preds, refs, iou_thr: float) -> tuple[float, int]:
    """Greedy same-label IoU matching F1 of ``preds`` against ``refs`` (lists of dicts)."""
    from torchvision.ops import box_iou

    tp = n_pred = n_ref = 0
    for p, r in zip(preds, refs, strict=True):
        n_pred += len(p["boxes"])
        n_ref += len(r["boxes"])
        if len(p["boxes"]) == 0 or len(r["boxes"]) == 0:
            continue
        iou = box_iou(p["boxes"], r["boxes"])
        iou[p["labels"][:, None] != r["labels"][None, :]] = 0
        used = set()
        for i in torch.argsort(p["scores"], descending=True).tolist():
            j = int(iou[i].argmax())
            if iou[i, j] >= iou_thr and j not in used:
                used.add(j)
                tp += 1
                iou[:, j] = 0
    prec = tp / n_pred if n_pred else 1.0
    rec = tp / n_ref if n_ref else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return f1, n_ref


# --------------------------------------------------------------------------- helpers
def _meta(spec: ModelSpec, model, wl: Workload, cfg: RunConfig) -> dict:
    return {
        "model": spec.name,
        "task": spec.task,
        "activation": spec.activation,
        "weights": spec.weights,
        "params": count_params(model),
        "samples": wl.sample_desc,
        "torch": torch.__version__,
        "platform": platform.platform(),
        "threads": cfg.threads,
    }


def _setup(name: str, cfg: RunConfig):
    torch.manual_seed(0)
    torch.set_num_threads(cfg.threads)
    spec, model, pre = load_model(name)
    wl = Workload(spec, model, pre, cfg)
    return spec, model, wl


def write_ops_csv(summary: dict, path: Path) -> None:
    fields = [
        "order", "name", "op_type", "category", "in_shape", "in_density", "in_sparsity",
        "in_nz_1e-2", "in_2to4", "out_sparsity", "w_numel", "w_sparsity",
        "in_dense_fp16_B", "in_bitmap_fp16_B", "in_csr_fp16_B", "in_best_fp16_B",
    ]  # fmt: skip
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields)
        for op in summary["ops"]:
            i, o, wt = op["input"], op["output"], op["weight"]
            b16 = i["bytes_per_item"].get("fp16", {})
            best16 = i["best_lossless_bytes_per_item"].get("fp16", 0)
            w.writerow(
                [
                    op["order"], op["name"], op["op_type"], op["category"],
                    "x".join(map(str, i["shape"])), f"{i['density']:.6f}",
                    f"{i['sparsity']:.6f}", f"{i['near_zero'].get('0.01', float('nan')):.6f}",
                    f"{i['two_four_compliance']:.6f}", f"{o['sparsity']:.6f}",
                    wt["numel"] if wt else 0, f"{wt['sparsity']:.6f}" if wt else "",
                    round(b16.get("dense", 0)), round(b16.get("bitmap", 0)),
                    round(b16.get("csr", 0)), round(best16),
                ]
            )  # fmt: skip


# --------------------------------------------------------------------------- profile
def run_profile(name: str, cfg: RunConfig) -> dict:
    spec, model, wl = _setup(name, cfg)
    prof = SparsityProfiler(model)
    t0 = time.time()
    with prof, torch.no_grad():
        metric = wl.evaluate()
    summary = prof.summary()
    summary["meta"] = _meta(spec, model, wl, cfg) | {"seconds": round(time.time() - t0, 1)}
    summary["metric"] = metric
    out = cfg.out_root / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "profile.json").write_text(json.dumps(summary, indent=1))
    write_ops_csv(summary, out / "profile_ops.csv")
    return summary


# --------------------------------------------------------------------------- sweep
def run_sweep(name: str, cfg: RunConfig, targets=DEFAULT_TARGETS) -> dict:
    spec, model, wl = _setup(name, cfg)
    sp = ActivationSparsifier(default_targets(model, spec.exclude))
    sp.calibrate(wl.run_calibration)
    natural = sp.natural_sparsity()
    prof = SparsityProfiler(model, thresholds=(1e-2,), include_weights=False)
    rows = []
    for s in targets:
        t0 = time.time()
        sp.set_target(s)
        prof.reset()
        with sp, prof, torch.no_grad():
            metric = wl.evaluate()
        tot = prof.totals()
        recs = [prof.records[n] for n in sp.targets if n in prof.records]
        z = sum(r.inp.zeros for r in recs)
        n = sum(r.inp.numel for r in recs)
        row = {
            "target": s,
            "metric": metric["metric"],
            "value": metric["value"],
            "sparsified_layer_input_sparsity": z / n if n else None,
            "operand_input_sparsity": tot["operand_input_sparsity"],
            "seconds": round(time.time() - t0, 1),
        }
        for dt in ("fp16", "int8"):
            tr = tot["operand_traffic"][dt]
            row[f"dense_{dt}_bytes"] = tr["bytes_per_item"]["dense"]
            row[f"bitmap_{dt}_bytes"] = tr["bytes_per_item"]["bitmap"]
            row[f"best_{dt}_bytes"] = tr["best_lossless_bytes_per_item"]
            row[f"bitmap_{dt}_saving"] = tr["bitmap_saving"]
            row[f"best_{dt}_saving"] = tr["best_lossless_saving"]
        rows.append(row)
        print(
            f"[{name}] target={s:.2f} {metric['metric']}={metric['value']:.4f} "
            f"achieved={row['sparsified_layer_input_sparsity']:.3f} "
            f"traffic_saved_fp16={row['best_fp16_saving']:.3f} ({row['seconds']}s)",
            flush=True,
        )
    result = {
        "meta": _meta(spec, model, wl, cfg)
        | {
            "sparsified_layers": len(sp.targets),
            "excluded": spec.exclude,
            "method": "per-layer |x| quantile threshold on compute-op inputs (TEAL/CATS-style)",
        },
        "natural_calibration_sparsity": natural,
        "rows": rows,
    }
    out = cfg.out_root / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "sweep.json").write_text(json.dumps(result, indent=1))
    with open(out / "sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return result
