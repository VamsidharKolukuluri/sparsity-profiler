# sparsity-profiler

Operator-level **activation / weight sparsity profiling** for PyTorch models, with an
**analytic memory model** that turns measured sparsity into bytes for dense, bitmap,
CSR, COO and 2:4-structured storage — the numbers a sparse-accelerator designer needs to
decide which compression format (if any) is worth building into the datapath.

It also implements a **training-free magnitude-threshold activation sparsifier**
(in the spirit of TEAL and CATS) and sweeps it to map the accuracy ↔ memory-traffic
trade-off across five architectures (ReLU CNNs, a Hardswish CNN detector, a GELU
ViT and a SiLU/SwiGLU LLM), all on real public data.

> Every number below is produced by `scripts/run_all.sh` on a laptop CPU and is
> committed under [`results/`](results/). Memory savings are **analytic estimates** from
> exact zero counts, not measurements on hardware — see [Limitations](#limitations).

<!-- RESULTS -->

## Why

Activation tensors, not weights, dominate memory traffic for many inference workloads
(large feature maps in CNNs, long sequences in LLMs). Whether sparse activations help
depends on three things this tool measures directly:

1. **How sparse are activations, op by op, on real inputs?** (exact zeros and near-zeros)
2. **Is that sparsity above the break-even point of a given storage format?** A bitmap
   at fp16 only pays off below 93.75 % density; CSR with 1-byte column indices only
   below ~66 %; COO below 40 %.
3. **If an architecture is not naturally sparse, what does it cost to make it sparse?**

## How it works

```
nn.Module ──forward hooks──▶ per-op counters ──▶ format byte model ──▶ JSON / CSV / plots / report
                 ▲
   forward pre-hooks (optional): |x| ≤ τ_layer → 0   (calibrated threshold sweep)
```

**Profiler** (`src/sparsity_profiler/profiler.py`). Hooks every leaf module (plus
`nn.MultiheadAttention`, whose children are called functionally) and records, for the
input and the output activation of every call: element count, exact zeros, near-zeros
`|x| ≤ t` for several thresholds, **2:4 compliance** (fraction of 4-element groups along
the channel/hidden axis that already contain ≥ 2 zeros), and the exact byte count in every
format at fp16 and int8. Only counters are kept, so overhead is O(1) memory. Weight
sparsity is measured statically. Ops are grouped into conv / linear / attention / mlp /
activation / norm categories.

**Memory model** (`src/sparsity_profiler/formats.py`). Activations are viewed as a 2-D
channels-last matrix (rows = spatial positions or tokens, cols = channels / hidden), the
layout sparse accelerators typically compress along:

| format | bytes (N elements, nnz non-zeros, b bytes/value) | fp16 break-even density |
|---|---|---|
| dense | `N·b` | – |
| bitmap | `⌈N/8⌉ + nnz·b` | `1 − 1/(8b)` = 93.75 % |
| CSR | `nnz·(b + idx(cols)) + (rows+1)·4` | ≈ `b/(b+idx)` (66 % for ≤256 channels) |
| COO | `nnz·(b + idx(rows) + idx(cols))` | `b/(b+idx_r+idx_c)` |
| 2:4 | `N/2·b + N/8` (2-bit index per kept value) | fixed 56 % (fp16) / 62.5 % (int8) of dense, **lossless only if every 4-group has ≥ 2 zeros** |

`idx(d)` is the smallest of 1/2/4 bytes that addresses `d`. Each inference item is
compressed independently. The **operand traffic** of a model is the sum of input-activation
bytes of all compute ops (conv, linear, attention, MLP) per inference — what a MAC array
must fetch if nothing is reused on-chip. "Best lossless" picks the smallest lossless format
per op call (2:4 only when the tensor is fully 2:4-compliant). `sparsity-profiler formats`
prints the break-even table for any shape. All byte math is unit-tested exactly
(`tests/test_formats.py`, `tests/test_profiler.py`).

**Threshold sparsifier** (`src/sparsity_profiler/sparsify.py`). For a target sparsity *s*,
every conv/linear/attention input `x` is replaced by `x · 1[|x| > τ_l]`, where `τ_l` is the
*s*-quantile of `|x|` for layer *l* on a **held-out calibration set** (Imagenette *train*
images / WikiText-2 *train* text; evaluation uses *val* / *test*). This is the
training-free, magnitude-based recipe of TEAL [1] (thresholds on hidden states entering
every linear layer) and CATS [2] (thresholds calibrated from activation-magnitude
quantiles). Where a ReLU layer is already more than *s* sparse the quantile is 0 and the
layer is untouched, so the sweep only adds sparsity beyond what the architecture gives for
free. The stem (raw pixels) and the LM head are excluded.

## Setup and reproduction

```bash
uv sync --extra llm --group dev          # Python 3.12, torch, torchvision, transformers
uv run pytest -q && uv run ruff check .  # tests + lint
./scripts/run_all.sh                     # downloads data/weights, runs everything (CPU)
```

Individual commands:

```bash
uv run sparsity-profiler profile --model resnet50 vit_b_16 --eval-per-class 50
uv run sparsity-profiler profile --model qwen2.5-0.5b --lm-eval-windows 32
uv run sparsity-profiler sweep   --model mobilenet_v2 --eval-per-class 30 --targets 0 .25 .5 .75
uv run sparsity-profiler report  # -> results/REPORT.md + results/figures/*.png
uv run sparsity-profiler formats --rows 3136 --cols 256
```

Library use on any model (see `examples/profile_custom_model.py`):

```python
from sparsity_profiler import SparsityProfiler
prof = SparsityProfiler(model, thresholds=(1e-2,), dtypes=("fp16", "int8"))
with prof, torch.no_grad():
    for x in loader:
        model(x)
summary = prof.summary()   # per-op, per-category and model-level stats (JSON-serialisable)
```

Data and weights are downloaded on first use and git-ignored: Imagenette-160
(fast.ai, Apache-2.0), WikiText-2 raw (via 🤗 `datasets`), torchvision ImageNet/COCO
weights, `Qwen/Qwen2.5-0.5B` (Apache-2.0).

Outputs per model in `results/<model>/`: `profile.json` (all per-op stats),
`profile_ops.csv` (one row per op), `sweep.json` / `sweep.csv`.

## Repository layout

```
src/sparsity_profiler/
  formats.py     analytic byte model + break-even densities
  profiler.py    forward-hook profiler (activation + weight stats, 2:4 compliance)
  sparsify.py    calibrated magnitude-threshold activation sparsifier
  models.py      model zoo (torchvision + Hugging Face)
  data.py        Imagenette / WikiText-2 loaders
  experiments.py profile + sweep runners, task metrics
  report.py      figures + markdown report
  cli.py         `sparsity-profiler` entry point
tests/           exact unit tests on tiny synthetic models
results/         committed JSON/CSV, figures and REPORT.md
```

## References

1. J. Liu, P. Ponnusamy, T. Cai, H. Guo, Y. Kim, B. Athiwaratkun. *Training-Free
   Activation Sparsity in Large Language Models* (TEAL). arXiv:2408.14690, 2024.
2. D. Lee, J.-Y. Lee, G. Zhang, M. Tiwari, A. Mirhoseini. *CATS: Contextually-Aware
   Thresholding for Sparsity in Large Language Models*. arXiv:2404.08763, 2024.
3. A. Mishra et al. *Accelerating Sparse Deep Neural Networks* (NVIDIA 2:4 structured
   sparsity). arXiv:2104.08378, 2021.
4. J. Howard. *Imagenette*. https://github.com/fastai/imagenette

## License

Apache-2.0 (see `LICENSE`).
