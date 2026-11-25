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

## Results

The full report, with every per-model table, is in [`results/REPORT.md`](results/REPORT.md).
To browse the same results interactively, see the [Results explorer](#results-explorer).

### 1. Natural activation sparsity and what it is worth in memory

Operator-level profile on **500 Imagenette-160 val images (50/class)** for the vision models,
and on **32 × 512 WikiText-2 test tokens** for Qwen2.5-0.5B (`results/<model>/profile.json`).
"Operand input sparsity" is the fraction of exact zeros across all inputs to conv, linear,
attention and MLP ops. "Saving" is the analytic reduction in activation operand bytes per
inference compared with dense storage.

| Model | Act. | Dense quality | Operand input sparsity (=0) | near-zero (abs ≤ 0.01) | 2:4-compliant groups | Dense fp16 act. MB/inf | Best lossless fp16 saving | Bitmap fp16 saving | Best lossless int8 saving |
|---|---|---|---|---|---|---|---|---|---|
| ResNet-50 | ReLU | 99.2% top-1 | 47.7% | 48.1% | 63.1% | 21.33 | 41.5% | 41.4% | 35.6% |
| MobileNetV2 | ReLU6 | 97.8% top-1 | 33.0% | 33.4% | 42.4% | 13.53 | 27.4% | 26.8% | 21.8% |
| MobileNetV3-L | Hardswish/ReLU | 98.8% top-1 | 22.4% | 31.1% | 28.9% | 9.02 | 18.5% | 16.2% | 14.9% |
| SSDlite-MBv3 | Hardswish/ReLU | (reference) | 15.7% | 19.3% | 18.7% | 20.83 | 12.1% | 9.5% | 8.7% |
| ViT-B/16 | GELU | 99.8% top-1 | 0.0% | 18.7% | 0.0% | 22.09 | 0.0% | −6.2% | 0.0% |
| Qwen2.5-0.5B | SiLU (SwiGLU) | ppl 15.98 | 0.0% | 8.0% | 0.0% | 252.58 | 0.0% | −6.2% | 0.0% |

Top-1 is measured on Imagenette, restricted to its 10 ImageNet classes. SSDlite has no
labels on Imagenette, so its quality is the F1 agreement of its detections with those of the
dense model (see `experiments.detection_agreement`). Every model here has 0.0 % weight sparsity,
because they are all dense pretrained checkpoints.

![format savings](results/figures/format_savings.png)
![depth heatmap](results/figures/depth_heatmap.png)

### 2. Training-free threshold sparsification: quality vs memory traffic

The sweep sets a per-layer calibrated magnitude threshold at target sparsity
*s* ∈ {0, .25, .4, .5, .6, .7, .8, .9}. Vision models are evaluated on **300 Imagenette-160 val
images (30/class)**, with thresholds calibrated on 100 *train* images. Qwen is evaluated on
**32 × 512 WikiText-2 test tokens**, with thresholds calibrated on 8 × 512 *train* tokens.
The data is in `results/<model>/sweep.{json,csv}`.

| Model | Dense quality | fp16 saving at natural sparsity | Max fp16 saving with ≤ 1 % relative quality loss | at target / achieved sparsity |
|---|---|---|---|---|
| ResNet-50 | 99.3% | 41.5% | 41.5% | 0.00 / 48.3% |
| MobileNetV2 | 97.3% | 27.4% | 30.2% | 0.25 / 37.2% |
| MobileNetV3-L | 98.3% | 18.4% | 26.1% | 0.25 / 33.3% |
| SSDlite-MBv3 | 100.0% (ref.) | 12.1% | 12.1% | 0.00 / 16.2% |
| ViT-B/16 | 99.7% | 0.0% | 39.4% | 0.50 / 46.2% |
| Qwen2.5-0.5B | ppl 15.98 | 0.0% | 0.0% | 0.00 / 0.0% |

The sweep grid is coarse (steps of 0.10–0.25), so the frontier is only resolved to one grid step.

![sweep pareto](results/figures/sweep_pareto.png)

### Key findings

- **ReLU CNNs are sparse for free.** ResNet-50 activations entering its compute ops are 47.7 %
  exact zeros. Lossless formats would save an estimated 41.5 % of fp16 activation operand traffic
  at zero accuracy cost, with bitmap nearly as good as the best format (41.4 %). Thresholding
  adds almost nothing: at target 0.25 top-1 already drops from 99.3 % to 98.0 %, and at 0.40 it
  collapses to 44.7 %.
- **Efficient CNNs have much less natural sparsity, and their hardswish layers do not produce
  exact zeros.** MobileNetV2 (ReLU6) reaches 33.0 % and MobileNetV3-L 22.4 % operand sparsity.
  For MobileNetV3-L, 31.1 % of inputs are near-zero (|x| ≤ 0.01) but not exactly zero, and
  thresholding at 0.25 recovers this, raising its saving from 18.4 % to 26.1 % for −0.3 pt
  top-1. The SSDlite detector is the most fragile model: at target 0.25 its detection agreement
  falls to 64.1 %.
- **GELU/SiLU models have zero exact sparsity**, so any compressed format *costs* memory
  (bitmap fp16 is −6.2 %) unless they are thresholded. **ViT-B/16 is surprisingly robust**:
  at target 0.50 (46.2 % achieved) top-1 is 99.3 % against 99.7 % dense, for a 39.4 % fp16
  traffic saving, close to what ResNet-50 gets for free. It drops off between target 0.50
  and 0.60 (92.7 %).
- **The small LLM is the least tolerant.** In Qwen2.5-0.5B, 25 % sparsity raises perplexity
  from 15.98 to 16.73 (+4.6 %), 40 % raises it to 20.47, and 50 % to 29.01. TEAL reports
  milder degradation on 7B+ models. A 0.5B model with a uniform per-layer target is a much
  harder setting, so this is not a direct reproduction of TEAL.
- **Format choice matters near the break-even density.** For ResNet-50, fp16 operand
  traffic per inference is 21.33 MB dense, 12.49 MB as a bitmap, 18.80 MB as CSR and
  28.70 MB as COO, so COO is *larger* than dense. At 50–70 % density, index overhead erases
  most of the CSR and COO gain. 2:4 would need 12.00 MB, but it is lossless only where every
  4-group already has ≥ 2 zeros. That holds for 63.1 % of groups in ResNet-50 and 0 % in the
  GELU/SiLU models (`results/resnet50/profile.json`, `results/figures/break_even.png`).

## Results explorer

A local, interactive view of everything under `results/`: the six-model overview, a depth
heatmap, per-operator and per-category sparsity, dense vs bitmap vs CSR vs COO vs 2:4 bytes
with the break-even densities, and the threshold-sweep quality-vs-traffic curve with the
"within 1 % quality" point marked. It is built only from the committed result files (no
profiling is rerun) and needs no network access.

```bash
git clone https://github.com/VamsidharKolukuluri/sparsity-profiler.git
cd sparsity-profiler
uv sync                           # base install is enough; no extras needed
uv run sparsity-profiler serve    # prints: Results explorer: http://127.0.0.1:8484/
```

Open the printed URL, pick a model with the buttons (or click a row of the overview table),
and hover any bar, cell or point for exact values. The fp16/int8 toggle switches every byte
figure. Press Ctrl+C to stop the server.

- `--port N` picks another port. If 8484 is taken, a free port is used, and the printed
  URL is the one to open.
- `--open` also opens the page in your default browser.
- `--build-only` writes `build/explorer/index.html` and exits. That file is self-contained
  (inline CSS, JS, SVG and data), so you can open it directly or copy it anywhere.
- `--results DIR` and `--site DIR` change where results are read from and where the page is written.

![results explorer overview](docs/explorer-overview.png)
![results explorer model detail](docs/explorer-model.png)

The break-even chart is exact for each model: every format's size is affine in the number of
non-zeros, so summing each compute op's coefficients (from its recorded input shape) gives the
whole-model bytes at any uniform density. Evaluated at each op's measured density, it
reproduces the recorded byte counts (`tests/test_explorer.py`).

## Limitations

- **The memory numbers are analytic estimates, not hardware measurements.** They count the
  bytes each format would need to store each op's input activation, assuming no on-chip reuse.
  They ignore metadata alignment, DRAM burst granularity, and the compute or decode cost of
  sparse formats. Real savings depend on the dataflow and the buffer sizes.
- The sample sizes are modest (300–500 images, 16 k tokens), so one image is 0.33 pt of top-1
  in the sweep. Small differences, such as ViT's 100.0 % at target 0.40, are within noise.
- Imagenette top-1 is computed over 10 classes (argmax over the 10 relevant ImageNet logits),
  which is far easier than full ImageNet-1k. SSDlite quality is agreement with its own dense
  output, not COCO mAP.
- The sparsifier uses one uniform target per model with per-layer thresholds. It has no
  per-layer budget allocation, no fine-tuning and no fused sparse kernels, so these results
  are a lower bound on what tuned methods (TEAL, CATS, R-Sparse, …) achieve.
- Weight sparsity is reported but is 0 % for all the dense checkpoints. Pruned checkpoints were
  out of scope.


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
uv run sparsity-profiler serve   # -> interactive explorer on http://127.0.0.1:8484/
uv run sparsity-profiler formats --rows 3136 --cols 256
```

Library use on any model (see `examples/profile_custom_model.py`):

```python
from sparsity_profiler import SparsityProfiler

prof = SparsityProfiler(model, thresholds=(1e-2,), dtypes=("fp16", "int8"))
with prof, torch.no_grad():
    for x in loader:
        model(x)
summary = prof.summary()  # per-op, per-category and model-level stats (JSON-serialisable)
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
  explorer.py    interactive results explorer (static page + local server)
  explorer_static/ HTML template, CSS and hand-written SVG chart JS
  cli.py         `sparsity-profiler` entry point
tests/           exact unit tests on tiny synthetic models
results/         committed JSON/CSV, figures and REPORT.md
docs/            explorer screenshots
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
