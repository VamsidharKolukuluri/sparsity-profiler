"""Real-input loaders: Imagenette (vision) and WikiText-2 (language modelling).

Imagenette (https://github.com/fastai/imagenette) is a public 10-class subset of
ImageNet; we use the 160px variant. Its classes map onto ImageNet-1k indices,
so an ImageNet classifier can be scored on it by restricting the arg-max to
those 10 logits.
"""

from __future__ import annotations

import tarfile
import urllib.request
from pathlib import Path

import torch
from PIL import Image

IMAGENETTE_URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz"

# Imagenette WordNet id -> ImageNet-1k class index
IMAGENETTE_TO_IMAGENET: dict[str, int] = {
    "n01440764": 0,  # tench
    "n02102040": 217,  # English springer
    "n02979186": 482,  # cassette player
    "n03000684": 491,  # chain saw
    "n03028079": 497,  # church
    "n03394916": 566,  # French horn
    "n03417042": 569,  # garbage truck
    "n03425413": 571,  # gas pump
    "n03445777": 574,  # golf ball
    "n03888257": 701,  # parachute
}
WNIDS = sorted(IMAGENETTE_TO_IMAGENET)


def ensure_imagenette(root: Path) -> Path:
    """Download + extract Imagenette-160 into ``root`` if not present."""
    target = root / "imagenette2-160"
    if target.exists():
        return target
    root.mkdir(parents=True, exist_ok=True)
    tgz = root / "imagenette2-160.tgz"
    if not tgz.exists():
        print(f"downloading {IMAGENETTE_URL} ...")
        urllib.request.urlretrieve(IMAGENETTE_URL, tgz)
    with tarfile.open(tgz) as tf:
        tf.extractall(root, filter="data")
    return target


def imagenette_files(root: Path, split: str, per_class: int) -> list[tuple[Path, int]]:
    """Deterministic class-balanced subset: the first ``per_class`` files (sorted) per class.

    Returns ``(path, label)`` with ``label`` in 0..9 (index into :data:`WNIDS`).
    """
    base = ensure_imagenette(root) / split
    out = []
    for label, wnid in enumerate(WNIDS):
        files = sorted((base / wnid).glob("*.JPEG"))[:per_class]
        out.extend((f, label) for f in files)
    return out


class ImageList(torch.utils.data.Dataset):
    def __init__(self, items: list[tuple[Path, int]], transform):
        self.items = items
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        img = Image.open(path).convert("RGB")
        return self.transform(img), label


def imagenette_loader(
    root: Path, split: str, per_class: int, transform, batch_size: int = 25
) -> torch.utils.data.DataLoader:
    ds = ImageList(imagenette_files(root, split, per_class), transform)
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)


def imagenet_indices() -> torch.Tensor:
    return torch.tensor([IMAGENETTE_TO_IMAGENET[w] for w in WNIDS])


def wikitext2_windows(tokenizer, split: str, seq_len: int, n_windows: int) -> torch.Tensor:
    """Tokenise WikiText-2 (raw) ``split`` and return the first ``n_windows``
    non-overlapping windows of ``seq_len`` tokens, shape ``(n_windows, seq_len)``."""
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    text = "\n\n".join(ds["text"])
    ids = tokenizer(text, return_tensors="pt").input_ids[0]
    n = min(n_windows, ids.numel() // seq_len)
    return ids[: n * seq_len].reshape(n, seq_len)
