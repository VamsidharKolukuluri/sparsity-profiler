"""Model zoo: public pretrained models with their task, preprocessing and activation family."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import nn


@dataclass
class ModelSpec:
    name: str
    task: str  # "classify" | "detect" | "lm"
    activation: str  # dominant nonlinearity (for reporting)
    weights: str
    # modules never sparsified by the threshold sweep (raw-input stem, LM head)
    exclude: list[str] = field(default_factory=list)


SPECS: dict[str, ModelSpec] = {
    "resnet50": ModelSpec("resnet50", "classify", "ReLU", "IMAGENET1K_V2", ["conv1"]),
    "mobilenet_v2": ModelSpec(
        "mobilenet_v2", "classify", "ReLU6", "IMAGENET1K_V2", ["features.0.0"]
    ),
    "mobilenet_v3_large": ModelSpec(
        "mobilenet_v3_large",
        "classify",
        "Hardswish/ReLU",
        "IMAGENET1K_V1",
        ["features.0.0"],
    ),
    "vit_b_16": ModelSpec("vit_b_16", "classify", "GELU", "IMAGENET1K_V1", ["conv_proj"]),
    "ssdlite320_mobilenet_v3_large": ModelSpec(
        "ssdlite320_mobilenet_v3_large",
        "detect",
        "Hardswish/ReLU",
        "COCO_V1",
        ["backbone.features.0.0.0"],
    ),
    "qwen2.5-0.5b": ModelSpec(
        "qwen2.5-0.5b", "lm", "SiLU (SwiGLU)", "Qwen/Qwen2.5-0.5B", ["lm_head"]
    ),
}


def load_model(name: str):
    """Return ``(spec, model, preprocess)``; ``preprocess`` is a torchvision transform for
    vision models and the tokenizer for language models. Models are in eval mode on CPU."""
    spec = SPECS[name]
    if spec.task == "lm":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(spec.weights)
        model = AutoModelForCausalLM.from_pretrained(spec.weights, dtype=torch.float32)
        model.eval()
        return spec, model, tok

    import torchvision.models as tvm
    import torchvision.models.detection as tvd
    from torchvision.transforms import v2

    if spec.task == "detect":
        weights = tvd.SSDLite320_MobileNet_V3_Large_Weights[spec.weights]
        model = tvd.ssdlite320_mobilenet_v3_large(weights=weights)
        # SSDlite normalises internally and resizes to 320x320 (aspect not preserved);
        # resizing here first only lets images be batched. Expects [0,1] floats.
        preprocess = v2.Compose(
            [v2.ToImage(), v2.Resize((320, 320)), v2.ToDtype(torch.float32, scale=True)]
        )
    else:
        builder = getattr(tvm, name)
        weights = tvm.get_model_weights(builder)[spec.weights]
        model = builder(weights=weights)
        preprocess = weights.transforms()
    model.eval()
    return spec, model, preprocess


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
