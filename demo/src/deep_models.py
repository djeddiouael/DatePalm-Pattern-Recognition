"""Deep model inference — ResNet50 (supervised) and SimCLR (fine-tuned).

Both checkpoints were trained on the official split
(`data/splits/split_70_15_15_seed42.json`, class_idx mapping:
0=Brown Leaf Spot, 1=Healthy, 2=White Cochineal) with ImageNet
normalization and a 256→224 resize/crop pipeline.

Torch/torchvision are imported lazily so the app still runs (SVM-only)
when they are absent.
"""

from __future__ import annotations

import io
import time
from typing import Any

from . import image_utils, model_loader

_IMG_SIZE = 224
_MEAN = [0.485, 0.456, 0.406]
_STD = [0.229, 0.224, 0.225]

_MODELS: dict[str, Any] = {}
_TRANSFORMS = None


class DeepModelUnavailableError(RuntimeError):
    """Raised when torch/torchvision or a checkpoint is missing."""


def _torch():
    try:
        import torch  # noqa: PLC0415
        import torchvision  # noqa: PLC0415
        return torch, torchvision
    except ImportError as exc:
        raise DeepModelUnavailableError(
            "PyTorch is not installed — deep model inference requires "
            "torch + torchvision (see demo/requirements.txt)."
        ) from exc


def _transform():
    """Eval transform matching training: Resize(256) → CenterCrop(224)
    → ToTensor → ImageNet Normalize."""
    global _TRANSFORMS
    if _TRANSFORMS is None:
        _, tv = _torch()
        _TRANSFORMS = tv.transforms.Compose([
            tv.transforms.Resize(256),
            tv.transforms.CenterCrop(_IMG_SIZE),
            tv.transforms.ToTensor(),
            tv.transforms.Normalize(mean=_MEAN, std=_STD),
        ])
    return _TRANSFORMS


def _build_resnet50(torch, tv):
    model = tv.models.resnet50(weights=None, num_classes=3)
    sd = torch.load(model_loader.RESNET50_PATH, map_location="cpu",
                    weights_only=True)
    model.load_state_dict(sd)
    model.eval()
    return model


def _build_simclr(torch, tv):
    """SimCLRFineTuned: ResNet50 encoder (children[:-1]) + Flatten +
    Linear(2048→3) — mirrors notebooks/06-simclr-*.ipynb."""
    import torch.nn as nn  # noqa: PLC0415

    resnet = tv.models.resnet50(weights=None)
    encoder = nn.Sequential(*list(resnet.children())[:-1])
    model = nn.Sequential(encoder, nn.Flatten(), nn.Linear(2048, 3))
    sd = torch.load(model_loader.SIMCLR_PATH, map_location="cpu",
                    weights_only=True)
    # Checkpoint keys are encoder.*/classifier.* — remap to module tree.
    remapped = {}
    for k, v in sd.items():
        if k.startswith("encoder."):
            remapped["0." + k[len("encoder."):]] = v
        elif k.startswith("classifier."):
            remapped["2." + k[len("classifier."):]] = v
    model.load_state_dict(remapped)
    model.eval()
    return model


def load_model(key: str):
    """Return a cached, eval-mode torch model for 'resnet50'|'simclr'."""
    if key in _MODELS:
        return _MODELS[key]
    torch, tv = _torch()
    path = {"resnet50": model_loader.RESNET50_PATH,
            "simclr": model_loader.SIMCLR_PATH}.get(key)
    if path is None or not path.is_file():
        raise DeepModelUnavailableError(
            f"Checkpoint missing for {key} (expected {path.name if path else key})."
        )
    model = _build_resnet50(torch, tv) if key == "resnet50" else _build_simclr(torch, tv)
    _MODELS[key] = model
    return model


def predict(key: str, image_bytes: bytes, filename: str = "") -> dict[str, Any]:
    """Run deep inference on uploaded bytes → result dict with softmax
    probabilities over the official 3-class mapping."""
    torch, _ = _torch()
    start = time.perf_counter()
    image_utils.validate_upload(image_bytes, filename)
    pil = image_utils.decode_image(image_bytes).convert("RGB")
    tensor = _transform()(pil).unsqueeze(0)
    model = load_model(key)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].tolist()
    latency_ms = (time.perf_counter() - start) * 1000

    from . import inference  # local import to avoid circulars at module load
    status = model_loader.model_status()[key]
    return inference._result(
        key,
        status["display"],
        max(range(len(probs)), key=lambda i: probs[i]),
        latency_ms,
        probabilities={i: round(p, 4) for i, p in enumerate(probs)},
    )
