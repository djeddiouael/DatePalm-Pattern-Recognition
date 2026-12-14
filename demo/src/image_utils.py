"""Image decoding and upload validation utilities."""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image

MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}


class InvalidImageError(ValueError):
    """Raised when the uploaded file is not a valid image."""

    def __init__(self, message: str, code: str = "invalid_image", params: dict | None = None):
        super().__init__(message)
        self.code = code
        self.params = params or {}


def validate_upload(file_bytes: bytes, filename: str = "") -> None:
    """Raise InvalidImageError if extension or content is unacceptable."""
    ext = Path(filename).suffix.lower()
    if ext and ext not in ALLOWED_EXTENSIONS:
        raise InvalidImageError(
            f"Unsupported file type '{ext}'. Please upload JPG, JPEG or PNG.",
            code="unsupported_type", params={"ext": ext},
        )
    try:
        image = Image.open(io.BytesIO(file_bytes))
        image.load()  # force decode to catch corrupt files
    except Exception as exc:
        raise InvalidImageError(
            "The uploaded file is not a valid image.", code="invalid_image"
        ) from exc


def decode_image(file_bytes: bytes) -> Image.Image:
    """Decode bytes into an RGB PIL image (assumes validate_upload passed)."""
    return Image.open(io.BytesIO(file_bytes)).convert("RGB")


def ahash64(img: Image.Image) -> int:
    """64-bit average perceptual hash (8x8 grayscale, bit = px > mean).

    Must stay identical to tools/build_dataset_index.py::ahash64.
    """
    import numpy as np

    g = img.convert("L").resize((8, 8), Image.BILINEAR)
    px = np.asarray(g, dtype=np.float32)
    bits = (px > px.mean()).astype(np.uint8)
    v = 0
    for row in bits:
        for b in row:
            v = (v << 1) | int(b)
    return v
