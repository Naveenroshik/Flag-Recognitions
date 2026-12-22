"""Shared inference helper for the trained MobileNetV2 flag classifier."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps
from tensorflow import keras

DEFAULT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = DEFAULT_ROOT / "flag_model.keras"
DEFAULT_LABELS_PATH = DEFAULT_ROOT / "labels.json"
DEFAULT_BG_COLOR = (235, 235, 235)


def preprocess_pil_image(
    img: Image.Image,
    img_size: int = 224,
    bg_color: tuple[int, int, int] = DEFAULT_BG_COLOR,
) -> np.ndarray:
    """Match prepare_data.py loading semantics and return a (1, H, W, 3) float32 batch."""
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (*bg_color, 255))
        img = Image.alpha_composite(background, rgba).convert("RGB")
    else:
        img = img.convert("RGB")

    resized = img.resize((img_size, img_size), Image.Resampling.BICUBIC)
    # flag_model.keras includes Rescaling(1/127.5, offset=-1.0), so keep pixels in [0, 255].
    arr = np.asarray(resized, dtype=np.float32)
    return np.expand_dims(arr, axis=0)


class FlagPredictor:
    """Loads flag_model.keras and labels.json once for repeated inference."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        labels_path: Path = DEFAULT_LABELS_PATH,
    ) -> None:
        self.model_path = Path(model_path)
        self.labels_path = Path(labels_path)

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model file not found: '{self.model_path}'. Run train.py first."
            )
        if not self.labels_path.exists():
            raise FileNotFoundError(
                f"Labels file not found: '{self.labels_path}'. Run train.py first."
            )

        self.labels: list[str] = json.loads(self.labels_path.read_text(encoding="utf-8"))
        self.model = keras.models.load_model(self.model_path, safe_mode=True)

        input_shape = self.model.input_shape
        self.img_size = int(input_shape[1]) if input_shape and input_shape[1] else 224

        # Warm up graph once so first real request is snappy.
        dummy = np.zeros((1, self.img_size, self.img_size, 3), dtype=np.float32)
        self.model.predict(dummy, verbose=0)

    def predict_pil(self, img: Image.Image, top_k: int = 5) -> list[dict[str, Any]]:
        batch = preprocess_pil_image(img, img_size=self.img_size)
        probs = self.model.predict(batch, verbose=0)[0]

        k = max(1, min(top_k, len(self.labels)))
        top_indices = np.argsort(probs)[::-1][:k]
        return [
            {
                "country": self.labels[int(idx)],
                "confidence": float(probs[int(idx)]),
            }
            for idx in top_indices
        ]

    def predict_bytes(self, data: bytes, top_k: int = 5) -> list[dict[str, Any]]:
        with Image.open(io.BytesIO(data)) as img:
            img.load()
            return self.predict_pil(img, top_k=top_k)

    def predict_path(self, path: Path, top_k: int = 5) -> list[dict[str, Any]]:
        with Image.open(path) as img:
            img.load()
            return self.predict_pil(img, top_k=top_k)
