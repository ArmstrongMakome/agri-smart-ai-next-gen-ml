"""Shared image contract and conservative result handling (no TensorFlow import)."""
from dataclasses import dataclass
from io import BytesIO
import warnings

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

CLASS_IDS = ("healthy", "common_rust", "northern_leaf_blight", "grey_leaf_spot")
IMAGE_SIZE = 224
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 25_000_000
MIN_SCORE = 0.70
MIN_MARGIN = 0.15
PREPROCESSING = "rgb_0_255_bilinear_224_rescaling_inside_model"


class InvalidImage(ValueError):
    pass


@dataclass
class PreparedImage:
    pixels: np.ndarray
    width: int
    height: int
    quality_ok: bool
    quality_reason: str | None


def prepare_image(raw: bytes) -> PreparedImage:
    if not raw or len(raw) > MAX_BYTES:
        raise InvalidImage("Choose an image between 1 byte and 10 MB.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(raw)) as source:
                if source.format not in {"JPEG", "PNG", "WEBP"}:
                    raise InvalidImage("Use a JPG, PNG or WebP image.")
                if source.width * source.height > MAX_PIXELS:
                    raise InvalidImage("Resize the image to under 25 megapixels.")
                if getattr(source, "n_frames", 1) != 1:
                    raise InvalidImage("Use a still image, not an animation.")
                image = ImageOps.exif_transpose(source).convert("RGB")
                width, height = image.size
                small = min(width, height) < IMAGE_SIZE
                preview = np.asarray(image.resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32)
                brightness = float(np.mean(preview @ np.array([.299, .587, .114], dtype=np.float32)))
                reason = (
                    "Retake a photo at least 224 pixels on each side." if small else
                    "Retake the photo in brighter natural light." if brightness < 25 else
                    "Retake the photo with less glare." if brightness > 242 else None
                )
                pixels = np.asarray(image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR), dtype=np.float32)
                return PreparedImage(pixels, width, height, reason is None, reason)
    except InvalidImage:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise InvalidImage("The file could not be read as a supported image.") from exc


def classify_scores(scores, model_version: str) -> dict:
    values = np.asarray(scores, dtype=np.float64)
    if values.shape != (4,) or not np.all(np.isfinite(values)) or np.any(values < 0) or np.any(values > 1) or not np.isclose(values.sum(), 1, atol=.01):
        raise ValueError("Model output must be four finite probabilities summing to one.")
    order = np.argsort(values)[::-1]
    confident = values[order[0]] >= MIN_SCORE and values[order[0]] - values[order[1]] >= MIN_MARGIN
    return {
        "mode": "model",
        "status": "prediction" if confident else "uncertain",
        "condition": CLASS_IDS[order[0]] if confident else None,
        "scores": dict(zip(CLASS_IDS, (float(v) for v in values))),
        "model_version": model_version,
        "note": "Preliminary research output, not a diagnosis. Scores are not calibrated diagnostic confidence.",
    }
