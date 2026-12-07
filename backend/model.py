"""Loads only a trusted local artifact produced by ml/train.py."""
import json
import logging
from pathlib import Path
import threading

import numpy as np
from .domain import CLASS_IDS, PREPROCESSING

log = logging.getLogger(__name__)


class ModelRuntime:
    def __init__(self, directory: Path):
        self.ready = False
        self.version = None
        self._model = None
        self._lock = threading.Lock()
        model_path, meta_path = directory / "maize.keras", directory / "metadata.json"
        if not model_path.exists() or not meta_path.exists():
            return
        try:
            meta = json.loads(meta_path.read_text())
            if meta.get("classes") != list(CLASS_IDS) or meta.get("preprocessing") != PREPROCESSING:
                raise ValueError("Incompatible class order or preprocessing contract.")
            version = meta.get("model_version")
            if not isinstance(version, str) or not 1 <= len(version) <= 120:
                raise ValueError("Missing model version.")
            import tensorflow as tf
            model = tf.keras.models.load_model(model_path, compile=False, safe_mode=True)
            if tuple(model.input_shape[1:]) != (224, 224, 3) or tuple(model.output_shape[1:]) != (4,):
                raise ValueError("Incompatible model input/output shape.")
            self._model = model
            self.version = version
            self.ready = True
        except Exception:
            log.exception("Model could not be loaded; prediction remains disabled.")

    def predict(self, pixels: np.ndarray) -> np.ndarray:
        if not self.ready:
            raise RuntimeError("No trained model is ready.")
        with self._lock:
            return np.asarray(self._model(pixels[None, ...], training=False))[0]
