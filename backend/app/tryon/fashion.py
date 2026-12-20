"""Marqo-FashionSigLIP (Apache-2.0) image and text embeddings, run with onnxruntime on the CPU.

The model files live in ml/models/fashion-siglip/ (git-ignored; see ml/README.md). Image and text
embeddings share one space, so "how much does this photo look like 'a sleeveless tank top'" is a
cosine similarity.
"""

from __future__ import annotations

import os
import re
import threading
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from ..config import get_settings

SIZE = 224
CONTEXT = 64


class FashionModelMissing(RuntimeError):
    pass


def model_dir() -> Path:
    return get_settings().fashion_model_path


def available() -> bool:
    d = model_dir()
    return all((d / f).exists() for f in ("vision_model.onnx", "text_model.onnx", "tokenizer.json"))


def _canonicalize(text: str) -> str:
    """open_clip's "canonicalize" cleaning, which this model was trained with."""
    text = re.sub(r"[^\w\s]", "", text.lower())
    return re.sub(r"\s+", " ", text).strip()


class FashionModel:
    def __init__(self, d: Path):
        os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")  # read when onnxruntime loads
        import onnxruntime as ort
        from tokenizers import Tokenizer

        if not available():
            raise FashionModelMissing(f"Fashion model files not found in {d}")
        ort.disable_telemetry_events()  # onnxruntime reports usage to Microsoft unless told not to
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        cpu = ["CPUExecutionProvider"]
        self.vision = ort.InferenceSession(str(d / "vision_model.onnx"), opts, providers=cpu)
        self.text = ort.InferenceSession(str(d / "text_model.onnx"), opts, providers=cpu)
        self.tok = Tokenizer.from_file(str(d / "tokenizer.json"))  # pads/truncates to 64 itself
        self._lock = threading.Lock()  # one inference at a time keeps memory predictable
        self._text_cache: dict[str, np.ndarray] = {}

    def embed_image(self, rgb: np.ndarray) -> np.ndarray:
        """rgb: HxWx3 uint8. Squash-resize to 224 (bicubic), scale to [-1, 1]."""
        x = cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        x = (x / 255.0 - 0.5) / 0.5
        x = x.transpose(2, 0, 1)[None]
        with self._lock:
            (e,) = self.vision.run(None, {"pixel_values": x})
        return _unit(e[0])

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        todo = [t for t in texts if t not in self._text_cache]
        if todo:
            ids = np.array([self.tok.encode(_canonicalize(t)).ids[:CONTEXT] for t in todo], dtype=np.int64)
            with self._lock:
                (e,) = self.text.run(None, {"input_ids": ids})
            for t, v in zip(todo, e):
                self._text_cache[t] = _unit(v)
        return np.stack([self._text_cache[t] for t in texts])


def _unit(v: np.ndarray) -> np.ndarray:
    return (v / (np.linalg.norm(v) + 1e-8)).astype(np.float32)


_load_lock = threading.Lock()


@lru_cache(maxsize=1)
def _model() -> FashionModel:
    return FashionModel(model_dir())


def get_model() -> FashionModel:
    """Loaded once (about 3 s and 1 GB of RAM), then kept."""
    with _load_lock:
        return _model()
