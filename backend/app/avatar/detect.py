"""MediaPipe detection on still photos (pose landmarks + person mask, face mesh)."""

from __future__ import annotations

import io
import threading
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from ..config import get_settings

MODEL_URLS = {
    "pose_landmarker_heavy.task": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task",
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
}
MAX_SIDE = 1280

_lock = threading.Lock()
_pose = None
_face = None


class DetectionError(ValueError):
    """A photo could not be used; the message is shown to the user."""


@dataclass
class Pose:
    lm: np.ndarray  # (33, 4) normalised x, y, z, visibility
    mask: np.ndarray  # (H, W) float 0..1 person probability
    width: int
    height: int


@dataclass
class Face:
    lm: np.ndarray  # (478, 3) normalised x, y, z (z in units of image width)
    width: int
    height: int


def model_path(name: str) -> Path:
    d = get_settings().data_path / "models"
    d.mkdir(parents=True, exist_ok=True)
    p = d / name
    if not p.exists():
        tmp = p.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URLS[name], tmp)
        tmp.replace(p)
    return p


def _landmarkers():
    global _pose, _face
    if _pose is None:
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        _pose = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(model_path("pose_landmarker_heavy.task"))),
                running_mode=vision.RunningMode.IMAGE,
                num_poses=1,
                output_segmentation_masks=True,
            )
        )
        _face = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(model_path("face_landmarker.task"))),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=1,
            )
        )
    return _pose, _face


def load_rgb(data: bytes) -> np.ndarray:
    """Decode an uploaded photo, honour EXIF rotation, cap the long side."""
    try:
        img = Image.open(io.BytesIO(data))
        img = ImageOps.exif_transpose(img).convert("RGB")
    except Exception as e:  # noqa: BLE001
        raise DetectionError("This file is not a readable image.") from e
    if max(img.size) > MAX_SIDE:
        img.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    return np.asarray(img)


def _mp_image(rgb: np.ndarray):
    import mediapipe as mp

    return mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))


def detect_pose(rgb: np.ndarray, label: str) -> Pose:
    pose, _ = _landmarkers()
    with _lock:  # MediaPipe task objects are not thread-safe
        res = pose.detect(_mp_image(rgb))
    if not res.pose_landmarks:
        raise DetectionError(f"No person found in the {label} photo.")
    lm = np.array([[p.x, p.y, p.z, p.visibility or 0.0] for p in res.pose_landmarks[0]], dtype=np.float32)
    mask = res.segmentation_masks[0].numpy_view().astype(np.float32) if res.segmentation_masks else None
    if mask is None:
        raise DetectionError(f"Could not separate you from the background in the {label} photo.")
    if mask.ndim == 3:
        mask = mask[..., 0]
    return Pose(lm=lm, mask=mask, width=rgb.shape[1], height=rgb.shape[0])


def detect_face(rgb: np.ndarray) -> Face:
    _, face = _landmarkers()
    with _lock:
        res = face.detect(_mp_image(rgb))
    if not res.face_landmarks:
        raise DetectionError("No face found in the face photo. Face the camera in good light.")
    lm = np.array([[p.x, p.y, p.z] for p in res.face_landmarks[0]], dtype=np.float32)
    return Face(lm=lm, width=rgb.shape[1], height=rgb.shape[0])
