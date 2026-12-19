"""Runs the avatar pipeline for one Avatar row and stores the result."""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path

import cv2
import numpy as np
from sqlmodel import Session

from ..config import get_settings
from ..db import get_engine
from ..models import Avatar
from . import appearance, detect, makehuman, measure, mesh

log = logging.getLogger(__name__)


def captures_dir(avatar_id: int) -> Path:
    return get_settings().data_path / "captures" / str(avatar_id)


def avatar_dir(user_id: int, avatar_id: int) -> Path:
    return get_settings().data_path / "avatars" / str(user_id) / str(avatar_id)


def run(avatar_id: int) -> None:
    """Background task: read the captured photos, build the avatar, update the row."""
    with Session(get_engine()) as session:
        av = session.get(Avatar, avatar_id)
        if av is None:
            return
        src = captures_dir(avatar_id)
        try:
            result = _build(av, src)
            av.status = "review"
            av.glb_path = result["glb"]
            av.shape_params = result["params"]
            av.skin_tone = result["skin"]
            av.pipeline = result["engine"]
            av.error = None
        except detect.DetectionError as e:
            av.status, av.error = "failed", str(e)
        except Exception:  # noqa: BLE001
            log.exception("avatar %s failed", avatar_id)
            av.status, av.error = "failed", "Something went wrong while building your avatar. Please try again."
        finally:
            # Privacy: raw photos are deleted as soon as processing ends (success or failure).
            shutil.rmtree(src, ignore_errors=True)
        session.add(av)
        session.commit()


def _head_crop(rgb, pose: detect.Pose):
    """Square crop around the head from a full-body photo, upscaled so the face detector can see it."""
    H, W = rgb.shape[:2]
    P = pose.lm[:, :2] * np.array([W, H], dtype=np.float32)
    nose, ear_l, ear_r = P[0], P[7], P[8]
    half = max(float(np.linalg.norm(ear_l - ear_r)) * 1.6, 0.05 * H)
    x0, y0 = int(max(0, nose[0] - half)), int(max(0, nose[1] - half))
    x1, y1 = int(min(W, nose[0] + half)), int(min(H, nose[1] + half))
    crop = rgb[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    s = 512 / max(crop.shape[:2])
    return cv2.resize(crop, (int(crop.shape[1] * s), int(crop.shape[0] * s)), interpolation=cv2.INTER_CUBIC)


def _front_head(front_rgb, front: detect.Pose):
    """The head from the full-body photo, enlarged, with its face landmarks (None if not found)."""
    head = _head_crop(appearance.white_balance(front_rgb), front)
    if head is None:
        return None
    try:
        return head, detect.detect_face(head)
    except detect.DetectionError:
        return None


def _better_lit_skin(face_rgb, face, front_rgb, front: detect.Pose, front_head=None) -> appearance.SkinSample | None:
    """Webcam face shots are often backlit. If the full-body photo shows the face in better light,
    use it as the skin-tone reference. The face there is small, so detect it on an enlarged head crop."""
    fh = front_head if front_head is not None else _front_head(front_rgb, front)
    if fh is None:
        return None
    head, front_face = fh
    own = appearance.skin_sample(appearance.white_balance(face_rgb), face.lm)
    ref = appearance.skin_sample(head, front_face.lm)
    if ref.backlight < own.backlight - 8 or ref.lab[0] > own.lab[0] + 15:
        return ref
    return None


def _hair_from_front(look: appearance.Appearance, front_head) -> None:
    """If the face photo could not tell hair from skin, try the head in the full-body photo."""
    if look.hair_rgb is not None or front_head is None:
        return
    head, front_face = front_head
    own = appearance.skin_sample(head, front_face.lm)
    rgb = appearance.hair_colour(head, front_face.lm, own.lab)
    if rgb is not None:
        look.hair_rgb, look.hair_hex = rgb, appearance._hex(rgb)


def _build(av: Avatar, src: Path) -> dict:
    face_rgb = detect.load_rgb((src / "face.jpg").read_bytes())
    front_rgb = detect.load_rgb((src / "front.jpg").read_bytes())
    side_path = src / "side.jpg"
    side_rgb = detect.load_rgb(side_path.read_bytes()) if side_path.exists() else None

    face = detect.detect_face(face_rgb)
    try:
        face_pose = detect.detect_pose(face_rgb, "face")
    except detect.DetectionError:
        face_pose = None
    problems = appearance.check_face(face)

    front = detect.detect_pose(front_rgb, "front")
    problems += measure.check_front(front)
    side, side_note = None, None
    if side_rgb is not None:
        try:
            side = detect.detect_pose(side_rgb, "side")
            side_problems = measure.check_side(side)
        except detect.DetectionError as e:
            side_problems = [str(e)]
        if side_problems:  # unusable side photo: fall back to estimated depth
            side, side_note = None, "Side photo not used: " + " ".join(side_problems)
    if problems:
        raise detect.DetectionError(" ".join(problems))

    front_head = _front_head(front_rgb, front)
    look = appearance.analyse(face_rgb, face, face_pose,
                              reference=_better_lit_skin(face_rgb, face, front_rgb, front, front_head))
    _hair_from_front(look, front_head)
    height = float(av.height_cm or 170)
    m = measure.measure(front, side, height)
    if side_note:
        m["warnings"] = [w for w in m["warnings"] if not w.startswith("No side photo")] + [side_note]
    out = avatar_dir(av.user_id, av.id)  # type: ignore[arg-type]
    out.mkdir(parents=True, exist_ok=True)
    glb = out / "avatar.glb"
    mc = m["measurements_cm"]
    params = {**m, "skin_tone": look.skin_hex, "hair_colour": look.hair_hex, "eye_colour": look.eye_colour,
              "body_type": av.body_type or "male", "pipeline_version": 4}

    engine = "basic"
    if makehuman.available():
        try:
            fit = makehuman.build(
                glb, gender=av.body_type or "male", height_cm=height,
                girths_cm={"chest": mc.get("chest_circumference"), "waist": mc.get("waist_circumference"),
                           "hip": mc.get("hip_circumference")},
                skin_hex=look.skin_hex, hair_hex=look.hair_hex, eye_colour=look.eye_colour,
            )
            engine = "makehuman"
            params["makehuman"] = {k: fit[k] for k in ("weight_macro", "height_macro", "targets", "girths_cm", "outfit") if k in fit}
        except makehuman.MakeHumanError:
            log.exception("MakeHuman avatar failed for avatar %s; using the basic body", av.id)
    if engine == "basic":
        scene = mesh.build_body(mc, m["levels"], look)
        glb.write_bytes(mesh.export_glb(scene))  # the basic body paints the face photo onto its head
    params["engine"] = engine
    (out / "params.json").write_text(json.dumps(params, indent=2))
    return {"glb": str(glb.relative_to(get_settings().data_path)), "params": params, "skin": look.skin_hex,
            "engine": engine}
