"""Skin tone, hair colour and the face texture/geometry from the face close-up."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .detect import DetectionError, Face, Pose

# Face-mesh points on cheeks/forehead for skin sampling
SKIN_POINTS = [50, 280, 151, 101, 330, 118, 347]
FOREHEAD_TOP, CHIN, LEFT_CHEEK_EDGE, RIGHT_CHEEK_EDGE = 10, 152, 234, 454
LEFT_EYE_OUTER, RIGHT_EYE_OUTER, NOSE_TIP = 33, 263, 1
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
             148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]


def _hex(rgb) -> str:
    return "#{:02x}{:02x}{:02x}".format(*[int(v) for v in rgb])


def _robust_colour(px: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Median colour in LAB after dropping the brightest/darkest 15% (highlights, shadows)."""
    lab = cv2.cvtColor(px.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    lo, hi = np.percentile(lab[:, 0], [15, 85])
    keep = lab[(lab[:, 0] >= lo) & (lab[:, 0] <= hi)]
    med = np.median(keep if len(keep) else lab, axis=0)
    rgb = cv2.cvtColor(med.astype(np.uint8).reshape(1, 1, 3), cv2.COLOR_LAB2RGB).reshape(3)
    return rgb, med


@dataclass
class Appearance:
    skin_rgb: np.ndarray
    skin_hex: str
    hair_rgb: np.ndarray | None
    hair_hex: str | None
    texture: np.ndarray  # RGB face crop
    uv: np.ndarray  # (468, 2) OpenGL-convention UVs into the crop
    face_xyz: np.ndarray  # (468, 3) metric-free 3D face points, roll-corrected, y up, z towards viewer
    eye_colour: str = "brown"  # one of MakeHuman's eye textures


def check_face(face: Face) -> list[str]:
    lm = face.lm
    problems = []
    w = abs(lm[RIGHT_CHEEK_EDGE, 0] - lm[LEFT_CHEEK_EDGE, 0])
    if w < 0.18:
        problems.append("Move closer for the face photo so your face fills more of the frame.")
    nose_rel = (lm[NOSE_TIP, 0] - lm[LEFT_CHEEK_EDGE, 0]) / (w + 1e-6)
    if not 0.35 < nose_rel < 0.65:
        problems.append("Look straight at the camera for the face photo.")
    return problems


@dataclass
class SkinSample:
    lab: np.ndarray  # OpenCV LAB (0..255 scale)
    face_px: float  # face width in pixels (bigger = more reliable)
    backlight: float  # how much brighter the whole photo is than the face (high = backlit)


def white_balance(rgb: np.ndarray, strength: float = 0.5) -> np.ndarray:
    """Partial grey-world white balance: removes strong colour casts (e.g. a pink wall)."""
    f = rgb.astype(np.float32)
    means = f.reshape(-1, 3).mean(axis=0) + 1e-6
    gain = (means.mean() / means) ** strength
    return np.clip(f * gain, 0, 255).astype(np.uint8)


def skin_sample(rgb: np.ndarray, lm: np.ndarray) -> SkinSample:
    H, W = rgb.shape[:2]
    pts = lm[:, :2] * np.array([W, H], dtype=np.float32)
    face_px = float(abs(pts[RIGHT_CHEEK_EDGE, 0] - pts[LEFT_CHEEK_EDGE, 0]))
    r = max(2, int(face_px * 0.04))
    patches = []
    for i in SKIN_POINTS:
        x, y = int(pts[i, 0]), int(pts[i, 1])
        patch = rgb[max(0, y - r) : y + r, max(0, x - r) : x + r].reshape(-1, 3)
        if len(patch):
            patches.append(patch)
    if not patches:
        raise DetectionError("Could not read skin tone from the face photo.")
    _, lab = _robust_colour(np.concatenate(patches))
    img_l = cv2.cvtColor(cv2.resize(rgb, (64, 64)), cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32).mean()
    return SkinSample(lab=lab, face_px=face_px, backlight=float(img_l - lab[0]))


def hair_colour(rgb: np.ndarray, lm: np.ndarray, skin_lab: np.ndarray, mask: np.ndarray | None = None):
    """Colour of the band just above the forehead, or None if it looks like skin (bald, very short hair,
    or a photo where hair and skin can't be told apart)."""
    H, W = rgb.shape[:2]
    pts = lm[:, :2] * np.array([W, H], dtype=np.float32)
    face_h = np.linalg.norm(pts[CHIN] - pts[FOREHEAD_TOP])
    x0 = int(max(0, pts[LEFT_CHEEK_EDGE, 0] + 0.15 * (pts[RIGHT_CHEEK_EDGE, 0] - pts[LEFT_CHEEK_EDGE, 0])))
    x1 = int(min(W, pts[RIGHT_CHEEK_EDGE, 0] - 0.15 * (pts[RIGHT_CHEEK_EDGE, 0] - pts[LEFT_CHEEK_EDGE, 0])))
    y1 = int(pts[FOREHEAD_TOP, 1] - 0.04 * face_h)
    y0 = int(max(0, y1 - 0.18 * face_h))
    if y1 <= y0 + 2 or x1 <= x0 + 2:
        return None
    region = rgb[y0:y1, x0:x1]
    if mask is not None:
        m = mask[y0:y1, x0:x1] > 0.6
        region = region[m] if m.sum() > 30 else region.reshape(-1, 3)[:0]
    region = region.reshape(-1, 3)
    if len(region) <= 30:
        return None
    cand, cand_lab = _robust_colour(region)
    return cand if np.linalg.norm(cand_lab - skin_lab) > 18 else None


IRIS = ((468, range(469, 473)), (473, range(474, 478)))  # FaceLandmarker iris centre + ring


def eye_colour(rgb: np.ndarray, lm: np.ndarray) -> str:
    """Rough iris colour as one of MakeHuman's eye textures. Webcam irises are tiny and dark, so it
    only moves away from "brown" when the evidence is clear."""
    if len(lm) < 478:
        return "brown"
    H, W = rgb.shape[:2]
    pts = lm[:, :2] * np.array([W, H], dtype=np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    samples = []
    for centre, ring in IRIS:
        c = pts[centre]
        r = float(np.linalg.norm(pts[list(ring)] - c, axis=1).mean())
        if r < 3:  # iris under ~6 px across: too small to judge
            continue
        x0, x1 = int(max(0, c[0] - r)), int(min(W, c[0] + r + 1))
        y0, y1 = int(max(0, c[1] - r)), int(min(H, c[1] + r + 1))
        d = np.hypot(xx[y0:y1, x0:x1] - c[0], yy[y0:y1, x0:x1] - c[1]) / r
        px = rgb[y0:y1, x0:x1][(d > 0.45) & (d < 0.9)]  # skip the pupil and the iris rim
        if len(px):
            samples.append(px)
    if not samples:
        return "brown"
    lab = cv2.cvtColor(np.concatenate(samples).reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    lab = lab[(lab[:, 0] > 25) & (lab[:, 0] < 200)]  # drop pupil-dark and highlight pixels
    if len(lab) < 12:
        return "brown"
    L, a, b = np.median(lab, axis=0) - np.array([0, 128, 128], np.float32)
    # Webcams make dark eyes look dark grey, so grey/blue/green need a clearly light or tinted iris.
    if L > 80 and b < -10:
        return "lightblue" if L > 130 else "blue"
    if L > 125 and abs(a) < 5 and abs(b) < 5:
        return "grey"
    if L > 90 and a < -6 and b > 4:
        return "green"
    return "brownlight" if L > 120 and b > 8 else "brown"


def _shift_lab(rgb: np.ndarray, delta: np.ndarray, around: np.ndarray | None = None) -> np.ndarray:
    """Shift colours by `delta` in LAB. With `around` (a LAB colour), only pixels close to it get the full
    shift, so correcting skin does not tint hair, eyes or clothes."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    if around is None:
        lab += delta.astype(np.float32)
    else:
        d = np.linalg.norm((lab - around.astype(np.float32))[..., 1:], axis=-1) + 0.5 * np.abs(lab[..., 0] - around[0])
        w = np.exp(-((d / 28.0) ** 2))[..., None]
        lab += w * delta.astype(np.float32)
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)


def analyse(face_rgb: np.ndarray, face: Face, face_pose: Pose | None,
            reference: SkinSample | None = None) -> Appearance:
    """`reference`: a skin sample from a better-lit photo (e.g. the full-body shot). When given,
    the skin tone comes from it and the face texture is colour-matched to it."""
    H, W = face_rgb.shape[:2]
    lm = face.lm
    pts = lm[:, :2] * np.array([W, H], dtype=np.float32)

    # --- skin tone ---
    face_rgb = white_balance(face_rgb)
    own = skin_sample(face_rgb, lm)
    target = reference.lab if reference is not None else own.lab
    if reference is None and own.backlight > 45:
        # backlit and no better photo: lift brightness part-way towards the scene level
        target = own.lab + np.array([min(own.backlight - 45, 35), 0, 0], np.float32)
    if target[0] < 35 or target[0] > 245:
        raise DetectionError("The face photo is too dark or too bright. Try even, natural light.")
    delta = (target - own.lab).astype(np.float32)
    uncorrected = face_rgb
    if np.abs(delta).max() > 1:
        face_rgb = _shift_lab(face_rgb, delta, around=own.lab)  # skin-coloured pixels only
    skin_lab = target.astype(np.float32)
    skin_rgb = cv2.cvtColor(np.clip(skin_lab, 0, 255).astype(np.uint8).reshape(1, 1, 3), cv2.COLOR_LAB2RGB).reshape(3)

    # --- hair colour: judged before the skin correction ---
    hair_rgb = hair_colour(uncorrected, lm, own.lab, face_pose.mask if face_pose is not None else None)

    # --- face texture crop ---
    oval = pts[FACE_OVAL]
    bx0, by0 = oval.min(axis=0)
    bx1, by1 = oval.max(axis=0)
    mx, my = 0.12 * (bx1 - bx0), 0.12 * (by1 - by0)
    cx0, cy0 = int(max(0, bx0 - mx)), int(max(0, by0 - my))
    cx1, cy1 = int(min(W, bx1 + mx)), int(min(H, by1 + my))
    crop = face_rgb[cy0:cy1, cx0:cx1]
    if crop.size == 0:
        raise DetectionError("Your face is too close to the edge of the photo.")
    scale = 512 / max(crop.shape[:2])
    if scale < 1:
        crop = cv2.resize(crop, (int(crop.shape[1] * scale), int(crop.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    uv = np.stack(
        [(pts[:468, 0] - cx0) / (cx1 - cx0), 1.0 - (pts[:468, 1] - cy0) / (cy1 - cy0)], axis=1
    ).astype(np.float32)

    # --- 3D face points (pixel units), roll-corrected ---
    xyz = np.stack([pts[:468, 0], -pts[:468, 1], -lm[:468, 2] * W], axis=1).astype(np.float32)
    eye_l, eye_r = xyz[LEFT_EYE_OUTER], xyz[RIGHT_EYE_OUTER]
    roll = np.arctan2(eye_r[1] - eye_l[1], eye_r[0] - eye_l[0])
    c, s_ = np.cos(-roll), np.sin(-roll)
    centre = xyz.mean(axis=0)
    xy = xyz[:, :2] - centre[:2]
    xyz[:, 0], xyz[:, 1] = xy[:, 0] * c - xy[:, 1] * s_, xy[:, 0] * s_ + xy[:, 1] * c
    xyz[:, 2] -= xyz[:, 2].min()

    return Appearance(
        skin_rgb=skin_rgb,
        skin_hex=_hex(skin_rgb),
        hair_rgb=hair_rgb,
        hair_hex=_hex(hair_rgb) if hair_rgb is not None else None,
        texture=crop,
        uv=uv,
        face_xyz=xyz,
        eye_colour=eye_colour(uncorrected, lm),
    )
