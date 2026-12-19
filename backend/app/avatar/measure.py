"""Body measurements from a front and (optional) side photo.

Widths come from the front person-mask, depths from the side person-mask, and everything is
scaled by the user's real height. Results are estimates for a visual avatar, not tailoring
measurements, and are clamped to plausible human ranges.
"""

from __future__ import annotations

import math

import numpy as np

from .detect import DetectionError, Pose

# MediaPipe pose indices
NOSE = 0
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 11, 12, 13, 14, 15, 16
L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN = 23, 24, 25, 26, 27, 28
FOOT = [29, 30, 31, 32]  # heels + toes

# Typical depth/width ratios used when there is no side photo.
DEFAULT_DEPTH_RATIO = {"chest": 0.74, "waist": 0.78, "hip": 0.70}


def _row_run(mask: np.ndarray, y: int, cx: int, thr: float = 0.5) -> tuple[int, int] | None:
    """Left/right x of the contiguous mask run on row y that contains (or is nearest to) cx."""
    h, w = mask.shape
    rows = mask[max(0, y - 2) : min(h, y + 3)]
    row = rows.mean(axis=0) > thr
    if not row.any():
        return None
    if not row[cx]:
        xs = np.flatnonzero(row)
        cx = int(xs[np.argmin(np.abs(xs - cx))])
    left = cx
    while left > 0 and row[left - 1]:
        left -= 1
    right = cx
    while right < w - 1 and row[right + 1]:
        right += 1
    return left, right


ARM_L = (L_SH, L_EL, L_WR, 19)  # shoulder, elbow, wrist, index finger
ARM_R = (R_SH, R_EL, R_WR, 20)


def _arm_x(P: np.ndarray, y: float, chain: tuple[int, ...]) -> float | None:
    """x of the arm centre line on row y (pixel coords), or None if the arm doesn't cross that row."""
    pts = P[list(chain)]
    for a, b in zip(pts[:-1], pts[1:]):
        lo, hi = sorted((a[1], b[1]))
        if lo <= y <= hi and hi - lo > 1e-3:
            t = (y - a[1]) / (b[1] - a[1])
            return float(a[0] + t * (b[0] - a[0]))
    return None


def _width(mask, y, cx) -> float:
    r = _row_run(mask, int(round(y)), int(round(cx)))
    return float(r[1] - r[0] + 1) if r else 0.0


def _body_extent(p: Pose) -> tuple[float, float]:
    """Top of head (mask) and bottom of feet (landmarks) in pixels."""
    H, W = p.height, p.width
    lm = p.lm
    xs = lm[[L_SH, R_SH, L_HIP, R_HIP], 0] * W
    x0, x1 = int(max(0, xs.min())), int(min(W - 1, xs.max()))
    band = p.mask[:, x0 : x1 + 1] > 0.5
    rows = np.flatnonzero(band.any(axis=1))
    if not len(rows):
        raise DetectionError("Could not find your outline. Use a plain background and even light.")
    top = float(rows[0])
    bottom = float(lm[FOOT, 1].max() * H)
    return top, bottom


def _ellipse_circ(w: float, d: float) -> float:
    a, b = w / 2, d / 2
    h = ((a - b) ** 2) / ((a + b) ** 2) if a + b else 0
    return math.pi * (a + b) * (1 + 3 * h / (10 + math.sqrt(4 - 3 * h)))


def check_front(p: Pose) -> list[str]:
    lm = p.lm
    problems = []
    needed = [NOSE, L_SH, R_SH, L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN]
    if (lm[needed, 3] < 0.5).any():
        problems.append("Your whole body (head to feet) must be visible in the front photo.")
    sh_w = abs(lm[L_SH, 0] - lm[R_SH, 0])
    torso_h = abs((lm[L_HIP, 1] + lm[R_HIP, 1]) / 2 - (lm[L_SH, 1] + lm[R_SH, 1]) / 2) + 1e-6
    if sh_w * p.width / (torso_h * p.height) < 0.45:
        problems.append("Face the camera squarely in the front photo.")
    return problems


def check_side(p: Pose) -> list[str]:
    lm = p.lm
    sh_w = abs(lm[L_SH, 0] - lm[R_SH, 0]) * p.width
    torso_h = abs((lm[L_HIP, 1] + lm[R_HIP, 1]) / 2 - (lm[L_SH, 1] + lm[R_SH, 1]) / 2) * p.height + 1e-6
    problems = []
    if sh_w / torso_h > 0.3:
        problems.append("Turn 90° sideways for the side photo.")
    if max(lm[L_AN, 3], lm[R_AN, 3]) < 0.4 or lm[NOSE, 3] < 0.4:
        problems.append("Your whole body must be visible in the side photo.")
    return problems


def measure(front: Pose, side: Pose | None, height_cm: float) -> dict:
    warnings: list[str] = []
    lm, H, W, mask = front.lm, front.height, front.width, front.mask
    P = lm[:, :2] * np.array([W, H], dtype=np.float32)  # pixel coords

    top, bottom = _body_extent(front)
    body_px = bottom - top
    if body_px < 0.4 * H:
        raise DetectionError("Stand further from the camera so you fill most of the frame height.")
    s = height_cm / body_px  # cm per pixel

    def frac(y: float) -> float:  # 0 at head top, 1 at floor
        return float(np.clip((y - top) / body_px, 0, 1))

    sh_y = (P[L_SH, 1] + P[R_SH, 1]) / 2
    hip_y = (P[L_HIP, 1] + P[R_HIP, 1]) / 2
    knee_y = (P[L_KN, 1] + P[R_KN, 1]) / 2
    ankle_y = (P[L_AN, 1] + P[R_AN, 1]) / 2
    cx_sh = (P[L_SH, 0] + P[R_SH, 0]) / 2
    cx_hip = (P[L_HIP, 0] + P[R_HIP, 0]) / 2
    torso = hip_y - sh_y
    joint_sh_w = float(np.linalg.norm(P[L_SH] - P[R_SH]))

    def cx_at(y):  # body centre line between shoulders and hips
        t = np.clip((y - sh_y) / (torso + 1e-6), 0, 1.5)
        return cx_sh + (cx_hip - cx_sh) * t

    # --- front widths (px), keeping the arms out of the torso outline ---
    arm_half = 0.025 * body_px  # half an arm's thickness
    merged_rows = 0

    def torso_w(y: float, cx: float) -> float:
        """Torso width on row y. If the arms touch the body, the outline is cut at the arms' inner edge."""
        nonlocal merged_rows
        r = _row_run(mask, int(round(y)), int(round(cx)))
        if not r:
            return 0.0
        left, right = float(r[0]), float(r[1])
        xs = [x for x in (_arm_x(P, y, ARM_L), _arm_x(P, y, ARM_R)) if x is not None]
        lb = max((x for x in xs if x < cx), default=None)
        rb = min((x for x in xs if x > cx), default=None)
        merged = False
        if lb is not None and left <= lb + arm_half:
            left, merged = lb + arm_half, True
        if rb is not None and right >= rb - arm_half:
            right, merged = rb - arm_half, True
        merged_rows += merged
        return max(right - left + 1, 0.0)

    chest_y = sh_y + 0.28 * torso
    chest_w = torso_w(chest_y, cx_at(chest_y))
    if not 0 < chest_w <= joint_sh_w * 1.0:
        chest_w = joint_sh_w * 0.92

    waist_rows = [sh_y + t * torso for t in np.linspace(0.5, 0.8, 7)]
    waist_ws = [(torso_w(y, cx_at(y)), y) for y in waist_rows]
    waist_ws = [(w_, y) for w_, y in waist_ws if 0 < w_ < joint_sh_w * 1.05]
    waist_w, waist_y = min(waist_ws) if waist_ws else (chest_w * 0.85, sh_y + 0.65 * torso)

    hip_rows = [hip_y + t * torso for t in np.linspace(-0.05, 0.2, 6)]
    hip_ws = [(torso_w(y, cx_hip), y) for y in hip_rows]
    hip_ws = [(w_, y) for w_, y in hip_ws if 0 < w_ < joint_sh_w * 1.6]
    hip_w, hip_level_y = max(hip_ws) if hip_ws else (chest_w * 0.95, hip_y + 0.08 * torso)

    # The pose model finds joints reliably even under clothing, but the silhouette measures the
    # clothes. Keep silhouette widths within a band set by the skeleton (hip joints sit inside the
    # pelvis: hip breadth is ~1.6-1.9x their spacing) so loose jackets/coats can't inflate the body.
    hip_joint_w = float(abs(P[L_HIP, 0] - P[R_HIP, 0]))
    hip_prior = 1.72 * hip_joint_w
    clamped = loose = False
    if hip_prior > 0:
        if hip_w > 1.15 * hip_prior:  # silhouette is clothing (open jacket, coat): trust the skeleton
            hip_w, loose = hip_prior, True
        elif hip_w < 0.88 * hip_prior:
            hip_w, clamped = 0.88 * hip_prior, True
    upper = (0.88 if loose else 1.05) * max(chest_w, hip_w)
    new_waist = float(np.clip(waist_w, 0.68 * max(chest_w, hip_w), upper))
    clamped |= loose or abs(new_waist - waist_w) > 0.05 * waist_w
    waist_w = new_waist
    if clamped:
        warnings.append("Loose clothing hid part of your shape, so some widths were estimated from your "
                        "skeleton. Fitted clothes give a more accurate avatar.")

    if merged_rows:
        warnings.append("Your arms touched your body, so torso widths were estimated. Hold arms slightly out.")

    # crotch: walk up from knee level along the centre line until we hit the body
    crotch_y = hip_y + 0.35 * (knee_y - hip_y)
    for y in np.arange(knee_y, hip_y, -1.0):
        if mask[int(y), int(np.clip(cx_hip, 0, W - 1))] > 0.5:
            crotch_y = float(y)
            break

    crotch_y = min(crotch_y, hip_y + 0.055 * body_px)
    thigh_y = crotch_y + 0.15 * (knee_y - crotch_y)
    thighs = [_width(mask, thigh_y, (P[i, 0] + P[k, 0]) / 2) for i, k in ((L_HIP, L_KN), (R_HIP, R_KN))]
    thigh_w = float(np.mean([t for t in thighs if t > 0])) if any(t > 0 for t in thighs) else hip_w * 0.45
    if thigh_w > hip_w * 0.55:  # thighs touching: the run spans both legs
        thigh_w = hip_w * 0.47

    upper_arm = (np.linalg.norm(P[L_SH] - P[L_EL]) + np.linalg.norm(P[R_SH] - P[R_EL])) / 2
    forearm = (np.linalg.norm(P[L_EL] - P[L_WR]) + np.linalg.norm(P[R_EL] - P[R_WR])) / 2

    # --- side depths ---
    depth_px: dict[str, float] = {}
    if side is not None:
        try:
            stop, sbottom = _body_extent(side)
            sbody = sbottom - stop
            sl = side.lm[:, :2] * np.array([side.width, side.height], dtype=np.float32)
            s_cx_sh = (sl[L_SH, 0] + sl[R_SH, 0]) / 2
            s_cx_hip = (sl[L_HIP, 0] + sl[R_HIP, 0]) / 2
            s_sh_y = (sl[L_SH, 1] + sl[R_SH, 1]) / 2
            s_hip_y = (sl[L_HIP, 1] + sl[R_HIP, 1]) / 2
            ratio = body_px / sbody  # convert side px to front px

            def s_cx(y):
                t = np.clip((y - s_sh_y) / (s_hip_y - s_sh_y + 1e-6), 0, 1.5)
                return s_cx_sh + (s_cx_hip - s_cx_sh) * t

            for name, fy in (("chest", chest_y), ("waist", waist_y), ("hip", hip_level_y)):
                sy = stop + frac(fy) * sbody
                d = _width(side.mask, sy, s_cx(sy)) * ratio
                if d > 0:
                    depth_px[name] = d
        except DetectionError:
            warnings.append("Side photo could not be used; body depth is estimated.")
    else:
        warnings.append("No side photo; body depth is estimated from typical proportions.")

    widths = {"chest": chest_w, "waist": waist_w, "hip": hip_w}
    depths = {}
    for k, w_ in widths.items():
        d = depth_px.get(k, w_ * DEFAULT_DEPTH_RATIO[k])
        depths[k] = float(np.clip(d, 0.5 * w_, 1.15 * w_))

    hc = height_cm

    def cm(px, lo, hi):  # px -> cm, clamped to a fraction-of-height range
        return round(float(np.clip(px * s, lo * hc, hi * hc)), 1)

    m = {
        "height": round(hc, 1),
        "shoulder_width": cm(joint_sh_w * 1.12, 0.19, 0.30),
        "chest_width": cm(widths["chest"], 0.15, 0.27),
        "chest_depth": cm(depths["chest"], 0.10, 0.22),
        "waist_width": cm(widths["waist"], 0.12, 0.27),
        "waist_depth": cm(depths["waist"], 0.09, 0.22),
        "hip_width": cm(widths["hip"], 0.16, 0.30),
        "hip_depth": cm(depths["hip"], 0.11, 0.22),
        "thigh_width": cm(thigh_w, 0.07, 0.14),
        "upper_arm_length": cm(upper_arm, 0.15, 0.22),
        "forearm_length": cm(forearm, 0.13, 0.19),
        "hip_joint_spacing": cm(abs(P[L_HIP, 0] - P[R_HIP, 0]), 0.08, 0.16),
    }
    for k in ("chest", "waist", "hip"):
        m[f"{k}_circumference"] = round(_ellipse_circ(m[f"{k}_width"], m[f"{k}_depth"]), 1)

    # Vertical landmarks as fractions of height from the head top (0) to the floor (1).
    fr = {
        "shoulder": frac(sh_y),
        "chest": frac(chest_y),
        "waist": frac(waist_y),
        "hip_joint": frac(hip_y),
        "hip": frac(hip_level_y),
        "crotch": frac(crotch_y),
        "knee": frac(knee_y),
        "ankle": frac(ankle_y),
    }
    # keep the order sane even if detection was noisy
    lo = {"shoulder": 0.14, "chest": 0.22, "waist": 0.33, "hip_joint": 0.44, "hip": 0.46, "crotch": 0.48, "knee": 0.68, "ankle": 0.93}
    hi = {"shoulder": 0.22, "chest": 0.32, "waist": 0.45, "hip_joint": 0.53, "hip": 0.56, "crotch": 0.58, "knee": 0.78, "ankle": 0.98}
    fr = {k: round(float(np.clip(v, lo[k], hi[k])), 4) for k, v in fr.items()}
    # touching thighs make the detected crotch too low; anatomically it sits just below the hip joint
    fr["crotch"] = float(np.clip(fr["crotch"], fr["hip_joint"] + 0.02, fr["hip_joint"] + 0.055))
    fr["hip"] = min(max(fr["hip"], fr["hip_joint"]), fr["crotch"] - 0.005)

    return {"measurements_cm": m, "levels": fr, "warnings": warnings, "used_side_photo": bool(depth_px),
            "loose_hips": loose}
