"""Parametric avatar mesh: a lofted body driven by measurements + the user's own 3D face.

Coordinates: metres, y up, feet on y=0, avatar faces +z. All avatars share the same
construction (same ring/segment counts), so garments built for the base body can later be
deformed to every user's shape.
"""

from __future__ import annotations

import io

import cv2
import numpy as np
import trimesh
from PIL import Image

from .appearance import CHIN, FACE_OVAL, FOREHEAD_TOP, LEFT_CHEEK_EDGE, RIGHT_CHEEK_EDGE, Appearance

SEG = 36  # points around each ring
BASE_LAYER = np.array([58, 63, 75], dtype=np.uint8)  # neutral grey "base layer" (top + shorts)
# default outfit: light T-shirt, navy shorts
SHIRT = np.array([236, 238, 242], dtype=np.uint8)
SHORTS = np.array([52, 63, 92], dtype=np.uint8)
SOCK = np.array([45, 48, 56], dtype=np.uint8)


def _tessellation() -> np.ndarray:
    from mediapipe.tasks.python.vision.face_landmarker import FaceLandmarksConnections as C

    t = C.FACE_LANDMARKS_TESSELATION
    return np.array([[t[i].start, t[i + 1].start, t[i + 2].start] for i in range(0, len(t), 3)], dtype=np.int64)


def _smooth(x: np.ndarray, passes: int = 2) -> np.ndarray:
    x = x.astype(np.float64).copy()
    for _ in range(passes):
        x[1:-1] = 0.25 * x[:-2] + 0.5 * x[1:-1] + 0.25 * x[2:]
    return x


def _profile(ctrl: list[tuple[float, float, float]], n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample (t, a, b) control points at n positions along t in [0, 1]."""
    c = np.array(ctrl, dtype=np.float64)
    t = np.linspace(0, 1, n)
    return t, _smooth(np.interp(t, c[:, 0], c[:, 1])), _smooth(np.interp(t, c[:, 0], c[:, 2]))


def loft(centres: np.ndarray, a: np.ndarray, b: np.ndarray, side: np.ndarray, exponent: float = 2.0,
         seg: int = SEG) -> tuple[np.ndarray, np.ndarray]:
    """Closed tube through ring centres with superelliptic cross-sections (half-axes a, b).

    `side` is the world direction the a-axis should follow (e.g. +x for the torso).
    """
    n = len(centres)
    th = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    cs, sn = np.cos(th), np.sin(th)
    ex = 2.0 / exponent
    X = np.sign(cs) * np.abs(cs) ** ex
    Z = np.sign(sn) * np.abs(sn) ** ex
    verts = []
    for i in range(n):
        t = centres[min(i + 1, n - 1)] - centres[max(i - 1, 0)]
        t = t / (np.linalg.norm(t) + 1e-9)
        u = side - np.dot(side, t) * t
        u = u / (np.linalg.norm(u) + 1e-9)
        v = np.cross(u, t)
        verts.append(centres[i] + np.outer(a[i] * X, u) + np.outer(b[i] * Z, v))
    V = np.concatenate(verts + [centres[:1], centres[-1:]])
    F = []
    for i in range(n - 1):
        r0, r1 = i * seg, (i + 1) * seg
        for j in range(seg):
            j1 = (j + 1) % seg
            F += [[r0 + j, r0 + j1, r1 + j1], [r0 + j, r1 + j1, r1 + j]]
    c0, c1 = n * seg, n * seg + 1
    last = (n - 1) * seg
    for j in range(seg):
        j1 = (j + 1) % seg
        F += [[c0, j1, j], [c1, last + j, last + j1]]
    V, F = np.asarray(V), np.asarray(F, dtype=np.int64)
    if trimesh.Trimesh(V, F, process=False).volume < 0:
        F = F[:, ::-1]
    return V, F


class _Builder:
    def __init__(self):
        self.V, self.F, self.C = [], [], []
        self.n = 0

    def add(self, V, F, colours):
        colours = np.broadcast_to(np.asarray(colours, dtype=np.uint8), (len(V), 3))
        self.V.append(V)
        self.F.append(F + self.n)
        self.C.append(colours)
        self.n += len(V)

    def mesh(self) -> trimesh.Trimesh:
        V = np.concatenate(self.V)
        C = np.concatenate(self.C)
        rgba = np.concatenate([C, np.full((len(C), 1), 255, np.uint8)], axis=1)
        return trimesh.Trimesh(V, np.concatenate(self.F), vertex_colors=rgba, process=False)


def _ring_colours(n_rings: int, mask_rings: np.ndarray, skin, cloth) -> np.ndarray:
    per_ring = np.where(mask_rings[:, None], cloth, skin).astype(np.uint8)
    cols = np.repeat(per_ring, SEG, axis=0)
    return np.concatenate([cols, per_ring[:1], per_ring[-1:]])


def build_body(meas: dict, levels: dict, look: Appearance | None, skin_rgb=(200, 163, 138)) -> trimesh.Scene:
    m = {k: v / 100.0 for k, v in meas.items()}  # cm -> m
    H = m["height"]
    skin = np.asarray(look.skin_rgb if look is not None else skin_rgb, dtype=np.uint8)
    y = {k: H * (1 - f) for k, f in levels.items()}  # fraction-from-top -> height above floor

    head_h = float(np.clip(H - (y["shoulder"] + 0.05 * H), 0.12 * H, 0.14 * H))
    chin_y = H - head_h
    neck_r = min(0.034 * H * float(np.clip(m["chest_width"] / (0.2 * H), 0.85, 1.2)), 0.03 * H)
    b = _Builder()

    # ---- torso: crotch -> neck base ----
    sh_top = y["shoulder"] + 0.025 * H
    neck_base = sh_top + 0.02 * H
    ctrl_y = [y["crotch"], y["hip"], y["hip_joint"], y["waist"], y["chest"], y["shoulder"], sh_top, neck_base]
    ctrl_a = [m["hip_width"] * 0.42, m["hip_width"] / 2, m["hip_width"] * 0.49, m["waist_width"] / 2,
              m["chest_width"] / 2, m["shoulder_width"] * 0.40, m["shoulder_width"] * 0.26, neck_r * 1.1]
    ctrl_b = [m["hip_depth"] * 0.42, m["hip_depth"] / 2, m["hip_depth"] * 0.48, m["waist_depth"] / 2,
              m["chest_depth"] / 2, m["chest_depth"] * 0.42, m["chest_depth"] * 0.30, neck_r * 1.0]
    ys = np.array(ctrl_y)
    order = np.argsort(ys)
    ts = (ys[order] - ys.min()) / (ys.max() - ys.min())
    n_t = 40
    t, a, bb = _profile(list(zip(ts, np.array(ctrl_a)[order], np.array(ctrl_b)[order])), n_t)
    ty = ys.min() + t * (ys.max() - ys.min())
    zoff = np.interp(ty, [y["hip"], y["waist"], y["chest"]], [-0.012, 0.0, 0.012])
    centres = np.stack([np.zeros(n_t), ty, zoff], axis=1)
    V, F = loft(centres, a, bb, np.array([1.0, 0, 0]), exponent=2.5)
    top_cloth_end = y["chest"] + 0.35 * (y["shoulder"] - y["chest"])
    # T-shirt above the hip joints, shorts below: one colour for both read as a dress
    ring_c = np.where((ty > y["hip_joint"])[:, None], SHIRT, SHORTS)
    ring_c = np.where((ty <= top_cloth_end)[:, None], ring_c, np.asarray(skin, dtype=np.uint8)).astype(np.uint8)
    b.add(V, F, np.concatenate([np.repeat(ring_c, SEG, axis=0), ring_c[:1], ring_c[-1:]]))

    # ---- neck: tucked behind the chin, top hidden inside the head ----
    nz = -0.012 * H - 0.12 * (0.43 * head_h)
    nc = np.stack([np.zeros(8), np.linspace(y["shoulder"], chin_y + 0.45 * head_h, 8), np.linspace(-0.01, nz, 8)], axis=1)
    V, F = loft(nc, np.full(8, neck_r), np.full(8, neck_r * 0.92), np.array([1.0, 0, 0]))
    b.add(V, F, skin)

    # ---- legs ----
    hip_dx = max(m["hip_joint_spacing"] / 2, m["thigh_width"] / 2 + 0.005)
    thigh_r = m["thigh_width"] / 2
    foot_len = 0.152 * H
    ankle_y = max(y["ankle"], 0.045 * H)
    for sgn in (-1, 1):
        top = np.array([sgn * hip_dx, y["hip_joint"], 0.0])
        knee = np.array([sgn * hip_dx * 0.85, y["knee"], 0.01])
        ankle = np.array([sgn * hip_dx * 0.75, ankle_y, -0.01])
        n_l = 30
        s = np.linspace(0, 1, n_l)
        k = (top[1] - knee[1]) / (top[1] - ankle[1])
        path = np.array([np.interp(s, [0, k, 1], [top[i], knee[i], ankle[i]]) for i in range(3)]).T
        prof = [(0, 1.0, 1.0), (0.12, 1.0, 1.0), (k * 0.9, 0.66, 0.70), (k, 0.6, 0.62),
                (k + 0.3 * (1 - k), 0.68, 0.74), (0.93, 0.40, 0.42), (1, 0.38, 0.40)]
        _, pa, pb = _profile(prof, n_l)
        V, F = loft(path, thigh_r * pa, thigh_r * pb, np.array([1.0, 0, 0]))
        shorts = path[:, 1] >= y["crotch"] - 0.32 * (y["crotch"] - y["knee"])
        b.add(V, F, _ring_colours(n_l, shorts, skin, SHORTS))

        # foot: loft from heel to toes
        n_f = 12
        fz = np.linspace(-0.22 * foot_len, 0.78 * foot_len, n_f) + ankle[2]
        fy = np.interp(fz, [fz[0], ankle[2], fz[-1]], [0.035 * H * 0.55, 0.045 * H * 0.6, 0.012])
        fx = np.full(n_f, ankle[0] * 1.05)
        fa = 0.5 * 0.38 * foot_len * _smooth(np.interp(np.linspace(0, 1, n_f), [0, 0.3, 0.75, 1], [0.6, 0.85, 1.0, 0.5]))
        fb = _smooth(np.interp(np.linspace(0, 1, n_f), [0, 0.3, 0.7, 1], [0.03, 0.04, 0.022, 0.012])) * (H / 1.7)
        V, F = loft(np.stack([fx, fy, fz], axis=1), fa, fb, np.array([1.0, 0, 0]))
        b.add(V, F, SOCK)

    # ---- arms (relaxed A-pose, ~12 deg from vertical) ----
    ua, fa_len = m["upper_arm_length"], m["forearm_length"]
    cw = m["chest_width"]
    ang = np.radians(12)
    for sgn in (-1, 1):
        sh = np.array([sgn * (m["shoulder_width"] / 2 - 0.14 * cw), y["shoulder"] + 0.012 * H, -0.005])
        d = np.array([sgn * np.sin(ang), -np.cos(ang), 0.0])
        el = sh + d * ua
        wr = el + (d + np.array([0, 0, 0.06])) / np.linalg.norm(d + np.array([0, 0, 0.06])) * fa_len
        n_a = 26
        s = np.linspace(0, 1, n_a)
        k = ua / (ua + fa_len)
        path = np.array([np.interp(s, [0, k, 1], [sh[i], el[i], wr[i]]) for i in range(3)]).T
        prof = [(0, 0.12, 0.12), (0.05, 0.21, 0.20), (0.18, 0.20, 0.19), (0.4, 0.17, 0.17), (k, 0.13, 0.13),
                (k + 0.25 * (1 - k), 0.15, 0.14), (1, 0.09, 0.07)]
        _, pa, pb = _profile(prof, n_a)
        V, F = loft(path, cw * pa, cw * pb, np.array([0, 0, 1.0]))
        b.add(V, F, skin)
        # hand
        hl = 0.108 * H
        n_h = 10
        hs = np.linspace(0, 1, n_h)
        hp = wr[None, :] + np.outer(hs * hl, d)
        _, ha, hb = _profile([(0, 0.09, 0.07), (0.45, 0.13, 0.07), (0.8, 0.11, 0.05), (1, 0.05, 0.03)], n_h)
        V, F = loft(hp, cw * ha * 0.85, cw * hb * 0.8, np.array([0, 0, 1.0]))
        b.add(V, F, skin)

    # ---- head ----
    hw, hd = 0.33 * head_h, 0.43 * head_h  # half width, half depth
    hc = np.array([0.0, chin_y + 0.5 * head_h + 0.03 * head_h, -0.012 * H])
    sphere = trimesh.creation.uv_sphere(radius=1.0, count=[32, 48])
    HV = sphere.vertices * np.array([hw, head_h * 0.52, hd]) + hc
    head_cols = np.repeat(skin[None, :], len(HV), axis=0)

    scene = trimesh.Scene()
    if look is not None:
        face_mesh, HV, head_cols = _face(look, HV, head_cols, hc, hw, hd, head_h, chin_y)
        scene.add_geometry(face_mesh, geom_name="face")
    b.add(HV, sphere.faces, head_cols)

    body = b.mesh()
    scene.add_geometry(body, geom_name="body")
    return scene


def _face(look: Appearance, HV, head_cols, hc, hw, hd, head_h, chin_y):
    pts = look.face_xyz.astype(np.float64).copy()
    width = np.linalg.norm(pts[RIGHT_CHEEK_EDGE, :2] - pts[LEFT_CHEEK_EDGE, :2])
    s = (2 * hw * 0.93) / width
    pts *= s
    # horizontal: centre between cheek edges; vertical: chin near the bottom of the head
    pts[:, 0] -= (pts[RIGHT_CHEEK_EDGE, 0] + pts[LEFT_CHEEK_EDGE, 0]) / 2
    pts[:, 1] += (chin_y + 0.02 * head_h) - pts[CHIN, 1]
    # depth: sit the face oval on the head ellipsoid surface
    ry = head_h * 0.52

    def surf_z(x, yv):
        q = 1 - (x / hw) ** 2 - ((yv - hc[1]) / ry) ** 2
        return hc[2] + hd * np.sqrt(np.clip(q, 0, 1))

    oval = pts[FACE_OVAL]
    pts[:, 2] += np.mean(surf_z(oval[:, 0], oval[:, 1]) - oval[:, 2]) - 0.002

    # push the head's front surface behind the face so it never pokes through
    poly = np.round(oval[:, :2] * 1e4).astype(np.int32)
    inside = np.array([cv2.pointPolygonTest(poly, (float(x * 1e4), float(yv * 1e4)), False) >= 0 for x, yv in HV[:, :2]])
    front = (HV[:, 2] > hc[2]) & inside
    if front.any():
        d2 = ((HV[front, None, :2] - pts[None, :, :2]) ** 2).sum(-1)
        nearest_z = pts[d2.argmin(axis=1), 2]
        HV[front, 2] = np.minimum(HV[front, 2], nearest_z - 0.006)

    # hair on top/back of the head
    if look.hair_rgb is not None:
        hair = (HV[:, 1] > pts[FOREHEAD_TOP, 1] - 0.01) | ((HV[:, 2] < hc[2] + 0.2 * hd) & (HV[:, 1] > hc[1] - 0.15 * head_h))
        head_cols[hair] = look.hair_rgb

    tex = Image.fromarray(look.texture)
    material = trimesh.visual.material.PBRMaterial(baseColorTexture=tex, roughnessFactor=0.7, metallicFactor=0.0)
    visual = trimesh.visual.TextureVisuals(uv=look.uv, material=material)
    face = trimesh.Trimesh(pts, _tessellation(), visual=visual, process=False)
    if face.face_normals[:, 2].mean() < 0:
        face.invert()
    return face, HV, head_cols


def export_glb(scene: trimesh.Scene) -> bytes:
    buf = io.BytesIO()
    scene.export(buf, file_type="glb")
    return buf.getvalue()
