"""Avatars made on avaturn.me: the user exports their avatar as a GLB there and uploads it here.

FitVerse never talks to Avaturn. The file is checked (this module reads just enough of the glTF to
reject files that aren't a person and to measure the avatar's height) and kept in the user's avatar
folder. The avatar FitVerse shows is that model, prepared by Blender (build_avatar: arms lowered to
FitVerse's pose, materials made viewer-friendly). Try-ons swap its clothes piece by piece (see
ml/blender/avaturn_avatar.py); the body measurements saved here shape the hidden body that carries
the new garments.
"""

from __future__ import annotations

import json
import logging
import struct
from datetime import UTC, datetime

import numpy as np
from sqlmodel import Session, select

log = logging.getLogger(__name__)

MAX_BYTES = 80 * 1024 * 1024
GLB_MAGIC = b"glTF"


class AvaturnError(ValueError):
    """The file can't be used; the message is shown to the user."""


def _trs(node: dict) -> np.ndarray:
    """A glTF node's local transform as a 4x4 matrix."""
    if "matrix" in node:
        return np.array(node["matrix"], dtype=float).reshape(4, 4).T  # glTF stores column-major
    t = np.array(node.get("translation", [0, 0, 0]), dtype=float)
    x, y, z, w = node.get("rotation", [0, 0, 0, 1])
    s = np.array(node.get("scale", [1, 1, 1]), dtype=float)
    r = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    m = np.eye(4)
    m[:3, :3] = r * s
    m[:3, 3] = t
    return m


def read_gltf(data: bytes) -> dict:
    """The JSON part of a binary glTF (GLB) file."""
    if len(data) < 20 or data[:4] != GLB_MAGIC:
        raise AvaturnError("That isn't a GLB file. In Avaturn, export your avatar as GLB.")
    version, length = struct.unpack_from("<II", data, 4)
    if version != 2 or length > len(data):
        raise AvaturnError("That GLB file is damaged or uses an old format.")
    chunk_len, chunk_type = struct.unpack_from("<II", data, 12)
    if chunk_type != 0x4E4F534A:  # "JSON"
        raise AvaturnError("That GLB file is damaged.")
    try:
        return json.loads(data[20:20 + chunk_len].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise AvaturnError("That GLB file is damaged.") from None


def inspect(data: bytes) -> dict:
    """Check an uploaded avatar GLB and describe it: height (m, from the meshes' bounds with their
    node transforms), mesh names, whether it has a skeleton. Raises AvaturnError."""
    if len(data) > MAX_BYTES:
        raise AvaturnError(f"The file is larger than {MAX_BYTES // (1024 * 1024)} MB.")
    g = read_gltf(data)
    nodes, meshes, accessors = g.get("nodes", []), g.get("meshes", []), g.get("accessors", [])
    if not meshes:
        raise AvaturnError("That file has no 3D model in it.")

    # World-space bounds: walk the scene graph, transforming each mesh's POSITION bounds.
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    body_lo, body_hi = np.full(3, np.inf), np.full(3, -np.inf)  # the skin mesh only (no hair, shoes)
    scene = g.get("scenes", [{}])[g.get("scene", 0)] if g.get("scenes") else {"nodes": list(range(len(nodes)))}
    stack = [(i, np.eye(4)) for i in scene.get("nodes", [])]
    seen = 0
    while stack and seen < 10000:
        i, parent = stack.pop()
        seen += 1
        node = nodes[i]
        world = parent @ _trs(node)
        if "mesh" in node:
            for prim in meshes[node["mesh"]].get("primitives", []):
                acc = accessors[prim.get("attributes", {}).get("POSITION", -1)] if "POSITION" in prim.get("attributes", {}) else None
                if not acc or "min" not in acc or "max" not in acc:
                    continue
                a, b = np.array(acc["min"], float), np.array(acc["max"], float)
                corners = np.array([[x, y, z, 1] for x in (a[0], b[0]) for y in (a[1], b[1]) for z in (a[2], b[2])])
                pts = (world @ corners.T).T[:, :3]
                lo, hi = np.minimum(lo, pts.min(0)), np.maximum(hi, pts.max(0))
                if "body" in meshes[node["mesh"]].get("name", "").lower():
                    body_lo, body_hi = np.minimum(body_lo, pts.min(0)), np.maximum(body_hi, pts.max(0))
        stack.extend((c, world) for c in node.get("children", []))
    if not np.isfinite(lo).all():
        raise AvaturnError("That file's 3D model has no readable shape.")
    size = hi - lo
    # glTF is Y-up. The person's height: the skin mesh, crown to soles (Avaturn's hair and shoes add
    # a few centimetres); the whole model's if there is no separate skin mesh.
    height = float(body_hi[1] - body_lo[1]) if np.isfinite(body_lo).all() else float(size[1])
    if not 1.0 <= height <= 2.4:
        raise AvaturnError(f"That model is {height:.2f} m tall; an avatar should be a person (1–2.4 m).")
    return {
        "height_m": round(height, 3),
        "width_m": round(float(size[0]), 3),
        "meshes": [m.get("name", "") for m in meshes],
        "materials": [m.get("name", "") for m in g.get("materials", [])],
        "skinned": bool(g.get("skins")),
        "bones": len(g["skins"][0].get("joints", [])) if g.get("skins") else 0,
        "generator": (g.get("asset") or {}).get("generator", ""),
        "size_mb": round(len(data) / 1024 / 1024, 1),
    }


BODY_FILE = "avaturn_body.glb"  # the same avatar exported without clothes, if the user gave it


def dressed(info: dict) -> bool:
    """Whether an inspected Avaturn file wears clothes (its outfit is the mesh "avaturn_look")."""
    return any(m.lower().startswith("avaturn_look") for m in info.get("meshes", []))


def pair(a: bytes, a_info: dict, b: bytes) -> tuple[bytes, dict, bytes]:
    """Two files from Avaturn: the avatar and the same avatar without clothes, in either order.
    Returns (avatar, its info, body). Raises AvaturnError."""
    b_info = inspect(b)
    if dressed(b_info) and not dressed(a_info):
        a, a_info, b, b_info = b, b_info, a, a_info
    if dressed(b_info):
        raise AvaturnError("Both files are dressed avatars. The second should be your avatar exported without clothes.")
    if not (a_info.get("skinned") and b_info.get("skinned")):
        raise AvaturnError("Those files have no skeleton: export them from Avaturn as they are.")
    if abs(a_info["height_m"] - b_info["height_m"]) > 0.05:
        raise AvaturnError("Those two files aren't the same avatar (their heights differ).")
    return a, a_info, b


def _earlier_girths(session: Session, av) -> dict:
    """Chest, waist and hip girths (cm) of the user's most recent avatar built from their photos, if
    any: Avaturn's file has no body to measure under its clothes."""
    from ..models import Avatar

    rows = session.exec(select(Avatar).where(Avatar.user_id == av.user_id, Avatar.pipeline == "makehuman")
                        .order_by(Avatar.created_at.desc())).all()  # type: ignore[attr-defined]
    for a in rows:
        g = ((a.shape_params or {}).get("makehuman") or {}).get("girths_cm") or {}
        if all(g.get(k) for k in ("chest", "waist", "hip")):
            return {k: float(g[k]) for k in ("chest", "waist", "hip")}
    return {}


def build_avatar(avatar_id: int) -> None:
    """Background job after an import: prepare the avatar FitVerse shows from the Avaturn file
    (avaturn.glb in the avatar's folder) and, when it is ready, make it the user's avatar (the
    upload itself was their choice; they can edit or delete it from the Avatar page)."""
    from ..config import get_settings
    from ..db import get_engine
    from ..models import Avatar
    from . import makehuman
    from .build import avatar_dir

    with Session(get_engine()) as session:
        av = session.get(Avatar, avatar_id)
        if av is None:
            return
        folder = avatar_dir(av.user_id, av.id)  # type: ignore[arg-type]
        src, out = folder / "avaturn.glb", folder / "avatar.glb"
        body = folder / BODY_FILE
        data = get_settings().data_path
        try:
            if not makehuman.available():
                raise AvaturnError("Avatars from Avaturn need Blender with MakeHuman on this server (see ml/README.md).")
            girths = _earlier_girths(session, av)
            fit = makehuman.build(out, gender=av.body_type or "male", height_cm=float(av.height_cm or 175),
                                  girths_cm=girths, skin_hex=None, hair_hex=None, avaturn_glb=src,
                                  avaturn_body_glb=body if body.exists() else None)
            head = fit.get("head") or {}
            p = dict(av.shape_params or {})
            p["makehuman"] = {k: fit[k] for k in ("weight_macro", "height_macro", "targets", "girths_cm", "outfit") if k in fit}
            p["avaturn_glb"] = str(src.relative_to(data))
            if body.exists():
                p["avaturn_body_glb"] = str(body.relative_to(data))
            p.pop("head_glb", None)
            p["outfit_colours"] = fit.get("outfit_colours") or {}
            p["girths_from"] = "earlier FitVerse avatar" if girths else "average body"
            if head.get("skin_hex"):
                p["skin_tone"] = av.skin_tone = head["skin_hex"]
            av.shape_params = p
            av.glb_path = str(out.relative_to(data))
            for other in session.exec(select(Avatar).where(Avatar.user_id == av.user_id, Avatar.is_active == True,  # noqa: E712
                                                           Avatar.id != av.id)).all():
                other.is_active = False
                session.add(other)
            av.status, av.error = "approved", None
            av.is_active, av.approved_at = True, datetime.now(UTC)
        except AvaturnError as e:
            av.status, av.error = "failed", str(e)
        except makehuman.MakeHumanError as e:
            log.error("avatar %s: building from Avaturn failed: %s", avatar_id, e)
            av.status, av.error = "failed", ("Couldn't build your avatar from that Avaturn file. Export it again "
                                             "from Avaturn as GLB and try once more.")
        except Exception:  # noqa: BLE001
            log.exception("avatar %s: building from Avaturn failed", avatar_id)
            av.status, av.error = "failed", "Something went wrong while building your avatar. Please try again."
        av.version += 1
        session.add(av)
        session.commit()
