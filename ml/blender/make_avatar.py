"""Build a realistic avatar GLB from body measurements with MakeHuman (MPFB2) inside headless Blender.

Run by the backend (backend/app/avatar/makehuman.py), not imported by it:

    blender -b --python ml/blender/make_avatar.py -- params.json

params.json:
    {"out": "avatar.glb", "gender": "male" | "female", "height_cm": 175,
     "girths_cm": {"chest": 98, "waist": 84, "hip": 96},      # any subset
     "skin_hex": "#c69a7e", "hair_hex": "#3b2a20" | null, "eye_colour": "brown",
     "thumb": "avatar.png",                                     # optional: a full-body picture too
     "garments": [{"slot": "top", "asset": ..., "colour_hex": ..., "drape": true}],  # try-on outfit
     "avaturn_glb": "model.glb"}  # the user's Avaturn export: built by avaturn_avatar.py instead

Prints one JSON line starting with "RESULT " at the end.

MakeHuman assets are CC0 and MPFB is GPL-3.0; this script only drives them, and the exported GLB is
plain geometry and textures. Needs the MPFB extension and the MakeHuman system assets installed in
the Blender user profile that BLENDER_USER_RESOURCES points to (see ml/README.md).
"""

import gzip
import importlib
import json
import math
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix, Vector

T0 = time.time()


def mpfb(name):
    return importlib.import_module("bl_ext.user_default.mpfb.services." + name)


HumanService = mpfb("humanservice").HumanService
TargetService = mpfb("targetservice").TargetService
ExportService = mpfb("exportservice").ExportService
AssetService = mpfb("assetservice").AssetService

GIRTH_TARGETS = {"chest": "measure-bust-circ", "waist": "measure-waist-circ", "hip": "measure-hips-circ"}
OUTFIT = {
    # T-shirt + jeans (cut into shorts below), and trainers. Everything here is a MakeHuman CC0 asset.
    "male": {"suit": "male_casualsuit06", "shoes": "shoes06", "hair": "short04", "eyebrows": "eyebrow001"},
    "female": {"suit": "female_casualsuit01", "shoes": "shoes06", "hair": "ponytail01", "eyebrows": "eyebrow010"},
}
SKINS = ["young_caucasian", "young_asian", "young_african"]


# ---------------------------------------------------------------- small helpers


def log(*a):
    print("[make_avatar %.1fs]" % (time.time() - T0), *a, flush=True)


def hex_rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i : i + 2], 16) for i in (0, 2, 4)], dtype=np.float64) / 255.0


def asset(subdir, name, ext=".mhclo"):
    path = AssetService.find_asset_absolute_path(f"{name}/{name}{ext}", asset_subdir=subdir)
    if not path:
        raise RuntimeError(f"MakeHuman asset not found: {subdir}/{name}")
    return path


def read_target(name):
    path = TargetService.target_full_path(name)
    if not path:
        raise RuntimeError("target not found: " + name)
    idx, d = [], []
    with gzip.open(path, "rt") if path.endswith(".gz") else open(path) as f:
        for line in f:
            p = line.split()
            if len(p) == 4 and not line.startswith("#"):
                idx.append(int(p[0]))
                d.append([float(v) for v in p[1:]])
    return np.array(idx), np.linalg.norm(np.array(d), axis=1)


def hull_perimeter(pts):
    """Perimeter of the 2D convex hull: what a tape measure pulled round the body reads."""
    pts = sorted(set(map(tuple, np.round(pts, 6))))
    if len(pts) < 3:
        return 0.0

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = np.array(lower[:-1] + upper[:-1])
    return float(np.linalg.norm(hull - np.roll(hull, 1, axis=0), axis=1).sum())


def group_indices(obj, name):
    gi = obj.vertex_groups[name].index
    return np.array([v.index for v in obj.data.vertices if any(g.group == gi and g.weight > 0.5 for g in v.groups)])


class Shape:
    """Fast numpy view of a basemesh's shape-key mix (avoids evaluating modifiers)."""

    def __init__(self, obj):
        self.obj = obj
        kb = obj.data.shape_keys.key_blocks
        n = len(obj.data.vertices)
        a = np.empty(n * 3)
        kb[0].data.foreach_get("co", a)
        self.basis = a.reshape(-1, 3).copy()
        self.delta = {}
        for k in kb[1:]:
            k.data.foreach_get("co", a)
            self.delta[k.name] = a.reshape(-1, 3) - self.basis

    def add(self, key):
        n = len(self.basis)
        a = np.empty(n * 3)
        key.data.foreach_get("co", a)
        self.delta[key.name] = a.reshape(-1, 3) - self.basis

    def coords(self):
        co = self.basis.copy()
        for k in self.obj.data.shape_keys.key_blocks[1:]:
            if k.value and not k.mute and k.name in self.delta:
                co += k.value * self.delta[k.name]
        return co


class Ruler:
    """Tape-measures the basemesh at the loops MakeHuman's own measurement targets move."""

    def __init__(self, body_idx):
        self.body = body_idx
        self.loops = {}
        for key, target in GIRTH_TARGETS.items():
            idx, mag = read_target(target + "-incr")
            self.loops[key] = idx[mag >= 0.5 * mag.max()]

    def height(self, co):
        z = co[self.body, 2]
        return float(z.max() - z.min())

    def girths(self, co, scale):
        return {k: hull_perimeter(co[i][:, :2]) * scale * 100 for k, i in self.loops.items()}


def clear_scene():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    for coll in (bpy.data.meshes, bpy.data.materials, bpy.data.images):
        for d in list(coll):
            if d.users == 0:
                coll.remove(d)


def new_human(gender, weight, height_macro, muscle=0.5):
    clear_scene()
    macro = TargetService.get_default_macro_info_dict()
    macro.update(gender=1.0 if gender == "male" else 0.0, age=0.5, muscle=muscle, weight=weight, height=height_macro)
    return HumanService.create_human(macro_detail_dict=macro)


# ---------------------------------------------------------------- body shape


def reuse_fit(p, fit):
    """Rebuild a body from a fit solved earlier (try-on): no search, a few seconds instead of ~10."""
    gender, H = p["gender"], p["height_cm"] / 100.0
    obj = new_human(gender, float(fit["weight_macro"]), float(fit["height_macro"]), float(p.get("muscle_macro", 0.5)))
    ruler, shape = Ruler(group_indices(obj, "body")), Shape(obj)
    targets = {k: float(v) for k, v in (fit.get("targets") or {}).items() if k in GIRTH_TARGETS}
    for k, v in targets.items():
        for d in ("incr", "decr"):
            sk = TargetService.load_target(obj, TargetService.target_full_path(f"{GIRTH_TARGETS[k]}-{d}"),
                                           weight=0.0, name=f"fit-{k}-{d}")
            shape.add(sk)
            sk.value = max(v, 0.0) if d == "incr" else max(-v, 0.0)
    co = shape.coords()
    scale = H / ruler.height(co)
    got = ruler.girths(co, scale)
    log("reused fit", fit, "girths", got)
    return obj, scale, {"weight_macro": fit["weight_macro"], "height_macro": fit["height_macro"], "targets": targets,
                        "girths_cm": got, "reused_fit": True}


def fit_body(p):
    if p.get("fit"):
        return reuse_fit(p, p["fit"])
    gender, H = p["gender"], p["height_cm"] / 100.0
    want = {k: float(v) for k, v in (p.get("girths_cm") or {}).items() if k in GIRTH_TARGETS and v}

    obj = new_human(gender, 0.5, 0.5)
    ruler = Ruler(group_indices(obj, "body"))

    # Height macro: MakeHuman's height slider changes proportions (legs, head size) the way real
    # height does, so pick it first, then scale the last few percent.
    hs = {}
    for hm in (0.0, 1.0):
        hs[hm] = ruler.height(Shape(new_human(gender, 0.5, hm)).coords())
    height_macro = float(np.clip((H - hs[0.0]) / (hs[1.0] - hs[0.0]), 0.0, 1.0))

    # Weight macro: coarse search for the overall build that best matches the girths.
    best = (1e9, 0.5)
    if want:
        for w in np.linspace(0.0, 1.0, 9):
            co = Shape(new_human(gender, float(w), height_macro)).coords()
            g = ruler.girths(co, H / ruler.height(co))
            err = sum(((g[k] - want[k]) / want[k]) ** 2 for k in want)
            best = min(best, (err, float(w)))
            log("weight", round(float(w), 3), {k: round(v, 1) for k, v in g.items()})
    weight = float(p.get("weight_macro", best[1]))
    obj = new_human(gender, weight, height_macro, float(p.get("muscle_macro", 0.5)))
    shape = Shape(obj)

    # Fine fit: MakeHuman's bust/waist/hip girth targets, a few rounds of 1D Newton steps.
    keys = {}
    for k in want:
        for d in ("incr", "decr"):
            path = TargetService.target_full_path(f"{GIRTH_TARGETS[k]}-{d}")
            sk = TargetService.load_target(obj, path, weight=0.0, name=f"fit-{k}-{d}")
            shape.add(sk)
            keys[(k, d)] = sk
    val = {k: 0.0 for k in want}

    def apply(k, v):
        keys[(k, "incr")].value = max(v, 0.0)
        keys[(k, "decr")].value = max(-v, 0.0)

    def measure():
        co = shape.coords()
        return ruler.girths(co, H / ruler.height(co))

    for _ in range(4):
        for k in want:
            g0 = measure()[k]
            step = 0.25 if val[k] <= 0.75 else -0.25
            apply(k, val[k] + step)
            slope = (measure()[k] - g0) / step
            if abs(slope) < 1e-3:
                apply(k, val[k])
                continue
            val[k] = float(np.clip(val[k] + (want[k] - g0) / slope, -1.0, 1.0))
            apply(k, val[k])

    co = shape.coords()
    scale = H / ruler.height(co)
    got = ruler.girths(co, scale)
    log("fit", dict(weight=weight, height_macro=height_macro, targets=val, scale=scale), "girths", got, "want", want)
    return obj, scale, {"weight_macro": weight, "height_macro": height_macro, "targets": val, "girths_cm": got}


# ---------------------------------------------------------------- materials


def load_pixels(path, size=None):
    img = bpy.data.images.load(path, check_existing=False)
    if size and img.size[0] > size:
        img.scale(size, size)
    w, h = img.size
    px = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    return px.reshape(h, w, 4)


def make_image(name, px):
    h, w = px.shape[:2]
    img = bpy.data.images.new(name, w, h, alpha=True)
    img.pixels.foreach_set(np.ascontiguousarray(px, dtype=np.float32).ravel())
    img.pack()
    return img


def mhmat_textures(mhmat):
    out, folder = {}, os.path.dirname(mhmat)
    with open(mhmat, encoding="utf-8") as f:
        for line in f:
            p = line.split(None, 1)
            if len(p) == 2 and p[0] in ("diffuseTexture", "normalmapTexture", "aomapTexture"):
                path = os.path.normpath(os.path.join(folder, p[1].strip()))
                if os.path.exists(path):
                    out[p[0]] = path
    return out


def set_material(obj, name, base, normal=None, alpha=False, rough=0.6, colour=None, double_sided=False):
    """One plain Principled BSDF the glTF exporter maps 1:1 to a PBR material."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Roughness"].default_value = rough
    if base is not None:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = base
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        if alpha:
            nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
    elif colour is not None:
        bsdf.inputs["Base Color"].default_value = (*colour, 1.0)
    if normal is not None:
        nt_tex = nt.nodes.new("ShaderNodeTexImage")
        nt_tex.image = normal
        normal.colorspace_settings.name = "Non-Color"
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nt.links.new(nt_tex.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
    if alpha:
        mat.surface_render_method = "DITHERED"  # exported as alphaMode BLEND; the viewer switches hair to alpha-to-coverage
    mat.use_backface_culling = not double_sided
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    return mat


def recolour_to(px, target_rgb, mask=None, keep_detail=1.0, saturation=1.0):
    """Shift a texture so its (masked) mean colour becomes target_rgb, keeping its shading detail."""
    rgb = px[..., :3]
    sel = rgb[mask] if mask is not None else rgb.reshape(-1, 3)
    mean = sel.mean(axis=0) + 1e-4
    t = np.asarray(target_rgb, dtype=np.float64)
    t = t.mean() + saturation * (t - t.mean())  # photo colours run a little hot; soften them
    target = np.clip(t, 0, 1)  # 8-bit images: .pixels holds the sRGB-encoded values, like the hex colour
    out = rgb * (target / mean) ** keep_detail
    px[..., :3] = np.clip(out, 0, 1)
    return px


def skin_texture(gender, skin_hex, saturation=0.8):
    target = hex_rgb(skin_hex)
    best = None
    for s in SKINS:
        mh = asset("skins", f"{s}_{gender}", ".mhmat")
        tex = mhmat_textures(mh)["diffuseTexture"]
        px = load_pixels(tex, 1024)
        mask = px[..., :3].sum(-1) > 0.05  # ignore the unused black atlas area
        d = np.linalg.norm(np.log(px[..., :3][mask].mean(0) + 1e-3) - np.log(target + 1e-3))
        if best is None or d < best[0]:
            best = (d, tex)
    px = load_pixels(best[1], 2048)
    mask = px[..., :3].sum(-1) > 0.05
    return make_image("skin", recolour_to(px, hex_rgb(skin_hex), mask, saturation=saturation)), os.path.basename(best[1])


def hair_texture(path, hair_hex, size=1024):
    """Hair/brow/lash texture in the photo's hair colour: keep the strands' light and shade, swap the hue.
    Transparent texels get the plain colour too, so soft edges don't fringe white."""
    px = load_pixels(path, size)
    if not hair_hex:
        return px
    target = hex_rgb(hair_hex)
    lum = px[..., :3] @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    solid = px[..., 3] > 0.5
    mean = float(lum[solid].mean()) if solid.any() else float(lum.mean())
    # Only opaque texels carry real strand shading; soft edges often hold white or black filler.
    detail = np.where(solid, lum / max(mean, 1e-3), 1.0)
    detail = np.clip(detail, 0.4, 1.4)
    px[..., :3] = np.clip(target[None, None, :] * detail[..., None], 0, 1)
    return px


def smooth_within(values, mask, sigma):
    """Blur values over the masked texels only (the empty atlas area doesn't bleed in). Three box
    blurs (summed-area tables, numpy only: Blender has no OpenCV) approximate a Gaussian."""
    r = max(1, int(round(sigma)))

    def box(a):
        for axis in (0, 1):
            c = np.cumsum(np.pad(a, [(r + 1, r) if ax == axis else (0, 0) for ax in (0, 1)], mode="edge"),
                          axis=axis, dtype=np.float64)
            hi = np.take(c, np.arange(2 * r + 1, c.shape[axis]), axis=axis)
            lo = np.take(c, np.arange(0, c.shape[axis] - 2 * r - 1), axis=axis)
            a = ((hi - lo) / (2 * r + 1)).astype(np.float32)
        return a

    m = mask.astype(np.float32)
    num, den = values * m, m
    for _ in range(3):
        num, den = box(num), box(den)
    return np.where(den > 1e-3, num / np.maximum(den, 1e-3), values).astype(np.float32)


def uv_texels(obj, shape):
    """(rows, cols) of the texels the mesh's face corners sample (Blender images start at the bottom)."""
    uvl = obj.data.uv_layers.active if obj.data.uv_layers else None
    if uvl is None or not len(uvl.data):
        return None
    uv = np.empty(len(uvl.data) * 2, dtype=np.float32)
    uvl.data.foreach_get("uv", uv)
    uv = np.mod(uv.reshape(-1, 2), 1.0)
    h, w = shape[:2]
    return (uv[:, 1] * (h - 1)).astype(int), (uv[:, 0] * (w - 1)).astype(int)


EMPTY_BELOW = 0.004
DETAIL_FLOOR = 0.22  # (linear-ish 0..1 lightness: a texture darker than this on average keeps
# its detail as differences, not ratios)


def plain_shade(ao, solid):
    """Light and shade for a plain dye, from the garment's ambient-occlusion map: its folds and seams
    without the print. Flattening a striped shirt's own texture left blotches where the stripes blurred
    unevenly (a dark smudge on a black shirt's shoulder). The AO's near-black bands (where the asset's
    cuffs and collar sit under a jacket) would be dark rings on a plain shirt: they take its usual shade."""
    a = ao[..., :3] @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    if not solid.any():
        return a
    med = float(np.median(a[solid]))
    # (the band's soft edge too, or it stays as a thin dark ring)
    band = smooth_within((a < 0.6 * med).astype(np.float32), solid, sigma=ao.shape[0] / 256) > 0.05
    a = np.where(band, med, med + 0.7 * (a - med)).astype(np.float32)
    return smooth_within(a, solid, sigma=max(1.0, ao.shape[0] / 512))


def _grow(m, r):
    out = m.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            out |= np.roll(m, (dy, dx), (0, 1))
    return out


def _shrink(m, r):
    return ~_grow(~m, r)


def _blobs(mask):
    """The connected parts (8 neighbours) of a boolean image, each as its runs [(row, start, end)]."""
    parent = []

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    runs, prev = [], []
    for y in range(mask.shape[0]):
        d = np.diff(np.concatenate(([0], mask[y].astype(np.int8), [0])))
        cur = []
        for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
            k = len(parent)
            parent.append(k)
            for pa, pb, pk in prev:
                if pa <= b and pb >= a:  # (touching, corners too)
                    ra, rb = find(k), find(pk)
                    if ra != rb:
                        parent[ra] = rb
            cur.append((a, b, k))
            runs.append((y, a, b, k))
        prev = cur
    parts = {}
    for y, a, b, k in runs:
        parts.setdefault(find(k), []).append((y, a, b))
    return list(parts.values())


def button_spots(px):
    """The buttons printed on a garment's texture: light round spots wider than the print's lines,
    with darker cloth all round them, away from a piece's edge, and in rows (a lone spot is where two
    stripes meet). Flattening a striped shirt for a plain photo wiped its buttons off with the print.
    Returns a weight 0..1 per texel (soft at the edges)."""
    size = px.shape[0]
    lum = px[..., :3] @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    solid = px[..., :3].max(-1) > EMPTY_BELOW
    light = (lum > 0.35) & solid
    lo, hi = max(3, size // 205), max(6, size // 64)  # (a button 5 to 16 texels across at 1024)
    cands = []
    for p in _blobs(_grow(_shrink(light, 1), 1) & light):  # (the stripes' thin lines go)
        ys = [r[0] for r in p]
        y0, x0, x1 = min(ys), min(r[1] for r in p), max(r[2] for r in p)
        h, w = max(ys) - y0 + 1, x1 - x0
        area = sum(b - a for _, a, b in p)
        if not (lo <= h <= hi and lo <= w <= hi and min(h, w) / max(h, w) > 0.5 and area >= 0.55 * h * w):
            continue
        if y0 < 4 or x0 < 4 or y0 + h + 4 > size or x1 + 4 > px.shape[1]:
            continue
        blob = np.zeros((h + 8, w + 8), bool)
        for y, a, b in p:
            blob[y - y0 + 4, a - x0 + 4:b - x0 + 4] = True
        sl = (slice(y0 - 4, y0 + h + 4), slice(x0 - 4, x0 + w + 4))
        ring = _grow(blob, 3) & ~_grow(blob, 1)
        if not solid[sl][ring].all():  # (a piece's bright edge)
            continue
        if (lum[sl][ring] < lum[sl][blob].mean() - 0.15).mean() < 0.75:  # (a stripe runs on from it)
            continue
        # A button is drawn in its own colour; where two stripes cross, the spot has their tint
        # (compared without brightness: a crossing is lighter than either stripe).
        yy, xx = np.nonzero(blob)
        cy, cx = y0 - 4 + int(yy.mean()), x0 - 4 + int(xx.mean())
        k = max(8, size // 70)
        win = (slice(max(cy - k, 0), cy + k + 1), slice(max(cx - k, 0), cx + k + 1))
        lines = light[win].copy()
        lines[max(y0 - 5, 0) - win[0].start:y0 + h + 5 - win[0].start,
              max(x0 - 5, 0) - win[1].start:x1 + 5 - win[1].start] = False
        if lines.sum() >= 8:
            own = px[sl][..., :3][blob].mean(0)
            theirs = px[win][..., :3][lines].mean(0)
            if float(np.abs((own - own.mean()) - (theirs - theirs.mean())).sum()) < 0.05:
                continue
        cands.append((x0 - 4 + float(xx.mean()), y0 - 4 + float(yy.mean()), min(h, w) / 2))
    out = np.zeros(lum.shape, np.float32)
    rows, cols = np.ogrid[:lum.shape[0], :lum.shape[1]]
    for i, (cx, cy, r) in enumerate(cands):
        if any(j != i and math.hypot(cx - dx, cy - dy) < 0.09 * size for j, (dx, dy, _) in enumerate(cands)):
            # (a round disc, its edge soft: the spot can carry a scrap of the stripe beside it)
            y0, x0 = int(cy - r - 2), int(cx - r - 2)
            sl = (slice(max(y0, 0), int(cy + r + 3)), slice(max(x0, 0), int(cx + r + 3)))
            d = np.hypot(rows[sl[0]] - cy, cols[:, sl[1]] - cx)
            out[sl] = np.maximum(out[sl], np.clip(r + 0.5 - d, 0, 1))
    return out


def with_buttons(dyed, orig, colour_hex):
    """The original texture's buttons (button_spots) on a plain-dyed garment: a shade of the dye,
    a little lighter on dark cloth and darker on light, with the button's own rim and holes."""
    spots = button_spots(orig)
    if not spots.any():
        return dyed, 0
    target = hex_rgb(colour_hex).astype(np.float32)
    dark = float(target @ np.array([0.2126, 0.7152, 0.0722])) < 0.5
    tone = target * 0.7 + (0.3 if dark else 0.0)
    lum = orig[..., :3] @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    on = spots > 0.99
    relief = np.clip(lum / max(float(lum[on].mean()), 1e-3), 0.7, 1.2) if on.any() else np.ones_like(lum)
    button = np.clip(tone[None, None, :] * relief[..., None], 0, 1)
    w = spots[..., None]
    dyed[..., :3] = dyed[..., :3] * (1 - w) + button * w
    return dyed, len(_blobs(on))


def garment_texture_recoloured(px, colour_hex, flatten=False, texels=None, within=None, shade=None):
    """Dye a garment texture: the target colour times the texture's own light and shade (folds,
    stitching, knit), so it keeps its detail but not its original colour.

    flatten: the photographed garment is plain but this texture is printed (stripes, flowers,
    a logo): blur its light and shade first, so the print doesn't show through the dye.
    texels: where the garment's UVs sample the texture. The average shade there becomes the target
    colour; the whole atlas can hold other things (an outfit's jeans) that would skew it.
    within: the texels the garment covers, labelled by its pieces (ints, -1 where none). Only they
    keep their light and shade, and only they are blurred together: other garments sharing the atlas,
    lighter than black joggers, came out near white and were blurred into the joggers' seams, a glow
    and white flecks along them. Each piece is dyed against its own average shade (a layered tee's
    long-sleeve, paler than the tee, came out pink under a burgundy one), and flattened, its own
    print (texels far from the piece's usual shade: a chest graphic, a blob once blurred) goes first.
    shade: with flatten, the light and shade to use instead (plain_shade), same size as px."""
    target = hex_rgb(colour_hex)
    lum = px[..., :3] @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    # not the empty (black/clear) atlas area: only what is black through and through (black cloth is
    # nearly that dark: cut off at 3%, half its texels counted as empty, and dyed light they came out
    # speckled)
    solid = (px[..., 3] > 0.5) & (px[..., :3].max(-1) > EMPTY_BELOW)
    if within is not None and (solid & (within >= 0)).any():
        solid &= within >= 0
        detail = np.ones(lum.shape, np.float32)
        for n in np.unique(within[solid]):
            part = solid & (within == n)
            if part.sum() < 16:
                continue
            ln = lum.copy()
            if flatten:
                med = float(np.median(ln[part]))
                odd = part & (np.abs(ln - med) > 0.3 * med + 0.03)
                ln[odd] = med
                ln = smooth_within(ln, part, sigma=px.shape[0] / 80)
            mean = float(ln[part].mean())
            d = np.clip(1.0 + (ln - mean) / max(mean, DETAIL_FLOOR), 0.35, 1.5)
            detail[part] = d[part]
        px[..., :3] = np.clip(target[None, None, :] * detail[..., None], 0, 1)
        return px
    if flatten and shade is not None and shade.shape[:2] == lum.shape and solid.any():
        lum = plain_shade(shade, solid)
    elif flatten and solid.any():
        lum = smooth_within(lum, solid, sigma=px.shape[0] / 80)
    if texels is not None:
        mean = float(lum[texels].mean())
    else:
        mean = float(lum[solid].mean()) if solid.any() else float(lum.mean())
    # (each texel's shade against the average: on a dark texture (black suit cloth) a speck of
    # difference was double or half the average, and dyed light it came out in pale blotches and dark
    # slashes, like tears; there, its differences count as they would on a mid-grey cloth)
    detail = np.clip(1.0 + (lum - mean) / max(mean, DETAIL_FLOOR), 0.35, 1.5)
    # The empty atlas between the UV islands takes the plain dye: left dark, the viewer's mipmaps
    # blend it into the cloth along every seam.
    detail = np.where(solid, detail, 1.0)
    px[..., :3] = np.clip(target[None, None, :] * detail[..., None], 0, 1)
    return px


def flat_outside_islands(px):
    """A normal map's empty atlas (clear black) is no normal at all: the viewer's mipmaps blend it
    into the cloth along every seam, which then shines as light lines (a shirt's shoulder, armpit and
    collar seams). It becomes flat (pointing straight out)."""
    empty = (px[..., 3] < 0.5) | (px[..., :3].max(-1) < 0.03)
    px[empty] = (0.5, 0.5, 1.0, 1.0)
    return px


def garment_material(obj, name, mhclo, colour_hex=None, flatten=False):
    """The garment's own MakeHuman textures (diffuse, normal map), with cut-out alpha for lace and
    straps, optionally dyed to colour_hex. Returns a short description for the report."""
    mhmat = mhclo.replace(".mhclo", ".mhmat")
    if not os.path.exists(mhmat):  # the .mhclo names its material file
        with open(mhclo, encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("material "):
                    mhmat = os.path.join(os.path.dirname(mhclo), line.split(None, 1)[1].strip())
    t = mhmat_textures(mhmat) if os.path.exists(mhmat) else {}
    colour = None
    if os.path.exists(mhmat):
        with open(mhmat, encoding="utf-8", errors="replace") as f:
            for line in f:
                q = line.split()
                if len(q) == 4 and q[0] == "diffuseColor":
                    colour = tuple(float(x) for x in q[1:])
    if colour_hex and "diffuseTexture" not in t:
        colour = tuple(float(c) for c in hex_rgb(colour_hex))
    base = nrm = None
    cutout = False
    buttons = 0
    if "diffuseTexture" in t:
        px = load_pixels(t["diffuseTexture"], 1024)
        cutout = bool((px[..., 3] < 0.5).mean() > 0.01)
        if colour_hex:
            ao = load_pixels(t["aomapTexture"], px.shape[0]) if flatten and "aomapTexture" in t else None
            orig = px.copy() if flatten else None
            px = garment_texture_recoloured(px, colour_hex, flatten, uv_texels(obj, px.shape), shade=ao)
            if flatten:
                px, buttons = with_buttons(px, orig, colour_hex)
        base = make_image(name, px)
    if "normalmapTexture" in t:
        nrm = make_image(name + "_n", flat_outside_islands(load_pixels(t["normalmapTexture"], 1024)))
    mat = set_material(obj, name, base, nrm, rough=0.85, colour=colour, double_sided=True)
    if cutout:
        # Alpha through "greater than 0.5" exports as glTF alphaMode MASK: crisp lace, no sorting issues.
        nt = mat.node_tree
        bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
        tex = next(n for n in nt.nodes if n.type == "TEX_IMAGE" and n.image == base)
        cmp = nt.nodes.new("ShaderNodeMath")
        cmp.operation = "GREATER_THAN"
        cmp.inputs[1].default_value = 0.5
        nt.links.new(tex.outputs["Alpha"], cmp.inputs[0])
        nt.links.new(cmp.outputs[0], bsdf.inputs["Alpha"])
        mat.surface_render_method = "DITHERED"
    return {"texture": os.path.basename(t.get("diffuseTexture", "")) or None,
            "normal_map": "normalmapTexture" in t, "cutout": cutout, "dyed": colour_hex, "flattened": flatten,
            "buttons_kept": buttons}


def tuck_body(body, garment, gap=0.004, reach=0.025, above=None, below=None):
    """Push skin that pokes through (or sits within `gap` of) a garment to just beneath it.

    Tight clothes hide most skin with MakeHuman's delete groups, but a few vertices still poke out
    at the chest and shoulders. Only vertices that face the garment head-on move; skin just past an
    open hem (arms below a sleeve) sits beside the cloth, not under it, and is left alone.
    Works in metres, after scaling. above: only vertices higher than this (what a top's hem
    covers; the skirt below it is in the open). below: only lower than this (not the neck: skin
    pushed in under a close collar creases and shades dark; the collar is lifted off it instead).
    Returns how many vertices moved."""
    from mathutils.bvhtree import BVHTree

    tree = BVHTree.FromPolygons([v.co.copy() for v in garment.data.vertices],
                                [tuple(q.vertices) for q in garment.data.polygons])
    moved = 0
    for v in body.data.vertices:
        if (above is not None and v.co.z <= above) or (below is not None and v.co.z >= below):
            continue
        hit, nrm, _, dist = tree.find_nearest(v.co, reach)
        if hit is None:
            continue
        d = (v.co - hit).dot(nrm)
        if d > -gap and abs(d) >= 0.7 * max(dist, 1e-6):
            v.co -= nrm * (d + gap)
            moved += 1
    body.data.update()
    return moved


def lift_over(outer, inner, reach=0.05, gap=0.004, band=0.14):
    """Lift `outer` out over `inner` where they meet at the waist: each outer vertex near the top of
    `inner` (within `band` below its waistband) whose outward ray meets `inner` lies under it, and
    moves out past it. Unlike lift_garment this sees folds and flares of any depth (a draped skirt's
    waist under a sweater) and doesn't need the vertex to face the cloth head-on. Only the torso:
    vertices within the waistband's width (the arms hang outside it). Returns how many moved."""
    from mathutils.bvhtree import BVHTree

    ico = np.array([v.co[:] for v in inner.data.vertices])
    if not len(ico):
        return 0
    top = ico[:, 2].max()
    rim = ico[ico[:, 2] > top - 0.03]
    half = float(np.abs(rim[:, 0]).max()) * 1.1
    tree = BVHTree.FromPolygons([v.co.copy() for v in inner.data.vertices],
                                [tuple(q.vertices) for q in inner.data.polygons])
    push = np.zeros((len(outer.data.vertices), 3))
    for v in outer.data.vertices:
        if not (top - band < v.co.z < top + 0.02) or abs(v.co.x) > half:
            continue
        n = Vector((v.normal.x, v.normal.y, 0.0))  # (outwards, level: not up into the cloth above)
        if n.length < 0.3:
            continue
        n.normalize()
        hit, _, _, dist = tree.ray_cast(v.co, n, reach)
        if hit is not None:
            push[v.index] = (hit + n * gap - v.co)[:]
    moved = int((np.linalg.norm(push, axis=1) > 0).sum())
    # Spread each push to the vertices around it, so the cloth bulges over the fold instead of a
    # lone hem vertex being pulled out into a thin strand.
    nbrs = [[] for _ in outer.data.vertices]
    for e in outer.data.edges:
        a, b = e.vertices
        nbrs[a].append(b)
        nbrs[b].append(a)
    for _ in range(4):
        mean = np.array([push[n].mean(0) if n else push[i] for i, n in enumerate(nbrs)])
        bigger = np.linalg.norm(mean, axis=1) > np.linalg.norm(push, axis=1)
        push[bigger] = mean[bigger]
    for v in outer.data.vertices:
        if push[v.index].any():
            v.co += Vector(push[v.index])
    outer.data.update()
    return moved


def hide_covered(inner, outer, reach=0.04):
    """Delete the faces of `inner` that `outer` covers all over: above the outer garment's hem
    (plus a centimetre), within the inner one's waistband width, and with `outer` within `reach`
    along the vertex normal, outwards (under it) or inwards (poking out through it). Nobody sees
    them, and they can't show through in patches however the cloth folds. Returns faces deleted."""
    import bmesh
    from mathutils.bvhtree import BVHTree

    ico = np.array([v.co[:] for v in inner.data.vertices])
    if not len(ico):
        return 0
    top = ico[:, 2].max()
    rim = ico[ico[:, 2] > top - 0.03]
    half = float(np.abs(rim[:, 0]).max()) * 1.05
    above = hem_height(outer) + 0.01
    tree = BVHTree.FromPolygons([v.co.copy() for v in outer.data.vertices],
                                [tuple(q.vertices) for q in outer.data.polygons])
    covered = set()
    for v in inner.data.vertices:
        if v.co.z <= above or abs(v.co.x) > half or v.normal.length < 1e-6:
            continue
        if tree.ray_cast(v.co, v.normal, reach)[0] is not None or tree.ray_cast(v.co, -v.normal, reach)[0] is not None:
            covered.add(v.index)
    bm = bmesh.new()
    bm.from_mesh(inner.data)
    gone = [f for f in bm.faces if all(v.index in covered for v in f.verts)]
    bmesh.ops.delete(bm, geom=gone, context="FACES")
    bm.to_mesh(inner.data)
    bm.free()
    inner.data.update()
    return len(gone)


def neck_height(body):
    """The base of the neck (feet on the floor): skin above it isn't tucked under collars."""
    return 0.82 * max(v.co.z for v in body.data.vertices)


def narrow_straps(garment, body, pull=0.2):
    """Bring a tank top's straps in toward the neck: they sat out at the ends of the shoulders,
    loose. Vertices above the armpits move in, more the higher they are (up to `pull` of their
    distance from the centre line at the top of the shoulders), then sit back on the skin."""
    H = max(v.co.z for v in body.data.vertices)
    z0, z1 = 0.73 * H, 0.82 * H
    for v in garment.data.vertices:
        t = min(1.0, max(0.0, (v.co.z - z0) / (z1 - z0)))
        if t > 0:
            v.co.x *= 1.0 - pull * t
    garment.data.update()
    return lift_garment(garment, body, reach=0.05)


def hem_height(garment):
    """The lowest point of a garment's body (its hem at the centre front and back, not the sleeves:
    those hang lower in the A-pose)."""
    co = np.array([v.co[:] for v in garment.data.vertices])
    mid = co[np.abs(co[:, 0]) < 0.08]
    return float((mid if len(mid) else co)[:, 2].min())


def settle_layers(order, parts, body):
    """The final layering, after any draping: the skin beneath every garment, every garment off the
    skin, then each garment lifted over the garments beneath it (inside to outside: shoes, bottom,
    dress, top), however far they poked out: a tight tee over a shorts' waistband bulges over it,
    as cloth does, instead of the waistband showing through it in patches. Pushing the waistband in
    instead has nowhere to go when the tee lies on the skin. Returns a report of vertices moved."""
    report = {}
    neck = neck_height(body)
    for s in order:
        report["skin_settled_under_" + s] = tuck_body(body, parts[s], below=neck)
    for s in order:
        report[s + "_lifted_last"] = lift_garment(parts[s], body)
    for i, outer in enumerate(order):
        for inner in order[:i]:
            if inner != "shoes":
                report[outer + "_over_" + inner + "_waist"] = lift_over(parts[outer], parts[inner])
            report[outer + "_over_" + inner] = sum(  # (twice: corners line up once the cloth around them moved)
                lift_garment(parts[outer], parts[inner], gap=0.003, reach=0.05, edge_gap=0.004) for _ in range(2))
            # A corner of the inner one can still poke through the middle of a coarse face of the outer
            # one, where no vertex of it is to lift; with the room made above, it goes beneath.
            report[inner + "_under_" + outer + "_last"] = tuck_body(parts[inner], parts[outer], gap=0.002, reach=0.05,
                                                                   above=hem_height(parts[outer]) + 0.01)
            if inner != "shoes" and outer in ("top", "dress"):
                report[inner + "_hidden_under_" + outer] = hide_covered(parts[inner], parts[outer])
    return report


def ease_sleeve_ends(garment, body, ease=0.007, zone=0.05, reach=0.03):
    """A sleeve's end stands off the wrist by `ease`, as a cuff does. Lying 3 mm on it, the coarse
    sleeve and the coarse skin crossed between their vertices and the wrist showed through the cuff
    in pale flecks; lift_garment passed these by, the wrist flaring into the hand at an angle to them.
    Measured from the nearest skin whatever its direction. The sleeve's end: its open edge out at the
    side (a shirt's cuff is turned back, its open edge inside it, 8 cm up from where it ends) and all
    of the sleeve past that, tapering to nothing `zone` up the arm. Returns how many vertices moved."""
    from mathutils.bvhtree import BVHTree
    from mathutils.kdtree import KDTree

    uses = {}
    for poly in garment.data.polygons:
        for key in poly.edge_keys:
            uses[key] = uses.get(key, 0) + 1
    co = [v.co for v in garment.data.vertices]
    if not co:
        return 0
    rim = [i for i in {i for key, n in uses.items() if n == 1 for i in key}]
    reach_x = max(abs(c.x) for c in co)
    if reach_x < 0.2:  # (no sleeves out at the sides)
        return 0
    sides = {}
    for i in rim:  # (the neck, the placket and the hem are nearer the middle)
        if abs(co[i].x) > max(0.6 * reach_x, 0.22):
            sides.setdefault(co[i].x > 0, []).append(i)
    if not sides:
        return 0
    kd = KDTree(sum(len(v) for v in sides.values()))
    for ids in sides.values():
        for i in ids:
            kd.insert(co[i], i)
    kd.balance()
    edge_x = {side: float(np.median([abs(co[i].x) for i in ids])) for side, ids in sides.items()}
    tree = BVHTree.FromPolygons([v.co.copy() for v in body.data.vertices],
                                [tuple(q.vertices) for q in body.data.polygons])
    moved = 0
    for v in garment.data.vertices:
        side = v.co.x > 0
        if side not in edge_x:
            continue
        if abs(v.co.x) >= edge_x[side]:
            want = ease
        else:
            _, _, to_end = kd.find(v.co)
            if to_end > zone:
                continue
            want = ease * (1.0 - to_end / zone) + 0.003 * (to_end / zone)
        hit, nrm, _, dist = tree.find_nearest(v.co, reach)
        if hit is None:
            continue
        off = v.co - hit
        if off.dot(nrm) < 0 or off.length < 1e-6:  # (inside the skin: out along its surface's normal)
            v.co = hit + nrm * want
            moved += 1
        elif off.length < want:
            v.co = hit + off.normalized() * want
            moved += 1
    garment.data.update()
    return moved


def lift_garment(garment, body, gap=0.003, reach=0.02, edge_gap=0.008, edge_zone=0.03):
    """The other way round from tuck_body: lift garment vertices that sit inside (or within `gap`
    of) the skin to just outside it. Near the garment's open edges (collar flaps, a placket, hems)
    the clearance is edge_gap: there the skin beside the edge isn't under the cloth, so it isn't
    tucked, and cloth lying right on it cuts through it in a jagged line. Works in metres, after
    scaling. Returns how many vertices moved."""
    from mathutils.bvhtree import BVHTree
    from mathutils.kdtree import KDTree

    tree = BVHTree.FromPolygons([v.co.copy() for v in body.data.vertices],
                                [tuple(q.vertices) for q in body.data.polygons])
    # Open edges: mesh edges used by only one face.
    uses = {}
    for poly in garment.data.polygons:
        for key in poly.edge_keys:
            uses[key] = uses.get(key, 0) + 1
    rim = {i for key, n in uses.items() if n == 1 for i in key}
    kd = KDTree(max(1, len(rim)))
    for i in rim:
        kd.insert(garment.data.vertices[i].co, i)
    kd.balance()
    moved = 0
    for v in garment.data.vertices:
        want = gap
        if rim:
            _, _, to_rim = kd.find(v.co)
            if to_rim < edge_zone:
                want = edge_gap
        hit, nrm, _, dist = tree.find_nearest(v.co, reach)
        if hit is None:
            continue
        d = (v.co - hit).dot(nrm)
        if d < want and abs(d) >= 0.7 * max(dist, 1e-6):
            v.co += nrm * (want - d)
            moved += 1
    garment.data.update()
    return moved


# ---------------------------------------------------------------- cloth draping

# How each kind of garment hangs: what holds it up (pinned), and the cloth's feel.
# The job says which garments to drape ({"slot": ..., "drape": true}): loose ones that hang (tops,
# dresses, skirts). Trousers gain little and their hems catch on shoes, so they stay as fitted.
DRAPE = {
    # Held at the waistband (skirts).
    "bottom": {"hold": "waist", "mass": 0.3, "stiff": 15, "bend": 0.5},
    # Held at the shoulders and collar; body and sleeves hang from there.
    "top": {"hold": "shoulders", "mass": 0.25, "stiff": 15, "bend": 0.4},
    "dress": {"hold": "shoulders", "mass": 0.3, "stiff": 12, "bend": 0.3},
}


def _hold_group(garment, body, hold):
    """A vertex group of the garment's vertices that stay put: where it rests on the body."""
    from mathutils.bvhtree import BVHTree

    co = np.array([v.co[:] for v in garment.data.vertices])
    zmin, zmax = co[:, 2].min(), co[:, 2].max()
    tree = BVHTree.FromPolygons([v.co.copy() for v in body.data.vertices],
                                [tuple(q.vertices) for q in body.data.polygons])
    bz = np.array([v.co.z for v in body.data.vertices])
    height = bz.max() - bz.min()
    # Open edges (hems, cuffs, collar): held a little, or gravity flares them out like a bell.
    from mathutils.kdtree import KDTree

    uses = {}
    for poly in garment.data.polygons:
        for key in poly.edge_keys:
            uses[key] = uses.get(key, 0) + 1
    rim = {i for key, n in uses.items() if n == 1 for i in key}
    kd = KDTree(max(1, len(rim)))
    for i in rim:
        kd.insert(garment.data.vertices[i].co, i)
    kd.balance()
    weights = np.zeros(len(co))
    for i, p in enumerate(co):
        z = p[2]
        hit = tree.find_nearest(Vector(p), 0.03)
        near = 0.0 if hit[0] is None else float(np.clip(1 - hit[3] / 0.03, 0, 1))
        if hold == "waist":
            # The band at the top, fading out over a few centimetres.
            w = np.clip((z - (zmax - 0.07)) / 0.04, 0, 1)
        else:
            # Shoulders and collar: the top of the garment near the body, above the armpits.
            w = near * np.clip((z - (bz.min() + 0.78 * height)) / (0.04 * height), 0, 1)
        # Cloth lying on the skin elsewhere (sleeves on the arms) is lightly held, so it settles
        # into folds instead of sliding down thin limbs.
        to_rim = kd.find(Vector(p))[2] if rim else 1.0
        edge = 0.6 * float(np.clip(1 - to_rim / 0.03, 0, 1))
        weights[i] = round(max(w, 0.35 * near, edge), 2)
    g = garment.vertex_groups.new(name="drape_hold")
    for w in np.unique(weights[weights > 0]):
        g.add([int(i) for i in np.nonzero(weights == w)[0]], float(w), "REPLACE")
    return g, int((weights > 0.5).sum())


def drape(garment, colliders, slot, frames=18):
    """Let a garment settle under gravity on the body (and the garments under it) with Blender's
    cloth simulation, held where it rests (waistband or shoulders). Gives the folds and fall of real
    cloth instead of a shell painted on the skin. Works in metres, feet on z=0. Returns a report."""
    kind = DRAPE.get(slot)
    if kind is None or not colliders:
        return None
    t0 = time.time()
    scene = bpy.context.scene
    if garment.data.shape_keys:
        bpy.context.view_layer.objects.active = garment
        bpy.ops.object.shape_key_remove(all=True, apply_mix=True)
    for c in colliders:
        if not any(m.type == "COLLISION" for m in c.modifiers):
            c.modifiers.new("drape_collide", "COLLISION")
            c.collision.thickness_outer = 0.004
            c.collision.thickness_inner = 0.01
            c.collision.cloth_friction = 8
            c.collision.damping = 0.8
    # Finer cloth can fold: one level of subdivision before simulating.
    bpy.context.view_layer.objects.active = garment
    sub = garment.modifiers.new("drape_subdiv", "SUBSURF")
    sub.levels = 1
    sub.subdivision_type = "SIMPLE"
    bpy.ops.object.modifier_apply(modifier=sub.name)
    group, held = _hold_group(garment, colliders[0], kind["hold"])
    m = garment.modifiers.new("drape", "CLOTH")
    s = m.settings
    s.quality = 10
    s.mass = kind["mass"]
    s.tension_stiffness = s.compression_stiffness = kind["stiff"]
    s.shear_stiffness = kind["stiff"] / 3
    s.bending_stiffness = kind["bend"]
    s.air_damping = 2.0
    s.vertex_group_mass = group.name  # the pin group
    s.pin_stiffness = 2.0
    cs = m.collision_settings
    cs.use_collision = True
    cs.distance_min = 0.003
    cs.collision_quality = 5
    cs.use_self_collision = False
    m.point_cache.frame_start, m.point_cache.frame_end = 1, frames
    scene.frame_start, scene.frame_end = 1, frames
    for f in range(1, frames + 1):  # the cloth solver needs every frame in order
        scene.frame_set(f)
    bpy.context.view_layer.objects.active = garment
    bpy.ops.object.modifier_apply(modifier=m.name)
    hold = garment.vertex_groups.get("drape_hold")
    if hold is not None:
        garment.vertex_groups.remove(hold)
    for c in colliders:
        for mod in [x for x in c.modifiers if x.name == "drape_collide"]:
            c.modifiers.remove(mod)
    scene.frame_set(1)
    return {"held_verts": held, "frames": frames, "seconds": round(time.time() - t0, 1)}


# ---------------------------------------------------------------- a head from Avaturn


def _texture_colour(obj, verts):
    """Average base-colour texel under some vertices of obj (sRGB 0..1)."""
    mat = obj.active_material
    img = None
    if mat and mat.use_nodes:
        for n in mat.node_tree.nodes:
            if n.type == "TEX_IMAGE" and n.image and "base" in (n.label + n.name + n.image.name).lower():
                img = n.image
                break
        if img is None:
            imgs = [n.image for n in mat.node_tree.nodes if n.type == "TEX_IMAGE" and n.image]
            img = imgs[0] if imgs else None
    if img is None:
        return None
    w, h = img.size
    px = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, img.channels)
    uv = obj.data.uv_layers.active.data
    want = set(verts)
    samples = []
    for loop in obj.data.loops:
        if loop.vertex_index in want:
            u, v = uv[loop.index].uv
            samples.append(px[min(h - 1, int((v % 1) * h)), min(w - 1, int((u % 1) * w)), :3])
    return np.median(np.array(samples), axis=0) if samples else None


# ---------------------------------------------------------------- assembly


def add_part(basemesh, subdir, name, kind):
    path = asset(subdir, name)
    obj = HumanService.add_mhclo_asset(path, basemesh, asset_type=kind, subdiv_levels=0, material_type="MAKESKIN")
    return obj, path


def unhide_uncovered(basemesh, garments, out_reach=0.25, in_reach=0.03):
    """Clothes hide the skin under them (MakeHuman's "Delete.*" groups, applied as masks); some
    groups hide more than the garment covers (a mock neck's group goes above its collar), which
    leaves a hole: the dark inside of the neck shows. Skin a garment doesn't cover (no garment
    along its normal outwards within out_reach, nor just inwards: poking out) leaves the groups.
    Call fitted and posed, before the masks are baked. Returns how many vertices were un-hidden."""
    from mathutils.bvhtree import BVHTree

    masks = [m for m in basemesh.modifiers if m.type == "MASK" and m.vertex_group.startswith("Delete.")]
    if not masks or not garments:
        return 0
    for m in masks:
        m.show_viewport = False
    try:
        dg = bpy.context.evaluated_depsgraph_get()
        ev = basemesh.evaluated_get(dg)
        me = ev.to_mesh()
        rot = ev.matrix_world.to_3x3()
        co = [ev.matrix_world @ v.co for v in me.vertices]
        nr = [(rot @ v.normal).normalized() for v in me.vertices]
        ev.to_mesh_clear()
        trees = []
        for g in garments:
            gev = g.evaluated_get(dg)
            gm = gev.to_mesh()
            trees.append(BVHTree.FromPolygons([gev.matrix_world @ v.co for v in gm.vertices],
                                              [tuple(q.vertices) for q in gm.polygons]))
            gev.to_mesh_clear()
    finally:
        for m in masks:
            m.show_viewport = True
    if len(co) != len(basemesh.data.vertices):
        return 0  # (the topology changed under some modifier: leave the groups as they are)

    def covered(i):
        return any(t.ray_cast(co[i], nr[i], out_reach)[0] is not None or
                   t.ray_cast(co[i], -nr[i], in_reach)[0] is not None for t in trees)

    total = 0
    for m in masks:
        group = basemesh.vertex_groups[m.vertex_group]
        gi = group.index
        idx = [v.index for v in basemesh.data.vertices if any(x.group == gi and x.weight > 0 for x in v.groups)]
        free = [i for i in idx if not covered(i)]
        if free:
            group.remove(free)
            total += len(free)
    return total


def shorts_height(basemesh):
    """Where shorts end: a little above the knee (the default outfit's jeans are cut there too)."""
    co = Shape(basemesh).coords()
    knee_z = float(co[group_indices(basemesh, "joint-l-knee"), 2].mean())
    upleg = float(co[group_indices(basemesh, "joint-l-upper-leg"), 2].mean())
    return knee_z + 0.3 * (upleg - knee_z)


def add_garment(basemesh, spec):
    """Add a garment by catalogue asset: "name" for a whole MakeHuman clothes item, "name:top"
    for just the upper piece of a two-piece outfit (the shirt of a shirt + jeans suit), or
    "name@shorts" for trousers cut into shorts a little above the knee (chino or cargo shorts:
    the packs' only shorts are a woman's short denim pair). The cut itself is made by
    apply_cuts once the garment is fitted and baked; here the legs below it stop being hidden."""
    spec, _, cut = spec.partition("@")
    name, _, piece = spec.partition(":")
    obj, path = add_part(basemesh, "clothes", name, "Clothes")
    if piece:
        obj = keep_piece(basemesh, obj, name, piece)
    if cut == "shorts":
        z = shorts_height(basemesh)
        obj["cut_z"] = z
        zs = Shape(basemesh).coords()[:, 2]
        for group in [g for g in basemesh.vertex_groups if g.name.startswith("Delete.") and name in g.name]:
            group.remove([int(i) for i in np.nonzero(zs < z + 0.03)[0]])
        log("cutting", name, "into shorts at", round(z, 3))
    elif cut:
        raise ValueError(f"unknown garment cut {cut!r}")
    return obj, path


def apply_cuts():
    """Cut the garments add_garment marked (trousers into shorts), once fitted, baked and unparented
    (before scaling: the mark is in the body's own units)."""
    import bmesh

    for o in [o for o in bpy.data.objects if o.type == "MESH" and "cut_z" in o.keys()]:
        bm = bmesh.new()
        bm.from_mesh(o.data)
        local_z = (o.matrix_world.inverted() @ Vector((0, 0, float(o["cut_z"])))).z
        geom = bm.verts[:] + bm.edges[:] + bm.faces[:]
        bmesh.ops.bisect_plane(bm, geom=geom, plane_co=(0, 0, local_z), plane_no=(0, 0, 1), clear_inner=True)
        bm.to_mesh(o.data)
        bm.free()
        o.data.update()
        del o["cut_z"]


def keep_piece(basemesh, obj, name, piece):
    """Keep only the upper (piece="top") loose parts of a clothes object, and let the body show
    again below the kept piece's hem (the outfit's delete mask also hid the legs under its jeans)."""
    if piece != "top":
        raise ValueError(f"unknown garment piece {piece!r}")
    co = Shape(basemesh).coords()
    hip_z = float(co[group_indices(basemesh, "joint-pelvis"), 2].mean())
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.separate(type="LOOSE")
    bpy.ops.object.mode_set(mode="OBJECT")
    keep = []
    for o in list(bpy.context.selected_objects):
        z = np.array([(o.matrix_world @ v.co).z for v in o.data.vertices])
        if np.median(z) > hip_z:
            keep.append(o)
        else:
            bpy.data.objects.remove(o, do_unlink=True)
    if not keep:
        raise RuntimeError(f"{name} has no piece above the hips")
    bpy.ops.object.select_all(action="DESELECT")
    for o in keep:
        o.select_set(True)
    bpy.context.view_layer.objects.active = keep[0]
    if len(keep) > 1:
        bpy.ops.object.join()
    top = bpy.context.view_layer.objects.active
    hem = min((top.matrix_world @ v.co).z for v in top.data.vertices)
    group = basemesh.vertex_groups.get("Delete." + name)
    if group is not None:
        group.remove([int(i) for i in np.nonzero(co[:, 2] < hem + 0.02)[0]])
    log("kept the top of", name, "hem at", round(hem, 3))
    return top


def split_suit(suit, hip_z, knee_z):
    """Split the T-shirt + jeans mesh into 'shirt' and 'shorts', cutting the jeans above the knee."""
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = suit
    suit.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.separate(type="LOOSE")
    bpy.ops.object.mode_set(mode="OBJECT")
    parts = [o for o in bpy.context.selected_objects]
    shirt, pants = [], []
    for o in parts:
        z = np.array([(o.matrix_world @ v.co).z for v in o.data.vertices])
        (shirt if np.median(z) > hip_z else pants).append(o)

    def join(objs, name):
        if not objs:
            return None
        bpy.ops.object.select_all(action="DESELECT")
        for o in objs:
            o.select_set(True)
        bpy.context.view_layer.objects.active = objs[0]
        if len(objs) > 1:
            bpy.ops.object.join()
        o = bpy.context.view_layer.objects.active
        o.name = name
        return o

    shirt_o, pants_o = join(shirt, "shirt"), join(pants, "shorts")
    for o in (shirt_o, pants_o):  # own material each, so the viewer can recolour them separately
        if o is not None and o.data.materials:
            m = o.data.materials[0].copy()
            m.name = o.name
            o.data.materials[0] = m
    if pants_o is not None:
        import bmesh

        bm = bmesh.new()
        bm.from_mesh(pants_o.data)
        local_z = (pants_o.matrix_world.inverted() @ Vector((0, 0, knee_z))).z
        geom = bm.verts[:] + bm.edges[:] + bm.faces[:]
        bmesh.ops.bisect_plane(bm, geom=geom, plane_co=(0, 0, local_z), plane_no=(0, 0, 1), clear_inner=True)
        bm.to_mesh(pants_o.data)
        bm.free()
    return shirt_o, pants_o


def relax_arms(rig, angle_deg):
    """Swing each whole arm (from the shoulder) so it hangs angle_deg below horizontal, beside the body."""
    bpy.context.view_layer.update()
    mw = rig.matrix_world
    for side, sign in (("L", 1.0), ("R", -1.0)):
        upper, lower = rig.pose.bones["upperarm01." + side], rig.pose.bones["lowerarm02." + side]
        head, tip = mw @ upper.head, mw @ lower.tail
        v = (tip - head).normalized()
        a = math.radians(angle_deg)
        want = Vector((sign * math.cos(a), 0.0, -math.sin(a)))  # in the body's frontal plane
        rot = Matrix.Translation(head) @ v.rotation_difference(want).to_matrix().to_4x4() @ Matrix.Translation(-head)
        upper.matrix = mw.inverted() @ rot @ mw @ upper.matrix
        bpy.context.view_layer.update()
    log("arms lowered to", angle_deg)


def build(p):
    if p.get("avaturn_glb"):  # the user's own avatar from Avaturn: see avaturn_avatar.py
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import avaturn_avatar

        return avaturn_avatar.build(p, sys.modules[__name__])
    gender = p["gender"]
    outfit = OUTFIT[gender]
    basemesh, scale, fit = fit_body(p)

    # Joint heights (before helpers are removed) for cutting the shorts and splitting the outfit.
    co = Shape(basemesh).coords()
    knee_z = float(co[group_indices(basemesh, "joint-l-knee"), 2].mean())
    hip_z = float(co[group_indices(basemesh, "joint-pelvis"), 2].mean())
    upleg = float(co[group_indices(basemesh, "joint-l-upper-leg"), 2].mean())
    shorts_z = knee_z + 0.3 * (upleg - knee_z)  # hem a little above the knee

    # A rig lets us lower the arms from MakeHuman's wide modelling pose to a relaxed A-pose.
    rig = HumanService.add_builtin_rig(basemesh, "default")

    parts = {}
    parts["eyes"], _ = add_part(basemesh, "eyes", "high-poly", "Eyes")
    parts["eyebrows"], _ = add_part(basemesh, "eyebrows", outfit["eyebrows"], "Eyebrows")
    parts["eyelashes"], _ = add_part(basemesh, "eyelashes", "eyelashes01", "Eyelashes")
    parts["hair"], hair_path = add_part(basemesh, "hair", outfit["hair"], "Hair")
    # Try-on passes the garments to wear ({"slot": "top", "asset": ..., "colour_hex": ...}); otherwise
    # the default outfit: a T-shirt + jeans suit (cut into shorts below) and trainers.
    worn = p.get("garments") or []
    worn_paths = {}
    if worn:
        for g in worn:
            parts[g["slot"]], worn_paths[g["slot"]] = add_garment(basemesh, g["asset"])
        outfit = {**outfit, "suit": None, "shoes": None, "garments": [g["asset"] for g in worn]}
    else:
        parts["suit"], suit_path = add_part(basemesh, "clothes", outfit["suit"], "Clothes")
        parts["shoes"], shoes_path = add_part(basemesh, "clothes", outfit["shoes"], "Clothes")

    relax_arms(rig, p.get("arm_angle_deg", 68))
    if worn:
        fit["unhidden_skin"] = unhide_uncovered(basemesh, [parts[g["slot"]] for g in worn])
        log("unhidden skin", fit["unhidden_skin"])

    # Bake the body shape and drop helper geometry; clothes stay fitted to it.
    TargetService.bake_targets(basemesh)
    # Clothes hide the body under them (mask modifiers on "Delete.*" vertex groups), which stops skin
    # poking through. The jeans become shorts, so un-hide the legs below the hem.
    zs = np.array([v.co.z for v in basemesh.data.vertices])
    for m in basemesh.modifiers:
        if m.type == "MASK" and m.vertex_group != "body" and outfit["suit"] and outfit["suit"] in m.vertex_group:
            g = basemesh.vertex_groups[m.vertex_group]
            g.remove([int(i) for i in np.nonzero(zs < shorts_z + 0.03)[0]])
            log("trimmed", m.vertex_group, "below the hem")
    ExportService.bake_modifiers_remove_helpers(basemesh, bake_masks=True, remove_helpers=True, also_proxy=False)
    # Freeze the pose into the meshes (armature included) and drop the rig: the viewer shows a
    # static figure for now.
    for o in [o for o in bpy.data.objects if o.type == "MESH"]:
        bpy.context.view_layer.objects.active = o
        for m in list(o.modifiers):
            try:
                bpy.ops.object.modifier_apply(modifier=m.name)
            except RuntimeError:
                o.modifiers.remove(m)
        mw = o.matrix_world.copy()
        o.parent = None
        o.matrix_world = mw
    bpy.data.objects.remove(rig, do_unlink=True)
    apply_cuts()
    for key, o in (("body", basemesh), *parts.items()):
        if key != "suit":
            o.name = key

    # Materials: skin and hair coloured from the photo, everything else from MakeHuman's textures.
    skin_img, skin_src = skin_texture(gender, p.get("skin_hex") or "#c8a088")
    set_material(basemesh, "skin", skin_img, rough=0.55)

    eye_tex = os.path.join(os.path.dirname(os.path.dirname(asset("eyes", "high-poly"))), "materials",
                           f"{p.get('eye_colour') or 'brown'}_eye.png")
    set_material(parts["eyes"], "eyes", make_image("eyes", load_pixels(eye_tex, 512)), alpha=True, rough=0.15)

    hair_hex = p.get("hair_hex") or "#2b1d16"
    for key, sub, name in (("eyebrows", "eyebrows", outfit["eyebrows"]), ("eyelashes", "eyelashes", "eyelashes01")):
        tex = mhmat_textures(asset(sub, name, ".mhmat")).get("diffuseTexture")
        img = make_image(key, hair_texture(tex, hair_hex, 512)) if tex else None
        set_material(parts[key], key, img, alpha=True, rough=0.8, double_sided=True)
    ht = mhmat_textures(asset("hair", outfit["hair"], ".mhmat"))
    hair_img = make_image("hair", hair_texture(ht["diffuseTexture"], hair_hex, 1024))
    hair_n = make_image("hair_n", load_pixels(ht["normalmapTexture"], 1024)) if "normalmapTexture" in ht else None
    set_material(parts["hair"], "hair", hair_img, hair_n, alpha=True, rough=0.7, double_sided=True)

    if worn:
        for g in worn:
            garment_material(parts[g["slot"]], g["slot"], worn_paths[g["slot"]], g.get("colour_hex"),
                             g.get("flatten", False))
    else:
        for key, path in (("suit", suit_path), ("shoes", shoes_path)):
            t = mhmat_textures(path.replace(".mhclo", ".mhmat"))
            base = make_image(key, load_pixels(t["diffuseTexture"], 1024)) if "diffuseTexture" in t else None
            nrm = make_image(key + "_n", load_pixels(t["normalmapTexture"], 1024)) if "normalmapTexture" in t else None
            set_material(parts[key], key, base, nrm, rough=0.85, double_sided=True)  # open hems show the inside
        split_suit(parts["suit"], hip_z, shorts_z)

    # Real-world size: scale to the user's height (about the world origin), feet on the floor.
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    # The lowest point of anything worn (shoe soles): the clothes' masks have already removed the
    # hidden feet from the body mesh, so the body alone would put the floor at the ankles.
    zmin = min(v.co.z for o in bpy.data.objects if o.type == "MESH" for v in o.data.vertices) * scale
    for o in bpy.data.objects:
        o.scale = (scale, scale, scale)
        o.location = (0.0, 0.0, -zmin)
    bpy.ops.object.transform_apply(location=True, rotation=False, scale=True)
    # Layers, inside to outside: skin, shoes, bottoms, top. Anything that pokes through the layer
    # above it (skin through a tight top, a waistband through a sweater hem) goes just beneath it.
    order = [s for s in ("shoes", "bottom", "dress", "top") if s in worn_paths]
    layering = {}
    for g in worn:
        if g.get("straps") == "narrow":
            layering[g["slot"] + "_straps_narrowed"] = narrow_straps(parts[g["slot"]], basemesh)
    for i, outer in enumerate(order):
        layering["skin_under_" + outer] = tuck_body(basemesh, parts[outer], below=neck_height(basemesh))
        for inner in order[:i]:
            layering[inner + "_under_" + outer] = tuck_body(parts[inner], parts[outer], gap=0.003)
    for s in order:  # then lift any garment edge still inside the skin (collars, necklines)
        layering[s + "_lifted"] = lift_garment(parts[s], basemesh)
    to_drape = {g["slot"] for g in worn if g.get("drape")}
    if to_drape:
        # Inside out: each garment settles on the body and on the garments already settled under it.
        draped = {}
        for i, s in enumerate(order):
            if s not in to_drape:
                continue
            r = drape(parts[s], [basemesh] + [parts[x] for x in order[:i]], s)
            if r:
                draped[s] = r
                layering[s + "_lifted_after_drape"] = lift_garment(parts[s], basemesh)
        fit["drape"] = draped
        log("drape", draped)
    if len(order) > 1:  # (last: what the cloth settled onto goes back beneath it)
        layering.update(settle_layers(order, parts, basemesh))
    for s in ("top", "dress"):
        if s in order:
            layering[s + "_sleeve_ends_eased"] = ease_sleeve_ends(parts[s], basemesh)
    if layering:
        fit["layering"] = layering
        log("layering", layering)

    for o in bpy.data.objects:
        if o.type == "MESH":
            for poly in o.data.polygons:
                poly.use_smooth = True

    bpy.ops.export_scene.gltf(
        filepath=p["out"],
        export_format="GLB",
        export_image_format="WEBP",
        export_image_quality=85,
        export_yup=True,
        export_apply=True,
        export_animations=False,
        export_skins=False,
        export_morph=False,
        export_materials="EXPORT",
    )
    fit.update(skin_texture=skin_src, outfit=outfit, parts=sorted(o.name for o in bpy.data.objects if o.type == "MESH"))
    if p.get("thumb"):
        t = time.time()
        render_thumb(p["thumb"], size=tuple(p.get("thumb_size") or THUMB_SIZE))
        fit["thumb_s"] = round(time.time() - t, 1)
    return fit


# The picture of a dressed avatar for the look picker: front view, transparent background.
THUMB_SIZE = (360, 640)
THUMB_PAD = 0.04  # the picture spans z = -PAD*h .. (1 + PAD)*h; the page crops legs and feet by height


def render_thumb(path, yaw_deg=8, size=THUMB_SIZE):
    """Render the scene's meshes (feet on z=0) to a PNG. The camera is orthographic so a height on
    the body maps to the same row in the picture for every avatar (see THUMB_PAD)."""
    scene = bpy.context.scene
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    h = max((o.matrix_world @ v.co).z for o in meshes for v in o.data.vertices)
    for engine in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
        try:
            scene.render.engine = engine
            break
        except TypeError:
            continue
    r = scene.render
    r.film_transparent = True
    r.resolution_x, r.resolution_y = size
    r.resolution_percentage = 100
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGBA"
    scene.view_settings.view_transform = "Standard"
    if hasattr(scene, "eevee"):
        scene.eevee.taa_render_samples = 24
    world = bpy.data.worlds.new("studio")
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.85, 0.86, 0.88, 1.0)
    bg.inputs["Strength"].default_value = 0.4
    scene.world = world
    aim = Vector((0, 0, h * 0.6))
    # A soft key from the front-left, a fill from the right and a rim from behind: folds show.
    for name, loc, energy, size in (("key", (-1.8, -2.8, 2.8), 220, 2.5), ("fill", (2.4, -2.2, 1.4), 70, 3.0),
                                    ("rim", (0.6, 2.6, 2.4), 90, 2.0)):
        d = bpy.data.lights.new(name, "AREA")
        d.energy, d.size = energy, size
        o = bpy.data.objects.new(name, d)
        o.location = loc
        o.rotation_euler = (aim - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        scene.collection.objects.link(o)
    cam = bpy.data.objects.new("thumb_cam", bpy.data.cameras.new("thumb_cam"))
    cam.data.type = "ORTHO"
    cam.data.sensor_fit = "VERTICAL"
    cam.data.ortho_scale = h * (1 + 2 * THUMB_PAD)
    yaw = math.radians(yaw_deg)
    d = Vector((math.sin(yaw), -math.cos(yaw), 0.0))  # MakeHuman faces -Y
    cam.location = Vector((0, 0, h / 2)) + d * 6
    cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
    cam.data.clip_end = 20
    scene.collection.objects.link(cam)
    scene.camera = cam
    r.filepath = path
    bpy.ops.render.render(write_still=True)


def main():
    argv = sys.argv[sys.argv.index("--") + 1 :]
    with open(argv[0], encoding="utf-8-sig") as f:  # tolerate a BOM (PowerShell writes one)
        p = json.load(f)
    try:
        info = build(p)
        print("RESULT " + json.dumps({"ok": True, "seconds": round(time.time() - T0, 1), **info}), flush=True)
    except Exception as e:  # report, don't hang the backend
        import traceback

        traceback.print_exc()
        print("RESULT " + json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"}), flush=True)


if __name__ == "__main__":  # render_garments.py imports this file for its helpers
    main()
