"""Accessories FitVerse models itself and fits to the avatar: watches, bracelets, rings,
chains and necklaces (the accessory catalogue's items with a "model", backend/app/garments/
accessories.json). Called by avaturn_avatar.build once the avatar is dressed, before it is rigged.

Each is simple geometry sized to the body it is put on:
* a watch on the left wrist, a bracelet on the right: the wrist's outline is measured by rays out
  from inside it and the strap follows it, a little clear; under a long sleeve, just below the cuff.
  A watch's case sits on the back of the wrist, turned a little to the front, its dial the case's
  own top with raised hands and hour marks (they show from the whole avatar's distance);
* a ring on the right hand's ring finger, sized the same way;
* a chain or necklace round the base of the neck, laid on what is there (the collar, the chest),
  dipping at the front; a necklace's pendant at its lowest point.
Each piece is weighted wholly to one bone (forearm, finger, chest), so it moves with the idle.
Avaturn faces -Y, its left on +X.
"""

import math

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

FORWARD = Vector((0.0, -1.0, 0.0))
UP = Vector((0.0, 0.0, 1.0))
SKIP = ("hair", "shoes", "bottom", "acc_")  # meshes accessories never rest on
FINISH = {  # metallic, roughness
    "metal": (1.0, 0.22), "leather": (0.0, 0.55), "plastic": (0.0, 0.32), "silicone": (0.0, 0.62),
    "wood": (0.0, 0.5), "dial": (0.0, 0.25), "stone": (0.0, 0.42), "pearl": (0.0, 0.16), "brushed": (1.0, 0.48),
}


def log(*a):
    print("[accessories]", *a, flush=True)


# ---------- materials and meshes ----------

_mats = {}


def _linear(h):
    h = h.lstrip("#")
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c]


def material(hex_colour, finish):
    key = (hex_colour.lower(), finish)
    if key not in _mats:
        m = bpy.data.materials.new(f"acc_{finish}_{hex_colour.lstrip('#')}")
        m.use_nodes = True
        b = m.node_tree.nodes.get("Principled BSDF")
        b.inputs["Base Color"].default_value = (*_linear(hex_colour), 1.0)
        metallic, rough = FINISH[finish]
        b.inputs["Metallic"].default_value = metallic
        b.inputs["Roughness"].default_value = rough
        _mats[key] = m
    return _mats[key]


class Piece:
    """Geometry gathered for one accessory: vertices, faces and each face's material."""

    def __init__(self):
        self.v, self.f, self.m, self.mats = [], [], [], []

    def mat(self, m):
        if m not in self.mats:
            self.mats.append(m)
        return self.mats.index(m)

    def add(self, verts, faces, m):
        o = len(self.v)
        self.v += [tuple(x) for x in verts]
        k = self.mat(m)
        for f in faces:
            self.f.append(tuple(i + o for i in f))
            self.m.append(k)

    def make(self, name, bone):
        me = bpy.data.meshes.new(name)
        me.from_pydata(self.v, [], self.f)
        for m in self.mats:
            me.materials.append(m)
        for poly, k in zip(me.polygons, self.m):
            poly.material_index = k
            poly.use_smooth = True
        me.update()
        o = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(o)
        o.vertex_groups.new(name=bone).add(list(range(len(self.v))), 1.0, "REPLACE")
        return o


def frames(path, closed=True):
    """A frame (tangent, normal, binormal) along a path, carried along without twisting."""
    n = len(path)
    tang = []
    for i in range(n):
        a = path[(i - 1) % n] if (closed or i > 0) else path[i]
        b = path[(i + 1) % n] if (closed or i < n - 1) else path[i]
        tang.append((b - a).normalized())
    ref = UP if abs(tang[0].dot(UP)) < 0.9 else Vector((1, 0, 0))
    nrm = [(ref - tang[0] * tang[0].dot(ref)).normalized()]
    for i in range(1, n):
        q = tang[i - 1].rotation_difference(tang[i])
        x = q @ nrm[-1]
        nrm.append((x - tang[i] * tang[i].dot(x)).normalized())
    return tang, nrm, [t.cross(nn) for t, nn in zip(tang, nrm)]


def tube(piece, path, radius, m, sides=10, closed=True, radii=None):
    """A round tube along `path` (a chain, a wire frame)."""
    tang, nrm, bin_ = frames(path, closed)
    verts, faces = [], []
    for i, p in enumerate(path):
        r = radii[i] if radii is not None else radius
        for k in range(sides):
            a = 2 * math.pi * k / sides
            verts.append(p + (nrm[i] * math.cos(a) + bin_[i] * math.sin(a)) * r)
    rings = len(path) if closed else len(path) - 1
    for i in range(rings):
        j = (i + 1) % len(path)
        for k in range(sides):
            k2 = (k + 1) % sides
            faces.append((i * sides + k, i * sides + k2, j * sides + k2, j * sides + k))
    if not closed:  # caps
        for end, rev in ((0, True), (len(path) - 1, False)):
            c = len(verts)
            verts.append(path[end])
            for k in range(sides):
                a, b = end * sides + k, end * sides + (k + 1) % sides
                faces.append((c, b, a) if rev else (c, a, b))
    piece.add(verts, faces, m)


def band(piece, centre, outward, axis, width, thick, m):
    """A flat strap round a closed loop: `centre` points on its inner face, `outward` the way out
    at each, `axis` across it (the strap's width). Each face has its own corners (crisp edges)."""
    n = len(centre)
    inner_lo = [c - axis * width / 2 for c in centre]
    inner_hi = [c + axis * width / 2 for c in centre]
    outer_lo = [c + o * thick - axis * width / 2 for c, o in zip(centre, outward)]
    outer_hi = [c + o * thick + axis * width / 2 for c, o in zip(centre, outward)]
    for a, b in ((outer_lo, outer_hi), (inner_hi, inner_lo), (inner_lo, outer_lo), (outer_hi, inner_hi)):
        piece.add(a + b, [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)], m)


def disc(piece, c, normal, radius, height, m, top_m=None, sides=32, rx=None, ry=None, corner=None):
    """A short cylinder (a watch's case) standing on `c` along `normal`; or, with rx and ry, a rounded
    rectangle (a fitness band's screen). The top may have its own material."""
    a = normal.normalized()
    u = (UP - a * a.dot(UP))
    u = u.normalized() if u.length > 1e-6 else (Vector((1, 0, 0)) - a * a.x).normalized()
    w = a.cross(u)
    ring = []
    for k in range(sides):
        t = 2 * math.pi * k / sides
        if rx is None:
            ring.append(u * math.cos(t) * radius + w * math.sin(t) * radius)
        else:  # superellipse: a rounded rectangle
            cx, sx = math.cos(t), math.sin(t)
            e = corner or 4.0
            ring.append(u * (abs(cx) ** (2 / e)) * math.copysign(rx, cx) + w * (abs(sx) ** (2 / e)) * math.copysign(ry, sx))
    lo = [c + r for r in ring]
    hi = [c + a * height + r for r in ring]
    n = sides
    piece.add(lo + hi, [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)], m)
    piece.add([c + a * height] + hi, [(0, i + 1, (i + 1) % n + 1) for i in range(n)], top_m or m)
    piece.add([c] + lo, [(0, (i + 1) % n + 1, i + 1) for i in range(n)], m)
    return u, w


def bar(piece, start, d, up, length, width, height, m):
    """A small block on a surface (a watch's hand, an hour mark): from `start` along d, standing on up."""
    d = d.normalized()
    q = d.cross(up).normalized() * width / 2
    lo = [start - q, start + q, start + q + d * length, start - q + d * length]
    hi = [x + up * height for x in lo]
    piece.add(lo + hi, [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], m)


def sphere(piece, c, r, m, seg=10, rings=6):
    verts, faces = [c + Vector((0, 0, r))], []
    for i in range(1, rings):
        ph = math.pi * i / rings
        for k in range(seg):
            th = 2 * math.pi * k / seg
            verts.append(c + Vector((math.sin(ph) * math.cos(th), math.sin(ph) * math.sin(th), math.cos(ph))) * r)
    verts.append(c - Vector((0, 0, r)))
    last = len(verts) - 1
    for k in range(seg):
        faces.append((0, 1 + k, 1 + (k + 1) % seg))
    for i in range(rings - 2):
        for k in range(seg):
            a, b = 1 + i * seg + k, 1 + i * seg + (k + 1) % seg
            faces.append((a, a + seg, b + seg, b))
    base = 1 + (rings - 2) * seg
    for k in range(seg):
        faces.append((last, base + (k + 1) % seg, base + k))
    piece.add(verts, faces, m)


# ---------- the body ----------

def body_meshes():
    return [o for o in bpy.data.objects if o.type == "MESH" and not o.name.startswith(SKIP)
            and not any(o.name.split(".")[0] == s for s in SKIP)]


CLOTHES = ("top", "dress", "outer")  # what covers the arms


def clothing(o):
    return o.name.split(".")[0] in CLOTHES


def on_wrist(spec, bones, side, up):
    """Where a strap goes round the wrist: `up` above the wrist's joint, or, when a sleeve reaches
    over that, just below the cuff (as far as the hand allows); measured on the skin when the skin is
    there. Returns (centre, axis, lateral, front, radii) or None."""
    wrist, a, lat, w = wrist_frame(bones, side)
    sleeves = [o for o in body_meshes() if clothing(o)]
    width = spec.get("width", 0.012)
    margin = max(width / 2, spec.get("case_r", 0.019) if spec.get("case") else 0.0)  # (a watch's face shows whole)
    if sleeves:
        tree = surface(sleeves)

        def covered(off):  # most of a ring of rays out from the arm's middle meet the sleeve
            c = wrist - a * off
            hits = sum(tree.ray_cast(c, lat * math.cos(t) + w * math.sin(t), 0.05)[0] is not None
                       for t in np.linspace(0, 2 * math.pi, 12, endpoint=False))
            return hits >= 8

        cuff = None  # the lowest point of the arm the sleeve still covers, above the wrist
        for off in np.arange(0.07, -0.012, -0.004):
            if not covered(off):
                break
            cuff = off
        if cuff is not None and cuff - margin - 0.002 < up:
            up = max(-0.008, cuff - margin - 0.002)
    c = wrist - a * up
    radii = None
    skin = [o for o in body_meshes() if not clothing(o)]
    for meshes in (skin, body_meshes()):  # (on the skin; on a sleeve if the skin isn't there)
        radii = outline(surface(meshes), c, a, lat, w, width / 2, 0.05, 48) if meshes else None
        if radii is not None:
            break
    return None if radii is None else (c, a, lat, w, radii)


def outline(tree, c, a, u, w, half, reach, bins):
    """The limb's outline across `a` at `c`, from rays out of its middle (the first surface they meet
    is the limb's own, never the thigh beside a hanging hand): its radius every 360/bins degrees from
    u towards w, the largest over the strap's width (half either side), gaps filled from neighbours."""
    out = np.full(bins, np.nan)
    for i in range(bins):
        t = 2 * math.pi * i / bins
        d = u * math.cos(t) + w * math.sin(t)
        for s_ in (-half, 0.0, half):
            q = tree.ray_cast(c + a * s_, d, reach)
            if q[0] is not None:
                r = (q[0] - (c + a * s_)).length
                out[i] = r if np.isnan(out[i]) else max(out[i], r)
    good = ~np.isnan(out)
    if good.sum() < bins // 2:
        return None
    k = np.arange(bins)
    out = np.interp(k, k[good], out[good], period=bins)
    return (np.roll(out, 1) + 2 * out + np.roll(out, -1)) / 4


def wrist_frame(bones, side):
    elbow, wrist = bones[side + "ForeArm"][0], bones[side + "Hand"][0]
    a = (wrist - elbow).normalized()
    out = Vector((1.0 if side == "Left" else -1.0, 0, 0))
    lat = (out - a * a.dot(out)).normalized()  # the back of the hand (palms face the thighs)
    return wrist, a, lat, a.cross(lat)


def loop(c, u, w, radii, extra):
    n = len(radii)
    pts, outs = [], []
    for i in range(n):
        t = 2 * math.pi * i / n
        d = u * math.cos(t) + w * math.sin(t)
        pts.append(c + d * (float(radii[i]) + extra))
        outs.append(d)
    return pts, outs


# ---------- the accessories ----------

def wear_watch(spec, bones, side="Left"):
    found = on_wrist(dict(spec, width=spec.get("width", 0.018)), bones, side, spec.get("up", 0.03))
    if found is None:
        return {"placed": False, "why": "the wrist wasn't found"}
    c, a, lat, w, radii = found
    piece = Piece()
    strap = material(spec["strap"], spec.get("strap_finish", "leather"))
    width = spec.get("width", 0.018)
    inner, outs = loop(c, lat, w, radii, 0.0025)
    band(piece, inner, outs, a, width, spec.get("thick", 0.0025), strap)
    if spec.get("case"):
        # the face on the back of the wrist, turned a quarter of the way to the front
        fwd = (FORWARD - a * a.dot(FORWARD)).normalized()
        face = (lat * math.cos(0.45) + fwd * math.sin(0.45))
        face = (face - a * a.dot(face)).normalized()
        t = math.atan2(face.dot(w), face.dot(lat)) % (2 * math.pi)
        r0 = float(np.interp(t / (2 * math.pi) * 48, np.arange(49), np.append(radii, radii[0])))
        base = c + face * (r0 + 0.0025 + spec.get("thick", 0.0025) * 0.6)
        case = material(spec["case"], spec.get("case_finish", "metal"))
        dial = material(spec.get("dial", "#1c1f26"), "dial")
        h = spec.get("case_h", 0.008)
        if spec.get("shape") == "rect":
            u, v = disc(piece, base, face, 0, h, case, top_m=dial, rx=spec.get("rx", 0.011), ry=spec.get("ry", 0.017))
        else:
            # The dial is the case's own top (no layer laid on another: the viewer couldn't tell them
            # apart from afar and the face showed blank); a raised bezel round it, and hands and hour
            # marks standing up from it, thick enough to show at the whole avatar's distance.
            rad = spec.get("case_r", 0.019)
            disc(piece, base, face, rad, h, case, top_m=dial)
            top = base + face * h
            # as a watch is worn: 12 and 6 where the strap leaves the case, 3 (the crown) towards the hand
            u = face.cross(a).normalized()
            v = u.cross(face).normalized()

            def clock(deg):  # a direction on the dial, clockwise from 12
                return u * math.cos(math.radians(deg)) + v * math.sin(math.radians(deg))

            ring = [top + face * 0.0006 + (u * math.cos(t) + v * math.sin(t)) * rad * 0.92
                    for t in np.linspace(0, 2 * math.pi, 40, endpoint=False)]
            tube(piece, ring, rad * 0.1, case, sides=8)
            ink = material(spec.get("hands", spec["case"]), "metal")
            for k in range(12):  # hour marks: bolder at 12, 3, 6 and 9
                d = clock(30 * k)
                big = k % 3 == 0
                bar(piece, top + d * rad * (0.62 if big else 0.66), d, face, rad * (0.2 if big else 0.12),
                    0.0016 if big else 0.001, 0.0006, ink)
            for deg, ln, wd in ((305, 0.48, 0.0019), (60, 0.72, 0.0014)):  # ten past ten
                d = clock(deg)
                bar(piece, top + face * 0.0008 - d * rad * 0.08, d, face, rad * (ln + 0.08), wd, 0.0007, ink)
            disc(piece, top + face * 0.0008, face, 0.0018, 0.0009, ink)
    piece.make("acc_" + spec["id"], side + "ForeArm")
    return {"placed": True, "wrist_mm": [round(float(radii.min()) * 2000), round(float(radii.max()) * 2000)],
            "above_joint_mm": round(float((wrist_frame(bones, side)[0] - c).dot(a)) * 1000)}


def wear_bracelet(spec, bones, side="Right"):
    found = on_wrist(spec, bones, side, spec.get("up", 0.022))
    if found is None:
        return {"placed": False, "why": "the wrist wasn't found"}
    c, a, lat, w, radii = found
    piece = Piece()
    m = material(spec["colour"], spec.get("finish", "metal"))
    kind = spec.get("shape", "chain")
    if kind == "band":
        inner, outs = loop(c, lat, w, radii, 0.003)
        band(piece, inner, outs, a, spec.get("width", 0.009), spec.get("thick", 0.002), m)
    elif kind == "beads":
        r = spec.get("bead", 0.0042)
        path, outs = loop(c, lat, w, radii, r + 0.0015)
        length = sum((path[i] - path[i - 1]).length for i in range(len(path)))
        n = max(8, int(length / (2 * r * 1.02)))
        for k in range(n):
            x = k / n * len(path)
            i = int(x)
            p = path[i].lerp(path[(i + 1) % len(path)], x - i)
            sphere(piece, p, r, m)
    else:  # a chain: links as alternate bulges
        rr = spec.get("wire", 0.0021)
        path, _ = loop(c, lat, w, radii, rr + 0.003)
        path = [path[i // 2] if i % 2 == 0 else path[i // 2].lerp(path[(i // 2 + 1) % len(path)], 0.5)
                for i in range(2 * len(path))]
        tube(piece, path, rr, m, sides=8, radii=[rr * (1.35 if i % 2 else 0.8) for i in range(len(path))])
    piece.make("acc_" + spec["id"], side + "ForeArm")
    return {"placed": True}


def wear_ring(spec, bones, side="Right", finger="Ring1"):
    h, t = bones[side + "Hand" + finger][0], bones[side + "Hand" + finger][1]
    a = (t - h).normalized()
    c = h + (t - h) * 0.45
    out = Vector((1.0 if side == "Left" else -1.0, 0, 0))
    lat = (out - a * a.dot(out)).normalized()
    w = a.cross(lat)
    radii = outline(surface([o for o in body_meshes() if not clothing(o)]), c, a, lat, w, 0.0018, 0.015, 24)
    if radii is None:
        return {"placed": False, "why": "the finger wasn't found"}
    piece = Piece()
    m = material(spec["colour"], spec.get("finish", "metal"))
    inner, outs = loop(c, lat, w, radii, 0.0004)
    band(piece, inner, outs, a, spec.get("width", 0.0035), spec.get("thick", 0.0013), m)
    if spec.get("signet"):  # (a face of its own colour: black onyx on silver)
        top = material(spec["top"], "stone") if spec.get("top") else None
        disc(piece, c + lat * (float(radii[0]) + 0.0012), lat, 0.0045, 0.0016, m, top_m=top)
    piece.make("acc_" + spec["id"], side + "Hand" + finger)
    return {"placed": True, "finger_mm": round(float(np.mean(radii)) * 2000, 1)}


def surface(objs):
    verts, faces = [], []
    for o in objs:
        mw = o.matrix_world
        off = len(verts)
        verts += [mw @ v.co for v in o.data.vertices]
        faces += [tuple(i + off for i in p.vertices) for p in o.data.polygons]
    return BVHTree.FromPolygons(verts, faces)


def wear_chain(spec, bones):
    neck = bones["Neck"][0]
    chest = bones["Spine2"][0]
    meshes = body_meshes()
    tree = surface(meshes)
    skin = surface([o for o in meshes if not clothing(o)])
    cloth = [o for o in meshes if clothing(o)]
    cloth = surface(cloth) if cloth else None
    drop = spec.get("drop", 0.075)
    rr = spec.get("wire", 0.0014)
    n = 96

    def out_from(tr, o, d, front, layers):
        """How far out from o along d the chain rests: the first surface (the neck, not a shoulder
        seen through a gap), or with layers the outermost of any within 2.5 cm over it."""
        first, best, at = None, None, o
        while True:
            q = tr.ray_cast(at, d, 0.25)
            if q[0] is None:
                break
            r = (q[0] - o).length
            if first is None:
                if r > 0.08 + 0.1 * front:
                    break
                first = r
            elif not layers or r - first > 0.025:
                break
            best, at = r, q[0] + d * 0.0005
        return np.nan if best is None else best

    def filled(x):
        good = ~np.isnan(x)
        if good.sum() < 6:
            return None
        k = np.arange(n)
        return np.interp(k, k[good], x[good], period=n)  # (round the gaps, from either side)

    axis = lambda z: Vector((neck.x, neck.y + (chest.y - neck.y) * 0.3, z))  # noqa: E731
    # How far down the neckline opens at the front (a shirt's V, a scoop): the skin shows from the
    # neck down to there. Within such an opening the chain lies on the skin, under the collar round
    # the back; otherwise (a crew neck, a buttoned collar) it lies over the clothes.
    open_to = None
    if cloth is not None:
        z = neck.z + 0.03
        while z > neck.z - 0.16:
            r = out_from(skin, axis(z), FORWARD, 1.0, False)
            if np.isnan(r) or cloth.ray_cast(axis(z) + FORWARD * (r - 0.003), FORWARD, 0.04)[0] is not None:
                break
            open_to = z
            z -= 0.005
    v_neck = cloth is None or (open_to is not None and open_to < neck.z - 0.03)
    if cloth is not None and v_neck:
        room = 0.012 + (2 * spec.get("pendant_r", 0.0065) if spec.get("pendant") else 0.0)  # (the pendant shows too)
        drop = max(0.012, min(drop, neck.z - open_to - room))
    rays, dist = [], np.full(n, np.nan)
    for i in range(n):
        t = 2 * math.pi * i / n
        d = Vector((math.sin(t), -math.cos(t), 0.0))  # i = 0: the front
        front = max(0.0, math.cos(t)) ** 1.6
        o = axis(neck.z + 0.03 - (drop + 0.03) * front)
        rays.append((o, d))
        dist[i] = out_from(skin, o, d, front, False) if v_neck else out_from(tree, o, d, front, True)
    dist = filled(dist)
    if dist is None:
        return {"placed": False, "why": "the neck wasn't found"}
    rest = (skin,) if v_neck else (skin, tree)
    path = [o + d * (float(r) + rr + 0.0012) for (o, d), r in zip(rays, dist)]
    for _ in range(3):  # smooth, and out of anything it passes through
        path = [(path[i - 1] + path[i] * 2 + path[(i + 1) % n]) / 4 for i in range(n)]
        for i, q in enumerate(path):
            for tr in rest:
                hit, nrm, _, _ = tr.find_nearest(q, 0.02)
                if hit is not None:
                    gap = (q - hit).dot(nrm)
                    if gap < rr + 0.0008:
                        q = q + nrm.normalized() * (rr + 0.0012 - gap)
            path[i] = q
    piece = Piece()
    m = material(spec["colour"], "metal")
    if spec.get("rope"):
        path = [path[i // 2] if i % 2 == 0 else path[i // 2].lerp(path[(i // 2 + 1) % len(path)], 0.5)
                for i in range(2 * len(path))]
        tube(piece, path, rr, m, sides=8, radii=[rr * (1.25 if i % 2 else 0.85) for i in range(len(path))])
    else:
        tube(piece, path, rr, m, sides=6)
    if spec.get("pendant"):
        pr = spec.get("pendant_r", 0.0065)
        # hung from the front of the chain, lying on what is below it (the chest leans out)
        below = path[0] - UP * (pr + rr)
        hit, nrm, _, _ = rest[-1].find_nearest(below, 0.05)
        nrm = FORWARD if hit is None else nrm.normalized()
        if nrm.dot(FORWARD) < 0:
            nrm = -nrm
        at = (below if hit is None else hit) + nrm * 0.0008
        disc(piece, at, nrm, pr, 0.0022, m)
        tube(piece, [path[0], at + UP * pr * 0.9], rr * 0.8, m, sides=6, closed=False)  # (its loop)
    piece.make("acc_" + spec["id"], "Spine2")
    return {"placed": True, "on": "skin" if v_neck else "clothes", "drop_mm": round(drop * 1000)}


WEAR = {"watch": wear_watch, "bracelet": wear_bracelet, "ring": wear_ring, "chain": wear_chain}


def wear(specs, bones):
    """Put each accessory on (specs: the catalogue items' "model", with their "id"). Returns what was
    placed, and why not where it wasn't."""
    report = {}
    for spec in specs:
        fn = WEAR.get(spec.get("kind"))
        if fn is None:
            report[spec["id"]] = {"placed": False, "why": "no model for " + str(spec.get("kind"))}
            continue
        try:
            report[spec["id"]] = fn(spec, bones)
        except Exception as e:  # noqa: BLE001 (one accessory failing never stops the avatar)
            report[spec["id"]] = {"placed": False, "why": f"{type(e).__name__}: {e}"}
    log(report)
    return report
