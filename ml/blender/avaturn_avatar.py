"""Avatars made on Avaturn: the user's own model, as exported, and try-ons that swap its clothes.

make_avatar.py hands a job to build() when it has "avaturn_glb" (the GLB the user exported from
avaturn.me). Avaturn's export is the person dressed: skin only where it shows (head and neck, hands,
ankles and feet), and one outfit mesh (top and bottom) plus shoes. So:

* With no garments, the avatar is Avaturn's model itself, arms lowered from its T-pose to the same
  relaxed pose as every FitVerse avatar, its materials made non-metallic for our viewer.
* With garments, each one replaces the matching Avaturn piece (a top the top, trousers the bottom,
  a dress both, shoes the shoes); the rest of the Avaturn outfit stays. Garments are MakeHuman
  assets fitted to a MakeHuman body, so a hidden MakeHuman body with the Mixamo skeleton (the same
  skeleton Avaturn uses) is built and dressed, then bent and stretched bone by bone onto the Avaturn
  skeleton: garments end up at the user's proportions, and where a new garment shows skin (arms in
  a T-shirt, legs in shorts) that body provides it, in the skin colour of the Avaturn neck. The head,
  hair and hands are always Avaturn's.
"""

import math
import os

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree
from mathutils.interpolate import poly_3d_calc
from mathutils.kdtree import KDTree

PREFIX = "mixamorig:"
# Bones whose length is matched too (limbs and spine); the rest (hands, fingers, feet, head) only
# move and turn, keeping their size.
STRETCH = {"Hips", "Spine", "Spine1", "Spine2", "Neck"} | {
    side + b for side in ("Left", "Right") for b in ("Shoulder", "Arm", "ForeArm", "UpLeg", "Leg")}
SLOT_COVERS = {"top": {"top"}, "bottom": {"bottom"}, "dress": {"top", "bottom"}, "shoes": {"shoes"}}


MA = None  # the make_avatar module (its helpers), set by build()


def log(*a):
    MA.log("[avaturn]", *a)


# ---------------------------------------------------------------- mesh helpers


def islands(obj):
    """Connected pieces of a mesh, as lists of vertex indices."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    seen, out = set(), []
    for v in bm.verts:
        if v.index in seen:
            continue
        comp, todo = [], [v]
        seen.add(v.index)
        while todo:
            x = todo.pop()
            comp.append(x.index)
            for e in x.link_edges:
                y = e.other_vert(x)
                if y.index not in seen:
                    seen.add(y.index)
                    todo.append(y)
        out.append(comp)
    bm.free()
    return out


KEEP = "fv_keep"  # vertex group: skin no clean-up step may delete (the user's own neck and hands)


HOLD = "fv_hold"  # vertex group: skin no tuck moves (KEEP and the forearm a cuff shows inside)


def kept(obj, name=KEEP):
    g = obj.vertex_groups.get(name)
    if g is None:
        return set()
    return {v.index for v in obj.data.vertices if any(x.group == g.index and x.weight > 0.5 for x in v.groups)}


def holding_kept(obj, fn, *a, most=0.004, band=0.03, **kw):
    """Run a step that moves `obj`'s skin, letting its kept skin (KEEP) move `most` at most: tucked
    all the way under a tight collar, the user's neck caved in, showing its inside. Garments are
    lifted off kept skin instead (lift_over, lift_garment). Skin within `band` of kept skin is held
    less the further it is (else a step showed where the two meet, a ridge round the wrist)."""
    keep = kept(obj) | kept(obj, HOLD)
    if not keep:
        return fn(*a, **kw)
    was = [v.co.copy() for v in obj.data.vertices]
    kd = KDTree(len(keep))
    for i in keep:
        kd.insert(was[i], i)
    kd.balance()
    out = fn(*a, **kw)
    for v, c in zip(obj.data.vertices, was):
        d = v.co - c
        if d.length <= most:
            continue
        t = 0.0 if v.index in keep else min(1.0, kd.find(c)[2] / band)
        allowed = most + (d.length - most) * t
        v.co = c + d * (allowed / d.length)
    obj.data.update()
    return out


def delete_verts(obj, indices):
    idx = set(int(i) for i in indices) - kept(obj)
    if not idx:
        return 0
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[bm.verts[i] for i in idx], context="VERTS")
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    return len(idx)


def delete_covered_faces(obj, indices):
    """Delete only faces whose every vertex is in `indices` (then the vertices left with no face):
    a face with one uncovered corner stays, so a covered vertex beside skin that shows doesn't
    punch a hole in it."""
    idx = set(int(i) for i in indices) - kept(obj)
    if not idx:
        return 0
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    faces = [f for f in bm.faces if all(v.index in idx for v in f.verts)]
    bmesh.ops.delete(bm, geom=faces, context="FACES_ONLY")
    loose = [v for v in bm.verts if not v.link_faces]
    bmesh.ops.delete(bm, geom=loose, context="VERTS")
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    return len(faces)


def split_off(obj, keep, name):
    """A copy of obj with only the vertices in `keep` (indices)."""
    new = obj.copy()
    new.data = obj.data.copy()
    new.name = name
    bpy.context.scene.collection.objects.link(new)
    keep = set(keep)
    delete_verts(new, [i for i in range(len(obj.data.vertices)) if i not in keep])
    return new


def rim_verts(obj):
    """Vertices on open edges (edges used by one face)."""
    uses = {}
    for poly in obj.data.polygons:
        for key in poly.edge_keys:
            uses[key] = uses.get(key, 0) + 1
    return {i for key, n in uses.items() if n == 1 for i in key}


def openings(obj, seam=0.005):
    """Vertices on the garment's openings (hems, cuffs, collar, waist). Avaturn garments are made of
    panels with open edges along every seam; an open edge with another panel's edge right beside it
    is a seam, not an opening."""
    rim = rim_verts(obj)
    if not rim:
        return set()
    piece = {}
    for n, comp in enumerate(islands(obj)):
        for i in comp:
            piece[i] = n
    kd = KDTree(len(rim))
    for i in rim:
        kd.insert(obj.data.vertices[i].co, i)
    kd.balance()
    out = set()
    for i in rim:
        near = kd.find_range(obj.data.vertices[i].co, seam)
        if not any(piece[j] != piece[i] for _, j, _ in near):
            out.add(i)
    return out


def no_metal(objs):
    """Avaturn marks skin, hair and cloth as (texture-driven) metallic; without Avaturn's bright
    environment that renders them dark. None of it is metal."""
    for o in objs:
        for mat in o.data.materials:
            if not (mat and mat.use_nodes):
                continue
            for n in mat.node_tree.nodes:
                if n.type == "BSDF_PRINCIPLED":
                    sock = n.inputs["Metallic"]
                    for link in list(sock.links):
                        mat.node_tree.links.remove(link)
                    sock.default_value = 0.0


def freeze(objs):
    """Apply every modifier (the posed skeleton included) and unparent, keeping world positions."""
    for o in objs:
        bpy.context.view_layer.objects.active = o
        for m in list(o.modifiers):
            try:
                bpy.ops.object.modifier_apply(modifier=m.name)
            except RuntimeError:
                o.modifiers.remove(m)
        mw = o.matrix_world.copy()
        o.parent = None
        o.matrix_world = mw


def apply_transforms(objs):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)


# ---------------------------------------------------------------- skeletons


def at_rest(rig):
    """The skeleton as rigged (the T-pose), whatever its file played: an export with Avaturn's idle
    clip imports at the clip's first frame."""
    rig.animation_data_clear()
    for b in rig.pose.bones:
        b.matrix_basis = Matrix()
    bpy.context.view_layer.update()


def stand(rig, prefix, arm_deg, leg_deg=3.0, shoulder_share=0.2):
    """A relaxed standing pose from the T-pose: each arm hangs arm_deg below horizontal beside the body
    (the shoulder drops a little too, shoulder_share of the swing, so the top of the shoulder doesn't
    bunch up), and each leg opens leg_deg outward. Avaturn and MakeHuman both face -Y, left on +X."""
    bpy.context.view_layer.update()
    mw = rig.matrix_world
    pb = rig.pose.bones

    def turn(bone, pivot, rot3):
        m = Matrix.Translation(pivot) @ rot3.to_4x4() @ Matrix.Translation(-pivot)
        bone.matrix = mw.inverted() @ m @ mw @ bone.matrix
        bpy.context.view_layer.update()

    for side, sign in (("Left", 1.0), ("Right", -1.0)):
        a = math.radians(arm_deg)
        want = Vector((sign * math.cos(a), 0.0, -math.sin(a)))
        upper, hand = pb[prefix + side + "Arm"], pb[prefix + side + "Hand"]
        clav = pb.get(prefix + side + "Shoulder")
        if clav is not None and shoulder_share > 0:
            q = (mw @ hand.head - mw @ upper.head).normalized().rotation_difference(want)
            axis, angle = q.to_axis_angle()
            turn(clav, mw @ clav.head, Quaternion(axis, angle * shoulder_share).to_matrix())
        head = mw @ upper.head
        turn(upper, head, (mw @ hand.head - head).normalized().rotation_difference(want).to_matrix())
        up = pb[prefix + side + "UpLeg"]
        turn(up, mw @ up.head, Matrix.Rotation(-sign * math.radians(leg_deg), 3, "Y"))


def joints(rig, prefix=""):
    """Each bone's posed head and tail (world) and parent, by unprefixed name."""
    bpy.context.view_layer.update()
    mw = rig.matrix_world
    out = {}
    for pb in rig.pose.bones:
        name = pb.name[len(prefix):] if pb.name.startswith(prefix) else pb.name
        parent = pb.parent.name[len(prefix):] if pb.parent and pb.parent.name.startswith(prefix) else (
            pb.parent.name if pb.parent else None)
        out[name] = (mw @ pb.head, mw @ pb.tail, parent)
    return out


UPRIGHT = {"Spine", "Spine1", "Spine2"}
ATHLETIC = (0.75, 0.4)  # MakeHuman muscle and weight macros for a body of no known girths


def bone_affines(src, dst, upright=()):
    """A 4x4 transform per bone taking the bone as posed in src (MakeHuman) onto the same bone in dst
    (Avaturn): turned to its direction and, for limbs and spine, stretched along it to its length.
    Bones Avaturn lacks follow their nearest ancestor that it has."""
    out = {}
    for name, (h, t, _) in src.items():
        if name not in dst:
            continue
        h2, t2, _ = dst[name]
        d, d2 = t - h, t2 - h2
        if d.length < 1e-6 or d2.length < 1e-6:
            continue
        if name in upright and d.z > 1e-3 and d2.z > 1e-3:
            # A spine bone leaning another way (MakeHuman's upper chest leans forward, Avaturn's
            # back) is sheared over, not turned: turned, the chest tilts up and a hump rises behind
            # the neck. Each level of the body stays level, only moved forward or back.
            sz = float(np.clip(d2.z / d.z, 0.6, 1.6))
            m3 = np.array([[1.0, 0.0, (d2.x - d.x) / d.z],
                           [0.0, 1.0, (d2.y - d.y) / d.z],
                           [0.0, 0.0, sz]])
        else:
            rot = d.normalized().rotation_difference(d2.normalized()).to_matrix()
            s = float(np.clip(d2.length / d.length, 0.6, 1.6)) if name in STRETCH else 1.0
            n = np.array(d.normalized())
            m3 = np.array(rot) @ (np.eye(3) + (s - 1.0) * np.outer(n, n))
        m = np.eye(4)
        m[:3, :3] = m3
        m[:3, 3] = np.array(h2) - m3 @ np.array(h)
        out[name] = m
    for name, (_, _, parent) in src.items():
        if name in out:
            continue
        p = parent
        while p and p not in out:
            p = src.get(p, (None, None, None))[2]
        out[name] = out.get(p, np.eye(4)) if p else out.get("Hips", np.eye(4))
    return out


def warp(obj, affines, prefix):
    """Linear blend skinning with per-bone affine transforms, using obj's bone vertex groups.
    Returns each vertex's dominant bone (unprefixed name or None)."""
    names = {g.index: g.name[len(prefix):] for g in obj.vertex_groups if g.name.startswith(prefix)}
    hips = affines.get("Hips", np.eye(4))
    co = np.array([tuple(v.co) + (1.0,) for v in obj.data.vertices])
    out = np.empty((len(co), 3))
    dominant = []
    for i, v in enumerate(obj.data.vertices):
        ws = [(names[g.group], g.weight) for g in v.groups if g.group in names and g.weight > 1e-4
              and names[g.group] in affines]
        total = sum(w for _, w in ws)
        if total <= 1e-6:
            out[i] = (hips @ co[i])[:3]
            dominant.append(None)
            continue
        m = sum(affines[b] * (w / total) for b, w in ws)
        out[i] = (m @ co[i])[:3]
        dominant.append(max(ws, key=lambda x: x[1])[0])
    obj.data.vertices.foreach_set("co", out.astype(np.float32).ravel())
    obj.data.update()
    return dominant


def smooth_join(objs, rest, body, centre, inner=0.09, outer=0.15, sigma=0.02):
    """Where two bones meet, skin weighted to one moves with it and skin beside it with the other: at
    the base of the neck, with the chest stood upright and the neck turned to Avaturn's, the front
    of the neck ends up 3 cm inside the chest, a fold that shows as a shelf under the collar. Around
    `centre` (in the rest pose), each vertex moves instead as the body round it does on average
    (Gaussian, `sigma`), fully within `inner` and easing off by `outer`. The same field moves the
    body and what it wears, so they stay together. rest: each object's vertex positions before."""
    c = np.array(centre)
    r_b = rest[body]
    now_b = np.array([tuple(v.co) for v in body.data.vertices])
    near = np.linalg.norm(r_b - c, axis=1) < outer + 3 * sigma
    idx = np.nonzero(near)[0]
    if len(idx) < 10:
        return 0
    kd = KDTree(len(idx))
    for i in idx:
        kd.insert(r_b[i], int(i))
    kd.balance()
    disp_b = now_b - r_b
    moved = 0
    for o in objs:
        r_o = rest[o]
        now = np.array([tuple(v.co) for v in o.data.vertices])
        dist = np.linalg.norm(r_o - c, axis=1)
        for i in np.nonzero(dist < outer)[0]:
            got = kd.find_range(r_o[i], 3 * sigma)
            if not got:
                continue
            w = np.array([math.exp(-0.5 * (d / sigma) ** 2) for _, _, d in got])
            avg = (disp_b[[j for _, j, _ in got]] * w[:, None]).sum(0) / w.sum()
            t = min(1.0, max(0.0, (outer - dist[i]) / (outer - inner)))
            b = t * t * (3 - 2 * t)
            now[i] = now[i] + b * (avg - (now[i] - r_o[i]))
            moved += 1
        o.data.vertices.foreach_set("co", now.astype(np.float32).ravel())
        o.data.update()
    return moved


# ---------------------------------------------------------------- body shape from Avaturn's clothes

# Body parts measured together (their bones, the Avaturn piece that shows their shape, and how much
# room in metres per side that piece leaves around the body: a hoodie more than jeans). Avaturn's
# clothes are low-poly, so each part is sliced as a whole, along each of its bones.
# (bones, Avaturn piece, room between the body and that piece at each side). Avaturn's default top
# is a hoodie: the torso's room is by height (TORSO_EASE).
PARTS = {"torso": ({"Hips", "Spine", "Spine1", "Spine2"}, "top", 0.03)}
# Avaturn's clothes sit close on a lean, muscular build: the top rests on the chest, shoulder blades
# and lats and hangs from there. So the torso leaves little room at the chest and more where the
# cloth hangs clear of the body (the stomach, the waist): (sides, front, back) per bone. With 3 cm
# all round, the chest came out at about 82 cm round inside a hoodie of about 99 cm, a narrow, flat
# upper body, no wider than the waist.
TORSO_EASE = {"Spine2": (0.010, 0.006, 0.025), "Spine1": (0.018, 0.018, 0.025),
              "Spine": (0.028, 0.028, 0.03), "Hips": (0.03, 0.015, 0.03)}
for _side in ("Left", "Right"):
    PARTS[_side + " arm"] = ({_side + "Arm", _side + "ForeArm"}, "top", 0.006)
    PARTS[_side + " leg"] = ({_side + "UpLeg", _side + "Leg"}, "bottom", 0.006)
SAMPLES = (0.1, 0.3, 0.5, 0.7, 0.9)


def dominant_bones(obj, prefix=""):
    names = {g.index: g.name[len(prefix):] for g in obj.vertex_groups if g.name.startswith(prefix) and not g.name.startswith("fv_")}  # (not KEEP, HOLD)
    out = []
    for v in obj.data.vertices:
        best, bw = None, 0.0
        for g in v.groups:
            if g.group in names and g.weight > bw:
                best, bw = names[g.group], g.weight
        out.append(best)
    return out


def bone_frame(h, t):
    """Unit axis along the bone, and two across it: lateral (as near world X as possible) and front."""
    a = (t - h).normalized()
    ref = Vector((1, 0, 0)) if abs(a.x) < 0.8 else Vector((0, 0, 1))
    lat = (ref - a * a.dot(ref)).normalized()
    return a, lat, a.cross(lat)


def slices(co, idx, h, t):
    """Cross-sections of some vertices (indices) around a bone at SAMPLES along it: (lat lo, lat hi,
    front lo, front hi), or None where there are too few."""
    if len(idx) < 6:
        return [None] * len(SAMPLES)
    a, lat, fr = (np.array(x) for x in bone_frame(h, t))
    length = (t - h).length
    rel = co[list(idx)] - np.array(h)
    ax, pl, pf = rel @ a, rel @ lat, rel @ fr
    out = []
    for s in SAMPLES:
        m = np.abs(ax - s * length) < max(0.015, 0.12 * length)
        if m.sum() < 6:
            out.append(None)
            continue
        out.append((np.percentile(pl[m], 4), np.percentile(pl[m], 96), np.percentile(pf[m], 4), np.percentile(pf[m], 96)))
    return out


def shape_profiles(ruler, ruler_dom, parts, bones, bare=None):
    """Per bone, how to reshape the hidden body across that bone (width and depth scale, and a shift)
    at SAMPLES along it, so that it fits inside the Avaturn clothes with their room to spare: the
    shape the user gave their avatar on Avaturn. ruler: an uncut copy of the hidden body. bare: the
    user's own body (load_bare), if given: every part is fitted to it, with no room."""
    if bare is not None:
        parts = {"skin": bare}
    body_only = set(MA.group_indices(ruler, "body")) if "body" in ruler.vertex_groups else None
    rco = np.array([tuple(v.co) for v in ruler.data.vertices])
    cache = {}
    prof = {}
    for part, (bone_set, piece, ease) in PARTS.items():
        if bare is not None:
            piece, ease = "skin", 0.0
        if piece not in parts:
            continue
        if piece not in cache:
            obj = parts[piece]
            co = np.array([tuple(v.co) for v in obj.data.vertices])
            hood = set()
            if piece == "top":  # a hood bunched behind the neck says nothing about the back
                above = bones["Spine2"][0].z + 0.1
                for comp in islands(obj):
                    if min(co[i][2] for i in comp) > above:
                        hood.update(comp)
            cache[piece] = (co, dominant_bones(obj), hood)
        co, dom, hood = cache[piece]
        outer_idx = [i for i, b in enumerate(dom) if b in bone_set and i not in hood]
        inner_idx = [i for i, b in enumerate(ruler_dom) if b in bone_set and (body_only is None or i in body_only)]
        for bone in bone_set:
            if bone not in bones:
                continue
            h, t, _ = bones[bone]
            rows = []
            for x, y in zip(slices(co, outer_idx, h, t), slices(rco, inner_idx, h, t)):
                if x is None or y is None:
                    rows.append(None)
                    continue
                lo = 0.92 if part.endswith("arm") else 0.8  # a sleeve narrower than the wrist lets the hand through
                side_e, front_e, back_e = TORSO_EASE[bone] if part == "torso" and bare is None else (ease, ease, ease)
                sx = float(np.clip((x[1] - x[0] - 2 * side_e) / max(1e-3, y[1] - y[0]), lo, 1.3))
                cl = float(np.clip((x[0] + x[1] - y[0] - y[1]) / 2, -0.02, 0.02))
                if part == "torso":
                    # The two skeletons put the spine at different depths in the body (MakeHuman's
                    # near the back, Avaturn's mid-way), so the warped body sits up to 5 cm forward
                    # of the top at the chest. Each slice is fitted front and back: its front just
                    # inside the top's front, its back inside the top's back (TORSO_EASE).
                    # Fitting the front alone either bent the torso into an S (the chest out over
                    # a pulled-in waist, a bust, and the lower back pushed out) or squashed it.
                    if bone_frame(h, t)[2].y > 0:  # the frame's "front" axis points backwards
                        f, b, ft, bt = y[2], y[3], x[2] + front_e, x[3] - back_e
                    else:
                        f, b, ft, bt = y[3], y[2], x[3] - front_e, x[2] + back_e
                    sy = float(np.clip((bt - ft) / (b - f) if abs(b - f) > 1e-3 else 1.0, 0.85, 1.25))
                    cf = float(np.clip((ft + bt) / 2 - (f + b) / 2 * sy, -0.08, 0.08))
                else:
                    sy = float(np.clip((x[3] - x[2] - 2 * ease) / max(1e-3, y[3] - y[2]), lo, 1.3))
                    cf = float(np.clip((x[2] + x[3] - y[2] - y[3]) / 2, -0.02, 0.02))
                rows.append((sx, sy, cl, cf))
            known = [i for i, r in enumerate(rows) if r is not None]
            if not known:
                continue
            rows = [rows[i] if rows[i] is not None else rows[min(known, key=lambda k: abs(k - i))] for i in range(len(rows))]
            rows = np.array(rows)
            # low-poly clothes make single slices noisy: smooth along the bone
            padded = np.vstack([rows[:1], rows, rows[-1:]])
            rows = 0.25 * padded[:-2] + 0.5 * padded[1:-1] + 0.25 * padded[2:]
            prof[bone] = (h, t, rows)
    # One slice of a low-poly hoodie says little on its own: the torso's fit is smoothed over its
    # height across all its bones (their frames all face the same way), so it doesn't ripple.
    torso = [b for b in PARTS["torso"][0] if b in prof]
    if torso:
        at = [(b, k, float(prof[b][0].z + (prof[b][1] - prof[b][0]).z * s)) for b in torso for k, s in enumerate(SAMPLES)]
        zs = np.array([z for _, _, z in at])
        vals = np.array([prof[b][2][k] for b, k, _ in at])
        smooth = {}
        for (b, k, z) in at:
            w = np.exp(-0.5 * ((zs - z) / 0.04) ** 2)
            smooth[(b, k)] = (vals * w[:, None]).sum(0) / w.sum()
        for b in torso:
            h, t, rows = prof[b]
            prof[b] = (h, t, np.array([smooth[(b, k)] for k in range(len(SAMPLES))]))
    # The top of the chest moves (to just inside the top's front) and the neck and collarbones above
    # it would not: a shelf where the skin passes from one bone to the next. They take the chest's
    # shift at their base, fading out along them (the neck before Avaturn's takes over).
    if "Spine2" in prof:
        h2, t2, rows2 = prof["Spine2"]
        _, lat2, fr2 = bone_frame(h2, t2)
        sx2, sy2, cl2, cf2 = (float(v) for v in rows2[-1])
        for bone, reach in (("Neck", 0.7), ("LeftShoulder", 1.0), ("RightShoulder", 1.0)):
            if bone not in bones or bone in prof:
                continue
            h, t, _ = bones[bone]
            _, lat, fr = bone_frame(h, t)
            rel = h - h2  # the chest's move where this bone starts
            shift = lat2 * (rel.dot(lat2) * (sx2 - 1) + cl2) + fr2 * (rel.dot(fr2) * (sy2 - 1) + cf2)
            rows = []
            for s in SAMPLES:
                f = min(1.0, max(0.0, 1.0 - (s - SAMPLES[0]) / reach))
                f = f * f * (3 - 2 * f)
                rows.append((1.0, 1.0, shift.dot(lat) * f, shift.dot(fr) * f))
            prof[bone] = (h, t, np.array(rows))
    return prof


def limb(bone):
    """Which limb a bone belongs to: the torso (with the neck and shoulders), the head, an arm or a leg."""
    if bone is None:
        return None
    for side in ("Left", "Right"):
        if bone.startswith(side) and any(k in bone for k in ("Arm", "Hand")):
            return side + " arm"
        if bone.startswith(side) and any(k in bone for k in ("Leg", "Foot", "Toe")):
            return side + " leg"
    return "head" if bone in ("Head", "HeadTop_End") or bone.startswith("Head") else "torso"


def onto_skin(body, clothes, skin, reach=0.08, smooth=3, k=6):
    """Carry the hidden body, and the new clothes with it, onto the user's own body: each of the
    hidden body's points goes to the nearest point of the same limb on `skin` (an arm's inside never
    to the torso beside it), the moves smoothed over the mesh `smooth` times; each garment point moves
    as the `k` nearest body points of its own limb do, so it keeps the room it was made with over the
    real body (or, better, as the body right under it does, along the cloth's inward normal).
    Returns the median and largest move of the body, in metres."""
    sdom = dominant_bones(skin)
    trees = {}
    for lb in {limb(b) for b in sdom}:
        faces = [tuple(q.vertices) for q in skin.data.polygons if limb(sdom[q.vertices[0]]) == lb]
        if faces:
            trees[lb] = BVHTree.FromPolygons([v.co.copy() for v in skin.data.vertices], faces)
    bdom = [limb(b) for b in dominant_bones(body, PREFIX)]
    co = np.array([tuple(v.co) for v in body.data.vertices])
    disp = np.zeros_like(co)
    for i, v in enumerate(body.data.vertices):
        t = trees.get(bdom[i])
        if t is None:
            continue
        hit = t.find_nearest(v.co, reach)[0]
        if hit is not None:
            disp[i] = np.array(hit) - co[i]
    nbr = [[] for _ in range(len(co))]
    for e in body.data.edges:
        a_, b_ = e.vertices
        if bdom[a_] == bdom[b_]:
            nbr[a_].append(b_)
            nbr[b_].append(a_)
    for _ in range(smooth):
        disp = np.array([0.5 * disp[i] + 0.5 * disp[n].mean(0) if n else disp[i] for i, n in enumerate(nbr)])
    kds = {}
    for lb in set(bdom):
        idx = [i for i, b in enumerate(bdom) if b == lb]
        kd = KDTree(len(idx))
        for j, i in enumerate(idx):
            kd.insert(co[i], j)
        kd.balance()
        kds[lb] = (kd, np.array(idx))
    polys = [tuple(q.vertices) for q in body.data.polygons]
    btree = BVHTree.FromPolygons([Vector(c) for c in co], polys)
    for o in clothes:
        gdom = [limb(b) for b in dominant_bones(o, PREFIX)]
        gn = [Vector() for _ in o.data.vertices]
        for q in o.data.polygons:
            for i in q.vertices:
                gn[i] += q.normal * q.area
        moves = []
        for v, lb, n in zip(o.data.vertices, gdom, gn):
            m = None
            n = n.normalized() if n.length > 1e-9 else n
            if n.z > 0.5:  # cloth facing up rests on the body right under it (a shoulder's top under a
                # T-shirt's neckline corner, not the neck beside it); a collar or lapel stays with its neighbours
                hit, _, fi, dist = btree.ray_cast(v.co + n * 0.002, -n, 0.03)
                if hit is not None and bdom[polys[fi][0]] == (lb or "torso"):
                    ids = list(polys[fi])
                    w = np.array([1.0 / ((Vector(co[i]) - hit).length + 1e-4) for i in ids])
                    m = (disp[ids] * w[:, None]).sum(0) / w.sum()
            if m is None:
                kd, idx = kds[lb if lb in kds else "torso"]
                near = kd.find_n(v.co, k)
                w = np.array([1.0 / (d + 0.005) ** 2 for _, _, d in near])
                m = (disp[idx[[j for _, j, _ in near]]] * w[:, None]).sum(0) / w.sum()
            moves.append(m)
        for v, m in zip(o.data.vertices, moves):
            v.co += Vector(m)
        o.data.update()
    for v, d in zip(body.data.vertices, disp):
        v.co += Vector(d)
    body.data.update()
    n = np.linalg.norm(disp, axis=1)
    return [round(float(np.median(n)), 4), round(float(n.max()), 4)]


def make_collar(top, skin, neck, head, gap_deg=20.0, off=0.006, n=64):
    """A shirt's collar, made round the user's own neck: a band (the stand) 3 cm high from where the
    neck comes out of the shoulders, round the back to the throat, where it stays open (`gap_deg`
    either side of the front), and over it the turned-down fall, its points lying down on the chest.
    MakeHuman's shirt collars, carried onto the user's neck, came out pressed flat and hardly
    showed; the shirt's own collar above the stand's foot goes. skin: the body's points (all of
    them: before what the shirt covers is cut away). Joined to the shirt, with a patch of its
    texture. Returns the number of the shirt's faces it replaced."""
    def out(theta):  # outward, round the neck: theta 0 at the front (-Y), positive to the user's left (+X)
        return Vector((math.sin(theta), -math.cos(theta), 0.0))

    def axis(z):  # the neck's axis (it leans forward), from the neck joint up to the head's
        t = (z - neck.z) / max(head.z - neck.z, 1e-3)
        return Vector((neck.x + (head.x - neck.x) * t, neck.y + (head.y - neck.y) * t, z))

    near = []  # the skin round the neck: (angle, height, distance from the axis)
    for c in skin:
        if neck.z - 0.09 < c.z < head.z:
            q = axis(c.z)
            r = math.hypot(c.x - q.x, c.y - q.y)
            if r < 0.16:
                near.append((math.atan2(c.x - q.x, -(c.y - q.y)), c.z, r))
    near = np.array(near) if near else np.zeros((0, 3))

    def radius(theta, z):  # the skin's distance from the neck's axis there: the nearest of the skin
        # thereabouts (rays met holes in the mesh and went on to the shoulders)
        da = np.abs((near[:, 0] - theta + math.pi) % (2 * math.pi) - math.pi)
        for wa, wz in ((0.2, 0.006), (0.35, 0.012), (0.6, 0.025)):
            r = near[(da < wa) & (np.abs(near[:, 1] - z) < wz), 2]
            if len(r) >= 3:
                return float(np.median(r))
        return 0.06

    def junction(theta):  # where the neck comes out of the shoulders (the skin there flares out);
        # at the back, where it hardly flares, at least a little above the neck joint, and at the
        # throat no lower than the hollow under it
        c = math.cos(theta)
        least = neck.z + 0.025 - 0.06 * ((1 + c) / 2) ** 2
        top_z = neck.z + 0.07
        ref = radius(theta, top_z)
        z = top_z
        while z > neck.z - 0.06 and radius(theta, z - 0.004) < ref * 1.25 + 0.008:
            z -= 0.004
        return max(z, least)

    def smoothed(a, passes=4):  # round the neck, and open at the throat
        a = np.array(a, dtype=float)
        for _ in range(passes):
            a[1:-1] = 0.25 * a[:-2] + 0.5 * a[1:-1] + 0.25 * a[2:]
        return a

    g = math.radians(gap_deg)
    thetas = [(g + (2 * math.pi - 2 * g) * k / n + math.pi) % (2 * math.pi) - math.pi for k in range(n + 1)]
    feet = smoothed([junction(t) for t in thetas])

    def foot(theta):  # the collar's foot round the neck, at any angle
        u = (theta - g) % (2 * math.pi) / (2 * math.pi - 2 * g) * n
        return float(np.interp(min(max(u, 0), n), np.arange(n + 1), feet))

    tall = 0.03  # the stand's height
    r_foot = smoothed([radius(t, z) for t, z in zip(thetas, feet)])
    r_top = smoothed([radius(t, z + tall) for t, z in zip(thetas, feet)])
    rows = [[], [], [], []]  # the stand's foot, its top, the fold, the fall's lower edge
    reach_r = []  # how far out from the neck's axis the fall reaches, round it
    for theta, zb, rb, rt in zip(thetas, feet, r_foot, r_top):
        rb = min(rb, rt + 0.012)  # (not out over the shoulder's flare)
        zt = zb + tall
        tip = math.exp(-((abs(theta) - g) / 0.45) ** 2)  # 1 at the front ends: the collar's points
        zf = zb - 0.012 - 0.05 * tip  # (its points lie down on the chest, towards the buttons)
        spread = theta - math.copysign(math.radians(6) * tip, theta)
        rows[0].append(axis(zb) + out(theta) * (rb + off))
        rows[1].append(axis(zt) + out(theta) * (rt + off))
        rows[2].append(axis(zt + 0.004) + out(theta) * (rt + off + 0.006))
        lie = min(max(rb, radius(spread, zf)), rb + 0.018)  # (on the shoulder's flare, not out in wings)
        rows[3].append(axis(zf) + out(spread) * (lie + off + 0.012 + 0.006 * tip))
        reach_r.append(lie + off + 0.012)

    def covers(theta):  # the fall's reach at any angle
        u = (theta - g) % (2 * math.pi) / (2 * math.pi - 2 * g) * n
        return float(np.interp(min(max(u, 0), n), np.arange(n + 1), reach_r))

    # the shirt's own collar (and what of its front stood above the collar's foot) goes, but no
    # further out than the new collar's fall covers: on the sloping shoulders the cut ran on past it,
    # its ragged edge showing (with skin in its gaps)
    co = [v.co for v in top.data.vertices]
    doomed = []
    for i, v in enumerate(co):
        a = axis(v.z)
        r = math.hypot(v.x - a.x, v.y - a.y)
        if r > 0.12:
            continue
        theta = math.atan2(v.x - a.x, -(v.y - a.y))
        if v.z > foot(theta) - 0.006 and r < min(radius(theta, v.z) + 0.035, covers(theta) - 0.004):
            doomed.append(i)
    doomed = set(doomed)  # (a face with most of its corners in it: an edge under the collar's fall,
    # neither the old collar's scraps poking out nor holes beside it)
    bm = bmesh.new()
    bm.from_mesh(top.data)
    faces = [f for f in bm.faces if 2 * sum(v.index in doomed for v in f.verts) > len(f.verts)]
    replaced = len(faces)
    bmesh.ops.delete(bm, geom=faces, context="FACES_ONLY")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    bm.to_mesh(top.data)
    bm.free()

    # (its cloth: a small patch of the shirt's texture, from its chest, not each point's nearest
    # point of the shirt, which fell on other pieces of the texture in blotches)
    uv_name = top.data.uv_layers.active.name if top.data.uv_layers.active else None
    patch = Vector((0.5, 0.5))
    if uv_name:
        chest = Vector((neck.x, neck.y - 0.12, neck.z - 0.15))
        best = min(top.data.polygons, key=lambda q: (q.center - chest).length)
        patch = top.data.uv_layers[uv_name].data[best.loop_indices[0]].uv.copy()
    bm = bmesh.new()
    vs = [[bm.verts.new(p) for p in row] for row in rows]
    uv = bm.loops.layers.uv.new(uv_name) if uv_name else None
    for a_, b_ in ((0, 1), (1, 2), (2, 3)):
        for k in range(n):
            f = bm.faces.new((vs[a_][k], vs[a_][k + 1], vs[b_][k + 1], vs[b_][k]))
            if uv is not None:
                for loop, (du, dv) in zip(f.loops, ((k, a_), (k + 1, a_), (k + 1, b_), (k, b_))):
                    loop[uv].uv = patch + Vector((0.03 * du / n, 0.004 * dv))
    bm.normal_update()
    mesh = bpy.data.meshes.new("collar")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("collar", mesh)
    bpy.context.scene.collection.objects.link(obj)
    for poly in mesh.polygons:  # facing out, away from the neck
        mid = poly.center
        a = axis(mid.z)
        if poly.normal.dot(Vector((mid.x - a.x, mid.y - a.y, 0.0))) < 0:
            poly.flip()
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    top.select_set(True)
    bpy.context.view_layer.objects.active = top
    bpy.ops.object.join()
    return replaced


def lower_shoulders(body, clothes, top, bones, ease=0.01, gap=0.006, fade=0.10, step=0.01, most=0.025, neck_r=0.085):
    """MakeHuman's shoulders sit square and high, and its clothes higher still (a suit's shoulders),
    where Avaturn's top shows the user's sloping down to the arm. Seen from above, column by column:
    the new top's upper surface goes down to `ease` under the Avaturn top's, and the body's to `gap`
    under that, each fading out over `fade` below its surface (the chest and armpits stay). The neck,
    and the hood bunched behind it, are left alone (there Avaturn's top is the higher anyway).
    clothes: the new garments over the shoulders. Returns the largest drops (garment, body) in metres."""
    def tree_of(o):
        return BVHTree.FromPolygons([v.co.copy() for v in o.data.vertices], [tuple(q.vertices) for q in o.data.polygons])

    floor = bones["Spine2"][0].z + 0.08
    ceiling = bones["Head"][0].z - 0.02
    neck = bones["Neck"][0]
    down = Vector((0, 0, -1))
    xs = np.arange(-0.30, 0.3001, step)
    ys = np.arange(-0.14, 0.1401, step)

    def heights(tree):
        g = np.full((len(xs), len(ys)), np.nan)
        for a_, x in enumerate(xs):
            for b_, y in enumerate(ys):
                if math.hypot(x - neck.x, y - neck.y) < neck_r:
                    continue  # the neck
                h = tree.ray_cast(Vector((x, y, 2.5)), down, 2.0)[0]
                if h is not None and floor < h.z < ceiling:
                    g[a_, b_] = h.z
        return g

    def smooth(g):
        p_ = np.pad(g, 1, mode="edge")
        return np.minimum(0.0, (p_[1:-1, 1:-1] * 4 + p_[:-2, 1:-1] + p_[2:, 1:-1] + p_[1:-1, :-2] + p_[1:-1, 2:]) / 8)

    h_top = heights(tree_of(top))
    h_body = heights(tree_of(body))
    h_cl = np.full_like(h_top, np.nan)
    for o in clothes:
        h_cl = np.fmax(h_cl, heights(tree_of(o)))
    dz_cl = smooth(np.nan_to_num(np.clip(h_top - ease - h_cl, -most, 0.0)))
    cl_after = np.where(np.isnan(h_cl), h_top - ease, h_cl + dz_cl)
    dz_body = smooth(np.nan_to_num(np.clip(cl_after - gap - h_body, -most, 0.0)))

    def at(grid, c):
        fx = float(np.clip((c.x - xs[0]) / step, 0, len(xs) - 1.001))
        fy = float(np.clip((c.y - ys[0]) / step, 0, len(ys) - 1.001))
        i0, j0 = int(fx), int(fy)
        u, w = fx - i0, fy - j0
        return (grid[i0, j0] * (1 - u) * (1 - w) + grid[i0 + 1, j0] * u * (1 - w)
                + grid[i0, j0 + 1] * (1 - u) * w + grid[i0 + 1, j0 + 1] * u * w)

    for objs, dz, surf in (([body], dz_body, h_body), (clothes, dz_cl, h_cl)):
        surf = np.nan_to_num(surf, nan=-1.0)
        for o in objs:
            for v in o.data.vertices:
                d, top_z = at(dz, v.co), at(surf, v.co)
                if d >= -1e-4 or top_z < 0:
                    continue
                t = min(1.0, max(0.0, 1.0 - (top_z - v.co.z) / fade))
                v.co.z += d * t * t * (3 - 2 * t)
            o.data.update()
    return [round(-float(dz_cl.min()), 3), round(-float(dz_body.min()), 3)]


def reshape(obj, prof, prefix):
    """Move obj's vertices by the shape profiles, blended by their bone weights (like skinning)."""
    names = {g.index: g.name[len(prefix):] for g in obj.vertex_groups if g.name.startswith(prefix)}
    frames = {b: (h, (t - h).length, *bone_frame(h, t), rows) for b, (h, t, rows) in prof.items()}
    moved = 0
    for v in obj.data.vertices:
        ws = [(names[g.group], g.weight) for g in v.groups if g.group in names]
        total = sum(w for _, w in ws)
        if total <= 1e-6:
            continue
        disp = Vector()
        for b, w in ws:
            if b not in frames:
                continue
            h, length, a, lat, fr, rows = frames[b]
            rel = v.co - h
            t = min(1.0, max(0.0, rel.dot(a) / length))
            sx, sy, cl, cf = (float(np.interp(t, SAMPLES, rows[:, k])) for k in range(4))
            ol, of = rel.dot(lat), rel.dot(fr)
            disp += (lat * (ol * (sx - 1) + cl) + fr * (of * (sy - 1) + cf)) * (w / total)
        if disp.length > 1e-6:
            v.co += disp
            moved += 1
    obj.data.update()
    return moved


# ---------------------------------------------------------------- Avaturn model


def load_avaturn(path, angle_deg):
    """Import the Avaturn export, lower its arms, freeze it. Returns its pieces ("head" island with
    the neck, "hands", "feet", "hair", "top", "bottom", "shoes"; any may be missing) and joints."""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    new = [o for o in bpy.data.objects if o not in before]
    rig = next((o for o in new if o.type == "ARMATURE"), None)
    if rig is None or "LeftArm" not in rig.pose.bones:
        raise RuntimeError("the Avaturn file has no Avaturn skeleton")
    at_rest(rig)
    stand(rig, "", angle_deg)
    bones = joints(rig)
    meshes = [o for o in new if o.type == "MESH" and o.parent == rig]
    freeze(meshes)
    for o in new:
        if o not in meshes:
            bpy.data.objects.remove(o, do_unlink=True)
    apply_transforms(meshes)
    by = {o.name.split(".")[0]: o for o in meshes}
    no_metal(meshes)

    parts = {}
    body = by.get("avaturn_body")
    if body is None:
        raise RuntimeError("the Avaturn file has no body mesh")
    # Skin pieces: the one at the head, the hands, the feet; specks elsewhere go.
    targets = {"head": [bones["Head"][0]], "hands": [bones["LeftHand"][0], bones["RightHand"][0]],
               "feet": [bones["LeftFoot"][0], bones["RightFoot"][0]]}
    groups = {k: [] for k in targets}
    co = [v.co for v in body.data.vertices]
    for comp in islands(body):
        c = sum((co[i] for i in comp), Vector()) / len(comp)
        k, dist = min(((k, min((c - p).length for p in ps)) for k, ps in targets.items()), key=lambda x: x[1])
        # (a hand's centroid is about 10 cm from its wrist; a speck Avaturn leaves in front of the
        # stomach, 28 cm from one, poked out through a close-fitting top)
        if dist < (0.3 if k == "head" else 0.2):
            groups[k] += comp
    for k, keep in groups.items():
        if keep:
            parts[k] = split_off(body, keep, k)
    bpy.data.objects.remove(body, do_unlink=True)

    # The outfit is one mesh of separate panels. Panels reaching down the thighs are the bottom;
    # panels reaching up the chest are the top. A band at the waist belongs to the top if it sits
    # outside the bottom (a hoodie's ribbed hem), to the bottom if it doesn't (a waistband).
    look = next((o for n, o in by.items() if n.startswith("avaturn_look")), None)
    if look is not None:
        hips_z = bones["Hips"][0].z
        thigh_z = (hips_z + bones["LeftLeg"][0].z) / 2
        lco = [v.co for v in look.data.vertices]
        comps = islands(look)
        legs = [c for c in comps if min(lco[i].z for i in c) < thigh_z]
        top, bottom, bands = [], [], []
        for comp in comps:
            if comp in legs:
                bottom.extend(comp)
            elif max(lco[i].z for i in comp) > hips_z + 0.1 or not legs:
                top.extend(comp)
            else:
                bands.append(comp)
        if bands:
            leg_faces = [tuple(q.vertices) for q in look.data.polygons if q.vertices[0] in set(bottom)]
            tree = BVHTree.FromPolygons([c.copy() for c in lco], leg_faces) if leg_faces else None
            for comp in bands:
                out = []
                for i in comp:
                    hit, nrm, _, _ = tree.find_nearest(lco[i], 0.1) if tree else (None, None, None, None)
                    if hit is not None:
                        out.append((lco[i] - hit).dot(nrm))
                (top if out and float(np.median(out)) > 0.004 else bottom).extend(comp)
        if top:
            parts["top"] = split_off(look, top, "top")
        if bottom:
            parts["bottom"] = split_off(look, bottom, "bottom")
        bpy.data.objects.remove(look, do_unlink=True)
    for n, o in by.items():
        if n.startswith("avaturn_hair"):
            o.name = "hair"
            parts["hair"] = o
        elif n.startswith("avaturn_shoes"):
            o.name = "shoes"
            parts["shoes"] = o
    return parts, bones


def load_bare(path, angle_deg):
    """The user's whole body from an Avaturn export with no clothes (head, neck, hands and feet are
    the very points of the dressed export's skin, with its UVs; under the clothes, the body Avaturn's
    clothes were made on), posed like the dressed avatar. Returns the mesh, named "skin"."""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    new = [o for o in bpy.data.objects if o not in before]
    rig = next((o for o in new if o.type == "ARMATURE"), None)
    body = next((o for o in new if o.type == "MESH" and o.name.startswith("avaturn_body")), None)
    if rig is None or body is None or "LeftArm" not in rig.pose.bones:
        raise RuntimeError("the Avaturn body file has no Avaturn skeleton and body")
    at_rest(rig)
    stand(rig, "", angle_deg)
    wrists = [joints(rig)[s_ + "Hand"][0] for s_ in ("Left", "Right")]
    freeze([body])
    for o in new:
        if o is not body:
            bpy.data.objects.remove(o, do_unlink=True)
    apply_transforms([body])
    no_metal([body])
    body.name = "skin"
    # The neck, the hands and the wrists show (above a collar, out of a cuff): tucked under the cloth
    # where it covers them, never cut away (cut, they showed jagged edges and the inside of the head).
    dom = dominant_bones(body)
    neckish = {g.index for g in body.vertex_groups if g.name.startswith(("Head", "Neck"))}
    # (the foot of the neck is mostly the chest's in Avaturn's weights: any share of the neck's counts)
    keep = [v.index for v, b in zip(body.data.vertices, dom) if b and (
        sum(g.weight for g in v.groups if g.group in neckish) > 0.05 or "Hand" in b
        or ("ForeArm" in b and min((v.co - w).length for w in wrists) < 0.06))]
    body.vertex_groups.new(name=KEEP).add(keep, 1.0, "REPLACE")
    # (tucked in just inside a cuff, the forearm folded into a ridge round the wrist; cut away
    # further up, it's under the sleeve, which sits clear of the arm)
    hold = keep + [v.index for v, b in zip(body.data.vertices, dom) if b and "ForeArm" in b
                   and min((v.co - w).length for w in wrists) < 0.12]
    body.vertex_groups.new(name=HOLD).add(hold, 1.0, "REPLACE")
    return body


def idle_clip(path):
    """Avaturn's idle (breathing, a slight sway): each sampled frame's bone poses, each relative to the
    clip's first frame, so the motion plays on top of whatever pose the avatar stands in. None if the
    file has no animation."""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    new = [o for o in bpy.data.objects if o not in before]
    src = next((o for o in new if o.type == "ARMATURE"), None)
    act = src.animation_data.action if src is not None and src.animation_data else None
    frames = []
    if act is not None:
        sc = bpy.context.scene
        unit = src.matrix_world.to_scale()[0]
        start, end = act.frame_range
        sc.frame_set(int(end) + 5)  # (a frame_set to the frame already shown evaluates nothing)
        for f in range(math.ceil(start), math.floor(end) + 1):
            sc.frame_set(f)
            frames.append({b.name: b.matrix_basis.copy() for b in src.pose.bones})
        first = dict(frames[0])
        for f in frames:
            for n, m in f.items():
                d = first[n].inverted() @ m
                d.translation *= unit
                f[n] = d
        sc.frame_set(1)
        bpy.data.actions.remove(act)  # (left, it went into the file too, made for the T-pose)
    for o in new:
        bpy.data.objects.remove(o, do_unlink=True)
    return frames or None


RELAXED = {  # (degrees) arms and hands at ease, not held straight: the elbow a little bent forward,
    # the wrist and fingers curled a little toward the palm (the little finger most, as a hand hangs)
    "ForeArm": 14, "Hand": 6,
    "HandIndex1": 12, "HandIndex2": 22, "HandIndex3": 14,
    "HandMiddle1": 15, "HandMiddle2": 25, "HandMiddle3": 15,
    "HandRing1": 18, "HandRing2": 28, "HandRing3": 16,
    "HandPinky1": 22, "HandPinky2": 30, "HandPinky3": 16,
    "HandThumb1": 22, "HandThumb2": 8, "HandThumb3": 10}


def relaxed(rig):
    """Each arm and hand bone's turn (in its own space, as matrix_basis takes it) to RELAXED, from
    how it stands at rest: an elbow bends toward the front (-y), a thumb in toward its index finger
    (standing out to the front, the hand looked to be holding something), the rest toward the palm
    (toward the body: a hand hangs with its palm to the thigh)."""
    out = {}
    hips = rig.data.bones.get("Hips")
    mid_x = hips.head_local.x if hips else 0.0
    for b in rig.data.bones:
        for side in ("Left", "Right"):
            part = b.name[len(side):] if b.name.startswith(side) else None
            if part not in RELAXED:
                continue
            d = (b.tail_local - b.head_local).normalized()
            toward = Vector((mid_x - b.head_local.x, 0, 0)).normalized()
            if part == "ForeArm":
                toward = Vector((0, -1, 0))
            elif part.startswith("HandThumb"):
                index = rig.data.bones.get(side + "HandIndex1")
                if index is None:
                    continue
                toward = (index.tail_local - b.head_local).normalized()
            axis = d.cross(toward)
            if axis.length < 1e-4:
                continue
            r = Matrix.Rotation(math.radians(RELAXED[part]), 3, axis.normalized())
            rest = b.matrix_local.to_3x3()
            out[b.name] = (rest.inverted() @ r @ rest).to_4x4()
    return out


def animate(rig_path, clip, angle_deg):
    """Skin every mesh to Avaturn's skeleton, standing as the meshes were built (that pose becomes the
    rest), and key the idle clip on it. Garments' MakeHuman groups ("mixamorig:Spine") are the same
    bones; a point with no bone's weight takes its nearest weighted point's. Returns the frame count."""
    for o in [o for o in bpy.data.objects if any(c.name == "glTF_not_exported" for c in o.users_collection)]:
        bpy.data.objects.remove(o, do_unlink=True)  # the importer's bone shapes
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=rig_path)
    new = [o for o in bpy.data.objects if o not in before]
    rig = next(o for o in new if o.type == "ARMATURE")
    for b in rig.pose.bones:
        b.custom_shape = None
    for o in new:
        if o is not rig:
            bpy.data.objects.remove(o, do_unlink=True)
    rig.parent = None
    at_rest(rig)
    apply_transforms([rig])
    stand(rig, "", angle_deg)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="POSE")
    bpy.ops.pose.armature_apply(selected=False)
    bpy.ops.object.mode_set(mode="OBJECT")
    rig.name = "avatar_rig"
    names = {b.name for b in rig.data.bones}

    weights = {}
    for o in meshes:
        for g in o.vertex_groups:
            if g.name.startswith(PREFIX) and g.name[len(PREFIX):] not in o.vertex_groups:
                g.name = g.name[len(PREFIX):]
        ids = {g.index: g.name for g in o.vertex_groups if g.name in names}
        weights[o] = [{ids[x.group]: x.weight for x in v.groups if x.group in ids and x.weight > 0}
                      for v in o.data.vertices]
    pts = [(o.matrix_world @ v.co, w) for o in meshes for v, w in zip(o.data.vertices, weights[o]) if w]
    kd = KDTree(len(pts))
    for i, (c, _) in enumerate(pts):
        kd.insert(c, i)
    kd.balance()
    for o in meshes:
        for v, w in zip(o.data.vertices, weights[o]):
            if not w:
                for n, x in pts[kd.find(o.matrix_world @ v.co)[1]][1].items():
                    g = o.vertex_groups.get(n) or o.vertex_groups.new(name=n)
                    g.add([v.index], x, "REPLACE")
        mw = o.matrix_world.copy()
        o.parent = rig
        o.matrix_world = mw
        o.modifiers.new("skeleton", "ARMATURE").object = rig

    rig.animation_data_create().action = bpy.data.actions.new("idle")
    ease = relaxed(rig)
    for f, pose in enumerate(clip, start=1):
        for b in rig.pose.bones:
            d = pose.get(b.name)
            if d is None and b.name not in ease:
                continue
            b.rotation_mode = "QUATERNION"
            b.matrix_basis = ease.get(b.name, Matrix.Identity(4)) @ (d if d is not None else Matrix.Identity(4))
            b.keyframe_insert("rotation_quaternion", frame=f)
            if b.parent is None:
                b.keyframe_insert("location", frame=f)
    sc = bpy.context.scene
    sc.frame_start, sc.frame_end = 1, len(clip)
    sc.frame_set(1)
    return len(clip)


def colour_hex(obj, verts=None):
    c = MA._texture_colour(obj, verts if verts is not None else range(len(obj.data.vertices)))
    return None if c is None else "#%02x%02x%02x" % tuple(int(round(float(x) * 255)) for x in np.clip(c, 0, 1))


# ---------------------------------------------------------------- joins


def neck_plane(face, head):
    """Avaturn's skin ends in a ragged edge where its clothes covered the rest: high under the chin
    at the front, low at the back. A tilted plane just above that edge: (point, normal)."""
    links = {}
    uses = {}
    for poly in face.data.polygons:
        for key in poly.edge_keys:
            uses[key] = uses.get(key, 0) + 1
    for (i, j), n in uses.items():
        if n == 1:
            links.setdefault(i, []).append(j)
            links.setdefault(j, []).append(i)
    loops, seen = [], set()
    for start in links:
        if start in seen:
            continue
        comp, todo = [], [start]
        seen.add(start)
        while todo:
            i = todo.pop()
            comp.append(face.data.vertices[i].co.copy())
            for j in links[i]:
                if j not in seen:
                    seen.add(j)
                    todo.append(j)
        loops.append(comp)
    near = [c for c in loops if len(c) >= 8 and head.z - 0.4 < sum(p.z for p in c) / len(c) < head.z + 0.05]
    if not near:
        raise RuntimeError("could not find where the Avaturn neck ends")
    collar = min(near, key=lambda c: sum(p.z for p in c) / len(c))  # lowest: not the mouth or eyes
    yc = sum(c.y for c in collar) / len(collar)
    front = [c for c in collar if c.y < yc]
    back = [c for c in collar if c.y >= yc]
    # Avaturn's skin texture turns pale in a band where its clothes used to cover it: at the front,
    # where the neck shows most, cut above that band.
    pf = Vector((0, sum(c.y for c in front) / len(front), max(c.z for c in front) + 0.02))
    pb = Vector((0, sum(c.y for c in back) / len(back), max(c.z for c in back) + 0.015))
    slope = (pf.z - pb.z) / (pf.y - pb.y) if abs(pf.y - pb.y) > 1e-3 else 0.0
    return pb, Vector((0, -slope, 1)).normalized()


def slice_off(obj, plane, normal, keep_above):
    b = bmesh.new()
    b.from_mesh(obj.data)
    geom = b.verts[:] + b.edges[:] + b.faces[:]
    bmesh.ops.bisect_plane(b, geom=geom, plane_co=plane, plane_no=normal,
                           clear_inner=keep_above, clear_outer=not keep_above)
    b.to_mesh(obj.data)
    b.free()
    obj.data.update()


def taper(body, verts, centre, axis, radius, band):
    """Scale body vertices around an axis toward `radius` near a seam: `verts` maps vertex index to
    its distance below the seam (0 at the seam, `band` where the taper starts). Returns the count."""
    axis = axis.normalized()
    rad = [((body.data.vertices[i].co - centre) - axis * (body.data.vertices[i].co - centre).dot(axis)).length
           for i, d in verts.items() if d < 0.012]
    if len(rad) < 6:
        return 0
    k = radius / max(1e-6, float(np.mean(rad)))
    for i, d in verts.items():
        t = 1.0 - min(1.0, d / band)
        w = t * t * (3 - 2 * t)
        v = body.data.vertices[i]
        rel = v.co - centre
        along = axis * rel.dot(axis)
        v.co = centre + along + (rel - along) * (1 + (k - 1) * w)
    body.data.update()
    return len(verts)


def neck_fade(r, inner=0.085, outer=0.13):
    """1 within `inner` of the neck's centre line, easing to 0 at `outer` (the shoulders)."""
    t = min(1.0, max(0.0, (outer - r) / (outer - inner)))
    return t * t * (3 - 2 * t)


def join_neck(face, body, head_joint):
    """Avaturn's head on the body: its neck cut on the plane, the body's neck kept to a little above
    it (inside Avaturn's, so the seam overlaps) and tapered to Avaturn's width and depth there."""
    plane, normal = neck_plane(face, head_joint)
    # The skin just above the cut is what the body's neck meets (higher up, the beard shadows it).
    band = [v for v in face.data.vertices if 0.0 < (v.co - plane).dot(normal) < 0.02 and abs(v.co.x - head_joint.x) < 0.1]
    yc = sum(v.co.y for v in band) / max(1, len(band))
    seam_colour = {side: colour_hex(face, [v.index for v in band if (v.co.y < yc) == (side == "front")])
                   for side in ("front", "back")}
    slice_off(face, plane, normal, keep_above=True)
    slice_off(body, plane + normal * 0.02, normal, keep_above=False)
    seam = [v.co for v in face.data.vertices if (v.co - plane).dot(normal) < 0.006]
    ring = [v.co for v in body.data.vertices if (v.co - plane).dot(normal) > -0.01
            and abs(v.co.x - head_joint.x) < 0.12]
    tapered = 0
    if len(seam) >= 8 and len(ring) >= 8:
        cx = sum(c.x for c in seam) / len(seam)
        cy = sum(c.y for c in seam) / len(seam)
        sx = 1.0 * (max(c.x for c in seam) - min(c.x for c in seam)) / max(1e-6, max(c.x for c in ring) - min(c.x for c in ring))
        sy = 1.0 * (max(c.y for c in seam) - min(c.y for c in seam)) / max(1e-6, max(c.y for c in ring) - min(c.y for c in ring))
        # Avaturn's neck is slimmer than MakeHuman's: hold its width for `hold` below the seam, so
        # the neck doesn't flare out right under the join, then ease back over `band`.
        hold, band = 0.03, 0.07
        for v in body.data.vertices:
            d = (v.co - plane).dot(normal)
            if d < -(hold + band):
                continue
            # only the neck: fade out across the base of the neck, so the shoulders don't tear
            fade = neck_fade(math.hypot(v.co.x - cx, v.co.y - cy))
            if fade <= 0:
                continue
            t = min(1.0, (d + hold + band) / band)
            w = t * t * (3 - 2 * t) * fade
            v.co.x = cx + (v.co.x - cx) * (1 + (sx - 1) * w)
            v.co.y = cy + (v.co.y - cy) * (1 + (sy - 1) * w)
            tapered += 1
        body.data.update()
        # Width and depth alone leave a step of a few millimetres somewhere round the seam, which
        # shows as a line: match the radius in every direction round the neck, fully at the seam
        # (just inside Avaturn's skin above it), easing out over `ease` below.
        centre = Vector((cx, cy, 0))
        matched = match_ring(face, body, plane, normal, centre, ease=0.04)
    else:
        matched, centre = 0, Vector((head_joint.x, yc, 0))
    return {"neck_tapered": tapered, "neck_matched": matched,
            "seam_hex": seam_colour, "plane": (plane, normal, yc), "centre": centre}


def match_ring(face, body, plane, normal, centre, ease=0.04, bins=32, inset=0.0015):
    """Fit the body's neck to the rim of Avaturn's cut neck direction by direction (angle round
    the vertical through `centre`): the same radius at the cut, so the surfaces meet without a step;
    above it, where the body overlaps inside Avaturn's neck, `inset` inside it."""
    two_pi = 2 * math.pi
    ang = lambda c: math.atan2(c.y - centre.y, c.x - centre.x) % two_pi
    rad = lambda c: math.hypot(c.x - centre.x, c.y - centre.y)

    def profile(points):
        acc = [[] for _ in range(bins)]
        for c in points:
            acc[int(ang(c) / two_pi * bins) % bins].append(rad(c))
        have = [(k, float(np.mean(a))) for k, a in enumerate(acc) if a]
        if len(have) < bins // 3:
            return None
        out = []
        for k in range(bins):  # fill gaps by interpolating round the circle
            prev = max((h for h in have if h[0] <= k), key=lambda h: h[0], default=None) or (have[-1][0] - bins, have[-1][1])
            nxt = min((h for h in have if h[0] >= k), key=lambda h: h[0], default=None) or (have[0][0] + bins, have[0][1])
            span = nxt[0] - prev[0]
            out.append(prev[1] if span == 0 else prev[1] + (nxt[1] - prev[1]) * (k - prev[0]) / span)
        for _ in range(3):  # smooth: a dip at the throat would crease the body's whole neck
            out = [0.25 * out[k - 1] + 0.5 * out[k] + 0.25 * out[(k + 1) % bins] for k in range(bins)]
        return out

    def at(prof, c):
        x = ang(c) / two_pi * bins - 0.5
        k0 = int(math.floor(x))
        f = x - k0
        return prof[k0 % bins] * (1 - f) + prof[(k0 + 1) % bins] * f

    rim = profile([v.co for v in face.data.vertices if (v.co - plane).dot(normal) < 0.006])
    own = profile([v.co for v in body.data.vertices if -0.006 < (v.co - plane).dot(normal) < 0.008
                   and rad(v.co) < 0.12])
    if rim is None or own is None:
        return 0
    n = 0
    for v in body.data.vertices:
        d = (v.co - plane).dot(normal)
        r = rad(v.co)
        fade = neck_fade(r)
        if d < -ease or fade <= 0 or r < 1e-4:
            continue
        t = min(1.0, (d + ease) / ease)
        w = t * t * (3 - 2 * t) * fade
        k = at(rim, v.co) / max(1e-4, at(own, v.co))
        s = 1 + (k - 1) * w
        v.co.x = centre.x + (v.co.x - centre.x) * s
        v.co.y = centre.y + (v.co.y - centre.y) * s
        n += 1
    # Above the cut the body's neck overlaps inside Avaturn's, which curves in under the chin: keep
    # that overlap just inside it.
    tree = BVHTree.FromPolygons([v.co.copy() for v in face.data.vertices],
                                [tuple(q.vertices) for q in face.data.polygons])
    for v in body.data.vertices:
        if (v.co - plane).dot(normal) <= 0:
            continue
        hit, nrm, _, _ = tree.find_nearest(v.co, 0.03)
        if hit is not None and (v.co - hit).dot(nrm) > -inset:
            v.co = hit - nrm * inset
    body.data.update()
    # Shade alike across the seam: the body's normals near it turn to Avaturn's.
    kd = KDTree(len(face.data.vertices))
    for v in face.data.vertices:
        kd.insert(v.co, v.index)
    kd.balance()
    fn = [v.normal.copy() for v in face.data.vertices]
    normals = [v.normal.copy() for v in body.data.vertices]
    for v in body.data.vertices:
        d = (v.co - plane).dot(normal)
        if d < -0.02 or math.hypot(v.co.x - centre.x, v.co.y - centre.y) > 0.14:
            continue
        near = kd.find_n(v.co, 4)
        if not near or near[0][2] > 0.03:
            continue
        target = sum((fn[i] for _, i, _ in near), Vector()).normalized()
        t = min(1.0, (d + 0.02) / 0.02)
        w = t * t * (3 - 2 * t)
        normals[v.index] = normals[v.index].lerp(target, w).normalized()
    body.data.normals_split_custom_set_from_vertices(normals)
    return n


def join_wrists(hands, body, dominant, bones):
    """Avaturn's hands on the body's forearms: the body's hands go (a little past the wrist, inside
    Avaturn's), and its forearm narrows to Avaturn's wrist."""
    rim = rim_verts(hands)
    report = {}
    doomed = set()
    tapers, cuts = [], []
    for side in ("Left", "Right"):
        wrist = bones[side + "Hand"][0]
        axis = (wrist - bones[side + "ForeArm"][0]).normalized()  # toward the hand
        loop = [hands.data.vertices[i].co for i in rim if (hands.data.vertices[i].co - wrist).length < 0.12]
        if len(loop) < 6:
            continue
        centre = sum(loop, Vector()) / len(loop)
        radius = float(np.mean([((c - centre) - axis * (c - centre).dot(axis)).length for c in loop]))
        arm = {i for i, b in enumerate(dominant) if b and b.startswith(side) and ("ForeArm" in b or "Hand" in b)}
        near = {}
        for i in arm:
            d = (body.data.vertices[i].co - centre).dot(axis)
            if d > -0.07:
                near[i] = -d if d < 0 else 0.0
        tapers.append((near, centre, axis, radius))
        cuts.append((arm, centre + axis * 0.012, axis))
        report[side.lower() + "_wrist_r"] = round(radius, 4)
    for near, centre, axis, radius in tapers:  # before deleting: indices still valid
        taper(body, near, centre, axis, radius, 0.07)
    # A clean cut just inside Avaturn's hand: only through the forearm and hand, so the plane can't
    # touch the thigh beside them.
    removed = 0
    for arm, point, axis in cuts:
        b = bmesh.new()
        b.from_mesh(body.data)
        b.verts.ensure_lookup_table()
        faces = [f for f in b.faces if all(v.index in arm for v in f.verts)]
        geom = list({e for f in faces for e in f.edges}) + faces + list({v for f in faces for v in f.verts})
        before = len(b.verts)
        bmesh.ops.bisect_plane(b, geom=geom, plane_co=point, plane_no=axis, clear_outer=True)
        stray = [v for v in b.verts if (v.co - point).dot(axis) > 0.002 and not v.link_faces]
        bmesh.ops.delete(b, geom=stray, context="VERTS")
        removed += before - len(b.verts)
        b.to_mesh(body.data)
        b.free()
    body.data.update()
    report["hand_verts_removed"] = removed
    report["wrist_tucked"] = MA.tuck_body(body, hands, gap=0.002, reach=0.03)
    return report


def under_cloth(tree, co, n, reach, tilt=0.3, below=0.006):
    """Whether cloth lies over skin at `co` (normal n): most of five rays, along the normal and
    tilted about 17 degrees four ways, run into it. One ray alone slips out through a seam's gap.
    The rays start `below` the skin: skin lying right on the cloth would start them outside it."""
    up = Vector((0, 0, 1))
    t = n.cross(up)
    t = t.normalized() if t.length > 1e-3 else Vector((1, 0, 0))
    b = n.cross(t).normalized()
    hits = 0
    for d in (n, n + t * tilt, n - t * tilt, n + b * tilt, n - b * tilt):
        d = d.normalized()
        hits += tree.ray_cast(co - n * below, d, reach)[0] is not None
    return hits >= 3


def skin_openings(body, garment, tree, near=0.05, reach=0.12):
    """The garment's openings that skin comes out of (collar, cuffs, hems), not slits like pockets
    with skin under the cloth on every side: rim vertices with skin within `near` that can see out
    past the garment (along its normal, or tilted 50 degrees up, down or sideways: the neck above a
    stand-up collar looks out over it)."""
    rim = openings(garment)
    up = Vector((0, 0, 1))

    def sees_out(v):
        n = v.normal
        t = n.cross(up)
        t = t.normalized() if t.length > 1e-3 else Vector((1, 0, 0))
        for d in (n, n + up * 1.2, n - up * 1.2, n + t * 1.2, n - t * 1.2):
            d = d.normalized()
            if tree.ray_cast(v.co + d * 0.001, d, reach)[0] is None:
                return True
        return False

    free = [v.co.copy() for v in body.data.vertices if sees_out(v)]
    if not rim or not free:
        return rim
    kd = KDTree(len(free))
    for n, c in enumerate(free):
        kd.insert(c, n)
    kd.balance()
    return {i for i in rim if kd.find(garment.data.vertices[i].co)[2] < near}


def above_waist(bottom, bones, sectors=36):
    """spare(co) for skin above a bottom's waist where it is: its top edge's height in the
    direction of it from the hips (in `sectors` round them)."""
    hips = bones["Hips"][0]
    top = np.full(sectors, -np.inf)
    for v in bottom.data.vertices:
        if v.co.z > hips.z - 0.2:
            k = int((math.atan2(v.co.y - hips.y, v.co.x - hips.x) + math.pi) / (2 * math.pi) * sectors) % sectors
            top[k] = max(top[k], v.co.z)

    def over(c):
        if c.z < hips.z - 0.2:
            return False
        k = int((math.atan2(c.y - hips.y, c.x - hips.x) + math.pi) / (2 * math.pi) * sectors) % sectors
        return bool(np.isfinite(top[k]) and c.z > top[k])
    return over


def below_top_hem(top, bones, near=0.05, inside=0.05):
    """spare(co) for skin below a top's hem where it is, or up to `inside` above it (the hem's height
    at the nearest bit of it round the body, within `near`): the top sways with the idle clip, its
    hem lifting off the skin just inside it."""
    hips_z = bones["Hips"][0].z
    co = [v.co for v in top.data.vertices]
    hem = [i for i in openings(top) if co[i].z < hips_z + 0.15]
    if not hem:
        return lambda c: False
    kd = KDTree(len(hem))
    for i in hem:
        kd.insert((co[i].x, co[i].y, 0.0), i)
    kd.balance()

    def below(c):
        if c.z > hips_z + 0.15:
            return False
        hit = kd.find((c.x, c.y, 0.0))
        return hit[1] is not None and hit[2] < near and c.z < co[hit[1]].z + inside
    return below


def hide_under(body, garment, out_tol=0.04, rim_keep=0.035, reach=0.12, tuck=True, facing=False, faces_only=False,
               spare=None):
    """Remove body skin covered by a garment (Avaturn's own body has none under its clothes either),
    except a band near the garment's openings (hems, cuffs, collar), which is tucked beneath it (or
    left for the caller to tuck). facing: only skin whose outward normal runs into the garment counts
    as covered (the nearest point alone can be a collar's inner face, for the neck above it), and
    only faces wholly covered go (faces_only too): deleting single vertices leaves a jagged edge.
    spare(co): skin there stays, covered or not."""
    tree = BVHTree.FromPolygons([v.co.copy() for v in garment.data.vertices],
                                [tuple(q.vertices) for q in garment.data.polygons])
    rim = skin_openings(body, garment, tree) if facing else openings(garment)
    kd = KDTree(max(1, len(rim)))
    for i in rim:
        kd.insert(garment.data.vertices[i].co, i)
    kd.balance()
    doomed = []
    for v in body.data.vertices:
        hit, nrm, _, _ = tree.find_nearest(v.co, reach)
        if hit is None:
            continue
        out = (v.co - hit).dot(nrm)
        far = kd.find(hit)[2] if rim else 1.0
        if out > out_tol:
            continue
        if far < rim_keep:
            continue
        if facing and (v.normal.dot(nrm) < 0.0 or not under_cloth(tree, v.co, v.normal, reach)):
            continue  # (skin facing away from the cloth: an arm beside the torso, not under it)
        if spare and spare(v.co):
            continue
        doomed.append(v.index)
    removed = delete_covered_faces(body, doomed) if facing or faces_only else delete_verts(body, doomed)
    return {"removed": removed, "openings": len(rim),
            "tucked": MA.tuck_body(body, garment, gap=0.004, reach=0.03) if tuck else 0}


def drop_pokes(body, garment, far=0.07, reach=0.05, spare=None):
    """Skin still poking out through the cloth (up to `reach`) further than `far` from any of the
    garment's openings, as at an armpit where the cloth folds, isn't skin that should show anywhere
    there: delete it (the skin around it is under the cloth). Only skin facing the way the cloth
    does: an arm hanging beside a shirt faces it and is no poke. spare(co): skin there stays."""
    tree = BVHTree.FromPolygons([v.co.copy() for v in garment.data.vertices],
                                [tuple(q.vertices) for q in garment.data.polygons])
    rim = skin_openings(body, garment, tree)
    if not rim:
        return 0
    kd = KDTree(len(rim))
    for i in rim:
        kd.insert(garment.data.vertices[i].co, i)
    kd.balance()
    doomed = []
    inside = set()
    for v in body.data.vertices:
        hit, nrm, _, _ = tree.find_nearest(v.co, reach)
        if hit is None:
            continue
        out = (v.co - hit).dot(nrm)
        if out < 0:
            inside.add(v.index)
        if out > -0.001 and v.normal.dot(nrm) > 0.3 and kd.find(hit)[2] > far and not (spare and spare(v.co)):
            doomed.append(v.index)
    # A big skin face with every corner under the cloth can still cross it in the middle where the
    # cloth curves in (a groin crease): it goes too.
    crossing = []
    for q in body.data.polygons:
        if all(i in inside for i in q.vertices):
            hit, nrm, _, _ = tree.find_nearest(q.center, reach)
            if hit is not None and (q.center - hit).dot(nrm) > 0.001 and q.normal.dot(nrm) > 0.3                     and not (spare and spare(q.center)):
                crossing.append(q.index)
    if crossing:
        b = bmesh.new()
        b.from_mesh(body.data)
        b.faces.ensure_lookup_table()
        bmesh.ops.delete(b, geom=[b.faces[i] for i in crossing], context="FACES_ONLY")
        b.to_mesh(body.data)
        b.free()
        body.data.update()
    return delete_verts(body, doomed) + len(crossing)


def drop_enclosed(body, garment, far=0.08, reach=0.15, need=13):
    """Skin the garment wraps all round (cloth in `need` of 14 directions, within `reach`) further
    than `far` from its openings, as in an armpit, where the arm and torso keep rays out of the gaps
    hide_under's test looks through: none of it can show, and what's left of it pokes through the
    folds. An arm beside a shirt, or a neck above a collar, sees out and stays."""
    tree = BVHTree.FromPolygons([v.co.copy() for v in garment.data.vertices],
                                [tuple(q.vertices) for q in garment.data.polygons])
    rim = skin_openings(body, garment, tree)
    if not rim:
        return 0
    kd = KDTree(len(rim))
    for i in rim:
        kd.insert(garment.data.vertices[i].co, i)
    kd.balance()
    dirs = [Vector(d) for d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))]
    dirs += [Vector((x, y, z)).normalized() for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    doomed = []
    for v in body.data.vertices:
        if tree.find_nearest(v.co, reach)[0] is None or kd.find(v.co)[2] < far:
            continue
        if sum(tree.ray_cast(v.co, d, reach)[0] is not None for d in dirs) >= need:
            doomed.append(v.index)
    return delete_verts(body, doomed)


def drop_covered(body, garment, far=0.07, reach=0.03):
    """Skin within `reach` of a top's cloth and further than `far` from every one of its openings is
    under it, whichever way it faces: a muscular chest or an armpit that bulges through the cloth
    in places would show there as pink specks, and nothing of it is meant to be seen. Skin near the
    collar, cuffs and hem stays (it carries on out of them), as does an arm beside the top: further
    from it than `reach`, or outside the cloth and facing it (on a broad chest the inside of the arm
    comes within `reach` of the top's side, and went, leaving holes to see through)."""
    tree = BVHTree.FromPolygons([v.co.copy() for v in garment.data.vertices],
                                [tuple(q.vertices) for q in garment.data.polygons])
    rim = skin_openings(body, garment, tree)
    if not rim:
        return 0
    kd = KDTree(len(rim))
    for i in rim:
        kd.insert(garment.data.vertices[i].co, i)
    kd.balance()
    doomed = []
    for v in body.data.vertices:
        hit, nrm, _, _ = tree.find_nearest(v.co, reach)
        if hit is None or kd.find(v.co)[2] <= far:
            continue
        if (v.co - hit).dot(nrm) > 0.002 and v.normal.dot(nrm) < -0.5:
            continue  # beside the cloth, facing it
        doomed.append(v.index)
    return delete_verts(body, doomed)


def drop_folds(body, garments, reach=0.03):
    """Skin turned inside out (a face facing against the skin round it, where tucking pressed an
    armpit crease over on itself) shows bright white through a gap in the cloth's folds. Near the
    clothes none of it should show: it goes."""
    trees = [BVHTree.FromPolygons([v.co.copy() for v in g.data.vertices], [tuple(q.vertices) for q in g.data.polygons])
             for g in garments]
    vn = [Vector() for _ in body.data.vertices]
    for q in body.data.polygons:
        for i in q.vertices:
            vn[i] += q.normal * q.area
    doomed = []
    for q in body.data.polygons:
        avg = sum((vn[i] for i in q.vertices), Vector())
        if avg.length > 1e-9 and q.normal.dot(avg.normalized()) < 0.0 \
                and any(t.find_nearest(q.center, reach)[0] is not None for t in trees):
            doomed.append(q.index)
    if doomed:
        b = bmesh.new()
        b.from_mesh(body.data)
        b.faces.ensure_lookup_table()
        bmesh.ops.delete(b, geom=[b.faces[i] for i in doomed], context="FACES_ONLY")
        b.to_mesh(body.data)
        b.free()
        body.data.update()
    return len(doomed)


def tuck_by_openings(body, garment, gap=0.004, depth=0.03):
    """tuck_body leaves skin beside a garment's openings alone (skin just past a hem is beside the
    cloth, not under it). But near a collar, skin can poke through the cloth itself. Skin pokes
    through where the cloth lies just beneath it (a short ray inwards from the skin hits it): move
    that skin to just beneath the cloth. Skin above a collar has no cloth beneath it and stays."""
    tree = BVHTree.FromPolygons([v.co.copy() for v in garment.data.vertices],
                                [tuple(q.vertices) for q in garment.data.polygons])
    normals = [v.normal.copy() for v in body.data.vertices]

    def tuck(indices):
        n_ = 0
        for i in indices:
            v, n = body.data.vertices[i], normals[i]
            loc, _, _, _ = tree.ray_cast(v.co + n * 0.0005, -n, depth)  # poking out
            if loc is None:
                loc, _, _, _ = tree.ray_cast(v.co, n, gap)  # under, but too close to show cleanly
            if loc is not None:
                v.co = loc - n * gap
                n_ += 1
        return n_

    moved_idx = [v.index for v in body.data.vertices
                 if tree.ray_cast(v.co + normals[v.index] * 0.0005, -normals[v.index], depth)[0] is not None]
    tuck(moved_idx)
    # The body is coarse: moving single vertices in crumples the skin around them into shards that
    # catch the light at the collar. Smooth the moved skin and a ring around it, tucking again after
    # each pass so it stays under the cloth.
    nbrs = {}
    for e in body.data.edges:
        a, b = e.vertices
        nbrs.setdefault(a, []).append(b)
        nbrs.setdefault(b, []).append(a)
    zone = set(moved_idx)
    zone |= {j for i in moved_idx for j in nbrs.get(i, [])}
    for _ in range(4):
        co = {i: body.data.vertices[i].co.copy() for i in zone}
        for i in zone:
            ns = nbrs.get(i, [])
            if ns:
                avg = sum((body.data.vertices[j].co for j in ns), Vector()) / len(ns)
                body.data.vertices[i].co = co[i].lerp(avg, 0.5)
        tuck(zone)
    body.data.update()
    return len(moved_idx)


def chest_from_top(body, clothes, top, bones, ease=0.006, half=0.15, inner=0.10, step=0.01, most=0.035,
                   depth=0.03, fade=0.06):
    """Seen from the side, a lean, muscular chest is full from the collarbones down and its front is
    nearly flat; MakeHuman's dips under the collarbones and peaks low on the pecs, and fitted slice by
    slice it came out 2 cm in front of Avaturn's top at the peak and 3-4 cm behind it above: a bust.
    Avaturn's top rests on the chest, so column by column across the front, from the collarbones to
    the top's most forward point the body's front goes to `ease` inside the top's; below that, where
    the top hangs clear, it only comes back (never out to the cloth). Skin and the new clothes move
    together, front first: fully within `depth` of the body's front, fading over `fade` behind it.
    Returns the largest moves forward and back, in metres."""
    def tree_of(o):
        return BVHTree.FromPolygons([v.co.copy() for v in o.data.vertices], [tuple(q.vertices) for q in o.data.polygons])

    lo = bones["Spine1"][0].z
    hi = bones["Neck"][0].z - 0.035
    xs = np.arange(-half, half + 1e-9, step)
    zs = np.arange(lo, hi + 1e-9, step)

    def front(tree):
        g = np.full((len(xs), len(zs)), np.nan)
        for i, x in enumerate(xs):
            for j, z in enumerate(zs):
                h = tree.ray_cast(Vector((x, -1.0, z)), Vector((0, 1, 0)), 2.0)[0]
                if h is not None:
                    g[i, j] = h.y
        return g

    f_top, f_body = front(tree_of(top)), front(tree_of(body))
    dy = np.zeros_like(f_top)
    for i in range(len(xs)):
        ok = [j for j in range(len(zs)) if not (np.isnan(f_top[i, j]) or np.isnan(f_body[i, j]))]
        if not ok:
            continue
        peak = min(ok, key=lambda j: f_top[i, j])  # the top's most forward point (front is -y)
        for j in ok:
            d = (f_top[i, j] + ease) - f_body[i, j]  # > 0: the body comes back
            dy[i, j] = d if j >= peak else max(0.0, d)
    dy = np.clip(dy, -most, most)
    for j, z in enumerate(zs):  # none at the top (the neck) or the bottom of the band
        t = min(1.0, (hi - z) / 0.03, (z - lo) / 0.05)
        dy[:, j] *= max(0.0, t) ** 2 * (3 - 2 * max(0.0, t))
    for i, x in enumerate(xs):
        t = min(1.0, max(0.0, (half - abs(x)) / (half - inner)))
        dy[i, :] *= t * t * (3 - 2 * t)
    for _ in range(4):
        p_ = np.pad(dy, 1, mode="edge")
        dy = (p_[1:-1, 1:-1] * 4 + p_[:-2, 1:-1] + p_[2:, 1:-1] + p_[1:-1, :-2] + p_[1:-1, 2:]) / 8
    fb = np.nan_to_num(f_body, nan=1.0)

    def at(grid, c):
        fx = float(np.clip((c.x - xs[0]) / step, 0, len(xs) - 1.001))
        fz = float(np.clip((c.z - zs[0]) / step, 0, len(zs) - 1.001))
        i0, j0 = int(fx), int(fz)
        u, w = fx - i0, fz - j0
        return (grid[i0, j0] * (1 - u) * (1 - w) + grid[i0 + 1, j0] * u * (1 - w)
                + grid[i0, j0 + 1] * (1 - u) * w + grid[i0 + 1, j0 + 1] * u * w)

    for o in [body, *clothes]:
        for v in o.data.vertices:
            c = v.co
            if abs(c.x) >= half or not (zs[0] <= c.z <= zs[-1]):
                continue
            d = at(dy, c)
            if abs(d) < 1e-5:
                continue
            behind = c.y - at(fb, c)  # how far behind the body's front
            t = min(1.0, max(0.0, 1.0 - (behind - depth) / fade))
            v.co.y += d * t * t * (3 - 2 * t)
        o.data.update()
    return [round(-float(dy.min()), 3), round(float(dy.max()), 3)]


def hug(top, body, bones, ease=0.012, sleeve_ease=0.018, reach=0.15, soft=0.025, keep=0.005, collar=True):
    """Avaturn's clothes sit close on the body; a MakeHuman top keeps its own room, cut for its own
    body: on the user's build it stood off the chest's sides and flared to the hem, a box. Torso and
    upper sleeves come in to `ease` off the body (`sleeve_ease` on the arms), each point along the
    normal of the skin nearest it. The moves are smoothed over `soft`, so folds and doubled hems move
    together, and none ends nearer the skin than `keep`. Clear of the collar (fading out below the
    neck; with collar=False, on the user's own neck, right up to it: a T-shirt's shoulders stood up in
    peaks beside it) and of the forearms and cuffs. Returns the largest move, in metres."""
    vs = top.data.vertices
    if not len(vs):
        return 0.0
    tree = BVHTree.FromPolygons([v.co.copy() for v in body.data.vertices], [tuple(q.vertices) for q in body.data.polygons])
    dom = dominant_bones(top, PREFIX)
    torso = {"Hips", "Spine", "Spine1", "Spine2"} | (set() if collar else {"Neck"})
    arms = {"LeftArm", "RightArm", "LeftShoulder", "RightShoulder"}
    nz = bones["Neck"][0].z
    want = np.zeros((len(vs), 3))
    room = np.full(len(vs), np.inf)
    nrms = np.zeros((len(vs), 3))
    for v in vs:
        hit, nrm, _, _ = tree.find_nearest(v.co, reach)
        if hit is None:
            continue
        d = (v.co - hit).dot(nrm)
        room[v.index] = d - keep
        nrms[v.index] = nrm
        b = dom[v.index]
        if d <= 0 or (b not in torso and b not in arms):
            continue  # the forearms and cuffs only follow their neighbours
        t = min(1.0, max(0.0, (nz - 0.03 - v.co.z) / 0.07)) if collar else 1.0  # none at the collar
        e = ease if b in torso else sleeve_ease
        if d > e and t > 0:
            want[v.index] = -np.array(nrm) * (d - e) * t * t * (3 - 2 * t)
    co = np.array([tuple(v.co) for v in vs])
    kd = KDTree(len(vs))
    for i, c in enumerate(co):
        kd.insert(c, i)
    kd.balance()
    worst = 0.0
    for v in vs:
        near = kd.find_range(v.co, 2 * soft)
        if not near:
            continue
        idx = np.array([j for _, j, _ in near])
        w = np.exp(-0.5 * (np.array([dd for _, _, dd in near]) / soft) ** 2)
        m = (want[idx] * w[:, None]).sum(0) / w.sum()
        r_ = room[v.index]
        inward = -float(m @ nrms[v.index])
        if np.isfinite(r_) and inward > 0:
            if r_ <= 0:
                continue
            if inward > r_:
                m *= r_ / inward
        mv = Vector(m)
        if mv.length > 1e-6:
            v.co += mv
            worst = max(worst, mv.length)
    top.data.update()
    return round(worst, 4)


def hang_cloth(top, bones, half=0.14, inner=0.09, step=0.01, most=0.05, depth=0.025, taut=0.5):
    """A shirt hangs: seen from the side it runs straight down from the most forward point of the
    chest, and from the shoulder blades at the back, over whatever dips in between. A MakeHuman
    garment follows its body into every hollow (under the chest, the small of the back), which on a
    man reads as a bust and a lumpy back. Column by column across the front and the back (to
    `half` either side of the middle, easing off from `inner`), the cloth's outline is replaced by
    the taut line round it (its convex hull, from the chest or shoulder blades down to the hem) and
    the cloth near that outline (within `depth`) moves `taut` of the way out to it, by at most
    `most`. All the way, the top hung from the chest like a box; Avaturn's clothes sit close on a
    lean, muscular build, in at the waist, so it goes half way: the dip under the chest is gone and
    the waist still shows. Returns the largest move, in metres."""
    vs = top.data.vertices
    if not len(vs):
        return 0.0
    tree = BVHTree.FromPolygons([v.co.copy() for v in vs], [tuple(q.vertices) for q in top.data.polygons])
    co = np.array([tuple(v.co) for v in vs])
    lo = float(co[:, 2].min())
    chest = (bones["Spine1"][0].z, bones["Spine2"][0].z + 0.12)  # where the chest / shoulder blades peak
    xs = np.arange(-half, half + 1e-9, step)
    zs = np.arange(lo, chest[1] + 1e-9, step)
    worst = 0.0
    for side in (-1.0, 1.0):  # front (-y), back (+y)
        surf = np.full((len(xs), len(zs)), np.nan)
        for i, x in enumerate(xs):
            for j, z in enumerate(zs):
                hit = tree.ray_cast(Vector((x, side * 1.0, z)), Vector((0, -side, 0)), 2.0)[0]
                if hit is not None:
                    surf[i, j] = hit.y
        lift = np.zeros_like(surf)
        for i in range(len(xs)):
            ok = [j for j in range(len(zs)) if not np.isnan(surf[i, j])]
            band = [j for j in ok if chest[0] <= zs[j] <= chest[1]]
            if len(ok) < 3 or not band:
                continue
            top_j = max(band, key=lambda j: side * surf[i, j])  # the chest's / shoulder blades' peak
            pts = [(zs[j], side * surf[i, j], j) for j in ok if j <= top_j]
            hull = []  # upper hull of (z, outwardness): the taut line over the outline
            for p in pts:
                while len(hull) >= 2 and ((hull[-1][0] - hull[-2][0]) * (p[1] - hull[-2][1])
                                          - (hull[-1][1] - hull[-2][1]) * (p[0] - hull[-2][0])) >= 0:
                    hull.pop()
                hull.append(p)
            hz = np.array([h[0] for h in hull])
            hy = np.array([h[1] for h in hull])
            for z, out, j in pts:
                lift[i, j] = min(most, max(0.0, float(np.interp(z, hz, hy)) - out)) * taut
        # smooth across the columns, so neighbouring columns don't move apart in streaks
        for _ in range(3):
            lift = 0.25 * np.roll(lift, 1, axis=0) + 0.5 * lift + 0.25 * np.roll(lift, -1, axis=0)
            lift[0, :] = lift[-1, :] = 0.0
        for v in vs:
            x, z = v.co.x, v.co.z
            if abs(x) >= half or not (zs[0] <= z <= zs[-1]):
                continue
            fi, fj = (x - xs[0]) / step, (z - zs[0]) / step
            i0, j0 = int(fi), int(fj)
            i1, j1 = min(i0 + 1, len(xs) - 1), min(j0 + 1, len(zs) - 1)
            a, b = fi - i0, fj - j0
            corners = [(i0, j0, (1 - a) * (1 - b)), (i1, j0, a * (1 - b)), (i0, j1, (1 - a) * b), (i1, j1, a * b)]
            if any(np.isnan(surf[i, j]) for i, j, w in corners if w > 0):
                continue
            s_here = sum(surf[i, j] * w for i, j, w in corners)
            if side * (s_here - v.co.y) > depth:  # not near this side's outline (the far side, an arm)
                continue
            d = sum(lift[i, j] * w for i, j, w in corners)
            t = min(1.0, max(0.0, (half - abs(x)) / (half - inner)))
            d *= t * t * (3 - 2 * t)
            if d > 1e-5:
                v.co.y += side * d
                worst = max(worst, d)
    top.data.update()
    return round(worst, 4)


def raise_back_neck(top, body, centre, keep=0.025, most=0.04, below=0.08, gap=0.008, deep=0.12):
    """A man's top sits high at the back of the neck, its neckline dipping a little between the
    shoulders; fitted to the body, the asset's back neckline came out scooped twice as deep, a long
    bare neck behind. Where it dips more than `keep` below the back's ends (less than `deep`: a back
    cut low on purpose stays), the back of the neckline goes up to a gentle curve `keep` deep at the
    middle (at most `most`), the cloth under it following over `below`, and what goes up is laid on
    the body, `gap` outside it. Returns the largest lift."""
    co = [v.co.copy() for v in top.data.vertices]
    z_top = max(c.z for c in co)  # the neckline: round the neck, near the top (not the hem below it)
    rim = [i for i in rim_verts(top)
           if math.hypot(co[i].x - centre.x, co[i].y - centre.y) < 0.15 and co[i].z > z_top - 0.2]
    back = sorted((co[i] for i in rim if co[i].y > centre.y + 0.02), key=lambda c: c.x)
    if len(back) < 6:
        return 0.0
    xe = max(abs(c.x - centre.x) for c in back)
    ends = [c.z for c in back if abs(c.x - centre.x) > 0.85 * xe]
    z_end = sum(ends) / len(ends)
    dip = z_end - min(c.z for c in back)
    if dip <= keep or dip > deep:
        return 0.0
    xs = np.array([c.x for c in back])
    zs = np.array([c.z for c in back])
    grid = np.linspace(centre.x - xe, centre.x + xe, 41)
    rim_z = np.array([zs[np.abs(xs - g) <= max(0.01, np.abs(xs - g).min() + 1e-6)].min() for g in grid])
    want = z_end - keep * (1 - ((grid - centre.x) / xe) ** 2)
    lift = np.clip(want - rim_z, 0, most)
    for _ in range(3):  # no kinks along the neckline
        lift[1:-1] = 0.25 * lift[:-2] + 0.5 * lift[1:-1] + 0.25 * lift[2:]
    tree = BVHTree.FromPolygons([v.co.copy() for v in body.data.vertices], [tuple(q.vertices) for q in body.data.polygons])
    top_n = 0.0
    for v in top.data.vertices:
        c = v.co
        off = Vector((c.x - centre.x, c.y - centre.y))
        if off.length < 1e-4 or abs(c.x - centre.x) > xe:
            continue
        u = off / off.length
        side = min(1.0, max(0.0, (u.y - 0.1) / 0.4))
        r_z = float(np.interp(c.x, grid, rim_z))
        t = 1.0 - (r_z - c.z) / below
        if side <= 0 or t <= 0 or c.z > r_z + 0.01:
            continue
        t = min(1.0, t)
        dz = float(np.interp(c.x, grid, lift)) * t * t * (3 - 2 * t) * side
        if dz < 1e-4:
            continue
        p = Vector((c.x, c.y, c.z + dz))
        # on the body: the outside of it straight in towards the neck, `gap` off
        out = Vector((u.x, u.y, 0.0))
        hit = tree.ray_cast(p + out * 0.1, -out, 0.2)
        if hit[0] is not None:  # never inside it (cloth from lower down meets the back's bulge); laid on it as it goes up
            past = (p - (hit[0] + out * gap)).dot(out)
            p = p - out * (past if past < 0 else past * min(1.0, dz / 0.01))
        v.co = p
        top_n = max(top_n, dz)
    top.data.update()
    if top_n > 0:  # stretched, its quads bend: split here, what later steps test the skin against is what is drawn
        bm = bmesh.new()
        bm.from_mesh(top.data)
        bmesh.ops.triangulate(bm, faces=bm.faces[:], quad_method="BEAUTY", ngon_method="BEAUTY")
        bm.to_mesh(top.data)
        bm.free()
        top.data.update()
    return round(top_n, 4)


def reach_waistband(top, bottom, chest_z, overlap=0.03):
    """A new top worn over Avaturn's own bottom: if its hem rides above the bottom's waistband
    anywhere (Avaturn trousers sit high), lengthen it below the chest until the hem's highest point is
    `overlap` below the waistband's lowest, then lift it over the bottom where the bottom is wider.
    Only the body of the top stretches: the arms hang beside it, and stretching the sleeves too would
    push the cuffs down over the hands. Returns the stretch."""
    arm_groups = {g.index for g in top.vertex_groups if any(k in g.name for k in ("Arm", "Hand", "Shoulder"))}
    arm = [min(1.0, sum(g.weight for g in v.groups if g.group in arm_groups)) for v in top.data.vertices]
    hem = [top.data.vertices[i].co.z for i in openings(top)
           if top.data.vertices[i].co.z < chest_z - 0.15 and arm[i] < 0.5]
    waist = [bottom.data.vertices[i].co.z for i in openings(bottom)
             if bottom.data.vertices[i].co.z > chest_z - 0.4]
    if not hem or not waist:
        return 1.0
    # A shirt's hem curves up at the sides (its tails hang lower front and back): go by the hem's
    # typical height, or the front and back end up stretched far down to bring the sides over.
    hem_top, want = float(np.percentile(hem, 50)), min(waist) - overlap
    k = 1.0
    if want < hem_top < chest_z:
        k = min(1.35, (chest_z - want) / (chest_z - hem_top))
        for v in top.data.vertices:
            if v.co.z < chest_z:
                v.co.z = chest_z - (chest_z - v.co.z) * (1 + (k - 1) * (1 - arm[v.index]))
        top.data.update()
    lift_over(top, bottom, gap=0.006)
    return round(k, 3)


def lift_over(garment, under, gap=0.01, reach=0.05, together=0.012, level=False):
    """Lift a new garment off an Avaturn piece worn under it: vertices inside (or within `gap` of) it
    move to just outside. Hems are often folded double, and lifting one fold alone turns the hem
    inside out, so each vertex takes the largest lift found within `together` of it: nearby layers
    move as one. `level` (a collar off the neck): out sideways only, and only off skin it lies over or
    under, not beside the cut edge of (measured against the edge's faces, the collar's corners below
    the cut seemed inside the neck and were pushed out in points)."""
    tree = BVHTree.FromPolygons([v.co.copy() for v in under.data.vertices],
                                [tuple(q.vertices) for q in under.data.polygons])
    verts = garment.data.vertices
    lift = {}
    for v in verts:
        hit, nrm, _, dist = tree.find_nearest(v.co, reach)
        if hit is None:
            continue
        d = (v.co - hit).dot(nrm)
        if level and abs(d) < 0.7 * max(dist, 1e-6):
            continue  # nearest on the piece's edge (a collar below the cut neck), not over or under it
        if d < gap:
            m = nrm * (gap - d)
            if level:
                flat = Vector((nrm.x, nrm.y, 0.0))
                if flat.length < 0.3:  # skin facing up or down: nothing to move sideways off
                    continue
                m = flat.normalized() * ((gap - d) / flat.length)
            lift[v.index] = m
    if not lift:
        return 0
    kd = KDTree(len(lift))
    for i in lift:
        kd.insert(verts[i].co, i)
    kd.balance()
    moves = {}
    for v in verts:
        near = kd.find_range(v.co, together)
        if near:
            moves[v.index] = max((lift[j] for _, j, _ in near), key=lambda m: m.length)
    for i, m in moves.items():
        verts[i].co += m
    garment.data.update()
    return len(moves)


def _rim_loop(obj, plane, normal, centre, near=0.004, radius=0.12):
    """The open edge of obj along the cut (on the plane, round the neck), as an ordered vertex loop."""
    uses = {}
    for q in obj.data.polygons:
        for k in q.edge_keys:
            uses[k] = uses.get(k, 0) + 1
    vs = obj.data.vertices
    ok = lambda i: (vs[i].co - plane).dot(normal) < near and math.hypot(vs[i].co.x - centre.x, vs[i].co.y - centre.y) < radius
    links = {}
    for (a, b), n in uses.items():
        if n == 1 and ok(a) and ok(b):
            links.setdefault(a, []).append(b)
            links.setdefault(b, []).append(a)
    best = []
    seen = set()
    for start in links:
        if start in seen:
            continue
        loop, prev, cur = [start], None, start
        seen.add(start)
        while True:
            nxt = next((j for j in links[cur] if j != prev and j not in seen), None)
            if nxt is None:
                break
            loop.append(nxt)
            seen.add(nxt)
            prev, cur = cur, nxt
        if len(loop) > len(best):
            best = loop
    return best


def extend_neck(head, body, cloth, plane, normal, centre, step=0.007, most=32, after=1, lift=0.0015, sink=0.004,
                dive=0.012, guide=None):
    """Avaturn's neck carried on down to under the new top's collar, in its own skin: a skirt of
    faces from the cut edge down the hidden body's neck (just outside it), stepping until the cloth
    covers it, textured by mirroring Avaturn's skin just above the cut (no seam in colour), with the
    first row's normals Avaturn's own (no seam in shading). The body's neck under it goes. Returns
    the new object (named "neck"), or None."""
    rim = _rim_loop(head, plane, normal, centre)
    if len(rim) < 12:
        return None
    hv = head.data.vertices
    ctree = BVHTree.FromPolygons([v.co.copy() for v in cloth.data.vertices], [tuple(q.vertices) for q in cloth.data.polygons])
    shape = guide if guide is not None else body  # followed: the body before clothes tucked it in
    btree = BVHTree.FromPolygons([v.co.copy() for v in shape.data.vertices], [tuple(q.vertices) for q in shape.data.polygons])
    htree = BVHTree.FromPolygons([v.co.copy() for v in hv], [tuple(q.vertices) for q in head.data.polygons])
    # Avaturn's own normals at the rim (its custom normals, averaged per vertex)
    cn = head.data.corner_normals
    rim_n = {}
    for loop in head.data.loops:
        if loop.vertex_index in rim:
            rim_n.setdefault(loop.vertex_index, Vector())
            rim_n[loop.vertex_index] += Vector(cn[loop.index].vector)
    # The body's outer surface, seen from a point inside the top of the chest: rays cast in from
    # outside towards it land on the outside only (a walk over the surface gets caught in the folds
    # where the hidden body's neck meets its chest).
    o_ = Vector((centre.x, centre.y, min(hv[i].co.z for i in rim) - 0.15))

    def outer_hit(d, reach=0.3):
        hit = btree.ray_cast(o_ + d * reach, -d, reach)
        if hit[0] is None:
            return None
        n_ = hit[1] if hit[1].dot(d) > 0 else -hit[1]
        # Where the hidden body is fuller than the one the clothes sit on (the foot of a collar),
        # the skin goes just under the innermost layer of cloth it would come out through.
        t_g = (hit[0] - o_).dot(d)
        start, left, t_in = o_ + d * reach, reach, None
        while left > 0:
            c = ctree.ray_cast(start, -d, left)
            if c[0] is None:
                break
            t_c = (c[0] - o_).dot(d)
            if t_c < t_g - 0.04:
                break
            if t_c < t_g + 0.003:
                t_in = t_c
            start, left = c[0] - d * 1e-4, t_c - 1e-4
        if t_in is not None:
            return o_ + d * (t_in - 0.003), n_, True
        return hit[0], n_, False

    chains, ends, tucked = [], [], []
    for i in rim:
        p0 = hv[i].co.copy()
        r0 = p0 - o_
        if Vector((r0.x, r0.y)).length < 1e-4:
            return None
        az = math.atan2(r0.y, r0.x)
        el0 = math.atan2(r0.z, Vector((r0.x, r0.y)).length)
        # the profile down from the rim, a ray every half degree, until it jumps (onto an arm)
        prof, prev = [], None
        for a in range(0, 200):
            el = el0 - math.radians(a * 0.5)
            d = Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
            h = outer_hit(d)
            if h is None:
                break
            if prev is not None and (h[0] - o_).length > (prev - o_).length + 0.025:
                break  # out onto an arm (a jump in, under the back of the neck, is carried across)
            prof.append(h)
            prev = h[0]
        if len(prof) < 2:
            chains.append([p0])
            tucked.append([False])
            ends.append(0)
            continue
        offset0 = p0 - prof[0][0]
        if offset0.length > 0.01:
            # The body's surface starts well off Avaturn's cut (below it, at the back of the neck,
            # where the cut is high): step there from the cut. Blending the offset out over the
            # first steps instead dropped this chain centimetres further than its neighbours, and
            # the faces between them stood out as fins.
            prof = [(p0, prof[0][1], False)] + prof
            offset0 = Vector()
        # every `step` along it, just outside the body, Avaturn's small offset at the rim carried off
        chain, flags, covered, run, k = [p0], [False], most, 0.0, 1
        for (a_, na, ta), (b_, nb, tb) in zip(prof, prof[1:]):
            seg = (b_ - a_).length
            while run + seg >= step * k and k <= most:
                t = (step * k - run) / seg if seg > 1e-9 else 0.0
                pt, n_ = a_.lerp(b_, t), na.lerp(nb, t).normalized()
                blend = max(0.0, 1.0 - k / 3.0)
                q = pt + (n_ * lift if not (ta or tb) else Vector()) + offset0 * blend
                chain.append(q)
                flags.append(ta or tb)
                # covered: cloth close over it (a lapel 10 cm off to the side doesn't hide the V)
                if covered == most and under_cloth(ctree, q, n_, 0.04, below=0.0):
                    covered = k
                k += 1
            run += seg
            if k > most:
                break
        chains.append(chain)
        tucked.append(flags)
        ends.append(min(covered, len(chain) - 1))
    covered_at = [e if len(ch) > 1 else most for e, ch in zip(ends, chains)]  # where the cloth first covers each
    # Each chain ends `after` steps past where the cloth covers it, but no shorter than its neighbours'
    # (a sawtooth edge shows looking down into the collar).
    n = len(chains)
    # A chain the cloth never seemed to cover (its test missed the collar) would hang on down the
    # back outside the top: none runs more than a few steps past the chains round it.
    ends = [min(ends[c], int(np.median([ends[(c + o) % n] for o in range(-4, 5)])) + 3) for c in range(n)]
    ends = [max(ends[(c + o) % n] for o in (-2, -1, 0, 1, 2)) for c in range(n)]
    ends = [math.ceil(sum(ends[(c + o) % n] for o in range(-3, 4)) / 7) for c in range(n)]  # no steps
    ends = [e + after for e in ends]
    # A profile cut short (its ray ran out onto an arm) is carried on between its neighbours'.
    for c, ch in enumerate(chains):
        if len(ch) - 1 >= ends[c] or len(ch) < 2:
            continue
        side = [next((chains[(c + o * sgn) % n] for o in range(1, 6) if len(chains[(c + o * sgn) % n]) - 1 >= ends[c]), None)
                for sgn in (-1, 1)]
        if None in side:
            continue
        a_, b_ = side
        last = len(ch) - 1
        shift = ch[last] - (a_[last] + b_[last]) / 2
        for k in range(last + 1, ends[c] + 1):
            ch.append((a_[k] + b_[k]) / 2 + shift * max(0.0, 1.0 - (k - last) / 4))
    ends = [min(len(chains[c]) - 1, ends[c]) for c in range(n)]
    chains = [chain[:e + 1] for chain, e in zip(chains, ends)]
    # Even a clean body has creases at the collar line: smooth the skirt below its first two rows
    # (across chains and along them), keeping it near the body: it may sink a little into it (the
    # body's neck under the skirt goes), so the ridge over the throat pit doesn't catch the light.
    for _ in range(6):
        new_chains = [list(ch) for ch in chains]
        for c, ch in enumerate(chains):
            for k in range(2, len(ch)):
                nb = [ch[k - 1]] + ([ch[k + 1]] if k + 1 < len(ch) else [])
                for o in (-1, 1):
                    other = chains[(c + o) % len(chains)]
                    if k < len(other):
                        nb.append(other[k])
                avg = sum(nb, Vector()) / len(nb)
                p_ = ch[k].lerp(avg, 0.5)
                hit = btree.find_nearest(p_, 0.05)
                under = k < len(tucked[c]) and tucked[c][k]  # under a collar on purpose
                if hit[0] is not None and not under and (p_ - hit[0]).dot(hit[1]) < lift - sink:
                    p_ = hit[0] + hit[1] * (lift - sink)
                new_chains[c][k] = p_
        chains = new_chains
    # Once the cloth covers it, the skin dives in under the collar: running on alongside the collar
    # band, it crossed in and out of it in a jagged line.
    # How far each point dives is smoothed round the neck: neighbours diving by different amounts
    # (one covered early, the next not at all) cross over each other in a fold.
    n = len(chains)
    deep = max(len(ch) for ch in chains)
    amt = np.zeros((n, deep))
    for c, ch in enumerate(chains):
        for k in range(len(ch)):
            amt[c, k] = min(dive, max(0.0, dive / 3.0 * (k - covered_at[c])))
    for _ in range(12):
        amt = 0.25 * np.roll(amt, 1, axis=0) + 0.5 * amt + 0.25 * np.roll(amt, -1, axis=0)
    for c, ch in enumerate(chains):
        for k in range(2, len(ch)):
            inward = Vector((centre.x - ch[k].x, centre.y - ch[k].y, 0.0))
            if inward.length > 1e-6:
                ch[k] = ch[k] + inward.normalized() * float(amt[c, k])
    # Skin still outside the cloth (a collar sitting closer than the body under it, at the back of the
    # neck) goes in under it: cloth just inwards of a point means the point is on top of it.
    for c, ch in enumerate(chains):
        for k in range(2, len(ch)):
            inward = Vector((centre.x - ch[k].x, centre.y - ch[k].y, 0.0))
            if inward.length < 1e-6:
                continue
            inward.normalize()
            hit = ctree.ray_cast(ch[k], inward, 0.025)
            if hit[0] is not None:
                ch[k] = hit[0] + inward * 0.003
    # Each chain runs down its own direction round the neck. Smoothing across chains (with their
    # points at different heights) slides points sideways, and past a neighbour's they fold the
    # skin over: back onto the chain's direction, at the same height and distance from the centre.
    # And each keeps going down, away from the cut: one filled in from neighbours at different
    # heights could turn back up and fold over itself.
    for ch in chains:
        az = math.atan2(ch[0].y - centre.y, ch[0].x - centre.x)
        for k in range(1, len(ch)):
            r = math.hypot(ch[k].x - centre.x, ch[k].y - centre.y)
            ch[k] = Vector((centre.x + r * math.cos(az), centre.y + r * math.sin(az), ch[k].z))
            drop = (ch[k - 1] - ch[k]).dot(normal)
            if drop < 0.0005:
                ch[k] = ch[k] - normal * (0.0005 - drop)
    # Avaturn's cut has points a fraction of a millimetre apart (where its UVs split): their chains,
    # cast apart, ran down side by side in slivers that caught the light as a line down the neck.
    # Chains starting together are one chain.
    n = len(chains)
    lead = list(range(n))
    for c in range(1, n):
        if (chains[c][0] - chains[lead[c - 1]][0]).length < 0.0015:
            lead[c] = lead[c - 1]
    if n > 1 and lead[-1] != lead[0] and (chains[lead[-1]][0] - chains[0][0]).length < 0.0015:
        tail = lead[-1]
        lead = [lead[0] if x == tail else x for x in lead]
    for g in set(lead):
        group = [c for c in range(n) if lead[c] == g]
        if len(group) < 2:
            continue
        depth_g = min(len(chains[c]) for c in group)
        for k in range(1, depth_g):
            mean = sum((chains[c][k] for c in group), Vector()) / len(group)
            for c in group:
                chains[c][k] = mean
        for c in group:
            del chains[c][depth_g:]
    # texture: mirror the skin just above the cut, easing into a band `span` above it. Bouncing back
    # and forth over the band instead repeated the neck's creases down the extension as rings.
    uvl = head.data.uv_layers.active
    span = 0.018

    nr = len(rim)

    def mirror(i, k):
        """Where on Avaturn's neck a skirt point takes its skin from: above the cut, and further down
        the skirt, averaged over more of the cut round the neck (taken from one point all the way
        down, each strip repeated its colour as stripes)."""
        dk = span * (1.0 - math.exp(-step * k / span))
        m = min(5, max(0, k - 1))
        base = sum((hv[rim[(i + o) % nr]].co for o in range(-m, m + 1)), Vector()) / (2 * m + 1)
        return base + normal * dk

    def uv_on(face, pt):
        ids = list(head.data.polygons[face].loop_indices)[:3]
        a, b, c = (hv[head.data.loops[x].vertex_index].co for x in ids)
        ua, ub, uc = (Vector(uvl.data[x].uv) for x in ids)
        m = np.array([b - a, c - a]).T
        w, *_ = np.linalg.lstsq(m, np.array(pt - a), rcond=None)
        return ua + (ub - ua) * float(w[0]) + (uc - ua) * float(w[1])

    uv_cache = {}

    def vertex_uv(kk):
        """The UV under a skirt vertex's mirror point, from the head face it falls on."""
        if kk not in uv_cache:
            hit = htree.find_nearest(mirror(*kk), 0.05)
            uv_cache[kk] = None if hit[0] is None else uv_on(hit[2], hit[0])
        return uv_cache[kk]

    bm = bmesh.new()
    uv_bm = bm.loops.layers.uv.new(uvl.name)
    verts = []
    for c, chain in enumerate(chains):  # below the cut, chains started together share their points
        if lead[c] < c:  # started together: one strip, first row too (fanned out, they left hairline gaps)
            own = list(verts[lead[c]][:len(chain)])
        else:
            own = [bm.verts.new(p_) for p_ in chain]
        verts.append(own)
    n = len(chains)
    for i in range(n):
        j = (i + 1) % n
        a, b = verts[i], verts[j]
        depth = min(len(a), len(b)) - 1
        cells = [(a[k], b[k], b[k + 1], a[k + 1], (i, k), (j, k), (j, k + 1), (i, k + 1)) for k in range(depth)]
        for extra in range(depth, len(a) - 1):
            cells.append((a[extra], b[depth], a[extra + 1], None, (i, extra), (j, depth), (i, extra + 1), None))
        for extra in range(depth, len(b) - 1):
            cells.append((a[depth], b[extra], b[extra + 1], None, (i, depth), (j, extra), (j, extra + 1), None))
        for cell in cells:
            corners = [c for c in cell[:4] if c is not None]
            keys = [c for c in cell[4:] if c is not None]
            if len(set(corners)) < 3:
                continue
            # winding: faces look outward like the neck they continue
            try:
                f = bm.faces.new(corners[::-1])
            except ValueError:
                continue
            uvs = [vertex_uv(kk) for kk in keys[::-1]]
            if any(u is None for u in uvs) or max((u - uvs[0]).length for u in uvs) > 0.03:
                # across one of Avaturn's UV seams: map the whole face from one of its faces
                mid = sum((mirror(*kk) for kk in keys), Vector()) / len(keys)
                hit = htree.find_nearest(mid, 0.05)
                if hit[0] is None:
                    continue
                uvs = [uv_on(hit[2], mirror(*kk)) for kk in keys[::-1]]
            for loop_, u in zip(f.loops, uvs):
                loop_[uv_bm].uv = u
    bm.normal_update()
    # outward-facing check: flip all if most normals point in
    inward = sum(1 for f in bm.faces if f.normal.dot(Vector((f.calc_center_median().x - centre.x, f.calc_center_median().y - centre.y, 0))) < 0)
    if inward > len(bm.faces) / 2:
        for f in bm.faces:
            f.normal_flip()
    bm.verts.index_update()
    index = [[v.index for v in own] for own in verts]
    mesh = bpy.data.meshes.new("neck")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("neck", mesh)
    bpy.context.scene.collection.objects.link(obj)
    mesh.materials.append(head.active_material)
    for poly in mesh.polygons:
        poly.use_smooth = True
    normals = [v.normal.copy() for v in mesh.vertices]
    for c, i in enumerate(rim):  # the first row: Avaturn's own normals
        if i in rim_n and rim_n[i].length > 1e-6:
            normals[index[c][0]] = rim_n[i].normalized()
            if len(chains[c]) > 1:
                normals[index[c][1]] = (normals[index[c][1]] + rim_n[i].normalized()).normalized()
    mesh.normals_split_custom_set_from_vertices(normals)
    # the body's neck under it goes: everything above where the skirt ends, round the neck
    depth_at = []
    for c, chain in enumerate(chains):
        p0 = chain[0]
        depth_at.append((math.atan2(p0.y - centre.y, p0.x - centre.x), (chain[-1] - plane).dot(normal),
                         max(math.hypot(q.x - centre.x, q.y - centre.y) for q in chain)))
    depth_at.sort()
    angs = np.array([a for a, _, _ in depth_at])
    lows = np.array([d for _, d, _ in depth_at])
    reach = np.array([r_ for _, _, r_ in depth_at])
    doomed = []
    for v in body.data.vertices:
        r = math.hypot(v.co.x - centre.x, v.co.y - centre.y)
        a = math.atan2(v.co.y - centre.y, v.co.x - centre.x)
        # as far out as the skirt goes there (a full chest starts further out than 13 cm)
        if r > max(0.13, float(np.interp(a, angs, reach, period=2 * math.pi)) + 0.01):
            continue
        low = float(np.interp(a, angs, lows, period=2 * math.pi))
        if (v.co - plane).dot(normal) > low + 0.012:
            doomed.append(v.index)
    delete_verts(body, doomed)
    return obj


def surface_normals(mesh):
    """Per vertex, the area-weighted normal of its faces (with custom normals set, a vertex's own
    `normal` reads those back, not its surface's). Copies of a point (split where the UVs are) share
    one: each copy's own faces alone turned them apart, and the UV seam showed as a crease."""
    key = [tuple(round(c * 1e5) for c in v.co) for v in mesh.vertices]
    acc = {}
    for poly in mesh.polygons:
        n_ = poly.normal * poly.area
        for vi in poly.vertices:
            acc[key[vi]] = acc.get(key[vi], Vector()) + n_
    return [acc[k].normalized() if k in acc and acc[k].length > 1e-12 else Vector((0, 0, 1)) for k in key]


def fair_neck(head, ext, plane, normal, centre, above=0.035, above_front=0.012, below=0.08, sigma=0.02,
              across=0.02, passes=3, soft=0.015):
    """Avaturn's neck flares out a little just above the cut (the shape its hood left) and the skin
    carried on below turns in to the body's neck: that kink caught the light as a line round the
    neck, and the strips of skin below showed as faint bands. All round, each point's distance from
    the neck's axis is evened out along the neck (a Gaussian over `sigma` along it and `across` round
    it), fully at the cut and not at all `below` it or above it: `above` at the back, `above_front`
    at the front (clear of the underside of the chin, which takes no part); each point moves only
    towards or away from the axis, and its normals turn with the surface (the skirt's are smoothed over
    `soft`). Returns the largest move."""
    objs = [o for o in (head, ext) if o is not None]
    rows = []  # object, vertex, unit direction off the axis, along (above the cut), round (arc), radius
    for k, o in enumerate(objs):
        for v in o.data.vertices:
            d = (v.co - plane).dot(normal)
            off = Vector((v.co.x - centre.x, v.co.y - centre.y))
            if off.length < 1e-4:
                continue
            u = off / off.length
            b_ = 0.5 + 0.5 * u.y  # 0 straight in front, 1 straight behind
            top = above_front + (above - above_front) * b_ * b_
            if not (-below - 2 * sigma < d < top + 0.5 * sigma):
                continue
            rows.append((k, v.index, u, d, math.atan2(off.y, off.x), off.length, top))
    if not rows:
        return 0.0
    d = np.array([r_[3] for r_ in rows])
    az = np.array([r_[4] for r_ in rows])
    rad = np.array([r_[5] for r_ in rows])
    top = np.array([r_[6] for r_ in rows])
    t = np.clip(np.where(d >= 0, 1 - d / top, 1 + d / below), 0, 1)
    w = t * t * (3 - 2 * t)
    dz = d[:, None] - d[None, :]
    da = np.angle(np.exp(1j * (az[:, None] - az[None, :]))) * rad.mean()
    g = np.exp(-0.5 * ((dz / sigma) ** 2 + (da / across) ** 2))
    new = rad.copy()
    for _ in range(passes):
        new = new + w * ((g @ new) / g.sum(1) - new)
    # Low on the skirt, where the neck widens into the chest, evening out would only pull it in,
    # under the chest's skin: there it moves out only.
    low = np.array([r_[0] == 1 for r_ in rows]) & (d < -0.03)
    new = np.where(low, np.maximum(new, rad), new)
    moved = 0.0
    for k, o in enumerate(objs):
        mesh = o.data
        keep = mesh.has_custom_normals
        if keep:
            corner = [Vector(c.vector) for c in mesh.corner_normals]
        before = surface_normals(mesh)
        for (kk, vi, u, _, _, r0, _), r1 in zip(rows, new):
            if kk != k or abs(r1 - r0) < 1e-6:
                continue
            co = mesh.vertices[vi].co
            mesh.vertices[vi].co = Vector((centre.x + u.x * r1, centre.y + u.y * r1, co.z))
            moved = max(moved, abs(float(r1 - r0)))
        mesh.update()
        if keep:  # each custom normal turned as its vertex's normal turned
            after = surface_normals(mesh)
            if k:  # the skirt shaded softly, like the face: its normals averaged over `soft`, easing
                # into Avaturn's along the cut (a front tilting more than the sides showed as a panel)
                pts = np.array([v.co[:] for v in mesh.vertices])
                nn = np.array([a_[:] for a_ in after])
                g2 = np.exp(-0.5 * ((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1) / soft ** 2)
                sm = g2 @ nn
                sm /= np.maximum(np.linalg.norm(sm, axis=1, keepdims=True), 1e-9)
                after = []
                for vi, v in enumerate(mesh.vertices):
                    n_ = Vector(sm[vi])
                    if rim_normals:
                        _, j, _ = rim_normals[0].find(v.co)
                        f_ = min(1.0, max(0.0, -(v.co - plane).dot(normal) / 0.015))
                        n_ = rim_normals[1][j].lerp(n_, f_).normalized()
                    after.append(n_)
            for lp in mesh.loops:
                vi = lp.vertex_index
                # Avaturn's own normals turn with it; the skirt, smooth now, takes its surface's
                corner[lp.index] = Vector(after[vi]) if k else before[vi].rotation_difference(after[vi]) @ corner[lp.index]
            if k and rim_normals:  # the skirt's first row takes Avaturn's normal where they meet (one edge, one shading)
                for lp in mesh.loops:
                    hit = rim_normals[0].find(mesh.vertices[lp.vertex_index].co)
                    if hit[2] < 1e-5:
                        corner[lp.index] = rim_normals[1][hit[1]]
            mesh.normals_split_custom_set([c.normalized() for c in corner])
        if k == 0 and len(objs) > 1:  # Avaturn's normals along its cut, for the skirt
            cn = mesh.corner_normals
            acc = {}
            for lp in mesh.loops:
                acc.setdefault(lp.vertex_index, Vector())
                acc[lp.vertex_index] += Vector(cn[lp.index].vector)
            near = [vi for vi in acc if abs((mesh.vertices[vi].co - plane).dot(normal)) < 0.03]
            kd = KDTree(len(near))
            for j, vi in enumerate(near):
                kd.insert(mesh.vertices[vi].co, j)
            kd.balance()
            rim_normals = (kd, [acc[vi].normalized() for vi in near])
        elif k == 0:
            rim_normals = None
    return round(moved, 4)


def texel_colours(obj):
    """Per vertex, the mean base-colour texel (sRGB 0..1) under its UVs; None without a texture."""
    mat = obj.active_material
    imgs = [n.image for n in mat.node_tree.nodes if n.type == "TEX_IMAGE" and n.image] if mat and mat.use_nodes else []
    img = next((i for i in imgs if "base" in i.name.lower()), imgs[0] if imgs else None)
    if img is None:
        return None
    w, h = img.size
    px = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, img.channels)[..., :3]
    uv = obj.data.uv_layers.active.data
    acc = np.zeros((len(obj.data.vertices), 3))
    cnt = np.zeros(len(obj.data.vertices))
    for loop in obj.data.loops:
        u, v = uv[loop.index].uv
        acc[loop.vertex_index] += px[min(h - 1, int((v % 1) * h)), min(w - 1, int((u % 1) * w))]
        cnt[loop.vertex_index] += 1
    return acc / np.maximum(cnt, 1)[:, None]


def face_tone(head, plane, normal, centre):
    """The user's skin tone on Avaturn's neck: its sides, 3-7 cm above the cut (clear of the pale
    band the hoodie left, the beard under the chin and the hairline at the back)."""
    tex = texel_colours(head)
    if tex is None:
        return None
    idx = [v.index for v in head.data.vertices
           if 0.03 < (v.co - plane).dot(normal) < 0.07 and abs(v.co.x - centre.x) > 0.03]
    if len(idx) < 10:
        return None
    c = np.median(tex[idx], axis=0)
    return "#%02x%02x%02x" % tuple(int(round(float(x) * 255)) for x in np.clip(c, 0, 1))


def even_neck(objs, plane, normal, target_hex, centre, reach=0.06, back_reach=0.12, radius=0.015):
    """Even out the skin tone of Avaturn's neck (objs: the head and the neck carried on under the
    collar, sharing one material): Avaturn's skin turns paler in a band above where its clothes
    covered it (at the back, where the hood sat, well up the neck), and mirroring that band repeats
    it. Below the cut, and fading out over `reach` above it (`back_reach` at the back, where the band
    runs up to the hair), the skin is tinted so its local colour
    (averaged over `radius`) is `target_hex`, its own fine detail kept; hair and beard (much darker
    than the skin) are left as they are. The tint goes in a copy of the material (the hands and
    feet keep theirs). Returns how many vertices were tinted."""
    target = np.array([int(target_hex[i:i + 2], 16) for i in (1, 3, 5)], dtype=float) / 255
    pts, cols_src, owner = [], [], []
    for k, o in enumerate(objs):
        tex = texel_colours(o)
        if tex is None:
            return 0
        for v in o.data.vertices:
            if (v.co - plane).dot(normal) < max(reach, back_reach) + radius:
                pts.append(v.co.copy())
                cols_src.append(tex[v.index])
                owner.append((k, v.index))
    if not pts:
        return 0
    kd = KDTree(len(pts))
    for n_, c in enumerate(pts):
        kd.insert(c, n_)
    kd.balance()
    tints = [np.ones((len(o.data.vertices), 4), dtype=np.float32) for o in objs]
    n = 0
    for n_, c in enumerate(pts):
        d = (c - plane).dot(normal)
        off = Vector((c.x - centre.x, c.y - centre.y))
        back = min(1.0, max(0.0, 0.5 + 0.5 * off.y / max(off.length, 1e-6)))  # 0 front, 0.5 sides, 1 back
        here = reach + (back_reach - reach) * back * back
        if d >= here:
            continue
        local = np.mean([cols_src[j] for _, j, _ in kd.find_range(c, radius)], axis=0)
        t = 1.0 - max(0.0, d) / here
        w = t * t * (3 - 2 * t)
        lum = float(local @ np.array([0.2126, 0.7152, 0.0722])) / max(1e-3, float(target @ np.array([0.2126, 0.7152, 0.0722])))
        w *= min(1.0, max(0.0, (lum - 0.5) / 0.2))  # hair at the nape, the beard: not skin
        ratio = np.clip(target / np.maximum(local, 1e-3), 0.6, 1.6)
        k, vi = owner[n_]
        tints[k][vi, :3] = (1 + (ratio - 1) * w) ** 2.2  # linear, like the texture it multiplies
        n += 1
    mat = objs[0].active_material.copy()
    mat.name = "avaturn_head_material"
    nt = mat.node_tree
    bsdf = next(x for x in nt.nodes if x.type == "BSDF_PRINCIPLED")
    link = bsdf.inputs["Base Color"].links[0] if bsdf.inputs["Base Color"].links else None
    if link is None:
        return 0
    vc = nt.nodes.new("ShaderNodeVertexColor")
    vc.layer_name = "tint"
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "MULTIPLY"
    mix.inputs["Factor"].default_value = 1.0
    nt.links.new(link.from_socket, mix.inputs[6])
    nt.links.new(vc.outputs["Color"], mix.inputs[7])
    nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])
    for o, cols in zip(objs, tints):
        attr = o.data.color_attributes.new("tint", "FLOAT_COLOR", "POINT")
        attr.data.foreach_set("color", cols.ravel())
        o.data.materials.clear()
        o.data.materials.append(mat)
    return n


def tint_skin(body, base, colour, neck_colours, neck_plane, hold=0.08, band=0.08):
    """Vertex colours multiplying the skin texture (whose colour is `base`): the body's own colour
    everywhere, but the colour of Avaturn's neck (front and back) on the neck, `hold` below the join
    (all of it that shows above a collar), easing back over `band` below that, so the skin meets
    Avaturn's without a step and the neck doesn't pale towards the collar."""
    rgb = lambda h: np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], dtype=float)
    b0 = np.maximum(rgb(base), 1.0)
    c_body = rgb(colour) / b0
    c_front, c_back = rgb(neck_colours["front"]) / b0, rgb(neck_colours["back"]) / b0
    attr = body.data.color_attributes.new("tint", "FLOAT_COLOR", "POINT")
    cols = np.ones((len(body.data.vertices), 4), dtype=np.float32)
    for v in body.data.vertices:
        c = c_body
        if neck_plane is not None:
            plane, normal, yc = neck_plane
            d = (v.co - plane).dot(normal)
            t = 1.0 - min(1.0, max(0.0, (-d - hold) / band))
            w = t * t * (3 - 2 * t)
            u = min(1.0, max(0.0, 0.5 + (v.co.y - yc) / 0.12))  # 0 at the front of the neck, 1 at the back
            c = c_body + ((c_front + (c_back - c_front) * u) - c_body) * w
        # glTF vertex colours are linear; the texture's are sRGB: convert the factor
        cols[v.index, :3] = (c ** 2.2).clip(0, 1)
    attr.data.foreach_set("color", cols.ravel())
    mat = body.active_material
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    link = bsdf.inputs["Base Color"].links[0] if bsdf.inputs["Base Color"].links else None
    if link is None:
        return
    vc = nt.nodes.new("ShaderNodeVertexColor")
    vc.layer_name = "tint"
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "MULTIPLY"
    mix.inputs["Factor"].default_value = 1.0
    nt.links.new(link.from_socket, mix.inputs[6])
    nt.links.new(vc.outputs["Color"], mix.inputs[7])
    nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])


def fit_cuffs(garment, bones, margin=-0.003):
    """Long sleeves fitted to MakeHuman's arm can run past the Avaturn wrist over the hand: shorten
    each sleeve's forearm part along the forearm so its cuff ends `margin` past the wrist joint
    (negative: just above it, on the wrist bone, clear of the thumb)."""
    dom = dominant_bones(garment, PREFIX)
    out = {}
    for side in ("Left", "Right"):
        elbow, wrist = bones[side + "ForeArm"][0], bones[side + "Hand"][0]
        axis, length = (wrist - elbow).normalized(), (wrist - elbow).length
        idx = [i for i, b in enumerate(dom) if b and b.startswith(side) and ("ForeArm" in b or "Hand" in b)]
        if not idx:
            continue
        ds = {i: (garment.data.vertices[i].co - elbow).dot(axis) for i in idx}
        end = max(ds.values())
        if end <= length + margin + 0.003:
            continue
        k = (length + margin) / end
        for i, d in ds.items():
            if d > 0:
                garment.data.vertices[i].co -= axis * d * (1 - k)
        out[side.lower()] = round(end - length, 3)
    garment.data.update()
    return out


def hands_into_sleeves(hands, garment, bones, body=None, inside=0.025):
    """Avaturn's hand mesh runs well up the forearm (its own sleeve hid that part). Under a new long
    sleeve it would poke through: cut it cleanly `inside` the cuff. The hand is then all the skin
    there is at the cuff: the hidden body's forearm (joined to it at the wrist) only pokes through
    the cuff, so it goes too. No tucking: pulling the low-poly hand in by vertex makes shards."""
    dom = dominant_bones(garment, PREFIX)
    cuts, body_doomed = [], []
    for side, sign in (("Left", 1.0), ("Right", -1.0)):
        elbow, wrist = bones[side + "ForeArm"][0], bones[side + "Hand"][0]
        axis = (wrist - elbow).normalized()
        sl = [garment.data.vertices[i].co for i, b in enumerate(dom)
              if b and b.startswith(side) and ("ForeArm" in b or "Hand" in b)]
        if not sl:
            continue  # short sleeves: the forearm is the hidden body's, joined at the wrist
        along = lambda c: (c - elbow).dot(axis)
        radial = lambda c: (c - elbow) - axis * along(c)
        cuff = max(along(c) for c in sl)
        cuts.append((sign, elbow + axis * (cuff - inside), axis))
        if body is not None:
            body_doomed += [i for i, b in enumerate(dominant_bones(body, PREFIX))
                            if b and (b.startswith(side + "ForeArm") or b.startswith(side + "Hand"))]
        # The cuff opens a little wider than the wrist it ends at (by at most 8 mm: the thumb sticks
        # out beside the wrist and must not flare the sleeve).
        ring = sorted(radial(v.co).length for v in hands.data.vertices
                      if v.co.x * sign > 0 and cuff - 0.012 < along(v.co) < cuff)
        at_cuff = [radial(c).length for c in sl if along(c) > cuff - 0.012]
        if len(ring) >= 6 and at_cuff:
            want = min(ring[int(0.7 * (len(ring) - 1))] + 0.003, float(np.median(at_cuff)) * 1.2)
            for c in sl:
                d, r = along(c), radial(c)
                if d > cuff - 0.04 and 1e-4 < r.length < want:
                    t = min(1.0, (d - (cuff - 0.04)) / 0.03)
                    target = min(r.length + 0.008, r.length + (want - r.length) * t * t * (3 - 2 * t))
                    c += r.normalized() * (target - r.length)
            garment.data.update()
    before = len(hands.data.vertices)
    for sign, point, axis in cuts:
        b = bmesh.new()
        b.from_mesh(hands.data)
        faces = [f for f in b.faces if all(v.co.x * sign > 0 for v in f.verts)]
        geom = list({e for f in faces for e in f.edges}) + faces + list({v for f in faces for v in f.verts})
        bmesh.ops.bisect_plane(b, geom=geom, plane_co=point, plane_no=axis, clear_inner=True)
        stray = [v for v in b.verts if v.co.x * sign > 0 and (v.co - point).dot(axis) < -0.002 and not v.link_faces]
        bmesh.ops.delete(b, geom=stray, context="VERTS")
        b.to_mesh(hands.data)
        b.free()
    hands.data.update()
    if body is not None and body_doomed:
        delete_verts(body, body_doomed)
    return {"removed": before - len(hands.data.vertices), "forearm_removed": len(body_doomed)}


def body_skin(hex_colour, gain=1.13, soften=0.82):
    """The body's skin colour from an Avaturn skin texel. The same colour renders darker and redder on
    MakeHuman's skin texture than on Avaturn's (measured side by side in Blender), so it is lightened
    and softened to match. On the neck, right against Avaturn's skin, it renders pinker if softened:
    there it keeps its saturation (soften=1)."""
    rgb = np.array([int(hex_colour[i:i + 2], 16) for i in (1, 3, 5)], dtype=float)
    rgb = (rgb.mean() + soften * (rgb - rgb.mean())) * gain
    return "#%02x%02x%02x" % tuple(int(x) for x in np.clip(np.round(rgb), 0, 255))


# ---------------------------------------------------------------- build




def tucked_in(top, bottom, bones):
    """Is the top tucked into the bottom (a shirt into jeans, as Avaturn dressed it), or worn over it
    (a hoodie)? Most of the top below the bottom's waistband lies inside the bottom, or outside."""
    hips = bones["Hips"][0].z
    waist = [bottom.data.vertices[i].co.z for i in openings(bottom) if bottom.data.vertices[i].co.z > hips - 0.1]
    if not waist:
        return False
    band = float(np.median(waist))
    tree = BVHTree.FromPolygons([v.co.copy() for v in bottom.data.vertices], [tuple(q.vertices) for q in bottom.data.polygons])
    inside = outside = 0
    for v in top.data.vertices:
        if v.co.z < band - 0.015:
            hit, nrm, _, _ = tree.find_nearest(v.co, 0.05)
            if hit is not None:
                if (v.co - hit).dot(nrm) < 0:
                    inside += 1
                else:
                    outside += 1
    return inside > outside


CLOTH_ROUGHNESS = 0.85


def flat_normals(nt, bsdf, solid, sigma_of=60):
    """A dyed piece's normal map smoothed like its colour (dyed plain, a printed or quilted piece's
    relief stays): folds stay, stitching and quilting go. A copy: the outfit's other pieces keep it."""
    if bsdf is None or not bsdf.inputs["Normal"].is_linked:
        return
    nm = bsdf.inputs["Normal"].links[0].from_node
    if nm.type != "NORMAL_MAP" or not nm.inputs["Color"].is_linked:
        return
    tex = nm.inputs["Color"].links[0].from_node
    if tex.type != "TEX_IMAGE" or tex.image is None:
        return
    o = tex.image
    w, h = o.size
    px = np.empty(w * h * 4, dtype=np.float32)
    o.pixels.foreach_get(px)
    px = px.reshape(h, w, 4)
    if solid.shape != (h, w):
        solid = np.ones((h, w), bool)
    sig = w / sigma_of
    x = MA.smooth_within(px[..., 0] * 2 - 1, solid, sig)
    y = MA.smooth_within(px[..., 1] * 2 - 1, solid, sig)
    z = np.sqrt(np.clip(1 - x * x - y * y, 0, 1))
    px[..., 0], px[..., 1], px[..., 2] = x * 0.5 + 0.5, y * 0.5 + 0.5, z * 0.5 + 0.5
    img = MA.make_image(o.name + "_smooth", px)
    img.colorspace_settings.name = o.colorspace_settings.name
    tex.image = img


def dye_piece(obj, colour_hex, flatten, ma, matte=False):
    """Dye an Avaturn piece to colour_hex: its own texture's light and shade (folds, stitching, the
    knit) in the new colour (make_avatar's garment dye). The texture is shared with the rest of its
    outfit (a top with its trousers), so the piece gets a dyed copy of its own, averaged over the
    part its UVs use. A belt joined to it keeps its own colours (dyed with jeans, it went the jeans'
    pale grey, as if there were none). Returns the texture's name, or None if it has none (then its
    colour is set). matte: cloth (not a shoe's leather): its sheen goes (Avaturn's suit trousers
    are shot through with it, and dyed light grey they shone in streaks like plastic)."""
    mats = [m for m in obj.data.materials if m is not None]
    if not mats:
        return None
    orig = list(obj.data.materials)
    belt = belt_verts(obj)
    col = vertex_colours(obj) if belt else None
    if col is not None:  # (its loops are the trousers' cloth: they take the dye)
        own = np.median(col[[i for i in range(len(col)) if i not in belt]], axis=0)
        belt -= {i for c in islands(obj) if c[0] in belt
                 and float(np.linalg.norm(np.median(col[c], axis=0) - own)) < 0.25 for i in c}
    mat = mats[0].copy()
    mat.name = obj.name + "_dyed"
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    tex = None
    if bsdf is not None and bsdf.inputs["Base Color"].is_linked:
        tex = bsdf.inputs["Base Color"].links[0].from_node
        tex = tex if tex.type == "TEX_IMAGE" and tex.image is not None else None
    if matte and bsdf is not None:
        for link in list(bsdf.inputs["Roughness"].links):
            nt.links.remove(link)
        bsdf.inputs["Roughness"].default_value = CLOTH_ROUGHNESS
    if tex is None:
        if bsdf is not None:
            bsdf.inputs["Base Color"].default_value = (*ma.hex_rgb(colour_hex), 1.0)
        name = None
    else:
        img = tex.image
        w, h = img.size
        px = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(px)
        px = px.reshape(h, w, 4)
        px = ma.garment_texture_recoloured(px, colour_hex, flatten, ma.uv_texels(obj, px.shape), uv_cover(obj, w, h))
        tex.image = ma.make_image(obj.name + "_dyed", px)
        name = img.name
        if flatten:  # (its relief too: the joggers' quilted knees, in the normal map, still showed)
            flat_normals(nt, bsdf, px[..., 3] > 0.5)
    for i, m in enumerate(obj.data.materials):
        if m is not None:
            obj.data.materials[i] = mat
    if belt:
        slot = {}
        for q in obj.data.polygons:
            if all(i in belt for i in q.vertices) and orig[q.material_index] is not None:
                k = q.material_index
                if k not in slot:
                    obj.data.materials.append(orig[k])
                    slot[k] = len(obj.data.materials) - 1
                q.material_index = slot[k]
    return name


def vertex_colours(obj):
    """Each vertex's colour in the mesh's texture (sRGB, None without one)."""
    m = next((m for m in obj.data.materials if m is not None), None)
    b = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None) if m and m.node_tree else None
    if b is None or not b.inputs["Base Color"].is_linked or b.inputs["Base Color"].links[0].from_node.type != "TEX_IMAGE":
        return None
    img = b.inputs["Base Color"].links[0].from_node.image
    w, h = img.size
    px = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(h, w, 4)
    r, c = MA.uv_texels(obj, px.shape)
    vi = np.empty(len(obj.data.loops), dtype=np.int64)
    obj.data.loops.foreach_get("vertex_index", vi)
    out = np.zeros((len(obj.data.vertices), 3), dtype=np.float32)
    out[vi] = px[r, c, :3]
    return out


def loose_bands(top, bones, need_metal=True):
    """Vertices of the waist bands load_avaturn gave the top that are a belt (with a buckle: some
    of them metal): they don't touch the top itself and aren't its colour (a belt and its loops over an untucked shirt; a hoodie's ribbed
    hem is sewn to the hoodie, a shirt's tails are the shirt's cloth). Worn apart from their outfit,
    they go with its bottom ("jeans with a belt"), not the shirt."""
    co = [v.co for v in top.data.vertices]
    col = vertex_colours(top)
    if col is None:
        return []
    hips_z = bones["Hips"][0].z
    comps = islands(top)
    main = [i for c in comps if max(co[i].z for i in c) > hips_z + 0.1 for i in c]
    if not main:
        return []
    kd = KDTree(len(main))
    for n, i in enumerate(main):
        kd.insert(co[i], n)
    kd.balance()
    own = np.median(col[main], axis=0)
    bands = [c for c in comps if max(co[i].z for i in c) <= hips_z + 0.1
             and min(kd.find(co[i])[2] for i in c) > 0.002
             and float(np.linalg.norm(np.median(col[c], axis=0) - own)) > 0.15]

    def metal(c):  # a buckle's, a keeper's: small, grey
        m = np.median(col[c], axis=0)
        return (0.25 < float(m.mean()) < 0.85 and float(m.max() - m.min()) < 0.05
                and (Vector(np.max([co[i] for i in c], axis=0)) - Vector(np.min([co[i] for i in c], axis=0))).length < 0.08)
    if need_metal and not any(metal(c) for c in bands):  # no buckle, no belt (a layered top's white hem, under a
        # graphic tee, went with its cargo trousers as their belt: a white band at the waist)
        return []
    return [i for c in bands for i in c]


BELT = "fv_belt"  # (a bottom's vertices that are a belt, from the outfit's top)


def _flagged(obj, name):
    """The vertices whose boolean point attribute `name` is set."""
    a = obj.data.attributes.get(name)
    if a is None:
        return set()
    vals = [False] * len(obj.data.vertices)
    a.data.foreach_get("value", vals)
    return {i for i, x in enumerate(vals) if x}


def own_loops(bottom, bones):
    """A bottom's own belt loops (Avaturn's, a few where its outfit's shirt left them in sight):
    small pieces of its cloth, standing upright at the top of its waistband, apart from it."""
    _, high = waistband(bottom, bones)
    co = [v.co for v in bottom.data.vertices]
    col = vertex_colours(bottom)
    belt = belt_verts(bottom)
    own = np.median(col, axis=0) if col is not None else None
    out = []
    for c in islands(bottom):
        if len(c) > 300 or c[0] in belt:
            continue
        zs = [co[i].z for i in c]
        xs, ys = [co[i].x for i in c], [co[i].y for i in c]
        if not (0.015 < max(zs) - min(zs) < 0.07 and max(zs) > high - 0.03 and min(zs) > high - 0.1):
            continue
        if math.hypot(max(xs) - min(xs), max(ys) - min(ys)) > 0.035:
            continue
        if own is not None and float(np.linalg.norm(np.median(col[c], axis=0) - own)) > 0.25:
            continue  # (metal: a button, a rivet)
        out += c
    return out


def foreign_bands(bottom, bones, wide=0.15, apart=0.25):
    """Bands round the waist of a bottom that are another garment's: Avaturn's joggers carry the
    hem of the leather jacket they came with across the back (brown; dyed with the joggers, from
    the jacket's texels, it came out a white band over a gap, as if torn). An island of the bottom
    `wide` across or more, at the waist, unlike the bottom's own colour (`apart`, sRGB); not a belt
    or its loops (the belt joined to it is marked; loops are the trousers' cloth)."""
    col = vertex_colours(bottom)
    if col is None:
        return []
    belt = belt_verts(bottom)
    comps = islands(bottom)
    big = max(comps, key=len)
    own = np.median(np.concatenate([col[c] for c in comps if len(c) >= 0.1 * len(big)]), axis=0)
    co = [v.co for v in bottom.data.vertices]
    hips_z = bones["Hips"][0].z
    out = []
    for c in comps:
        if c is big or any(i in belt for i in c):
            continue
        xs = [co[i].x for i in c]
        if (max(xs) - min(xs) >= wide and min(co[i].z for i in c) > hips_z - 0.1
                and float(np.linalg.norm(np.median(col[c], axis=0) - own)) > apart):
            out.extend(c)
    return out


def belt_verts(obj):
    """The vertices of a bottom that are a belt (set where the belt joined it)."""
    a = obj.data.attributes.get(BELT)
    if a is None:
        return set()
    vals = [False] * len(obj.data.vertices)
    a.data.foreach_get("value", vals)
    return {i for i, x in enumerate(vals) if x}


def join_into(dst, src):
    """Join mesh src into dst (src goes)."""
    with bpy.context.temp_override(active_object=dst, object=dst, selected_objects=[dst, src],
                                   selected_editable_objects=[dst, src]):
        bpy.ops.object.join()


def _srgb_linear(c):
    c = np.asarray(c, dtype=np.float32)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def underwear_as(body, bottom, bones, low=None):
    """The bare body's underwear (a dark grey in its texture, hips to thighs) where it might show:
    a gap between the top's hem and a bottom with a lower waist (suit trousers under an untucked
    shirt) showed a dark band. Those faces take the bottom's own average colour instead, so a gap
    reads as its waistband. low: none below that height change (up a leg cut short, the recoloured
    faces' edge round the thigh showed in jagged steps: the underwear's own is smooth). Returns how
    many faces changed."""
    def texture(obj):
        m = next((m for m in obj.data.materials if m is not None), None)
        b = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None) if m and m.node_tree else None
        if b is None or not b.inputs["Base Color"].is_linked:
            return None, b
        t = b.inputs["Base Color"].links[0].from_node
        if t.type != "TEX_IMAGE" or t.image is None:
            return None, b
        w, h = t.image.size
        px = np.empty(w * h * 4, dtype=np.float32)
        t.image.pixels.foreach_get(px)
        return px.reshape(h, w, 4), b

    body_px, _ = texture(body)
    if body_px is None:
        return 0
    px, b = texture(bottom)
    if px is not None:
        r, c = MA.uv_texels(bottom, px.shape)
        colour = _srgb_linear(px[r, c, :3].mean(0))
    elif b is not None:
        colour = np.array(b.inputs["Base Color"].default_value[:3], dtype=np.float32)
    else:
        return 0
    hips_z = bones["Hips"][0].z
    h, w = body_px.shape[:2]
    uvl = body.data.uv_layers.active.data
    dark = []
    for poly in body.data.polygons:
        ctr = poly.center
        if not (max(hips_z - 0.3, low or -1.0) < ctr.z < hips_z + 0.15 and abs(ctr.x) < 0.2):
            continue
        for li in poly.loop_indices:
            u, v = uvl[li].uv
            t = body_px[int((v % 1) * (h - 1)), int((u % 1) * (w - 1)), :3]
            # (grey, dark or light: the underwear's elastic band at its top is pale grey, and a face of
            # it left as it was stood in a pale patch above low joggers)
            if t.max() - t.min() < 0.05 and (t.max() < 0.26 or t.min() > 0.4):
                dark.append(poly.index)
                break
    if not dark:
        return 0
    mat = bpy.data.materials.new("waistband")
    mat.use_nodes = True
    bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (*colour.tolist(), 1.0)
    bsdf.inputs["Roughness"].default_value = 0.85
    body.data.materials.append(mat)
    slot = len(body.data.materials) - 1
    for i in dark:
        body.data.polygons[i].material_index = slot
    return len(dark)


def underlap(top, below_z, width=0.015, reach=0.03):
    """A shirt's front opening below `below_z`: its button panels part a few millimetres below the
    last button (Avaturn left the gap behind the belt's buckle), showing what is behind. The panel
    lying further back gets a flap `width` wide along that edge, reaching in behind the other one.
    Returns how many faces were added."""
    bm = bmesh.new()
    bm.from_mesh(top.data)
    uv = bm.loops.layers.uv.active
    seen, added = set(), 0
    for e0 in list(bm.edges):
        if not e0.is_boundary or e0 in seen:
            continue
        loop, todo = [], [e0]
        while todo:
            e = todo.pop()
            if e in seen:
                continue
            seen.add(e)
            loop.append(e)
            todo.extend(e2 for v in e.verts for e2 in v.link_edges if e2.is_boundary and e2 not in seen)
        low = [e for e in loop if all(v.co.z < below_z for v in e.verts)]
        lv = {v for e in low for v in e.verts}
        if len(lv) < 4:
            continue
        xs = sorted(v.co.x for v in lv)
        cx = xs[len(xs) // 2]
        cy = sum(v.co.y for v in lv) / len(lv)
        if abs(cx) > 0.03 or cy > -0.05 or xs[-1] - xs[0] > 2 * reach:
            continue  # not a front opening down the middle
        sides = {s: [e for e in low if all((v.co.x < cx) == (s < 0) for v in e.verts)] for s in (-1, 1)}
        depth = {s: sum(v.co.y for e in es for v in e.verts) / max(1, 2 * len(es)) for s, es in sides.items()}
        back = max(sides, key=lambda s: depth[s] if sides[s] else -9)
        edges = sides[back]
        if not edges:
            continue
        src = {v: v for e in edges for v in e.verts}
        out = bmesh.ops.extrude_edge_only(bm, edges=edges)
        new_v = [g for g in out["geom"] if isinstance(g, bmesh.types.BMVert)]
        new_f = [f for f in {f for v in new_v for f in v.link_faces}]
        for v in new_v:  # find the edge vertex it came from: the same place before moving
            o = min(src, key=lambda x: (x.co - v.co).length)
            v.co.x -= back * width
            v.co.y += 0.001
            for f in new_f:
                for lp in f.loops:
                    if lp.vert is v or lp.vert is o:
                        old = next((x for x in o.link_loops if x.face not in new_f), None)
                        if uv is not None and old is not None:
                            lp[uv].uv = old[uv].uv
        for f in new_f:
            f.material_index = next((x.face.material_index for x in f.loops[0].vert.link_loops if x.face not in new_f), 0)
        added += len(new_f)
    bm.normal_update()
    bm.to_mesh(top.data)
    bm.free()
    top.data.update()
    return added


def covered_pieces(bottom, top, margin=0.015):
    """Pieces of the bottom that lie wholly above the top's hem, under a top hanging over it (a belt,
    its buckle and loops, the waistband): hidden anyway, and where the top dips (behind a buckle
    in its own outfit) they poke through it. Returns their vertices."""
    hem = min(v.co.z for v in top.data.vertices)
    co = [v.co for v in bottom.data.vertices]
    return [i for comp in islands(bottom) if min(co[i].z for i in comp) > hem + margin for i in comp]


UNTUCKED_HEM = -0.06  # (m from the hips joint) an untucked top's hem at least this low: halfway down
# the fly (over low jeans, 5 cm below their top was still level with the waistband)


def lift_out(garment, under, centre, gap=0.006, reach=0.1, together=0.012, only=None):
    """Move a garment's vertices out past every layer of `under` straight out from the body's axis
    (through `centre`, upright) within `reach`, to `gap` beyond the last: nearest-surface tests are
    fooled by a piece folded double (the inner layer faces in). Nearby vertices move as one, as in
    lift_over. only(co): just the garment there. Returns vertices moved."""
    tree = BVHTree.FromPolygons([v.co.copy() for v in under.data.vertices],
                                [tuple(q.vertices) for q in under.data.polygons])
    verts = garment.data.vertices
    lift = {}
    for v in verts:
        if only is not None and not only(v.co):
            continue
        d = Vector((v.co.x - centre.x, v.co.y - centre.y, 0.0))
        if d.length < 1e-4:
            continue
        d.normalize()
        o, left, last = v.co.copy(), reach, None
        while left > 0:
            hit, _, _, dist = tree.ray_cast(o, d, left)
            if hit is None:
                break
            last = hit
            o = hit + d * 1e-4
            left -= dist + 1e-4
        if last is not None:
            lift[v.index] = (last - v.co).dot(d) * d + d * gap
    if not lift:
        return 0
    kd = KDTree(len(lift))
    for i in lift:
        kd.insert(verts[i].co, i)
    kd.balance()
    moves = {}
    for v in verts:
        near = kd.find_range(v.co, together)
        if near:
            moves[v.index] = max((lift[j] for _, j, _ in near), key=lambda m: m.length)
    for i, m in moves.items():
        verts[i].co += m
    garment.data.update()
    return len(moves)


def hang_over(top, bottom, bones, hang=0.12, start=0.25, bins=24):
    """An untucked shirt: Avaturn's tops end a few centimetres below the waistband (a shirt then
    looks tucked in, its hem at the belt). The torso below the navel (`start` above the hips joint)
    is drawn out downwards until the hem is `hang` below the top of the bottom; sleeves stay as they
    are, and small pieces on it (buttons) move whole instead of stretching. Round the body, each way
    (`bins` of them) is drawn out to its own hem: by the lowest point alone, a hem lower in front
    left the back at the waistband, and the trousers' edge showed over it in notches. The caller
    lifts it off the bottom afterwards. Returns how far the hem moved (m), most."""
    co = [v.co for v in top.data.vertices]
    hips = bones["Hips"][0]
    hz = hips.z
    waist = max((v.co.z for v in bottom.data.vertices if abs(v.co.z - hz) < 0.3), default=None)
    dom = dominant_bones(top)
    torso = [i for i, b in enumerate(dom) if not (b and ("Arm" in b or "Hand" in b))]
    if waist is None or not torso:
        return 0.0
    zs = hz + start
    want = min(waist - hang, hz + UNTUCKED_HEM)
    way = lambda c: (math.atan2(c.y - hips.y, c.x - hips.x) + math.pi) / (2 * math.pi) * bins
    hem_at = [None] * bins
    for i in torso:
        if co[i].z < zs:
            b = int(way(co[i])) % bins
            hem_at[b] = co[i].z if hem_at[b] is None else min(hem_at[b], co[i].z)
    if all(h is None for h in hem_at):
        return 0.0
    mid = float(np.median([h for h in hem_at if h is not None]))
    hem_at = [h if h is not None and h < mid + 0.06 else None for h in hem_at]  # (a side slit, its
    # hem 15 cm up: drawn out to the rest, its neighbours were too, the front's into the trousers)
    for _ in range(bins):  # (a way with none of the torso below the navel: its neighbours')
        hem_at = [h if h is not None else next((hem_at[(b + d) % bins] for d in (1, -1, 2, -2) if hem_at[(b + d) % bins] is not None), None)
                  for b, h in enumerate(hem_at)]
    moved = max(h - want for h in hem_at)
    if moved <= 0:
        return 0.0
    ks = [(zs - want) / (zs - h) if want < h < zs else 1.0 for h in hem_at]
    for _ in range(3):  # (evened out between ways: no step in the hem)
        ks = [(ks[b - 1] + 2 * ks[b] + ks[(b + 1) % bins]) / 4 for b in range(bins)]

    def k_at(c):
        t = way(c) - 0.5
        b0, f = math.floor(t), t - math.floor(t)
        return ks[b0 % bins] * (1 - f) + ks[(b0 + 1) % bins] * f
    is_torso = set(torso)
    new_z = {i: zs - (zs - co[i].z) * k_at(co[i]) for i in torso if co[i].z < zs}
    for comp in islands(top):
        if not any(i in new_z for i in comp):
            continue
        size = max(co[i].z for i in comp) - min(co[i].z for i in comp)
        if len(comp) <= 80 and size < 0.03:  # a button: moves whole, with its middle
            mid = sum(co[i].z for i in comp) / len(comp)
            k = k_at(sum((co[i] for i in comp), Vector()) / len(comp))
            shift = (zs - (zs - mid) * k) - mid if mid < zs else 0.0
            for i in comp:
                if i in is_torso:
                    co[i].z += shift
        else:
            for i in comp:
                if i in new_z:
                    co[i].z = new_z[i]
    top.data.update()
    return round(moved, 3)


def hang_straight(top, bones, below_z, full_z, bins=48, step=0.01):
    """After a top is lifted over the trousers, the part over them stands out a few millimetres and
    the part above doesn't: a ridge across it, and a band of other shading. Round the body, the
    top's outer surface is made never to narrow going down from `below_z` (fully from `full_z`,
    the top of the trousers, fading out up to `below_z`): it hangs straight, as cloth does. Every
    layer at a place moves alike (a placket's two panels stay apart). Returns how many moved."""
    hips = bones["Hips"][0]
    dom = dominant_bones(top)
    verts = top.data.vertices
    idx = [i for i, v in enumerate(verts) if v.co.z < below_z and not (dom[i] and ("Arm" in dom[i] or "Hand" in dom[i]))]
    if not idx:
        return 0
    polar = {}
    for i in idx:
        d = verts[i].co - hips
        polar[i] = (math.atan2(d.y, d.x), math.hypot(d.x, d.y))
    lo = min(verts[i].co.z for i in idx)
    rows = int((below_z - lo) / step) + 1
    surface = np.zeros((bins, rows))  # outer radius per direction and height
    for i in idx:
        b = int((polar[i][0] + math.pi) / (2 * math.pi) * bins) % bins
        r = int((verts[i].co.z - lo) / step)
        surface[b, r] = max(surface[b, r], polar[i][1])
    for b in range(bins):  # rows with no points take the row below's
        for r in range(1, rows):
            if surface[b, r] == 0:
                surface[b, r] = surface[b, r - 1]
    straight = np.maximum.accumulate(surface, axis=1)  # from the hem up: never narrower than below
    moved = 0
    for i in idx:
        v = verts[i]
        b = int((polar[i][0] + math.pi) / (2 * math.pi) * bins) % bins
        r = int((v.co.z - lo) / step)
        out = straight[b, r] - surface[b, r]
        w = 1.0 if v.co.z <= full_z else max(0.0, (below_z - v.co.z) / max(below_z - full_z, 1e-6))
        if out * w > 1e-4:
            ang, rad = polar[i]
            rad += out * w
            v.co.x, v.co.y = hips.x + rad * math.cos(ang), hips.y + rad * math.sin(ang)
            moved += 1
    top.data.update()
    return moved


def in_v(neck, half=0.09, depth=0.14):
    """Where a shirt's open V is, below the neck joint at the front: skin seen through it at an angle.
    With the skin under the shirt deleted there, the camera looked past the kept skin's jagged edge
    into the shirt's dark inside, a shard at the V's tip."""
    return lambda co: abs(co.x - neck.x) < half and neck.z - depth < co.z < neck.z and co.y < neck.y


def seen_in_v(body, garment, neck, margin=0.02):
    """in_v, only for skin seen from the front through the garment's opening, or within `margin` of
    it: kept all over the box, the chest under a shirt tucked in (not lifted off the skin) showed
    through it in patches. Call before any skin goes."""
    box = in_v(neck)
    tree = BVHTree.FromPolygons([v.co.copy() for v in garment.data.vertices],
                                [tuple(q.vertices) for q in garment.data.polygons])
    fwd = Vector((0, -1, 0))
    seen = [v.co.copy() for v in body.data.vertices  # (with cloth just behind, it pokes out through it)
            if box(v.co) and tree.ray_cast(v.co + fwd * 0.0005, fwd, 0.3)[0] is None
            and tree.ray_cast(v.co, -fwd, 0.03)[0] is None]
    if not seen:
        return lambda co: False
    kd = KDTree(len(seen))
    for i, c in enumerate(seen):
        kd.insert(c, i)
    kd.balance()
    return lambda co: box(co) and kd.find(co)[2] < margin


def push_kept_pokes(body, garment, far=0.02, gap=0.004, reach=0.02):
    """Skin no clean-up may delete (KEEP: the neck's foot) still poking out through the garment away
    from its openings (a speck by the back of a collar) goes just under it. Returns how many moved."""
    g = body.vertex_groups.get(KEEP)
    if g is None:
        return 0
    tree = BVHTree.FromPolygons([v.co.copy() for v in garment.data.vertices],
                                [tuple(q.vertices) for q in garment.data.polygons])
    rim = skin_openings(body, garment, tree)
    if not rim:
        return 0
    kd = KDTree(len(rim))
    for i in rim:
        kd.insert(garment.data.vertices[i].co, i)
    kd.balance()
    moved = 0
    for v in body.data.vertices:
        if not any(x.group == g.index and x.weight > 0 for x in v.groups):
            continue
        hit, nrm, _, _ = tree.find_nearest(v.co, reach)
        if hit is None or kd.find(hit)[2] < far:
            continue
        d = (v.co - hit).dot(nrm)
        if d > -gap and v.normal.dot(nrm) > 0.3:
            v.co -= nrm * (d + gap)
            moved += 1
    body.data.update()
    return moved


def behind_front(body, garment, where, within=0.04, gap=0.005):
    """Skin (where(co)) with the garment's cloth in front of it, seen from the front, goes back to
    `gap` behind that cloth: kept under a shirt's open V, the chest poked through its front panels.
    Returns how many moved."""
    tree = BVHTree.FromPolygons([v.co.copy() for v in garment.data.vertices],
                                [tuple(q.vertices) for q in garment.data.polygons])
    fwd = Vector((0, -1, 0))
    moved = 0
    for v in body.data.vertices:
        if not where(v.co):
            continue
        hit = tree.ray_cast(v.co + fwd * 0.0005, fwd, within)[0]
        if hit is not None and v.co.y < hit.y + gap:
            v.co.y = hit.y + gap
            moved += 1
    body.data.update()
    return moved


FULL_SLEEVE = 0.93  # a long sleeve's end, as a share of the way from the elbow to the wrist joint
ROLL_AT = 0.32     # where a rolled-up sleeve's roll ends, likewise


def forearm(bones, side):
    """The forearm's axis (elbow joint to wrist joint) and two directions round it."""
    el, wr = bones[side + "ForeArm"][0], bones[side + "Hand"][0]
    ax = wr - el
    length = ax.length
    ax = ax / length
    u = ax.cross(Vector((0, 1, 0)))
    if u.length < 1e-6:
        u = ax.cross(Vector((1, 0, 0)))
    u.normalize()
    return el, ax, length, u, ax.cross(u)


def sleeve_of(top, dom, side, frame):
    """A top's sleeve on one side: its sleeve's piece (the island mostly on that side's arm), and
    the pieces past the elbow that are all forearm and hand (a rolled sleeve's roll, a cuff)."""
    el, ax, length, _, _ = frame
    arm = (side + "Arm", side + "ForeArm")
    best, extras = None, []
    for comp in islands(top):
        n = sum(1 for i in comp if dom[i] in arm)
        if n > len(comp) / 2 and (best is None or n > best[0]):
            best = (n, comp)
    for comp in islands(top):
        if best and comp is best[1] or len(comp) > 600:
            continue
        if all(dom[i] and dom[i].startswith((side + "ForeArm", side + "Hand")) for i in comp) and \
                sum((top.data.vertices[i].co - el).dot(ax) for i in comp) / len(comp) > 0:
            extras += comp
    return (best[1] if best else None), extras


def sleeve_end(bm, sleeve, frame, band=0.2):
    """The end of a sleeve's piece, as a chain of vertices round the arm (open where the sleeve's
    seam is), with each one's face beside it: its boundary edges that run round the arm, near its
    furthest point down the forearm."""
    el, ax, length, _, _ = frame
    t = lambda v: (v.co - el).dot(ax) / length
    s = set(sleeve)
    bm.verts.ensure_lookup_table()
    far = max(t(bm.verts[i]) for i in sleeve)
    edges = [e for e in bm.edges if e.is_boundary and all(v.index in s and t(v) > far - band for v in e.verts)
             and abs((e.verts[1].co - e.verts[0].co).normalized().dot(ax)) < 0.6]
    nxt = {}
    for e in edges:
        for v in e.verts:
            nxt.setdefault(v, []).append(e)
    if not edges:
        return [], {}
    start = next((v for v, es in nxt.items() if len(es) == 1), edges[0].verts[0])
    chain, seen, v = [start], set(), start
    while True:
        e = next((e for e in nxt[v] if e not in seen), None)
        if e is None:
            break
        seen.add(e)
        v = e.other_vert(v)
        if v is start:
            chain.append(v)
            break
        chain.append(v)
    faces = {}
    for a, b in zip(chain, chain[1:]):
        e = next(e for e in a.link_edges if e.other_vert(a) is b)
        faces[(a, b)] = e.link_faces[0]
    return chain, faces


def build_sleeve(top, body, side, frame, rings, mode, bm=None):
    """Lengthen (mode "full") a sleeve that ends on the forearm down to the wrist with a cuff, or
    (mode "rolled") cut a long one below the elbow and roll it up. New cloth goes round the arm by
    the user's own forearm (rays from the arm's axis to the bare body's skin) at the sleeve's own
    ease, takes its colour from the sleeve's end, and moves with the forearm's bones as the skin
    under it does. Returns how many vertices were made."""
    el, ax, length, u, w = frame
    tree = BVHTree.FromPolygons([v.co.copy() for v in body.data.vertices],
                                [tuple(q.vertices) for q in body.data.polygons])
    kd = KDTree(len(body.data.vertices))
    for v in body.data.vertices:
        kd.insert(v.co, v.index)
    kd.balance()
    names = {g.index: g.name for g in body.vertex_groups}

    def polar(co):
        d = co - el
        t = d.dot(ax) / length
        r = d - ax * d.dot(ax)
        return t, math.atan2(r.dot(w), r.dot(u)), r.length

    def skin(theta, t, fallback):
        d = u * math.cos(theta) + w * math.sin(theta)
        hit = tree.ray_cast(el + ax * (t * length), d, 0.2)
        return hit[3] if hit[0] is not None else fallback

    bm = bmesh.new()
    bm.from_mesh(top.data)
    dom = dominant_bones(top)
    sleeve, extras = sleeve_of(top, dom, side, frame)
    if sleeve is None:
        bm.free()
        return 0
    bm.verts.ensure_lookup_table()
    t_of = lambda i: (bm.verts[i].co - el).dot(ax) / length
    far = max(t_of(i) for i in sleeve)
    reach = max([far] + [t_of(i) for i in extras])  # (a cuff of its own goes on past the sleeve; a roll doesn't)
    if mode == "full":
        if not 0.0 < far or reach >= FULL_SLEEVE - 0.15:
            bm.free()
            return 0  # short sleeves stay short; long ones are long already
        gone = extras
    else:
        if reach < FULL_SLEEVE - 0.15:
            bm.free()
            return 0  # rolled up already, or short
        gone = extras
    # where each new piece of cloth takes its colour from: the sleeve as it was (with its cuff, for
    # a roll; without the roll, for a sleeve let down)
    src = bm.copy()
    if mode == "full" and extras:
        src.verts.ensure_lookup_table()
        bmesh.ops.delete(src, geom=[src.verts[i] for i in set(extras)], context="VERTS")
    src.faces.ensure_lookup_table()
    src_tree = BVHTree.FromBMesh(src)
    src_uv = src.loops.layers.uv.active

    def uv_at(theta, t, fallback):
        d = u * math.cos(theta) + w * math.sin(theta)
        loc, _, fi, _ = src_tree.ray_cast(el + ax * (t * length), d, 0.25)
        if loc is None:
            return fallback
        f = src.faces[fi]
        wts = poly_3d_calc([l.vert.co for l in f.loops], loc)
        return sum((l[src_uv].uv * x for l, x in zip(f.loops, wts)), Vector((0.0, 0.0)))

    sv = [bm.verts[i] for i in sleeve]
    if gone:
        bmesh.ops.delete(bm, geom=[bm.verts[i] for i in set(gone)], context="VERTS")
    if mode == "rolled":  # cut straight across the arm (its vertices are far apart: cut by them, it was jagged)
        geom = sv + list({e for v in sv for e in v.link_edges}) + list({f for v in sv for f in v.link_faces})
        bmesh.ops.bisect_plane(bm, geom=geom, plane_co=el + ax * ((ROLL_AT - 0.04) * length), plane_no=ax,
                               clear_outer=True)
    bm.to_mesh(top.data)
    bm.free()
    top.data.update()
    sleeve, _ = sleeve_of(top, dominant_bones(top), side, frame)  # (its indices moved)
    bm = bmesh.new()
    bm.from_mesh(top.data)
    chain, faces = sleeve_end(bm, sleeve, frame)
    if len(chain) < 4:
        bm.free()
        return 0
    uvl = bm.loops.layers.uv.active
    dfl = bm.verts.layers.deform.verify()
    groups = {g.name: g.index for g in top.vertex_groups}
    cols = []
    for k, a in enumerate(chain):  # each column's start: place, ease, colour
        t0, th, r0 = polar(a.co)
        e0 = max(r0 - skin(th, t0, r0 - 0.012), 0.006)
        f = faces.get((a, chain[k + 1])) if k + 1 < len(chain) else faces.get((chain[k - 1], a))
        lp = next(l for l in f.loops if l.vert is a)
        cols.append({"v": a, "t": t0, "th": th, "e": e0, "uv": lp[uvl].uv.copy(), "mat": f.material_index})
    if len(cols) > 3 and (chain[0].co - chain[-1].co).length < 0.012 and chain[0] is not chain[-1]:
        # the sleeve's seam: its two edges meet at the end, so the new cloth's do too (apart, a dark
        # slit ran down the let-down sleeve)
        a0, a1 = cols[0]["th"], cols[-1]["th"]
        mid = a0 + math.atan2(math.sin(a1 - a0), math.cos(a1 - a0)) / 2
        cols[0]["th"] = cols[-1]["th"] = mid
        cols[0]["e"] = cols[-1]["e"] = (cols[0]["e"] + cols[-1]["e"]) / 2
    for _ in range(3):  # the ease at the end is uneven round the arm (folds): even it out
        es = [c["e"] for c in cols]
        for k in range(1, len(cols) - 1):
            cols[k]["e"] = (es[k - 1] + 2 * es[k] + es[k + 1]) / 4
    specs = rings(cols, length)
    made = 0
    prev = [c["v"] for c in cols]
    rows = []  # each new face and its row
    at = {}  # each new vertex: its angle round the arm and where its colour comes from down the sleeve
    turn = lambda a, b: math.atan2(math.sin(b - a), math.cos(b - a))
    for k, spec in enumerate(specs, start=1):
        cur = []
        for c, (t, extra, t_src) in zip(cols, spec):
            s_ = skin(c["th"], t, c.get("last", 0.04))
            c["last"] = s_
            d = u * math.cos(c["th"]) + w * math.sin(c["th"])
            nv = bm.verts.new(el + ax * (t * length) + d * (s_ + extra))
            at[nv] = (c["th"], t_src)
            _, i, _ = kd.find(nv.co)
            for g in body.data.vertices[i].groups:
                n = names.get(g.group)
                if n is None or g.weight <= 0:
                    continue
                if n not in groups:
                    groups[n] = top.vertex_groups.new(name=n).index
                nv[dfl][groups[n]] = g.weight
            cur.append(nv)
            made += 1
        for j in range(len(cols) - 1):
            a, b = prev[j], prev[j + 1]
            f0 = faces.get((cols[j]["v"], cols[j + 1]["v"]))
            if f0 is None:
                continue
            ab = any(l.vert is cols[j]["v"] and l.link_loop_next.vert is cols[j + 1]["v"] for l in f0.loops)
            quad = [b, a, cur[j], cur[j + 1]] if ab else [a, b, cur[j + 1], cur[j]]
            try:
                f = bm.faces.new(quad)
            except ValueError:
                continue
            f.material_index = f0.material_index
            f.smooth = True
            rows.append((f, k))
            # Colours: the first row's from the sleeve face it carries on; the others' sampled a little
            # inside this face's own stretch round the arm (sampled on a column, the sample could
            # land across one of the texture's seams: the face then spanned the texture, a dark slit)
            mid = cols[j]["th"] + turn(cols[j]["th"], cols[j + 1]["th"]) / 2
            for l in f.loops:
                if l.vert in (a, b) and k == 1:
                    l[uvl].uv = next(x[uvl].uv for x in f0.loops if x.vert is l.vert)
                elif mode == "full":  # let down: the strip carries on the sleeve face above it, its
                    # colours from inside that face only (sampled further up, they crossed the
                    # texture's seams: dark slits, and a herringbone where they were mirrored)
                    end = cols[j]["v"] if l.vert in (a, cur[j]) else cols[j + 1]["v"]
                    lp = next(x for x in f0.loops if x.vert is end)
                    inner = lp.link_loop_prev if lp.link_loop_prev.vert not in (cols[j]["v"], cols[j + 1]["v"])                         else lp.link_loop_next
                    l[uvl].uv = lp[uvl].uv.lerp(inner[uvl].uv, 0.5 * k / len(specs))
                else:
                    th, ts = at[l.vert]
                    jj = j if l.vert in (a, cur[j]) else j + 1
                    l[uvl].uv = uv_at(th + turn(th, mid) * 0.3, ts, cols[jj]["uv"])
        prev = cur
    if mode == "rolled":  # the roll goes down past the cut and back up over it, its faces wound the
        # same way all through: the turned-back layer faced the arm, and with its corners' normals
        # shared across the folds, the app shaded the roll in black streaks. Each faces out (the
        # top row, the roll's lip, faces up the arm), and its folds are sharp
        for f, k in rows:
            f.normal_update()
            c = f.calc_center_median() - el
            radial = c - ax * c.dot(ax)
            out_ = -ax if k == len(specs) else radial
            if f.normal.dot(out_) < 0:
                f.normal_flip()
        fold = {}
        for f, k in rows:
            fold.setdefault(k, set()).update(f.verts)
        for k in (1, len(specs) - 1):  # (the rings at the roll's foot and at its lip)
            ring = fold.get(k, set()) & fold.get(k + 1, set())
            for f, kk in rows:
                if kk in (k, k + 1):
                    for e in f.edges:
                        if e.verts[0] in ring and e.verts[1] in ring:
                            e.smooth = False
    bm.to_mesh(top.data)
    bm.free()
    src.free()
    top.data.update()
    return made


def long_rings(cols, length, step=0.02, ease=0.013, cuff=0.004):
    """Rings from a sleeve's end down to FULL_SLEEVE, easing toward `ease` off the skin, then a
    cuff: the sleeve's edge turned in, so it has a thickness."""
    t_end = FULL_SLEEVE
    n = max(2, math.ceil((t_end - min(c["t"] for c in cols)) * length / step))
    out = []
    for k in range(1, n + 1):
        f = k / n
        out.append([(c["t"] + (t_end - c["t"]) * f, c["e"] + (ease + (cuff if f > 0.8 else 0) - c["e"]) * f,
                     c["t"] - (t_end - c["t"]) * f) for c in cols])  # (coloured as the sleeve above, mirrored)
    out.append([(t_end, ease + cuff - 0.004, c["t"] - (t_end - c["t"])) for c in cols])
    out.append([(t_end - 0.025 / length, ease - 0.003, c["t"] - (t_end - c["t"])) for c in cols])
    return out


def roll_rings(cols, length, width=0.065):
    """A roll round a sleeve cut at ROLL_AT: out past the cut's edge and back up over it."""
    t0, up = ROLL_AT, width / length
    s = lambda m: t0 + m / length  # the cloth's own place, unrolled, down the sleeve as it was
    return [[(t0, c["e"] + 0.004, s(0.0)) for c in cols],
            [(t0 + 0.008 / length, c["e"] + 0.011, s(0.012)) for c in cols],
            [(t0 - up * 0.5, c["e"] + 0.016, s(0.012 + width * 0.5)) for c in cols],
            [(t0 - up, c["e"] + 0.014, s(0.012 + width)) for c in cols],
            [(t0 - up - 0.004 / length, c["e"] + 0.006, s(0.02 + width)) for c in cols]]


def drop_under_layer(top, bones, past=0.3, apart=0.2, near=0.09):
    """A tee layered over a long-sleeved top, worn as a plain T-shirt: the top under it goes (its
    sleeves down the forearms, its band at the neck and below the hem). Dyed one colour with the
    tee, it was long sleeves. The under-layer is the colour of the pieces reaching down the
    forearms, unlike the rest; pieces nearer that colour than the tee's go. Returns how many
    vertices went (0: one garment, its sleeves long)."""
    col = vertex_colours(top)
    if col is None:
        return 0
    co = [v.co.copy() for v in top.data.vertices]
    comps = islands(top)
    frames = [forearm(bones, side) for side in ("Left", "Right")]

    def down_arm(i):  # on a forearm, past the elbow (not the hem beside it, the arms hanging down)
        for el, ax, length, _, _ in frames:
            d = co[i] - el
            along = d.dot(ax)
            if along / length > past and (d - ax * along).length < near:
                return True
        return False

    far = [c for c in comps if any(down_arm(i) for i in c)]
    rest = [c for c in comps if not any(down_arm(i) for i in c)]
    if not far or not rest:
        return 0
    under = np.median(col[[i for c in far for i in c]], axis=0)
    tee = np.median(col[[i for c in rest for i in c]], axis=0)
    if float(np.linalg.norm(under - tee)) < apart:
        return 0
    gone = [i for c in comps for m in [np.median(col[c], axis=0)]
            if np.linalg.norm(m - under) < np.linalg.norm(m - tee) for i in c]
    return delete_verts(top, gone)


def sleeves_as(top, body, bones, mode, slim=0.004):
    """Both of a top's sleeves full length ("full") or rolled up ("rolled"), whatever its outfit
    had. Under a sleeve rolled up, the elbow and forearm are `slim` slimmer (specks of skin showed
    through the sleeve over the roll). Returns how many vertices were made on each side."""
    out = {}
    dom = dominant_bones(body)
    for side in ("Left", "Right"):
        frame = forearm(bones, side)
        out[side] = made = build_sleeve(top, body, side, frame, long_rings if mode == "full" else roll_rings, mode)
        if mode == "rolled" and made:
            el, ax, length, _, _ = frame
            lo, hi = -0.25, ROLL_AT - 0.03
            for i, v in enumerate(body.data.vertices):
                if dom[i] not in (side + "Arm", side + "ForeArm"):
                    continue
                d = v.co - el
                t = d.dot(ax) / length
                if not lo < t < hi:
                    continue
                r = d - ax * d.dot(ax)
                f = min(1.0, (t - lo) / 0.1, (hi - t) / 0.06)
                v.co -= r.normalized() * slim * f
            body.data.update()
    return out


def waistband(bottom, bones):
    """The top edge of a bottom round the waist: (lowest, highest) z of its opening there."""
    hz = bones["Hips"][0].z
    rim = [bottom.data.vertices[i].co.z for i in rim_verts(bottom)
           if hz - 0.15 < bottom.data.vertices[i].co.z < hz + 0.3]
    if not rim:
        top = max(v.co.z for v in bottom.data.vertices if abs(v.co.z - hz) < 0.3)
        return top, top
    rim = [z for z in rim if z > max(rim) - 0.08]  # (not the pockets' and fly's edges further down)
    return min(rim), max(rim)


def _outer(tree, centre, z, d, r, reach=0.05):
    """The outermost surface of `tree` along d from the upright axis at centre, at height z, no
    further than `reach` outside r (or None)."""
    o, out = Vector((centre.x, centre.y, z)), None
    for _ in range(8):
        hit = tree.ray_cast(o, d, 0.5)
        if hit[0] is None:
            break
        dist = (hit[0] - Vector((centre.x, centre.y, z))).length
        if dist > r + reach:
            break
        out = dist
        o = hit[0] + d * 0.001
    return out


def _strap_parts(belt):
    """A belt's strap pieces (not its buckle, keeper or tip): (vertex positions, pieces)."""
    co = [v.co.copy() for v in belt.data.vertices]
    return co, [c for c in islands(belt) if len(c) >= 40 and max(co[i].z for i in c) - min(co[i].z for i in c) > 0.015]


def buckle_angle(belt, centre):
    """Which way round the hips' upright axis at centre a belt's buckle is (radians), by its
    biggest metal piece (its biggest strap piece, if it has none)."""
    co, straps = _strap_parts(belt)
    col = vertex_colours(belt)
    metal = [c for c in islands(belt) if col is not None and float(np.median(col[c], axis=0).mean()) > 0.3]  # (grey metal)
    ref = max(metal, key=len) if metal else max(straps or islands(belt), key=len)
    mid = sum((co[i] for i in ref), Vector()) / len(ref)
    return math.atan2(mid.y - centre.y, mid.x - centre.x)


def belt_window(belt, centre, most=45.0, trim=10.0):
    """Of a belt Avaturn made only the front of, the part round its buckle: cut straight up and down
    (through the hips' upright axis) `trim` degrees in from where its strap ends, and no further
    than `most` from the buckle either way (its ends were cut on the slant, and one had a metal
    tip, at the side: notches and a stub where the strap carried on). Returns the cut's bounds
    (degrees from the buckle) or None."""
    co, straps = _strap_parts(belt)
    if not straps:
        return None
    a0 = buckle_angle(belt, centre)

    def rel(c):
        return (math.degrees(math.atan2(c.y - centre.y, c.x - centre.x) - a0) + 180) % 360 - 180

    rs = [rel(co[i]) for c in straps for i in c]
    lo, hi = max(min(rs) + trim, -most), min(max(rs) - trim, most)
    cuts = [(a, sign) for a, sign in ((hi, 1), (lo, -1)) if a * sign > 10]  # (a strap that ends at the
    # buckle is cut there already)
    if not cuts:
        return None
    bm = bmesh.new()
    bm.from_mesh(belt.data)
    for a, sign in cuts:
        t = a0 + math.radians(a)
        n = Vector((-math.sin(t), math.cos(t), 0)) * sign
        geom = list(bm.verts) + list(bm.edges) + list(bm.faces)
        bmesh.ops.bisect_plane(bm, geom=geom, plane_co=Vector((centre.x, centre.y, 0)), plane_no=n, clear_outer=True)
    bm.to_mesh(belt.data)
    bm.free()
    belt.data.update()
    return [round(a, 1) for a, _ in cuts]


def strap_round(belt, bottom, bones, ang, edge, tree, bins=72, rows=3, gap=0.002, lift=0.004):
    """The belt's strap all the way round the bottom's waistband, behind its own pieces (Avaturn
    models only the front, what an untucked shirt leaves in sight): its top `lift` over the band's
    top edge, as high as the belt's strap, upright and as far out as the band, in its leather (one
    column of its texture, top to bottom); under the belt's own pieces, just behind them (it fills
    the buckle's frame). Skinned as the bottom is there. Returns its points."""
    hips = bones["Hips"][0]
    co, comps = _strap_parts(belt)
    if not comps:
        return 0
    at = {}
    for c in comps:
        for i in c:
            at.setdefault(ang(co[i]), []).append(i)
    spans = [max(co[i].z for i in v) - min(co[i].z for i in v) for v in at.values() if len(v) >= 4]
    h = max(0.025, min(0.045, sorted(spans)[len(spans) // 2])) if spans else 0.035
    behind = {}
    for i, c in enumerate(co):
        b = ang(c)
        r = (c.xy - hips.xy).length
        behind[b] = min(behind.get(b, r), r)
    main = max(comps, key=len)
    bm = bmesh.new()
    bm.from_mesh(belt.data)
    bm.verts.ensure_lookup_table()
    uvl = bm.loops.layers.uv.active
    col = vertex_colours(belt)
    best, column = None, None  # the plainest stretch of the strap (no holes, no buckle)
    by = {}
    for i in main:
        by.setdefault(ang(co[i]), []).append(i)
    for b, v in by.items():
        if len(v) < 6:
            continue
        sd = float(np.std(col[v], axis=0).sum()) if col is not None else 0.0
        if best is None or sd < best:
            best, column = sd, v
    uv_top = uv_bot = None
    if uvl is not None and column:
        hi = bm.verts[max(column, key=lambda i: co[i].z)]
        lo = bm.verts[min(column, key=lambda i: co[i].z)]
        uv_top = hi.link_loops[0][uvl].uv.copy() if hi.link_loops else None
        uv_bot = lo.link_loops[0][uvl].uv.copy() if lo.link_loops else None
    mains = set(main)
    mat = next((f.material_index for f in bm.faces if f.verts[0].index in mains), 0)
    kd = KDTree(len(bottom.data.vertices))
    for v in bottom.data.vertices:
        kd.insert(v.co, v.index)
    kd.balance()
    xs = np.arange(0.0, bins, 0.5)
    spec = []  # each column: its direction, top and how far out (or None)
    for x in xs:
        th = -math.pi + (x + 0.5) / bins * 2 * math.pi
        d = Vector((math.cos(th), math.sin(th), 0))
        b = int(x) % bins
        top = edge[b] + lift
        rs = [_outer(tree, hips, min(top - h * k / rows, edge[b] - 0.005), d, 0.2, 0.25) for k in range(rows + 1)]
        spec.append(None if any(r is None for r in rs) else [d, top, max(rs) + gap, b])
    n = len(spec)
    if not any(spec):
        return 0, [], h
    for k in range(n):  # where the band wasn't found (a pocket's opening at the side), the strap
        # carries on between its neighbours (it broke there, a gap at the side)
        if spec[k] is not None:
            continue
        p = next(j for j in range(1, n) if spec[(k - j) % n] is not None and not spec[(k - j) % n][4:])
        q = next(j for j in range(1, n) if spec[(k + j) % n] is not None and not spec[(k + j) % n][4:])
        a, c = spec[(k - p) % n], spec[(k + q) % n]
        t = p / (p + q)
        th = -math.pi + (xs[k] + 0.5) / bins * 2 * math.pi
        spec[k] = [Vector((math.cos(th), math.sin(th), 0)), a[1] + (c[1] - a[1]) * t, a[2] + (c[2] - a[2]) * t,
                   int(xs[k]) % bins, "filled"]
    for c in spec:
        del c[4:]
    tops = [c[1] if c else None for c in spec]
    tops = [None if t is None else max(tops[(k + j) % n] for j in range(-6, 7) if tops[(k + j) % n] is not None)
            for k, t in enumerate(tops)]  # (over the band's highs: by its mean, it showed above in places)
    rads = [c[2] if c else None for c in spec]
    for k, c in enumerate(spec):  # level and round, as a belt is: following the band's top and its
        # surface exactly, the strap stepped where the band's edge did and dipped into its back seam
        if c is None:
            continue
        near = [tops[(k + j) % n] for j in range(-6, 7) if tops[(k + j) % n] is not None]
        c[1] = sum(near) / len(near)
        c[2] = max(rads[(k + j) % n] for j in range(-3, 4) if rads[(k + j) % n] is not None)
    rads = [c[2] for c in spec]
    for k, c in enumerate(spec):  # (and then evened: by the most nearby alone, its depth wavered and
        # the light ran along it in streaks)
        c[2] = sum(rads[(k + j) % n] for j in range(-4, 5)) / 9
        if c[3] in behind:
            c[2] = min(c[2], behind[c[3]] - 0.002)
    cols, new = [], []
    profile = [(math.atan2(c[0].y, c[0].x), c[1], c[2]) for c in spec]
    for c in spec:
        d, top, r, _ = c
        ring = [bm.verts.new(Vector((hips.x, hips.y, top - h * k / rows)) + d * r) for k in range(rows + 1)]
        cols.append((ring, d))
        new += ring
    for n in range(len(cols)):
        a, c = cols[n], cols[(n + 1) % len(cols)]
        if a is None or c is None:
            continue
        (a, da), (c, _) = a, c
        for k in range(rows):
            f = bm.faces.new((a[k], a[k + 1], c[k + 1], c[k]))
            f.normal_update()
            if f.normal.dot(da) < 0:
                f.normal_flip()
            f.material_index = mat
            f.smooth = True
            if uv_top is not None and uv_bot is not None:
                for lp in f.loops:
                    kk = next(q for q in range(rows + 1) if lp.vert in (a[q], c[q]))
                    lp[uvl].uv = uv_top.lerp(uv_bot, kk / rows)
    bm.verts.index_update()
    ids = [v.index for v in new]
    pos = [v.co.copy() for v in new]
    bm.to_mesh(belt.data)
    bm.free()
    names = {g.index: g.name for g in bottom.vertex_groups}
    for i, c in zip(ids, pos):
        _, j, _ = kd.find(c)
        for g in bottom.data.vertices[j].groups:
            name = names.get(g.group)
            if name is None:
                continue
            vg = belt.vertex_groups.get(name) or belt.vertex_groups.new(name=name)
            vg.add([i], g.weight, "REPLACE")
    belt.data.update()
    return len(ids), profile, h


LOOP = "fv_loop"  # (a bottom's vertices that are its belt loops)
LOOPS_AT = (45, 95, 145, 180, -145, -95, -45)  # (degrees round from the buckle) as on jeans: either
# side of the front, the sides, either side of the back and its middle


def belt_loops(bottom, belt, profile, h, buckle, hips, width=0.012, out=0.003, below=0.008, over=0.004):
    """Belt loops of the bottom's own cloth, evenly round it (LOOPS_AT from the buckle), over the
    belt: each a strip `width` wide from `below` under the strap, standing `out` off it, over its
    top and back down to the band (Avaturn's were where its outfit's untucked shirt left them in
    sight, two or three at the front, unevenly). Coloured as the band behind it, skinned as it
    is. Returns how many were made."""
    if not profile:
        return 0
    bm = bmesh.new()
    bm.from_mesh(bottom.data)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    surf = BVHTree.FromBMesh(bm)
    uvl = bm.loops.layers.uv.active
    dl = bm.verts.layers.deform.verify()
    kd = KDTree(len(bm.verts))
    for v in bm.verts:
        kd.insert(v.co, v.index)
    kd.balance()
    old_v, old_f = list(bm.verts), list(bm.faces)  # (the lookup tables go stale as loops are added)
    bco = [v.co for v in belt.data.vertices]
    made, src_at = 0, {}
    for deg in LOOPS_AT:
        phi = buckle + math.radians(deg)
        _, top, r = min(profile, key=lambda c: abs(math.atan2(math.sin(c[0] - phi), math.cos(c[0] - phi))))
        near = [(c.xy - hips.xy).length for c in bco
                if abs(math.atan2(math.sin(math.atan2(c.y - hips.y, c.x - hips.x) - phi),
                                  math.cos(math.atan2(c.y - hips.y, c.x - hips.x) - phi))) < math.radians(4)]
        r_out = max([r] + near) + out
        half = width / 2 / r_out
        low = top - h - below
        rows = ((low, None), (top - h - 0.002, r_out), (top + 0.001, r_out), (top + over, r - 0.002))
        cols = []
        for a in (phi - half, phi + half):
            d = Vector((math.cos(a), math.sin(a), 0))
            ring = []
            for z, rr in rows:
                if rr is None:  # sewn on to the trousers there
                    rr = _outer(surf, hips, z, d, r, 0.03) or (r - 0.002)
                    rr += 0.0008
                ring.append(Vector((hips.x, hips.y, z)) + d * rr)
            cols.append((ring, d))
        vs = [[bm.verts.new(p) for p in ring] for ring, _ in cols]
        for col_ in vs:
            for v in col_:
                hit = surf.find_nearest(v.co, 0.08)
                _, j, _ = kd.find(v.co)
                for g, w in old_v[j][dl].items():
                    v[dl][g] = w
                src_at[v] = hit
        for k in range(len(rows) - 1):
            f = bm.faces.new((vs[0][k], vs[0][k + 1], vs[1][k + 1], vs[1][k]))
            f.normal_update()
            if (f.normal.z < 0) if k == len(rows) - 2 else (f.normal.dot(cols[0][1]) < 0):  # (over the
                # strap's top, it faces up)
                f.normal_flip()
            f.smooth = True
            src = None
            for lp in f.loops:
                hit = src_at[lp.vert]
                if hit is None or hit[2] is None:
                    continue
                sf = old_f[hit[2]]
                src = src or sf
                if uvl is not None:
                    w = poly_3d_calc([x.co for x in sf.verts], hit[0])
                    lp[uvl].uv = sum((l[uvl].uv * x for l, x in zip(sf.loops, w)), Vector((0.0, 0.0)))
            if src is not None:
                f.material_index = src.material_index
        made += 1
    first = len(bottom.data.vertices)
    bm.to_mesh(bottom.data)
    bm.free()
    a = bottom.data.attributes.get(LOOP) or bottom.data.attributes.new(LOOP, "BOOLEAN", "POINT")
    vals = [False] * len(bottom.data.vertices)
    a.data.foreach_get("value", vals)
    for i in range(first, len(vals)):
        vals[i] = True
    a.data.foreach_set("value", vals)
    bottom.data.update()
    return made


def add_belt(bottom, path, bones, angle):
    """A belt for trousers that have none: the one of the user's outfit export at `path` (Avaturn
    makes it part of the shirt), moved from round its own trousers' waistband onto this bottom's:
    each of its points as far under the band's top edge, that way round the body, and as far out
    of the band, as it was. Marked as the bottom's belt and joined to it. Returns its points."""
    ref, rb = load_avaturn(path, angle)
    try:
        if "top" not in ref or "bottom" not in ref:
            return 0
        idx = loose_bands(ref["top"], rb)
        if not idx:
            return 0
        belt = split_off(ref["top"], idx, "belt")
        bc, jc = vertex_colours(belt), vertex_colours(ref["bottom"])
        if bc is not None and jc is not None:  # its outfit's belt loops, the colour of its trousers
            # (these trousers have their own)
            jm = np.median(jc, axis=0)
            delete_verts(belt, [i for c in islands(belt) if float(np.linalg.norm(np.median(bc[c], axis=0) - jm)) < 0.25
                                for i in c])
        hips = bones["Hips"][0]
        h0 = rb["Hips"][0]
        belt_window(belt, h0)

        def outer_tree(obj):
            small = {i for comp in islands(obj) if len(comp) <= 80 for i in comp} | belt_verts(obj)
            return BVHTree.FromPolygons([v.co.copy() for v in obj.data.vertices],
                                        [tuple(q.vertices) for q in obj.data.polygons if not any(i in small for i in q.vertices)])

        ang0, edge0 = band_top(ref["bottom"], rb)
        ang1, edge1 = band_top(bottom, bones)
        m_ = len(edge1)
        edge1 = [max(edge1[(b + j) % m_] for j in range(-3, 4)) for b in range(m_)]
        edge1 = [sum(edge1[(b + j) % m_] for j in range(-3, 4)) / 7 for b in range(m_)]  # (level, over
        # the band's highs: see strap_round)
        t0, t1 = outer_tree(ref["bottom"]), outer_tree(bottom)
        co, straps = _strap_parts(belt)
        top0 = {}  # the strap's top, each way round (its own trousers' band top, the belt's
        # varied: on these, the band showed above it, a pale strip under the shirt)
        for c in straps:
            for i in c:
                b = ang0(co[i])
                top0[b] = max(top0.get(b, co[i].z), co[i].z)
        for v in belt.data.vertices:
            c = v.co
            d = Vector((c.x - h0.x, c.y - h0.y, 0))
            r = d.length
            if r < 1e-4:
                continue
            d /= r
            b = ang0(c)
            near = top0.get(b, top0[min(top0, key=lambda k: min(abs(k - b), len(edge0) - abs(k - b)))] if top0 else edge0[b])
            z1 = edge1[ang1(Vector((hips.x, hips.y, 0)) + d)] + 0.004 - (near - c.z)
            r0 = _outer(t0, h0, min(c.z, edge0[b] - 0.005), d, r)
            r1 = _outer(t1, hips, min(z1, edge1[ang1(Vector((hips.x, hips.y, 0)) + d)] - 0.005), d, r + 0.05)
            r_new = r if r0 is None or r1 is None else r1 + max(0.001, min(0.008, r - r0))  # (on its own
            # trousers its tail's tip stood off at the side)
            v.co = Vector((hips.x, hips.y, z1)) + d * r_new
        belt.data.update()
        _, profile, h = strap_round(belt, bottom, bones, ang1, edge1, t1)
        belt_loops(bottom, belt, profile, h, buckle_angle(belt, hips), hips)
        belt.data.attributes.new(BELT, "BOOLEAN", "POINT").data.foreach_set("value", [True] * len(belt.data.vertices))
        n = len(belt.data.vertices)
        join_into(bottom, belt)
        return n
    finally:
        for o in ref.values():
            if o.name in bpy.data.objects:
                bpy.data.objects.remove(o, do_unlink=True)


def under_belt(bottom, bones, gap=0.002, below=0.015):
    """The bottom's band poking out through its belt (Avaturn's own, at the back: hidden under an
    untucked shirt, seen tucked) goes just inside it, along lines from the hips' upright axis.
    Under the belt's lower edge it eases out over `below` (faces from there up into the belt
    crossed its front in shards). Returns how many moved."""
    belt = belt_verts(bottom)
    if not belt:
        return 0
    loops = _flagged(bottom, LOOP)
    hips = bones["Hips"][0]
    vs = bottom.data.vertices
    tree = BVHTree.FromPolygons([v.co.copy() for v in vs],
                                [tuple(q.vertices) for q in bottom.data.polygons if all(i in belt for i in q.vertices)])
    lo, hi = min(vs[i].co.z for i in belt), max(vs[i].co.z for i in belt)
    moved = 0
    for v in vs:
        if v.index in belt or v.index in loops or not (lo - below < v.co.z < hi + 0.005):
            continue
        d = Vector((v.co.x - hips.x, v.co.y - hips.y, 0))
        r = d.length
        if r < 1e-4:
            continue
        d /= r
        z = min(max(v.co.z, lo + 0.004), hi - 0.004)
        hit = tree.ray_cast(Vector((hips.x, hips.y, z)), d, 0.5)
        if hit[0] is None or r <= hit[3] - gap:
            continue
        w = 1.0 if v.co.z >= lo else 1 - (lo - v.co.z) / below
        v.co.x, v.co.y = (hips.xy + d.xy * (r + (hit[3] - gap - r) * w))[:]
        moved += 1
    bottom.data.update()
    return moved


def flaps_down(bottom, bones, depth=0.03, bins=72, stand=0.003):
    """Cloth standing out from the trousers just under the belt (the foot of one of Avaturn's own
    loops, sewn to the band: a tab hung below the strap) lies down on them: each point further out
    than `stand` past the cloth round it (at that height, that way round) comes in to it. Returns
    how many moved."""
    belt = belt_verts(bottom)
    if not belt:
        return 0
    keep = belt | _flagged(bottom, LOOP)
    hips = bones["Hips"][0]
    vs = bottom.data.vertices
    lo = min(vs[i].co.z for i in belt)
    near = [v for v in vs if v.index not in keep and lo - depth < v.co.z < lo + 0.01]
    if not near:
        return 0
    polar = {}
    for v in near:
        d = v.co.xy - hips.xy
        b = int((math.atan2(d.y, d.x) + math.pi) / (2 * math.pi) * bins) % bins
        polar[v.index] = (b, d.length)
    by = {}
    for i, (b, r) in polar.items():
        by.setdefault(b, []).append((vs[i].co.z, r))
    moved = 0
    for v in near:
        b, r = polar[v.index]
        ring = [rr for bb in (b - 1, b, b + 1) for z, rr in by.get(bb % bins, []) if abs(z - v.co.z) < 0.008]
        if len(ring) < 4:
            continue
        cloth = float(np.percentile(ring, 40))
        if r > cloth + stand:
            d = (v.co.xy - hips.xy).normalized()
            v.co.x, v.co.y = (hips.xy + d * (cloth + 0.001))[:]
            moved += 1
    bottom.data.update()
    return moved


ELASTIC_WAIST = 0.05  # (m above the hips joint) an elastic waist's front, worn untucked
ELASTIC_BACK = 0.04  # and how much higher its back comes: at the back a tee's hem rode above joggers
# and the skin between (coloured as underwear, in their colour) showed in a jagged band
TUCKED_WAIST = 0.14  # (m above the hips joint) the front of the trousers' waistband under a tucked top
ANKLE_SHOWN = 0.015  # (m) trouser legs end this far above the top of the shoes


def outside_of(body, cloth, where, by=0.0005):
    """The body's vertices, among those `where` holds for, that lie outside `cloth` (on the side its
    nearest face looks to)."""
    tree = BVHTree.FromPolygons([v.co.copy() for v in cloth.data.vertices],
                                [tuple(q.vertices) for q in cloth.data.polygons])
    out = []
    for v in body.data.vertices:
        if where(v.co):
            loc, n, _, _ = tree.find_nearest(v.co)
            if loc is not None and (v.co - loc).dot(n) > by:
                out.append(v.index)
    return out


def raise_waist(bottom, body, bones, front_to=TUCKED_WAIST, back=0.015, small=80):
    """Trousers that sit low (suit trousers, 4 cm above the hips joint at the back and level with
    it at the front) showed a tall stretch of a tucked shirt: their waist comes up until the front
    of the waistband is `front_to` above the hips joint, the navel. The pelvis moves up whole; the
    thighs stretch from the knee up to take it; what moved keeps its own ease off the user's body
    (the waistband comes in to the waist, narrower than the hips). Round the body each way comes up
    as far as its band needs to reach that height, `back` more at the back (a band that dipped
    at the front stayed a V under the shirt, raised the same all round), each only up; from the
    crotch down, all by the mean. Returns the most it came up (m)."""
    hips = bones["Hips"][0]
    ang, edge = band_top(bottom, bones)
    bins = len(edge)
    rises = []
    for b in range(bins):
        th = (b + 0.5) / bins * 2 * math.pi - math.pi  # (y = sin: the back is +y)
        rises.append(max(0.0, hips.z + front_to + back * (1 + math.sin(th)) / 2 - edge[b]))
    for _ in range(3):
        rises = [sum(rises[(b + k) % bins] for k in range(-2, 3)) / 5 for b in range(bins)]
    if max(rises) < 0.01:
        return 0.0
    mean = sum(rises) / bins

    def rise_at(c):
        t = (math.atan2(c.y - hips.y, c.x - hips.x) + math.pi) / (2 * math.pi) * bins - 0.5
        b0 = math.floor(t)
        f = t - b0
        return rises[b0 % bins] * (1 - f) + rises[(b0 + 1) % bins] * f

    knee = (bones["LeftLeg"][0].z + bones["RightLeg"][0].z) / 2
    mid = [v.co.z for v in bottom.data.vertices if abs(v.co.x - hips.x) < 0.015 and knee + 0.1 < v.co.z < hips.z]
    crotch = min(mid) if mid else hips.z - 0.1  # its seam's lowest, between the legs
    tree = BVHTree.FromPolygons([v.co.copy() for v in body.data.vertices],
                                [tuple(q.vertices) for q in body.data.polygons])

    def smooth(x):
        x = min(1.0, max(0.0, x))
        return x * x * (3 - 2 * x)

    def share(z):  # the rise stretches above the crotch, which comes up `at_crotch` of it (lifted
        # with the waist, it bared the top of the thighs between the legs), the thighs a little
        at_crotch = 0.15
        if z >= crotch:
            return at_crotch + (1 - at_crotch) * smooth((z - crotch) / (hips.z - crotch))
        return at_crotch * smooth((z - knee) / (crotch - knee))

    def radius(z, d):  # the body's, from the hips' upright axis, that way
        hit = tree.ray_cast(Vector((hips.x, hips.y, z)), d, 0.4)
        return hit[3] if hit[0] is not None else None

    verts = bottom.data.vertices
    new = {}
    for v in verts:
        w = share(v.co.z)
        if w <= 0:
            continue
        k = min(1.0, max(0.0, (v.co.z - crotch) / 0.1))  # (round the crotch, front and back meet)
        up = v.co + Vector((0, 0, (mean + (rise_at(v.co) - mean) * k) * w))
        fit = min(1.0, max(0.0, (v.co.z - crotch - 0.04) / 0.06))  # the pelvis only: lower, a ray from the
        # hips' axis meets the inner thigh, and the hips flared out in wings
        if fit > 0:  # round the body as much further out than it as before (pulled to the nearest
            # skin instead, the back crumpled into the small of the back)
            d = Vector((v.co.x - hips.x, v.co.y - hips.y, 0))
            if d.length > 1e-4:
                d.normalize()
                r0, r1 = radius(v.co.z, d), radius(up.z, d)
                if r0 is not None and r1 is not None:
                    up += d * (max(-0.05, min(0.01, r1 - r0)) * fit)
        new[v.index] = up
    # small pieces on it (buttons, belt loops) move whole, and a belt each vertex, as the trousers
    # under them do (moved each on its own, a loop stood up off the band and the band poked
    # through the belt)
    co0 = {v.index: v.co.copy() for v in verts}
    pieces = [comp for comp in islands(bottom) if len(comp) <= small]
    belt = belt_verts(bottom)
    riders = belt | {i for comp in pieces for i in comp}
    base = [j for j in new if j not in riders]
    if base:
        kd = KDTree(len(base))
        for j in base:
            kd.insert(co0[j], j)
        kd.balance()

        def follow(c):
            near = kd.find_n(c, 4)
            return sum((new[j] - co0[j] for _, j, _ in near), Vector()) / len(near)
        for comp in pieces:
            d = follow(sum((co0[i] for i in comp), Vector()) / len(comp))
            for i in comp:
                new[i] = co0[i] + d
        for i in belt:
            new[i] = co0[i] + follow(co0[i])
    for i, c in new.items():
        verts[i].co = c
    bottom.data.update()
    bottom["fv_crotch"] = (crotch, crotch + mean * 0.15)  # (before, after: wear_pieces clears the skin)
    return round(max(rises), 3)


def straighten(bottom, leg, cut, ankle, skin, above=0.07, blend=0.03, bins=24, ease=0.02, taper=0.2):
    """A trouser leg's last centimetres over its new hem at `cut`, made a plain tube: round the line
    from its middle `above` the cut to the ankle joint, each way as far out as the leg is there
    (suit trousers break in folds over the shoe: cut through them, the hem stood in teeth). From
    `taper` above the cut down, it narrows to `ease` round the ankle's skin (`skin`: the bare
    body's vertices of that leg) at the hem (as wide as the shin all the way down, the opening
    stood off the ankle, boxy, the inside seen). Returns where a point of the leg goes: a function
    of its offset from the line and its height (None if the leg has no ring to go by)."""
    z0 = cut + above
    mine = {v.index for v in leg}
    vs = bottom.data.vertices
    ring = []  # where the leg's edges cross z0 (by vertices near it, a low-poly jeans' leg had 8)
    for e in bottom.data.edges:
        a, b = (vs[i].co for i in e.vertices)
        if e.vertices[0] in mine and e.vertices[1] in mine and (a.z - z0) * (b.z - z0) < 0:
            ring.append(a.lerp(b, (z0 - a.z) / (b.z - a.z)))
    if len(ring) < 6:
        return None
    c0 = sum(ring, Vector()) / len(ring)

    def axis(z):
        k = max(0.0, min(1.0, (z0 - z) / (z0 - ankle.z))) if z0 > ankle.z else 0.0
        return Vector((c0.x + (ankle.x - c0.x) * k, c0.y + (ankle.y - c0.y) * k))

    def bin_of(d):
        return int((math.atan2(d.y, d.x) + math.pi) / (2 * math.pi) * bins) % bins

    def fill(rad):
        known = [b for b in range(bins) if rad[b] is not None]
        if len(known) < bins // 2:
            return None
        return [rad[b] if rad[b] is not None else rad[min(known, key=lambda k: min(abs(k - b), bins - abs(k - b)))]
                for b in range(bins)]

    rad = [None] * bins
    for c in ring:
        b = bin_of(c.xy - c0.xy)
        r = (c.xy - c0.xy).length
        rad[b] = r if rad[b] is None else max(rad[b], r)
    rad = fill(rad)
    if rad is None:
        return None
    mid = axis(cut)
    near = [None] * bins
    for c in skin:
        if cut - 0.01 < c.z < cut + 0.03:
            b = bin_of(c.xy - mid)
            r = (c.xy - mid).length
            near[b] = r if near[b] is None else max(near[b], r)
    near = fill(near)
    if near is None:
        aim = [1.0] * bins
    else:
        near = [sum(near[(b + k) % bins] for k in range(-2, 3)) / 5 for b in range(bins)]
        aim = [min(1.0, (near[b] + ease) / rad[b]) if rad[b] > 1e-4 else 1.0 for b in range(bins)]

    def at(table, d):
        a = (math.atan2(d.y, d.x) + math.pi) / (2 * math.pi) * bins - 0.5
        b0 = math.floor(a)
        f = a - b0
        return table[b0 % bins] * (1 - f) + table[(b0 + 1) % bins] * f

    def narrow(d, z):
        t = max(0.0, min(1.0, (cut + taper - z) / taper))
        return 1 - (1 - at(aim, d)) * t * t * (3 - 2 * t)

    def place(d, z):
        return axis(z) + d.normalized() * at(rad, d) * narrow(d, z)

    for v in leg:
        if v.co.z >= cut + taper:
            continue
        m = axis(v.co.z)
        d = v.co.xy - m
        if d.length < 1e-4:
            continue
        if v.co.z >= z0:
            want = m + d * narrow(d, v.co.z)
            w = 1.0
        else:
            t = min(1.0, (z0 - v.co.z) / blend)
            w = t * t * (3 - 2 * t)
            want = m + d.normalized() * at(rad, d) * narrow(d, v.co.z)
            want = (m + d * narrow(d, v.co.z)).lerp(want, w)
        v.co.x, v.co.y = want[:]
    bottom.data.update()
    return lambda d, z: (axis(z), place(d, z))


COPIED = "fv_copied"  # (faces whose texels are other faces': printed first, so the others' print wins)


def mirror_uvs(bm, faces, ring):
    """New faces grown off a ring of open edges take the texture of the faces they grew from,
    mirrored (from the edge alone, it streaked)."""
    uvl = bm.loops.layers.uv.active
    if uvl is None:
        return
    copied = bm.faces.layers.int.get(COPIED)  # (made on the mesh beforehand: a layer added here
    # would cut the caller's hold on its faces)
    for nf in faces:
        if copied is not None:
            nf[copied] = 1
        rv = [lp.vert for lp in nf.loops if lp.vert in ring]
        e = bm.edges.get(rv) if len(rv) == 2 else None
        f0 = next((f for f in e.link_faces if f is not nf), None) if e else None
        if f0 is None:
            continue
        at = {lp.vert: lp for lp in f0.loops}
        for lp in nf.loops:
            if lp.vert in at:
                lp[uvl].uv = at[lp.vert][uvl].uv.copy()
                continue
            r = next((x.other_vert(lp.vert) for x in lp.vert.link_edges if x.other_vert(lp.vert) in rv), None)
            if r is None:
                continue
            l0 = at[r]
            up = l0.link_loop_next if l0.link_loop_next.vert not in rv else l0.link_loop_prev
            lp[uvl].uv = up[uvl].uv.copy()


LEG_HEMS = {"three-quarter": 0.45, "shorts": -0.15}  # (fraction of knee to ankle below the knee; less
# than 0: of the thigh above it) where a three-quarter's and shorts' legs end


def _turn_in(bm, edges, centre, turn, inset):
    """A hem turned in `turn` up the inside of the open edges (so the edge has a thickness), facing
    the leg's inside, its fold a hard edge (averaged with the outside's, the app shaded it dark)."""
    ring = {v for e in edges for v in e.verts}
    ext = bmesh.ops.extrude_edge_only(bm, edges=edges)
    for v in [g for g in ext["geom"] if isinstance(g, bmesh.types.BMVert)]:
        d = Vector((v.co.x - centre.x, v.co.y - centre.y, 0))
        v.co += Vector((0, 0, turn)) - (d.normalized() * inset if d.length > 1e-6 else Vector())
    inside = [g for g in ext["geom"] if isinstance(g, bmesh.types.BMFace)]
    mirror_uvs(bm, inside, ring)
    for f in inside:
        f.normal_update()
        c = f.calc_center_median()
        if f.normal.dot(Vector((c.x - centre.x, c.y - centre.y, 0))) > 0:
            f.normal_flip()
    for e in edges:
        e.smooth = False


def leg_length(bottom, shoes, bones, length, turn=0.01, inset=0.005, step=0.03, printed=False, hem_at=None):
    """A bottom's legs as long as the photographed one's ("full", "three-quarter", "shorts"),
    whatever Avaturn made (its cargo trousers end at mid-calf: a full-length cargo photo came out
    three-quarter). Longer, each leg is cut level there, its hem turned in; shorter, it is cut above
    its own hem and carried on down as a plain tube toward the ankle (its texture the leg's above,
    mirrored), to its new hem; full length, on into the shoe (hem_above_shoes ends it over it).
    hem_at: full length, each leg's hem goes there (over the shoe: gathered ankles are hemmed here,
    in the cloth carried on, not by hem_above_shoes' strip below it, which stood out of the gather).
    Returns each leg's new hem height (or None where it was left)."""
    hips = bones["Hips"][0]
    out = {}
    edge_uses = {}
    for q in bottom.data.polygons:
        for k in q.edge_keys:
            edge_uses[k] = edge_uses.get(k, 0) + 1
    atlas = _OwnAtlas(bottom)  # (None: the texture is shared, the new cloth stays drawn out)
    for side, sign in (("Left", 1), ("Right", -1)):
        knee, ankle, up = bones[side + "Leg"][0], bones[side + "Foot"][0], bones[side + "UpLeg"][0]
        vs = bottom.data.vertices
        leg = [v for v in vs if (v.co.x - hips.x) * sign > 0 and v.co.z < knee.z + 0.3]
        if len(leg) < 8:
            out[side] = None
            continue
        if length == "full" and hem_at and side in hem_at:
            target = hem_at[side]
        elif length == "full":
            sv = [v.co for v in shoes.data.vertices if (v.co.x - hips.x) * sign > 0] if shoes else []
            target = (max(c.z for c in sv) - 0.03) if sv else ankle.z - 0.02
        elif LEG_HEMS[length] >= 0:
            target = knee.z - LEG_HEMS[length] * (knee.z - ankle.z)
        else:
            target = knee.z - LEG_HEMS[length] * (up.z - knee.z)
        low = min(v.co.z for v in leg)
        if abs(low - target) < 0.02:
            out[side] = None
            continue
        mine = {v.index for v in leg}
        hem_z = [vs[i].co.z for (i, j), n in edge_uses.items() if n == 1 and i in mine and j in mine
                 and vs[i].co.z < low + 0.08]
        cut = target if low < target else (max(hem_z) + 0.015 if hem_z else low + 0.03)
        bm = bmesh.new()
        bm.from_mesh(bottom.data)
        lv = [v for v in bm.verts if (v.co.x - hips.x) * sign > 0 and v.co.z < cut + 0.1]
        geom = lv + list({e for v in lv for e in v.link_edges}) + list({f for v in lv for f in v.link_faces})
        res = bmesh.ops.bisect_plane(bm, geom=geom, plane_co=Vector((0, 0, cut)), plane_no=Vector((0, 0, 1)),
                                     clear_inner=True)
        edges = [e for e in res["geom_cut"] if isinstance(e, bmesh.types.BMEdge) and e.is_valid and e.is_boundary]
        if edges:  # the leg's own ring, the longest: a pocket cut through on the thigh left its own
            # bits of edge, and turned in, they stood out below the hem in jags. (Joined where they
            # meet in place: split at its texture's seams, the leg's ring is in pieces, and only
            # its back was carried on down)
            def at(v):
                return (round(v.co.x, 4), round(v.co.y, 4), round(v.co.z, 4))
            by_pos = {}
            for e in edges:
                for v in e.verts:
                    by_pos.setdefault(at(v), []).append(e)
            groups, seen = [], set()
            for e0 in edges:
                if e0 in seen:
                    continue
                g, todo = [], [e0]
                seen.add(e0)
                while todo:
                    e = todo.pop()
                    g.append(e)
                    for v in e.verts:
                        for x in by_pos[at(v)]:
                            if x not in seen:
                                seen.add(x)
                                todo.append(x)
                groups.append(g)
            edges = max(groups, key=lambda g: sum(e.calc_length() for e in g))
        if not edges:
            bm.free()
            out[side] = None
            continue
        ring = {v for e in edges for v in e.verts}
        centre = sum((v.co for v in ring), Vector()) / len(ring)
        if low < target:  # (longer than the photo's: cut there, and hemmed)
            _turn_in(bm, edges, centre, turn, inset)
        else:  # shorter: on down toward the ankle joint
            k = (cut - target) / max(cut - ankle.z, 1e-3)
            shift = Vector(((ankle.x - centre.x) * min(k, 1.0), (ankle.y - centre.y) * min(k, 1.0), target - cut))
            rows = max(1, round((cut - target) / step))  # (rows, to bend with the knee and the ankle)
            col_of = {v: v for v in ring}
            tube, cur, prev = [], edges, set(ring)
            for _ in range(rows):
                ext = bmesh.ops.extrude_edge_only(bm, edges=cur)
                new = [g for g in ext["geom"] if isinstance(g, bmesh.types.BMVert)]
                for v in new:  # (each straight down from the vertex it grew from, in the row above)
                    above = next(e.other_vert(v) for e in v.link_edges if e.other_vert(v) in prev)
                    col_of[v] = col_of[above]
                    v.co = above.co + shift / rows
                prev = set(new)
                tube += [g for g in ext["geom"] if isinstance(g, bmesh.types.BMFace)]
                news = set(new)
                cur = [e for e in bm.edges if e.is_boundary and all(x in news for x in e.verts)]
            for f in tube:
                f.smooth = True
            _leg_texture(bm, tube, col_of, ring, cut, cut - target)
            if atlas.ok:
                atlas.place_tube(bm, tube, centre, shift, cut, target, flat=printed)
            lows = set(v for v in col_of if abs(v.co.z - target) < 1e-4)
            if length != "full" or hem_at:
                edges2 = [e for e in bm.edges if e.is_boundary and all(x in lows for x in e.verts)]
                _turn_in(bm, edges2, centre + shift, turn, inset)
        bm.to_mesh(bottom.data)
        bm.free()
        bottom.data.update()
        out[side] = round(target, 3)
    if atlas.ok:
        atlas.save()
    out["texels"] = {"own": atlas.ok, "per_m": round(getattr(atlas, "density", 0.0)), "placed": getattr(atlas, "placed", 0),
                     "size": list(atlas.img.size) if hasattr(atlas, "img") else None}
    return out


def _texture_image(obj):
    """The image a piece's first material colours it with (None without one)."""
    m = next((m for m in obj.data.materials if m is not None), None)
    b = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None) if m and m.node_tree else None
    if b is None or not b.inputs["Base Color"].is_linked:
        return None
    t = b.inputs["Base Color"].links[0].from_node
    return t.image if t.type == "TEX_IMAGE" else None


def uv_cover(obj, w, h, pad=2.0, least=40):
    """The texels the mesh's faces cover in its texture, a little over their edges, each labelled
    with its connected piece of the mesh (h x w ints, -1 where none): a layered tee's long-sleeve
    and its tee, a jogger's panels. Pieces under `least` faces share one label."""
    me = obj.data
    if not me.uv_layers:
        return None
    uvl = me.uv_layers.active.data
    of = {}
    for n, comp in enumerate(islands(obj)):
        for i in comp:
            of[i] = n
    size = {}
    for q in me.polygons:
        size[of[q.vertices[0]]] = size.get(of[q.vertices[0]], 0) + 1
    me.calc_loop_triangles()
    label = np.full((h, w), -1, np.int32)
    for tri in me.loop_triangles:
        t = np.array([uvl[li].uv[:] for li in tri.loops]) % 1.0 * [w, h]
        hit = _raster(t, w, h, pad)
        if hit is not None:
            n = of[tri.vertices[0]]
            label[hit[0], hit[1]] = n if size.get(n, 0) >= least else 10 ** 6
    return label


def _raster(t, w, h, pad=1.0):
    """The texels (rows, cols) a triangle (3 x 2, in texels) covers, a little over its edges (so no
    seam of the old texture shows along them), and their barycentric weights."""
    lo = np.maximum(np.floor(t.min(0) - pad).astype(int), 0)
    hi = np.minimum(np.ceil(t.max(0) + pad).astype(int), [w - 1, h - 1])
    if (hi < lo).any():
        return None
    xs, ys = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1))
    a, b, c = t
    v0, v1 = b - a, c - a
    den = v0[0] * v1[1] - v1[0] * v0[1]
    if abs(den) < 1e-9:
        return None
    px, py = xs + 0.5 - a[0], ys + 0.5 - a[1]
    l1 = (px * v1[1] - v1[0] * py) / den
    l2 = (v0[0] * py - px * v0[1]) / den
    l0 = 1 - l1 - l2
    tol = min(0.5, pad * 1.5 / max(1.0, float(np.abs(np.r_[v0, v1]).max())))
    inside = (l0 >= -tol) & (l1 >= -tol) & (l2 >= -tol)
    if not inside.any():
        return None
    lam = np.clip(np.stack([l0[inside], l1[inside], l2[inside]], 1), 0, None)
    return ys[inside], xs[inside], lam / lam.sum(1, keepdims=True)


class _OwnAtlas:
    """A piece's own (dyed) copy of its outfit's texture, where new cloth gets texels of its own in
    the room the piece's UVs leave (the rest of the outfit's): drawn out of the leg above, a print
    on it ran in streaks."""

    def __init__(self, obj, grid=8):
        self.obj, self.ok = obj, False
        img = _texture_image(obj)
        if img is None or "_dyed" not in img.name or not obj.data.uv_layers:
            return
        w, h = img.size
        px = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(px)
        px = px.reshape(h, w, 4)
        # (the outfit's texture is full: the piece's copy is made twice as wide, its UVs in the left
        # half, the right half the new cloth's)
        wide = np.empty((h, 2 * w, 4), np.float32)
        wide[:, :w] = px
        wide[:, w:] = np.median(px.reshape(-1, 4), axis=0)
        me, uvl = obj.data, obj.data.uv_layers.active.data
        mine = {i for i, m in enumerate(me.materials) if m is not None and m.node_tree and _texture_image_of(m) is img}
        for q in me.polygons:  # (a belt's faces keep their own texture, and UVs)
            if q.material_index in mine:
                for li in q.loop_indices:
                    uvl[li].uv = ((uvl[li].uv[0] % 1.0) * 0.5, uvl[li].uv[1])
        self.img = MA.make_image(img.name, wide)
        for m in obj.data.materials:
            for n in (m.node_tree.nodes if m and m.node_tree else []):
                if n.type == "TEX_IMAGE" and n.image is img:
                    n.image = self.img
        # (its other maps, the normal map above all, are read with the same UVs: left as they were,
        # the cloth's seams and folds were lit from the wrong part of the texture, in patches)
        for k in mine:
            nt = me.materials[k].node_tree
            for n in nt.nodes:
                if n.type != "TEX_IMAGE" or n.image is None or n.image is self.img or n.image.size[0] != w:
                    continue
                o = n.image
                op = np.empty(w * h * 4, dtype=np.float32)
                o.pixels.foreach_get(op)
                op = op.reshape(h, w, 4)
                ow = np.empty((h, 2 * w, 4), np.float32)
                ow[:, :w] = op
                normal = any(lk.to_node.type == "NORMAL_MAP" for lk in n.outputs["Color"].links)
                ow[:, w:] = (0.5, 0.5, 1.0, 1.0) if normal else np.median(op.reshape(-1, 4), axis=0)
                wi = MA.make_image(o.name + "_wide", ow)
                wi.colorspace_settings.name = o.colorspace_settings.name
                n.image = wi
        w *= 2
        self.px, self.w, self.h, self.grid = wide, w, h, grid
        used = np.zeros((h // grid + 1, w // grid + 1), bool)
        ratios = []
        used[:, : w // 2 // grid + 1] = True
        for q in me.polygons:
            if q.material_index not in mine:
                continue
            uv = np.array([uvl[li].uv[:] for li in q.loop_indices]) * [w, h]
            if len(ratios) < 4000:
                for k in range(len(q.vertices)):
                    a, b = q.vertices[k], q.vertices[(k + 1) % len(q.vertices)]
                    d3 = (me.vertices[a].co - me.vertices[b].co).length
                    if d3 > 1e-4:
                        ratios.append(float(np.linalg.norm(uv[k] - uv[(k + 1) % len(uv)])) / d3)
        self.used = used
        self.density = float(np.median(ratios)) if ratios else 0.0  # texels a metre, as the piece has it
        self.ok = self.density > 50

    def _room(self, wt, ht):
        """A free place (x, y in texels) wt x ht texels big, or None."""
        g = self.grid
        gw, gh = -(-wt // g) + 1, -(-ht // g) + 1
        u = self.used.astype(np.int32)
        ii = np.pad(u, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        H, W = u.shape
        if gh > H or gw > W:
            return None
        s = ii[gh:, gw:] - ii[:-gh, gw:] - ii[gh:, :-gw] + ii[:-gh, :-gw]
        free = np.argwhere(s == 0)
        if not len(free):
            return None
        y, x = free[0]
        self.used[y:y + gh, x:x + gw] = True
        return x * g + g, y * g + g

    def place_tube(self, bm, tube, centre, shift, cut, target, flat=False):
        """The tube's faces laid out flat (round the leg, down it) in a free place, at the piece's
        own texel size, and those texels coloured as the faces were (from the leg above)."""
        uvl = bm.loops.layers.uv.active
        drop = max(cut - target, 1e-4)
        loops = [lp for f in tube for lp in f.loops]
        ang = {}
        for lp in loops:
            v = lp.vert
            k = min(max((cut - v.co.z) / drop, 0.0), 1.0)
            ax = centre + shift * k
            ang[v] = math.atan2(v.co.y - ax.y, v.co.x - ax.x)
        r0 = float(np.mean([math.hypot(v.co.x - centre.x, v.co.y - centre.y) for v in ang])) if ang else 0.0
        d = self.density
        wt, ht = int((2 * math.pi * r0 + 0.04) * d) + 6, int(drop * d) + 6
        at = self._room(wt, ht)
        if at is None or r0 <= 0:
            return
        x0, y0 = at
        self.placed = getattr(self, "placed", 0) + 1
        a0 = min(ang.values())
        old = {}
        for f in tube:
            th = [ang[lp.vert] for lp in f.loops]
            wrap = max(th) - min(th) > math.pi
            for lp, t in zip(f.loops, th):
                t = t + 2 * math.pi if wrap and t < 0 else t
                old[lp] = lp[uvl].uv.copy()
                u = x0 + 3 + (t - a0) * r0 * d
                vv = y0 + 3 + (cut - lp.vert.co.z) * d
                lp[uvl].uv = (u / self.w, vv / self.h)
        src = self.px.copy()
        if flat:  # (to be printed: one shade, the print's light and dark its own; the leg's drawn out
            # it streaked through the print)
            ouv = np.array([old[lp][:] for lp in old]) % 1.0
            flat_c = np.median(src[np.clip((ouv[:, 1] * self.h).astype(int), 0, self.h - 1),
                                   np.clip((ouv[:, 0] * self.w).astype(int), 0, self.w - 1)], axis=0)
        for f in tube:
            ls = list(f.loops)
            for i in range(1, len(ls) - 1):
                tri = [ls[0], ls[i], ls[i + 1]]
                t = np.array([[lp[uvl].uv[0] * self.w, lp[uvl].uv[1] * self.h] for lp in tri])
                r = _raster(t, self.w, self.h)
                if r is None:
                    continue
                rows, cols, lam = r
                if flat:
                    self.px[rows, cols] = flat_c
                    continue
                ouv = np.array([old[lp][:] for lp in tri]) % 1.0
                o = lam @ ouv
                self.px[rows, cols] = src[np.clip((o[:, 1] * self.h).astype(int), 0, self.h - 1),
                                          np.clip((o[:, 0] * self.w).astype(int), 0, self.w - 1)]

    def save(self):
        self.img.pixels.foreach_set(np.ascontiguousarray(self.px).ravel())
        self.img.pack()


def trim_bands(obj, thin=0.08):
    """A top's neckband and cuffs: Avaturn makes them strips of their own (under `thin` m tall), at
    its top in the middle, and at its sleeves' ends (out past the shoulders, high up). Faces of
    each: {"neck": [...], "cuffs": [...]}."""
    me = obj.data
    parent = list(range(len(me.vertices)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for p in me.polygons:
        a = root(p.vertices[0])
        for v in p.vertices[1:]:
            b = root(v)
            if a != b:
                parent[b] = a
    islands = {}
    for p in me.polygons:
        islands.setdefault(root(p.vertices[0]), []).append(p.index)
    co = np.array([v.co[:] for v in me.vertices])
    top = co[:, 2].max()
    out = {"neck": [], "cuffs": []}
    for faces in islands.values():
        vs = sorted({v for f in faces for v in me.polygons[f].vertices})
        c = co[vs]
        if np.ptp(c[:, 2]) > thin or len(faces) > 0.1 * len(me.polygons):
            continue
        cx, cz = c[:, 0].mean(), c[:, 2].mean()
        if abs(cx) < 0.08 and c[:, 2].max() > top - 0.06:
            out["neck"] += faces
        elif abs(cx) > 0.13 and cz > top - 0.45:
            out["cuffs"] += faces
    return {k: v for k, v in out.items() if v}


def print_piece(obj, swatch_path, metres, trims=None):
    """The photographed print on a piece, as cloth: its swatch (`metres` across, tiled)
    wrapped round it by where each bit of it is (front and back from the front, sides from the
    side, blended; never from above), over its own light and shade (dyed the print's colour: it becomes the print's
    colours, its light and shade held to what folds make). Only where the piece's dyed cloth is (a
    belt keeps its own). trims {face index: hex}: faces one colour instead (a neckband, cuffs).
    Returns texels printed."""
    img = _texture_image(obj)
    if img is None or "_dyed" not in img.name or not obj.data.uv_layers or not os.path.exists(swatch_path):
        return 0
    sw_img = bpy.data.images.load(swatch_path)
    sw_img.colorspace_settings.name = "sRGB"
    sh_, sw_ = sw_img.size[1], sw_img.size[0]
    sp = np.empty(sw_ * sh_ * 4, dtype=np.float32)
    sw_img.pixels.foreach_get(sp)
    sp = sp.reshape(sh_, sw_, 4)[..., :3] ** 2.2
    bpy.data.images.remove(sw_img)
    mean = sp.reshape(-1, 3).mean(0) + 1e-4
    w, h = img.size
    px = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(h, w, 4)
    scale = sw_ / metres

    def sample(a, b):  # (metres on a plane -> the swatch, tiled: it tiles seamlessly; mirrored, the
        # print stood in kaleidoscope crosses. Between its pixels, blended: the nearest one's, thin
        # stripes had jagged, torn-looking edges)
        x, y = a * scale - 0.5, b * scale - 0.5
        x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
        fx, fy = (x - x0)[:, None], (y - y0)[:, None]
        x0, y0, x1, y1 = x0 % sw_, y0 % sh_, (x0 + 1) % sw_, (y0 + 1) % sh_
        return ((sp[y0, x0] * (1 - fx) + sp[y0, x1] * fx) * (1 - fy)
                + (sp[y1, x0] * (1 - fx) + sp[y1, x1] * fx) * fy)
    dyed = next(i for i, m in enumerate(obj.data.materials) if m is not None and m.node_tree
                and _texture_image_of(m) is img)
    me, uvl = obj.data, obj.data.uv_layers.active.data
    me.calc_loop_triangles()
    done = np.zeros((h, w), bool)
    out = px[..., :3].copy()
    cp = me.attributes.get(COPIED)
    copied = {i for i, a in enumerate(cp.data) if a.value} if cp is not None and cp.domain == "FACE" else set()
    parts_ = []
    for tri in sorted(me.loop_triangles, key=lambda t: t.polygon_index not in copied):
        if me.polygons[tri.polygon_index].material_index != dyed:
            continue
        uv = np.array([uvl[li].uv[:] for li in tri.loops])
        if np.ptp(uv, 0).max() > 0.5:
            continue
        r = _raster(uv % 1.0 * [w, h], w, h, pad=1.5)
        if r is None:
            continue
        rows, cols, lam = r
        co = lam @ np.array([me.vertices[i].co[:] for i in tri.vertices])
        # (blended by the surface's smooth normal at each texel: by each face's own, the print
        # changed at its edges, in blocks the size of the faces)
        # Only from the front (and back) and the sides: cloth hangs, and what faces up or down
        # (shoulders, the chest's top, a belly) is still cloth seen from the front; seen from above,
        # a stripe ran another way, and blended in, it smeared the stripes into grey blots.
        n = np.abs(lam @ np.array([me.vertices[i].normal[:2] for i in tri.vertices])) ** 4 + [0, 1e-6]
        n = n / n.sum(1, keepdims=True)
        col = n[:, :1] * sample(co[:, 1], co[:, 2]) + n[:, 1:2] * sample(co[:, 0], co[:, 2])
        if trims and tri.polygon_index in trims:
            col = np.broadcast_to(np.array(MA.hex_rgb(trims[tri.polygon_index]), np.float32) ** 2.2, col.shape)
        base = np.clip(px[rows, cols, :3], 0, 1) ** 2.2
        parts_.append((rows, cols, col, base @ np.array([0.2126, 0.7152, 0.0722], np.float32), (lam > 0).all(1)))
        done[rows, cols] = True
    if parts_:  # (its light and shade, as far as folds go: a pale waistband Avaturn made printed pale)
        mid = float(np.median(np.concatenate([p_[3] for p_ in parts_]))) + 1e-5
        # (each triangle's margin over its edges first, then every triangle's own texels: a margin
        # painted over the next triangle's own texels left ticks along a print's stripes)
        for own in (False, True):
            for rows, cols, col, lum, in_ in parts_:
                k = in_ == own
                out[rows[k], cols[k]] = np.clip(col[k] * np.clip(lum[k] / mid, 0.55, 1.2)[:, None], 0, 1) ** (1 / 2.2)
    px[..., :3] = np.where(done[..., None], out, px[..., :3])
    img.pixels.foreach_set(np.ascontiguousarray(px).ravel())
    img.pack()
    return int(done.sum())


def _texture_image_of(m):
    b = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if b is None or not b.inputs["Base Color"].is_linked:
        return None
    t = b.inputs["Base Color"].links[0].from_node
    return t.image if t.type == "TEX_IMAGE" else None


def gather_hems(bottom, body, bones, hems, shoes=None, rise=0.12, band=0.025, ease=0.007, folds=7, depth=0.004,
                bunch=0.006, over_shoe=0.012):
    """Trouser legs gathered in at the ankle (a drawstring's, an elastic's: cargo trousers, joggers):
    a `band` at the hem drawn in round the ankle to `ease` off the skin, the cloth above it easing
    out to the leg over `rise`, bunched by the cord in soft folds round it and rings up it. All of
    the leg at a height is drawn in alike, its turned-in hem with it (left as it was, it stood out
    of the gathered cloth in a ledge, the ankle showing through the gap). Round the shin bone's
    line (round the cloth's middle, the ankle measured thick). Not into the shoe: `over_shoe` out
    from it (the trainer's tongue and heel stand up past the hem: the cuff went into them, and lifted
    off them after, stood out in lips: far enough that its turned-in hem, inside, is clear of it
    too). Returns each leg's hem radius before and after."""
    hips = bones["Hips"][0]
    bv = np.array([v.co[:] for v in body.data.vertices])
    shoe_tree = (BVHTree.FromPolygons([v.co.copy() for v in shoes.data.vertices],
                                      [tuple(q.vertices) for q in shoes.data.polygons]) if shoes else None)
    out = {}
    for side, sign in (("Left", 1), ("Right", -1)):
        hem = hems.get(side)
        if hem is None:
            continue
        knee, ankle = bones[side + "Leg"][0], bones[side + "Foot"][0]

        def axis(z):
            k = (z - ankle.z) / max(knee.z - ankle.z, 1e-3)
            return ankle.xy.lerp(knee.xy, k)
        leg = [v for v in bottom.data.vertices if (v.co.x - hips.x) * sign > 0 and v.co.z < hem + rise]
        if len(leg) < 8:
            continue
        bins = {}
        for v in leg:
            ax = axis(v.co.z)
            r = math.hypot(v.co.x - ax.x, v.co.y - ax.y)
            k = int((v.co.z - hem + 0.02) / 0.006)
            bins[k] = max(bins.get(k, 0.0), r)

        def skin(z):
            ax = axis(z)
            near = bv[np.abs(bv[:, 2] - z) < 0.01]
            rs = np.hypot(near[:, 0] - ax.x, near[:, 1] - ax.y) if len(near) else np.array([])
            rs = rs[rs < 0.08]
            return float(np.percentile(rs, 80)) if len(rs) else 0.04
        cache = {}
        before = after = 0.0
        for v in leg:
            ax = axis(v.co.z)
            d = Vector((v.co.x - ax.x, v.co.y - ax.y))
            r = d.length
            if r < 1e-5:
                continue
            k = int((v.co.z - hem + 0.02) / 0.006)
            outer = bins.get(k, r)
            zk = round(v.co.z, 2)
            if zk not in cache:
                cache[zk] = skin(zk)
            up_ = v.co.z - hem
            t = 1.0 if up_ <= band else min(max(1 - (up_ - band) / (rise - band), 0.0), 1.0)
            t = t * t * (3 - 2 * t)
            th = math.atan2(d.y, d.x)
            want = cache[zk] + ease + depth * (0.5 + 0.5 * math.sin(folds * th + 1.3 * sign))
            if up_ > band:  # (above the band, the gathered cloth stands out a little in rings)
                want += bunch * (1 - t) * t * 4 * (0.6 + 0.4 * math.sin((up_ - band) / 0.022 * math.pi + th))
            if shoe_tree is not None:  # (outward from the shin, where the shoe is at this height)
                o = Vector((ax.x, ax.y, v.co.z))
                hit = shoe_tree.ray_cast(o, Vector((d.x / r, d.y / r, 0)), 0.15)
                if hit[0] is not None:
                    want = max(want, (hit[0] - o).length + over_shoe)
            scale = min(1.0, want / outer) if outer > 1e-5 else 1.0
            nr = r * (1 + (scale - 1) * t)
            if abs(up_) < 0.006:
                before, after = max(before, r), max(after, nr)
            v.co.x, v.co.y = ax.x + d.x / r * nr, ax.y + d.y / r * nr
        bottom.data.update()
        out[side] = (round(before, 3), round(after, 3))
    return out


LEG_FITS = {"wide": 1.0, "straight": 0.78}  # (a leg let out to this much of its thigh's width, from the
# knee down: wide legs as wide as the thigh all the way, straight ones narrowing only a little)


def let_out_legs(bottom, bones, fit, ease=0.12):
    """Trouser legs as loose as photographed: from below the crotch, every bit of a leg at a height
    is moved out from the leg's line alike, so the leg is round it at least LEG_FITS[fit] of its
    width at the top of the thigh (a jogger's legs taper to the ankle; track pants hang straight
    down from the thigh). Easing in over `ease` below the crotch. Gathered ankles (a jogger's cuff)
    are let out with it: the hem is as wide as the leg above. Returns each leg's hem radius,
    before and after."""
    share = LEG_FITS.get(fit)
    if share is None:
        return {}
    me = bottom.data
    # Finer first: Avaturn's joggers are a dozen points round a leg, rows 2 to 5 cm apart; made
    # round and wide, their facets showed (the lowest row, the longest, a band round each hem).
    below = min(bones["LeftUpLeg"][0].z, bones["RightUpLeg"][0].z) - 0.06
    bm = bmesh.new()
    bm.from_mesh(me)
    edges = list({e for f in bm.faces if all(v.co.z < below for v in f.verts) for e in f.edges})
    if edges:
        bmesh.ops.subdivide_edges(bm, edges=edges, cuts=1, use_grid_fill=True)
    bm.to_mesh(me)
    bm.free()
    co = np.array([v.co[:] for v in me.vertices])
    hips = bones["Hips"][0]
    out = {}
    for side, sign in (("Left", 1), ("Right", -1)):
        hip, knee, ankle = bones[side + "UpLeg"][0], bones[side + "Leg"][0], bones[side + "Foot"][0]

        def axis(z):  # (straight from the hip to the ankle: let out round the bones, bent at the
            # knee, the leg's outline took the bend, a kink at each knee)
            t = (z - ankle.z) / max(1e-6, hip.z - ankle.z)
            return ankle.x + (hip.x - ankle.x) * t, ankle.y + (hip.y - ankle.y) * t
        crotch = hip.z - 0.06
        idx = np.nonzero(((co[:, 0] - hips.x) * sign > 0) & (co[:, 2] < crotch))[0]
        if len(idx) < 20:
            continue
        ax = np.array([axis(z) for z in co[idx, 2]])
        off = co[idx, :2] - ax
        r = np.linalg.norm(off, axis=1)
        z = co[idx, 2]
        bins = np.floor((z - z.min()) / 0.01).astype(int)
        nb = bins.max() + 1
        outer = np.array([np.percentile(r[bins == b], 90) if (bins == b).sum() >= 3 else np.nan for b in range(nb)])
        ok = ~np.isnan(outer)
        if ok.sum() < 5:
            continue
        outer = np.interp(np.arange(nb), np.nonzero(ok)[0], outer[ok])
        mid = (z > crotch - 0.2) & (z < crotch - 0.1)  # (mid-thigh: higher up, the seat and the crotch
        # counted, and the legs came out twice as wide as the thigh)
        if mid.sum() < 5:
            continue
        top = float(np.median(r[mid]))
        knee_b = int((knee.z - z.min()) / 0.01)
        t = np.clip((np.arange(nb) - knee_b) / max(1, nb - 1 - knee_b), 0, 1)  # (0 at the knee and
        # below, 1 at the thigh)
        want = np.maximum(outer * (t > 0), share * top + (top - share * top) * t)
        want = np.maximum(want, outer)
        for b in range(min(knee_b, nb - 1) - 1, -1, -1):  # (below the knee no narrower than at it:
            # the jogger's own knee stood out of the leg let out under it, a bulge)
            want[b] = max(want[b], want[b + 1])
        scale = np.maximum(1.0, want / np.maximum(outer, 1e-4))
        k = np.ones(5) / 5  # (smoothly from height to height)
        scale = np.convolve(np.pad(scale, 2, mode="edge"), k, mode="valid")
        zc = z.min() + (np.arange(nb) + 0.5) * 0.01
        fade = np.clip((crotch - zc) / ease, 0, 1)
        scale = 1 + (scale - 1) * fade
        f = np.interp(z, zc, scale)
        # From the knee down the leg hangs round, as loose cloth does: each bit at the leg's width
        # there (let out alike, the jogger's own shape came with it: a bump at each knee), into
        # its own shape up the thigh.
        round_r = np.interp(z, zc, np.convolve(np.pad(want, 2, mode="edge"), k, mode="valid"))
        w = np.interp(z, zc, (1 - t) * fade)
        new_r = (r * f) * (1 - w) + round_r * w  # (round: a seam's ridge left standing out of it
        # showed as a line round the leg)
        f = new_r / np.maximum(r, 1e-6)
        co[idx, :2] = ax + off * f[:, None]
        hem_b = bins == 0
        out[side] = (round(float(np.percentile(r[hem_b], 90)), 3) if hem_b.any() else None,
                     round(float(np.percentile(r[hem_b] * f[hem_b], 90)), 3) if hem_b.any() else None)
    me.vertices.foreach_set("co", co.ravel())
    me.update()
    return out


def stripe_piece(obj, bones, stripes):
    """Stripes down the outside of each leg, waistband to hem (track pants), painted on the piece's
    dyed cloth: `stripes` [(hex, metres wide), ...], side by side from the front backward, centred
    on the line straight out to the side from the leg's bones (up the hip from the hip joint). Over
    the cloth's own light and shade. Returns texels painted."""
    img = _texture_image(obj)
    if img is None or "_dyed" not in img.name or not obj.data.uv_layers or not stripes:
        return 0
    me, uvl = obj.data, obj.data.uv_layers.active.data
    co = np.array([v.co[:] for v in me.vertices])
    hips = bones["Hips"][0]
    total = sum(w for _, w in stripes)
    axes = {}
    for side, sign in (("Left", 1), ("Right", -1)):  # each leg's line: hip, knee, ankle (and straight
        # up from the hip joint to the waist)
        hip, knee, ankle = bones[side + "UpLeg"][0], bones[side + "Leg"][0], bones[side + "Foot"][0]
        axes[sign] = (np.array([ankle.z, knee.z, hip.z, hip.z + 1.0]), np.array([ankle.x, knee.x, hip.x, hip.x]),
                      np.array([ankle.y, knee.y, hip.y, hip.y]))
    w, h = img.size
    px = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(h, w, 4)
    dyed = next(i for i, m in enumerate(me.materials) if m is not None and m.node_tree and _texture_image_of(m) is img)
    lin = [np.array(MA.hex_rgb(c), np.float32) ** 2.2 for c, _ in stripes]
    edges = np.cumsum([0] + [wd for _, wd in stripes]) - total / 2
    low = co[:, 2].min()
    me.calc_loop_triangles()
    hits = []
    for tri in me.loop_triangles:
        if me.polygons[tri.polygon_index].material_index != dyed:
            continue
        cen = co[list(tri.vertices)].mean(0)
        sign = 1 if cen[0] > hips.x else -1
        zs, xs, ys = axes[sign]
        if (cen[0] - np.interp(cen[2], zs, xs)) * sign < 0 or abs(cen[1] - np.interp(cen[2], zs, ys)) > total + 0.03:
            continue
        uv = np.array([uvl[li].uv[:] for li in tri.loops])
        if np.ptp(uv, 0).max() > 0.5:
            continue
        r = _raster(uv % 1.0 * [w, h], w, h, pad=1.0)
        if r is None:
            continue
        rows, cols, lam = r
        p = lam @ co[list(tri.vertices)]
        tv = co[list(tri.vertices)]  # (a texel's size on the cloth, m: the stripe's edges are blended
        # over it, cut texel by texel they stood in teeth)
        t_uv = uv * [w, h]
        a3 = np.linalg.norm(np.cross(tv[1] - tv[0], tv[2] - tv[0])) / 2
        a2 = abs(np.cross(t_uv[1] - t_uv[0], t_uv[2] - t_uv[0])) / 2
        tm = float(np.sqrt(a3 / max(a2, 1e-9)))
        dx = (p[:, 0] - np.interp(p[:, 2], zs, xs)) * sign
        dy = p[:, 1] - np.interp(p[:, 2], zs, ys)
        # (across the stripe: round the leg from straight out to the side, as cloth: by the leg's
        # outermost vertices, it zigzagged between the front and back panels' edges)
        u = np.hypot(dx, dy) * np.arctan2(dy, np.maximum(dx, 1e-6))
        near = dx > 0
        for k in range(len(stripes)):
            sel = near & (u >= edges[k] - tm / 2) & (u < edges[k + 1] + tm / 2) & (p[:, 2] >= low - 0.01)
            if sel.any():
                cover = np.clip(np.minimum(u[sel] - edges[k], edges[k + 1] - u[sel]) / max(tm, 1e-6) + 0.5, 0, 1)
                hits.append((rows[sel], cols[sel], k, cover))
    if not hits:
        return 0
    cloth = px[..., :3] ** 2.2 @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    mid = float(np.median(np.concatenate([cloth[r_, c_] for r_, c_, _, _ in hits]))) + 1e-5
    painted = np.zeros((h, w), bool)
    under = px[..., :3].copy() ** 2.2  # (the cloth, unpainted: what an edge's texel blends with)
    for rows, cols, k, cover in hits:
        shade = np.clip(cloth[rows, cols] / mid, 0.6, 1.15)[:, None]
        a = cover[:, None]
        px[rows, cols, :3] = np.clip(lin[k] * shade * a + under[rows, cols] * (1 - a), 0, 1) ** (1 / 2.2)
        painted[rows, cols] = True
    img.pixels.foreach_set(np.ascontiguousarray(px).ravel())
    img.pack()
    return int(painted.sum())


def waist_cords(bottom, bones, colour_hex, length=0.15, radius=0.0025):
    """A drawstring's two cords out of the front of the waistband, hanging down it a little apart
    (track pants, joggers), in the photo's cords' colour (white on grey: dyed with the cloth they
    were lost). They move with the hips. Returns how many were made."""
    hips = bones["Hips"][0]
    co = [v.co for v in bottom.data.vertices]
    front = [i for i, c in enumerate(co) if abs(c.x - hips.x) < 0.04 and c.y < hips.y]
    if not front:
        return 0
    top_z = max(co[i].z for i in front)
    band = [i for i in front if co[i].z > top_z - 0.03]
    anchor = min(band, key=lambda i: co[i].y)  # (the front of the waistband, at its middle)
    mat = bpy.data.materials.new("cords")
    mat.use_nodes = True
    b = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    b.inputs["Base Color"].default_value = (*[c ** 2.2 for c in MA.hex_rgb(colour_hex)], 1.0)
    b.inputs["Roughness"].default_value = CLOTH_ROUGHNESS
    bottom.data.materials.append(mat)
    slot = len(bottom.data.materials) - 1
    bm = bmesh.new()
    bm.from_mesh(bottom.data)
    bm.verts.ensure_lookup_table()
    dl = bm.verts.layers.deform.verify()
    weights = dict(bm.verts[anchor][dl].items())
    a0 = bm.verts[anchor].co.copy()
    out_dir, side_dir = Vector((0, -1, 0)), Vector((1, 0, 0))
    new_faces, made = [], 0
    for k, dx in enumerate((-0.012, 0.012)):
        top = a0 + out_dir * (0.003 + radius) + side_dir * dx - Vector((0, 0, 0.02))
        n = 6
        lean = 1 if dx > 0 else -1
        path = [top + side_dir * (lean * 0.006 * i / n) + out_dir * (0.002 * math.sin(i / n * math.pi))
                - Vector((0, 0, (length - 0.01 * k) * i / n)) for i in range(n + 1)]
        rings = []
        for i, c in enumerate(path):
            rr = radius * (1.6 if i == n else 1.0)  # (a knot at the end)
            rings.append([bm.verts.new(c + (out_dir * math.cos(a) + side_dir * math.sin(a)) * rr)
                          for a in (j * math.pi / 3 for j in range(6))])
        end = path[-1] - Vector((0, 0, 0.008))
        rings.append([bm.verts.new(end + (out_dir * math.cos(a) + side_dir * math.sin(a)) * radius * 1.2)
                      for a in (j * math.pi / 3 for j in range(6))])
        for r0, r1 in zip(rings, rings[1:]):
            for j in range(6):
                new_faces.append(bm.faces.new((r0[j], r0[(j + 1) % 6], r1[(j + 1) % 6], r1[j])))
        new_faces.append(bm.faces.new(list(reversed(rings[-1]))))
        new_faces.append(bm.faces.new(rings[0]))
        for r_ in rings:
            for v in r_:
                for g, wv in weights.items():
                    v[dl][g] = wv
        made += 1
    bmesh.ops.recalc_face_normals(bm, faces=new_faces)
    for f in new_faces:
        f.smooth = True
        f.material_index = slot
    bm.to_mesh(bottom.data)
    bm.free()
    bottom.data.update()
    return made


def hem_cords(bottom, bones, hems, length=0.055, radius=0.0022):
    """A drawstring's cord at the outside of each gathered hem: tied off, its ends hanging down the
    ankle to a toggle. In the cloth's colour, it moves with the shin. Returns how many were made."""
    hips = bones["Hips"][0]
    bm = bmesh.new()
    bm.from_mesh(bottom.data)
    bm.verts.ensure_lookup_table()
    uvl = bm.loops.layers.uv.active
    dl = bm.verts.layers.deform.verify()
    made = 0
    for side, sign in (("Left", 1), ("Right", -1)):
        hem = hems.get(side)
        if hem is None:
            continue
        ring = [v for v in bm.verts if (v.co.x - hips.x) * sign > 0 and abs(v.co.z - hem) < 0.012 and v.link_faces]
        if len(ring) < 4:
            continue
        cx = sum(v.co.x for v in ring) / len(ring)
        cy = sum(v.co.y for v in ring) / len(ring)
        anchor = max(ring, key=lambda v: (v.co.x - cx) * sign)  # (the outside of the leg)
        out_dir = Vector((anchor.co.x - cx, anchor.co.y - cy, 0)).normalized()
        uv = next((lp[uvl].uv.copy() for f in anchor.link_faces for lp in f.loops if lp.vert is anchor), None)
        weights = dict(anchor[dl].items())
        new_faces = []
        for k, (dx, ang) in enumerate(((-0.006, 0.15), (0.006, -0.1))):  # two ends, a little apart
            side_dir = out_dir.cross(Vector((0, 0, 1)))
            top = anchor.co + out_dir * (0.004 + radius) + side_dir * dx + Vector((0, 0, 0.006))
            path = [top + out_dir * (0.003 * math.sin(i / 4 * math.pi)) + side_dir * (ang * 0.02 * i / 4)
                    - Vector((0, 0, (length - 0.004 * k) * i / 4)) for i in range(5)]
            rings = []
            for i, c in enumerate(path):
                rr = radius if i < 4 else radius * 2.4  # (the toggle at the end)
                rings.append([bm.verts.new(c + (out_dir * math.cos(a) + side_dir * math.sin(a)) * rr)
                              for a in (j * math.pi / 3 for j in range(6))])
            end = path[-1] - Vector((0, 0, 0.012))
            rings.append([bm.verts.new(end + (out_dir * math.cos(a) + side_dir * math.sin(a)) * radius * 2.4)
                          for a in (j * math.pi / 3 for j in range(6))])
            for r0, r1 in zip(rings, rings[1:]):
                for j in range(6):
                    new_faces.append(bm.faces.new((r0[j], r0[(j + 1) % 6], r1[(j + 1) % 6], r1[j])))
            new_faces.append(bm.faces.new(list(reversed(rings[-1]))))
            for r_ in rings:
                for v in r_:
                    for g, wv in weights.items():
                        v[dl][g] = wv
            made += 1
        bmesh.ops.recalc_face_normals(bm, faces=new_faces)  # (facing out)
        for f in new_faces:
            f.smooth = True
            f.material_index = anchor.link_faces[0].material_index if anchor.link_faces else 0
            if uv is not None:
                for lp in f.loops:
                    lp[uvl].uv = uv
    bm.to_mesh(bottom.data)
    bm.free()
    bottom.data.update()
    return made


def _uv_up(f, uvl):
    """How a face's texture runs straight up its surface, per metre (None on an edge-on face)."""
    lp = f.loops
    p0, p1, p2 = lp[0].vert.co, lp[1].vert.co, lp[2].vert.co
    e1, e2 = p1 - p0, p2 - p0
    n = e1.cross(e2)
    if n.length < 1e-9:
        return None
    t = Vector((0, 0, 1)) - n.normalized() * n.normalized().z
    if t.length < 0.2:
        return None
    t.normalize()
    g11, g12, g22 = e1.dot(e1), e1.dot(e2), e2.dot(e2)
    det = g11 * g22 - g12 * g12
    r1, r2 = t.dot(e1), t.dot(e2)
    a, b = (r1 * g22 - r2 * g12) / det, (r2 * g11 - r1 * g12) / det
    return (lp[1][uvl].uv - lp[0][uvl].uv) * a + (lp[2][uvl].uv - lp[0][uvl].uv) * b


def _leg_texture(bm, tube, col_of, ring, cut, drop, band=0.07):
    """A lengthened leg's new cloth (`drop` long) coloured, down each column, as the `band` of the
    leg's cloth just above its cut, upside down and drawn out to length: its weave runs on down as
    soft lengthwise creases (one row's texture stretched down ran in hard streaks; mirrored back and
    forth true to size, the shading over the calf repeated in rows of blocks; sampled from further
    up, a pocket's shade came down; each column from its own place, it was a patchwork)."""
    uvl = bm.loops.layers.uv.active
    if uvl is None:
        return
    tubes = set(tube)
    got, left = {}, []
    for f in tube:
        cols = {col_of[v] for v in f.verts}
        if len(cols) != 2:
            left.append(f)
            continue
        a, b = cols
        e = bm.edges.get((a, b))
        f0 = next((x for x in e.link_faces if x not in tubes), None) if e else None
        if f0 is None:
            continue
        per_m = _uv_up(f0, uvl)  # (the face's own, both columns: taken from each corner's next
        # corner up, a diagonal one ran the texture askew, in a sawtooth down the leg)
        at = {lp.vert: (lp[uvl].uv.copy(), per_m) for lp in f0.loops if lp.vert in (a, b)}
        if per_m is None or len(at) != 2:
            left.append(f)
            continue
        for lp in f.loops:
            uv0, per_m = at[col_of[lp.vert]]
            lp[uvl].uv = uv0 + per_m * band * min((cut - lp.vert.co.z) / max(drop, 1e-4), 1.0)
            got.setdefault(lp.vert, lp[uvl].uv.copy())
    for f in left:  # (at a seam of the texture, or the ring's odd corner: as a neighbour has it)
        if all(lp.vert in got for lp in f.loops):
            for lp in f.loops:
                lp[uvl].uv = got[lp.vert]

SOCKS = "fv_socks"  # on shoes worn with socks up the shin (slides): one mesh with them, one texture
SOCK_HEM = 0.035  # (m) above the ankle joint: where full-length legs end over such socks


def shoe_hems(shoes, bones, shown=ANKLE_SHOWN):
    """Where each trouser leg's hem goes over its shoe: `shown` above the shoe's collar behind the
    ankle (see hem_above_shoes); over socks up the shin (part of the shoes), at the ankle, as the
    legs of joggers worn with slides and socks are (at the socks' top they ended at mid-shin)."""
    out = {}
    hips = bones["Hips"][0]
    if shoes.get(SOCKS):
        return {side: bones[side + "Foot"][0].z + SOCK_HEM for side in ("Left", "Right")}
    rim = rim_verts(shoes)
    for side, sign in (("Left", 1), ("Right", -1)):
        foot = bones[side + "Foot"][0]
        shoe = [v.co for v in shoes.data.vertices if (v.co.x - hips.x) * sign > 0]
        if not shoe:
            continue
        high = max(c.z for c in shoe)
        back = [shoes.data.vertices[i].co.z for i in rim if (shoes.data.vertices[i].co.x - hips.x) * sign > 0
                and shoes.data.vertices[i].co.z > high - 0.06 and shoes.data.vertices[i].co.y > foot.y - 0.01]
        out[side] = (max(back) if back else high) + shown
    return out


def smooth_corners(obj, verts):
    """The corners at `verts` (indices) take the mesh's own smooth normals (Avaturn's own normals are
    the piece's shape as it made it: on legs let out, they lit the cloth as the narrow jogger it
    was, and new cloth below, lit by its own, stood in a band). Returns corners changed."""
    me = obj.data
    at = set(verts)
    if not at:
        return 0
    plain = me.copy()  # (its own normals, from its shape: smooth but at its sharp edges, a hem's
    # fold: averaged with the hem's turn-in, the leg darkened to its end)
    if "custom_normal" in plain.attributes:
        plain.attributes.remove(plain.attributes["custom_normal"])
    auto = [c.vector.copy() for c in plain.corner_normals]
    bpy.data.meshes.remove(plain)
    cn = [c.vector.copy() for c in me.corner_normals]
    n = 0
    for li, lp in enumerate(me.loops):
        if lp.vertex_index in at:
            cn[li] = auto[li]
            n += 1
    me.normals_split_custom_set(cn)
    return n


LOOSE_KEEP = 0.06  # (m) a loose leg is cut this far above its hem, and goes on straight down


def hem_above_shoes(bottom, shoes, body, bones, shown=ANKLE_SHOWN, keep=0.035, turn=0.01, inset=0.005,
                    hemmed=(), loose=False):
    """Trouser legs that go down into the shoes (the ankles never showed) end `shown` above the top
    of each shoe, level, with a hem turned in `turn` up their inside (so the edge has a thickness).
    The leg is cut `keep` above that and goes on down to it as a plain tube: suit trousers break in
    folds over the shoe, and cut through them, the hem stood in teeth and notches. Legs that end
    above the shoes already stay. The shoe's top is its collar's behind the ankle (by the tongue's,
    the highest, 4 to 6 cm of ankle showed at the back and sides): in front, the hem rests on the
    tongue (`lift_over`). `hemmed`: legs already ended at their hem (leg_length's, gathered): they
    stay, and count. loose: legs let out to hang wide (track pants) go on down as wide (narrowed to
    the suit trousers' hem, they pinched in over the ankle). Returns the hems' heights."""
    out = {}
    hips = bones["Hips"][0]
    hems = shoe_hems(shoes, bones, shown)
    for side, sign in (("Left", 1), ("Right", -1)):
        foot = bones[side + "Foot"][0]
        leg = [v for v in bottom.data.vertices if (v.co.x - hips.x) * sign > 0 and v.co.z < hips.z - 0.3]
        if side not in hems or not leg:
            continue
        hem = hems[side]
        if min(v.co.z for v in leg) >= hem - 0.005:
            if side in hemmed:
                out[side] = round(hem, 3)
            continue
        top = hem + (LOOSE_KEEP if loose else keep)  # (loose: above the jogger's cuff, a panel of its
        # own over the leg's end: let out with it, it stood in a band round each leg)
        skin = [v.co.copy() for v in body.data.vertices if (v.co.x - hips.x) * sign > 0 and v.co.z < hem + 0.1]
        place = None if loose else straighten(bottom, leg, hem, foot, skin)
        bm = bmesh.new()
        bm.from_mesh(bottom.data)
        bm.verts.ensure_lookup_table()
        bmesh.ops.remove_doubles(bm, verts=[bm.verts[v.index] for v in leg if v.co.z < top + 0.04], dist=0.006)
        lv = [v for v in bm.verts if (v.co.x - hips.x) * sign > 0 and v.co.z < hips.z - 0.3]
        geom = lv + list({e for v in lv for e in v.link_edges}) + list({f for v in lv for f in v.link_faces})
        src = bm.copy()  # the leg as it was: the tube's texture is the leg's above it, mirrored
        src.faces.ensure_lookup_table()
        src_tree = BVHTree.FromBMesh(src)
        src_uv = src.loops.layers.uv.active
        res = bmesh.ops.bisect_plane(bm, geom=geom, plane_co=Vector((0, 0, top)), plane_no=Vector((0, 0, 1)),
                                     clear_inner=True)
        edges = [e for e in res["geom_cut"] if isinstance(e, bmesh.types.BMEdge) and e.is_valid and e.is_boundary]
        if edges and loose:  # (the leg from the knee down drawn out to the hem: a tube added under the cut,
            # its texture and light its own, stood in a band round each leg)
            knee_z = bones[side + "Leg"][0].z
            for v in bm.verts:
                if v.is_valid and (v.co.x - hips.x) * sign > 0 and v.co.z < knee_z:
                    v.co.z = knee_z - (knee_z - v.co.z) * (knee_z - hem) / max(knee_z - top, 1e-3)
            ring2 = {v for e in edges for v in e.verts}
            edges2 = edges
            centre2 = sum((v.co for v in ring2), Vector()) / len(ring2)
        if edges and not loose:
            ring = {v for e in edges for v in e.verts}
            centre = sum((v.co for v in ring), Vector()) / len(ring)
            k = (top - hem) / max(top - foot.z, 1e-3)  # down the line toward the ankle joint
            shift = Vector(((foot.x - centre.x) * k, (foot.y - centre.y) * k, hem - top))
            if loose:  # (straight down: slanted in, the leg creased where the tube began)
                shift.x = shift.y = 0.0
            ext = bmesh.ops.extrude_edge_only(bm, edges=edges)
            low = [g for g in ext["geom"] if isinstance(g, bmesh.types.BMVert)]
            for v in low:
                v.co += shift
                if place:  # (the ring at the cut is the tube's top: it narrows on down to the hem)
                    m, _ = place(Vector((1, 0)), top)
                    d = v.co.xy - shift.xy - m
                    if d.length > 1e-4:
                        mh, want = place(d, hem)
                        v.co.x, v.co.y = want[:]
            tube = [g for g in ext["geom"] if isinstance(g, bmesh.types.BMFace)]
            mirror_uvs(bm, tube, ring)
            uvl = bm.loops.layers.uv.active
            if uvl is not None and src_uv is not None:  # (from the slivers the cut left over the ring, it
                # streaked)
                for nf in tube:
                    for lp in nf.loops:
                        if lp.vert in ring:
                            continue
                        r = next((x.other_vert(lp.vert) for x in lp.vert.link_edges if x.other_vert(lp.vert) in ring), None)
                        if r is None:
                            continue
                        loc, _, fi, _ = src_tree.find_nearest(r.co + Vector((0, 0, top - hem)), 0.1)
                        if loc is None:
                            continue
                        f = src.faces[fi]
                        w = poly_3d_calc([l.vert.co for l in f.loops], loc)
                        uv = sum((l[src_uv].uv * x for l, x in zip(f.loops, w)), Vector((0, 0)))
                        at_r = next((q[uvl].uv for q in nf.loops if q.vert is r), None)
                        if at_r is not None and (uv - at_r).length < 0.06:  # (not across a seam of
                            # its texture: on suit trousers' side, a pocket's patch came down)
                            lp[uvl].uv = uv
            ring2 = set(low)
            edges2 = [e for e in bm.edges if e.is_boundary and all(x in ring2 for x in e.verts)]
            centre2 = place(Vector((1, 0)), hem)[0].to_3d() if place else centre + shift
        if edges:
            ext2 = bmesh.ops.extrude_edge_only(bm, edges=edges2)
            for v in [g for g in ext2["geom"] if isinstance(g, bmesh.types.BMVert)]:
                d = Vector((v.co.x - centre2.x, v.co.y - centre2.y, 0))
                v.co += Vector((0, 0, turn)) - (d.normalized() * inset if d.length > 1e-6 else Vector())
            inside = [g for g in ext2["geom"] if isinstance(g, bmesh.types.BMFace)]
            mirror_uvs(bm, inside, ring2)
            for f in inside:  # the turn-in faces the leg's inside, and its fold is a hard edge (the
                # tube's normals and its averaged at the hem: the app's viewer shaded it in a dark band)
                f.normal_update()
                if f.normal.dot(Vector((f.calc_center_median().x - centre2.x, f.calc_center_median().y - centre2.y, 0))) > 0:
                    f.normal_flip()
            for e in edges2:
                e.smooth = False
        src.free()
        bm.to_mesh(bottom.data)
        bm.free()
        bottom.data.update()
        out[side] = round(hem, 3)
    return out


def band_top(bottom, bones, bins=72, layer=0.025):
    """The top edge of a bottom's waistband round the body: per direction from the hips' axis
    (`bins` of them), its height. Only open edges with no more than `layer` of the bottom above
    them count: a pocket's or coin pocket's opening has the whole band above it, but at the front
    the band's own ends lie over each other (counting no edge with anything above, suit trousers'
    front had no top and a tucked shirt hung over it in a V)."""
    hips = bones["Hips"][0]
    _, high = waistband(bottom, bones)
    tree = BVHTree.FromPolygons([v.co.copy() for v in bottom.data.vertices],
                                [tuple(q.vertices) for q in bottom.data.polygons])
    ang = lambda c: int((math.atan2(c.y - hips.y, c.x - hips.x) + math.pi) / (2 * math.pi) * bins) % bins
    small = {i for comp in islands(bottom) if len(comp) <= 80 for i in comp}  # buttons, rivets, loops, labels
    small |= belt_verts(bottom)  # (the band's own top, under a belt)
    uses = {}
    for q in bottom.data.polygons:
        for key in q.edge_keys:
            uses[key] = uses.get(key, 0) + 1
    points = []  # along the open edges every 5 mm (by their vertices alone, a direction between two
    # of the band's top got only something lower: dips the shirt's corners stood out of)
    vs = bottom.data.vertices
    for (a, b), n in uses.items():
        if n != 1 or a in small or b in small or max(vs[a].co.z, vs[b].co.z) < high - 0.1:
            continue
        k = max(1, int((vs[a].co - vs[b].co).length / 0.005))
        points += [vs[a].co.lerp(vs[b].co, j / k) for j in range(k)]
    edge = [None] * bins
    for c in points:
        if c.z < high - 0.1:
            continue
        o, above = c + Vector((0, 0, 0.002)), 0.0
        for _ in range(8):  # the highest of the bottom straight above, within 10 cm
            hit = tree.ray_cast(o, Vector((0, 0, 1)), 0.1)
            if hit[0] is None:
                break
            above = hit[0].z - c.z
            o = hit[0] + Vector((0, 0, 0.001))
        if above > layer:
            continue
        b = ang(c)
        edge[b] = c.z if edge[b] is None else max(edge[b], c.z)  # (the band's ends at the fly are
        # open edges going down too: the lowest of a direction was the fly's)
    known = [b for b in range(bins) if edge[b] is not None]
    if not known:
        return ang, [high] * bins
    for b in range(bins):  # gaps take the nearest known direction's
        if edge[b] is None:
            edge[b] = edge[min(known, key=lambda k: min(abs(k - b), bins - abs(k - b)))]
    edge = [sorted(edge[(b + k) % bins] for k in range(-2, 3))[2] for b in range(bins)]  # (a loop, a notch)
    return ang, edge


def cut_tails(top, bottom, bones, depth=0.015):
    """A tucked top's torso ends `depth` under the lowest of the bottom's band's top edge, cut level
    across (further in, it showed through the pockets' and coin pocket's openings; by whole vertices,
    a shirt's rows 3 cm apart at the waist, the hem jumped up above the band, a gap seen through).
    Returns the cut's height."""
    hips = bones["Hips"][0]
    _, edge = band_top(bottom, bones)
    cut = min(edge) - depth
    dom = dominant_bones(top)
    torso = {i for i, v in enumerate(top.data.vertices)
             if not (dom[i] and ("Arm" in dom[i] or "Hand" in dom[i])) and v.co.z < hips.z + 0.3}
    bm = bmesh.new()
    bm.from_mesh(top.data)
    bm.verts.ensure_lookup_table()
    faces = [f for f in bm.faces if all(v.index in torso for v in f.verts)]
    verts = list({v for f in faces for v in f.verts})
    edges = list({e for f in faces for e in f.edges})
    bmesh.ops.bisect_plane(bm, geom=verts + edges + faces, plane_co=Vector((0, 0, cut)),
                           plane_no=Vector((0, 0, 1)), clear_inner=True)
    bm.to_mesh(top.data)
    bm.free()
    top.data.update()
    return round(cut, 3)


def tuck_into(top, bottom, bones, gap=0.01, ease=0.04, over=0.03):
    """A top tucked into a bottom: its torso below the band's top edge (round the body, where it is)
    goes `gap` inside the bottom's outer layer that way from the hips' upright axis, and so does
    `over` above it (a shirt's rows are 3 cm apart: a face from a row inside up to one standing out
    crossed the band's top edge outside it, in teeth), easing in over `ease` above that (by the nearest surface instead, the overlapping ends of suit trousers'
    band left the shirt in front of them; make_avatar's tuck_body reaches 2.5 cm only). Returns how
    many moved."""
    hips = bones["Hips"][0]
    small = {i for comp in islands(bottom) if len(comp) <= 80 for i in comp}  # (a side adjuster's tab)
    small |= belt_verts(bottom)  # (just inside a belt, the shirt stood between it and the band and poked
    # through it)
    tree = BVHTree.FromPolygons([v.co.copy() for v in bottom.data.vertices],
                                [tuple(q.vertices) for q in bottom.data.polygons
                                 if not any(i in small for i in q.vertices)])
    ang, edge = band_top(bottom, bones)
    dom = dominant_bones(top)
    moved = 0
    for i, v in enumerate(top.data.vertices):
        e = edge[ang(v.co)]
        if v.co.z > e + over + ease or (dom[i] and ("Arm" in dom[i] or "Hand" in dom[i])):
            continue
        d = Vector((v.co.x - hips.x, v.co.y - hips.y, 0))
        r = d.length
        if r < 1e-4:
            continue
        d /= r
        z = min(v.co.z, e - 0.005)
        o, out = Vector((hips.x, hips.y, z)), None
        for _ in range(8):  # the outermost layer within 5 cm outside the shirt (the first, the
            # pockets' bags deep inside, drew the shirt in so far its slope in showed through)
            hit = tree.ray_cast(o, d, 0.5)
            if hit[0] is None:
                break
            dist = (hit[0] - Vector((hips.x, hips.y, z))).length
            if dist > r + 0.05:
                break
            out = dist
            o = hit[0] + d * 0.001
        if out is None:
            continue
        inner = out - gap
        if r <= inner:
            continue
        w = 1.0 if v.co.z <= e + over else (e + over + ease - v.co.z) / ease
        v.co.x, v.co.y = (Vector((hips.x, hips.y)) + d.xy * (r + (inner - r) * w))[:]
        moved += 1
    top.data.update()
    return moved


def below_legs(bottom, bones, by=0.003):
    """Whether a point is below a bottom's leg on its side: the skin there is seen, never under it
    (between a jogger's cuff and a sandal, a face of the ankle went as poking out of it, a hole)."""
    hx = bones["Hips"][0].x
    low = {}
    for v in bottom.data.vertices:
        k = v.co.x > hx
        low[k] = min(low.get(k, 9.0), v.co.z)
    return lambda co: co.z < low.get(co.x > hx, -9.0) - by


def ankles_level(body, shoes, bones, under=0.035):
    """Each leg's skin cut level `under` the lowest of its shoe's collar (the shoe's open edges
    near its top), all below going (1 cm under, a trainer was empty inside: its white lining showed
    beside the tongue in jagged bits; what the shoe covers goes in hide_under). Returns the cut
    heights."""
    hips = bones["Hips"][0]
    rim = rim_verts(shoes)
    out = {}
    for side, sign in (("Left", 1), ("Right", -1)):
        mine = [shoes.data.vertices[i].co for i in rim if (shoes.data.vertices[i].co.x - hips.x) * sign > 0]
        allz = [v.co.z for v in shoes.data.vertices if (v.co.x - hips.x) * sign > 0]
        if not mine or not allz:
            continue
        top = max(allz)
        collar = [c.z for c in mine if c.z > top - 0.05]
        if not collar:
            continue
        cut = min(collar) - under
        bm = bmesh.new()
        bm.from_mesh(body.data)
        bm.verts.ensure_lookup_table()
        lv = [v for v in bm.verts if (v.co.x - hips.x) * sign > 0 and v.co.z < top + 0.15]
        faces = list({f for v in lv for f in v.link_faces if all(x in set(lv) for x in f.verts)})
        geom = list({v for f in faces for v in f.verts}) + list({e for f in faces for e in f.edges}) + faces
        bmesh.ops.bisect_plane(bm, geom=geom, plane_co=Vector((0, 0, cut)), plane_no=Vector((0, 0, 1)),
                               clear_inner=True)
        bm.to_mesh(body.data)
        bm.free()
        out[side] = round(cut, 3)
    body.data.update()
    return out


def ankles_in(body, bottom, bones, cuts, gap=0.006, up=0.2, below=0.03):
    """Skin up a trouser leg from its hem (cut above the shoe) stays `gap` inside it, drawn in to
    the leg's middle (at the hem, a calf fuller than the leg poked through in a patch). Returns
    how many moved."""
    tree = BVHTree.FromPolygons([v.co.copy() for v in bottom.data.vertices],
                                [tuple(q.vertices) for q in bottom.data.polygons])
    hips = bones["Hips"][0]
    moved = 0
    for side, sign in (("Left", 1), ("Right", -1)):
        cut = cuts.get(side)
        if cut is None:
            continue
        leg = [v.co for v in bottom.data.vertices if (v.co.x - hips.x) * sign > 0 and cut - 0.001 < v.co.z < cut + up + 0.02]
        if len(leg) < 8:
            continue
        for v in body.data.vertices:
            if (v.co.x - hips.x) * sign <= 0 or not (cut - below < v.co.z < cut + up):
                continue
            z = max(v.co.z, cut + 0.003)  # (under the hem, no wider than it: a face from skin kept
            # there up to skin drawn in poked out over the hem in notches)
            ring = [c for c in leg if abs(c.z - z) < 0.015]
            if len(ring) < 4:
                continue
            mid = sum(ring, Vector()) / len(ring)
            mid.z = z
            d = Vector((v.co.x - mid.x, v.co.y - mid.y, 0))
            r = d.length
            if r < 1e-4:
                continue
            d /= r
            hit = tree.ray_cast(mid, d, 0.2)
            if hit[0] is None or r <= hit[3] - gap:
                continue
            v.co = Vector((mid.x, mid.y, v.co.z)) + d * (hit[3] - gap)
            moved += 1
    body.data.update()
    return moved


def wear_pieces(parts, bones, pieces, bare_path, angle, ma, tuck=None, belt_glb=None):
    """The user's own Avaturn outfit with pieces of their other Avaturn outfits in place of its own:
    each of `pieces` ({"slot": top, bottom or shoes, "glb": an Avaturn export of the same avatar in
    another outfit}) is that outfit's piece, made by Avaturn on this very body, so it fits as it is,
    with no reshaping. The skin is the user's whole body (bare_path, their Avaturn export with no
    clothes): the dressed export's own body has none where its own clothes covered it (a T-shirt
    in place of a long-sleeved top showed holes for arms). Then each piece hides what is under it:
    the body, and, inside out, shoes, bottom, top (a top tucked into its own outfit's bottom is
    tucked into this one). tuck: True or False to tuck the top into the bottom or not, whatever its
    own outfit did; an untucked piece with "hang" (m) hangs that far below the bottom's waistband.
    belt_glb: an export of the user's in an outfit with a belt: a tucked top's trousers with none wear
    it (tucked, a plain waistband looked unfinished). Returns a report."""
    report = {}
    tucked = {}
    hang = {}
    sleeves = {}
    lengths = {}
    gathered = {}
    prints = {}
    fits = {}
    stripes = {}
    cords = {}
    at_waist = {}
    for pc in pieces:
        slot = pc["slot"]
        ref, ref_bones = load_avaturn(pc["glb"], angle)
        if slot not in ref:
            raise RuntimeError(f"the outfit {os.path.basename(pc['glb'])} has no {slot}")
        if slot == "top" and "bottom" in ref:
            tucked[slot] = tucked_in(ref["top"], ref["bottom"], ref_bones)
        if "top" in ref and "bottom" in ref:
            belt = loose_bands(ref["top"], ref_bones)
            if not belt:  # no belt: of the bands at the waist apart from the top, its trousers' bits
                # (tabs) go with them, and the rest, a layered top's hem strip below its tee, goes
                # (left with the top, worn over other trousers, it hung loose at the back in patches)
                bands = loose_bands(ref["top"], ref_bones, need_metal=False)
                tc, bc = vertex_colours(ref["top"]), vertex_colours(ref["bottom"])
                if bands and tc is not None and bc is not None:
                    bm_ = np.median(bc, axis=0)
                    bset = set(bands)
                    theirs = [i for c in islands(ref["top"]) if c[0] in bset
                              and float(np.linalg.norm(np.median(tc[c], axis=0) - bm_)) < 0.25 for i in c]
                    if theirs:
                        join_into(ref["bottom"], split_off(ref["top"], theirs, "tabs"))
                    report.setdefault("top_hem_strips_dropped", len(bset) - len(theirs))
                    delete_verts(ref["top"], sorted(bset))
            if belt:
                report.setdefault("belt_with_bottom", len(belt))
                band = split_off(ref["top"], belt, "band")
                delete_verts(ref["top"], belt)
                band.data.attributes.new(BELT, "BOOLEAN", "POINT").data.foreach_set("value", [True] * len(band.data.vertices))
                join_into(ref["bottom"], band)
        piece = ref.pop(slot)
        if slot == "bottom":  # (it is the trousers' waistband at the back: without it, the skin
            # there showed, in holes)
            gone = foreign_bands(piece, ref_bones)
            if gone:
                report["bottom_foreign_bands_dropped"] = delete_verts(piece, sorted(gone))
        for o in ref.values():
            bpy.data.objects.remove(o, do_unlink=True)
        if slot in parts:
            if slot == "bottom" and "top" in parts:  # bits of the trousers going that Avaturn made
                # part of the top (the jeans' back pockets stayed, blue, on cargo trousers)
                bands = set(loose_bands(parts["top"], bones, need_metal=False))
                tc, oc = vertex_colours(parts["top"]), vertex_colours(parts["bottom"])
                if bands and tc is not None and oc is not None:
                    om = np.median(oc, axis=0)
                    report["old_bottom_bits_dropped"] = delete_verts(parts["top"], sorted(
                        i for c in islands(parts["top"]) if c[0] in bands
                        and float(np.linalg.norm(np.median(tc[c], axis=0) - om)) < 0.25 for i in c))
            bpy.data.objects.remove(parts.pop(slot), do_unlink=True)
        piece.name = slot
        parts[slot] = piece
        report[slot] = {"from": os.path.basename(pc["glb"]), **({"tucked": tucked[slot]} if slot in tucked else {})}
        if slot == "top":  # a cap or hat came with the outfit's top: it isn't the top
            co = [v.co for v in piece.data.vertices]
            hat = [i for comp in islands(piece) if min(co[i].z for i in comp) > bones["Head"][0].z for i in comp]
            if hat:
                report["hat_removed"] = delete_verts(piece, hat)
            if pc.get("layers") == "outer":  # (before it is dyed: by its own colours)
                report["under_layer_dropped"] = drop_under_layer(piece, bones)
        if pc.get("colour_hex"):
            report[slot]["dyed"] = dye_piece(piece, pc["colour_hex"], pc.get("flatten", False), ma,
                                             matte=slot != "shoes")
        if pc.get("hang"):
            hang[slot] = float(pc["hang"])
        if pc.get("sleeves") in ("full", "rolled"):
            sleeves[slot] = pc["sleeves"]
        if slot == "bottom" and pc.get("length") in ("full", "three-quarter", "shorts"):
            lengths[slot] = pc["length"]
        if slot == "bottom" and pc.get("hems") == "gathered":
            gathered[slot] = True
        if pc.get("print") and pc.get("print_m"):
            prints[slot] = (pc["print"], float(pc["print_m"]), pc.get("trims") or {})
        if slot == "bottom" and (pc.get("fit") in LEG_FITS or pc.get("hems") == "open"):
            fits[slot] = pc.get("fit") if pc.get("fit") in LEG_FITS else "straight"  # (open ankles: a
            # jogger's cuff let out)
        if slot == "bottom" and pc.get("stripes"):
            stripes[slot] = [(c, float(wd)) for c, wd in pc["stripes"]]
        if slot == "bottom" and pc.get("cords"):
            cords[slot] = pc["cords"]
        if slot == "bottom" and pc.get("waist") == "drawstring":
            at_waist[slot] = True
        if slot == "shoes" and pc.get("socks"):
            piece[SOCKS] = True  # (shoe_hems: the legs' hems go to the ankle, over the socks)
    if prints:  # (faces that will take other faces' texels are marked, to print them first)
        for obj in parts.values():
            if obj.type == "MESH" and obj.data.attributes.get(COPIED) is None:
                obj.data.attributes.new(COPIED, "INT", "FACE")
    if tuck is not None:
        tucked["top"] = bool(tuck)
    if "top" in parts and "bottom" in parts and tucked.get("top"):
        # tucked in, the top reaches well into the bottom (above a lower waistband, a gap showed)
        waist = max(v.co.z for v in parts["bottom"].data.vertices if abs(v.co.z - bones["Hips"][0].z) < 0.3)
        hem = min(v.co.z for v in parts["top"].data.vertices)
        if hem > waist - 0.05:
            report["top_reaches_into_bottom"] = hang_over(parts["top"], parts["bottom"], bones, 0.06)
    if "top" in parts and "bottom" in parts and not tucked.get("top") and hang.get("top"):
        report["top_hung_over"] = hang_over(parts["top"], parts["bottom"], bones, hang["top"])
        if report["top_hung_over"]:
            report["bottom_pieces_under_top"] = delete_verts(parts["bottom"], covered_pieces(parts["bottom"], parts["top"]))
            report["top_underlap"] = underlap(parts["top"], bones["Hips"][0].z + 0.25)
            report["top_lifted_over_bottom"] = lift_over(parts["top"], parts["bottom"], gap=0.006, reach=0.1)
            waist = max(v.co.z for v in parts["bottom"].data.vertices if abs(v.co.z - bones["Hips"][0].z) < 0.3)
            report["top_hangs_straight"] = hang_straight(parts["top"], bones, bones["Hips"][0].z + 0.25, waist)
            # Then out past the bottom, every layer of it: its waistband is folded double, and the hem
            # caught between the two was nearest the inner one, facing in, so it seemed outside; the
            # seat stood out over the top's lowest few cm in a ragged band
            report["top_out_past_bottom"] = lift_out(parts["top"], parts["bottom"], bones["Hips"][0], gap=0.006,
                                                     only=lambda co: co.z < waist + 0.03)
    if bare_path:  # one skin, head to toe, under whatever the outfit now is
        for k in ("head", "hands", "feet"):
            if k in parts:
                bpy.data.objects.remove(parts.pop(k), do_unlink=True)
        body = load_bare(bare_path, angle)
        body.name = "body"
        if "bottom" in parts and (("top" in parts and tucked.get("top")) or (
                at_waist.get("bottom") and not report.get("top_hung_over"))):  # (a top hanging over
            # it covers the waist; raised after the top was lifted over it, it poked through in specks)
            # (a tucked shirt showed long; an elastic waist, track pants', is worn at the waist: left
            # as low as Avaturn's joggers sit at the back, the skin above them showed, a slit in it)
            report["waist_raised"] = raise_waist(parts["bottom"], body, bones,
                                                 front_to=TUCKED_WAIST if tucked.get("top") else ELASTIC_WAIST,
                                                 back=0.015 if tucked.get("top") else ELASTIC_BACK)
            if "fv_crotch" in parts["bottom"]:  # the skin between the legs, the crotch come up off it
                # (in the bottom's colour as underwear, it stood out of the trousers in a spike)
                low_c, high_c = parts["bottom"]["fv_crotch"]
                hx = bones["Hips"][0].x
                report["skin_under_raised_crotch"] = delete_verts(body, [
                    v.index for v in body.data.vertices
                    if low_c - 0.08 < v.co.z < high_c + 0.06 and abs(v.co.x - hx) < 0.07])
                # (from 8 cm below where the crotch was: the underwear's, hanging lower, showed
                # between the legs in shards; inside the trouser legs, none of it is seen)
                report["skin_out_of_raised_seat"] = delete_verts(body, outside_of(
                    body, parts["bottom"], lambda c: abs(c.x - hx) < 0.1 and low_c - 0.08 < c.z < bones["Hips"][0].z))
                # (the crease between the buttocks, the seat's seam come up across it, poked out)
            if belt_glb:  # (a belt of the bottom's own outfit is only its front, cut on the slant)
                report["own_belt_dropped"] = delete_verts(parts["bottom"], sorted(belt_verts(parts["bottom"])))
                report["own_loops_dropped"] = delete_verts(parts["bottom"], own_loops(parts["bottom"], bones))
                report["belt_added"] = add_belt(parts["bottom"], belt_glb, bones, angle)
        if "bottom" in parts:
            report["band_under_belt"] = under_belt(parts["bottom"], bones)
            report["flaps_down"] = flaps_down(parts["bottom"], bones)
        hem_at = (shoe_hems(parts["shoes"], bones) if gathered.get("bottom") and lengths.get("bottom") == "full"
                  and "shoes" in parts else None)
        if "bottom" in parts and lengths.get("bottom"):  # as long as the photographed one
            report["leg_length"] = leg_length(parts["bottom"], parts.get("shoes"), bones, lengths["bottom"],
                                              printed="bottom" in prints, hem_at=hem_at)
        if "bottom" in parts and fits.get("bottom"):  # as loose as photographed
            report["legs_let_out"] = let_out_legs(parts["bottom"], bones, fits["bottom"])
        if "bottom" in parts and "shoes" in parts:
            report["hems_above_shoes"] = hem_above_shoes(
                parts["bottom"], parts["shoes"], body, bones,
                hemmed=[k for k, z in (report.get("leg_length") or {}).items() if hem_at and z is not None
                        and not isinstance(z, dict)], loose=bool(report.get("legs_let_out")))
        if "bottom" in parts and report.get("legs_let_out"):
            crotch = min(bones["LeftUpLeg"][0].z, bones["RightUpLeg"][0].z) - 0.06
            report["leg_normals_smoothed"] = smooth_corners(
                parts["bottom"], [v.index for v in parts["bottom"].data.vertices if v.co.z < crotch])
        if "bottom" in parts and "shoes" in parts and parts["shoes"].get(SOCKS) and report.get("hems_above_shoes"):
            # The socks under the legs go (one mesh with the shoes, they poked through the cloth),
            # up from just inside each hem.
            hx = bones["Hips"][0].x
            hems = report["hems_above_shoes"]
            report["socks_covered"] = delete_verts(parts["shoes"], [
                v.index for v in parts["shoes"].data.vertices
                if (side := "Left" if v.co.x > hx else "Right") in hems and v.co.z > hems[side] + 0.012])
        if "bottom" in parts and gathered.get("bottom") and report.get("hems_above_shoes"):
            # (gathered in at the ankle, as photographed: a drawstring's cord at each)
            report["hems_gathered"] = gather_hems(parts["bottom"], body, bones, report["hems_above_shoes"],
                                                  parts.get("shoes"))
            report["hem_cords"] = hem_cords(parts["bottom"], bones, report["hems_above_shoes"])
        if "bottom" in parts and cords.get("bottom"):
            report["waist_cords"] = waist_cords(parts["bottom"], bones, cords["bottom"])
        if "shoes" in parts:  # a foot is all inside its shoe: none of it may show through (but the
            # ankle above the shoe's top shows below a hem: by bones alone, it went in jagged bits)
            dom = dominant_bones(body)
            sv = [v.co.copy() for v in parts["shoes"].data.vertices]

            def in_shoe_at(co):  # below the shoe's top round it (its collar is lower at the sides;
                # within 3 cm, the heel's higher back took in the outer ankle above the collar's
                # dip, pushed in under 3/4 shorts, a crater)
                near = [c.z for c in sv if (c.x - co.x) ** 2 + (c.y - co.y) ** 2 < 0.015 ** 2]
                return not near or co.z < max(near) - 0.005

            def in_shoe(v):
                return in_shoe_at(v.co)
            report["shoes_cover"] = cover = foot_covered(body, parts["shoes"], dom)
            open_shoes = cover < OPEN_BELOW  # (slides, sandals: the foot shows between the straps,
            # and stays whole; cut as in a trainer, it was in shards between them)
            if open_shoes:
                pass
            else:  # the skin ends level, under the lowest of the shoe's collar (by the foot's bones, it
                # ended in jagged bits standing out of the collar, the shoe's lining showing between
                # them: above jogger cuffs, a torn ankle)
                report["ankles_cut_at"] = ankles_level(body, parts["shoes"], bones)
        # (no skin pushed in under the pieces: tucked, the neck under a collar crumpled into folds.
        # The bare body is a little fuller than the one Avaturn made its clothes on, and poked out
        # through a shirt's chest and a jeans' hips: what they cover goes, all but a narrow band at
        # their openings, and so does skin still poking out further from them)
        if "top" in parts and sleeves.get("top"):  # long sleeves down to the wrist, or rolled up
            report["sleeves_" + sleeves["top"]] = sleeves_as(parts["top"], body, bones, sleeves["top"])
        if "top" in parts:  # off the skin: drawn out, a shirt can lie on it (its dip behind a buckle);
            # tucked in, the chest kept along its buttoned front poked through it in specks
            was = [v.co.copy() for v in parts["top"].data.vertices]
            report["top_off_skin"] = ma.lift_garment(parts["top"], body, gap=0.006, reach=0.05)
            # (layered, a long sleeve under a tee's: lifted alike, it came out through the tee's
            # sleeve band in patches, torn-looking)
            report["top_layers_kept"] = keep_layers(parts["top"], was)
        v_open = seen_in_v(body, parts["top"], bones["Neck"][0]) if "top" in parts else None
        hems = report.get("hems_above_shoes") or {}
        cut_to = {k: z for k, z in (report.get("leg_length") or {}).items()
                  if z is not None and lengths.get("bottom") != "full"}
        hx = bones["Hips"][0].x

        def below_hem(co, up=0.07):  # (a leg cut shorter: the skin up inside its hem stays, or seen
            # up it, it ended in ragged bits; well up, as a loose leg shows it)
            k = "Left" if co.x > hx else "Right"
            return co.z < hems.get(k, -1.0) - 0.003 or co.z < cut_to.get(k, -1.0) + up
        shown = {  # skin a piece can't cover (the ankle between a hem and a shoe: a face of it went, a
            # hole by the outer ankle bone)
            "shoes": (lambda co: not in_shoe_at(co)) if "shoes" in parts else None,
            "bottom": below_hem if hems or cut_to else below_legs(parts["bottom"], bones) if "bottom" in parts else None,
            "top": v_open}
        for k in ("shoes", "bottom", "top"):
            if k == "shoes" and k in parts and open_shoes:  # (the foot stays as it is: pushed in
                # under the straps, and off the sole, it went flat and pale, its toes gone)
                continue
            if k in parts:
                spare = shown[k]
                hid = (lambda co: below_hem(co, 0.25)) if k == "bottom" and cut_to else spare
                if k == "bottom":  # (above its waist, skin isn't under it: joggers sit low at the back,
                    # and a face of the skin above them went, a hole)
                    over = above_waist(parts[k], bones)
                    hid = (lambda co, o=hid: over(co) or bool(o and o(co)))
                if k == "top":  # (at its hem, skin stays: a tee's back hem stands out over the waist and
                    # lifts as he sways, and the skin there went, a hole above low trousers)
                    below = below_top_hem(parts["top"], bones)
                    hid = (lambda co, o=hid: below(co) or bool(o and o(co)))
                report["skin_hidden_by_" + k] = hide_under(body, parts[k], rim_keep=0.015, tuck=False, facing=True,
                                                           spare=hid)
                if k != "top":  # (under jeans, the underwear showed through by their pockets; pushed in,
                    # it doesn't, and there no collar crumples)
                    if k == "bottom":  # (not the skin above it: pushed in there, it was dented)
                        keep = [(v.index, v.co.copy()) for v in body.data.vertices if over(v.co)]
                    if k == "shoes" and spare:  # (nor the ankle above a shoe's collar: under 3/4
                        # shorts, the outer ankle was dented in, flat facets in a crater)
                        keep = [(v.index, v.co.copy()) for v in body.data.vertices if spare(v.co)]
                    report["skin_under_" + k] = holding_kept(body, ma.tuck_body, body, parts[k])
                    if k == "bottom" or (k == "shoes" and spare):
                        for i, c in keep:
                            body.data.vertices[i].co = c
                        body.data.update()
                if k == "top":  # (at the collar, a speck of neck through it went, and with it a face of
                    # the neck above, a hole: there it is pushed in, below)
                    neck_z = bones["Neck"][0].z - 0.03
                    spare = (lambda co, o=spare: co.z > neck_z or below(co) or bool(o and o(co)))
                report["skin_poking_" + k] = drop_pokes(body, parts[k], far=0.02, spare=spare)
        if "top" in parts:  # the skin kept in a shirt's open V lies behind its front panels
            report["v_skin_behind_top"] = behind_front(body, parts["top"], v_open)
            report["kept_skin_under_top"] = push_kept_pokes(body, parts["top"])
        if report.get("top_hung_over"):  # under a shirt hanging over the trousers, from its hem to the
            # navel, the torso is all covered (skin kept along its buttoned front poked through)
            hem = min(v.co.z for v in parts["top"].data.vertices)
            top_z = bones["Hips"][0].z + 0.2
            dom = dominant_bones(body)
            report["skin_under_hung_top"] = delete_verts(body, [
                i for i, v in enumerate(body.data.vertices)
                if hem + 0.02 < v.co.z < top_z and not (dom[i] and ("Arm" in dom[i] or "Hand" in dom[i]))])
        if "top" in parts and "bottom" in parts and tucked.get("top"):
            # a top tucked in covers the torso down into the bottom: the skin there goes (the
            # underwear, in the bottom's colour, stood above a lower waistband in zigzags in front of
            # the shirt pushed in behind it)
            low, high = waistband(parts["bottom"], bones)
            dom = dominant_bones(body)
            report["skin_under_tucked_top"] = delete_verts(body, [
                i for i, v in enumerate(body.data.vertices)
                if low - 0.04 < v.co.z < max(bones["Hips"][0].z + 0.2, high + 0.06)
                and not (dom[i] and ("Arm" in dom[i] or "Hand" in dom[i]))])
        if report.get("hems_above_shoes"):
            report["ankles_in_legs"] = ankles_in(body, parts["bottom"], bones, report["hems_above_shoes"])
        if "bottom" in parts:
            report["underwear_as_bottom"] = underwear_as(body, parts["bottom"], bones,
                                                         low=bones["Hips"][0].z - 0.1 if cut_to else None)
    if "shoes" in parts and "bottom" in parts:
        report["bottom_over_shoes"] = lift_over(parts["bottom"], parts["shoes"], gap=0.005, reach=0.03)
    if "top" in parts and "bottom" in parts:
        if tucked.get("top"):
            report["top_tucked_in"] = tuck_into(parts["top"], parts["bottom"], bones)
            # ...but only a few centimetres in: further down, its tails showed through the pockets'
            # and fly's openings and poked through the seat
            report["top_tails_cut_at"] = cut_tails(parts["top"], parts["bottom"], bones)
        else:
            report["bottom_under_top"] = ma.tuck_body(parts["bottom"], parts["top"], gap=0.003)
    for slot, (path, metres, trim) in prints.items():  # the photo's print, last: on the cloth as it ends up
        if slot in parts:
            bands = trim_bands(parts[slot]) if trim else {}
            report[slot + "_printed"] = print_piece(parts[slot], path, metres, {
                f: trim[k] for k, fs in bands.items() if trim.get(k) for f in fs})
            if bands:
                report[slot + "_trims"] = {k: len(fs) for k, fs in bands.items() if trim.get(k)}
    for slot, st in stripes.items():
        if slot in parts:
            report[slot + "_striped"] = stripe_piece(parts[slot], bones, st)
    for obj in parts.values():  # (a working mark, not to be exported)
        if obj.type == "MESH" and obj.data.attributes.get(COPIED) is not None:
            obj.data.attributes.remove(obj.data.attributes[COPIED])
    return report


OPEN_BELOW = 0.6  # shoes that cover less of the top of the foot than this are open (slides, sandals)


def foot_covered(body, shoes, dom):
    """How much of the top of the feet a pair of shoes covers: from each bit of skin there facing
    up, is there shoe straight above it (a trainer: nearly all; slides and sandals: their straps)."""
    tree = BVHTree.FromPolygons([v.co.copy() for v in shoes.data.vertices],
                                [tuple(q.vertices) for q in shoes.data.polygons])
    up = Vector((0, 0, 1))
    seen = hit = 0
    for i, v in enumerate(body.data.vertices):
        b = dom[i] or ""
        if not (b.endswith("Foot") or "Toe" in b) or v.normal.z < 0.4:
            continue
        seen += 1
        if tree.ray_cast(v.co + up * 1e-4, up, 0.08)[0] is not None:
            hit += 1
    return round(hit / seen, 3) if seen else 1.0


def keep_layers(obj, before, gap=0.002, reach=0.015):
    """A garment of layers (a tee over a long-sleeve, in one mesh) kept in their order after a step
    that moved its vertices one by one (lift_garment): a vertex that had another layer's cloth just
    outside it (along its normal, within `reach`) is put back `gap` inside that cloth wherever it
    has come up to it or through it. Returns how many were put back."""
    me = obj.data
    comp = {}
    for n, c in enumerate(islands(obj)):
        for i in c:
            comp[i] = n
    fcomp = [comp.get(q.vertices[0], -1) for q in me.polygons]
    faces = [tuple(q.vertices) for q in me.polygons]
    tree0 = BVHTree.FromPolygons(before, faces)
    normals = [v.normal.copy() for v in me.vertices]

    def outside(tree, co, n, own):  # (the first other layer's face out along n, and how far)
        o, left = co + n * 1e-4, reach
        while left > 0:
            hit = tree.ray_cast(o, n, left)
            if hit[0] is None:
                return None, None
            if fcomp[hit[2]] != own:
                return hit[2], (hit[0] - co).length
            left -= (hit[0] - o).length + 1e-4
            o = hit[0] + n * 1e-4
        return None, None
    under = {}
    for i, c0 in enumerate(before):
        n = normals[i]
        if n.length < 0.5:
            continue
        f, _ = outside(tree0, c0, n, comp.get(i, -1))
        if f is not None:
            under[i] = f
    if not under:
        return 0
    moved = 0
    for i, f in under.items():
        v = me.vertices[i]
        n = normals[i]
        q = me.polygons[f]
        pts = [me.vertices[k].co for k in q.vertices]
        centre = sum(pts, Vector()) / len(pts)
        fn = (pts[1] - pts[0]).cross(pts[2] - pts[0])
        if fn.length < 1e-12:
            continue
        fn.normalize()
        if fn.dot(n) < 0:
            fn = -fn
        out = (v.co - centre).dot(fn)  # (how far v is out past that cloth's plane)
        if out > -gap:
            v.co -= fn * (out + gap)
            moved += 1
    me.update()
    return moved


def faces_with_their_normals(obj):
    """Each face wound the way its own normals point, and each of its corners' normals on its own
    side. Where they point against it (a fold, as at the foot of Avaturn's own rolled cuff, turned-
    back cloth, a belt's tip: a corner shared across the fold takes its normal from the far side),
    the app shades it black from either side: a face whose normals mostly do is turned, a corner
    that does takes its face's normal (a crease, as a fold has). Returns (faces turned, corners
    set)."""
    m = obj.data
    if not m.polygons:
        return 0
    corner = [Vector(c.vector) for c in m.corner_normals]
    owner = [0] * len(m.loops)
    for q in m.polygons:
        for li in q.loop_indices:
            owner[li] = q.index
    old = {(owner[li], m.loops[li].vertex_index): corner[li] for li in range(len(m.loops))}
    bad = [q.index for q in m.polygons
           if sum((corner[li] for li in q.loop_indices), Vector()).dot(q.normal) < 0]
    bm = bmesh.new()
    bm.from_mesh(m)
    bm.faces.ensure_lookup_table()
    for i in bad:
        bm.faces[i].normal_flip()
    bm.to_mesh(m)
    bm.free()
    owner = [0] * len(m.loops)
    for q in m.polygons:
        for li in q.loop_indices:
            owner[li] = q.index
    new, fixed = [], 0
    for li in range(len(m.loops)):
        n = old[(owner[li], m.loops[li].vertex_index)]
        fn = m.polygons[owner[li]].normal
        if n.dot(fn) < 0.1:
            n = Vector(fn) if n.dot(fn) < -0.1 else (n + fn).normalized()
            fixed += 1
        new.append(n.normalized())
    m.normals_split_custom_set(new)
    m.update()
    return len(bad), fixed


def build(p, ma):
    """p: make_avatar's job ("avaturn_glb", gender, height_cm, girths_cm or fit, garments, thumb).
    ma: the make_avatar module (its helpers)."""
    global MA
    MA = ma
    angle = p.get("arm_angle_deg", 80)
    worn = p.get("garments") or []
    fit = {}
    bare = None

    mh = None
    if worn or not p.get("fit"):
        # The hidden MakeHuman body (and its fit, saved for try-ons): height and girths as asked.
        # Without girths of the user's own (an "average body"), it is a fit, athletic build like
        # Avaturn's own bodies, not MakeHuman's softer average: a chest, a flat stomach.
        if not (p.get("girths_cm") or (p.get("fit") or {}).get("targets")):
            p = dict(p, muscle_macro=p.get("muscle_macro", ATHLETIC[0]), weight_macro=p.get("weight_macro", ATHLETIC[1]))
            if p.get("fit"):
                p["fit"] = dict(p["fit"], weight_macro=p["weight_macro"])
        basemesh, scale, fit = ma.fit_body(p)
    if worn:
        rig = ma.HumanService.add_builtin_rig(basemesh, "mixamo")
        clothes, paths = {}, {}
        for g in worn:
            clothes[g["slot"]], paths[g["slot"]] = ma.add_garment(basemesh, g["asset"])
        stand(rig, PREFIX, angle)
        src = joints(rig, PREFIX)
        ma.TargetService.bake_targets(basemesh)
        # An uncut copy to measure: the body itself loses the skin its clothes hide.
        ruler = basemesh.copy()
        ruler.data = basemesh.data.copy()
        ruler.name = "ruler"
        bpy.context.scene.collection.objects.link(ruler)
        for m in [m for m in ruler.modifiers if m.type == "MASK"]:
            ruler.modifiers.remove(m)
        # MakeHuman's own "skin under this garment" masks cut the skin in a jagged line just inside
        # the collar and cuffs, and the jagged edge pokes out: keep the skin whole here and remove
        # what the clothes hide later, clear of their openings (hide_under).
        for m in [m for m in basemesh.modifiers if m.type == "MASK"]:
            basemesh.modifiers.remove(m)
        ma.ExportService.bake_modifiers_remove_helpers(basemesh, bake_masks=False, remove_helpers=True, also_proxy=False)
        objs = [basemesh, ruler, *clothes.values()]
        freeze(objs)
        bpy.data.objects.remove(rig, do_unlink=True)
        for o in objs:  # MakeHuman works in decimetres
            o.scale = (scale, scale, scale)
        apply_transforms(objs)
        src = {k: (h * scale, t * scale, par) for k, (h, t, par) in src.items()}
        mh = (basemesh, clothes, paths, src, ruler)
    else:
        ma.clear_scene()

    parts, bones = load_avaturn(p["avaturn_glb"], angle)
    fit["avaturn"] = {"pieces": sorted(parts), "height_m": round(max(
        (v.co.z for o in parts.values() for v in o.data.vertices), default=0.0), 3)}
    neck = colour_hex(parts["head"], [v.index for v in parts["head"].data.vertices
                                      if bones["Neck"][0].z - 0.02 < v.co.z < bones["Head"][0].z - 0.02])
    skin = colour_hex(parts["hands"]) if "hands" in parts else neck
    fit["head"] = {"skin_hex": skin, "neck_hex": neck}
    fit["outfit_colours"] = {k: colour_hex(parts[k]) for k in ("top", "bottom", "shoes") if k in parts}
    if p.get("avaturn_pieces") and not mh:  # a try-on of a piece of the user's other Avaturn outfits
        fit["avaturn_pieces"] = wear_pieces(parts, bones, p["avaturn_pieces"], p.get("avaturn_body_glb"), angle, ma,
                                            tuck=p.get("tucked"), belt_glb=p.get("avaturn_belt_glb"))
    elif "shoes" in parts and "bottom" in parts:
        # (Avaturn's own outfit as it is: a shoe's tongue poked out through the front of a jeans hem;
        # the hem now rests on the shoe)
        fit["bottom_over_shoes"] = lift_over(parts["bottom"], parts["shoes"], gap=0.005, reach=0.03)

    if mh:
        basemesh, clothes, paths, src, ruler = mh
        aff = bone_affines(src, bones, UPRIGHT)
        rest = {o: np.array([tuple(v.co) for v in o.data.vertices]) for o in [basemesh, *clothes.values()]}
        dominant = warp(basemesh, aff, PREFIX)
        for o in clothes.values():
            warp(o, aff, PREFIX)
        fit["neck_join_smoothed"] = smooth_join([basemesh, *clothes.values()], rest, basemesh, src["Neck"][0])
        # The user's own build: the hidden body (and what it wears) takes the shape of the body inside
        # the Avaturn clothes.
        # The user's own body, if they gave it (an Avaturn export with no clothes): the skin shown is
        # theirs, and the new clothes are carried onto it (onto_skin).
        bare = load_bare(p["avaturn_body_glb"], angle) if p.get("avaturn_body_glb") else None
        prof = shape_profiles(ruler, warp(ruler, aff, PREFIX), parts, bones, bare=bare)
        bpy.data.objects.remove(ruler, do_unlink=True)
        fit["shape"] = {b: [[round(float(x), 3) for x in r[:2]] for r in rows] for b, (_, _, rows) in prof.items()}
        for o in [basemesh, *clothes.values()]:
            reshape(o, prof, PREFIX)
        if bare is not None:
            # (does the top have a collar? Its opening round the neck reaches above the neck's base)
            nz = bones["Neck"][0]
            over = [o for s_, o in clothes.items() if s_ in ("top", "dress")]
            ring = [o.data.vertices[i].co for o in over for i in rim_verts(o)
                    if math.hypot(o.data.vertices[i].co.x - nz.x, o.data.vertices[i].co.y - nz.y) < 0.12]
            collar = bool(ring) and max(c.z for c in ring) > nz.z
            # (the catalogue knows better, when it says: a crew neck's rim rises as high above the
            # neck's base as a shirt's collar pressed flat)
            stated = [g["collar"] for g in worn if g["slot"] in ("top", "dress") and "collar" in g]
            if stated:
                collar = bool(stated[0])
            fit["collar"] = collar
            fit["collar_rise"] = round(max(c.z for c in ring) - nz.z, 4) if ring else None
            fit["onto_skin"] = onto_skin(basemesh, list(clothes.values()), bare)
            bpy.data.objects.remove(basemesh, do_unlink=True)
            basemesh = bare
            for k in ("head", "hands", "feet"):  # the same points are the user's body's own
                if k in parts:
                    bpy.data.objects.remove(parts.pop(k), do_unlink=True)
            if over:  # what stood up off the shoulders (made for MakeHuman's higher ones) settles on them
                # (right up to the neck if nothing stands up round it: a collar keeps clear of it)
                fit["shoulders_lowered"] = lower_shoulders(basemesh, over, basemesh, bones, ease=-0.008, gap=0.0,
                                                           most=0.04, neck_r=0.085 if collar else 0.06)
        elif "top" in parts:
            over = [o for s_, o in clothes.items() if s_ in ("top", "dress")]
            # twice: the second pass takes up what smoothing the first one's drops left
            fit["shoulders_lowered"] = [lower_shoulders(basemesh, over, parts["top"], bones) for _ in range(2)]
            fit["chest_from_top"] = chest_from_top(basemesh, over, parts["top"], bones)
        if "top" in clothes:  # close on the body, as Avaturn's clothes sit
            # (on the user's own body, a little more room: close, not skin-tight, like Avaturn's own clothes)
            # (a collar stands: only a collarless top comes in right up to the neck)
            fit["top_hugged"] = hug(clothes["top"], basemesh, bones, collar=bare is None or collar,
                                    **({} if bare is None else {"ease": 0.016, "sleeve_ease": 0.022}))
        neck_skin = [v.co.copy() for v in basemesh.data.vertices]  # (whole, before what's covered goes)
        covered = set().union(*(SLOT_COVERS.get(s, set()) for s in clothes))
        report = {}
        for k in ("top", "bottom", "shoes"):
            if k in covered and k in parts:
                bpy.data.objects.remove(parts.pop(k), do_unlink=True)
        if "bottom" in covered or "shoes" in covered:
            # The body's legs or feet show: Avaturn's ankles would double them.
            if "feet" in parts:
                bpy.data.objects.remove(parts.pop("feet"), do_unlink=True)
        if "hands" in parts:
            report["wrists"] = join_wrists(parts["hands"], basemesh, dominant, bones)
        neck = None
        if bare is not None:
            pass  # one skin, head to toe: no joins
        elif "top" in covered:
            neck = join_neck(parts["head"], basemesh, bones["Head"][0])
            report["neck"] = {k: v for k, v in neck.items() if k not in ("plane", "centre")}
            # a clean copy of the body's neck and shoulders, before the clothes tuck it in, for
            # Avaturn's neck to be carried down over (extend_neck)
            guide = basemesh.copy()
            guide.data = basemesh.data.copy()
            guide.name = "neck_guide"
        else:  # the Avaturn top stays, collar and all: the body just ends below Avaturn's neck
            plane, normal = neck_plane(parts["head"], bones["Head"][0])
            slice_off(basemesh, plane - normal * 0.01, normal, keep_above=False)
        for k in ("top", "bottom", "shoes"):
            if k in parts:
                # facing: a thigh beside a hanging sleeve's cuff is near it, not under it
                report["under_" + k] = hide_under(basemesh, parts[k], facing=True)
        basemesh.name = "body"
        for s, o in clothes.items():
            o.name = s

        if "top" in clothes and "bottom" in parts:
            report["top_lengthened"] = reach_waistband(clothes["top"], parts["bottom"], bones["Spine1"][0].z)
        for s_ in ("top", "dress"):
            if s_ in clothes:
                report[s_ + "_cuffs_shortened"] = fit_cuffs(clothes[s_], bones)
        if "top" in clothes:
            report["top_hung"] = hang_cloth(clothes["top"], bones)
            if neck:
                report["back_neck_raised"] = raise_back_neck(clothes["top"], basemesh, neck["centre"])
        if "shoes" in clothes:  # a foot is all inside its shoe: none of it may show through
            dom_now = dominant_bones(basemesh, "" if bare is not None else PREFIX)
            report["feet_removed"] = delete_verts(basemesh, [i for i, b in enumerate(dom_now) if b and (
                b.endswith("Foot") or "ToeBase" in b or "Toe_End" in b)])
        for s_, o in clothes.items():  # skin the new clothes hide, all but a band at their openings
            # (a narrower band at a bottom's leg openings: at the groin they run close together, and
            # skin kept between them shows through the seams of the cloth)
            report["skin_hidden_by_" + s_] = hide_under(basemesh, o, out_tol=0.005, rim_keep=0.015 if s_ == "bottom" else 0.04,
                                                        tuck=False, facing=True)
        # Layers, inside to outside, Avaturn's kept pieces among them: shoes, bottom, top.
        layer = {s: o for s, o in clothes.items()}
        for k in ("top", "bottom", "shoes"):
            if k in parts:
                layer[k] = parts[k]
        order = [s for s in ("shoes", "bottom", "dress", "top") if s in layer]
        for i, outer in enumerate(order):
            if outer in clothes:
                report["skin_under_" + outer] = holding_kept(basemesh, ma.tuck_body, basemesh, layer[outer])
            for inner in order[:i]:
                report[inner + "_under_" + outer] = ma.tuck_body(layer[inner], layer[outer], gap=0.003)
        for s_ in ("shoes", "bottom", "dress", "top"):
            if s_ in clothes:
                report["skin_through_" + s_] = holding_kept(basemesh, tuck_by_openings, basemesh, clothes[s_])
        for s_, o in clothes.items():
            report["skin_poking_" + s_] = drop_pokes(basemesh, o)
        for s_ in ("top", "dress"):
            if s_ in clothes:
                report["skin_enclosed_" + s_] = drop_enclosed(basemesh, clothes[s_])
                report["skin_covered_" + s_] = drop_covered(basemesh, clothes[s_])
        if neck:  # tucked inside a collar, the neck sinks under Avaturn's and shows a step: re-fit it
            plane, normal, _ = neck["plane"]
            report["neck_refit"] = match_ring(parts["head"], basemesh, plane, normal, neck["centre"], ease=0.04)
        for s in clothes:
            report[s + "_lifted"] = ma.lift_garment(clothes[s], basemesh)
        for s in ("top", "dress"):
            if s in clothes:
                report[s + "_sleeve_ends_eased"] = ma.ease_sleeve_ends(clothes[s], basemesh)
        # Avaturn's pieces are low-poly: a flat face can bulge past a smooth new garment worn over it.
        for outer in ("top", "dress"):
            for inner in ("bottom", "shoes"):
                if outer in clothes and inner in parts:
                    report[outer + "_over_" + inner] = lift_over(clothes[outer], parts[inner])
                    # ...and what of the Avaturn piece is well inside the new one isn't needed at all
                    report[inner + "_hidden_by_" + outer] = hide_under(parts[inner], clothes[outer], out_tol=0.0, rim_keep=0.045)
        if bare is not None:  # a collar sits on the user's neck, not in it
            dom_n = dominant_bones(basemesh)
            neck_only = [tuple(q.vertices) for q in basemesh.data.polygons
                         if all((dom_n[i] or "").startswith(("Neck", "Head")) for i in q.vertices)]
            if neck_only:
                tmp = bpy.data.meshes.new("neck_tmp")
                tmp.from_pydata([v.co.copy() for v in basemesh.data.vertices], [], neck_only)
                tmp_o = bpy.data.objects.new("neck_tmp", tmp)
                for outer in ("top", "dress"):
                    if outer in clothes:
                        report[outer + "_collar_out"] = lift_over(clothes[outer], tmp_o, gap=0.003, reach=0.04, level=True)
                bpy.data.objects.remove(tmp_o, do_unlink=True)
                bpy.data.meshes.remove(tmp)
        for outer in ("top", "dress"):
            if outer in clothes and "head" in parts:
                report[outer + "_collar_out"] = lift_over(clothes[outer], parts["head"], gap=0.003, reach=0.04, level=True)
                if "hands" in parts:  # Avaturn's hand starts up the forearm: what is inside the sleeve goes
                    report["wrists_in_" + outer] = hands_into_sleeves(parts["hands"], clothes[outer], bones, basemesh)
        if "bottom" in clothes and "top" in parts:
            report["bottom_under_avaturn_top"] = hide_under(clothes["bottom"], parts["top"], out_tol=0.0, rim_keep=0.03,
                                                                  faces_only=True)
        outer = clothes.get("top") or clothes.get("dress")
        if neck and outer is not None:  # the visible neck is Avaturn's own skin down under the collar
            plane, normal, _ = neck["plane"]
            ext = extend_neck(parts["head"], basemesh, outer, plane, normal, neck["centre"], guide=guide)
            bpy.data.meshes.remove(guide.data)
            report["neck_extended"] = len(ext.data.vertices) if ext else 0
            report["neck_faired"] = fair_neck(parts["head"], ext, plane, normal, neck["centre"])
            if ext:  # where the collar cuts into the neck, it sits on it instead
                report["collar_over_neck"] = lift_over(outer, ext, gap=0.003, reach=0.025, level=True)
        report["skin_folds"] = drop_folds(basemesh, list(clothes.values()))
        fit["layering"] = report
        log("joins and layers", report)

        if bare is not None:  # the user's own skin, as Avaturn made it
            if "top" in clothes and any(g.get("collar") for g in worn if g["slot"] == "top"):
                # (the catalogue says it has one: a crew neck's rim rose as high as a pressed collar)
                fit["collar_made"] = make_collar(clothes["top"], neck_skin, bones["Neck"][0], bones["Head"][0])
            for g in worn:
                ma.garment_material(clothes[g["slot"]], g["slot"], paths[g["slot"]], g.get("colour_hex"),
                                    g.get("flatten", False))
            fit["outfit"] = {"garments": [g["asset"] for g in worn], "avaturn_kept": [k for k in ("top", "bottom", "shoes") if k in parts],
                             "own_body": True}
    if mh and bare is None:
        fit["head"]["body_skin_hex"] = body = body_skin(skin or "#a06a55")
        seam = (neck or {}).get("seam_hex") or {}
        face = None
        if neck:  # the visible neck takes the face's tone, and so does Avaturn's own neck down to the cut
            plane, normal, _ = neck["plane"]
            face = face_tone(parts["head"], plane, normal, neck["centre"])
            if face:
                fit["head"]["face_tone_hex"] = face
                skin_objs = [parts["head"]] + [o for o in bpy.data.objects if o.name == "neck"]
                fit["head"]["neck_evened"] = even_neck(skin_objs, plane, normal, face, neck["centre"])
        # At the neck join no brightening: measured across the seam, it rendered lighter than Avaturn's skin.
        neck_hex = {k: body_skin(face or seam[k], gain=0.98, soften=1.0) if (face or seam.get(k)) else body
                    for k in ("front", "back")}
        base = "#%02x%02x%02x" % tuple(max(int(c[i:i + 2], 16) for c in (body, *neck_hex.values())) for i in (1, 3, 5))
        skin_img, _ = ma.skin_texture(p["gender"], base, saturation=1.0)
        ma.set_material(basemesh, "skin", skin_img, rough=0.55)
        tint_skin(basemesh, base, body, neck_hex, neck["plane"] if neck else None)
        fit["head"]["neck_skin_hex"] = neck_hex
        for g in worn:
            ma.garment_material(clothes[g["slot"]], g["slot"], paths[g["slot"]], g.get("colour_hex"),
                                g.get("flatten", False))
        fit["outfit"] = {"garments": [g["asset"] for g in worn], "avaturn_kept": [k for k in ("top", "bottom", "shoes") if k in parts]}

    for o in bpy.data.objects:
        if o.type == "MESH":
            for poly in o.data.polygons:
                poly.use_smooth = True
    if p.get("accessories"):  # the stylist's accessories, modelled and fitted (accessories_3d.py)
        import accessories_3d

        fit["accessories"] = accessories_3d.wear(p["accessories"], bones)
    # A little life: Avaturn's own idle (from the avatar's export, or a file given for it).
    moving = False
    clip_from = p.get("idle_glb") or p["avaturn_glb"]
    clip = idle_clip(clip_from) if p.get("idle", True) and os.path.exists(clip_from) else None
    if clip:
        fit["idle_frames"] = animate(p.get("avaturn_body_glb") or p["avaturn_glb"], clip, angle)
        moving = True
    for o in bpy.data.objects:
        if o.type == "MESH" and o.name.split(".")[0] in ("top", "bottom", "shoes"):
            fit.setdefault("faces_turned", {})[o.name] = faces_with_their_normals(o)
    # What it was asked to wear, recorded in the file (the scene's extras): the backend builds a look
    # again when the AI's picks differ (or it was built before they were worn)
    for o in bpy.data.objects:  # (only that: no other custom properties go out with it)
        for k in list(o.keys()):
            del o[k]
    bpy.context.scene["fitverse_accessories"] = ",".join(sorted(a["id"] for a in p.get("accessories") or []))
    bpy.ops.export_scene.gltf(
        # (at 85 the face lost a fifth of its detail, the eyes most: Avaturn's own texture is a
        # 1024 JPEG, with the face in a third of it)
        filepath=p["out"], export_format="GLB", export_image_format="WEBP", export_image_quality=95,
        export_yup=True, export_apply=True, export_animations=moving, export_skins=moving, export_morph=False,
        export_materials="EXPORT", export_extras=True,
    )
    fit["parts"] = sorted(o.name for o in bpy.data.objects if o.type == "MESH")
    if p.get("thumb"):
        ma.render_thumb(p["thumb"], size=tuple(p.get("thumb_size") or ma.THUMB_SIZE))
    return fit
