"""The front outline of each catalogue garment, for matching a photo's cut-out to the garment it is
most like (backend/app/tryon/recognise.py, choose). Run by Blender:

    blender -b --factory-startup -P ml/blender/garment_masks.py -- <data/garments> [id ...]

For every <data/garments>/<id>/model.glb (the mannequin wearing the garment) it writes
<id>/mask.png: the garment as seen from the front, white on transparent, cropped to it; the
mannequin hides what is behind it (arms over a tank's sides), as it does in a photo.
"""

import os
import sys

import bpy
import numpy as np
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
root, only = os.path.abspath(argv[0]), set(argv[1:])
W = H = 512


def scene_for():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    for eng in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT", "BLENDER_WORKBENCH"):
        try:
            sc.render.engine = eng
            break
        except TypeError:
            continue
    sc.render.resolution_x, sc.render.resolution_y = W, H
    sc.render.film_transparent = True
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA"
    return sc


def flat(name, holdout=False):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    if holdout:
        sh = nt.nodes.new("ShaderNodeHoldout")
        nt.links.new(sh.outputs[0], out.inputs[0])
    else:
        sh = nt.nodes.new("ShaderNodeEmission")
        sh.inputs[0].default_value = (1, 1, 1, 1)
        nt.links.new(sh.outputs[0], out.inputs[0])
    return m


for gid in sorted(os.listdir(root)):
    glb = os.path.join(root, gid, "model.glb")
    if (only and gid not in only) or not os.path.exists(glb):
        continue
    sc = scene_for()
    bpy.ops.import_scene.gltf(filepath=glb)
    meshes = [o for o in sc.objects if o.type == "MESH"]
    body = [o for o in meshes if any(s.material and s.material.name.startswith("mannequin") for s in o.material_slots)]
    garment = [o for o in meshes if o not in body]
    white, hold = flat("garment"), flat("hold", holdout=True)
    for o in meshes:
        m = hold if o in body else white
        for s in o.material_slots:
            s.material = m
        if not o.material_slots:
            o.data.materials.append(m)
    pts = [o.matrix_world @ Vector(c) for o in garment for c in o.bound_box]
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    cd = bpy.data.cameras.new("cam")
    cd.type = "ORTHO"
    cd.ortho_scale = max(hi.x - lo.x, hi.z - lo.z) * 1.1
    cam = bpy.data.objects.new("cam", cd)
    sc.collection.objects.link(cam)
    c = (lo + hi) / 2
    cam.location = (c.x, lo.y - 5, c.z)  # (MakeHuman faces -Y)
    cam.rotation_euler = (1.5708, 0, 0)
    sc.camera = cam
    tmp = os.path.join(root, gid, "mask_full.png")
    sc.render.filepath = tmp
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(tmp)
    a = (np.array(img.pixels[:]).reshape(H, W, 4)[::-1, :, 3] > 0.5)
    os.remove(tmp)
    ys, xs = np.nonzero(a)
    a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = a.shape
    out = bpy.data.images.new("mask", w, h, alpha=True)
    px = np.zeros((h, w, 4), dtype=np.float32)
    px[..., :3] = 1.0
    px[..., 3] = a[::-1]
    out.pixels = px.ravel()
    out.filepath_raw = os.path.join(root, gid, "mask.png")
    out.file_format = "PNG"
    out.save()
    print("[mask]", gid, w, h, flush=True)
