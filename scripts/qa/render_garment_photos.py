"""Renders "shop photos" of catalogue garments for test try-ons: each garment on its mannequin,
recoloured if asked, front-on, lit like a shop. Run by Blender:

    blender -b --factory-startup -P scripts/qa/render_garment_photos.py -- jobs.json

jobs.json: [{"glb": ".../data/garments/<id>/model.glb", "tint": "#25304d" or null, "out": ".../x.png"}].
Writes x.png (RGBA, transparent background) and x.box.json: the garment's box in the frame
(left, top, right, bottom as fractions), as a user would draw it round the garment.
"""

import json
import sys

import bpy
from mathutils import Vector

jobs = json.load(open(sys.argv[sys.argv.index("--") + 1], encoding="utf-8"))
W, H = 600, 800


def linear(h):
    c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c]


def setup_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    for eng in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
        try:
            sc.render.engine = eng
            break
        except TypeError:
            continue
    sc.render.resolution_x, sc.render.resolution_y = W, H
    sc.render.film_transparent = True
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA"
    sc.view_settings.view_transform = "Standard"
    world = bpy.data.worlds.new("w")
    sc.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.55, 0.55, 0.57, 1)
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.35
    for name, loc, energy, size in (("key", (-1.6, -2.4, 2.4), 110, 2.5), ("fill", (1.8, -2.0, 1.6), 50, 3.0),
                                    ("rim", (0.5, 2.2, 2.2), 60, 2.0)):
        ld = bpy.data.lights.new(name, "AREA")
        ld.energy, ld.size = energy, size
        o = bpy.data.objects.new(name, ld)
        o.location = loc
        sc.collection.objects.link(o)
        o.rotation_euler = (Vector((0, 0, 1.1)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    return sc


def tint(mat, hexc):
    """Multiply the garment's colour by `hexc` (a white tee comes out navy; a print keeps its pattern)."""
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    sock = bsdf.inputs["Base Color"]
    col = (*linear(hexc), 1.0)
    if not sock.links:
        base = sock.default_value
        lum = 0.3 * base[0] + 0.59 * base[1] + 0.11 * base[2]
        sock.default_value = col if lum > 0.5 else tuple(min(1, c * 1.6) for c in col)
        return
    src = sock.links[0].from_socket
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type, mix.blend_type = "RGBA", "MULTIPLY"
    mix.inputs[0].default_value = 1.0
    nt.links.new(src, mix.inputs[6])
    mix.inputs[7].default_value = col
    # (a light texture: multiplied straight; brightened a little so mid tones keep their colour)
    bright = nt.nodes.new("ShaderNodeBrightContrast")
    bright.inputs["Bright"].default_value = 0.08
    nt.links.new(mix.outputs[2], bright.inputs["Color"])
    nt.links.new(bright.outputs["Color"], sock)


for job in jobs:
    sc = setup_scene()
    bpy.ops.import_scene.gltf(filepath=job["glb"])
    meshes = [o for o in sc.objects if o.type == "MESH"]
    garment = [o for o in meshes if not any(s.material and s.material.name.startswith("mannequin") for s in o.material_slots)]
    body = [o for o in meshes if o not in garment]
    for o in body:  # a shop mannequin: matte off-white
        for s in o.material_slots:
            if s.material and s.material.use_nodes:
                b = next((n for n in s.material.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
                if b:
                    b.inputs["Base Color"].default_value = (0.62, 0.62, 0.6, 1)
                    b.inputs["Roughness"].default_value = 0.7
    if job.get("tint"):
        for o in garment:
            for s in o.material_slots:
                if s.material:
                    tint(s.material, job["tint"])
    # frame the garment (with some mannequin round it), front-on
    pts = [o.matrix_world @ Vector(c) for o in garment for c in o.bound_box]
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    centre = (lo + hi) / 2
    span = max((hi.z - lo.z) * 1.35, (hi.x - lo.x) * 1.35 * H / W)
    cam_d = bpy.data.cameras.new("cam")
    cam_d.type = "ORTHO"
    cam_d.ortho_scale = span * max(1, W / H) if W > H else span
    cam = bpy.data.objects.new("cam", cam_d)
    sc.collection.objects.link(cam)
    up = 1 if abs(hi.z - lo.z) > abs(hi.y - lo.y) else 0  # (Z-up after import)
    cam.location = (centre.x, centre.y - 5, centre.z)
    cam.rotation_euler = (1.5708, 0, 0)
    sc.camera = cam
    sc.render.filepath = job["out"]
    bpy.ops.render.render(write_still=True)
    # the garment's box: project its points
    from bpy_extras.object_utils import world_to_camera_view

    xs, ys = [], []
    for o in garment:
        m = o.matrix_world
        step = max(1, len(o.data.vertices) // 4000)
        for v in (o.data.vertices[i] for i in range(0, len(o.data.vertices), step)):
            p = world_to_camera_view(sc, cam, m @ v.co)
            xs.append(p.x)
            ys.append(1 - p.y)
    box = [max(0, min(xs) - 0.03), max(0, min(ys) - 0.03), min(1, max(xs) + 0.03), min(1, max(ys) + 0.03)]
    json.dump(box, open(job["out"].rsplit(".", 1)[0] + ".box.json", "w"))
    print("[photo]", job["out"], [round(b, 3) for b in box], flush=True)
