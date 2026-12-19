"""Fit catalogue garments to the MakeHuman base body and export each as a GLB plus a thumbnail.

Run by the backend (backend/app/garments/build.py), not imported by it:

    blender -b --python ml/blender/render_garments.py -- job.json

job.json:
    {"out_dir": "data/garments",
     "items": [{"id": "basic-tee", "asset": "toigo_basic_tucked_t-shirt", "body": "female"}, ...],
     "full_view": false}            # also render a whole-body check image (full.png)

For every item it writes <out_dir>/<id>/model.glb (the base body as a plain mannequin, wearing the
garment) and thumb.png (a close-up of the garment). The garment is fitted by MPFB exactly the way
the avatar's own clothes are, so the same asset will later fit each user's body.

Prints one "ITEM {...}" line per item and a final "RESULT {...}" line.
"""

import json
import math
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_avatar as mk  # noqa: E402  (helpers; its main() only runs when it is the entry script)

HEIGHT_M = {"male": 1.78, "female": 1.66}
MANNEQUIN = (0.42, 0.40, 0.38)  # warm light grey, like a shop dummy
THUMB = (480, 640)


def dress(item):
    """Base body for item['body'], arms lowered, wearing the one garment; rig removed, all baked."""
    gender = item.get("body", "female")
    basemesh = mk.new_human(gender, 0.5, 0.5)
    # Body extent before clothes: their masks later delete what they cover (feet inside shoes).
    dg = bpy.context.evaluated_depsgraph_get()
    ev = basemesh.evaluated_get(dg)
    bz = [(ev.matrix_world @ v.co).z for v in ev.to_mesh().vertices]
    top, bottom = max(bz), min(bz)
    ev.to_mesh_clear()
    rig = mk.HumanService.add_builtin_rig(basemesh, "default")
    garment, path = mk.add_garment(basemesh, item["asset"])
    mk.relax_arms(rig, 68)
    mk.TargetService.bake_targets(basemesh)
    mk.ExportService.bake_modifiers_remove_helpers(basemesh, bake_masks=True, remove_helpers=True, also_proxy=False)
    for o in [o for o in bpy.data.objects if o.type == "MESH"]:
        bpy.context.view_layer.objects.active = o
        if o.data.shape_keys:
            # Some garments keep MPFB's fitting as shape keys; freeze the mix, or the export and
            # the modifier bake below would see the unfitted base shape.
            bpy.ops.object.shape_key_remove(all=True, apply_mix=True)
        for m in list(o.modifiers):
            try:
                bpy.ops.object.modifier_apply(modifier=m.name)
            except RuntimeError as e:
                mk.log("could not apply", o.name, m.name, e)
                o.modifiers.remove(m)
        mw = o.matrix_world.copy()
        o.parent = None
        o.matrix_world = mw
    bpy.data.objects.remove(rig, do_unlink=True)
    mk.apply_cuts()
    basemesh.name, garment.name = "body", "garment"

    mk.set_material(basemesh, "mannequin", None, rough=0.7, colour=MANNEQUIN)
    info = mk.garment_material(garment, item["id"], path)

    # Real-world size, feet on the floor at the origin.
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    scale = HEIGHT_M[gender] / (top - bottom)
    floor = min(bottom, min(v.co.z for v in garment.data.vertices))  # shoe soles stand on the floor
    for o in bpy.data.objects:
        o.scale = (scale, scale, scale)
        o.location = (0.0, 0.0, -floor * scale)
    bpy.ops.object.transform_apply(location=True, rotation=False, scale=True)
    info["tucked_verts"] = mk.tuck_body(basemesh, garment)
    info["lifted_verts"] = mk.lift_garment(garment, basemesh)
    for o in bpy.data.objects:
        if o.type == "MESH":
            for poly in o.data.polygons:
                poly.use_smooth = True
    return basemesh, garment, info


def bbox(objs):
    pts = np.array([o.matrix_world @ v.co for o in objs for v in o.data.vertices])
    return pts.min(0), pts.max(0)


def setup_render():
    scene = bpy.context.scene
    for engine in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
        try:
            scene.render.engine = engine
            break
        except TypeError:
            continue
    scene.render.film_transparent = True
    scene.render.resolution_x, scene.render.resolution_y = THUMB
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.view_settings.view_transform = "Standard"
    if hasattr(scene, "eevee"):
        scene.eevee.taa_render_samples = 32
    world = bpy.data.worlds.new("studio")
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.85, 0.86, 0.88, 1.0)
    bg.inputs["Strength"].default_value = 0.35
    scene.world = world

    def light(name, kind, loc, energy, size):
        d = bpy.data.lights.new(name, kind)
        d.energy = energy
        if kind == "AREA":
            d.size = size
        o = bpy.data.objects.new(name, d)
        o.location = loc
        o.rotation_euler = (Vector((0, 0, 1.0)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        scene.collection.objects.link(o)

    light("key", "AREA", (-1.6, -2.6, 2.6), 160, 2.5)
    light("fill", "AREA", (2.2, -2.0, 1.4), 45, 3.0)
    light("rim", "AREA", (0.5, 2.5, 2.2), 60, 2.0)
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    cam.data.lens = 50
    scene.collection.objects.link(cam)
    scene.camera = cam
    return cam


def frame(cam, lo, hi, yaw_deg=18, margin=1.15, pitch=0.12, anchor="centre"):
    """Point the camera at a box from the front (MakeHuman faces -Y), slightly turned.

    A box wider than the picture's 3:4 shape leaves spare height; anchor "top" puts it below the box
    (legs under shorts, not the bare chest above). Shoes stay centred: their toes are close to the
    camera, and perspective would push them off a bottom-anchored frame."""
    c = (lo + hi) / 2
    size = hi - lo
    w, h = max(size[0], size[1]), size[2]
    vfov = 2 * math.atan(18 / cam.data.lens)  # portrait: sensor width maps to the image height
    hfov = 2 * math.atan(18 * THUMB[0] / THUMB[1] / cam.data.lens)
    dist = max(h / 2 / math.tan(vfov / 2), w / 2 / math.tan(hfov / 2)) * margin + max(size[0], size[1]) / 2
    spare = max(0.0, (dist - max(size[0], size[1]) / 2) * math.tan(vfov / 2) - h / 2 * margin)
    if anchor == "top":
        c[2] -= spare
    yaw = math.radians(yaw_deg)
    d = Vector((math.sin(yaw), -math.cos(yaw), pitch)).normalized()
    cam.location = Vector(c) + d * dist
    cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()


def render(path):
    bpy.context.scene.render.filepath = path
    bpy.ops.render.render(write_still=True)


def export(path):
    for o in bpy.data.objects:
        o.select_set(o.type == "MESH")
    bpy.ops.export_scene.gltf(
        filepath=path, use_selection=True, export_format="GLB", export_image_format="WEBP",
        export_image_quality=85, export_yup=True, export_apply=True, export_animations=False,
        export_skins=False, export_morph=False, export_materials="EXPORT", export_cameras=False,
        export_lights=False,
    )


def one(item, out_dir, full_view):
    t0 = time.time()
    body, garment, info = dress(item)
    nverts = len(garment.data.vertices)
    if nverts == 0:
        raise RuntimeError("garment has no geometry after fitting")
    folder = os.path.join(out_dir, item["id"])
    os.makedirs(folder, exist_ok=True)
    export(os.path.join(folder, "model.glb"))

    cam = setup_render()
    lo, hi = bbox([garment])
    blo, bhi = bbox([body])
    # A little body context around the garment; shoes get more, or they float.
    on_floor = lo[2] < 0.05  # shoes and boots
    low = on_floor and hi[2] - lo[2] < 0.3  # look down at low shoes
    pad = np.array([0.04, 0.04, 0.04 if on_floor else 0.06])
    frame(cam, np.maximum(lo - pad, blo), np.minimum(hi + pad, bhi), margin=1.08,
          pitch=0.6 if low else 0.12, anchor="centre" if on_floor else "top")
    render(os.path.join(folder, "thumb.png"))
    if full_view:
        frame(cam, np.minimum(blo, lo), np.maximum(bhi, hi), yaw_deg=0, margin=1.04)
        render(os.path.join(folder, "full.png"))
    return {
        "id": item["id"], "ok": True, "body": item.get("body", "female"), "garment_verts": nverts,
        "garment_height_cm": round(float(hi[2] - lo[2]) * 100, 1),
        "garment_z_cm": [round(float(lo[2]) * 100, 1), round(float(hi[2]) * 100, 1)],
        "glb_kb": round(os.path.getsize(os.path.join(folder, "model.glb")) / 1024),
        "seconds": round(time.time() - t0, 1), **info,
    }


def main():
    argv = sys.argv[sys.argv.index("--") + 1 :]
    with open(argv[0], encoding="utf-8-sig") as f:
        job = json.load(f)
    results = []
    for item in job["items"]:
        try:
            r = one(item, job["out_dir"], job.get("full_view", False))
        except Exception as e:  # one broken asset must not stop the rest
            import traceback

            traceback.print_exc()
            r = {"id": item["id"], "ok": False, "error": f"{type(e).__name__}: {e}"}
        results.append(r)
        print("ITEM " + json.dumps(r), flush=True)
    ok = sum(r["ok"] for r in results)
    print("RESULT " + json.dumps({"ok": ok == len(results), "built": ok, "failed": len(results) - ok,
                                  "seconds": round(time.time() - mk.T0, 1)}), flush=True)


if __name__ == "__main__":
    main()
