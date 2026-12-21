"""Avatars imported from Avaturn as GLB files."""

import json
import struct

import pytest

from app.avatar import avaturn


def glb(height=1.75, scale=1.0, skinned=True, meshes=1, dressed=False) -> bytes:
    """A minimal GLB: one mesh whose bounds are `height` tall (Y-up), under a node scaled by `scale`
    (dressed: and Avaturn's outfit mesh, "avaturn_look_0", there too)."""
    doc = {
        "asset": {"version": "2.0", "generator": "test"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"scale": [scale] * 3, "children": [1]}, {"mesh": 0}] if meshes else [{}],
        "meshes": [{"name": "avaturn_body", "primitives": [{"attributes": {"POSITION": 0}}]}] if meshes else [],
        "accessors": [{"componentType": 5126, "count": 3, "type": "VEC3",
                       "min": [-0.3, 0.0, -0.15], "max": [0.3, height, 0.15]}],
        "materials": [{"name": "skin"}],
    }
    if dressed:
        doc["meshes"].append({"name": "avaturn_look_0", "primitives": [{"attributes": {"POSITION": 0}}]})
        doc["nodes"][0]["children"].append(2)
        doc["nodes"].append({"mesh": 1})
    if skinned:
        doc["skins"] = [{"joints": [0, 1]}]
    js = json.dumps(doc).encode()
    js += b" " * (-len(js) % 4)
    body = struct.pack("<II", len(js), 0x4E4F534A) + js
    return b"glTF" + struct.pack("<II", 2, 12 + len(body)) + body


def test_inspect_reads_height_through_node_transforms():
    info = avaturn.inspect(glb())
    assert info["height_m"] == 1.75 and info["skinned"] and info["meshes"] == ["avaturn_body"]
    assert avaturn.inspect(glb(height=175, scale=0.01))["height_m"] == 1.75  # centimetres, scaled down


@pytest.mark.parametrize("data, message", [
    (b"not a glb file at all", "isn't a GLB"),
    (glb(height=0.3), "should be a person"),
    (glb(meshes=0), "no 3D model"),
])
def test_inspect_rejects_what_isnt_an_avatar(data, message):
    with pytest.raises(avaturn.AvaturnError, match=message):
        avaturn.inspect(data)


def upload(client, data, consent=True, body="male"):
    return client.post("/api/avatars/import", files={"model": ("me.glb", data, "model/gltf-binary")},
                       data={"consent": str(consent).lower(), "body_type": body})


@pytest.fixture()
def blender(monkeypatch):
    """Fake Blender: records each build and writes a model."""
    from app.avatar import makehuman

    builds = []

    def build(out, **kw):
        builds.append(kw)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"glTF-built")
        if kw.get("thumb"):
            kw["thumb"].write_bytes(b"PNG")
        return {"ok": True, "weight_macro": 0.5, "height_macro": 0.6, "targets": {},
                "girths_cm": {"chest": 98.0, "waist": 84.0, "hip": 97.0}, "head": {"skin_hex": "#8e5b41"},
                "outfit_colours": {"top": "#8b8b8c", "bottom": "#2f5473"}}

    monkeypatch.setattr(makehuman, "available", lambda: True)
    monkeypatch.setattr(makehuman, "build", build)
    return builds


def test_import_makes_the_avaturn_model_the_users_avatar(logged_in, blender):
    assert upload(logged_in, glb(), consent=False).status_code == 422
    assert upload(logged_in, b"nope").status_code == 422
    r = upload(logged_in, glb(1.82), body="female")
    assert r.status_code == 202 and r.json()["status"] == "processing"
    a = logged_in.get(f"/api/avatars/{r.json()['id']}").json()
    assert a["status"] == "approved" and a["source"] == "avaturn" and a["height_cm"] == 182.0
    assert a["body_type"] == "female" and a["is_active"] and a["skin_tone"] == "#8e5b41"
    kw = blender[-1]
    assert kw["avaturn_glb"].name == "avaturn.glb" and kw["avaturn_glb"].read_bytes() == glb(1.82)
    assert not kw.get("garments")  # the avatar as exported: dressed in its own clothes
    assert a["outfit_colours"] == {"top": "#8b8b8c", "bottom": "#2f5473"}
    assert kw["height_cm"] == 182.0 and kw["gender"] == "female" and kw["girths_cm"] == {}
    assert logged_in.get(a["model_url"]).content == b"glTF-built"  # the built avatar, not the raw file
    assert logged_in.get("/api/avatars/active").json()["id"] == a["id"]  # no approval step needed
    # A new upload takes over as the avatar; the earlier one is kept and can be switched back to.
    b = logged_in.get(f"/api/avatars/{upload(logged_in, glb(1.75)).json()['id']}").json()
    assert b["is_active"] and logged_in.get("/api/avatars/active").json()["id"] == b["id"]
    assert not logged_in.get(f"/api/avatars/{a['id']}").json()["is_active"]
    assert logged_in.delete(f"/api/avatars/{a['id']}").status_code == 204


def test_try_ons_swap_the_avaturn_clothes(logged_in, blender, monkeypatch):
    from app.tryon import fashion
    from tests.test_tryons import FakeModel, garment_photo, jpeg  # noqa: PLC0415

    monkeypatch.setattr(fashion, "available", lambda: True)
    monkeypatch.setattr(fashion, "get_model", lambda: FakeModel("polo shirt"))
    a = upload(logged_in, glb()).json()
    logged_in.post(f"/api/avatars/{a['id']}/approve")
    r = logged_in.post("/api/tryons", files={"photo": ("g.jpg", jpeg(garment_photo()), "image/jpeg")})
    assert r.status_code == 202
    t = logged_in.get(f"/api/tryons/{r.json()['id']}").json()
    assert t["status"] == "ready", t["error"]
    tryon_builds = [b for b in blender if b.get("garments")]
    assert tryon_builds and all(b["avaturn_glb"].name == "avaturn.glb" for b in tryon_builds)
    # Only the photographed garment: the rest of the outfit is the avatar's own Avaturn clothes.
    plain = [b for b in tryon_builds if len(b["garments"]) == 1]
    assert plain and plain[0]["garments"][0]["slot"] == "top"


def upload_pair(client, first, second):
    return client.post("/api/avatars/import", files={"model": ("a.glb", first, "model/gltf-binary"),
                                                     "body": ("b.glb", second, "model/gltf-binary")},
                       data={"consent": "true", "body_type": "male"})


def test_the_avatar_without_clothes_comes_along_in_either_order(logged_in, blender, monkeypatch):
    from app.tryon import fashion
    from tests.test_tryons import FakeModel, garment_photo, jpeg  # noqa: PLC0415

    dressed, bare = glb(dressed=True), glb()
    assert upload_pair(logged_in, dressed, dressed).status_code == 422  # two dressed avatars
    assert upload_pair(logged_in, dressed, glb(1.5)).status_code == 422  # not the same avatar
    r = upload_pair(logged_in, bare, dressed)  # the body first: still told apart
    assert r.status_code == 202
    kw = blender[-1]
    assert kw["avaturn_glb"].read_bytes() == dressed and kw["avaturn_body_glb"].read_bytes() == bare
    monkeypatch.setattr(fashion, "available", lambda: True)
    monkeypatch.setattr(fashion, "get_model", lambda: FakeModel("polo shirt"))
    logged_in.post(f"/api/avatars/{r.json()['id']}/approve")
    t = logged_in.post("/api/tryons", files={"photo": ("g.jpg", jpeg(garment_photo()), "image/jpeg")})
    assert logged_in.get(f"/api/tryons/{t.json()['id']}").json()["status"] == "ready"
    tryon_builds = [b for b in blender if b.get("garments")]
    assert tryon_builds and all(b["avaturn_body_glb"].read_bytes() == bare for b in tryon_builds)


def test_a_collar_over_the_whole_neck_asks_for_the_body_file(logged_in, blender, monkeypatch):
    from app.avatar import makehuman
    from app.tryon import fashion
    from tests.test_tryons import FakeModel, garment_photo, jpeg  # noqa: PLC0415

    monkeypatch.setattr(fashion, "available", lambda: True)
    monkeypatch.setattr(fashion, "get_model", lambda: FakeModel("polo shirt"))
    a = upload(logged_in, glb(dressed=True)).json()
    logged_in.post(f"/api/avatars/{a['id']}/approve")

    def turtleneck(out, **kw):
        raise makehuman.MakeHumanError("RuntimeError: could not find where the Avaturn neck ends")

    monkeypatch.setattr(makehuman, "build", turtleneck)
    r = logged_in.post("/api/tryons", files={"photo": ("g.jpg", jpeg(garment_photo()), "image/jpeg")})
    t = logged_in.get(f"/api/tryons/{r.json()['id']}").json()
    assert t["status"] == "failed" and "without clothes" in t["error"]


def test_blender_missing_fails_clearly(logged_in, blender, monkeypatch):
    from app.avatar import makehuman

    monkeypatch.setattr(makehuman, "available", lambda: False)
    a = upload(logged_in, glb()).json()
    a = logged_in.get(f"/api/avatars/{a['id']}").json()
    assert a["status"] == "failed" and "Blender" in a["error"]
