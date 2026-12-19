"""The user's other Avaturn outfits as garments to try on (app/garments/wardrobe.py)."""

import json
import struct

import pytest
from sqlmodel import Session, select

from app import tryon
from app.db import get_engine
from app.garments import wardrobe
from app.models import Avatar, TryOn, User
from tests.test_tryons import FakeModel, fakes, post  # noqa: F401  (fixture)

SHIRT_AND_JEANS, WHITE_TRAINERS = 4972, 1072  # outfit 10 in avaturn_outfits.json
HOODIE_AND_JEANS, BOOTS = 2610, 608


def outfit_glb(look: int | None, shoes: int | None, height=1.78) -> bytes:
    """A minimal Avaturn export: a body, and an outfit mesh and shoes with that many points."""
    meshes, accessors = [("avaturn_body", 9986)], []
    if look:
        meshes.append(("avaturn_look_0", look))
    if shoes:
        meshes.append(("avaturn_shoes_0", shoes))
    for _, n in meshes:
        accessors.append({"componentType": 5126, "count": n, "type": "VEC3",
                          "min": [-0.3, 0.0, -0.15], "max": [0.3, height, 0.15]})
    doc = {
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": list(range(len(meshes)))}],
        "nodes": [{"mesh": i} for i in range(len(meshes))],
        "meshes": [{"name": name, "primitives": [{"attributes": {"POSITION": i}}]} for i, (name, _) in enumerate(meshes)],
        "accessors": accessors, "skins": [{"joints": [0]}],
    }
    js = json.dumps(doc).encode()
    js += b" " * (-len(js) % 4)
    body = struct.pack("<II", len(js), 0x4E4F534A) + js
    return b"glTF" + struct.pack("<II", 2, 12 + len(body)) + body


def avaturn_avatar(email="u@example.com", bare=True) -> int:
    with Session(get_engine()) as s:
        user = s.exec(select(User).where(User.email == email)).one()
        p = {"makehuman": {"weight_macro": 0.5, "height_macro": 0.5, "targets": {}}, "skin_tone": "#a07050",
             "avaturn_glb": f"avatars/{user.id}/1/avaturn.glb"}
        if bare:
            p["avaturn_body_glb"] = f"avatars/{user.id}/1/avaturn_body.glb"
        av = Avatar(user_id=user.id, status="approved", pipeline="avaturn", height_cm=178, body_type="male",
                    is_active=True, shape_params=p)
        s.add(av)
        s.commit()
        return av.id


def add(client, avatar_id, *files):
    return client.post(f"/api/avatars/{avatar_id}/outfits",
                       files=[("files", (f"{i}.glb", data, "model/gltf-binary")) for i, data in enumerate(files)])


def test_every_described_piece_is_a_valid_garment():
    pieces = wardrobe.all_pieces()
    assert {p.category for p in pieces} == {"tops", "bottoms", "shoes"}
    assert all(p.avaturn and p.license == "Avaturn" for p in pieces)
    assert len({p.id for p in pieces}) == len(pieces)


def test_signature_reads_the_outfit_and_shoes():
    assert wardrobe.signature(outfit_glb(SHIRT_AND_JEANS, WHITE_TRAINERS)) == (SHIRT_AND_JEANS, WHITE_TRAINERS)
    assert wardrobe.signature(outfit_glb(None, None)) == (None, None)


def test_adding_outfits_offers_their_pieces(logged_in, tmp_path):
    av_id = avaturn_avatar()
    r = add(logged_in, av_id, outfit_glb(SHIRT_AND_JEANS, WHITE_TRAINERS), outfit_glb(1234, BOOTS))
    assert r.status_code == 200, r.text
    first, second = r.json()["added"]
    assert first["known"] and first["pieces"] == ["White button-up shirt", "Blue jeans with belt", "White trainers"]
    assert not second["known"] and second["pieces"] == ["Brown boots"]  # an unknown outfit's shoes still count
    with Session(get_engine()) as s:
        av = s.get(Avatar, av_id)
        assert (tmp_path / "avatars" / "1" / str(av_id) / "outfits" / f"{SHIRT_AND_JEANS}-{WHITE_TRAINERS}.glb").exists()
        assert {p.id for p in wardrobe.pieces(av)} == {f"avaturn-{SHIRT_AND_JEANS}-top", f"avaturn-{SHIRT_AND_JEANS}-bottom",
                                                       f"avaturn-shoes-{WHITE_TRAINERS}", f"avaturn-shoes-{BOOTS}"}
    # the same file again replaces itself
    assert len(add(logged_in, av_id, outfit_glb(SHIRT_AND_JEANS, WHITE_TRAINERS)).json()["outfits"]) == 2


@pytest.mark.parametrize("data, message", [
    (outfit_glb(None, None), "no clothes on"),
    (outfit_glb(SHIRT_AND_JEANS, WHITE_TRAINERS, height=1.60), "isn't the same avatar"),
    (b"not a glb", "isn't a GLB"),
])
def test_files_that_arent_this_avatar_dressed_are_refused(logged_in, data, message):
    r = add(logged_in, avaturn_avatar(), data)
    assert r.status_code == 422 and message in r.json()["detail"]


def test_outfits_need_the_bare_body(logged_in):
    r = add(logged_in, avaturn_avatar(bare=False), outfit_glb(SHIRT_AND_JEANS, WHITE_TRAINERS))
    assert r.status_code == 422 and "without clothes" in r.json()["detail"]


def test_a_photo_of_a_kind_the_wardrobe_has_wears_that_piece(logged_in, fakes, tmp_path):  # noqa: F811
    av_id = avaturn_avatar()
    add(logged_in, av_id, outfit_glb(SHIRT_AND_JEANS, WHITE_TRAINERS), outfit_glb(HOODIE_AND_JEANS, BOOTS))
    fakes["model"] = FakeModel("dress shirt", ("a top with long sleeves",))
    t = logged_in.get(f"/api/tryons/{post(logged_in).json()['id']}").json()
    assert t["status"] == "ready", t
    assert t["kind"] == "shirt" and t["garment_name"] == "Button-up shirt"  # dyed: not "White button-up shirt"
    job = fakes["builds"][0]
    assert job["garments"] is None
    (piece,) = job["avaturn_pieces"]
    assert piece["slot"] == "top" and piece["colour_hex"] == t["colour_hex"] and "drape" not in piece
    assert piece["glb"].endswith(f"{SHIRT_AND_JEANS}-{WHITE_TRAINERS}.glb")
    # its looks are made of the wardrobe's other pieces, each taken from its own outfit
    with Session(get_engine()) as s:
        looks = tryon.looks_for(s.get(TryOn, t["id"]), s.get(Avatar, av_id))
    assert looks and all(p.item.avaturn for lk in looks for p in lk.pieces)
    built = [b for b in fakes["builds"][1:] if b.get("avaturn_pieces")]
    assert built and all(b["garments"] is None for b in built)
    assert {g["slot"] for g in built[0]["avaturn_pieces"]} == {"top", "bottom", "shoes"}


def test_without_a_wardrobe_piece_of_the_kind_the_library_garment_is_worn(logged_in, fakes):  # noqa: F811
    av_id = avaturn_avatar()
    add(logged_in, av_id, outfit_glb(HOODIE_AND_JEANS, BOOTS))
    t = logged_in.get(f"/api/tryons/{post(logged_in).json()['id']}").json()  # a polo: none in the wardrobe
    assert t["status"] == "ready" and t["garment_name"] == "Henley polo"
    assert fakes["builds"][0].get("avaturn_pieces") is None and fakes["builds"][0]["garments"]


def test_a_shirt_is_worn_untucked_and_can_be_tucked_in(logged_in, fakes):  # noqa: F811
    av_id = avaturn_avatar()
    add(logged_in, av_id, outfit_glb(SHIRT_AND_JEANS, WHITE_TRAINERS))
    fakes["model"] = FakeModel("dress shirt", ("a top with long sleeves",))
    t = logged_in.get(f"/api/tryons/{post(logged_in).json()['id']}").json()
    assert t["status"] == "ready" and t["can_tuck"] and not t["tucked"]
    first = fakes["builds"][0]
    assert first["tucked"] is False and first["avaturn_pieces"][0]["hang"] == 0.12  # hangs over the jeans
    assert not first.get("avaturn_belt_glb")  # a belt only shows tucked in
    n = len(fakes["builds"])
    r = logged_in.post(f"/api/tryons/{t['id']}/tuck", json={"tucked": True})
    assert r.status_code == 202
    t2 = logged_in.get(f"/api/tryons/{t['id']}").json()
    assert t2["status"] == "ready" and t2["tucked"] and t2["model_url"] != t["model_url"]
    job = fakes["builds"][n]
    assert job["tucked"] is True and "hang" not in job["avaturn_pieces"][0]
    # tucked, trousers without a belt wear the one of the user's outfit that has it
    assert str(job["avaturn_belt_glb"]).endswith(f"{SHIRT_AND_JEANS}-{WHITE_TRAINERS}.glb")
    # back to untucked: built before, so no new build
    n = len(fakes["builds"])
    logged_in.post(f"/api/tryons/{t['id']}/tuck", json={"tucked": False})
    t3 = logged_in.get(f"/api/tryons/{t['id']}").json()
    assert not t3["tucked"] and t3["status"] == "ready"
    assert fakes["builds"][n:] == []


def test_shoes_are_not_tucked(logged_in, fakes):  # noqa: F811
    approved_avatar_id = avaturn_avatar()
    add(logged_in, approved_avatar_id, outfit_glb(SHIRT_AND_JEANS, WHITE_TRAINERS))
    fakes["model"] = FakeModel("sneakers")
    t = logged_in.get(f"/api/tryons/{post(logged_in).json()['id']}").json()
    assert t["status"] == "ready" and not t["can_tuck"] and not t["can_roll"]
    assert logged_in.post(f"/api/tryons/{t['id']}/tuck", json={"tucked": True}).status_code == 422
    assert logged_in.post(f"/api/tryons/{t['id']}/sleeves", json={"rolled": True}).status_code == 422


def test_a_shirt_has_full_sleeves_and_can_roll_them_up(logged_in, fakes):  # noqa: F811
    av_id = avaturn_avatar()
    add(logged_in, av_id, outfit_glb(SHIRT_AND_JEANS, WHITE_TRAINERS))
    fakes["model"] = FakeModel("dress shirt", ("a top with long sleeves",))
    t = logged_in.get(f"/api/tryons/{post(logged_in).json()['id']}").json()
    assert t["status"] == "ready" and t["can_roll"] and not t["rolled"]
    assert fakes["builds"][0]["avaturn_pieces"][0]["sleeves"] == "full"  # down to the wrist
    n = len(fakes["builds"])
    assert logged_in.post(f"/api/tryons/{t['id']}/sleeves", json={"rolled": True}).status_code == 202
    t2 = logged_in.get(f"/api/tryons/{t['id']}").json()
    assert t2["status"] == "ready" and t2["rolled"] and not t2["tucked"] and t2["model_url"] != t["model_url"]
    assert fakes["builds"][n]["avaturn_pieces"][0]["sleeves"] == "rolled"
    # rolled and tucked: a model of its own
    n = len(fakes["builds"])
    logged_in.post(f"/api/tryons/{t['id']}/tuck", json={"tucked": True})
    job = fakes["builds"][n]
    assert job["tucked"] is True and job["avaturn_pieces"][0]["sleeves"] == "rolled"
    # back down: built before, so no new build
    n = len(fakes["builds"])
    logged_in.post(f"/api/tryons/{t['id']}/tuck", json={"tucked": False})
    logged_in.post(f"/api/tryons/{t['id']}/sleeves", json={"rolled": False})
    t3 = logged_in.get(f"/api/tryons/{t['id']}").json()
    assert t3["status"] == "ready" and not t3["rolled"] and not t3["tucked"]
    assert fakes["builds"][n:] == []
