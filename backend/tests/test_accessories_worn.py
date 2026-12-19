"""The AI's accessories worn on the avatar: modelled in Blender (faked here), on every look of an
Avaturn avatar, each model recording what it wears so a look built without them is built again."""

import pytest
from sqlmodel import Session

from app import tryon
from app.db import get_engine
from app.garments import accessories as catalogue
from app.models import TryOn

from tests.test_avaturn import glb, upload
from tests.test_tryons import recorded_glb as built_glb


@pytest.fixture()
def blender(monkeypatch):
    """Fake Blender: records each build and writes a model that says what it wears."""
    from app.avatar import makehuman

    builds = []

    def build(out, **kw):
        builds.append(kw)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(built_glb(a["id"] for a in kw.get("accessories") or []))
        if kw.get("thumb"):
            kw["thumb"].write_bytes(b"PNG")
        return {"ok": True, "weight_macro": 0.5, "height_macro": 0.6, "targets": {},
                "girths_cm": {"chest": 98.0, "waist": 84.0, "hip": 97.0}, "head": {"skin_hex": "#8e5b41"},
                "outfit_colours": {"top": "#8b8b8c", "bottom": "#2f5473"}}

    monkeypatch.setattr(makehuman, "available", lambda: True)
    monkeypatch.setattr(makehuman, "build", build)
    return builds


def test_the_modelled_accessories_have_a_model_each():
    modelled = [a for a in catalogue.catalogue() if a.asset == catalogue.MODELLED]
    assert {a.category for a in modelled} == {"watch", "bracelet", "ring"}  # (no chains or necklaces: they came out through the top)
    for a in modelled:
        assert a.model and a.model["kind"] in {"watch", "bracelet", "ring", "chain"}
        for k in ("strap", "case", "colour"):
            if k in a.model:
                assert a.model[k].startswith("#") and len(a.model[k]) == 7
    assert all(a.model is None for a in catalogue.catalogue() if a.asset != catalogue.MODELLED)


def test_a_model_records_what_it_wears(tmp_path):
    f = tmp_path / "look.glb"
    f.write_bytes(built_glb(["steel-watch", "silver-ring"]))
    assert tryon.accessories_in(f) == ["silver-ring", "steel-watch"]
    f.with_suffix(".png").write_bytes(b"PNG")
    assert tryon.built(tmp_path, "look.glb", [{"id": "steel-watch"}, {"id": "silver-ring"}])
    assert not tryon.built(tmp_path, "look.glb", [{"id": "steel-watch"}])  # other picks: built again
    f.write_bytes(b"glTF")  # built before accessories were worn
    assert tryon.accessories_in(f) == [] and tryon.built(tmp_path, "look.glb", [])
    assert tryon.accessories_in(tmp_path / "missing.glb") == []


def avaturn_try_on(client, blender, monkeypatch):
    from app.tryon import fashion, recognise
    from tests.test_tryons import FakeModel, garment_photo, jpeg  # noqa: PLC0415

    monkeypatch.setattr(fashion, "available", lambda: True)
    monkeypatch.setattr(fashion, "get_model", lambda: FakeModel("dress shirt", (recognise.SLEEVES["long"],)))
    a = upload(client, glb()).json()
    client.post(f"/api/avatars/{a['id']}/approve")
    r = client.post("/api/tryons", files={"photo": ("g.jpg", jpeg(garment_photo()), "image/jpeg")})
    return client.get(f"/api/tryons/{r.json()['id']}").json()


def test_each_look_wears_its_own_picks(logged_in, blender, monkeypatch):
    t = avaturn_try_on(logged_in, blender, monkeypatch)
    assert t["status"] == "ready", t["error"]
    modelled = [x["id"] for x in t["accessories"] if catalogue.by_id(x["id"]).asset == catalogue.MODELLED]
    assert modelled  # (the rules pick a watch, a bracelet, a ring...: the model is off in tests)
    worn = [b for b in blender if b.get("garments") or b.get("avaturn_pieces")]
    # With plain basics, the garment's picks:
    assert worn and sorted(x["id"] for x in worn[0]["accessories"]) == sorted(modelled)
    assert all(x["on_avatar"] == (x["id"] in modelled) for x in t["accessories"]
               if catalogue.by_id(x["id"]).asset != catalogue.BELT_ASSET)
    spec = worn[0]["accessories"][0]
    assert spec == dict(catalogue.by_id(spec["id"]).model, id=spec["id"])  # (the model, as the catalogue says)
    looks = logged_in.get(f"/api/tryons/{t['id']}/looks").json()  # every look built, wearing its own
    assert not looks["preparing"] and all(lk["ready"] for lk in looks["looks"])
    with Session(get_engine()) as s:
        by_look = s.get(TryOn, t["id"]).details["look_accessories"]["by_look"]
    sets = [frozenset(a["id"] for a in v["items"]) for v in by_look.values()]
    # Plain basics is picked for too, as a look of its own; no two the same.
    assert tryon.BASICS_KEY in by_look and by_look[tryon.BASICS_KEY]["n"] == 0
    assert len(sets) == len(looks["looks"]) + 1 and len(set(sets)) == len(sets)
    assert all({"watch", "bracelet", "ring"} <= {a["category"] for a in v["items"]} for v in by_look.values())
    built_sets = {frozenset(x["id"] for x in b["accessories"]) for b in blender[len(worn):] if b.get("accessories")}
    assert set(sets) <= built_sets | {frozenset(x["id"] for x in b["accessories"]) for b in worn}
    n = len(blender)
    assert logged_in.get(f"/api/tryons/{t['id']}/looks").json() and len(blender) == n  # (nothing built twice)
    on = logged_in.post(f"/api/tryons/{t['id']}/looks/2").json()  # the panel shows the look's own
    mine = next(v for v in by_look.values() if v["n"] == 2)
    shown = {x["id"] for x in on["accessories"] if x["on_avatar"] and x["category"] != "belt"}
    assert shown == {a["id"] for a in mine["items"]}


def test_looks_built_without_the_picks_are_built_again(logged_in, blender, monkeypatch):
    t = avaturn_try_on(logged_in, blender, monkeypatch)
    with Session(get_engine()) as s:
        row = s.get(TryOn, t["id"])
        folder = tryon.tryon_dir(row.user_id, row.id)
    for f in folder.glob("*.glb"):  # as built before the AI's accessories were worn
        f.write_bytes(b"glTF-built")
    before = logged_in.get(f"/api/tryons/{t['id']}").json()["model_url"]
    assert not any(x["on_avatar"] for x in logged_in.get(f"/api/tryons/{t['id']}").json()["accessories"]
                   if catalogue.by_id(x["id"]).asset == catalogue.MODELLED)
    n = len(blender)
    looks = logged_in.get(f"/api/tryons/{t['id']}/looks").json()  # notices, and builds them again
    assert len(blender) - n == 1 + len(looks["looks"])  # (basics and each look, as the top is worn now)
    after = logged_in.get(f"/api/tryons/{t['id']}").json()
    assert after["model_url"] != before  # (the model on screen was replaced: the page loads it again)
    assert all(x["on_avatar"] for x in after["accessories"] if catalogue.by_id(x["id"]).asset == catalogue.MODELLED)
    assert all(tryon.accessories_in(f) for f in folder.glob("*.glb"))


def test_try_ons_made_before_the_picks_get_them(logged_in, blender, monkeypatch):
    t = avaturn_try_on(logged_in, blender, monkeypatch)
    with Session(get_engine()) as s:  # as made before the AI's analysis and picks
        row = s.get(TryOn, t["id"])
        row.details = {k: v for k, v in row.details.items() if k not in ("attributes", "accessories",
                                                                         "look_accessories")}
        s.add(row)
        s.commit()
        assert tryon.needs_picks(row)
    assert logged_in.get(f"/api/tryons/{t['id']}").json()["accessories"] == []
    logged_in.get(f"/api/tryons/{t['id']}/looks")  # analysed again from the kept cut-out, then dressed
    after = logged_in.get(f"/api/tryons/{t['id']}").json()
    assert after["attributes"]["source"] == "fashion-siglip" and after["accessories"]
    assert any(x["on_avatar"] for x in after["accessories"])


def test_avatars_not_from_avaturn_wear_none(logged_in):
    from tests.test_tryons import approved_avatar  # noqa: PLC0415

    from app.models import Avatar  # noqa: PLC0415

    with Session(get_engine()) as s:
        av = s.get(Avatar, approved_avatar())
        t = TryOn(user_id=av.user_id, avatar_id=av.id, details={"accessories": {"items": [{"id": "steel-watch"}]}})
        assert tryon.worn_accessories(t, av) == []
