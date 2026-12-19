"""A woman's avatar, end to end through the app, as a man's is: the garment kinds offered, the try-on
built on her body, five stylist looks with the right pieces, and each look's own accessories."""

import pytest

from app.tryon import recognise, stylist

from tests.test_accessories_worn import blender  # noqa: F401  (fixture)
from tests.test_tryons import FakeModel, approved_avatar, fakes, post  # noqa: F401


@pytest.mark.parametrize("label, worn_slot, partners", [
    ("blouse", "top", {"bottom", "shoes"}),
    ("t-shirt", "top", {"bottom", "shoes"}),
    ("skirt", "bottom", {"top", "shoes"}),
    ("dress", "dress", {"shoes"}),
])
def test_a_womans_try_on_and_her_looks(logged_in, fakes, label, worn_slot, partners):  # noqa: F811
    approved_avatar(body="female")
    fakes["model"] = FakeModel(label, (recognise.SLEEVES["long"],) if label == "blouse" else ())
    t = logged_in.get(f"/api/tryons/{post(logged_in).json()['id']}").json()
    assert t["status"] == "ready", t.get("error")
    first = fakes["builds"][0]
    assert first["gender"] == "female"
    assert any(g["slot"] == worn_slot for g in first["garments"])  # her garment, on her body
    assert all(b["gender"] == "female" for b in fakes["builds"])

    looks = logged_in.get(f"/api/tryons/{t['id']}/looks").json()["looks"]
    assert 3 <= len(looks) <= stylist.LOOKS
    for lk in looks:
        assert {p["slot"] for p in lk["pieces"]} == partners
        assert lk["ready"] and lk["picture_url"]
    assert len({tuple((p["slot"], p["name"], p["colour_hex"]) for p in lk["pieces"]) for lk in looks}) == len(looks)

    t = logged_in.post(f"/api/tryons/{t['id']}/looks/{looks[1]['n']}").json()  # wearing one
    assert t["look"] == looks[1]["n"] and t["status"] == "ready"


def test_her_avaturn_avatar_wears_each_looks_own_accessories(logged_in, blender, monkeypatch):  # noqa: F811
    """(Accessories are modelled on Avaturn avatars, a woman's as a man's.)"""
    from sqlmodel import Session

    from app.garments import accessories as catalogue
    from app.db import get_engine
    from app.models import TryOn
    from app.tryon import fashion
    from tests.test_avaturn import glb, upload
    from tests.test_tryons import garment_photo, jpeg

    builds = blender
    monkeypatch.setattr(fashion, "available", lambda: True)
    monkeypatch.setattr(fashion, "get_model", lambda: FakeModel("blouse", (recognise.SLEEVES["long"],)))
    a = upload(logged_in, glb(1.65), body="female").json()
    assert a["body_type"] == "female"
    logged_in.post(f"/api/avatars/{a['id']}/approve")
    r = logged_in.post("/api/tryons", files={"photo": ("g.jpg", jpeg(garment_photo()), "image/jpeg")})
    t = logged_in.get(f"/api/tryons/{r.json()['id']}").json()
    assert t["status"] == "ready", t["error"]
    assert all(b["gender"] == "female" for b in builds)
    looks = logged_in.get(f"/api/tryons/{t['id']}/looks").json()
    assert not looks["preparing"] and all(lk["ready"] for lk in looks["looks"])
    with Session(get_engine()) as s:
        by_look = s.get(TryOn, t["id"]).details["look_accessories"]["by_look"]
    sets = [frozenset(x["id"] for x in v["items"]) for v in by_look.values()]
    # (plain basics too, as a look of its own; no two the same)
    assert len(sets) == len(looks["looks"]) + 1 and len(set(sets)) == len(sets)
    assert all({"watch", "bracelet", "ring"} <= {x["category"] for x in v["items"]} for v in by_look.values())
    # Her looks are finished with earrings, a necklace and nail polish too: named, not worn in 3D.
    assert all({"earrings", "necklace", "nails"} <= {x["category"] for x in v["items"]} for v in by_look.values())
    assert all(catalogue.by_id(i).asset == (catalogue.MODELLED if catalogue.by_id(i).category in
                                            ("watch", "bracelet", "ring") else None) for st in sets for i in st)


def test_the_kinds_a_woman_is_offered(logged_in, fakes):  # noqa: F811
    approved_avatar(body="female")
    fakes["model"] = FakeModel("blouse", (recognise.SLEEVES["long"],))
    tid = post(logged_in).json()["id"]
    mine = {k["kind"]: k["label"] for k in logged_in.get(f"/api/tryons/kinds?tryon_id={tid}").json()["kinds"]}
    assert {"dress", "skirt", "t-shirt", "trousers", "shorts"} <= set(mine)


def test_looks_never_put_boots_with_shorts_for_her_either():
    from app.garments import load_catalogue

    every = load_catalogue()
    items = {g.id: g for g in every}
    for top in [g for g in items.values() if "female" in g.fits and g.category == "tops"]:
        for lk in stylist.suggest(top, "#d04a6a", "plain", "female", "#b07a5a", every):
            kinds = {p.slot: p.item for p in lk.pieces}
            if "bottom" in kinds and stylist.short_legs(kinds["bottom"]) and "shoes" in kinds:
                assert "boot" not in kinds["shoes"].kind, (top.id, lk.title)
